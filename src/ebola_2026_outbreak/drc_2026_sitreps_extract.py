"""Extract zone-level sitrep data with two models and release what checks out.

Four subcommands. `extract` and `release` run in this order by default, and
`check` and `check-release` test review pull requests.

- `extract` needs the API keys and the PDFs. For every latest upload of a
  report date from `ZONE_START` onwards, it downloads the PDF if absent and
  fills whatever its cache lacks (the words of its table pages, Gemini's
  answer and Mistral's answer), keyed on the PDF's sha256. An upload whose
  cache is complete costs no API call. An API error, an answer that breaks
  the schema, or a returned model id other than the pin leaves the upload
  `pending`, and the answer is not cached. An HTTP error or a missing key is
  tried again on the next run. An answer that was billed but is unusable (it
  stopped early, is not JSON, breaks the schema, or names another model) is
  recorded next to the answers as `<extractor>.failed.json`, and that model
  is not called again on that PDF for `FAILURE_BACKOFF`. A pin change or
  deleting the record forces a retry. Any other error on an upload
  (a damaged PDF, say) is logged with its traceback and leaves that upload
  pending too, keeping what was cached before it.
- `release` needs neither keys nor PDFs. It is a function of committed files
  (the manifest, the cache, the review CSVs, the gazetteer and the status
  ledger). For every cached latest upload it normalises both answers and
  reads the text-layer rows from the cached words, both with the current
  gazetteer, reconciles the answers against the rows, applies a completed
  review whose sha256 matches, and runs the sum checks. A report with
  nothing open is released. Otherwise it is held and its review CSV is
  written. An existing review CSV is left as it is, since a reviewer may be
  filling it. Open cells it lacks (after a gazetteer edit, or a sum that
  runs only once a held row is typed in) are appended as new rows, unless a
  reviewer has added rows for them, and filled rows for cells that are not
  open are ignored.

`drc_2026_sitrep_by_zone.csv` and `drc_2026_sitrep_headline.csv` are rebuilt
from every released upload. A report date whose latest upload is held or
pending keeps the values of the upload released before it, so no date drops
out while a re-upload waits. That older upload is marked `superseded` once the
new one is released, or at once when INSP replaces it in place (same media
id) with a report of another date. Its old date then drops out, the only case
release allows. The ledger (`drc_2026_sitrep_extraction_status.csv`) keeps one
row per upload. Its `extracted_at` is when the cached answers were requested,
or, for a pending upload, when extraction was first tried, which
`PENDING_DAYS` counts from.

`check` tests a review pull request. After the review file rules of
`drc_2026_sitrep_review.check_diff`, it runs the whole of release on the
pull request's tree without writing or opening anything, so the check passes
exactly when release would succeed there. It fails when release would raise,
when an upload released at the merge base would no longer be released or
superseded (a gazetteer edit can do that to a report nobody is reviewing),
on each cell a changed review file leaves open, and on each row a reviewer
added that answers no cell under review. `--repo` points it, and
every path it reads, at another checkout's data. The review check runs the
base branch's code, so `check-release` runs the release part of it with the
pull request's own code on every pull request: a code change that would hold
a released upload fails there, before it reaches main.

A run that newly holds reports opens one issue listing them, and a run that
finds uploads pending for `PENDING_DAYS` days running opens one issue for
those. The ledger records each upload's issue, and an open issue whose hidden
marker names an upload is adopted even when its number never reached the
ledger (see `drc_2026_sitrep_review`). An issue is commented on and closed
once none of its uploads is held or pending.

Release computes everything first, then checks that no output key repeats
and no previously released date drops out, and only then opens issues and
writes files. `--dry-run` governs what release writes: no output, ledger
or review file, and no issue. Extract always caches what it fetches, since
the cache is content-addressed and an answer paid for is worth keeping.
Without both API keys, a dry run lists the uploads it would extract and
calls nothing.
"""

import argparse
import functools
import json
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, NamedTuple

import httpx
import polars as pl

from ebola_2026_outbreak import drc_2026_sitrep_gemini as gemini
from ebola_2026_outbreak import drc_2026_sitrep_mistral as mistral
from ebola_2026_outbreak.drc_2026_sitrep_review import (
    GIT_CMD_PREFIX_LEN,
    REVIEWERS,
    HeldReport,
    ReviewError,
    ReviewRow,
    apply,
    check_added,
    check_diff,
    close_issue,
    create_issue,
    describe,
    git,
    held_marker,
    issue_body,
    issue_title,
    open_issues,
    pending_marker,
    read_review,
    resolve,
    review_csv,
    review_path,
    review_rows,
)
from ebola_2026_outbreak.drc_2026_sitrep_schema import (
    CACHE_DIR,
    COD_AB_PATH,
    EXTRACTORS,
    FIELDS,
    GAZETTEER_PATH,
    HEADLINE_INDICATORS,
    LEVELS,
    REVIEW_DIR,
    ZONE_INDICATORS,
    ZONE_START,
    Discrepancy,
    Extractor,
    Flag,
    Gazetteer,
    ModelResult,
    RowKey,
    Status,
    TextRow,
    UnusableAnswer,
    Values,
    atomic_write,
    cache_path,
    load_gazetteer,
    normalise,
    read_model_result,
    read_words,
    sha256_file,
    write_model_result,
    write_words,
)
from ebola_2026_outbreak.drc_2026_sitrep_textlayer import (
    dump_words,
    printed_labels,
    read_rows,
    row_matches,
)
from ebola_2026_outbreak.drc_2026_sitrep_validate import (
    Cell,
    Matcher,
    check_sums,
    reconcile,
)
from ebola_2026_outbreak.drc_2026_sitreps_download import (
    MANIFEST_PATH,
    MANIFEST_SCHEMA,
    OUTBREAK,
    PDF_MIME,
    ROOT,
    MediaItem,
    download,
)

logger = logging.getLogger(__name__)

PROCESSED_DIR = ROOT / "data" / "processed"
BY_ZONE_PATH = PROCESSED_DIR / f"{OUTBREAK}_sitrep_by_zone.csv"
HEADLINE_PATH = PROCESSED_DIR / f"{OUTBREAK}_sitrep_headline.csv"
STATUS_PATH = PROCESSED_DIR / f"{OUTBREAK}_sitrep_extraction_status.csv"

# Days an upload stays pending, counting the first, before an issue opens.
PENDING_DAYS = 3
# Statuses that keep an upload's issue open.
OPEN: frozenset[Status] = frozenset({"held", "pending"})
# Errors that leave an upload pending: HTTP failures, unusable or
# schema-breaking answers (ValueError, UnusableAnswer among them), or a
# missing key (GeminiError, RuntimeError).
EXTRACTOR_ERRORS = (httpx.HTTPError, ValueError, RuntimeError)
# How long a billed but unusable answer stops a model being called again on
# the same PDF under the same pin. Runs are every 2 h, so this caps the
# repeat cost of a deterministic failure at one call a day.
FAILURE_BACKOFF = timedelta(hours=24)
KPIS = RowKey("kpis", "", "")
# How `judge` reconciles, for release and the review check alike. Text-layer
# arbitration stays on only while the golden set shows no accepted-wrong value.
MATCH: Matcher = row_matches
ARBITRATION = True

BY_ZONE_SCHEMA = pl.Schema(
    {
        "outbreak": pl.String,
        "date": pl.Date,
        "level": pl.String,
        "province": pl.String,
        "zone": pl.String,
        "indicator": pl.String,
        "value": pl.Int64,
        "sitrep_number": pl.Int64,
        "media_id": pl.Int64,
        "modified": pl.String,
    }
)
HEADLINE_SCHEMA = pl.Schema(
    {
        "outbreak": pl.String,
        "date": pl.Date,
        "indicator": pl.String,
        "value": pl.Float64,
        "sitrep_number": pl.Int64,
        "media_id": pl.Int64,
        "modified": pl.String,
    }
)
STATUS_SCHEMA = pl.Schema(
    {
        "report_date": pl.Date,
        "media_id": pl.Int64,
        "modified": pl.String,
        "sha256": pl.String,
        "status": pl.String,
        "flagged_cells": pl.Int64,
        "discrepancies": pl.Int64,
        "gemini_model": pl.String,
        "mistral_model": pl.String,
        "extracted_at": pl.String,
        "released_at": pl.String,
        "issue_number": pl.Int64,
    }
)

# An upload is a (media_id, modified) pair, as in the manifest.
type UploadKey = tuple[int, str]


class Upload(NamedTuple):
    """A manifest row: the latest upload of one report date."""

    report_date: date
    sitrep_number: int | None
    media_id: int
    modified: str
    source_url: str

    @property
    def key(self) -> UploadKey:
        """The (media_id, modified) pair that identifies this upload."""
        return (self.media_id, self.modified)


class LedgerRow(NamedTuple):
    """One row of the status ledger.

    `flagged_cells` counts the open cells of a held report and the cells a
    reviewer verified in a released one.
    """

    report_date: date
    media_id: int
    modified: str
    sha256: str | None
    status: Status
    flagged_cells: int | None
    discrepancies: int | None
    gemini_model: str | None
    mistral_model: str | None
    extracted_at: str | None
    released_at: str | None
    issue_number: int | None


type Ledger = dict[UploadKey, LedgerRow]


class Records(NamedTuple):
    """What the cache holds for one PDF, with None where a record is missing.

    `words` is the cached word dump of the PDF's table pages, or any source
    `read_rows` reads, such as the PDF itself.
    """

    gemini: ModelResult | None
    mistral: ModelResult | None
    words: Path | None

    @property
    def complete(self) -> bool:
        """Whether all three extractions are present."""
        return None not in (self.gemini, self.mistral, self.words)


class Verdict(NamedTuple):
    """A report's values after reconciling, review and sum checks.

    `text_rows` are the text-layer rows the report was reconciled with.
    `review_error` says why a review file was not applied, if it was not.
    """

    values: dict[RowKey, Values]
    open_flags: list[Flag]
    verified: int
    discrepancies: list[Discrepancy]
    text_rows: dict[RowKey, TextRow]
    review_error: str | None = None

    @property
    def releasable(self) -> bool:
        """No cell is open and the review file, if any, applied."""
        return not self.open_flags and self.review_error is None

    @property
    def open_cells(self) -> set[Cell]:
        """Distinct open cells. A missing section counts once."""
        return _cells(self.open_flags)


class Release(NamedTuple):
    """Everything a release run would write, before issues are handled.

    `published` maps each report date to the upload whose values are in the
    outputs. `reviews` holds the rows of new review files, `appended` the
    rows to add to existing ones. `replaced` holds the report dates that
    leave the outputs because INSP replaced their released upload in place
    with a report of another date.
    """

    ledger: Ledger
    by_zone: pl.DataFrame
    headline: pl.DataFrame
    reviews: dict[Path, list[ReviewRow]]
    held: dict[UploadKey, HeldReport]
    published: dict[date, UploadKey]
    appended: dict[Path, list[ReviewRow]]
    replaced: set[date]


class Extracted(NamedTuple):
    """Result of `extract`.

    Attributes:
        ledger: The ledger with a row for every upload in scope.
        tried: Uploads whose cache lacked a record.
        failed: Uploads among them still lacking one.
    """

    ledger: Ledger
    tried: list[UploadKey]
    failed: list[UploadKey]


class IssuePlan(NamedTuple):
    """Issues a run opens and closes."""

    held: list[UploadKey]
    stale: list[UploadKey]
    close: dict[int, list[UploadKey]]


# Inputs


def _in(repo: Path | None, path: Path) -> Path:
    """`path`, or where it sits in the checkout `repo`."""
    return path if repo is None else repo / path.relative_to(ROOT)


def read_manifest(*, repo: Path | None = None) -> pl.DataFrame:
    """The sitrep manifest, of this checkout or of `repo`."""
    return pl.read_csv(_in(repo, MANIFEST_PATH), schema=MANIFEST_SCHEMA)


def latest_uploads(
    manifest: pl.DataFrame, *, report_date: date | None = None
) -> list[Upload]:
    """Latest upload of each report date from `ZONE_START`, or of one date."""
    rows = manifest.filter(
        pl.col("is_latest"),
        pl.col("report_date") >= ZONE_START,
        pl.lit(True) if report_date is None else pl.col("report_date") == report_date,
    ).sort("report_date")
    return [
        Upload(*row)
        for row in rows.select(
            "report_date", "sitrep_number", "media_id", "modified", "source_url"
        ).iter_rows()
    ]


def read_ledger(*, repo: Path | None = None) -> Ledger:
    """The status ledger by upload, of this checkout or of `repo`.

    Empty before the first run.
    """
    path = _in(repo, STATUS_PATH)
    return _parse_ledger(path.read_bytes()) if path.exists() else {}


def _parse_ledger(csv: bytes) -> Ledger:
    """Parse ledger CSV bytes into rows keyed by upload."""
    rows = pl.read_csv(csv, schema=STATUS_SCHEMA).iter_rows(named=True)
    return {(r["media_id"], r["modified"]): LedgerRow(**r) for r in rows}


def read_records(sha256: str | None, *, root: Path | None = None) -> Records:
    """The cached records of a PDF, from `root` or `CACHE_DIR`."""
    if sha256 is None:
        return Records(None, None, None)
    root = root or CACHE_DIR
    gemini_result, mistral_result = (
        read_model_result(sha256, e, root=root) for e in EXTRACTORS
    )
    return Records(gemini_result, mistral_result, read_words(sha256, root=root))


def _new_row(upload: Upload) -> LedgerRow:
    """A pending ledger row for an upload not yet extracted."""
    return LedgerRow(
        report_date=upload.report_date,
        media_id=upload.media_id,
        modified=upload.modified,
        sha256=None,
        status="pending",
        flagged_cells=None,
        discrepancies=None,
        gemini_model=None,
        mistral_model=None,
        extracted_at=None,
        released_at=None,
        issue_number=None,
    )


def _with_records(row: LedgerRow, records: Records, *, now: str) -> LedgerRow:
    """Record the cached model ids and when extraction happened.

    A complete cache dates from its latest request, an incomplete one from
    the first attempt, kept from earlier runs.
    """
    results = [r for r in (records.gemini, records.mistral) if r is not None]
    return row._replace(
        gemini_model=records.gemini.model_id_returned
        if records.gemini
        else row.gemini_model,
        mistral_model=records.mistral.model_id_returned
        if records.mistral
        else row.mistral_model,
        extracted_at=max(r.requested_at for r in results)
        if records.complete
        else row.extracted_at or now,
    )


# Extract


def extract(
    manifest: pl.DataFrame,
    ledger: Ledger,
    *,
    gazetteer: Gazetteer,
    now: str,
    report_date: date | None = None,
    call: bool = True,
) -> Extracted:
    """Fill the cache for every latest upload that lacks a record.

    Args:
        manifest: From `read_manifest`.
        ledger: From `read_ledger`; it holds each known upload's sha256, so
            an upload whose cache is complete needs no PDF.
        gazetteer: From `load_gazetteer`, to check each answer against the
            schema.
        now: UTC timestamp of the run, ISO 8601.
        report_date: Extract only this date.
        call: Download and call the APIs. False only lists what would be
            extracted.
    """
    ledger = dict(ledger)
    tried: list[UploadKey] = []
    failed: list[UploadKey] = []
    for upload in latest_uploads(manifest, report_date=report_date):
        row = ledger.get(upload.key) or _new_row(upload)
        records = read_records(row.sha256)
        if not records.complete:
            tried.append(upload.key)
            if not call:
                failed.append(upload.key)
                ledger[upload.key] = row
                continue
            # Any error is scoped to this upload. It stays pending, keeps what
            # its cache gained, and the run moves on to the next upload.
            try:
                # `build_manifest` has already refreshed a replaced upload.
                pdf = download(_media_item(upload))
                sha256 = sha256_file(pdf)
                row = row._replace(sha256=sha256)
                records = _fill(
                    pdf, sha256, read_records(sha256), gazetteer=gazetteer, now=now
                )
            except Exception:
                logger.exception(
                    "Extracting %s (media %s, modified %s) failed",
                    upload.report_date,
                    *upload.key,
                )
                records = read_records(row.sha256)
            if not records.complete:
                failed.append(upload.key)
        ledger[upload.key] = _with_records(row, records, now=now)
    return Extracted(ledger, tried, failed)


def _media_item(upload: Upload) -> MediaItem:
    """The manifest entry sent to the extractors for an upload."""
    return {
        "id": upload.media_id,
        "modified": upload.modified,
        "source_url": upload.source_url,
        "mime_type": PDF_MIME,
    }


def _fill(
    pdf: Path, sha256: str, records: Records, *, gazetteer: Gazetteer, now: str
) -> Records:
    """Compute and cache each missing record of one PDF.

    Each record is cached as soon as it is made, and a model that fails is
    logged and left missing, so one model's outage leaves the other's answer
    in the cache. An answer that breaks the extraction schema, or names a
    model other than the pin, counts as a failure. A billed but unusable
    answer is recorded with `write_failure`, and a model whose record is
    `backing_off` is not called.
    """
    if records.words is None:
        with tempfile.TemporaryDirectory() as tmp:
            dump = dump_words(pdf, Path(tmp) / "words.json")
            records = records._replace(words=write_words(sha256, dump, root=CACHE_DIR))
    for extractor in EXTRACTORS:
        if getattr(records, extractor) is not None:
            continue
        failure = read_failure(sha256, extractor)
        if failure is not None and backing_off(failure, pin=_pin(extractor), now=now):
            logger.warning(
                "Not calling %s on %s: its answer of %s was unusable (%s); "
                "delete %s to retry before %s",
                extractor,
                pdf.name,
                failure["requested_at"],
                failure["reason"],
                _relative(failure_path(sha256, extractor)),
                _retry_at(failure).isoformat(timespec="seconds"),
            )
            continue
        try:
            result = _call(extractor, pdf)
            _check_schema(result, gazetteer)
        except UnusableAnswer as e:
            logger.error("%s answer unusable on %s: %s", extractor, pdf.name, e)
            write_failure(sha256, extractor, e)
            continue
        except EXTRACTOR_ERRORS as e:
            logger.error("%s failed on %s: %s", extractor, pdf.name, e)
            continue
        records = records._replace(**{extractor: result})
        write_model_result(sha256, extractor, result, root=CACHE_DIR)
        failure_path(sha256, extractor).unlink(missing_ok=True)
    return records


def _pin(extractor: Extractor) -> str:
    """The model id an extractor is pinned to."""
    return {"gemini": gemini.GEMINI_MODEL, "mistral": mistral.MISTRAL_OCR_MODEL}[
        extractor
    ]


def _call(extractor: Extractor, pdf: Path) -> ModelResult:
    """One model's answer, checked against the pinned model id.

    A mismatch is also written to stdout as a GitHub Actions `::error::`
    annotation, since it blocks that model on every new upload until the pin
    or the model is fixed.

    Raises:
        UnusableAnswer: If the response names another model, or none.
    """
    client = gemini.extract if extractor == "gemini" else mistral.extract
    pin = _pin(extractor)
    result = client(pdf)
    if result.model_id_returned != pin:
        message = (
            f"{extractor} answered as {result.model_id_returned!r}, pinned to {pin!r}"
        )
        # Workflow commands are read from stdout. A log line would prefix it.
        print(f"::error title=Model pin mismatch::{message}", flush=True)
        raise UnusableAnswer.from_result(message, result)
    return result


def _check_schema(result: ModelResult, gazetteer: Gazetteer) -> None:
    """Raise `UnusableAnswer` if a billed answer breaks the extraction schema."""
    try:
        normalise(result.extraction_raw, gazetteer)
    except ValueError as e:
        raise UnusableAnswer.from_result(
            f"answer breaks the schema: {e}", result
        ) from e


# Failed attempts


def failure_path(
    sha256: str, extractor: Extractor, *, root: Path | None = None
) -> Path:
    """Path of the failed-attempt record of one model on one PDF."""
    return cache_path(sha256, extractor, root=root or CACHE_DIR).with_suffix(
        ".failed.json"
    )


def write_failure(
    sha256: str,
    extractor: Extractor,
    error: UnusableAnswer,
    *,
    root: Path | None = None,
) -> Path:
    """Record a billed but unusable answer next to the cached answers.

    The record holds when the call was made, why the answer was refused, the
    pin in force and the raw response. It is not an answer, so `read_records`
    ignores it, so the upload stays pending.
    """
    record = {
        "requested_at": error.requested_at,
        "reason": str(error),
        "pin": error.model_id_requested,
        "response": error.response,
    }
    text = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    return atomic_write(failure_path(sha256, extractor, root=root), text)


def read_failure(
    sha256: str, extractor: Extractor, *, root: Path | None = None
) -> dict[str, Any] | None:
    """The failed-attempt record of one model on one PDF, or None."""
    path = failure_path(sha256, extractor, root=root)
    return json.loads(path.read_text()) if path.exists() else None


def backing_off(failure: dict[str, Any], *, pin: str, now: str) -> bool:
    """Whether a failed attempt still stops the model being called.

    It does while it is younger than `FAILURE_BACKOFF` and was made under
    the pin now in force. A pin change retries at once.
    """
    return failure["pin"] == pin and datetime.fromisoformat(now) < _retry_at(failure)


def _retry_at(failure: dict[str, Any]) -> datetime:
    """When a failed attempt stops blocking its model."""
    return datetime.fromisoformat(failure["requested_at"]) + FAILURE_BACKOFF


# Release


def judge(
    records: Records,
    *,
    gazetteer: Gazetteer,
    review_file: Path | None,
    arbitration: bool = ARBITRATION,
) -> Verdict:
    """Reconcile a report's cached answers, apply its review, check its sums.

    Release, the review pull request check and the golden scorer all decide
    a report here. The answers are normalised, and the text-layer rows read
    from the cached words, with `gazetteer`. The cached words also tell an
    unknown zone name the page prints from one model's misread, which
    `reconcile` drops.

    Review rows apply to a fixed point. The rows whose cell is open apply,
    the open cells are worked out again, and the rows of newly opened cells
    apply too, until no new row applies. A sum whose operands were held is
    checked only once they are typed in, so its failure opens cells after
    the first pass. A row's key is read through the gazetteer, so a row typed
    under a spelling the gazetteer has since gained answers the canonical
    row's cell. A placeholder row whose cell is never open (after a gazetteer
    edit, say) is not applied. A row a reviewer added for a cell that is
    never open makes the review not apply. A review that does not read or
    apply is ignored, with the reason in `review_error`, and the report stays
    held. A row that lacks a field without a flag on it gets one, so a
    missing value cannot be released as a printed blank.

    Args:
        records: A complete cache.
        gazetteer: From `load_gazetteer`.
        review_file: The report's review CSV, if it exists.
        arbitration: Accept the one model's row the text layer confirms when
            the models disagree, as in `reconcile`.
    """
    assert records.gemini and records.mistral and records.words is not None
    text_rows = read_rows(records.words, gazetteer)
    reconciled = reconcile(
        normalise(records.gemini.extraction_raw, gazetteer),
        normalise(records.mistral.extraction_raw, gazetteer),
        text_rows,
        match=MATCH,
        printed_labels=functools.partial(printed_labels, records.words),
        arbitration=arbitration,
    )
    values, verified = reconciled.accepted, set()
    review_error = None
    if review_file is not None:
        try:
            values, verified = _apply_review(
                reconciled.flags,
                reconciled.accepted,
                read_review(review_file),
                gazetteer=gazetteer,
            )
        except ValueError as e:
            review_error = str(e)
            logger.warning("Not applying %s: %s", review_file.name, e)
    open_flags, discrepancies = _open(reconciled.flags, values, verified)
    return Verdict(
        values,
        open_flags,
        len(verified),
        discrepancies,
        text_rows,
        review_error,
    )


def _apply_review(
    flags: list[Flag],
    accepted: dict[RowKey, Values],
    review: list[ReviewRow],
    *,
    gazetteer: Gazetteer,
) -> tuple[dict[RowKey, Values], set[Cell]]:
    """Apply the review rows of every cell ever open; see `judge`.

    The cells reached only grow, so the loop ends. Returns the merged values
    and the verified cells.

    Raises:
        ReviewError: If an added row names an unknown zone, or a zone under
            another province than the gazetteer's, or answers no cell the
            review reaches, naming each such row.
    """
    check_added(review, gazetteer=gazetteer)
    answers = [(r, _review_cells(r, gazetteer)) for r in review]
    values, verified = accepted, set()
    reached: set[Cell] = set()
    applied = 0
    while True:
        reached |= _cells(_open(flags, values, verified)[0])
        rows = [r for r, cells in answers if cells & reached]
        if len(rows) == applied:
            break
        values, verified = apply(accepted, rows, gazetteer=gazetteer)
        applied = len(rows)
    if added := [r for r, cells in answers if not r["reason"] and not cells & reached]:
        raise ReviewError(
            "not_under_review",
            "; ".join(
                f"{describe(RowKey(r['section'], r['province'], r['zone']))} "
                f"{r['field']} is not a cell under review; remove the row"
                for r in added
            ),
        )
    return values, verified


def _open(
    flags: list[Flag], values: dict[RowKey, Values], verified: set[Cell]
) -> tuple[list[Flag], list[Discrepancy]]:
    """The open flags and publisher discrepancies of reviewed values.

    `flags` are the reconcile flags, and one on a cell a reviewer verified is
    closed.
    """
    # A flagged row missing from the merged values was dismissed as absent.
    open_flags = [
        f for f in flags if f.key in values and (f.key, f.field) not in verified
    ]
    sum_flags, discrepancies = check_sums(values, verified)
    open_flags += sum_flags
    flagged = _cells(open_flags)
    open_flags += [
        Flag(key, field, "section_missing")
        for key, row in sorted(values.items())
        for field in FIELDS[key.section]
        if field not in row and (key, field) not in flagged
    ]
    return open_flags, discrepancies


def release(
    manifest: pl.DataFrame,
    ledger: Ledger,
    *,
    gazetteer: Gazetteer,
    now: str,
    repo: Path | None = None,
) -> Release:
    """Decide every upload's status and build the outputs.

    Reads the cache and the review files; writes nothing.

    Args:
        manifest: From `read_manifest`.
        ledger: The ledger after `extract`, holding each upload's sha256.
        gazetteer: From `load_gazetteer`.
        now: UTC timestamp of the run, ISO 8601.
        repo: Read the cache and review files of this checkout instead.

    Raises:
        ValueError: If an upload released before no longer releases while
            its date has no newer released upload, or if the manifest dates
            an upload differently from the ledger.
    """
    _check_dates(manifest, ledger)
    out: Ledger = {}
    reviews: dict[Path, list[ReviewRow]] = {}
    held: dict[UploadKey, HeldReport] = {}
    appended: dict[Path, list[ReviewRow]] = {}
    published: dict[date, tuple[Upload, dict[RowKey, Values]]] = {}
    cache, review_dir = _in(repo, CACHE_DIR), _in(repo, REVIEW_DIR)

    uploads = latest_uploads(manifest)
    for upload in uploads:
        row = ledger.get(upload.key) or _new_row(upload)
        sha256 = row.sha256
        records = read_records(sha256, root=cache)
        if sha256 is None or not records.complete:
            out[upload.key] = row._replace(status="pending")
            continue

        path = review_path(upload.report_date.isoformat(), sha256, root=review_dir)
        verdict = judge(
            records, gazetteer=gazetteer, review_file=path if path.exists() else None
        )
        _log_discrepancies(str(upload.report_date), verdict)
        row = _with_records(row, records, now=now)._replace(
            discrepancies=len(verdict.discrepancies)
        )
        if verdict.releasable:
            out[upload.key] = row._replace(
                status="released",
                flagged_cells=verdict.verified,
                released_at=row.released_at if row.status == "released" else now,
            )
            published[upload.report_date] = (upload, verdict.values)
            continue

        out[upload.key] = row._replace(
            status="held", flagged_cells=len(verdict.open_cells)
        )
        held[upload.key] = HeldReport(
            report_date=upload.report_date.isoformat(),
            sha256=sha256,
            cells=len(verdict.open_cells),
            review_path=_relative(path),
            pdf_url=upload.source_url,
            unread=len(
                {
                    (f.key, f.field)
                    for f in verdict.open_flags
                    if f.reason == "text_unread"
                }
            ),
        )
        rows = review_rows(
            verdict.open_flags,
            report_date=upload.report_date.isoformat(),
            sha256=sha256,
            pdf_url=upload.source_url,
            text_rows=verdict.text_rows,
        )
        if not path.exists():
            reviews[path] = rows
            continue
        try:
            present = set().union(
                *(_review_cells(r, gazetteer) for r in read_review(path))
            )
        except ValueError as e:
            logger.warning("Not extending %s: %s", path.name, e)
            continue
        if missing := [r for r in rows if not _review_cells(r, gazetteer) & present]:
            logger.warning(
                "%s lacks %d open cells; appending them", path.name, len(missing)
            )
            appended[path] = missing

    # Of the uploads that are no longer latest, the last released one of a date
    # whose latest upload is not released stays published and every other is
    # superseded. So is one whose media id now holds a report of another date:
    # INSP replaced the file, and its old date has no source left.
    by_date = {u.report_date: u for u in uploads}
    moved = _moved(manifest, ledger)
    replaced: set[date] = set()
    older = sorted(
        (r for k, r in ledger.items() if k not in out),
        key=lambda r: r.modified,
        reverse=True,
    )
    for row in older:
        key = (row.media_id, row.modified)
        if row.status != "released" or row.report_date in published:
            out[key] = row._replace(status="superseded")
            continue
        if key in moved:
            out[key] = row._replace(status="superseded")
            replaced.add(row.report_date)
            continue
        records = read_records(row.sha256, root=cache)
        path = review_path(
            row.report_date.isoformat(), row.sha256 or "", root=review_dir
        )
        verdict = (
            judge(
                records,
                gazetteer=gazetteer,
                review_file=path if path.exists() else None,
            )
            if records.complete
            else None
        )
        if verdict is None or not verdict.releasable:
            raise ValueError(
                f"{row.report_date} upload {key} was released and no longer "
                "releases from its cache and review"
            )
        latest = by_date.get(row.report_date)
        # A re-upload is the same report, so it takes the latest upload's
        # sitrep number.
        upload = Upload(
            row.report_date,
            latest.sitrep_number if latest else None,
            row.media_id,
            row.modified,
            latest.source_url if latest else "",
        )
        published[row.report_date] = (upload, verdict.values)
        out[key] = row

    return Release(
        ledger=out,
        by_zone=_by_zone(published.values()),
        headline=_headline(published.values()),
        reviews=reviews,
        held=held,
        published={d: u.key for d, (u, _) in published.items()},
        appended=appended,
        replaced=replaced - published.keys(),
    )


def _check_dates(manifest: pl.DataFrame, ledger: Ledger) -> None:
    """Refuse an upload whose manifest report date differs from the ledger's.

    Release keeps the ledger's date, so a moved date would publish under one
    date while the ledger keeps another. `resolve_report_dates` says how to
    fix a wrong date.

    Raises:
        ValueError: Naming each such upload and both dates.
    """
    if not ledger:
        return
    moved = (
        ledger_frame(ledger)
        .select("media_id", "modified", "report_date")
        .join(
            manifest.select("media_id", "modified", "report_date"),
            on=["media_id", "modified"],
            suffix="_manifest",
        )
        .filter(pl.col("report_date") != pl.col("report_date_manifest"))
        .sort("media_id", "modified")
    )
    if moved.height:
        raise ValueError(
            "The manifest dates uploads differently from the ledger: "
            + "; ".join(
                f"media {r['media_id']}, modified {r['modified']}: ledger "
                f"{r['report_date']}, manifest {r['report_date_manifest']}"
                for r in moved.iter_rows(named=True)
            )
        )


def _moved(manifest: pl.DataFrame, ledger: Ledger) -> set[UploadKey]:
    """Ledger uploads whose media id has a newer upload of another report date."""
    newer = (
        ledger_frame(ledger)
        .join(manifest, on="media_id", suffix="_new")
        .filter(
            pl.col("modified_new") > pl.col("modified"),
            pl.col("report_date_new") != pl.col("report_date"),
        )
    )
    return set(newer.select("media_id", "modified").iter_rows())


def _log_discrepancies(report: str, verdict: Verdict) -> None:
    """Log each place the publisher's printed total differs from its sum."""
    for d in verdict.discrepancies:
        logger.info(
            "Publisher discrepancy in %s: %s %s printed %s, sums to %s",
            report,
            describe(d.key),
            d.field,
            d.printed,
            d.computed,
        )


def _cells(flags: Sequence[Flag]) -> set[Cell]:
    """The (key, field) cells that `flags` point at."""
    return {(f.key, f.field or "") for f in flags}


def _review_cells(row: ReviewRow, gazetteer: Gazetteer) -> set[Cell]:
    """The cells a review row answers when open.

    A row answers its own cell, read through the gazetteer as `apply` reads
    it. A row a reviewer added also answers the placeholder it may sit under:
    its province's missing zones, under the province the gazetteer resolves,
    or the whole section.
    """
    key = RowKey(row["section"], row["province"], row["zone"])
    resolved = resolve(key, gazetteer) or key
    cell = (resolved, row["field"])
    if row["reason"]:
        return {cell}
    if row["section"] == "zones" and row["province"]:
        return {cell, (RowKey("zones", resolved.province, ""), "")}
    return {cell, (RowKey(row["section"], "", ""), "")}


def _relative(path: Path) -> str:
    """A path relative to the repo root, or as given when outside it."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _by_zone(published: Iterable[tuple[Upload, dict[RowKey, Values]]]) -> pl.DataFrame:
    """The long-format table of indicators by province and zone."""
    records = [
        {
            "outbreak": OUTBREAK,
            "date": upload.report_date,
            "level": LEVELS[key.section],
            "province": key.province or None,
            "zone": key.zone or None,
            "indicator": indicator,
            "value": row[field],
            "sitrep_number": upload.sitrep_number,
            "media_id": upload.media_id,
            "modified": upload.modified,
        }
        for upload, values in published
        for key, row in values.items()
        if key.section in LEVELS
        for field, indicator in ZONE_INDICATORS.items()
    ]
    return pl.DataFrame(records, schema=BY_ZONE_SCHEMA).sort(
        "date", "level", "province", "zone", "indicator"
    )


def _headline(published: Iterable[tuple[Upload, dict[RowKey, Values]]]) -> pl.DataFrame:
    """The long-format table of headline indicators."""
    records = [
        {
            "outbreak": OUTBREAK,
            "date": upload.report_date,
            "indicator": indicator,
            "value": values[KPIS][field],
            "sitrep_number": upload.sitrep_number,
            "media_id": upload.media_id,
            "modified": upload.modified,
        }
        for upload, values in published
        for field, indicator in HEADLINE_INDICATORS.items()
    ]
    return pl.DataFrame(records, schema=HEADLINE_SCHEMA).sort("date", "indicator")


class OutputError(ValueError):
    """Outputs that `check_outputs` refuses.

    `code` is `duplicate_key` or `dates_dropped`; the message names the rows
    or dates.
    """

    def __init__(
        self, code: Literal["duplicate_key", "dates_dropped"], message: str
    ) -> None:
        """Store the machine-readable `code` next to the message."""
        super().__init__(message)
        self.code = code


def check_outputs(result: Release, *, previous_dates: set[date]) -> None:
    """Refuse outputs with a repeated key, or without a date released before.

    A date in `result.replaced` may drop out, because INSP replaced its upload.

    Raises:
        OutputError: On either.
    """
    keys = {
        "by_zone": (result.by_zone, ["date", "level", "province", "zone", "indicator"]),
        "headline": (result.headline, ["date", "indicator"]),
    }
    for name, (df, key) in keys.items():
        if df.select(key).is_duplicated().any():
            raise OutputError(
                "duplicate_key", f"Duplicate {', '.join(key)} rows in {name}"
            )
    lost = previous_dates - set(result.published) - result.replaced
    if lost:
        raise OutputError(
            "dates_dropped", f"Dates would drop out of the outputs: {sorted(lost)}"
        )


def previous_dates() -> set[date]:
    """Report dates in the outputs already written."""
    dates: set[date] = set()
    for path, schema in (
        (BY_ZONE_PATH, BY_ZONE_SCHEMA),
        (HEADLINE_PATH, HEADLINE_SCHEMA),
    ):
        if path.exists():
            dates.update(pl.read_csv(path, schema=schema)["date"].to_list())
    return dates


# Issues


def plan_issues(
    before: Ledger,
    after: Ledger,
    *,
    today: date,
    open_numbers: Mapping[int, str] | None,
) -> tuple[Ledger, IssuePlan]:
    """Decide which issues to open and close.

    An upload keeps its issue while it stays in the status the issue was
    opened for and the issue is still open. A newly held upload goes in the
    run's held issue, and an upload pending for `PENDING_DAYS` days with no
    issue goes in the run's pending issue, so an upload whose issue was
    closed by hand is tracked again. An open issue none of whose uploads is
    held or pending closes.

    Args:
        before: The ledger the run started from.
        after: The ledger the run would write, issue numbers as carried.
        today: The run's date.
        open_numbers: The open issues by number, or None when `gh` did not
            run, in which case every carried number is taken as open.

    Returns:
        `after` with the issue numbers of open uploads settled (None where a
        new issue is due), and the plan.
    """

    def is_open(number: int) -> bool:
        """Whether a carried issue number names an issue still open."""
        return open_numbers is None or number in open_numbers

    after = dict(after)
    held: list[UploadKey] = []
    stale: list[UploadKey] = []
    for key, row in after.items():
        if row.status not in OPEN:
            continue
        prev = before.get(key)
        if (
            prev is not None
            and prev.status == row.status
            and prev.issue_number
            and is_open(prev.issue_number)
        ):
            after[key] = row._replace(issue_number=prev.issue_number)
            continue
        after[key] = row._replace(issue_number=None)
        if row.status == "held":
            held.append(key)
        elif _pending_days(row, today=today) >= PENDING_DAYS:
            stale.append(key)

    still_open = {
        r.issue_number for r in after.values() if r.status in OPEN and r.issue_number
    }
    close: dict[int, list[UploadKey]] = {}
    for key, prev in sorted(before.items()):
        if (
            prev.status in OPEN
            and prev.issue_number
            and is_open(prev.issue_number)
            and prev.issue_number not in still_open
        ):
            close.setdefault(prev.issue_number, []).append(key)
    return after, IssuePlan(held, stale, close)


def _pending_days(row: LedgerRow, *, today: date) -> int:
    """Days an upload has been pending, counting the first; 0 if unknown."""
    if row.extracted_at is None:
        return 0
    return (today - datetime.fromisoformat(row.extracted_at).date()).days + 1


def handle_issues(
    result: Release,
    plan: IssuePlan,
    ledger: Ledger,
    *,
    open_now: Mapping[int, str],
    dry_run: bool,
) -> Ledger:
    """Open and close the planned issues; record new issue numbers.

    An upload due an issue first adopts an open issue whose marker names it,
    one opened by a run whose ledger was never written, and only the rest go
    in a new issue. `gh` runs only inside GitHub Actions and not in a dry
    run, so elsewhere new uploads keep no issue number and a later run opens
    their issue.

    Args:
        result: The release.
        plan: From `plan_issues`.
        ledger: The ledger `plan_issues` settled.
        open_now: Bodies of the open issues by number; empty when `gh` did
            not run.
        dry_run: Open and close nothing.
    """
    ledger = dict(ledger)
    run_url = _run_url()
    existing = {n: body for n, body in open_now.items() if n not in plan.close}

    def adopt(
        keys: list[UploadKey], marker: Callable[[UploadKey], str]
    ) -> list[UploadKey]:
        """Adopt an open issue for each upload it marks; return the rest."""
        untracked = []
        for key in keys:
            number = next((n for n, b in existing.items() if marker(key) in b), None)
            if number is None:
                untracked.append(key)
            else:
                ledger[key] = ledger[key]._replace(issue_number=number)
        return untracked

    if held := adopt(plan.held, lambda k: held_marker(result.held[k].sha256)):
        reports = [result.held[k] for k in held]
        number = create_issue(
            title=issue_title(len(reports)),
            body=issue_body(reports, run_url=run_url),
            dry_run=dry_run,
        )
        for key in held:
            ledger[key] = ledger[key]._replace(issue_number=number)
    if stale := adopt(plan.stale, lambda k: pending_marker(*k)):
        rows = [ledger[k] for k in stale]
        number = create_issue(
            title=pending_title(len(rows)),
            body=pending_body(rows, run_url=run_url),
            dry_run=dry_run,
        )
        for key in stale:
            ledger[key] = ledger[key]._replace(issue_number=number)
    for number, keys in plan.close.items():
        lines = [
            f"- {ledger[k].report_date} (media {k[0]}): {ledger[k].status}"
            for k in keys
            if k in ledger
        ]
        close_issue(
            number,
            comment="No report listed here is held or pending now:\n\n"
            + "\n".join(lines)
            + f"\n\nRun: {run_url}\n",
            dry_run=dry_run,
        )
    return ledger


def pending_title(count: int) -> str:
    """Title of an issue on uploads that fail to extract."""
    noun = "upload" if count == 1 else "uploads"
    return f"DRC sitrep extraction pending for {count} {noun}"


def pending_body(rows: Sequence[LedgerRow], *, run_url: str) -> str:
    """Body of an issue on uploads pending for `PENDING_DAYS` days."""
    lines = [
        f"{' '.join(REVIEWERS)}: extraction has failed for {PENDING_DAYS} days "
        "running on the uploads below, through an API error, an answer that "
        "breaks the schema, or a model id other than its pin. The run log "
        "names the error. Each run tries again after an API error; a billed "
        "answer that was unusable is retried a day later, or at once if its "
        "pin changes or its `.failed.json` record is deleted. This issue "
        "closes itself once every upload is extracted.",
        "",
        "| Report date | Media id | Modified | First tried |",
        "| --- | --- | --- | --- |",
    ]
    lines += [
        f"| {r.report_date} | {r.media_id} | {r.modified} | {r.extracted_at} |"
        for r in rows
    ]
    lines += ["", f"Run: {run_url}", ""]
    lines += [pending_marker(r.media_id, r.modified) for r in rows]
    return "\n".join(lines) + "\n"


def _run_url() -> str:
    """The GitHub Actions run, or "a local run"."""
    env = os.environ
    if all(
        env.get(v) for v in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")
    ):
        return (
            f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}"
            f"/actions/runs/{env['GITHUB_RUN_ID']}"
        )
    return "a local run"


# Writing


def ledger_frame(ledger: Ledger) -> pl.DataFrame:
    """The ledger as a frame, one row per upload."""
    return pl.DataFrame(
        [r._asdict() for r in ledger.values()], schema=STATUS_SCHEMA
    ).sort("report_date", "media_id", "modified")


def write_ledger(ledger: Ledger) -> None:
    """Write the status ledger."""
    frame = ledger_frame(ledger)
    if frame.select("media_id", "modified").is_duplicated().any():
        raise ValueError("Duplicate uploads in the status ledger")
    atomic_write(STATUS_PATH, frame.write_csv())


def write_release(result: Release, ledger: Ledger) -> None:
    """Write review files, outputs and the ledger."""
    for path, rows in result.reviews.items():
        atomic_write(path, review_csv(rows))
    for path, rows in result.appended.items():
        # Rows go after the existing ones, which stay byte for byte, so a
        # reviewer's open pull request still merges, unless it edits the
        # file's last row: git reports a conflict with the lines appended
        # after it.
        _, new = review_csv(rows).split("\n", 1)
        existing = path.read_text()
        atomic_write(path, existing + ("" if existing.endswith("\n") else "\n") + new)
    atomic_write(BY_ZONE_PATH, result.by_zone.write_csv())
    atomic_write(HEADLINE_PATH, result.headline.write_csv())
    write_ledger(ledger)


# Review pull request check


def check_review(*, base: str = "origin/main", repo: Path = ROOT) -> list[str]:
    """Check a review pull request, which passes when release would succeed.

    The changes must follow the review file rules (`check_diff`). Then
    release runs on the working tree of `repo`, writing nothing and opening
    no issue, and its outputs go through `check_outputs` against the dates
    released at the merge base. Each report whose review file changed goes
    through `judge`, as release reads it, so a review that does not apply,
    including one with a row a reviewer added for a cell not under review,
    gets its message, and each cell left open, publisher discrepancies
    included, gets its own.

    Args:
        base: The branch the pull request merges into.
        repo: The checkout whose data (manifest, ledger, cache, review files
            and gazetteer) is checked.

    Returns:
        One message per problem: a broken rule, release raising, an upload
        released at the merge base that would no longer be released or
        superseded, a review that does not apply, a cell still open, or an
        added row for a cell not under review.
        Empty when the pull request passes.
    """
    diff = check_diff(base=base, repo=repo)
    if diff.errors:
        return diff.errors
    gazetteer_path = _in(repo, GAZETTEER_PATH)
    try:
        gazetteer = load_gazetteer(gazetteer_path, cod_ab_path=_in(repo, COD_AB_PATH))
    except ValueError as e:
        return [f"{gazetteer_path.relative_to(repo)}: {e}"]

    errors = _check_release(repo, merge_base=diff.merge_base, gazetteer=gazetteer)
    cache = _in(repo, CACHE_DIR)
    for path in diff.reviews:
        name = path.relative_to(repo).as_posix()
        sha256 = next((r["sha256"] for r in read_review(path) if r["reason"]), None)
        records = read_records(sha256, root=cache)
        if not records.complete:
            errors.append(f"{name}: no cached extraction for {sha256}")
            continue
        verdict = judge(records, gazetteer=gazetteer, review_file=path)
        if verdict.review_error is not None:
            errors.append(f"{name}: {verdict.review_error}")
            continue
        errors += [f"{name}: {_open_message(f)}" for f in verdict.open_flags]
        _log_discrepancies(name, verdict)
    return errors


def check_release(*, base: str = "origin/main", repo: Path = ROOT) -> list[str]:
    """Check that this code still releases what the merge base released.

    CI runs it on every pull request with the pull request's own code, so a
    change to matching, arbitration, the text layer or reconcile that would
    hold a released upload fails there, before release on main raises. The
    review check runs the base branch's code and cannot see such a change.

    Args:
        base: The branch the pull request merges into.
        repo: The checkout whose data is checked.

    Returns:
        One message per problem, as `_check_release` finds them; empty when
        release would succeed.
    """
    merge_base = git(repo, "merge-base", base, "HEAD")
    gazetteer_path = _in(repo, GAZETTEER_PATH)
    try:
        gazetteer = load_gazetteer(gazetteer_path, cod_ab_path=_in(repo, COD_AB_PATH))
    except ValueError as e:
        return [f"{gazetteer_path.relative_to(repo)}: {e}"]
    return _check_release(repo, merge_base=merge_base, gazetteer=gazetteer)


def _check_release(repo: Path, *, merge_base: str, gazetteer: Gazetteer) -> list[str]:
    """What would stop release on the working tree of `repo`.

    Release raising, or an upload `released` in the merge base's ledger that
    would be neither released nor superseded.
    """
    base = _base_ledger(repo, merge_base)
    try:
        result = release(
            read_manifest(repo=repo),
            read_ledger(repo=repo),
            gazetteer=gazetteer,
            now=datetime.now(UTC).isoformat(timespec="seconds"),
            repo=repo,
        )
    except ValueError as e:
        return [f"Release would fail: {e}"]

    errors: list[str] = []
    for key, row in sorted(base.items()):
        after = result.ledger.get(key)
        status = "dropped from the ledger" if after is None else after.status
        if row.status == "released" and status not in ("released", "superseded"):
            errors.append(
                f"{row.report_date} upload (media {key[0]}, modified {key[1]}) "
                f"was released and would now be {status}"
            )
    released = {r.report_date for r in base.values() if r.status == "released"}
    try:
        check_outputs(result, previous_dates=released)
    except ValueError as e:
        errors.append(f"Release would fail: {e}")
    return errors


def _base_ledger(repo: Path, merge_base: str) -> Ledger:
    """The ledger committed at `merge_base`; empty if it had none."""
    path = STATUS_PATH.relative_to(ROOT).as_posix()
    if not git(repo, "ls-tree", "--name-only", merge_base, "--", path):
        return {}
    return _parse_ledger(git(repo, "show", f"{merge_base}:{path}").encode())


def _open_message(flag: Flag) -> str:
    """What a reviewer must do about a cell still open."""
    if flag.field is None:
        return (
            f"{describe(flag.key)} rows are missing; add one row per cell under "
            "the row with an empty field"
        )
    cell = f"{describe(flag.key)} {flag.field}"
    if flag.reason == "sum_mismatch":
        return (
            f"{cell} is open (sum_mismatch): the table sums do not hold with the "
            "values typed; check them against the PDF"
        )
    return f"{cell} is open ({flag.reason}): type the value printed in the PDF"


# Command line


def summarise_extract(result: Extracted, *, called: bool) -> list[str]:
    """Lines describing what an extract run did, or would do."""
    if not called:
        return [
            f"Extract: would extract {len(result.tried)} uploads; API keys not "
            "set, so nothing was called"
        ]
    done = len(result.tried) - len(result.failed)
    return [
        f"Extract: {len(result.tried)} uploads lacked records; {done} complete, "
        f"{len(result.failed)} pending"
    ]


def summarise_release(
    result: Release, plan: IssuePlan, ledger: Ledger, *, dry_run: bool, gh_ran: bool
) -> list[str]:
    """Lines describing what a release run did, or would do.

    `gh_ran` is False when `gh` was skipped outside GitHub Actions. The
    issues it would have opened and closed are then reported as skipped.
    """
    counts = {
        s: sum(r.status == s for r in ledger.values())
        for s in ("released", "held", "pending", "superseded")
    }
    write = "Would write" if dry_run else "Wrote"
    if dry_run:
        open_, close = "Would open", "Would close"
    elif gh_ran:
        open_, close = "Opened", "Closed"
    else:
        open_, close = "Skipped opening", "Skipped closing"
    skipped = "" if dry_run or gh_ran else " (gh runs only inside GitHub Actions)"
    lines = [
        "Release: " + ", ".join(f"{n} {s}" for s, n in counts.items()),
        f"{write} {result.by_zone.height} by-zone rows and "
        f"{result.headline.height} headline rows for {len(result.published)} dates",
    ]
    if result.replaced:
        dates = ", ".join(str(d) for d in sorted(result.replaced))
        lines.append(
            f"{'Would drop' if dry_run else 'Dropped'} {dates} from the outputs: "
            "INSP replaced the upload with a report of another date"
        )
    lines += [
        f"{write} review file {_relative(p)} ({len(rows)} cells)"
        for p, rows in result.reviews.items()
    ]
    lines += [
        f"{write} {len(rows)} open cells to the end of {_relative(p)}"
        for p, rows in result.appended.items()
    ]
    for keys, what in ((plan.held, "held reports"), (plan.stale, "pending uploads")):
        if keys:
            dates = ", ".join(str(ledger[k].report_date) for k in keys)
            lines.append(f"{open_} an issue for {len(keys)} {what}: {dates}{skipped}")
    lines += [f"{close} issue #{n}{skipped}" for n in plan.close]
    return lines


type Command = Literal["extract", "release"]


def run(
    command: Command | None,
    *,
    now: str,
    report_date: date | None = None,
    dry_run: bool = False,
) -> list[str]:
    """Run extract, release, or both, and describe what was done.

    Args:
        command: One step, or None for both.
        now: UTC timestamp of the run, ISO 8601.
        report_date: Extract only this date.
        dry_run: Write no output, ledger or review file, and open no issue.
            Extract still caches what it fetches, and calls nothing unless
            both API keys are set.

    Returns:
        Summary lines.

    Raises:
        ValueError: If the outputs would repeat a key or lose a date
            released before; nothing is written.
    """
    gazetteer = load_gazetteer(GAZETTEER_PATH)
    manifest = read_manifest()
    ledger = read_ledger()
    lines: list[str] = []

    if command in (None, "extract"):
        call = not dry_run or all(
            os.environ.get(m.API_KEY_ENV) for m in (gemini, mistral)
        )
        extracted = extract(
            manifest,
            ledger,
            gazetteer=gazetteer,
            now=now,
            report_date=report_date,
            call=call,
        )
        ledger = extracted.ledger
        if not dry_run:
            write_ledger(ledger)
        lines += summarise_extract(extracted, called=call)
    if command == "extract":
        return lines

    result = release(manifest, ledger, gazetteer=gazetteer, now=now)
    check_outputs(result, previous_dates=previous_dates())
    open_now = open_issues(dry_run=dry_run)
    after, plan = plan_issues(
        ledger,
        result.ledger,
        today=datetime.fromisoformat(now).date(),
        open_numbers=open_now,
    )
    after = handle_issues(result, plan, after, open_now=open_now or {}, dry_run=dry_run)
    if not dry_run:
        write_release(result, after)
    return lines + summarise_release(
        result, plan, after, dry_run=dry_run, gh_ran=open_now is not None
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return 1 when the review check fails."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command",
        nargs="?",
        choices=("extract", "release", "check", "check-release"),
        help="default: extract then release; check tests a review pull request, "
        "check-release that a pull request's code still releases what main did",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="write no output, ledger or review file and open no issue; extract "
        "still caches what it fetches, and calls nothing without both API keys",
    )
    parser.add_argument(
        "--report-date",
        type=date.fromisoformat,
        help="extract only this date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--base", default="origin/main", help="branch a review pull request merges into"
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=ROOT,
        help="checkout whose data the check reads (default: this one)",
    )
    args = parser.parse_args(argv)
    if args.command in ("check", "check-release"):
        check, passed = (
            (check_review, "Review check passed: the report would be released.")
            if args.command == "check"
            else (check_release, "Release check passed: release would succeed.")
        )
        try:
            errors = check(base=args.base, repo=args.repo.resolve())
        except subprocess.CalledProcessError as e:
            print(
                f"git {' '.join(e.cmd[GIT_CMD_PREFIX_LEN:])} failed: {e.stderr.strip()}",
                file=sys.stderr,
            )
            return 1
        for error in errors:
            print(error, file=sys.stderr)
        if errors:
            print(f"{len(errors)} problems; fix them and push again.", file=sys.stderr)
            return 1
        print(passed)
        return 0

    lines = run(
        args.command,
        now=datetime.now(UTC).isoformat(timespec="seconds"),
        report_date=args.report_date,
        dry_run=args.dry_run,
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
