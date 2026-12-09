"""Tests for review files, issues, applying a review and the PR check."""

import csv
import json
import re
import shutil
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from ebola_2026_outbreak import drc_2026_sitrep_review as review
from ebola_2026_outbreak import drc_2026_sitreps_extract as ex
from ebola_2026_outbreak.drc_2026_sitrep_review import (
    HeldReport,
    ReviewError,
    ReviewRow,
    apply,
    issue_body,
    parse_value,
    read_review,
    review_rows,
    write_review,
)
from ebola_2026_outbreak.drc_2026_sitrep_schema import (
    CACHE_DIR,
    COD_AB_PATH,
    FIELDS,
    GAZETTEER_PATH,
    REVIEW_DIR,
    Flag,
    Gazetteer,
    ModelResult,
    RowKey,
    Section,
    Status,
    TextRow,
    Values,
    load_gazetteer,
    normalise,
    write_model_result,
    write_words,
)
from ebola_2026_outbreak.drc_2026_sitrep_textlayer import read_rows
from ebola_2026_outbreak.drc_2026_sitrep_validate import check_sums, reconcile
from ebola_2026_outbreak.drc_2026_sitreps_download import (
    MANIFEST_PATH,
    MANIFEST_SCHEMA,
    ROOT,
)

SHA = "ab" * 32
DATE = "2026-10-14"
PDF = "https://example.org/SitRep_152.pdf"

KPIS = RowKey("kpis", "", "")
TOTAL = RowKey("zone_total", "", "")
ITURI = RowKey("zone_subtotals", "Ituri", "")
ITURI_PROVINCE = RowKey("provinces", "Ituri", "")
A = RowKey("zones", "Ituri", "A")
B = RowKey("zones", "Ituri", "B")

SUBTOTAL: Values = {
    "cum_confirmed": 30,
    "cum_deaths": 7,
    "cfr_pct": 23.3,
    "new_confirmed": 1,
    "community_deaths": 1,
    "cte_deaths": 1,
    "total_deaths_day": 2,
}
# A consistent report: one province of two zones, with a blank.
TRUTH: dict[RowKey, Values] = {
    KPIS: {
        "cum_confirmed": 30,
        "cum_deaths": 7,
        "cfr_pct": 23.3,
        "in_isolation": 4,
        "cum_recovered": 10,
        "contact_followup_pct": 95.0,
    },
    ITURI_PROVINCE: {
        "new_confirmed": 1,
        "cum_confirmed": 30,
        "cum_deaths": 7,
        "cfr_pct": 23.3,
        "zs_affected": 2,
        "zs_total": 2,
    },
    ITURI: SUBTOTAL,
    TOTAL: SUBTOTAL,
    A: {
        "cum_confirmed": 10,
        "cum_deaths": 2,
        "cfr_pct": 20.0,
        "new_confirmed": 1,
        "community_deaths": None,
        "cte_deaths": 1,
        "total_deaths_day": 1,
    },
    B: {
        "cum_confirmed": 20,
        "cum_deaths": 5,
        "cfr_pct": 25.0,
        "new_confirmed": 0,
        "community_deaths": 1,
        "cte_deaths": 0,
        "total_deaths_day": 1,
    },
}


def match(text: TextRow, values: Values, section: Section) -> bool:
    """Stub matcher: the text layer "prints" the true row as JSON."""
    return text.printed == json.dumps(dict(values), sort_keys=True)


def placed(values: Values) -> dict[str, str | None]:
    """Cells placed in columns, so `match` decides; the stub ignores them."""
    return {f: None if v is None else str(v) for f, v in values.items()}


def text_layer() -> dict[RowKey, TextRow]:
    """A text layer that prints every non-KPI row of the truth."""
    return {
        key: TextRow(key, json.dumps(values, sort_keys=True), True, 3, placed(values))
        for key, values in TRUTH.items()
        if key.section != "kpis"
    }


def raw(rows: dict[RowKey, Values]) -> dict[str, Any]:
    """A model's raw extraction holding `rows`."""

    def listed(section: Section, *names: str) -> list[dict[str, Any]]:
        """The raw rows of `section`, keyed by `names`."""
        return [
            {**dict(zip(names, key[1:], strict=False)), **values}
            for key, values in rows.items()
            if key.section == section
        ]

    return {
        "sitrep_no": 152,
        "report_date": DATE,
        "kpis": rows.get(KPIS),
        "zone_total": rows.get(TOTAL),
        "provinces": listed("provinces", "province"),
        "zone_subtotals": listed("zone_subtotals", "province"),
        "zones": listed("zones", "province", "zone"),
    }


def write_gazetteer(path: Path, rows: str = "Ituri,A,\nIturi,B,\n") -> Path:
    """Write a zone gazetteer CSV holding `rows` and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("province,zone,aliases\n" + rows)
    return path


@pytest.fixture
def gazetteer(tmp_path: Path) -> Gazetteer:
    """The gazetteer loaded from a two-zone CSV."""
    return load_gazetteer(write_gazetteer(tmp_path / "zones.csv"))


def row(
    key: RowKey, field: str, value: str, reason: str = "text_mismatch"
) -> ReviewRow:
    """A review row for `key` holding `value` for `field`."""
    return {
        "report_date": DATE,
        "sha256": SHA,
        "section": key.section,
        "province": key.province,
        "zone": key.zone,
        "field": field,
        "page": 3,
        "pdf_url": f"{PDF}#page=3",
        "reason": reason,
        "reviewed_value": value,
    }


@contextmanager
def refused(code: str) -> Iterator[pytest.ExceptionInfo[ReviewError]]:
    """Expect a `ReviewError` with `code`."""
    with pytest.raises(ReviewError) as e:
        yield e
    assert e.value.code == code, e.value


# Review files


def test_review_rows_round_trip(tmp_path: Path) -> None:
    flags = [
        Flag(A, "cum_deaths", "text_mismatch", 4),
        Flag(KPIS, "in_isolation", "models_disagree"),
        Flag(ITURI, "cum_deaths", "sum_mismatch"),
        Flag(A, "cum_deaths", "sum_mismatch"),
        Flag(RowKey("provinces", "", ""), None, "section_missing"),
    ]
    rows = review_rows(
        flags, report_date=DATE, sha256=SHA, pdf_url=PDF, text_rows=text_layer()
    )

    cells = [
        (r["section"], r["zone"], r["field"], r["page"], r["pdf_url"]) for r in rows
    ]
    assert cells == [
        ("kpis", "", "in_isolation", None, PDF),
        ("provinces", "", "", None, PDF),
        ("zone_subtotals", "", "cum_deaths", 3, f"{PDF}#page=3"),
        ("zones", "A", "cum_deaths", 4, f"{PDF}#page=4"),
    ]
    assert rows[3]["reason"] == "text_mismatch"
    assert all(r["reviewed_value"] == "" for r in rows)
    assert read_review(write_review(tmp_path / "r.csv", rows)) == rows


WORDS = Path(__file__).parent / "fixtures" / "sitrep_words"


def test_review_rows_follow_the_printed_report() -> None:
    """SitRep 96 prints provinces by caseload, each zone-table subtotal above
    its zones, and "Nouveaux cas" as the province summary's last column."""
    text_rows = read_rows(WORDS / "SitRep_096.json", load_gazetteer())
    located = [k for k, t in text_rows.items() if t.located and t.cells]
    flags = [
        Flag(k, f, "text_mismatch")
        for k in reversed(located)
        for f in FIELDS[k.section]
    ]

    rows = review_rows(
        flags, report_date=DATE, sha256=SHA, pdf_url=PDF, text_rows=text_rows
    )

    keys = list(dict.fromkeys((r["section"], r["province"], r["zone"]) for r in rows))
    provinces = [p for s, p, _ in keys if s == "provinces"]
    assert provinces[:6] == [
        "Ituri", "Nord-Kivu", "Haut-Uélé", "Tshopo", "Sud-Kivu", "Bas-Uélé"
    ]  # fmt: skip
    zone_table = [k for k in keys if k[0] != "provinces"]
    assert zone_table[:3] == [
        ("zone_subtotals", "Ituri", ""),
        ("zones", "Ituri", "Adja"),
        ("zones", "Ituri", "Aru"),
    ]
    assert zone_table[-1] == ("zone_total", "", "")
    ituri = [r["field"] for r in rows if r["section"] == "provinces"][:6]
    assert ituri == [
        "cum_confirmed", "cum_deaths", "cfr_pct", "zs_affected", "zs_total",
        "new_confirmed",
    ]  # fmt: skip


def test_review_rows_place_unlocated_rows_by_province() -> None:
    """An unlocated zone follows its province's last printed row, a zone of
    an unprinted province precedes the Total row, and a section placeholder
    leads its table."""
    nord_kivu = RowKey("zone_subtotals", "Nord-Kivu", "")
    new_zone = RowKey("zones", "Ituri", "Zzz")
    stray = RowKey("zones", "Tshopo", "Yyy")
    at = {ITURI: 100.0, A: 110.0, nord_kivu: 120.0, TOTAL: 130.0}
    text_rows = {k: TextRow(k, "", True, 2, None, top) for k, top in at.items()}
    flags = [
        Flag(k, "cum_deaths", "text_mismatch")
        for k in (TOTAL, stray, nord_kivu, new_zone, A, ITURI)
    ]
    flags.append(Flag(RowKey("zones", "", ""), None, "section_missing"))

    rows = review_rows(
        flags, report_date=DATE, sha256=SHA, pdf_url=PDF, text_rows=text_rows
    )

    assert [(r["province"], r["zone"]) for r in rows] == [
        ("", ""),
        ("Ituri", ""),
        ("Ituri", "A"),
        ("Ituri", "Zzz"),
        ("Nord-Kivu", ""),
        ("Tshopo", "Yyy"),
        ("", ""),
    ]


def test_review_rows_put_unprinted_fields_after_printed_ones() -> None:
    """A field the row's placed cells lack follows the printed columns."""
    cells = {"cum_deaths": "4", "cum_confirmed": "10"}
    text_rows = {A: TextRow(A, "", True, 2, cells, 100.0)}
    flags = [
        Flag(A, f, "text_mismatch") for f in ("cfr_pct", "cum_confirmed", "cum_deaths")
    ]

    rows = review_rows(
        flags, report_date=DATE, sha256=SHA, pdf_url=PDF, text_rows=text_rows
    )

    assert [r["field"] for r in rows] == ["cum_deaths", "cum_confirmed", "cfr_pct"]


@pytest.mark.parametrize(
    ("text", "field", "value"),
    [
        ("12", "cum_confirmed", 12),
        ("0", "cum_confirmed", 0),
        ("48.3", "cfr_pct", 48.3),
        ("48", "cfr_pct", 48.0),
        ("blank", "cum_deaths", None),
        ("Blank", "cfr_pct", None),
    ],
)
def test_parse_value(text: str, field: str, value: float | None) -> None:
    parsed = parse_value(text, field)
    assert parsed == value
    assert type(parsed) is type(value)


@pytest.mark.parametrize(
    ("text", "field", "code"),
    [
        ("48,3", "cfr_pct", "bad_value"),
        ("1 234", "cum_confirmed", "bad_value"),
        ("12.0", "cum_confirmed", "bad_value"),
        ("-1", "cum_confirmed", "bad_value"),
        ("NA", "cum_deaths", "bad_value"),
        ("absent", "cum_deaths", "absent_misused"),
    ],
)
def test_parse_value_rejects(text: str, field: str, code: str) -> None:
    with refused(code):
        parse_value(text, field)


@pytest.mark.parametrize(
    ("tail", "code"),
    [
        pytest.param(",two", "bad_value", id="not-a-number"),
        # Unquoted, a comma splits the value into an extra field.
        pytest.param(",48,3", "row_width", id="decimal-comma"),
        pytest.param(",1,234", "row_width", id="thousands-comma"),
        pytest.param("", "row_width", id="short-row"),
    ],
)
def test_read_review_names_the_bad_line(tmp_path: Path, tail: str, code: str) -> None:
    path = write_review(
        tmp_path / "r.csv",
        [row(A, "cum_confirmed", "10"), row(A, "cum_deaths", "X")],
    )
    path.write_text(path.read_text().replace(",X\n", f"{tail}\n"))
    with refused(code) as e:
        read_review(path)
    assert str(e.value).startswith("r.csv line 3: ")


# Applying a review


@pytest.mark.parametrize(
    "reason",
    [
        "models_disagree",
        "text_mismatch",
        "row_not_located",
        "duplicate_row",
        "sum_mismatch",
        "wrong_province",
    ],
)
def test_apply_sets_and_verifies_the_cell(reason: str, gazetteer) -> None:
    accepted = {**TRUTH, A: {"cum_confirmed": 99}}
    values, verified = apply(
        accepted,
        [row(A, "cum_confirmed", "10", reason), row(A, "community_deaths", "blank")],
        gazetteer=gazetteer,
    )
    assert values[A] == {"cum_confirmed": 10, "community_deaths": None}
    assert verified == {(A, "cum_confirmed"), (A, "community_deaths")}
    assert accepted[A] == {"cum_confirmed": 99}


def test_apply_creates_a_missing_row_and_skips_unfilled(gazetteer) -> None:
    accepted = {k: v for k, v in TRUTH.items() if k != KPIS}
    review_ = [
        row(KPIS, "cum_confirmed", "30", "section_missing"),
        row(KPIS, "cum_deaths", "", "section_missing"),
        row(RowKey("zones", "Ituri", ""), "", "", "section_missing"),
    ]
    values, verified = apply(accepted, review_, gazetteer=gazetteer)
    assert values[KPIS] == {"cum_confirmed": 30}
    assert verified == {(KPIS, "cum_confirmed")}


def test_added_rows_need_a_known_name(tmp_path: Path, gazetteer) -> None:
    typed = row(A, "cum_deaths", "2", "")
    other = row(RowKey("zones", "Nord-Kivu", "D"), "cum_deaths", "", "")

    values, verified = apply({}, [typed], gazetteer=gazetteer)
    assert values == {A: {"cum_deaths": 2}}
    assert verified == {(A, "cum_deaths")}
    review.check_added([typed], gazetteer=gazetteer)
    with refused("not_in_gazetteer"):
        review.check_added([typed, other], gazetteer=gazetteer)
    placeholder = row(RowKey("zones", "Ituri", ""), "", "12", "section_missing")
    path = write_review(tmp_path / "r.csv", [placeholder])
    with refused("bad_placeholder"):
        read_review(path)


def test_added_row_under_another_province_is_refused(gazetteer) -> None:
    # The gazetteer files A under Ituri. Flagged, the row moves there; typed
    # in by the reviewer, it is a mistake.
    misfiled = RowKey("zones", "Tshopo", "A")
    typed = row(misfiled, "cum_deaths", "2", "")
    with refused("wrong_province"):
        review.check_added([typed], gazetteer=gazetteer)
    with refused("wrong_province"):
        apply(TRUTH, [typed], gazetteer=gazetteer)

    # A spelling of the right province is the same row.
    spelled = row(RowKey("zones", "ITURI", "A"), "cum_deaths", "2", "")
    review.check_added([spelled], gazetteer=gazetteer)
    values, verified = apply({}, [spelled], gazetteer=gazetteer)
    assert (values, verified) == ({A: {"cum_deaths": 2}}, {(A, "cum_deaths")})


def test_apply_moves_a_zone_to_the_gazetteer_province(gazetteer) -> None:
    printed = RowKey("zones", "Nord-Kivu", "A")
    values, verified = apply(
        TRUTH, [row(printed, "cum_deaths", "2", "wrong_province")], gazetteer=gazetteer
    )
    assert verified == {(A, "cum_deaths")}
    assert printed not in values


def test_apply_resolves_an_unknown_name_after_an_alias(tmp_path: Path) -> None:
    printed = RowKey("zones", "Ituri", "Bee")
    reviewed = [row(printed, f, "1", "unknown_name") for f in ("new_confirmed",)]
    before = load_gazetteer(write_gazetteer(tmp_path / "before.csv"))
    with refused("not_in_gazetteer"):
        apply(TRUTH, reviewed, gazetteer=before)

    after = load_gazetteer(
        write_gazetteer(tmp_path / "after.csv", "Ituri,A,\nIturi,B,Bee|Bé\n")
    )
    values, verified = apply(TRUTH, reviewed, gazetteer=after)
    assert verified == {(B, "new_confirmed")}
    assert values[B]["new_confirmed"] == 1
    assert printed not in values


def test_apply_drops_a_row_dismissed_as_absent(gazetteer) -> None:
    garbled = RowKey("zones", "Ituri", "Xyz")
    accepted = {**TRUTH, garbled: {}}
    dismiss = [row(garbled, f, "absent", "unknown_name") for f in FIELDS["zones"]]

    values, verified = apply(accepted, dismiss, gazetteer=gazetteer)
    assert values == TRUTH
    assert verified == set()

    with refused("absent_and_valued"):
        apply(
            accepted,
            [*dismiss[1:], row(garbled, "cum_confirmed", "1")],
            gazetteer=gazetteer,
        )
    real = [row(A, "cum_deaths", "absent", "unknown_name")]
    with refused("absent_real_zone"):
        apply(TRUTH, real, gazetteer=gazetteer)
    duplicate = [row(A, "cum_deaths", "absent", "duplicate_row")]
    with refused("absent_misused"):
        apply(TRUTH, duplicate, gazetteer=gazetteer)


def test_a_new_zone_one_model_reads_off_the_table_is_dismissed_as_absent(
    gazetteer,
) -> None:
    # Komanda is an Ituri zone only COD-AB lists. One model returns it, the
    # page prints the name, but the text layer locates no row for it.
    komanda = RowKey("zones", "Ituri", "Komanda")
    gemini = normalise(raw({**TRUTH, komanda: TRUTH[A]}), gazetteer)
    assert gemini.new_zones == {komanda}
    reconciled = reconcile(
        gemini,
        normalise(raw(TRUTH), gazetteer),
        text_layer(),
        match=match,
        printed_labels=lambda names: set(names),
    )
    assert reconciled.flags == [
        Flag(komanda, f, "unknown_name") for f in FIELDS["zones"]
    ]

    dismiss = [row(komanda, f, "absent", "unknown_name") for f in FIELDS["zones"]]
    values, verified = apply(reconciled.accepted, dismiss, gazetteer=gazetteer)
    assert values == TRUTH
    assert verified == set()


def test_apply_rejects_a_cell_reviewed_twice_differently(gazetteer) -> None:
    with refused("reviewed_twice"):
        apply(
            TRUTH,
            [row(A, "cum_deaths", "2"), row(A, "cum_deaths", "3")],
            gazetteer=gazetteer,
        )


# Issues


def test_issue_body() -> None:
    held = [
        HeldReport(
            DATE, SHA, 8, "data/review/drc_2026/2026-10-14_abababab.csv", PDF, 6
        ),
        HeldReport(
            "2026-10-15", "cd" * 32, 1, "data/review/x.csv", "https://x/2.pdf", 0
        ),
    ]
    body = issue_body(held, run_url="https://github.com/o/r/actions/runs/1")

    assert body.startswith("@mharoruiz:")
    assert f"| {DATE} | 8 | `data/review/drc_2026/2026-10-14_abababab.csv` |" in body
    assert "[PDF](https://x/2.pdf)" in body
    assert "`Refs #N`" in body
    assert "Do not write `Closes`" in body
    assert "aliases" in body
    assert "https://github.com/o/r/actions/runs/1" in body
    assert f"- {DATE}: 6 rows `text_unread`" in body
    assert "- 2026-10-15:" not in body
    no_unread = issue_body(held[1:], run_url="https://github.com/o/r/actions/runs/1")
    assert "text_unread" not in no_unread


@pytest.fixture
def gh_calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Stub `gh` and record every call with its issue body."""
    calls: list[list[str]] = []

    def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        """Record a `gh` call and answer with an issue URL."""
        assert kwargs.get("shell") is not True
        body = args[args.index("--body-file") + 1] if "--body-file" in args else None
        calls.append([*args, Path(body).read_text() if body else ""])
        return subprocess.CompletedProcess(
            args, 0, "https://github.com/o/r/issues/42\n"
        )

    monkeypatch.setattr(review.subprocess, "run", run)
    return calls


@pytest.mark.parametrize(("actions", "dry_run"), [(False, False), (True, True)])
def test_gh_is_skipped_outside_actions_or_in_dry_run(
    gh_calls: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
    actions: bool,
    dry_run: bool,
) -> None:
    if actions:
        monkeypatch.setenv("GITHUB_ACTIONS", "true")

    assert review.create_issue(title="t", body="b", dry_run=dry_run) is None
    assert review.open_issues(dry_run=dry_run) is None
    review.comment_issue(1, body="b", dry_run=dry_run)
    review.close_issue(1, comment="c", dry_run=dry_run)
    assert gh_calls == []


def test_gh_runs_in_actions(
    gh_calls: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    body = '$(rm -rf /) `x` "quoted"'

    assert review.create_issue(title="Review; echo", body=body) == 42
    review.close_issue(42, comment="Released.")

    assert [c[:3] for c in gh_calls] == [
        ["gh", "label", "create"],
        ["gh", "issue", "create"],
        ["gh", "issue", "comment"],
        ["gh", "issue", "close"],
    ]
    assert "--force" in gh_calls[0]
    assert gh_calls[1][3:7] == ["--title", "Review; echo", "--label", review.LABEL]
    assert gh_calls[1][-1] == body
    assert gh_calls[2][-1] == "Released."


# Pull request check (drc_2026_sitreps_extract.py check)


@pytest.fixture
def check_pr(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path], list[str]]:
    """Run the review check on a repository, reading the stub text layer."""
    monkeypatch.setattr(ex, "MATCH", match)
    monkeypatch.setattr(ex, "read_rows", lambda words, gazetteer: text_layer())

    def run(repo: Path) -> list[str]:
        """Run the review check on `repo`."""
        return ex.check_review(base="HEAD", repo=repo)

    return run


def git(repo: Path, *args: str) -> None:
    """Run a git command in `repo`."""
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def make_repo(
    tmp_path: Path,
    gemini: dict[RowKey, Values],
    mistral: dict[RowKey, Values],
    *,
    status: Status = "held",
) -> tuple[Path, Path]:
    """A repository holding one report in its manifest and ledger.

    The report has its cache, the gazetteer and, if anything is flagged, its
    review file.
    """
    repo = tmp_path / "repo"
    manifest = repo / MANIFEST_PATH.relative_to(ROOT)
    manifest.parent.mkdir(parents=True)
    upload = {
        "report_date": date.fromisoformat(DATE),
        "sitrep_number": 152,
        "is_latest": True,
        "media_id": 1,
        "modified": "t1",
        "source_url": PDF,
    }
    pl.DataFrame(
        [{c: upload.get(c) for c in MANIFEST_SCHEMA}], schema=MANIFEST_SCHEMA
    ).write_csv(manifest)
    ledger = ex.LedgerRow(date.fromisoformat(DATE), 1, "t1", SHA, status, *[None] * 7)
    ex.ledger_frame({(1, "t1"): ledger}).write_csv(
        repo / ex.STATUS_PATH.relative_to(ROOT)
    )
    cache = repo / CACHE_DIR.relative_to(ROOT)
    gazetteer_path = write_gazetteer(repo / GAZETTEER_PATH.relative_to(ROOT))
    shutil.copy(COD_AB_PATH, repo / COD_AB_PATH.relative_to(ROOT))
    gazetteer = load_gazetteer(gazetteer_path)
    for name, rows in (("gemini", gemini), ("mistral", mistral)):
        result = ModelResult(raw(rows), name, name, {}, "2026-10-15T12:00:00Z", {})
        write_model_result(SHA, name, result, root=cache)
    # The check reads the stub text layer in place of these words.
    words = tmp_path / "words.json"
    words.write_text("{}\n")
    write_words(SHA, words, root=cache)
    (repo / "README.md").write_text("Readme\n")

    reconciled = reconcile(
        normalise(raw(gemini), gazetteer),
        normalise(raw(mistral), gazetteer),
        text_layer(),
        match=match,
        printed_labels=lambda names: set(),
    )
    sum_flags, _ = check_sums(reconciled.accepted, set())
    path = review.review_path(DATE, SHA, root=repo / REVIEW_DIR.relative_to(ROOT))
    if flags := [*reconciled.flags, *sum_flags]:
        write_review(
            path,
            review_rows(
                flags,
                report_date=DATE,
                sha256=SHA,
                pdf_url=PDF,
                text_rows=text_layer(),
            ),
        )

    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "held")
    return repo, path


def printed(value: float | None) -> str:
    """A cell value as printed, with a missing value as `blank`."""
    return "blank" if value is None else str(value)


def fill(path: Path, **overrides: str) -> None:
    """Fill empty cells from the truth and mark placeholders done.

    `overrides` maps zone_field to the text to type instead.
    """
    rows = read_review(path)
    for r in rows:
        cell = f"{r['zone']}_{r['field']}"
        if not r["field"]:
            r["reviewed_value"] = review.DONE
        elif cell in overrides or not r["reviewed_value"]:
            key = RowKey(r["section"], r["province"], r["zone"])
            r["reviewed_value"] = (
                overrides[cell]
                if cell in overrides
                else printed(TRUTH[key][r["field"]])
            )
    write_review(path, rows)


def wrong_twice() -> tuple[dict[RowKey, Values], dict[RowKey, Values]]:
    """Both models misread zone A's deaths; the models disagree on one KPI."""
    gemini = {**TRUTH, A: {**TRUTH[A], "cum_deaths": 3}}
    mistral = {**gemini, KPIS: {**TRUTH[KPIS], "in_isolation": 5}}
    return gemini, mistral


def test_check_passes_a_filled_review(tmp_path: Path, check_pr: Any) -> None:
    repo, path = make_repo(tmp_path, *wrong_twice())
    assert len(read_review(path)) == 8
    fill(path)
    assert check_pr(repo) == []


def added(key: RowKey, printed_as: RowKey | None = None) -> list[ReviewRow]:
    """The rows a reviewer types in for a missing row, as `printed_as`."""
    return [
        {
            **row(printed_as or key, f, printed(v), ""),
            "report_date": "",
            "sha256": "",
            "page": None,
            "pdf_url": "",
        }
        for f, v in TRUTH[key].items()
    ]


def test_check_passes_rows_added_for_cells_a_sum_opens(
    tmp_path: Path, check_pr: Any
) -> None:
    repo, path = make_repo(tmp_path, *wrong_twice())
    # The PDF prints 11 cases for A. Typing that in runs the Ituri subtotal
    # sum, which fails and opens cells the review file has no row for.
    fill(path, A_cum_confirmed="11")
    assert [e.split(": ", 1)[1].split(" is open")[0] for e in check_pr(repo)] == [
        "zone_subtotals / Ituri cum_confirmed",
        "zones / Ituri / B cum_confirmed",
    ]

    # The reviewer adds rows for them in the same pull request.
    write_review(
        path,
        [
            *read_review(path),
            row(ITURI, "cum_confirmed", "30", ""),
            row(B, "cum_confirmed", "20", ""),
        ],
    )
    assert check_pr(repo) == []
    cache = repo / CACHE_DIR.relative_to(ROOT)
    verdict = ex.judge(
        ex.read_records(SHA, root=cache),
        gazetteer=load_gazetteer(repo / GAZETTEER_PATH.relative_to(ROOT)),
        review_file=path,
    )
    assert verdict.review_error is None
    assert verdict.releasable
    # Released as printed: the subtotal sum, and A's CFR (2 of 11 is not 20.0).
    assert {(d.key, d.field) for d in verdict.discrepancies} == {
        (ITURI, "cum_confirmed"),
        (A, "cfr_pct"),
    }


@pytest.mark.parametrize(
    ("missing", "placeholders", "typed"),
    [
        pytest.param(
            [ITURI_PROVINCE],
            [("provinces", "")],
            added(ITURI_PROVINCE),
            id="whole-section",
        ),
        pytest.param(
            [A, B],
            # With no zone rows at all, the section is missing too.
            [("zones", ""), ("zones", "Ituri")],
            # B typed as printed, under a spelling the PR adds as an alias.
            [*added(A), *added(B, RowKey("zones", "Ituri", "Bee"))],
            id="province-zones-with-alias",
        ),
        pytest.param(
            [A, B],
            [("zones", ""), ("zones", "Ituri")],
            # The province typed as spelled, answering the Ituri placeholder.
            [
                *added(A, RowKey("zones", "ITURI", "A")),
                *added(B, RowKey("zones", "ITURI", "B")),
            ],
            id="province-zones-spelled",
        ),
    ],
)
def test_check_passes_a_section_typed_in(
    tmp_path: Path,
    missing: list[RowKey],
    placeholders: list[tuple[str, str]],
    typed: list[ReviewRow],
    check_pr: Any,
) -> None:
    without = {k: v for k, v in TRUTH.items() if k not in missing}
    repo, path = make_repo(tmp_path, without, without)
    rows = read_review(path)
    assert [
        (r["section"], r["province"]) for r in rows if not r["field"]
    ] == placeholders
    gazetteer = repo / GAZETTEER_PATH.relative_to(ROOT)
    write_gazetteer(gazetteer, "Ituri,A,\nIturi,B,Bee\n")

    write_review(path, [*rows, *typed])
    assert check_pr(repo) == []


def test_check_passes_a_missing_row_filled_field_by_field(
    tmp_path: Path, check_pr: Any
) -> None:
    without = {k: v for k, v in TRUTH.items() if k != TOTAL}
    repo, path = make_repo(tmp_path, without, without)
    rows = read_review(path)
    assert {(r["section"], r["reason"]) for r in rows} == {
        ("zone_total", "section_missing")
    }
    assert len(rows) == len(FIELDS["zone_total"])
    fill(path)
    assert check_pr(repo) == []


def test_check_passes_a_garbled_zone_dismissed_as_absent(
    tmp_path: Path, check_pr: Any
) -> None:
    gemini, mistral = wrong_twice()
    garbled = RowKey("zones", "Ituri", "Xyz")
    extra = {garbled: {**TRUTH[A], "cum_confirmed": 3}}
    repo, path = make_repo(tmp_path, {**gemini, **extra}, {**mistral, **extra})
    assert {r["reason"] for r in read_review(path) if r["zone"] == "Xyz"} == {
        "unknown_name"
    }

    fill(path, **{f"Xyz_{f}": "absent" for f in FIELDS["zones"]})
    assert check_pr(repo) == []


def edit_column(path: Path, column: str, value: str) -> None:
    """Set `column` to `value` in the first row of a review CSV."""
    with path.open() as f:
        records = list(csv.DictReader(f))
    records[0][column] = value
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=review.COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(
            lambda repo, path: fill(path, A_cum_deaths=""),
            r"zones / Ituri / A cum_deaths is open \(text_mismatch\): type the "
            r"value printed in the PDF",
            id="unfilled",
        ),
        pytest.param(
            lambda repo, path: (repo / "README.md").write_text("changed\n"),
            r"README\.md: a review pull request may change only",
            id="other-file",
        ),
        pytest.param(
            lambda repo, path: edit_column(path, "page", "9"),
            r"changed a column other than reviewed_value",
            id="other-column",
        ),
        pytest.param(
            lambda repo, path: fill(path, A_cum_confirmed="11"),
            r"zone_subtotals / Ituri cum_confirmed is open \(sum_mismatch\): the "
            r"table sums do not hold",
            id="failing-sum",
        ),
        pytest.param(
            lambda repo, path: fill(path, _in_isolation="absent"),
            r"line \d+: reviewed_value 'absent' for in_isolation is only for rows "
            r"flagged "
            r"unknown_name",
            id="absent-on-models-disagree",
        ),
        pytest.param(
            lambda repo, path: write_review(
                path, [*read_review(path), row(B, "cum_deaths", "5", "")]
            ),
            r"zones / Ituri / B cum_deaths is not a cell under review; remove the row",
            id="added-row-not-under-review",
        ),
    ],
)
def test_check_fails(tmp_path: Path, check_pr: Any, change: Any, message: str) -> None:
    repo, path = make_repo(tmp_path, *wrong_twice())
    fill(path)
    change(repo, path)
    errors = check_pr(repo)
    assert any(re.search(message, e) for e in errors), errors


def _release_status(repo: Path) -> Status:
    """The release status of `repo` at a fixed time."""
    result = ex.release(
        ex.read_manifest(repo=repo),
        ex.read_ledger(repo=repo),
        gazetteer=load_gazetteer(repo / GAZETTEER_PATH.relative_to(ROOT)),
        now="2026-10-20T12:00:00+00:00",
        repo=repo,
    )
    (row,) = result.ledger.values()
    return row.status


def test_added_row_not_under_review_holds_the_report(
    tmp_path: Path, check_pr: Any
) -> None:
    repo, path = make_repo(tmp_path, *wrong_twice())
    fill(path)
    assert (check_pr(repo), _release_status(repo)) == ([], "released")

    write_review(path, [*read_review(path), row(B, "cum_deaths", "5", "")])

    name = path.relative_to(repo).as_posix()
    assert check_pr(repo) == [
        f"{name}: zones / Ituri / B cum_deaths is not a cell under review; "
        "remove the row"
    ]
    assert _release_status(repo) == "held"


@pytest.mark.parametrize("typed", ["", "99"])
def test_check_ignores_a_row_no_longer_flagged(
    tmp_path: Path, check_pr: Any, typed: str
) -> None:
    repo, path = make_repo(tmp_path, *wrong_twice())
    # Release appended a row for a cell that is no longer flagged.
    stale = row(B, "cum_confirmed", "")
    write_review(path, [*read_review(path), stale])
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "grow")

    fill(path, B_cum_confirmed=typed)
    assert read_review(path)[-1]["reviewed_value"] == typed
    assert check_pr(repo) == []


@pytest.mark.parametrize(
    "change",
    [
        # Moving zone A to another province flags the released report's row.
        pytest.param(
            lambda repo, monkeypatch: write_gazetteer(
                repo / GAZETTEER_PATH.relative_to(ROOT), "Tshopo,A,\nIturi,B,\n"
            ),
            id="gazetteer-edit",
        ),
        # A stricter text-layer match flags every row.
        pytest.param(
            lambda repo, monkeypatch: monkeypatch.setattr(
                ex, "MATCH", lambda text, values, section: False
            ),
            id="code-change",
        ),
    ],
)
def test_check_fails_a_change_that_unreleases_a_report(
    tmp_path: Path, check_pr: Any, monkeypatch: pytest.MonkeyPatch, change: Any
) -> None:
    repo, path = make_repo(tmp_path, TRUTH, TRUTH, status="released")
    assert not path.exists()
    assert check_pr(repo) == []
    assert ex.check_release(base="HEAD", repo=repo) == []

    change(repo, monkeypatch)
    errors = ex.check_release(base="HEAD", repo=repo)
    assert check_pr(repo) == errors
    assert (
        f"{DATE} upload (media 1, modified t1) was released and would now be held"
        in errors
    )
    assert any(e.startswith("Release would fail: Dates would drop out") for e in errors)


def test_release_counts_unread_rows(
    tmp_path: Path, check_pr: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A held report's `unread` counts rows with a `text_unread` cell."""
    repo, _ = make_repo(tmp_path, TRUTH, TRUTH, status="released")
    unread = {
        k: t._replace(cells=None) if k in (A, B) else t for k, t in text_layer().items()
    }
    monkeypatch.setattr(ex, "read_rows", lambda words, gazetteer: unread)

    result = ex.release(
        ex.read_manifest(repo=repo),
        ex.read_ledger(repo=repo),
        gazetteer=load_gazetteer(repo / GAZETTEER_PATH.relative_to(ROOT)),
        now="2026-10-20T12:00:00+00:00",
        repo=repo,
    )

    (held,) = result.held.values()
    assert held.unread == 2
    assert held.cells == 2 * len(FIELDS["zones"])
