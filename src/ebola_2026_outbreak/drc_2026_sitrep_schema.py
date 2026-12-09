"""Shared contracts for extracting DRC sitreps with two models.

Each sitrep from SitRep 96 (report date 2026-08-19) onwards is read by Gemini
and by Mistral OCR, both asked for the same JSON object (`JSON_SCHEMA`) with
the same instructions (`PROMPT`). The object has five sections: the headline
indicators of page 1 (`kpis`), the province summary table (`provinces`), and
the zone table's zone rows (`zones`), province subtotal rows
(`zone_subtotals`) and Total row (`zone_total`). A blank cell is null and a
printed 0 is 0, so the two stay distinct all the way to the outputs.

`normalise` turns a model's raw object into rows keyed on
(section, province, zone). Provinces are matched with
`drc_2026_sitreps_parse.canonical_province`. Zone names are matched on a key
that drops case, accents, spaces, hyphens and punctuation, first against the
zone names and then the aliases of the gazetteer
(`data/reference/drc_2026_health_zones.csv`). The gazetteer also fixes each
zone's province, so a zone filed under another province, or a name it does
not know, flags every field of that row for review. An unknown name is
resolved by adding an alias to the gazetteer.

`load_gazetteer` adds every COD-AB zone (`data/reference/cod_ab_health_zones.csv`)
that no curated zone matches, under its COD-AB spelling, so a zone's first
cases do not make its name unknown. Such zones are the gazetteer's `unseen`
zones; `normalise` reports the rows filed under one (`Normalised.new_zones`),
and a zone only COD-AB lists never moves a row filed under another province.

Raw model responses and the words of the PDF's table pages are cached in
`data/interim/drc_2026_sitrep_extractions/<sha256>/`, keyed on the PDF's
sha256, so each upload keeps its own record. Release normalises the raw
responses and reads the rows from the words again on every run, so a
gazetteer change takes effect on the next run.
"""

import copy
import hashlib
import json
import logging
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any, Literal, NamedTuple, Self

import polars as pl

from ebola_2026_outbreak.drc_2026_sitreps_download import OUTBREAK, ROOT
from ebola_2026_outbreak.drc_2026_sitreps_parse import TOTAL, canonical_province

logger = logging.getLogger(__name__)

# First report in the current layout; zone-level extraction starts here.
ZONE_START = date(2026, 8, 19)

GAZETTEER_PATH = ROOT / "data" / "reference" / f"{OUTBREAK}_health_zones.csv"
# Province, name and P-code of every DRC health zone, written by
# `drc_health_zone_geometry`.
COD_AB_PATH = ROOT / "data" / "reference" / "cod_ab_health_zones.csv"
CACHE_DIR = ROOT / "data" / "interim" / f"{OUTBREAK}_sitrep_extractions"
REVIEW_DIR = ROOT / "data" / "review" / OUTBREAK

# Largest gap between a printed CFR and the CFR its counts give, in points.
CFR_TOLERANCE = 0.05
# Float slack on `CFR_TOLERANCE`, so a rounding tie stays in (3 / 16 is 18.75,
# printed 18.7).
CFR_EPSILON = 1e-9

# Gazetteer zone name -> COD-AB name, for the same zone spelled differently.
COD_SPELLINGS = {"Mongbwalu": "Mongbalu", "Nyankunde": "Nyakunde"}
# Health areas (aires de santé) the sitreps list as zones -> the COD-AB zone
# holding them, under which their cases are mapped. Dakwa is a health area of
# Ango in GRID3's health areas v9.0; neither COD-AB nor GRID3 has it as a zone.
# A health area is not its zone, so the gazetteer still lists Ango.
HEALTH_AREA_ZONES = {"Dakwa": "Ango"}

# Name keys (`name_key`) of the labels a Total row prints.
TOTAL_KEYS = frozenset({"total", "totalgeneral", "totalnational", "totalrdc"})

type Section = Literal["kpis", "provinces", "zone_subtotals", "zone_total", "zones"]
type Extractor = Literal["gemini", "mistral"]
type FlagReason = Literal[
    "models_disagree",
    "text_mismatch",
    "text_unread",
    "row_not_located",
    "unknown_name",
    "wrong_province",
    "duplicate_row",
    "sum_mismatch",
    "section_missing",
]
type Status = Literal["released", "held", "pending", "superseded"]
type Number = int | float
type Values = dict[str, Number | None]

SECTIONS: tuple[Section, ...] = (
    "kpis",
    "provinces",
    "zone_subtotals",
    "zone_total",
    "zones",
)
EXTRACTORS: tuple[Extractor, ...] = ("gemini", "mistral")

KPI_FIELDS = (
    "cum_confirmed",
    "cum_deaths",
    "cfr_pct",
    "in_isolation",
    "cum_recovered",
    "contact_followup_pct",
)
PROVINCE_FIELDS = (
    "new_confirmed",
    "cum_confirmed",
    "cum_deaths",
    "cfr_pct",
    "zs_affected",
    "zs_total",
)
# Columns of the zone table, shared by its zone, subtotal and Total rows.
ZONE_TABLE_FIELDS = (
    "cum_confirmed",
    "cum_deaths",
    "cfr_pct",
    "new_confirmed",
    "community_deaths",
    "cte_deaths",
    "total_deaths_day",
)
# Numeric fields of each section, in schema order. Names are not fields.
FIELDS: dict[Section, tuple[str, ...]] = {
    "kpis": KPI_FIELDS,
    "provinces": PROVINCE_FIELDS,
    "zone_subtotals": ZONE_TABLE_FIELDS,
    "zone_total": ZONE_TABLE_FIELDS,
    "zones": ZONE_TABLE_FIELDS,
}
PERCENT_FIELDS = frozenset({"cfr_pct", "contact_followup_pct"})
# Zone-table counts that add up: zones to subtotals, subtotals to Total.
COUNT_FIELDS = tuple(f for f in ZONE_TABLE_FIELDS if f not in PERCENT_FIELDS)

# `level` column of the by-zone output for each zone-table section.
LEVELS: dict[Section, str] = {
    "zones": "zone",
    "zone_subtotals": "province",
    "zone_total": "national",
}
# Output indicator labels. The first three match drc_2026_sitreps_parse.
ZONE_INDICATORS = {
    "cum_confirmed": "Cumulative confirmed cases",
    "cum_deaths": "Cumulative confirmed deaths",
    "new_confirmed": "New confirmed cases (24h)",
    "community_deaths": "Community deaths (24h)",
    "cte_deaths": "CTE deaths (24h)",
    "total_deaths_day": "Total deaths (24h)",
}
HEADLINE_INDICATORS = {
    "cum_confirmed": "Cumulative confirmed cases",
    "cum_deaths": "Cumulative confirmed deaths",
    "cfr_pct": "Case fatality rate (%)",
    "in_isolation": "Patients in isolation",
    "cum_recovered": "Cumulative recoveries",
    "contact_followup_pct": "Contacts followed up (%)",
}


class RowKey(NamedTuple):
    """One table row. `province` and `zone` are "" where they do not apply.

    `kpis` and `zone_total` rows have both empty, `provinces` and
    `zone_subtotals` rows have `zone` empty. Names are canonical, except in a
    row flagged `unknown_name`, which keeps the name as the model printed it.
    """

    section: Section
    province: str
    zone: str


class Flag(NamedTuple):
    """One value held for review.

    `field` is None only for `section_missing`, where no row exists. `page`
    is the 1-based PDF page of the row, when known.
    """

    key: RowKey
    field: str | None
    reason: FlagReason
    page: int | None = None


class Discrepancy(NamedTuple):
    """A failed sum check whose operands were all verified by a reviewer.

    The report is released as printed and the discrepancy is recorded.
    `key` is the row holding the printed figure the operands should equal.
    """

    key: RowKey
    field: str
    printed: Number | None
    computed: Number


class ModelResult(NamedTuple):
    """One model's answer for one PDF, as cached.

    Attributes:
        extraction_raw: The JSON object the model returned, before
            normalisation.
        model_id_requested: Model id sent in the request (the pin).
        model_id_returned: Model id the response reports, if any.
        usage: Token or page counts as the API reports them.
        requested_at: UTC timestamp of the request, ISO 8601.
        response: The full response body, kept for audit.
    """

    extraction_raw: dict[str, Any]
    model_id_requested: str
    model_id_returned: str | None
    usage: dict[str, Any]
    requested_at: str
    response: dict[str, Any]


class UnusableAnswer(ValueError):
    """A model answered, and the call was billed, but the answer is unusable.

    Raised for an answer that stopped early, is not a JSON object, breaks the
    schema, or names a model other than the pin. Extraction records it so
    the same call is not paid for again on every run.

    Attributes:
        model_id_requested: Model id sent in the request (the pin).
        requested_at: UTC timestamp of the request, ISO 8601.
        response: The full response body, kept for audit.
    """

    def __init__(
        self,
        message: str,
        *,
        model_id_requested: str,
        requested_at: str,
        response: dict[str, Any],
    ) -> None:
        """Keep the request metadata and response alongside the message."""
        super().__init__(message)
        self.model_id_requested = model_id_requested
        self.requested_at = requested_at
        self.response = response

    @classmethod
    def from_result(cls, message: str, result: ModelResult) -> Self:
        """Build the error from the `ModelResult` that proved unusable."""
        return cls(
            message,
            model_id_requested=result.model_id_requested,
            requested_at=result.requested_at,
            response=result.response,
        )


class TextRow(NamedTuple):
    """A table row as printed in the PDF text layer.

    `printed` is the row's tokens after the name, left to right and joined by
    single spaces ("12 6 50,0 % 1 0 0"), or None when the row was not located.
    `cells` holds the printed text of each of the section's fields, keyed by
    field, with None for a blank cell: {"cum_confirmed": "12", ...,
    "cte_deaths": None}. A province's "28/36" cell gives "28" to `zs_affected`
    and "36" to `zs_total`. `cells` is None when the row was not located or
    its values could not be placed in columns; otherwise its fields run in
    the order the page prints their columns. `top` is the label's distance
    from the top of its page, in points, None when the row was not located,
    so rows sort by (`page`, `top`) in printed order.
    """

    key: RowKey
    printed: str | None
    located: bool
    page: int | None
    cells: dict[str, str | None] | None
    top: float | None = None


class Extraction(NamedTuple):
    """A model's extraction with every row under its canonical key."""

    sitrep_no: int | None
    report_date: str | None
    rows: dict[RowKey, Values]


class Normalised(NamedTuple):
    """Result of `normalise`: the rows, the flags its names raised, and the
    zone rows filed under a zone only COD-AB lists (`Gazetteer.unseen`)."""

    extraction: Extraction
    name_flags: list[Flag]
    new_zones: frozenset[RowKey] = frozenset()


class Reconciled(NamedTuple):
    """Values accepted from the two models, and the values held for review.

    `accepted` holds only accepted fields, so a row with one flagged field
    lacks that field.
    """

    accepted: dict[RowKey, Values]
    flags: list[Flag]


class HealthZone(NamedTuple):
    """A gazetteer entry: canonical province and zone names."""

    province: str
    zone: str


class Gazetteer(dict[str, tuple[HealthZone, ...]]):
    """Name key -> every zone it names, from `load_gazetteer`.

    More than one zone only when provinces share a zone name, and the
    model's province then picks one. `unseen` holds the zones only COD-AB
    lists, not yet in the curated gazetteer.
    """

    def __init__(
        self,
        names: Mapping[str, tuple[HealthZone, ...]],
        *,
        unseen: frozenset[HealthZone] = frozenset(),
    ) -> None:
        """Hold `names` and the COD-AB-only zones among them."""
        super().__init__(names)
        self.unseen = unseen


# Extraction schema


def _nullable(kind: str) -> dict[str, Any]:
    """A JSON-schema type that accepts `kind` or null."""
    return {"type": [kind, "null"]}


def _object(properties: dict[str, Any], *, nullable: bool = False) -> dict[str, Any]:
    """A strict object: every property required, no others allowed."""
    return {
        "type": ["object", "null"] if nullable else "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _fields(fields: tuple[str, ...]) -> dict[str, Any]:
    """A JSON-schema property per field: number for percents, integer otherwise."""
    return {
        f: _nullable("number" if f in PERCENT_FIELDS else "integer") for f in fields
    }


_NAME = {"type": "string"}

JSON_SCHEMA = _object(
    {
        "sitrep_no": _nullable("integer"),
        "report_date": _nullable("string"),
        "kpis": _object(_fields(KPI_FIELDS), nullable=True),
        "provinces": {
            "type": "array",
            "items": _object({"province": _NAME, **_fields(PROVINCE_FIELDS)}),
        },
        "zone_subtotals": {
            "type": "array",
            "items": _object({"province": _NAME, **_fields(ZONE_TABLE_FIELDS)}),
        },
        "zone_total": _object(_fields(ZONE_TABLE_FIELDS), nullable=True),
        "zones": {
            "type": "array",
            "items": _object(
                {"province": _NAME, "zone": _NAME, **_fields(ZONE_TABLE_FIELDS)}
            ),
        },
    }
)


def schema_for(extractor: Extractor) -> dict[str, Any]:
    """Return the response schema to send to one extractor.

    Every vendor-specific change to the schema belongs here. Both extractors
    take `JSON_SCHEMA` unchanged.
    """
    return copy.deepcopy(JSON_SCHEMA)


PROMPT = """\
You extract structured data from a situation report (SitRep) on an Ebola virus \
disease outbreak in the Democratic Republic of the Congo. The report is in \
French. Return one JSON object that follows the supplied JSON schema. Return \
only the JSON.

Fields:

- `sitrep_no`: the report number as an integer.
- `report_date`: the date the report covers, as `YYYY-MM-DD`.
- `kpis`: the headline indicators of the first page: cumulative confirmed \
cases, cumulative deaths, case fatality rate (CFR), patients in isolation, \
cumulative recovered, and the percentage of contacts followed. Use `null` for \
any indicator the report does not show.
- `provinces`: one row per province from the province summary table (usually \
"Tableau 1" or its equivalent). Leave out the Total row. `zs_affected` and \
`zs_total` come from the "ZS historiquement touchées" column, written like \
`28/36`, which gives 28 and 36.
- `zones`: one row per health zone (zone de santé, ZS) from the zone-level \
table (usually "Tableau 2"). Leave out province subtotal rows and the Total \
row. Each row carries its parent province. Keep rows such as `A ventiler`. \
Copy zone names as printed, joining names that wrap across lines (`Makiso-` \
followed by `Kisangani` becomes `Makiso-Kisangani`), and drop footnote marks \
such as `*` or `**` after a name.
- `zone_subtotals`: one row per province subtotal row of the same zone-level \
table, with the values printed on that subtotal row.
- `zone_total`: the Total row of the zone-level table.
- If the report has no province table or no zone table, return an empty array \
for that section; if it has no headline indicators, return `null` for `kpis`; \
if the zone table has no Total row, return `null` for `zone_total`.

Value rules:

- Integers have no thousands separator: `9 277` and `9.277` become 9277.
- Percentages are floats without the percent sign, with a point as the \
decimal separator: `48,3 %` becomes 48.3.
- A blank cell is `null`. A printed `0` is 0. `NA` or `N/A` is `null`.
- In the zone-level table, a zone with no deaths that day often leaves the \
day's columns blank, the "Total décès" column included. Return `null` for \
each blank cell there, and 0 only where `0` is printed.
- Copy numbers exactly as printed. Do not compute, correct, or infer any \
value, and do not fill a blank from another table or another row.
- Read each value from the column whose header names it. Tables may have \
blank cells, so keep each value under its own column.
"""


# Names


def name_key(name: str) -> str:
    """Match key for a place name.

    Drops case, accents, spaces, hyphens and punctuation, so
    "Makiso-Kisangani", "MakisoKisangani" and "MAKISO KISANGANI" share a key,
    and footnote marks ("A ventiler **") fall away.
    """
    decomposed = unicodedata.normalize("NFKD", name).casefold()
    letters = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", "", letters)


def is_total(key: str) -> bool:
    """Whether a name key (`name_key`) labels a Total row.

    A key in `TOTAL_KEYS` or any key starting with "total", so a label such as
    "Total Ituri" counts, as does "Total général".
    """
    return key in TOTAL_KEYS or key.startswith("total")


def _province(label: str) -> str | None:
    """Canonical province for a label, "Total", or None if unknown."""
    cleaned = " ".join(re.sub(r"[^\w\s-]", " ", label).split())
    try:
        return canonical_province(cleaned)
    except ValueError:
        return None


def cod_ab_names(zone: str, aliases: str | None) -> list[str]:
    """The names COD-AB may list a gazetteer zone under: its `COD_SPELLINGS`
    entry or its own name, then its `|`-separated aliases."""
    return [COD_SPELLINGS.get(zone, zone), *(aliases.split("|") if aliases else [])]


def _unseen_zones(
    cod_ab_path: Path,
    names: Mapping[str, set[HealthZone]],
    matched: set[tuple[str, str]],
) -> list[HealthZone]:
    """COD-AB zones no curated zone matches, under canonical provinces.

    A zone whose name key already names a curated zone of its province, or
    another COD-AB zone of its province, is left out with a log line: the
    curated zone keeps the name, and a name naming two zones is no name.

    Args:
        cod_ab_path: CSV with columns `province, zone, code`.
        names: Curated name key -> zones, as `load_gazetteer` builds it.
        matched: (province, name key) of every curated zone's `cod_ab_names`.

    Raises:
        ValueError: If a COD-AB province is unknown to `canonical_province`.
    """
    cod_ab = pl.read_csv(cod_ab_path, infer_schema=False)
    by_key: defaultdict[tuple[str, str], list[HealthZone]] = defaultdict(list)
    for cod_province, zone in cod_ab.select("province", "zone").iter_rows():
        if (province := _province(cod_province)) in (None, TOTAL):
            raise ValueError(f"Province unknown in COD-AB: {cod_province!r}")
        key = name_key(zone)
        if (province, key) not in matched:
            by_key[province, key].append(HealthZone(province, zone))

    unseen: list[HealthZone] = []
    for (province, key), zones in by_key.items():
        curated = [z for z in names.get(key, ()) if z.province == province]
        if curated or len(zones) > 1:
            logger.warning(
                "Leaving COD-AB zone(s) %s out of the gazetteer: the name also"
                " names %s",
                zones,
                curated or "another COD-AB zone of the province",
            )
            continue
        unseen.extend(zones)
    return unseen


def load_gazetteer(
    path: Path = GAZETTEER_PATH, *, cod_ab_path: Path = COD_AB_PATH
) -> Gazetteer:
    """Read the health-zone gazetteer, completed with COD-AB's zones.

    A curated zone matches a COD-AB zone of its province on the name key of
    any of its `cod_ab_names`, and keeps its curated name. Every COD-AB zone
    no curated zone matches is added under its COD-AB name, and listed in
    `Gazetteer.unseen` (see `_unseen_zones` for the ones left out).

    Args:
        path: CSV with columns `province, zone, aliases`. Aliases are
            `|`-separated.
        cod_ab_path: CSV with columns `province, zone, code`.

    Returns:
        Name key of every zone name and alias -> the zones it names.

    Raises:
        ValueError: If a province is not canonical, a zone is listed twice,
            or one name key names two zones of the same province.
    """
    df = pl.read_csv(
        path, schema={"province": pl.String, "zone": pl.String, "aliases": pl.String}
    )
    names: defaultdict[str, set[HealthZone]] = defaultdict(set)
    seen: set[HealthZone] = set()
    matched: set[tuple[str, str]] = set()
    for province, zone, aliases in df.iter_rows():
        if _province(province) != province:
            raise ValueError(f"Province not canonical in gazetteer: {province!r}")
        entry = HealthZone(province, zone)
        if entry in seen:
            raise ValueError(f"Zone listed twice in gazetteer: {entry}")
        seen.add(entry)
        for name in [zone, *(aliases.split("|") if aliases else [])]:
            names[name_key(name)].add(entry)
        matched.update((province, name_key(n)) for n in cod_ab_names(zone, aliases))

    for key, zones in names.items():
        provinces = [z.province for z in zones]
        if not key or len(set(provinces)) != len(provinces):
            raise ValueError(f"Gazetteer name {key!r} is ambiguous: {sorted(zones)}")

    unseen = _unseen_zones(cod_ab_path, names, matched)
    for zone in unseen:
        names[name_key(zone.zone)].add(zone)
    return Gazetteer(
        {key: tuple(sorted(zones)) for key, zones in names.items()},
        unseen=frozenset(unseen),
    )


# Normalisation


def _get(obj: object, where: str, field: str) -> Any:
    """`obj[field]`, where `where` names `obj` in an error.

    Raises:
        ValueError: If `obj` is not an object or lacks `field`.
    """
    if not isinstance(obj, Mapping):
        raise ValueError(f"{where} is not an object: {obj!r}")
    if field not in obj:
        raise ValueError(f"{where}.{field} is missing")
    return obj[field]


def _list(raw: object, section: Section) -> list[Any]:
    """The list under `extraction.<section>`, or raise if it is not a list."""
    rows = _get(raw, "extraction", section)
    if not isinstance(rows, list):
        raise ValueError(f"{section} is not a list: {rows!r}")
    return rows


def _name(row: object, section: Section, field: str) -> str:
    """A row's province or zone label, or raise if it is not a string."""
    name = _get(row, section, field)
    if not isinstance(name, str):
        raise ValueError(f"{section}.{field} is not a string: {name!r}")
    return name


def _values(row: object, section: Section) -> Values:
    """Read and type-check a row's numeric fields.

    Raises:
        ValueError: On a row that is not an object, a missing field, or a
            count that is not a whole number.
    """
    values: Values = {}
    for field in FIELDS[section]:
        value = _get(row, section, field)
        if value is None:
            values[field] = None
        elif isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{section}.{field} is not a number: {value!r}")
        elif field in PERCENT_FIELDS:
            values[field] = float(value)
        elif isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{section}.{field} is not a whole number: {value!r}")
        else:
            values[field] = int(value)
    return values


def canonical_key(
    printed: RowKey, gazetteer: Gazetteer
) -> tuple[RowKey, FlagReason | None] | None:
    """The canonical key of a row as printed, and why its names flag it.

    Provinces are matched with `canonical_province`, zones on `name_key`
    against the gazetteer. A zone the gazetteer files under one other
    province moves there, flagged `wrong_province`, unless only COD-AB lists
    it there (`Gazetteer.unseen`). A row that cannot be
    placed keeps its printed names, with a known province made canonical:
    flagged `wrong_province` when several provinces share the zone name,
    none of them the printed one, and `unknown_name` for a name the
    gazetteer or the province list lacks, or a name given in a section
    whose rows have none.

    Args:
        printed: The section and the province and zone labels as printed.
        gazetteer: From `load_gazetteer`.

    Returns:
        The key and the flag reason, None when the names are canonical; or
        None for a Total row (a label or zone name `is_total` accepts),
        which belongs in `zone_total`.
    """
    section, label, zone = printed
    unknown = RowKey(section, label.strip(), zone.strip()), "unknown_name"
    if section in ("kpis", "zone_total"):
        return (printed, None) if not label and not zone else unknown
    if is_total(name_key(label)) or (section == "zones" and is_total(name_key(zone))):
        return None
    province = _province(label)
    if section != "zones":
        if zone.strip() or province is None:
            return unknown
        return RowKey(section, province, ""), None
    candidates = gazetteer.get(name_key(zone), ())
    match = next((z for z in candidates if z.province == province), None)
    if match is not None:
        return RowKey("zones", *match), None
    # A zone only COD-AB lists is no evidence that a row filed elsewhere is
    # it, so it neither moves the row nor makes the name known.
    candidates = tuple(z for z in candidates if z not in gazetteer.unseen)
    if len(candidates) == 1:
        return RowKey("zones", *candidates[0]), "wrong_province"
    key = RowKey("zones", province or label.strip(), zone.strip())
    return key, "wrong_province" if candidates else "unknown_name"


def _zone_in(
    name: str, province: str | None, gazetteer: Gazetteer
) -> HealthZone | None:
    """The gazetteer zone of `province` that `name` names, if any."""
    return next(
        (z for z in gazetteer.get(name_key(name), ()) if z.province == province), None
    )


def _wrapped_zone(
    first: tuple[str, str, Values],
    second: tuple[str, str, Values],
    gazetteer: Gazetteer,
) -> tuple[str, str, Values] | None:
    """Two zone rows that are one label wrapped onto two lines, as one row.

    A model may read a wrapped label ("Boma" over "Mangbetu") as two rows,
    one carrying the values and the other empty. They are one row when they
    share a province, the joined name is a zone of that province, neither
    half names a different zone there, and at least one half is all nulls.

    Returns:
        The joined row with the values of the half that has them, or None.
    """
    (label, zone_a, values_a), (label_b, zone_b, values_b) = first, second
    province = _province(label)
    if label != label_b or province is None:
        return None
    joined = f"{zone_a.strip()} {zone_b.strip()}"
    zone = _zone_in(joined, province, gazetteer)
    if zone is None or any(
        _zone_in(half, province, gazetteer) not in (None, zone)
        for half in (zone_a, zone_b)
    ):
        return None
    empty_a, empty_b = (
        all(v is None for v in vs.values()) for vs in (values_a, values_b)
    )
    if not (empty_a or empty_b):
        return None
    return label, joined, values_a if empty_b else values_b


def _join_wrapped_zones(
    rows: list[tuple[str, str, Values]], gazetteer: Gazetteer
) -> list[tuple[str, str, Values]]:
    """Zone rows in table order, with each wrapped label rejoined (`_wrapped_zone`)."""
    joined: list[tuple[str, str, Values]] = []
    i = 0
    while i < len(rows):
        merged = (
            _wrapped_zone(rows[i], rows[i + 1], gazetteer)
            if i + 1 < len(rows)
            else None
        )
        if merged is None:
            joined.append(rows[i])
            i += 1
            continue
        logger.info(
            "Joining zone rows %r and %r in %s: one wrapped label",
            rows[i][1],
            rows[i + 1][1],
            rows[i][0],
        )
        joined.append(merged)
        i += 2
    return joined


def normalise(raw: Mapping[str, Any], gazetteer: Gazetteer) -> Normalised:
    """Key a model's raw extraction on canonical names.

    Zone rows that are one label wrapped onto two lines are first joined
    (`_wrapped_zone`). Each row is keyed by `canonical_key`. A name it flags, and a row
    repeated under one key, each flag every field of the row. The first of
    repeated rows is kept. A Total row filed among provinces, subtotals or
    zones is dropped, since the prompt excludes it and `zone_total` carries
    the zone table's Total. A zone row keyed, unflagged, on a zone in
    `gazetteer.unseen` is also listed in `Normalised.new_zones`.

    Args:
        raw: The object the model returned, shaped by `JSON_SCHEMA`.
        gazetteer: From `load_gazetteer`.

    Returns:
        The rows under canonical keys, the name flags and the new zones.

    Raises:
        ValueError: If `raw` breaks the schema (a missing field or a value of
            the wrong type); the message names the section and field.
    """
    rows: dict[RowKey, Values] = {}
    flags: list[Flag] = []
    new_zones: set[RowKey] = set()

    def add(printed: RowKey, values: Values) -> None:
        """File a row under its canonical key, flagging duplicates and name problems."""
        if (canonical := canonical_key(printed, gazetteer)) is None:
            logger.info("Dropping a Total row filed in %s", printed.section)
            return
        key, reason = canonical
        if key in rows:
            reason = "duplicate_row"
        else:
            rows[key] = values
        if reason is not None:
            flags.extend(Flag(key, field, reason) for field in FIELDS[key.section])
        elif HealthZone(key.province, key.zone) in gazetteer.unseen:
            new_zones.add(key)

    for section in ("kpis", "zone_total"):
        if (row := _get(raw, "extraction", section)) is not None:
            add(RowKey(section, "", ""), _values(row, section))

    for section in ("provinces", "zone_subtotals"):
        for row in _list(raw, section):
            label = _name(row, section, "province")
            add(RowKey(section, label, ""), _values(row, section))

    zones = [
        (
            _name(row, "zones", "province"),
            _name(row, "zones", "zone"),
            _values(row, "zones"),
        )
        for row in _list(raw, "zones")
    ]
    for label, zone, values in _join_wrapped_zones(zones, gazetteer):
        add(RowKey("zones", label, zone), values)

    extraction = Extraction(
        _get(raw, "extraction", "sitrep_no"),
        _get(raw, "extraction", "report_date"),
        rows,
    )
    return Normalised(extraction, flags, frozenset(new_zones))


# Cache


def sha256_file(path: Path) -> str:
    """Hex sha256 of a file, the cache and review key of a PDF."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cache_path(
    sha256: str, name: Extractor | Literal["words"], *, root: Path = CACHE_DIR
) -> Path:
    """Path of one cached record for a PDF."""
    return root / sha256 / f"{name}.json"


def atomic_write(path: Path, data: str | bytes) -> Path:
    """Write a file through a temporary one, so a crash leaves no partial file.

    Creates the directory.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if isinstance(data, str):
        tmp.write_text(data)
    else:
        tmp.write_bytes(data)
    tmp.replace(path)
    return path


def save_model_result(path: Path, result: ModelResult) -> Path:
    """Write a model's answer to `path` as a JSON object of the `ModelResult` fields."""
    text = json.dumps(result._asdict(), indent=2, ensure_ascii=False) + "\n"
    return atomic_write(path, text)


def load_model_result(path: Path) -> ModelResult:
    """Read a `ModelResult` written by `save_model_result`."""
    return ModelResult(**json.loads(path.read_text()))


def write_model_result(
    sha256: str, extractor: Extractor, result: ModelResult, *, root: Path = CACHE_DIR
) -> Path:
    """Cache a model's answer as `<root>/<sha256>/<extractor>.json`.

    The record is a JSON object with the `ModelResult` fields as keys.
    """
    return save_model_result(cache_path(sha256, extractor, root=root), result)


def read_model_result(
    sha256: str, extractor: Extractor, *, root: Path = CACHE_DIR
) -> ModelResult | None:
    """Read a cached model answer, or None if the PDF has none yet."""
    path = cache_path(sha256, extractor, root=root)
    return load_model_result(path) if path.exists() else None


def write_words(sha256: str, dump: Path, *, root: Path = CACHE_DIR) -> Path:
    """Cache a word dump as `<root>/<sha256>/words.json`.

    Args:
        sha256: The PDF's sha256.
        dump: The words of the PDF's table pages with their x extents, as
            `drc_2026_sitrep_textlayer.dump_words` writes them.
        root: The cache directory.
    """
    return atomic_write(cache_path(sha256, "words", root=root), dump.read_bytes())


def read_words(sha256: str, *, root: Path = CACHE_DIR) -> Path | None:
    """Path of a PDF's cached word dump, or None if the PDF has none yet."""
    path = cache_path(sha256, "words", root=root)
    return path if path.exists() else None
