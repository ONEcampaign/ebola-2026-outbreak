"""Tests for the WHO Bundibugyo table parser."""

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from ebola_2026_outbreak import drc_2026_who as who
from ebola_2026_outbreak.drc_2026_who import (
    OUTPUT_PATH,
    canonical_country,
    load_countries,
    parse_value,
    parse_who_table,
    upsert,
)

FIXTURE = Path(__file__).parent / "fixtures" / "who_bundibugyo_2026-10-20.html"
RETRIEVED_AT = datetime(2026, 10, 20, 12, tzinfo=UTC)


@pytest.fixture
def table() -> pl.DataFrame:
    """Parsed fixture table."""
    return parse_who_table(FIXTURE.read_text(), retrieved_at=RETRIEVED_AT)


def _value(df: pl.DataFrame, country: str, indicator: str) -> float | None:
    """Look up one value."""
    row = df.filter(pl.col("country") == country, pl.col("indicator") == indicator)
    assert row.height == 1
    return row["value"].item()


@pytest.mark.parametrize(
    ("text", "expected"),
    [("9 552", 9552.0), ("9\xa0552", 9552.0), ("48%", 48.0), ("-", None), ("0", 0.0)],
)
def test_parse_value(text: str, expected: float | None) -> None:
    assert parse_value(text) == expected


@pytest.fixture(scope="module")
def countries() -> dict[str, str]:
    """The committed WHO country list."""
    return load_countries()


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Nigeria¹", "Nigeria"),
        ("Nigeria 1", "Nigeria"),
        ("Nigeria (a)", "Nigeria"),
        ("*Nigeria", "Nigeria"),
        ("Nigeria $", "Nigeria"),
        ("France ***", "France"),
        ("Kenya#", "Kenya"),
        ("Uganda †", "Uganda"),
        ("UGANDA\xa0", "Uganda"),
        ("Democratic Republic of the Congo", "Democratic Republic of the Congo"),
        ("Democratic Republic of the Congo*", "Democratic Republic of the Congo"),
    ],
)
def test_canonical_country(
    label: str, expected: str, countries: dict[str, str]
) -> None:
    assert canonical_country(label, countries) == expected


@pytest.mark.parametrize(
    "label",
    ["DR Congo", "Congo (Democratic Republic of the)", "Congo", "***", "Nigeria1x"],
)
def test_unknown_country_raises(label: str, countries: dict[str, str]) -> None:
    with pytest.raises(ValueError, match=r"^Unknown WHO country: "):
        canonical_country(label, countries)


def test_alias_maps_to_country(tmp_path: Path) -> None:
    path = tmp_path / "countries.csv"
    path.write_text("country,aliases\nDemocratic Republic of the Congo,DR Congo|DRC\n")
    countries = load_countries(path)
    drc = "Democratic Republic of the Congo"
    assert canonical_country("DR Congo", countries) == drc
    assert canonical_country("DRC *", countries) == drc


def test_alias_naming_two_countries_raises(tmp_path: Path) -> None:
    path = tmp_path / "countries.csv"
    path.write_text("country,aliases\nNiger,\nNigeria,NIGER\n")
    with pytest.raises(ValueError, match="names both Niger and Nigeria"):
        load_countries(path)


def test_committed_countries_are_canonical(countries: dict[str, str]) -> None:
    stored = pl.read_csv(OUTPUT_PATH, columns=["country"])["country"].unique()
    assert stored.len() > 0
    for country in stored:
        assert canonical_country(country, countries) == country


def test_unknown_country_rejects_table() -> None:
    html = FIXTURE.read_text().replace(">Kenya", ">Narnia", 1)
    with pytest.raises(ValueError, match="Unknown WHO country: Narnia"):
        parse_who_table(html, retrieved_at=RETRIEVED_AT)


def test_parse_value_rejects_text() -> None:
    with pytest.raises(ValueError, match="Unrecognised"):
        parse_value("n/a")


def test_countries_and_dates(table: pl.DataFrame) -> None:
    dates = dict(table.select("country", "date").unique().iter_rows())
    assert dates == {
        "Democratic Republic of the Congo": date(2026, 10, 18),
        "Uganda": date(2026, 7, 21),
        "France": date(2026, 7, 6),
        "Kenya": date(2026, 10, 20),
        "Nigeria": date(2026, 10, 20),
    }


def test_drc_values(table: pl.DataFrame) -> None:
    drc = "Democratic Republic of the Congo"
    assert _value(table, drc, "Confirmed cases") == 9552
    assert _value(table, drc, "Confirmed deaths") == 4602
    assert _value(table, drc, "Suspected cases") == 468
    assert _value(table, drc, "Recovered") == 2550
    assert _value(table, drc, "Probable cases") is None


def test_shape_and_labels(table: pl.DataFrame) -> None:
    assert table.height == 5 * 7
    assert table["outbreak"].unique().to_list() == ["drc_2026"]
    assert "Total" not in table["country"].to_list()


def test_total_mismatch_raises() -> None:
    html = FIXTURE.read_text().replace(">9 552<", ">9 553<", 1)
    with pytest.raises(ValueError, match="Confirmed cases"):
        parse_who_table(html, retrieved_at=RETRIEVED_AT)


def test_missing_section_raises() -> None:
    with pytest.raises(ValueError, match="Bundibugyo"):
        parse_who_table("<html><h2>Other</h2></html>", retrieved_at=RETRIEVED_AT)


def test_upsert_keeps_latest_capture(table: pl.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    upsert(table, path)
    later = table.with_columns(
        retrieved_at=pl.lit(datetime(2026, 10, 21, tzinfo=UTC)),
        value=pl.col("value") + 1,
    )
    merged = upsert(later, path)
    assert merged.height == table.height
    drc = "Democratic Republic of the Congo"
    assert _value(merged, drc, "Confirmed cases") == 9553


def test_upsert_keeps_stored_row_for_unchanged_value(
    table: pl.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "out.csv"
    upsert(table, path)
    before = path.read_bytes()
    recapture = table.with_columns(
        retrieved_at=pl.lit(datetime(2026, 10, 21, tzinfo=UTC))
    )
    upsert(recapture, path)
    assert path.read_bytes() == before


def test_upsert_revision_then_revert_in_one_batch_keeps_stored_value(
    table: pl.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "out.csv"
    upsert(table, path)
    before = path.read_bytes()
    revision = table.with_columns(
        retrieved_at=pl.lit(datetime(2026, 10, 21, tzinfo=UTC)),
        value=pl.col("value") + 1,
    )
    revert = table.with_columns(retrieved_at=pl.lit(datetime(2026, 10, 22, tzinfo=UTC)))
    # Revert listed first: the batch is ordered by capture time, not row order.
    merged = upsert(pl.concat([revert, revision]), path)
    assert _value(merged, "Democratic Republic of the Congo", "Confirmed cases") == 9552
    assert path.read_bytes() == before


def test_image_only_section_raises() -> None:
    html = (
        "<html><h2>Ebola disease (Bundibugyo virus)</h2>"
        '<img src="/logo.svg">'
        '<img src="https://cdn.who.int/bundibugyo-epi-update.png"><p>*Data source</p>'
        "<h2>Other outbreak</h2><table><tr><td>x</td></tr></table></html>"
    )
    with pytest.raises(
        ValueError, match=r"published as an image: .*bundibugyo-epi-update\.png"
    ):
        parse_who_table(html, retrieved_at=RETRIEVED_AT)


def test_non_strict_total_mismatch_warns(caplog: pytest.LogCaptureFixture) -> None:
    html = FIXTURE.read_text().replace(">2 550<", ">2 560<", 1)
    df = parse_who_table(html, retrieved_at=RETRIEVED_AT)
    assert _value(df, "Democratic Republic of the Congo", "Recovered") == 2560
    assert "Recovered: countries sum to" in caplog.text


def test_known_total_error_warns(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listed mismatch keeps the capture; the same indicator off by more fails."""
    html = FIXTURE.read_text().replace(">9 552<", ">9 553<", 1)
    total = (
        parse_who_table(FIXTURE.read_text(), retrieved_at=RETRIEVED_AT)
        .filter(pl.col("indicator") == "Confirmed cases")["value"]
        .sum()
    )
    monkeypatch.setattr(
        who,
        "KNOWN_TOTAL_ERRORS",
        frozenset({("Confirmed cases", total + 1, total)}),
    )
    df = parse_who_table(html, retrieved_at=RETRIEVED_AT)
    assert df.height
    assert "listed in KNOWN_TOTAL_ERRORS" in caplog.text
    revised = FIXTURE.read_text().replace(">9 552<", ">9 554<", 1)
    with pytest.raises(ValueError, match="Confirmed cases"):
        parse_who_table(revised, retrieved_at=RETRIEVED_AT)


def deaths_table(by_country: dict[str, float]) -> pl.DataFrame:
    """Confirmed deaths for 15 December 2026, one row per country."""
    return pl.DataFrame(
        {
            "date": [date(2026, 12, 15)] * len(by_country),
            "country": list(by_country),
            "indicator": [who.CONFIRMED_DEATHS] * len(by_country),
            "value": list(by_country.values()),
        }
    )


DEATHS_15_DEC = {
    "Democratic Republic of the Congo": 6710.0,
    "Uganda": 2.0,
    "Kenya": 2.0,
}


def test_listed_15_december_deaths_total_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """WHO's 15 December table, whose Total row says 6 710, is accepted."""
    totals = {who.CONFIRMED_DEATHS: 6710.0}
    who.validate(deaths_table(DEATHS_15_DEC), totals=totals)
    assert "listed in KNOWN_TOTAL_ERRORS" in caplog.text
    revised = DEATHS_15_DEC | {"Kenya": 3.0}
    with pytest.raises(ValueError, match="Confirmed deaths"):
        who.validate(deaths_table(revised), totals=totals)


def test_corrected_known_total_error_warns(caplog: pytest.LogCaptureFixture) -> None:
    """Once WHO fixes a listed Total row, the log says to remove the entry."""
    who.validate(deaths_table(DEATHS_15_DEC), totals={who.CONFIRMED_DEATHS: 6714.0})
    assert "remove its KNOWN_TOTAL_ERRORS entry" in caplog.text


def test_unrelated_image_is_not_reported_as_table() -> None:
    html = '<html><h2>Ebola disease (Bundibugyo virus)</h2><img src="/logo.svg"></html>'
    with pytest.raises(ValueError, match="No table after heading"):
        parse_who_table(html, retrieved_at=RETRIEVED_AT)
