"""METAR derivations (chapter 04 section 6), each rule pinned by single rows."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from cascade.common.config import load_settings
from cascade.normalize.metar import (
    FLTCAT_IFR,
    FLTCAT_LIFR,
    FLTCAT_MVFR,
    FLTCAT_VFR,
    METAR_COLUMNS,
    ceiling_ft,
    flight_category,
    normalize_metar,
    wx_flags,
)

CAP = 12000.0


def ceiling(*layers: tuple[str | None, float | None]) -> float:
    padded = list(layers) + [(None, None)] * (4 - len(layers))
    covers = pd.DataFrame([[cover for cover, _ in padded]])
    bases = pd.DataFrame([[np.nan if base is None else base for _, base in padded]])
    value: float = ceiling_ft(covers, bases, CAP).iloc[0]
    return value


def category(ceiling_value: float, visibility: float) -> float:
    value: float = flight_category(pd.Series([ceiling_value]), pd.Series([visibility])).iloc[0]
    return value


# --- Ceiling ------------------------------------------------------------------------------------


def test_lowest_broken_overcast_or_vertical_visibility_layer_is_the_ceiling() -> None:
    assert ceiling(("FEW", 800), ("BKN", 2500), ("OVC", 4000)) == 2500
    assert ceiling(("SCT", 300), ("OVC", 900)) == 900
    assert ceiling(("VV", 100)) == 100


def test_few_and_scattered_layers_are_not_a_ceiling() -> None:
    assert ceiling(("FEW", 500), ("SCT", 1500)) == CAP


def test_clear_sky_is_the_cap() -> None:
    assert ceiling(("CLR", None)) == CAP
    assert ceiling(("SKC", None)) == CAP


def test_high_ceiling_is_capped_so_clear_never_ranks_below_it() -> None:
    # Without the cap rule BKN250 would read 25,000 and rank above clear sky at 12,000.
    assert ceiling(("BKN", 25000)) == CAP
    assert ceiling(("BKN", 25000)) == ceiling(("CLR", None))


def test_no_sky_report_at_all_is_unknown_not_clear() -> None:
    assert np.isnan(ceiling())


def test_ceiling_layer_without_a_base_is_unknown() -> None:
    assert np.isnan(ceiling(("OVC", None)))


# --- Flight category ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ceiling_value", "visibility", "expected"),
    [
        (12000, 10, FLTCAT_VFR),
        (3001, 5.01, FLTCAT_VFR),
        (3000, 10, FLTCAT_MVFR),
        (1000, 10, FLTCAT_MVFR),
        (12000, 5, FLTCAT_MVFR),
        (12000, 3, FLTCAT_MVFR),
        (999, 10, FLTCAT_IFR),
        (500, 10, FLTCAT_IFR),
        (12000, 2.99, FLTCAT_IFR),
        (12000, 1, FLTCAT_IFR),
        (499, 10, FLTCAT_LIFR),
        (12000, 0.99, FLTCAT_LIFR),
        (200, 0.25, FLTCAT_LIFR),
    ],
)
def test_category_boundaries(ceiling_value: float, visibility: float, expected: int) -> None:
    assert category(ceiling_value, visibility) == expected


def test_the_worse_input_decides() -> None:
    assert category(12000, 0.5) == FLTCAT_LIFR
    assert category(400, 10) == FLTCAT_LIFR


def test_one_missing_input_leaves_the_other_to_decide() -> None:
    assert category(np.nan, 0.5) == FLTCAT_LIFR
    assert category(np.nan, 10) == FLTCAT_VFR
    assert category(800, np.nan) == FLTCAT_IFR


def test_both_missing_is_unknown() -> None:
    assert np.isnan(category(np.nan, np.nan))


# --- Weather flags ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        # (ts, fog, snow, freezing, rain)
        (None, (0, 0, 0, 0, 0)),
        ("", (0, 0, 0, 0, 0)),
        ("BR", (0, 0, 0, 0, 0)),
        ("-RA", (0, 0, 0, 0, 1)),
        ("+TSRA", (1, 0, 0, 0, 1)),
        ("VCTS", (1, 0, 0, 0, 0)),
        ("VCSH", (0, 0, 0, 0, 1)),
        ("FG", (0, 1, 0, 0, 0)),
        ("BCFG", (0, 1, 0, 0, 0)),
        ("-FZDZ", (0, 0, 0, 1, 1)),
        ("FZFG", (0, 1, 0, 1, 0)),
        ("-SN", (0, 0, 1, 0, 0)),
        ("SHSN", (0, 0, 1, 0, 0)),  # holds SH, but it is snow
        ("PL", (0, 0, 1, 1, 0)),
        ("GS", (0, 0, 1, 0, 0)),
        ("-RASN", (0, 0, 1, 0, 0)),  # judged per token: a mixed token is snow
        ("-RA SN", (0, 0, 1, 0, 1)),  # two tokens: rain and snow
        ("+TSRA BR", (1, 0, 0, 0, 1)),
    ],
)
def test_weather_flags(codes: str | None, expected: tuple[int, int, int, int, int]) -> None:
    assert wx_flags(codes) == expected


# --- Whole rows ---------------------------------------------------------------------------------


def raw_row(**overrides: Any) -> dict[str, Any]:
    base = {
        "station": "SFO",
        "valid": "2026-07-15 00:56",
        "tmpf": "50.00",
        "dwpf": "41.00",
        "drct": "300.00",
        "sknt": "19.00",
        "gust": "M",
        "vsby": "15.00",
        "p01i": "0.0001",
        "skyc1": "BKN",
        "skyc2": "OVC",
        "skyc3": "M",
        "skyc4": "M",
        "skyl1": "700.00",
        "skyl2": "1500.00",
        "skyl3": "M",
        "skyl4": "M",
        "wxcodes": "M",
        "metar": "KSFO 150056Z 30019KT 10SM BKN007 OVC015 10/05 A2993",
    }
    return {**base, **overrides}


def normalize(*rows: dict[str, Any]) -> pd.DataFrame:
    return normalize_metar(
        pd.DataFrame(list(rows)),
        station_iata="SFO",
        station_icao="KSFO",
        iem_sid="SFO",
        settings=load_settings(),
    )


def test_schema_and_conversions() -> None:
    frame = normalize(raw_row())
    assert list(frame.columns) == METAR_COLUMNS
    obs = frame.iloc[0]
    assert obs["obs_time_utc"] == pd.Timestamp("2026-07-15 00:56", tz="UTC")
    assert obs["available_at"] == pd.Timestamp("2026-07-15 01:06", tz="UTC")
    assert obs["temp_c"] == 10.0
    assert obs["dewpoint_c"] == 5.0
    assert obs["wind_kt"] == 19.0
    assert np.isnan(obs["gust_kt"])
    assert obs["vis_sm"] == 10.0  # capped at features.visibility_cap_sm
    assert obs["ceiling_ft"] == 700
    assert obs["fltcat"] == FLTCAT_IFR
    assert obs["precip_1h_in"] == 0.0001  # IEM's code for a trace
    assert obs["source"] == "iem"


def test_missing_weather_codes_mean_no_weather_not_unknown() -> None:
    obs = normalize(raw_row()).iloc[0]
    assert obs["wx_codes"] is None or pd.isna(obs["wx_codes"])
    assert [obs[name] for name in ("wx_ts", "wx_fog", "wx_snow", "wx_freezing", "wx_rain")] == [
        0,
        0,
        0,
        0,
        0,
    ]


def test_only_exact_duplicates_are_dropped() -> None:
    special = raw_row(metar="KSFO 150056Z SPECI 30019KT 2SM BR BKN007")
    frame = normalize(raw_row(), raw_row(), special)
    assert len(frame) == 2


def test_rows_without_a_time_are_dropped() -> None:
    assert normalize(raw_row(valid="M")).empty


def test_a_column_iem_stops_sending_becomes_missing() -> None:
    row = raw_row()
    del row["gust"]
    del row["p01i"]
    obs = normalize(row).iloc[0]
    assert np.isnan(obs["gust_kt"])
    assert np.isnan(obs["precip_1h_in"])


def test_station_month_report_counts_reports_inside_the_months(tmp_path: Any) -> None:
    from cascade.normalize.metar import processed_path, station_month_report

    settings = load_settings(project={"data_dir": str(tmp_path)})
    times = pd.date_range("2026-06-30 22:00", periods=6, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "station_iata": "SFO",
            "obs_time_utc": times,
            "vis_sm": [10.0, None, 10.0, 10.0, None, 10.0],
        }
    )
    processed_path(settings.data_path, 2026).parent.mkdir(parents=True)
    frame.to_parquet(processed_path(settings.data_path, 2026))
    report = station_month_report(settings, ["2026-07"])
    assert report.to_dict("records") == [
        {"station_iata": "SFO", "month": "2026-07", "reports": 4, "vis_missing": 0.25}
    ]
