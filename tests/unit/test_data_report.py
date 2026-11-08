"""Full-window data report: tables from processed partitions, figures and the manifest entries."""

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from cascade.common.config import load_settings
from cascade.normalize.flights import processed_path
from cascade.normalize.metar import processed_path as metar_path
from cascade.reporting.data_report import (
    Anomaly,
    anomaly_key,
    build_data_report,
    monthly_table,
)


def project(tmp_path: Path) -> Any:
    settings = load_settings(
        project={"data_dir": str(tmp_path / "data"), "reports_dir": str(tmp_path / "reports")},
        scope={"data_start": "2026-06", "data_end": "2026-07", "hubs": ["SFO"]},
    )
    for month, delayed in (("2026-06", [True, False]), ("2026-07", [True, True])):
        frame = pd.DataFrame(
            {
                "flight_id": [f"{month}_a", f"{month}_b", f"{month}_c"],
                "origin": ["SFO", "ORD", "SFO"],
                "tail_number": ["N1", None, "N2"],
                "cancelled": [False, False, True],
                "diverted": [False, False, False],
                "del15": pd.array([*delayed, None], dtype="boolean"),
                "time_inconsistent": [False, False, False],
                "act_out_utc": pd.to_datetime(["2026-06-01", "2026-06-01", None], utc=True),
                "act_in_utc": pd.to_datetime(["2026-06-01", "2026-06-01", None], utc=True),
                "dep_delay_minutes": [20.0, 0.0, None],
                "arr_delay_min": [10.0, 0.0, None],
                "flight_date_local": [date(2026, 6, 1)] * 3,
            }
        )
        path = processed_path(settings.data_path, month)
        path.parent.mkdir(parents=True)
        frame.to_parquet(path)
    times = pd.date_range("2026-06-01", periods=48, freq="h", tz="UTC")
    metar = pd.DataFrame(
        {
            "station_iata": "SFO",
            "obs_time_utc": times,
            "vis_sm": 10.0,
            "ceiling_ft": 12000.0,
            "wind_kt": 5.0,
            "temp_c": 15.0,
            "fltcat": [0.0] * 40 + [2.0] * 8,
            "wx_codes": None,
        }
    )
    metar_path(settings.data_path, 2026).parent.mkdir(parents=True)
    metar.to_parquet(metar_path(settings.data_path, 2026))
    return settings


def test_monthly_table_counts_and_base_rate_exclude_cancelled(tmp_path: Path) -> None:
    settings = project(tmp_path)
    monthly, hubs = monthly_table(settings, ["2026-06", "2026-07"])
    assert monthly["flights"].tolist() == [3, 3]
    assert monthly["cancelled"].tolist() == [1, 1]
    assert monthly["base_rate"].tolist() == [0.5, 1.0]
    assert hubs.loc["SFO"].tolist() == [1.0, 1.0]


def test_report_writes_tables_figures_and_names_them(tmp_path: Path) -> None:
    settings = project(tmp_path)
    entries = build_data_report(settings)
    names = {entry.path.name for entry in entries}
    assert {
        "monthly.csv",
        "monthly.png",
        "hub_month_base_rate.png",
        "missingness.csv",
        "fltcat_hubs_window.csv",
    } <= names
    ifr = pd.read_csv(settings.reports_path / "assets" / "data" / "ifr_share_month.csv")
    assert ifr.loc[0, "2026-06"] == round(8 / 48, 4)
    for entry in entries:
        assert entry.path.is_file() and entry.shows


def test_the_anomaly_key_numbers_every_entry_in_calendar_order() -> None:
    anomalies = [
        Anomaly("One day", "2024-07-19", "2024-07-19", "confirmed"),
        Anomaly("A long closure with a long name", "2025-04-15", "2025-06-01", "confirmed"),
    ]
    key = anomaly_key(anomalies, width=40)
    flat = " ".join(key.split())
    assert flat.startswith("Shaded: 1 One day (2024-07-19) · 2 A long closure")
    assert "(2025-04-15 to 2025-06-01)" in flat
    assert all(len(line) <= 40 for line in key.splitlines())
