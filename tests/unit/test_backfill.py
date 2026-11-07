"""Batch backfill: same engine over the event log, deterministic files by departure month."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from cascade.common.config import Settings, load_settings
from cascade.events.builder import build_event_log
from cascade.features.backfill import SNAPSHOT_COLUMNS, backfill, snapshots_path
from cascade.normalize.flights import normalize_flights, processed_path
from cascade.normalize.metar import normalize_metar
from cascade.normalize.metar import processed_path as metar_path

REPO_ROOT = Path(__file__).resolve().parents[2]
AIRPORTS = pd.DataFrame(
    {"airport": ["SFO", "ORD"], "tz": ["America/Los_Angeles", "America/Chicago"]}
)


def bts_row(**overrides: Any) -> dict[str, Any]:
    base = {
        "FlightDate": "2026-07-15",
        "Reporting_Airline": "UA",
        "Tail_Number": "N1",
        "Flight_Number_Reporting_Airline": "100",
        "Origin": "SFO",
        "Dest": "ORD",
        "CRSDepTime": "0900",
        "CRSElapsedTime": "240.00",
        "Distance": "1846.00",
        "DepDelay": "30.00",
        "DepDelayMinutes": "30.00",
        "DepDel15": "1.00",
        "TaxiOut": "20.00",
        "AirTime": "200.00",
        "TaxiIn": "10.00",
        "ArrDelay": "20.00",
        "Cancelled": "0.00",
        "CancellationCode": None,
        "Diverted": "0.00",
        "CarrierDelay": None,
        "WeatherDelay": None,
        "NASDelay": None,
        "SecurityDelay": None,
        "LateAircraftDelay": None,
        "source_file": "m.zip",
        "source_row": 0,
    }
    return {**base, **overrides}


def project(tmp_path: Path) -> Settings:
    config = tmp_path / "configs" / "default.yaml"
    config.parent.mkdir()
    config.write_text(
        (REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    settings = load_settings(config_file=config)
    rows = [
        bts_row(FlightDate="2026-07-01", CRSDepTime="0030", Flight_Number_Reporting_Airline="1"),
        bts_row(Flight_Number_Reporting_Airline="2"),
        # The same aircraft turns at ORD: 09:00 PDT + 240 min = 15:00 CDT, out again at 16:00 CDT.
        bts_row(Origin="ORD", Dest="SFO", CRSDepTime="1600", Flight_Number_Reporting_Airline="3"),
        bts_row(FlightDate="2026-07-31", CRSDepTime="2300", Flight_Number_Reporting_Airline="4"),
    ]
    flights, _ = normalize_flights(pd.DataFrame(rows), AIRPORTS, settings)
    path = processed_path(settings.data_path, "2026-07")
    path.parent.mkdir(parents=True)
    flights.to_parquet(path)
    times = pd.date_range("2026-06-29", "2026-08-02", freq="1h").strftime("%Y-%m-%d %H:%M")
    frames = [
        normalize_metar(
            pd.DataFrame({"valid": times, "vsby": "10.00", "skyc1": "CLR", "metar": f"K{code}"}),
            station_iata=code,
            station_icao=f"K{code}",
            iem_sid=code,
            settings=settings,
        )
        for code in ("SFO", "ORD")
    ]
    metar_path(settings.data_path, 2026).parent.mkdir(parents=True)
    pd.concat(frames, ignore_index=True).to_parquet(metar_path(settings.data_path, 2026))
    build_event_log(settings, "2026-07", "2026-07")
    return settings


def test_backfill_writes_every_horizon_and_the_cascade(tmp_path: Path) -> None:
    settings = project(tmp_path)
    [result] = backfill(settings, "2026-07", "2026-07")
    frame = pd.read_parquet(snapshots_path(settings.data_path, "2026-07"))
    assert result.rows == len(frame)
    assert tuple(frame.columns) == SNAPSHOT_COLUMNS
    time_rows = frame[frame["trigger"].str.startswith("time:")]
    assert time_rows.groupby("flight_id").size().eq(5).all()
    # The first flight leaves at 07:30 UTC on July 1, so its first trigger is on July 1 03:30 UTC;
    # it is there because the backfill starts with a warm-up.
    assert frame["flight_id"].str.startswith("2026-07-01").any()
    second_leg = frame[(frame["flight_id"].str.contains("_3_")) & (frame["trigger"] == "time:h30")]
    assert second_leg["inbound_status"].item() == 3.0


def test_backfill_twice_gives_the_same_content(tmp_path: Path) -> None:
    settings = project(tmp_path)
    first = backfill(settings, "2026-07", "2026-07")
    second = backfill(settings, "2026-07", "2026-07")
    assert [r.content_hash for r in first] == [r.content_hash for r in second]


def test_backfill_keeps_only_flights_of_the_month_and_never_reads_the_future(
    tmp_path: Path,
) -> None:
    settings = project(tmp_path)
    backfill(settings, "2026-07", "2026-07")
    frame = pd.read_parquet(snapshots_path(settings.data_path, "2026-07"))
    assert frame["sched_dep_utc"].dt.strftime("%Y-%m").eq("2026-07").all()
    assert (frame["max_source_time"] <= frame["snapshot_time"]).all()
    # The July 31 23:00 PDT flight departs in August UTC, so it belongs to August's file.
    assert not frame["flight_id"].str.startswith("2026-07-31").any()


def test_backfill_without_events_says_what_to_run(tmp_path: Path) -> None:
    config = tmp_path / "configs" / "default.yaml"
    config.parent.mkdir()
    config.write_text(
        (REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="cascade events build"):
        backfill(load_settings(config_file=config), "2026-07", "2026-07")


def two_month_project(tmp_path: Path) -> Settings:
    """June and July flights on one tail, with the rotation crossing midnight at the month end."""
    config = tmp_path / "configs" / "default.yaml"
    config.parent.mkdir()
    config.write_text(
        (REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    settings = load_settings(config_file=config)
    june = [
        bts_row(FlightDate="2026-06-30", CRSDepTime="1300", Flight_Number_Reporting_Airline="10"),
        bts_row(
            FlightDate="2026-06-30",
            Origin="ORD",
            Dest="SFO",
            CRSDepTime="2000",
            Flight_Number_Reporting_Airline="11",
        ),
    ]
    july = [
        # Leaves SFO at 01:30 PDT on July 1 after the June 30 evening arrival: same aircraft.
        bts_row(FlightDate="2026-07-01", CRSDepTime="0130", Flight_Number_Reporting_Airline="12"),
        bts_row(
            FlightDate="2026-07-01",
            CRSDepTime="0900",
            Tail_Number="N2",
            Flight_Number_Reporting_Airline="13",
        ),
    ]
    for month, rows in (("2026-06", june), ("2026-07", july)):
        flights, _ = normalize_flights(pd.DataFrame(rows), AIRPORTS, settings)
        path = processed_path(settings.data_path, month)
        path.parent.mkdir(parents=True)
        flights.to_parquet(path)
    times = pd.date_range("2026-06-27", "2026-07-03", freq="30min").strftime("%Y-%m-%d %H:%M")
    frames = [
        normalize_metar(
            pd.DataFrame({"valid": times, "vsby": "10.00", "skyc1": "CLR", "metar": f"K{code}"}),
            station_iata=code,
            station_icao=f"K{code}",
            iem_sid=code,
            settings=settings,
        )
        for code in ("SFO", "ORD")
    ]
    metar_path(settings.data_path, 2026).parent.mkdir(parents=True)
    pd.concat(frames, ignore_index=True).to_parquet(metar_path(settings.data_path, 2026))
    build_event_log(settings, "2026-06", "2026-07")
    return settings


def test_month_by_month_equals_one_continuous_run(tmp_path: Path) -> None:
    from cascade.features.backfill import run_backfill

    settings = two_month_project(tmp_path)
    continuous = run_backfill(settings, "2026-06", "2026-07")
    backfill(settings, "2026-06", "2026-07", workers=1)
    months = continuous["sched_dep_utc"].dt.strftime("%Y-%m")
    for month in ("2026-06", "2026-07"):
        expected = continuous.loc[months == month].reset_index(drop=True)
        written = pd.read_parquet(snapshots_path(settings.data_path, month))
        assert len(written) > 0
        pd.testing.assert_frame_equal(written, expected)
    # The July 1 leg sees its June 30 inbound, across the month boundary.
    crossing = pd.read_parquet(snapshots_path(settings.data_path, "2026-07"))
    first_leg = crossing[crossing["flight_id"].str.contains("_12_")]
    assert (first_leg["is_first_leg"] == 0.0).all()


def test_parallel_workers_give_the_same_files(tmp_path: Path) -> None:
    settings = two_month_project(tmp_path)
    serial = backfill(settings, "2026-06", "2026-07", workers=1)
    parallel = backfill(settings, "2026-06", "2026-07", workers=2)
    assert [(r.month, r.rows, r.content_hash) for r in serial] == [
        (r.month, r.rows, r.content_hash) for r in parallel
    ]
