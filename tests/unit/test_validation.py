"""Validation suites (02 §3, §5): quarantine removes rows, critical stops, warnings only report."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cascade.common.config import load_settings
from cascade.validate.datasets import (
    quarantine_path,
    summary_table,
    validate_flights,
    validate_metar,
    write_quarantine,
    write_results,
)
from cascade.validate.runner import CriticalValidationError, raise_if_critical
from cascade.validate.suites import row_count_bounds, station_month_view

DEP = pd.Timestamp("2026-07-15 16:00", tz="UTC")


def flight(index: int, **overrides: Any) -> dict[str, Any]:
    base = {
        "flight_id": f"2026-07-15_UA_{index}_SFO_ORD_0900",
        "sched_dep_utc": DEP,
        "sched_arr_utc": DEP + pd.Timedelta(hours=4),
        "origin": "SFO",
        "dest": "ORD",
        "origin_tz": "America/Los_Angeles",
        "dest_tz": "America/Chicago",
        "sched_block_min": 240.0,
        "dep_delay_minutes": 20.0,
        "del15": True,
        "act_out_utc": DEP + pd.Timedelta(minutes=20),
        "tail_number": "N1",
        "cancelled": False,
        "time_inconsistent": False,
    }
    return {**base, **overrides}


def frame(*rows: dict[str, Any]) -> pd.DataFrame:
    table = pd.DataFrame(list(rows))
    table["del15"] = table["del15"].astype("boolean")
    return table


@pytest.fixture
def settings(tmp_path: Path) -> Any:
    return load_settings(
        project={"data_dir": str(tmp_path / "data"), "reports_dir": str(tmp_path / "reports")}
    )


def results_of(verdict: Any) -> dict[str, Any]:
    return {result.rule: result for result in verdict.results}


def test_a_clean_month_passes_every_rule(settings: Any) -> None:
    verdict = validate_flights(settings, frame(*(flight(i) for i in range(20))), "2026-07")
    assert all(result.success for result in verdict.results)
    assert len(verdict.clean) == 20 and verdict.quarantined.empty


def test_impossible_block_time_is_quarantined_with_its_reason(settings: Any) -> None:
    verdict = validate_flights(
        settings,
        frame(flight(1), flight(2, sched_block_min=5.0), flight(3, sched_block_min=4000.0)),
        "2026-07",
    )
    assert verdict.clean["flight_id"].str.contains("_1_").all()
    assert verdict.quarantined["reason"].tolist() == ["sched_block_min_in_range"] * 2
    assert not verdict.critical_failures


def test_critical_failures_are_all_named_and_stop_the_write(settings: Any) -> None:
    rows = frame(
        flight(1),
        flight(1),
        flight(2, origin_tz=None),
        flight(3, dep_delay_minutes=3.0, del15=True),
    )
    verdict = validate_flights(settings, rows, "2026-07")
    failed = {result.rule for result in verdict.critical_failures}
    assert failed == {"flight_id_unique", "origin_tz_not_null", "del15_matches_dep_delay_minutes"}
    with pytest.raises(CriticalValidationError, match="flight_id_unique"):
        raise_if_critical(verdict, "bts_processed", "2026-07")


def test_cancelled_flights_without_a_gate_out_do_not_count_against_the_share(settings: Any) -> None:
    rows = [flight(i) for i in range(10)] + [
        flight(99, cancelled=True, act_out_utc=pd.NaT, dep_delay_minutes=np.nan, del15=None)
    ]
    assert results_of(validate_flights(settings, frame(*rows), "2026-07"))[
        "act_out_present_when_flown"
    ].success


def test_missing_tails_beyond_two_percent_only_warn(settings: Any) -> None:
    rows = [flight(i, tail_number=None if i < 5 else "N1") for i in range(20)]
    verdict = validate_flights(settings, frame(*rows), "2026-07")
    assert not results_of(verdict)["tail_present_when_flown"].success
    assert not verdict.critical_failures
    assert len(verdict.clean) == 20


def test_row_count_bounds_follow_the_trailing_mean() -> None:
    assert row_count_bounds([], 0.3, 6) is None
    assert row_count_bounds([100, 300], 0.3, 6) == (140, 260)
    # Only the last six count: (1000 * 4 + 100 * 2) / 6 = 700.
    assert row_count_bounds([1000] * 5 + [100, 100], 0.3, 6) == (490, 910)


def metar(station: str, minutes: list[int], **overrides: Any) -> pd.DataFrame:
    start = datetime(2026, 7, 1, tzinfo=UTC)
    table = pd.DataFrame(
        {
            "station_iata": station,
            "obs_time_utc": [pd.Timestamp(start + timedelta(minutes=m)) for m in minutes],
            "vis_sm": 10.0,
            "wind_kt": 8.0,
            "gust_kt": np.nan,
            "ceiling_ft": 12000.0,
        }
    )
    for column, values in overrides.items():
        table[column] = values
    return table


def test_metar_out_of_range_rows_are_quarantined(settings: Any) -> None:
    rows = metar("SFO", [0, 60, 120], wind_kt=[8.0, 188.0, 20.0], gust_kt=[np.nan, 36.0, 15.0])
    verdict = validate_metar(settings, rows, 2026)
    assert verdict.quarantined["reason"].tolist() == [
        "wind_kt_in_range;gust_not_below_wind",
        "gust_not_below_wind",
    ]
    assert len(verdict.clean) == 1


def test_metar_out_of_order_station_is_critical(settings: Any) -> None:
    verdict = validate_metar(settings, metar("SFO", [60, 0]), 2026)
    assert {r.rule for r in verdict.critical_failures} == {"obs_time_in_order_per_station"}


def test_station_months_outside_the_window_are_not_judged(settings: Any) -> None:
    rows = pd.concat(
        [metar("SFO", list(range(0, 600 * 60, 60))), metar("SFO", [60 * 24 * 100])],
        ignore_index=True,
    )
    view = station_month_view(rows)
    assert set(view["month"]) == {"2026-07", "2026-10"}
    verdict = validate_metar(settings, rows, 2026)
    assert results_of(verdict)["station_month_reports"].success  # October 2026 is after data_end


def test_quarantine_files_are_replaced_and_kept_empty_when_nothing_failed(tmp_path: Path) -> None:
    rows = pd.DataFrame({"x": [1], "reason": ["r"]})
    write_quarantine(tmp_path, "bts", "2026-07", rows)
    assert len(pd.read_parquet(quarantine_path(tmp_path, "bts", "2026-07"))) == 1
    write_quarantine(tmp_path, "bts", "2026-07", rows.iloc[0:0])
    empty = pd.read_parquet(quarantine_path(tmp_path, "bts", "2026-07"))
    assert empty.empty and list(empty.columns) == ["x", "reason"]


def test_results_are_gathered_into_one_summary(settings: Any) -> None:
    verdict = validate_flights(settings, frame(flight(1)), "2026-07")
    write_results(settings.reports_path, verdict.results)
    summary = summary_table(settings.reports_path)
    assert set(summary["suite"]) == {"bts_processed"}
    assert {"rule", "level", "success", "unexpected_count"} <= set(summary.columns)


def test_normalize_year_writes_the_clean_rows_and_quarantines_the_rest(settings: Any) -> None:
    # Guards the write itself: a version that validated but never wrote left the old file in place.
    from cascade.ingest.iem_metar import raw_path
    from cascade.normalize.metar import normalize_year
    from cascade.normalize.metar import processed_path as metar_path

    raw = raw_path(settings.data_path, "SFO", 2026)
    raw.parent.mkdir(parents=True)
    raw.write_text(
        "station,valid,vsby,sknt,gust,skyc1,skyl1,metar\n"
        "SFO,2026-07-01 00:56,10.00,8.00,M,CLR,M,ok\n"
        "SFO,2026-07-01 01:56,10.00,188.00,36.00,CLR,M,bad wind\n",
        encoding="utf-8",
    )
    station_map = pd.DataFrame({"airport": ["SFO"], "icao": ["KSFO"], "iem_sid": ["SFO"]})
    rows, _ = normalize_year(settings, 2026, station_map)
    written = pd.read_parquet(metar_path(settings.data_path, 2026))
    assert rows == len(written) == 1
    assert written["raw_metar"].tolist() == ["ok"]
    quarantined = pd.read_parquet(quarantine_path(settings.data_path, "metar", "2026"))
    assert quarantined["raw_metar"].tolist() == ["bad wind"]


def test_validate_cli_does_not_overwrite_initial_results(
    settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from cascade.cli import app
    from cascade.normalize.flights import processed_path as flights_path

    # 1. Seed initial validation results with a quarantined row (simulating the first run).
    initial_rows = frame(flight(1), flight(2, sched_block_min=5.0))
    initial_verdict = validate_flights(settings, initial_rows, "2026-07")
    write_results(settings.reports_path, initial_verdict.results)

    initial_files = {
        path.relative_to(settings.reports_path): path.read_text(encoding="utf-8")
        for path in settings.reports_path.rglob("*")
        if path.is_file()
    }
    initial_summary = summary_table(settings.reports_path)

    # 2. Write already-cleaned flights so the CLI re-validation passes with 0 failures.
    clean_file = flights_path(settings.data_path, "2026-07")
    clean_file.parent.mkdir(parents=True, exist_ok=True)
    initial_verdict.clean.to_parquet(clean_file, index=False)

    # 3. Point the CLI's get_settings() at our temp settings and run `cascade validate flights`.
    monkeypatch.setattr("cascade.common.config.get_settings", lambda: settings)
    result = CliRunner().invoke(app, ["validate", "flights", "--start", "2026-07"])
    assert result.exit_code == 0, result.output

    # 4. Original result files must stay unchanged.
    for rel_path, original_content in initial_files.items():
        assert (settings.reports_path / rel_path).read_text(encoding="utf-8") == original_content

    # 5. Re-validation results must exist in the separate folder.
    reval_dir = settings.reports_path / "data" / "revalidation"
    assert any(path.is_file() for path in reval_dir.rglob("*"))

    # 6. summary_table() must ignore the revalidation folder.
    pd.testing.assert_frame_equal(summary_table(settings.reports_path), initial_summary)
