"""Dashboard queries: the sim clock and the ranking rule (chapter 09 section 1)."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from cascade.dashboard import queries
from cascade.dashboard.queries import rank, sim_clock

START = datetime(2026, 7, 15, tzinfo=UTC)
WALL = datetime(2026, 11, 7, 11, 0, tzinfo=UTC)


def test_sim_clock_follows_the_replay_formula() -> None:
    notes = {"wall_start": "2026-11-07T11:00:00Z"}
    now = WALL + timedelta(seconds=60)
    # 60 wall seconds at 600x are 10 simulated hours.
    assert sim_clock(
        START, START + timedelta(days=1), 600, notes, "running", now
    ) == START + timedelta(hours=10)


def test_sim_clock_stops_at_the_end_and_before_the_start() -> None:
    notes = {"wall_start": "2026-11-07T11:00:00Z"}
    late = WALL + timedelta(hours=5)
    assert sim_clock(
        START, START + timedelta(days=1), 600, notes, "running", late
    ) == START + timedelta(days=1)
    assert sim_clock(START, None, 600, {}, "starting", late) == START


def test_a_finished_run_shows_where_it_stopped() -> None:
    notes = {"wall_start": "2026-11-07T11:00:00Z", "wall_end": "2026-11-07T11:00:30Z"}
    assert sim_clock(
        START, START + timedelta(days=1), 600, notes, "aborted", WALL + timedelta(hours=1)
    ) == START + timedelta(hours=5)


def frame() -> pd.DataFrame:
    dep = pd.Timestamp("2026-07-15 12:00", tz="UTC")
    return pd.DataFrame(
        {
            "flight_id": ["A", "B", "C"],
            "sched_dep_utc": [dep, dep, dep - pd.Timedelta(minutes=5)],
            "p_del15": [0.9, 0.5, 0.5],
            "delay_q90_min": [30.0, 240.0, 240.0],
        }
    )


def test_rank_combines_probability_and_delay_size() -> None:
    ranked = rank(frame(), alpha=1.0, beta=0.5)
    # A: 0.9 + 0.5 * 0.25 = 1.025; B and C: 0.5 + 0.5 * 1.0 = 1.0, C departs first.
    assert list(ranked["flight_id"]) == ["A", "C", "B"]
    assert ranked.loc[0, "risk"] == pytest.approx(1.025)


def test_rank_by_probability_alone_when_beta_is_zero() -> None:
    assert list(rank(frame(), alpha=1.0, beta=0.0)["flight_id"]) == ["A", "C", "B"]
    assert list(rank(frame(), alpha=0.0, beta=1.0)["flight_id"])[:2] == ["C", "B"]


def test_rank_of_nothing_is_an_empty_table_with_a_risk_column() -> None:
    assert "risk" in rank(frame().iloc[0:0], 1.0, 0.5).columns


def test_caught_counts_the_late_flights_among_the_riskiest() -> None:
    frame = pd.DataFrame(
        {"p_del15": [0.9, 0.8, 0.2, 0.1], "late": [True, False, True, False]},
    )
    assert queries.caught(frame, 0.5) == 0.5
    assert queries.caught(frame, 0.01) == 0.5  # never fewer than one flight
    assert queries.caught(frame[~frame["late"]], 0.5) is None
    assert queries.caught(frame.head(0), 0.5) is None
