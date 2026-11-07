"""Monthly statistics (04 §8): only what was known before month M, smoothed, parents as fallback."""

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cascade.common.config import load_settings
from cascade.features.stats import MonthlyStats, StatsMonth, TableStats
from cascade.features.stats_job import month_tables, turns

SETTINGS = load_settings(features={"stats_min_count": 2, "stats_prior_weight": 2})


def leg(
    index: int, day: datetime, origin: str = "SFO", dest: str = "ORD", **overrides: Any
) -> dict[str, Any]:
    out = day + timedelta(minutes=overrides.pop("delay", 0))
    base = {
        "flight_id": f"f{index}",
        "carrier": "UA",
        "tail_number": overrides.pop("tail", f"N{index}"),
        "origin": origin,
        "dest": dest,
        "origin_tz": "UTC",
        "sched_dep_utc": pd.Timestamp(day),
        "sched_arr_utc": pd.Timestamp(day + timedelta(hours=2)),
        "sched_block_min": 120.0,
        "act_out_utc": pd.Timestamp(out),
        "act_in_utc": pd.Timestamp(out + timedelta(minutes=110)),
        "dep_delay_minutes": float(max((out - day).total_seconds() / 60, 0)),
        "del15": (out - day) >= timedelta(minutes=15),
        "cancelled": False,
        "diverted": False,
    }
    base.update(overrides)
    return base


def frame(*rows: dict[str, Any]) -> pd.DataFrame:
    flights = pd.DataFrame(list(rows))
    flights["del15"] = flights["del15"].astype("boolean")
    flights["local_hour"] = flights["sched_dep_utc"].dt.hour
    flights["route_key"] = flights["carrier"] + "|" + flights["origin"] + "|" + flights["dest"]
    return flights


JUNE = datetime(2026, 6, 10, 8, tzinfo=UTC)


def tables(flights: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return month_tables(flights, turns(flights, SETTINGS), "2026-07", SETTINGS)


def history() -> pd.DataFrame:
    rows = [leg(i, JUNE + timedelta(days=i % 20), delay=30 if i % 4 == 0 else 0) for i in range(40)]
    rows += [
        leg(100 + i, JUNE + timedelta(days=i), origin="EWR", dest="SFO", delay=20 if i % 2 else 0)
        for i in range(10)
    ]
    return frame(*rows)


def test_rates_are_smoothed_towards_the_parent() -> None:
    route = tables(history())["route"].set_index("route_key")
    carrier = route.at["UA|*|*", "del15_rate_12m"]
    assert carrier == pytest.approx((10 + 5) / 50)
    origin = route.at["UA|SFO|*", "del15_rate_12m"]
    assert origin == pytest.approx((10 + 2 * carrier) / (40 + 2))
    assert route.at["UA|SFO|ORD", "del15_rate_12m"] == pytest.approx((10 + 2 * origin) / (40 + 2))


def test_a_key_below_the_minimum_count_takes_its_parent() -> None:
    flights = frame(
        *[leg(i, JUNE + timedelta(days=i)) for i in range(10)], leg(99, JUNE, dest="DEN", delay=60)
    )
    route = tables(flights)["route"].set_index("route_key")
    assert route.at["UA|SFO|DEN", "n"] == 1
    assert route.at["UA|SFO|DEN", "del15_rate_12m"] == route.at["UA|SFO|*", "del15_rate_12m"]


def test_flights_scheduled_in_or_after_the_month_are_ignored() -> None:
    before = tables(history())
    future = pd.concat(
        [
            history(),
            frame(*[leg(500 + i, datetime(2026, 7, 2, tzinfo=UTC), delay=200) for i in range(30)]),
        ],
        ignore_index=True,
    )
    after = tables(future)
    for name in before:
        pd.testing.assert_frame_equal(before[name], after[name])


def test_a_departure_or_arrival_known_only_after_the_month_starts_is_ignored() -> None:
    late_night = datetime(2026, 6, 30, 23, 0, tzinfo=UTC)
    known = tables(history())
    # Scheduled in June, but it left on July 1 (90 min late), so June's data cannot hold it.
    with_late = tables(
        pd.concat([history(), frame(leg(900, late_night, delay=90))], ignore_index=True)
    )
    for name in known:
        pd.testing.assert_frame_equal(known[name], with_late[name])


def test_older_than_the_lookback_is_ignored() -> None:
    old = frame(leg(700, datetime(2025, 6, 1, tzinfo=UTC), delay=300))
    before = tables(history())
    after = tables(pd.concat([history(), old], ignore_index=True))
    pd.testing.assert_frame_equal(before["route"], after["route"])


def test_origin_hour_rates_and_their_parents() -> None:
    hours = tables(history())["origin_hour"].set_index("origin_hour_key")
    assert {"SFO|08", "SFO|*", "EWR|*", "*|*"} <= set(hours.index)
    assert hours.at["*|*", "n"] == 50


def test_padding_is_the_route_median_with_a_carrier_row() -> None:
    padding = tables(history())["route_padding"].set_index("route_key")
    assert padding.at["UA|SFO|ORD", "padding_min"] == 10.0  # 120 scheduled, 110 flown
    assert "UA|*|*" in padding.index


def test_min_turn_uses_late_outbound_turns_and_is_clipped() -> None:
    rows = []
    for day in range(6):
        start = JUNE + timedelta(days=day)
        rows.append(
            leg(10 * day, start, tail="N1", sched_arr_utc=pd.Timestamp(start + timedelta(hours=2)))
        )
        # Next leg 60 min after the scheduled arrival, out 30 min late: actual turn 80 minutes.
        rows.append(
            leg(
                10 * day + 1,
                start + timedelta(hours=3),
                origin="ORD",
                dest="SFO",
                tail="N1",
                delay=30,
            )
        )
    turn = tables(frame(*rows))["origin_min_turn"].set_index("airport")
    assert turn.at["ORD", "n"] == 6
    assert turn.at["ORD", "min_turn_min"] == 60.0  # 80 clipped to the upper bound


def test_provider_walks_the_parent_chain_and_picks_the_month_of_the_snapshot() -> None:
    july = StatsMonth(
        route_rate={"UA|SFO|*": 0.3, "UA|*|*": 0.2},
        route_p75={"UA|*|*": 9.0},
        origin_hour_rate={"*|*": 0.25},
        padding={"UA|*|*": 7.0},
        min_turn={"SFO": 45.0},
        available_at=datetime(2026, 7, 1, tzinfo=UTC),
    )
    stats = MonthlyStats({"2026-07": july}, 35.0)
    as_of = datetime(2026, 7, 15, 12, tzinfo=UTC)
    features = stats.features("UA|SFO|ORD", "SFO", 7, as_of)
    assert features == {
        "route_del15_rate_12m": 0.3,
        "route_dep_delay_p75_12m": 9.0,
        "origin_hour_del15_rate_12m": 0.25,
        "route_padding_min": 7.0,
        "origin_min_turn_min": 45.0,
    }
    assert stats.available_at(as_of) == datetime(2026, 7, 1, tzinfo=UTC)
    june = datetime(2026, 6, 30, 23, tzinfo=UTC)
    assert np.isnan(stats.features("UA|SFO|ORD", "SFO", 7, june)["route_del15_rate_12m"])
    assert stats.min_turn_min("SFO", june) == 35.0
    assert stats.padding_min("UA|SFO|ORD", june) is None
    assert stats.available_at(june) is None


def test_table_stats_has_no_time_of_its_own() -> None:
    assert TableStats(35.0).available_at(JUNE) is None
