"""Congestion features (04 §7), each window computed by hand."""

import math
from datetime import UTC, date, datetime, timedelta

import pytest

from cascade.features.congestion import (
    AirportTraffic,
    Arrival,
    Departure,
    congestion_features,
    destination_features,
    origin_features,
)
from cascade.rotation.chains import Leg

DAY = datetime(2026, 7, 15, tzinfo=UTC)
T = DAY + timedelta(hours=10)
LOOKBACK = timedelta(minutes=120)


def at(hhmm: str) -> datetime:
    return DAY + timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[3:]))


def leg(name: str, dep: str, arr: str, **known: datetime | None) -> Leg:
    return Leg(
        flight_id=name,
        carrier="UA",
        flight_number="1",
        tail_number=None,
        origin="AAA",
        dest="BBB",
        origin_tz="UTC",
        dest_tz="UTC",
        sched_dep=at(dep),
        sched_arr=at(arr),
        sched_block_min=60.0,
        distance_mi=None,
        flight_date_local=date(2026, 7, 15),
        scheduled_at=known.pop("scheduled_at", None) or DAY - timedelta(hours=24),
        out_at=known.pop("out_at", None),
        in_at=known.pop("in_at", None),
        cancelled_at=known.pop("cancelled_at", None),
        diverted_at=known.pop("diverted_at", None),
    )


def departures() -> AirportTraffic:
    traffic = AirportTraffic()
    for time, delay, late in (
        ("08:30", 0.0, False),
        ("09:00", 99.0, True),  # exactly T - 60: outside the 60-minute window, inside the 120
        ("09:01", 20.0, True),
        ("09:30", 5.0, False),
        ("10:00", 40.0, True),  # exactly T: inside
        ("10:01", 500.0, True),  # after T: never read
    ):
        traffic.add_departure(Departure(at(time), delay, late))
    return traffic


def test_departure_windows_are_open_on_the_left_and_closed_on_the_right() -> None:
    features, sources = origin_features(departures(), T, LOOKBACK)
    assert features["o_departures_60m"] == 3.0
    assert features["o_dep_delay_mean_60m"] == pytest.approx((20 + 5 + 40) / 3)
    # (08:00, 10:00]: 08:30 no, 09:00 yes, 09:01 yes, 09:30 no, 10:00 yes.
    assert features["o_dep_del15_share_120m"] == pytest.approx(3 / 5)
    assert max(sources) == T


def test_no_departures_give_nan_means_and_zero_counts() -> None:
    features, _ = origin_features(AirportTraffic(), T, LOOKBACK)
    assert math.isnan(features["o_dep_delay_mean_60m"])
    assert math.isnan(features["o_dep_del15_share_120m"])
    assert features["o_departures_60m"] == 0.0


def schedule() -> AirportTraffic:
    traffic = AirportTraffic()
    for item in (
        leg("past-window", "07:59", "08:59"),
        leg("left-on-time", "08:30", "09:30", out_at=at("08:40")),
        leg("still-at-gate", "09:00", "10:00"),
        leg("left-after-T", "09:45", "10:45", out_at=at("10:05")),
        leg("cancelled-known", "09:50", "10:50", cancelled_at=at("09:50")),
        leg("cancelled-later", "09:55", "10:55", cancelled_at=at("10:10")),
        leg("due-now", "10:00", "11:00"),
        leg("next-1", "10:30", "11:30"),
        leg("next-2", "11:00", "12:00"),
        leg("too-far", "11:01", "12:01"),
        leg("cancelled-next", "10:20", "11:20", cancelled_at=at("09:00")),
        leg("not-yet-published", "10:40", "11:40", scheduled_at=at("10:30")),
    ):
        traffic.add_scheduled_out(item)
    return traffic


def test_scheduled_and_overdue_departures() -> None:
    features, sources = origin_features(schedule(), T, LOOKBACK)
    # (10:00, 11:00], published and not known cancelled: next-1, next-2.
    assert features["o_sched_deps_next_60m"] == 2.0
    # (08:00, 10:00] with no gate-out or cancellation known at 10:00:
    # still-at-gate, left-after-T, cancelled-later, due-now.
    assert features["o_overdue_deps_now"] == 4.0
    assert all(source <= T for source in sources)


def test_arrival_side_skips_missing_delays_and_known_diversions() -> None:
    traffic = AirportTraffic()
    for time, delay in (("09:00", 50.0), ("09:20", 10.0), ("09:40", None), ("10:00", 20.0)):
        traffic.add_arrival(Arrival(at(time), delay))
    for item in (
        leg("landed", "07:00", "09:00", in_at=at("09:05")),
        leg("airborne", "07:30", "09:30"),
        leg("diverted", "07:40", "09:40", diverted_at=at("09:40")),
        leg("cancelled", "07:50", "09:50", cancelled_at=at("07:50")),
        leg("due-in", "08:00", "10:30"),
        leg("due-later", "08:00", "11:01"),
    ):
        traffic.add_scheduled_in(item)
    features, _ = destination_features(traffic, T, LOOKBACK)
    assert features["d_arr_delay_mean_60m"] == pytest.approx((10 + 20) / 2)
    assert features["d_overdue_arrs_now"] == 1.0  # airborne only
    assert features["d_sched_arrs_next_60m"] == 1.0  # due-in


def test_all_eight_features_in_schema_order() -> None:
    features, _ = congestion_features(departures(), None, T, LOOKBACK)
    assert list(features) == [
        "o_dep_delay_mean_60m",
        "o_dep_del15_share_120m",
        "o_departures_60m",
        "o_sched_deps_next_60m",
        "o_overdue_deps_now",
        "d_arr_delay_mean_60m",
        "d_overdue_arrs_now",
        "d_sched_arrs_next_60m",
    ]
    assert math.isnan(features["d_overdue_arrs_now"])  # no destination traffic known at all


def test_eviction_keeps_everything_a_window_can_still_read() -> None:
    traffic = departures()
    traffic.evict_before(T - LOOKBACK)
    assert traffic.departures[0].available_at == at("08:30")
    traffic.evict_before(at("09:01"))
    assert traffic.departures[0].available_at == at("09:01")
