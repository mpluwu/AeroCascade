"""Propagation projection and chain rules, pinned by the worked examples of chapter 04 section 5."""

from datetime import UTC, date, datetime, timedelta

import pytest

from cascade.features.propagation import ProjectionLeg, project_arrival_delay, propagated_delay
from cascade.rotation.chains import Leg, chain_before, is_linked, later_legs, position_of

DAY = datetime(2026, 7, 15, tzinfo=UTC)
MAX_TURN = timedelta(hours=12)
LOOKBACK = timedelta(hours=24)


def at(hhmm: str) -> datetime:
    hours, minutes = int(hhmm[:2]), int(hhmm[3:])
    return DAY + timedelta(hours=hours, minutes=minutes)


def leg(
    flight_id: str,
    origin: str,
    dest: str,
    dep: str,
    arr: str,
    *,
    tail: str | None = "N1",
    scheduled_at: datetime | None = None,
) -> Leg:
    return Leg(
        flight_id=flight_id,
        carrier="UA",
        flight_number="1",
        tail_number=tail,
        origin=origin,
        dest=dest,
        origin_tz="UTC",
        dest_tz="UTC",
        sched_dep=at(dep),
        sched_arr=at(arr),
        sched_block_min=(at(arr) - at(dep)).total_seconds() / 60,
        distance_mi=500.0,
        flight_date_local=date(2026, 7, 15),
        scheduled_at=scheduled_at or DAY - timedelta(hours=24),
    )


# --- Worked examples, pure projection -----------------------------------------------------------


def test_worked_example_1_pure_projection_at_10_00() -> None:
    # Leg 1: 07:00-08:30, OUT 07:40, IN 09:05 (arrival delay 35, available 09:05 <= T).
    chain = [ProjectionLeg(at("07:00"), at("08:30"), 0.0, None, 40.0, 35.0)]
    inbound = project_arrival_delay(chain, at("10:00"))
    assert inbound == 35.0
    # Leg 2 departs 09:15: turn 45, min turn 35, slack 10.
    assert propagated_delay(inbound, 45.0 - 35.0) == 25.0


def test_worked_example_2_pure_projection_at_08_00() -> None:
    chain = [
        # Leg 1: 06:00-07:30, OUT 06:50 (delay 50), pad 8, not arrived.
        ProjectionLeg(at("06:00"), at("07:30"), 8.0, None, 50.0, None),
        # Leg 2: 08:10-09:40, not departed, turn 40, min turn 35 -> slack 5, pad 5.
        ProjectionLeg(at("08:10"), at("09:40"), 5.0, 5.0, None, None),
    ]
    inbound = project_arrival_delay(chain, at("08:00"))
    # A1 = max(50 - 8, 30) = 42; P2 = 42 - 5 = 37; D2 = max(37, -10) = 37; A2 = 37 - 5 = 32.
    assert inbound == 32.0
    # Leg 3 departs 10:30: turn 50, slack 15.
    assert propagated_delay(inbound, 50.0 - 35.0) == 17.0


def test_departed_leg_past_its_scheduled_arrival_counts_the_overrun() -> None:
    chain = [ProjectionLeg(at("06:00"), at("07:30"), 8.0, None, 10.0, None)]
    # Still not at the gate at 08:30, an hour after its scheduled arrival.
    assert project_arrival_delay(chain, at("08:30")) == 60.0


def test_overdue_departure_counts_even_with_no_pushed_delay() -> None:
    chain = [ProjectionLeg(at("06:00"), at("07:30"), 0.0, None, None, None)]
    assert project_arrival_delay(chain, at("06:45")) == 45.0


def test_no_chain_means_no_projection_and_no_propagation() -> None:
    assert project_arrival_delay([], at("08:00")) is None
    assert propagated_delay(None, 10.0) == 0.0


def test_slack_absorbs_delay_and_never_makes_it_negative() -> None:
    assert propagated_delay(10.0, 30.0) == 0.0
    assert propagated_delay(-20.0, 5.0) == 0.0


# --- Chains -------------------------------------------------------------------------------------


def test_link_needs_same_station_and_a_positive_bounded_turn() -> None:
    first = leg("a", "SFO", "ORD", "06:00", "08:00")
    assert is_linked(first, leg("b", "ORD", "EWR", "09:00", "11:00"), MAX_TURN)
    assert not is_linked(first, leg("b", "DEN", "EWR", "09:00", "11:00"), MAX_TURN)
    assert not is_linked(first, leg("b", "ORD", "EWR", "08:00", "10:00"), MAX_TURN)
    assert not is_linked(first, leg("b", "ORD", "EWR", "20:01", "22:00"), MAX_TURN)
    assert is_linked(first, leg("b", "ORD", "EWR", "20:00", "22:00"), MAX_TURN)


def tail_legs() -> list[Leg]:
    return [
        leg("1", "SFO", "ORD", "06:00", "08:00"),
        leg("2", "ORD", "EWR", "09:00", "11:00"),
        leg("3", "EWR", "IAD", "12:00", "13:00"),
    ]


def test_chain_before_walks_back_oldest_first() -> None:
    legs = tail_legs()
    view = chain_before(legs, 2, at("10:00"), MAX_TURN, LOOKBACK)
    assert [item.flight_id for item in view.legs] == ["1", "2"]


def test_a_station_gap_starts_a_new_chain() -> None:
    legs = tail_legs()
    legs[0] = leg("1", "SFO", "DEN", "06:00", "08:00")
    assert [
        item.flight_id for item in chain_before(legs, 2, at("10:00"), MAX_TURN, LOOKBACK).legs
    ] == ["2"]


def test_cancellation_breaks_the_chain_only_once_it_is_known() -> None:
    legs = tail_legs()
    legs[1].cancelled_at = at("09:00")
    before = chain_before(legs, 2, at("08:59"), MAX_TURN, LOOKBACK)
    after = chain_before(legs, 2, at("09:00"), MAX_TURN, LOOKBACK)
    assert [item.flight_id for item in before.legs] == ["1", "2"]
    assert after.legs == ()
    assert at("09:00") in after.sources  # reading the break is reading a record


def test_diversion_breaks_the_chain_once_known() -> None:
    legs = tail_legs()
    legs[0].diverted_at = at("08:00")
    assert [
        item.flight_id for item in chain_before(legs, 2, at("10:00"), MAX_TURN, LOOKBACK).legs
    ] == ["2"]


def test_lookback_bounds_the_chain() -> None:
    legs = tail_legs()
    view = chain_before(legs, 2, at("10:00"), MAX_TURN, timedelta(hours=4))
    assert [item.flight_id for item in view.legs] == ["2"]


def test_a_leg_whose_schedule_is_not_yet_published_is_not_in_the_chain() -> None:
    legs = tail_legs()
    legs[0].scheduled_at = at("09:30")
    assert [
        item.flight_id for item in chain_before(legs, 2, at("09:00"), MAX_TURN, LOOKBACK).legs
    ] == ["2"]


def test_position_and_later_legs() -> None:
    legs = tail_legs()
    assert position_of(legs, legs[1]) == 1
    assert [item.flight_id for item in later_legs(legs, legs[0])] == ["2", "3"]
    with pytest.raises(ValueError):
        position_of(legs, leg("x", "SFO", "ORD", "06:00", "08:00"))
