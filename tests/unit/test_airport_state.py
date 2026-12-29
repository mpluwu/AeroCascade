"""Airport state (04 §11): same functions as the snapshot, fixed boundaries, point in time."""

import math
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from typing import Any

import pytest

from cascade.common.config import load_settings
from cascade.common.timeutils import to_iso_utc
from cascade.events.schemas import EventEnvelope, EventType, make_event
from cascade.features.airport_state import (
    AIRPORT_CONGESTION_FIELDS,
    AIRPORT_STATE_FIELDS,
    AirportState,
    boundaries,
    first_boundary_at_or_after,
)
from cascade.features.engine import FeatureEngine, Snapshot
from cascade.features.schema import WEATHER_FIELDS

DAY = datetime(2026, 7, 15, tzinfo=UTC)
QUARTER = timedelta(minutes=15)


def at(hhmm: str) -> datetime:
    return DAY + timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[3:]))


def scheduled(flight_id: str, origin: str, dest: str, dep: datetime, tail: str) -> EventEnvelope:
    arr = dep + timedelta(hours=2)
    published = dep - timedelta(hours=24)
    return make_event(
        EventType.FLIGHT_SCHEDULED,
        tail,
        published,
        published,
        {
            "flight_id": flight_id,
            "carrier": "UA",
            "flight_number": flight_id[1:],
            "tail_number": tail,
            "origin": origin,
            "dest": dest,
            "origin_tz": "America/Los_Angeles",
            "dest_tz": "America/Chicago",
            "sched_dep_utc": to_iso_utc(dep),
            "sched_arr_utc": to_iso_utc(arr),
            "sched_block_min": 120.0,
            "distance_mi": 1800.0,
            "flight_date_local": dep.date().isoformat(),
        },
    )


def gate(kind: EventType, flight_id: str, when: datetime, delay: float, tail: str) -> EventEnvelope:
    payload: dict[str, Any] = {"flight_id": flight_id, "origin": "SFO", "dest": "ORD"}
    if kind is EventType.FLIGHT_OUT:
        payload |= {
            "act_out_utc": to_iso_utc(when),
            "dep_delay_min": delay,
            "dep_delay_minutes": max(delay, 0.0),
            "del15": delay >= 15,
        }
    else:
        payload |= {"act_in_utc": to_iso_utc(when), "arr_delay_min": delay}
    return make_event(kind, tail, when, when, payload)


def metar(station: str, observed: datetime, vis: float, fltcat: float) -> EventEnvelope:
    return make_event(
        EventType.METAR_OBSERVED,
        station,
        observed,
        observed + timedelta(minutes=10),
        {
            "station": station,
            "obs_time_utc": to_iso_utc(observed),
            "temp_c": 14.0,
            "dewpoint_c": 12.0,
            "wind_kt": 9.0,
            "gust_kt": None,
            "vis_sm": vis,
            "ceiling_ft": 400.0 if fltcat >= 2 else 5000.0,
            "fltcat": fltcat,
            "wx_ts": 0,
            "wx_fog": int(vis < 1),
            "wx_snow": 0,
            "wx_freezing": 0,
            "wx_rain": 0,
        },
    )


def tick(when: datetime) -> EventEnvelope:
    return make_event(EventType.CLOCK_TICK, "clock", when, when, {"sim_time": to_iso_utc(when)})


def history() -> list[EventEnvelope]:
    """Two SFO departures (one late), an arrival at ORD, and fog building at SFO."""
    events = [
        scheduled("F100", "SFO", "ORD", at("08:00"), "N1"),
        scheduled("F200", "SFO", "ORD", at("08:30"), "N2"),
        scheduled("F300", "SFO", "ORD", at("10:00"), "N3"),
        gate(EventType.FLIGHT_OUT, "F100", at("08:25"), 25.0, "N1"),
        gate(EventType.FLIGHT_OUT, "F200", at("08:31"), 1.0, "N2"),
        gate(EventType.FLIGHT_IN, "F100", at("10:20"), 20.0, "N1"),
        metar("SFO", at("06:56"), 10.0, 0.0),
        metar("SFO", at("07:56"), 2.0, 1.0),
        metar("SFO", at("08:56"), 0.5, 3.0),
        metar("ORD", at("07:51"), 10.0, 0.0),
    ]
    return sorted(events, key=EventEnvelope.sort_key)


def run_engine(
    events: list[EventEnvelope], **kwargs: Any
) -> tuple[list[Snapshot], list[AirportState]]:
    engine = FeatureEngine.from_settings(load_settings(), airport_states=True, **kwargs)
    snapshots: list[Snapshot] = []
    states: list[AirportState] = []
    for event in events:
        snapshots.extend(engine.feed(event))
        states.extend(engine.drain_airport_states())
    snapshots.extend(engine.flush())
    states.extend(engine.drain_airport_states())
    return snapshots, states


def with_ticks(events: list[EventEnvelope], start: datetime, end: datetime) -> list[EventEnvelope]:
    count = (end - start) // timedelta(minutes=5)
    ticks = [tick(start + timedelta(minutes=5 * n)) for n in range(count)]
    return sorted([*events, *ticks], key=EventEnvelope.sort_key)


def same(left: float, right: float) -> bool:
    return (math.isnan(left) and math.isnan(right)) or left == right


def test_boundaries_are_fixed_on_the_utc_clock() -> None:
    assert first_boundary_at_or_after(at("08:00"), QUARTER) == at("08:00")
    assert first_boundary_at_or_after(at("08:01"), QUARTER) == at("08:15")
    assert first_boundary_at_or_after(at("08:14") + timedelta(seconds=59), QUARTER) == at("08:15")
    assert list(boundaries(at("08:05"), at("08:45"), QUARTER)) == [at("08:15"), at("08:30")]


def test_states_fall_on_every_boundary_for_every_known_airport() -> None:
    _, states = run_engine(history())
    times = sorted({state.as_of for state in states})
    assert all((time - DAY) % QUARTER == timedelta(0) for time in times)
    assert all(b - a == QUARTER for a, b in pairwise(times))
    at_nine = {state.airport for state in states if state.as_of == at("09:00")}
    assert at_nine == {"SFO", "ORD"}
    assert all(set(state.values) == set(AIRPORT_STATE_FIELDS) for state in states)


def test_states_never_read_the_future() -> None:
    _, states = run_engine(history())
    assert states
    for state in states:
        assert state.max_source_time is None or state.max_source_time <= state.as_of


def test_state_equals_the_prefixed_features_of_a_snapshot_at_the_same_moment() -> None:
    """The value Feast serves for SFO at T is what a flight leaving SFO at T reads as ``o_*``."""
    snapshots, states = run_engine(history())
    by_key = {(state.airport, state.as_of): state for state in states}
    compared = 0
    for snapshot in snapshots:
        origin = by_key.get((snapshot.origin, snapshot.snapshot_time))
        dest = by_key.get((snapshot.dest, snapshot.snapshot_time))
        if origin is None or dest is None:
            continue
        for name in (*WEATHER_FIELDS, *AIRPORT_CONGESTION_FIELDS[:5]):
            assert same(origin.values[name], float(snapshot.features[f"o_{name}"])), name
        for name in WEATHER_FIELDS:
            assert same(dest.values[name], float(snapshot.features[f"d_{name}"])), name
        for name in AIRPORT_CONGESTION_FIELDS[5:]:
            assert same(dest.values[name], float(snapshot.features[f"d_{name}"])), name
        compared += 1
    assert compared >= 3


def test_fog_and_a_late_departure_show_up_at_sfo() -> None:
    _, states = run_engine(history())
    sfo = {state.as_of: state for state in states if state.airport == "SFO"}
    assert sfo[at("08:00")].values["fltcat"] == 0.0
    assert sfo[at("08:15")].values["fltcat"] == 1.0  # 07:56 report, available 08:06
    assert sfo[at("09:15")].values["fltcat"] == 3.0
    assert sfo[at("09:15")].values["vis_min_3h"] == 0.5
    assert sfo[at("08:30")].values["departures_60m"] == 1.0
    assert sfo[at("08:30")].values["dep_delay_mean_60m"] == 25.0
    assert sfo[at("08:45")].values["departures_60m"] == 2.0


def test_batch_and_ticking_streams_give_identical_states() -> None:
    """Ticks change when a state appears, never what it holds (the parity rule of 03 §5)."""
    events = history()
    _, batch = run_engine(events)
    _, streamed = run_engine(with_ticks(events, at("06:00"), at("11:00")))
    batch_keys = {(s.airport, s.as_of): s for s in batch}
    streamed_keys = {(s.airport, s.as_of): s for s in streamed}
    common = batch_keys.keys() & streamed_keys.keys()
    assert len(common) >= 0.9 * len(batch_keys)
    for key in common:
        left, right = batch_keys[key], streamed_keys[key]
        assert left.max_source_time == right.max_source_time
        assert all(same(left.values[n], right.values[n]) for n in AIRPORT_STATE_FIELDS)


def test_states_before_the_run_start_are_suppressed() -> None:
    _, states = run_engine(history(), suppress_before=at("09:00"))
    assert states
    assert min(state.as_of for state in states) == at("09:00")


def test_engines_without_airport_states_record_none() -> None:
    engine = FeatureEngine.from_settings(load_settings())
    for event in history():
        engine.feed(event)
    engine.flush()
    assert engine.drain_airport_states() == []


@pytest.mark.parametrize("minutes", [5, 30])
def test_the_interval_comes_from_the_config(minutes: int) -> None:
    settings = load_settings(feast={"push_interval_min": minutes})
    engine = FeatureEngine.from_settings(settings, airport_states=True)
    for event in history():
        engine.feed(event)
    engine.flush()
    times = sorted({state.as_of for state in engine.drain_airport_states()})
    assert {b - a for a, b in pairwise(times)} == {timedelta(minutes=minutes)}
