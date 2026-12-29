"""Feature engine semantics (chapter 03 section 5) and the point-in-time property (04 §10)."""

import math
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from cascade.common.config import Settings, load_settings
from cascade.common.timeutils import to_iso_utc
from cascade.events.schemas import EventEnvelope, EventType, make_event
from cascade.features.engine import (
    TRIGGER_INBOUND_CANCELLED,
    TRIGGER_INBOUND_IN,
    TRIGGER_INBOUND_OUT,
    TRIGGER_METAR_FLTCAT,
    FeatureEngine,
    OutOfOrderEventError,
    Snapshot,
)
from cascade.features.schema import FEATURE_NAMES
from cascade.features.stats import TableStats

DAY = datetime(2026, 7, 15, tzinfo=UTC)


def at(hhmm: str, day: int = 0) -> datetime:
    return DAY + timedelta(days=day, hours=int(hhmm[:2]), minutes=int(hhmm[3:]))


def scheduled(
    flight_id: str,
    origin: str,
    dest: str,
    dep: datetime,
    arr: datetime,
    tail: str | None = "N1",
    lead: timedelta = timedelta(hours=24),
) -> EventEnvelope:
    published = dep - lead
    return make_event(
        EventType.FLIGHT_SCHEDULED,
        tail or flight_id,
        published,
        published,
        {
            "flight_id": flight_id,
            "carrier": "UA",
            "flight_number": "1",
            "tail_number": tail,
            "origin": origin,
            "dest": dest,
            "origin_tz": "America/New_York",
            "dest_tz": "America/New_York",
            "sched_dep_utc": to_iso_utc(dep),
            "sched_arr_utc": to_iso_utc(arr),
            "sched_block_min": (arr - dep).total_seconds() / 60,
            "distance_mi": 500.0,
            "flight_date_local": dep.date().isoformat(),
        },
    )


def gate_out(
    flight_id: str, when: datetime, delay: float, tail: str = "N1", origin: str = "X"
) -> EventEnvelope:
    return make_event(
        EventType.FLIGHT_OUT,
        tail,
        when,
        when,
        {
            "flight_id": flight_id,
            "origin": origin,
            "dest": "Y",
            "act_out_utc": to_iso_utc(when),
            "dep_delay_min": delay,
            "dep_delay_minutes": max(delay, 0.0),
            "del15": delay >= 15,
        },
    )


def gate_in(flight_id: str, when: datetime, delay: float, tail: str = "N1") -> EventEnvelope:
    return make_event(
        EventType.FLIGHT_IN,
        tail,
        when,
        when,
        {
            "flight_id": flight_id,
            "origin": "X",
            "dest": "Y",
            "act_in_utc": to_iso_utc(when),
            "arr_delay_min": delay,
        },
    )


def cancelled(flight_id: str, when: datetime, tail: str = "N1") -> EventEnvelope:
    return make_event(
        EventType.FLIGHT_CANCELLED,
        tail,
        when,
        when,
        {"flight_id": flight_id, "cancellation_code": "B"},
    )


def metar(
    station: str, observed: datetime, vis: float, ceiling: float, fltcat: float
) -> EventEnvelope:
    available = observed + timedelta(minutes=10)
    return make_event(
        EventType.METAR_OBSERVED,
        station,
        observed,
        available,
        {
            "station": station,
            "iem_sid": station,
            "obs_time_utc": to_iso_utc(observed),
            "temp_c": 10.0,
            "dewpoint_c": 9.0,
            "wind_dir_deg": 270.0,
            "wind_kt": 8.0,
            "gust_kt": None,
            "vis_sm": vis,
            "ceiling_ft": ceiling,
            "fltcat": fltcat,
            "wx_codes": None,
            "wx_ts": 0,
            "wx_fog": 0,
            "wx_snow": 0,
            "wx_freezing": 0,
            "wx_rain": 0,
            "precip_1h_in": None,
            "raw_metar": None,
        },
    )


def tick(when: datetime) -> EventEnvelope:
    return make_event(EventType.CLOCK_TICK, "clock", when, when, {"sim_time": to_iso_utc(when)})


def ordered(events: Iterable[EventEnvelope]) -> list[EventEnvelope]:
    return sorted(events, key=EventEnvelope.sort_key)


def run(
    events: Iterable[EventEnvelope], config: Settings | None = None, **kwargs: Any
) -> list[Snapshot]:
    engine = FeatureEngine.from_settings(config or load_settings(), **kwargs)
    return list(engine.run(ordered(events)))


def only(snapshots: list[Snapshot], flight_id: str, trigger: str) -> Snapshot:
    found = [s for s in snapshots if s.flight_id == flight_id and s.trigger == trigger]
    assert len(found) == 1, [(s.flight_id, s.trigger, s.snapshot_time) for s in snapshots]
    return found[0]


# --- Worked examples at engine level ------------------------------------------------------------


def test_worked_example_1_engine_at_09_10() -> None:
    config = load_settings(prediction={"horizons_min": [5]})
    snapshots = run(
        [
            scheduled("L1", "AAA", "BBB", at("07:00"), at("08:30")),
            scheduled("L2", "BBB", "CCC", at("09:15"), at("10:45")),
            gate_out("L1", at("07:40"), 40),
            gate_in("L1", at("09:05"), 35),
            metar("AAA", at("09:30"), 10, 12000, 0),  # moves time past 09:10
        ],
        config,
    )
    snapshot = only(snapshots, "L2", "time:h5")
    assert snapshot.snapshot_time == at("09:10")
    assert snapshot.features["prop_delay_est_min"] == 25.0
    assert snapshot.features["inbound_status"] == 3.0
    assert snapshot.features["inbound_arr_overdue_min"] == 0.0
    assert snapshot.features["inbound_arr_delay_est_min"] == 35.0
    assert snapshot.features["slack_min"] == 10.0
    assert snapshot.features["sched_turn_min"] == 45.0
    assert snapshot.max_source_time == at("09:05")


def test_worked_example_2_engine_at_08_00() -> None:
    config = load_settings(prediction={"horizons_min": [150]})
    stats = TableStats(35.0, padding={"UA|AAA|BBB": 8.0, "UA|BBB|CCC": 5.0})
    snapshots = run(
        [
            scheduled("L1", "AAA", "BBB", at("06:00"), at("07:30")),
            scheduled("L2", "BBB", "CCC", at("08:10"), at("09:40")),
            scheduled("L3", "CCC", "DDD", at("10:30"), at("12:00")),
            gate_out("L1", at("06:50"), 50),
            metar("AAA", at("08:30"), 10, 12000, 0),
        ],
        config,
        stats=stats,
    )
    snapshot = only(snapshots, "L3", "time:h150")
    assert snapshot.snapshot_time == at("08:00")
    assert snapshot.features["prop_delay_est_min"] == 17.0
    assert snapshot.features["upstream_unresolved_legs"] == 2.0
    assert snapshot.features["upstream_max_delay_min"] == 50.0
    assert snapshot.features["inbound_status"] == 1.0
    assert snapshot.features["inbound_dep_overdue_min"] == 0.0  # L2 is due at 08:10
    assert snapshot.features["leg_index_of_day"] == 3.0


# --- Processing semantics -----------------------------------------------------------------------


def test_one_time_trigger_per_horizon_in_firing_order() -> None:
    snapshots = run(
        [
            scheduled("L1", "AAA", "BBB", at("12:00"), at("14:00")),
            metar("AAA", at("12:30"), 10, 12000, 0),
        ]
    )
    assert [s.trigger for s in snapshots] == [
        "time:h240",
        "time:h180",
        "time:h120",
        "time:h60",
        "time:h30",
    ]
    assert [s.horizon_min for s in snapshots] == [240, 180, 120, 60, 30]
    assert all(s.features["horizon_min"] == s.horizon_min for s in snapshots)


def test_trigger_before_a_group_does_not_see_that_group() -> None:
    # Trigger at 10:00; the inbound's gate-out is available at 10:01.
    config = load_settings(prediction={"horizons_min": [60]})
    snapshots = run(
        [
            scheduled("L1", "AAA", "BBB", at("08:00"), at("09:30")),
            scheduled("L2", "BBB", "CCC", at("11:00"), at("12:00")),
            gate_out("L1", at("10:01"), 121),
        ],
        config,
    )
    snapshot = only(snapshots, "L2", "time:h60")
    assert snapshot.features["inbound_status"] == 1.0
    assert snapshot.features["inbound_dep_overdue_min"] == 120.0
    assert snapshot.max_source_time < at("10:00")


def test_trigger_at_the_same_instant_sees_that_group() -> None:
    config = load_settings(prediction={"horizons_min": [60]})
    snapshots = run(
        [
            scheduled("L1", "AAA", "BBB", at("08:00"), at("09:30")),
            scheduled("L2", "BBB", "CCC", at("11:00"), at("12:00")),
            gate_out("L1", at("10:00"), 120),
        ],
        config,
    )
    snapshot = only(snapshots, "L2", "time:h60")
    assert snapshot.features["inbound_status"] == 2.0
    assert snapshot.max_source_time == at("10:00")


def test_flight_is_never_scored_after_its_departure_or_cancellation() -> None:
    snapshots = run(
        [
            scheduled("EARLY", "AAA", "BBB", at("12:00"), at("14:00")),
            gate_out("EARLY", at("10:30"), -90),  # left before its 60- and 30-minute triggers
            scheduled("GONE", "AAA", "BBB", at("12:00"), at("14:00"), tail="N2"),
            cancelled("GONE", at("09:00"), tail="N2"),
            metar("AAA", at("13:00"), 10, 12000, 0),
        ]
    )
    assert [s.trigger for s in snapshots if s.flight_id == "EARLY"] == [
        "time:h240",
        "time:h180",
        "time:h120",
    ]
    # The cancellation is known at 09:00, the instant of the h180 trigger: step 2 applies it before
    # step 3 fires that trigger, so only h240 (08:00) remains.
    assert [s.trigger for s in snapshots if s.flight_id == "GONE"] == ["time:h240"]


def test_inbound_events_rescore_the_later_legs_inside_the_window() -> None:
    config = load_settings(prediction={"horizons_min": [30]})
    snapshots = run(
        [
            scheduled("L1", "AAA", "BBB", at("08:00"), at("09:30")),
            scheduled("L2", "BBB", "CCC", at("10:30"), at("12:00")),
            scheduled("L3", "CCC", "AAA", at("13:00"), at("14:00")),
            scheduled("FAR", "AAA", "BBB", at("20:00"), at("21:00")),
            gate_out("L1", at("08:40"), 40),
            gate_in("L1", at("10:05"), 35),
        ],
        config,
    )
    rescored = sorted((s.flight_id, s.trigger) for s in snapshots if s.trigger.startswith("event:"))
    # At 08:40 only L2 (110 min away) is inside the 240-minute window; L3 is 260 min away.
    # At 10:05 both L2 and L3 are; FAR is beyond the window and the 6-hour look-ahead.
    assert rescored == [
        ("L2", TRIGGER_INBOUND_IN),
        ("L2", TRIGGER_INBOUND_OUT),
        ("L3", TRIGGER_INBOUND_IN),
    ]
    out_snapshot = only(snapshots, "L2", TRIGGER_INBOUND_OUT)
    assert out_snapshot.snapshot_time == at("08:40")
    assert out_snapshot.features["inbound_status"] == 2.0


def test_inbound_cancellation_rescores_and_breaks_the_chain() -> None:
    config = load_settings(prediction={"horizons_min": [30]})
    snapshots = run(
        [
            scheduled("L1", "AAA", "BBB", at("08:00"), at("09:30")),
            scheduled("L2", "BBB", "CCC", at("10:30"), at("12:00")),
            cancelled("L1", at("08:00")),
        ],
        config,
    )
    snapshot = only(snapshots, "L2", TRIGGER_INBOUND_CANCELLED)
    assert snapshot.features["is_first_leg"] == 1.0
    assert snapshot.features["inbound_status"] == 0.0


def test_flight_category_change_rescores_departures_from_that_station() -> None:
    config = load_settings(prediction={"horizons_min": [30]})
    snapshots = run(
        [
            scheduled("DEP", "AAA", "BBB", at("12:00"), at("14:00")),
            scheduled("ARR", "BBB", "AAA", at("12:00"), at("14:00"), tail="N2"),
            metar("AAA", at("09:00"), 10, 12000, 0),
            metar("AAA", at("10:00"), 10, 12000, 0),  # same category: nothing
            metar("AAA", at("11:00"), 0.5, 200, 3),  # VFR to LIFR
        ],
        config,
    )
    changed = [s for s in snapshots if s.trigger == TRIGGER_METAR_FLTCAT]
    assert [(s.flight_id, s.snapshot_time) for s in changed] == [("DEP", at("11:10"))]
    assert changed[0].features["o_fltcat"] == 3.0


def test_metar_retrigger_can_be_turned_off() -> None:
    config = load_settings(prediction={"metar_retrigger": "none", "horizons_min": [30]})
    snapshots = run(
        [
            scheduled("DEP", "AAA", "BBB", at("12:00"), at("14:00")),
            metar("AAA", at("09:00"), 10, 12000, 0),
            metar("AAA", at("11:00"), 0.5, 200, 3),
        ],
        config,
    )
    assert not [s for s in snapshots if s.trigger == TRIGGER_METAR_FLTCAT]


def test_triggers_before_the_run_start_are_suppressed() -> None:
    snapshots = run(
        [
            scheduled("L1", "AAA", "BBB", at("12:00"), at("14:00")),
            metar("AAA", at("12:30"), 10, 12000, 0),
        ],
        suppress_before=at("10:00"),
    )
    assert [s.trigger for s in snapshots] == ["time:h120", "time:h60", "time:h30"]


def test_clock_ticks_change_when_snapshots_appear_but_never_what_they_hold() -> None:
    events = [
        scheduled("L1", "AAA", "BBB", at("08:00"), at("09:30")),
        scheduled("L2", "BBB", "CCC", at("11:00"), at("12:00")),
        metar("AAA", at("07:00"), 2, 800, 2),
        gate_out("L1", at("08:20"), 20),
        gate_in("L1", at("09:55"), 25),
        metar("BBB", at("10:30"), 10, 12000, 0),
    ]
    ticks = [tick(at("06:00") + timedelta(minutes=5 * index)) for index in range(80)]
    without = run(events)
    with_ticks = run(events + ticks)
    assert [s.as_row() for s in with_ticks] == [s.as_row() for s in without]


def test_out_of_order_event_is_refused() -> None:
    engine = FeatureEngine.from_settings(load_settings())
    engine.feed(tick(at("10:00")))
    with pytest.raises(OutOfOrderEventError):
        engine.feed(metar("AAA", at("09:00"), 10, 12000, 0))


def test_movement_of_an_unknown_flight_is_counted_not_fatal() -> None:
    engine = FeatureEngine.from_settings(load_settings())
    list(engine.run([gate_out("NOPE", at("08:00"), 5)]))
    assert engine.counters.unknown_flight_events == 1


# --- Feature details ----------------------------------------------------------------------------


def test_snapshot_holds_every_feature_in_schema_order() -> None:
    snapshot = run([scheduled("L1", "AAA", "BBB", at("12:00"), at("14:00")), tick(at("13:00"))])[0]
    assert tuple(snapshot.features) == FEATURE_NAMES


def test_latest_available_metar_is_used_and_a_stale_one_only_gives_its_age() -> None:
    config = load_settings(prediction={"horizons_min": [60, 30]})
    snapshots = run(
        [
            scheduled("L1", "AAA", "BBB", at("12:00"), at("14:00")),
            metar("AAA", at("09:00"), 3, 900, 2),
            metar("AAA", at("10:55"), 1, 400, 3),  # available 11:05, after the 11:00 trigger
            tick(at("13:00")),
        ],
        config,
    )
    h60, h30 = only(snapshots, "L1", "time:h60"), only(snapshots, "L1", "time:h30")
    assert h60.features["o_metar_age_min"] == 120.0
    assert h60.features["o_vis_sm"] == 3.0  # 120 minutes is still within metar_max_age_min
    assert h30.features["o_vis_sm"] == 1.0
    assert h30.features["o_dewpt_spread_c"] == 1.0
    assert math.isnan(h30.features["d_vis_sm"])  # no report at the destination


def test_report_older_than_the_maximum_age_leaves_only_its_age() -> None:
    config = load_settings(prediction={"horizons_min": [30]})
    snapshot = run(
        [
            scheduled("L1", "AAA", "BBB", at("12:00"), at("14:00")),
            metar("AAA", at("09:00"), 3, 900, 2),
            tick(at("13:00")),
        ],
        config,
    )[0]
    assert snapshot.features["o_metar_age_min"] == 150.0
    assert math.isnan(snapshot.features["o_vis_sm"])
    assert math.isnan(snapshot.features["o_fltcat"])


def test_calendar_features_use_origin_local_time() -> None:
    snapshot = run([scheduled("L1", "AAA", "SFO", at("12:00"), at("14:00")), tick(at("13:00"))])[0]
    # 12:00 UTC on Wednesday 2026-07-15 is 08:00 in New York.
    assert snapshot.features["sched_dep_hour_local"] == 8.0
    assert snapshot.features["sched_dep_dow_local"] == 2.0
    assert snapshot.features["sched_dep_month"] == 7.0
    assert snapshot.features["dest_is_hub"] == 1.0
    assert snapshot.features["origin_is_hub"] == 0.0
    assert snapshot.features["origin"] == "AAA"


def test_missing_tail_is_a_first_leg_with_nothing_propagated() -> None:
    snapshot = run(
        [scheduled("L1", "AAA", "BBB", at("12:00"), at("14:00"), tail=None), tick(at("13:00"))]
    )[0]
    assert snapshot.features["is_first_leg"] == 1.0
    assert snapshot.features["prop_delay_est_min"] == 0.0
    assert math.isnan(snapshot.features["sched_turn_min"])


def test_without_stats_or_traffic_the_fallbacks_apply() -> None:
    snapshot = run([scheduled("L1", "AAA", "BBB", at("12:00"), at("14:00")), tick(at("13:00"))])[0]
    assert math.isnan(snapshot.features["o_dep_delay_mean_60m"])  # no gate-out in the last hour
    assert snapshot.features["o_departures_60m"] == 0.0
    assert snapshot.features["o_sched_deps_next_60m"] == 0.0  # its own departure is 60+ min away
    assert math.isnan(snapshot.features["route_del15_rate_12m"])  # TableStats holds no rates
    assert snapshot.features["origin_min_turn_min"] == 35.0


def test_eviction_never_changes_a_snapshot() -> None:
    # Two days of a shuttle with an hourly report: eviction runs many times along the way.
    events: list[EventEnvelope] = []
    for day in range(3):
        for hour in range(0, 24):
            events.append(metar("AAA", at(f"{hour:02d}:00", day), 10, 12000, 0))
        for index, start in enumerate(("06:00", "10:00", "14:00", "18:00")):
            origin, dest = ("AAA", "BBB") if index % 2 == 0 else ("BBB", "AAA")
            dep = at(start, day)
            flight = f"D{day}L{index}"
            events.append(scheduled(flight, origin, dest, dep, dep + timedelta(hours=2)))
            events.append(gate_out(flight, dep + timedelta(minutes=10), 10))
            events.append(gate_in(flight, dep + timedelta(hours=2, minutes=5), 5))
    long_run = run(events)
    last_day = [s for s in long_run if s.sched_dep_utc >= at("00:00", 2)]
    window = [e for e in events if e.available_at >= at("00:00", 2) - timedelta(hours=48)]
    short_run = [s for s in run(window) if s.sched_dep_utc >= at("00:00", 2)]
    assert [s.as_row() for s in last_day] == [s.as_row() for s in short_run]


# --- Point in time (property) -------------------------------------------------------------------

stations = st.sampled_from(["AAA", "BBB", "CCC"])


@st.composite
def event_streams(draw: st.DrawFn) -> list[EventEnvelope]:
    """Random flights on a few tails, with random delays, cancellations and weather."""
    events: list[EventEnvelope] = []
    for index in range(draw(st.integers(min_value=1, max_value=8))):
        tail = draw(st.sampled_from(["N1", "N2", None]))
        origin, dest = draw(stations), draw(stations)
        dep = at("06:00") + timedelta(minutes=15 * draw(st.integers(min_value=0, max_value=48)))
        arr = dep + timedelta(minutes=30 * draw(st.integers(min_value=2, max_value=8)))
        flight = f"F{index}"
        lead = timedelta(hours=draw(st.sampled_from([24, 1])))
        events.append(scheduled(flight, origin, dest, dep, arr, tail=tail, lead=lead))
        fate = draw(st.sampled_from(["flown", "flown", "cancelled", "unknown"]))
        entity = tail or flight
        if fate == "cancelled":
            events.append(cancelled(flight, dep, tail=entity))
        elif fate == "flown":
            delay = draw(st.integers(min_value=-10, max_value=180))
            out_time = dep + timedelta(minutes=delay)
            events.append(gate_out(flight, out_time, float(delay), tail=entity))
            if draw(st.booleans()):
                block = (
                    arr - dep + timedelta(minutes=draw(st.integers(min_value=-15, max_value=60)))
                )
                arr_delay = (out_time + block - arr).total_seconds() / 60
                events.append(gate_in(flight, out_time + block, arr_delay, tail=entity))
    for _ in range(draw(st.integers(min_value=0, max_value=10))):
        observed = at("04:00") + timedelta(
            minutes=10 * draw(st.integers(min_value=0, max_value=120))
        )
        category = draw(st.integers(min_value=0, max_value=3))
        events.append(
            metar(draw(stations), observed, 10.0 - 3 * category, 3000.0 / (1 + category), category)
        )
    return events


@settings(max_examples=150, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(event_streams())
def test_no_snapshot_reads_anything_from_its_future(events: list[EventEnvelope]) -> None:
    window = load_settings().prediction.scoring_window_min
    for snapshot in run(events):
        assert snapshot.max_source_time <= snapshot.snapshot_time
        assert 0 <= snapshot.horizon_min <= window
        assert snapshot.snapshot_time <= snapshot.sched_dep_utc


def test_gate_outs_at_the_origin_count_as_congestion_for_later_departures() -> None:
    config = load_settings(prediction={"horizons_min": [30]})
    snapshots = run(
        [
            scheduled("A", "AAA", "BBB", at("09:00"), at("10:00"), tail="N1"),
            scheduled("B", "AAA", "CCC", at("09:20"), at("10:20"), tail="N2"),
            scheduled("K", "AAA", "BBB", at("10:00"), at("11:00"), tail="N3"),
            gate_out("A", at("09:10"), 10, tail="N1", origin="AAA"),
            gate_out("B", at("09:40"), 20, tail="N2", origin="AAA"),
            tick(at("10:00")),
        ],
        config,
    )
    snapshot = only(snapshots, "K", "time:h30")  # at 09:30: only A has left
    assert snapshot.features["o_departures_60m"] == 1.0
    assert snapshot.features["o_dep_delay_mean_60m"] == 10.0
    assert snapshot.features["o_overdue_deps_now"] == 1.0  # B was due at 09:20
    assert snapshot.max_source_time <= snapshot.snapshot_time
