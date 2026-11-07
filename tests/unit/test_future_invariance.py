"""Leakage guards (04 §10): the future cannot change a snapshot, and the guards notice when it does.

The metamorphic test deletes or changes events that became available after a cut-off and checks
that every snapshot taken at or before the cut-off is byte-identical. Both runs end with the same
clock tick, as a replay does, so deleting events cannot stop time early.

The sensitivity tests build a real leak and require the checks to catch it. A leak needs two faults
at once: state that already holds a later event (here, an engine that applies a group before firing
the triggers due earlier) and a read that skips the as-of check (here, ``departed_by`` ignoring T).
The ordering fault alone leaks nothing, because every read, the lifecycle rule included, asks
"as of T". That is defence in depth. Before the lifecycle rule asked it, the ordering fault alone
silently dropped the triggers of a flight whose departure was applied early; this test found it.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from cascade.common.config import load_settings
from cascade.common.timeutils import to_iso_utc
from cascade.events.schemas import EventEnvelope, EventType, make_event
from cascade.features.backfill import SnapshotTable
from cascade.features.engine import FeatureEngine, Snapshot
from cascade.features.guards import PointInTimeError, assert_point_in_time
from cascade.features.stats import TableStats
from cascade.rotation.chains import Leg

DAY = datetime(2026, 7, 15, tzinfo=UTC)
STATIONS = ("AAA", "BBB", "CCC")


def at(minutes: int) -> datetime:
    return DAY + timedelta(minutes=minutes)


def scheduled(
    flight: str, tail: str | None, origin: str, dest: str, dep: datetime, arr: datetime
) -> EventEnvelope:
    published = dep - timedelta(hours=24)
    return make_event(
        EventType.FLIGHT_SCHEDULED,
        tail or flight,
        published,
        published,
        {
            "flight_id": flight,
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


def movement(
    kind: EventType, flight: str, entity: str, when: datetime, origin: str, dest: str, delay: float
) -> EventEnvelope:
    payload: dict[str, Any] = {"flight_id": flight, "origin": origin, "dest": dest}
    if kind is EventType.FLIGHT_OUT:
        payload.update(
            act_out_utc=to_iso_utc(when),
            dep_delay_min=delay,
            dep_delay_minutes=max(delay, 0.0),
            del15=delay >= 15,
        )
    else:
        payload.update(act_in_utc=to_iso_utc(when), arr_delay_min=delay)
    return make_event(kind, entity, when, when, payload)


def metar(station: str, observed: datetime, vis: float, category: float) -> EventEnvelope:
    return make_event(
        EventType.METAR_OBSERVED,
        station,
        observed,
        observed + timedelta(minutes=10),
        {
            "station": station,
            "iem_sid": station,
            "obs_time_utc": to_iso_utc(observed),
            "temp_c": 20.0,
            "dewpoint_c": 15.0,
            "wind_dir_deg": 200.0,
            "wind_kt": 7.0,
            "gust_kt": None,
            "vis_sm": vis,
            "ceiling_ft": 1000.0 * (4 - category),
            "fltcat": category,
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


@st.composite
def streams(draw: st.DrawFn) -> list[EventEnvelope]:
    """Random rotations with movements and weather, sorted into the log's order."""
    events: list[EventEnvelope] = []
    for index in range(draw(st.integers(min_value=2, max_value=8))):
        tail = draw(st.sampled_from(["N1", "N2", None]))
        origin, dest = draw(st.sampled_from(STATIONS)), draw(st.sampled_from(STATIONS))
        dep = at(360 + 15 * draw(st.integers(min_value=0, max_value=40)))
        arr = dep + timedelta(minutes=30 * draw(st.integers(min_value=2, max_value=6)))
        flight = f"F{index}"
        events.append(scheduled(flight, tail, origin, dest, dep, arr))
        if draw(st.booleans()):
            delay = float(draw(st.integers(min_value=-5, max_value=120)))
            out = dep + timedelta(minutes=delay)
            events.append(
                movement(EventType.FLIGHT_OUT, flight, tail or flight, out, origin, dest, delay)
            )
            if draw(st.booleans()):
                landed = out + (arr - dep)
                events.append(
                    movement(
                        EventType.FLIGHT_IN, flight, tail or flight, landed, origin, dest, delay
                    )
                )
    for _ in range(draw(st.integers(min_value=0, max_value=12))):
        observed = at(300 + 10 * draw(st.integers(min_value=0, max_value=80)))
        category = float(draw(st.integers(min_value=0, max_value=3)))
        events.append(
            metar(draw(st.sampled_from(STATIONS)), observed, 10.0 - 3 * category, category)
        )
    return sorted(events, key=EventEnvelope.sort_key)


END = at(48 * 60)


def run(
    events: list[EventEnvelope], engine_class: type[FeatureEngine] = FeatureEngine
) -> list[Snapshot]:
    """Run the events, then a final clock tick, so every trigger before the tick fires."""
    config = load_settings()
    engine = engine_class.from_settings(config, stats=TableStats(35.0, padding={"UA|AAA|BBB": 5.0}))
    tick = make_event(EventType.CLOCK_TICK, "clock", END, END, {"sim_time": to_iso_utc(END)})
    return list(engine.run([*sorted(events, key=EventEnvelope.sort_key), tick]))


def perturb(event: EventEnvelope, rule: int) -> EventEnvelope | None:
    """Delete an event or change its numbers; its time and identity stay."""
    if rule == 0:
        return None
    payload = dict(event.payload)
    for key in ("dep_delay_min", "dep_delay_minutes", "arr_delay_min"):
        if key in payload:
            payload[key] = float(payload[key]) + 77.0
    if "vis_sm" in payload:
        payload.update(vis_sm=0.25, fltcat=3.0)
    if "sched_block_min" in payload:
        payload["distance_mi"] = 9999.0
    return event.model_copy(update={"payload": payload})


def rows_until(snapshots: list[Snapshot], cutoff: datetime) -> list[dict[str, Any]]:
    return [s.as_row() for s in snapshots if s.snapshot_time <= cutoff]


@settings(max_examples=60, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(streams(), st.integers(min_value=0, max_value=2), st.data())
def test_changing_the_future_never_changes_a_past_snapshot(
    events: list[EventEnvelope], rule: int, data: st.DataObject
) -> None:
    original = run(events)
    if not original:
        return
    cutoff = data.draw(st.sampled_from([s.snapshot_time for s in original]))
    changed = [
        new
        for event in events
        if (new := (perturb(event, rule) if event.available_at > cutoff else event)) is not None
    ]
    assert rows_until(run(changed), cutoff) == rows_until(original, cutoff)


class LookaheadEngine(FeatureEngine):
    """A deliberately faulty engine: it applies a group before firing the triggers due earlier."""

    def _process(self, moment: datetime, group: list[EventEnvelope]) -> list[Snapshot]:
        event_triggers: set[tuple[str, str]] = set()
        for event in sorted(group, key=EventEnvelope.sort_key):
            self._apply(event, moment, event_triggers)
        snapshots = self._fire_before(moment)
        snapshots.extend(self._fire_at(moment, event_triggers))
        self._clock = moment
        return snapshots


def leaky_case() -> list[EventEnvelope]:
    # Trigger for K at 10:00 (h60); the inbound's gate-out becomes known at 10:01.
    return [
        scheduled("L1", "N1", "AAA", "BBB", at(480), at(570)),
        scheduled("K", "N1", "BBB", "CCC", at(660), at(720)),
        movement(EventType.FLIGHT_OUT, "L1", "N1", at(601), "AAA", "BBB", 121.0),
    ]


@pytest.fixture
def unfiltered_departures(monkeypatch: pytest.MonkeyPatch) -> None:
    """The second fault: a departure counts as known whatever the snapshot's time."""
    monkeypatch.setattr(Leg, "departed_by", lambda self, as_of: self.out_at is not None)


def test_the_point_in_time_guard_catches_a_real_leak(unfiltered_departures: None) -> None:
    table = SnapshotTable()
    for snapshot in run(leaky_case(), LookaheadEngine):
        table.add(snapshot)
    with pytest.raises(PointInTimeError, match="max_source_time > snapshot_time"):
        assert_point_in_time(table.frame(), 240)


def test_the_metamorphic_check_catches_a_real_leak(unfiltered_departures: None) -> None:
    cutoff = at(600)
    leaky = rows_until(run(leaky_case(), LookaheadEngine), cutoff)
    without_future = rows_until(run(leaky_case()[:2], LookaheadEngine), cutoff)
    assert leaky != without_future


def test_the_ordering_fault_alone_leaks_nothing() -> None:
    cutoff = at(600)
    early = rows_until(run(leaky_case(), LookaheadEngine), cutoff)
    assert early == rows_until(run(leaky_case()[:2], LookaheadEngine), cutoff)


def test_the_real_engine_passes_both_checks_on_the_same_case() -> None:
    table = SnapshotTable()
    for snapshot in run(leaky_case()):
        table.add(snapshot)
    assert_point_in_time(table.frame(), 240)
    cutoff = at(600)
    assert rows_until(run(leaky_case()), cutoff) == rows_until(run(leaky_case()[:2]), cutoff)


def test_guard_also_refuses_rows_after_departure_or_outside_the_window() -> None:
    frame = pd.DataFrame(
        {
            "snapshot_time": [at(100), at(200)],
            "max_source_time": [at(90), at(190)],
            "sched_dep_utc": [at(150), at(150)],
            "horizon_min": [50.0, -50.0],
        }
    )
    with pytest.raises(PointInTimeError) as error:
        assert_point_in_time(frame, 240)
    assert "snapshot_time > sched_dep_utc" in str(error.value)
    assert "horizon outside the scoring window" in str(error.value)
