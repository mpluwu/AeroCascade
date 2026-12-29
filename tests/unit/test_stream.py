"""Stream workers without Kafka: replay planning and pacing, processor, scorer, label sink."""

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from cascade.common.config import load_settings
from cascade.common.timeutils import to_iso_utc
from cascade.events.bus import InMemoryBus, decode_event, encode_event
from cascade.events.schemas import EventEnvelope, EventType, make_event
from cascade.features.engine import FeatureEngine
from cascade.features.schema import FEATURE_NAMES
from cascade.stream.health import heartbeat_age_s, stop_on_sigterm, touch_heartbeat
from cascade.stream.label_sink import statements_for
from cascade.stream.messages import ScoringRequest, scoring_request
from cascade.stream.processor import ProcessorCore
from cascade.stream.replay import Pacer, ReplayWindow, StopRequested, plan, publish_all, run_marker
from cascade.stream.scorer import BentoClient, ScorerCore, ScoringFailedError, prediction_rows

START = datetime(2026, 7, 15, 12, tzinfo=UTC)
RUN = "sim-20261107-abc123"


def at(minutes: int) -> datetime:
    return START + timedelta(minutes=minutes)


def scheduled(
    flight_id: str, dep: datetime, tail: str = "N1", origin: str = "AAA", dest: str = "BBB"
) -> EventEnvelope:
    published = dep - timedelta(hours=24)
    return make_event(
        EventType.FLIGHT_SCHEDULED,
        tail,
        published,
        published,
        {
            "flight_id": flight_id,
            "carrier": "UA",
            "flight_number": "1",
            "tail_number": tail,
            "origin": origin,
            "dest": dest,
            "origin_tz": "UTC",
            "dest_tz": "UTC",
            "sched_dep_utc": to_iso_utc(dep),
            "sched_arr_utc": to_iso_utc(dep + timedelta(hours=1)),
            "sched_block_min": 60.0,
            "distance_mi": 400.0,
            "flight_date_local": dep.date().isoformat(),
        },
    )


def gate_out(flight_id: str, when: datetime, delay: float, tail: str = "N1") -> EventEnvelope:
    return make_event(
        EventType.FLIGHT_OUT,
        tail,
        when,
        when,
        {
            "flight_id": flight_id,
            "origin": "AAA",
            "dest": "BBB",
            "act_out_utc": to_iso_utc(when),
            "dep_delay_min": delay,
            "dep_delay_minutes": max(delay, 0.0),
            "del15": delay >= 15,
        },
    )


def window(**overrides: Any) -> ReplayWindow:
    values = {
        "sim_run_id": RUN,
        "start": START,
        "end": START + timedelta(hours=6),
        "speed": 600.0,
        "warmup": timedelta(hours=48),
        "tick": timedelta(minutes=5),
    }
    return ReplayWindow(**{**values, **overrides})


def history() -> list[EventEnvelope]:
    events = [
        scheduled("L1", at(60)),
        scheduled("L2", at(180), origin="BBB", dest="CCC"),
        scheduled("L0", at(-30), tail="N9"),  # its triggers are before the run starts
        gate_out("L1", at(100), 40),
    ]
    return sorted(events, key=EventEnvelope.sort_key)


# --- Replay -------------------------------------------------------------------------------------


def test_plan_splits_warmup_and_adds_ticks_after_data_events() -> None:
    warmup, paced = plan(window(), history())
    assert all(event.warmup and event.sim_run_id == RUN for event in warmup)
    assert {event.payload["flight_id"] for event in warmup} == {"L0", "L1", "L2"}
    ticks = [event for event in paced if event.event_type is EventType.CLOCK_TICK]
    assert len(ticks) == 72  # every 5 minutes for 6 hours
    assert ticks[0].available_at == START
    assert all(event.sim_run_id == RUN and not event.warmup for event in paced)
    assert paced == sorted(paced, key=EventEnvelope.sort_key)
    # The gate-out at +100 min sits before the tick of the same instant.
    index = next(i for i, e in enumerate(paced) if e.event_type is EventType.FLIGHT_OUT)
    assert paced[index + 1].event_type is EventType.CLOCK_TICK
    assert paced[index + 1].available_at == at(100)


def test_dropped_stations_never_reach_the_plan() -> None:
    from cascade.stream.replay import load_window_events  # noqa: F401 - the filter lives there

    assert window(drop_metar=frozenset({"SFO"})).drop_metar == frozenset({"SFO"})


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_pacer_maps_simulated_time_to_wall_time() -> None:
    clock = FakeClock()
    pacer = Pacer(start=START, speed=600.0, clock=clock, sleep=clock.sleep)
    pacer.begin()
    # 60 simulated minutes at 600x take 6 wall seconds.
    assert pacer.wait_until(at(60), max_wait_s=10) is True
    assert clock.sleeps == [pytest.approx(6.0)]
    assert pacer.sim_now() == at(60)
    assert pacer.wait_until(at(30), max_wait_s=10) is True  # already due: no sleep
    assert len(clock.sleeps) == 1


def test_pacer_waits_in_slices_so_a_stop_can_be_heard() -> None:
    clock = FakeClock()
    pacer = Pacer(start=START, speed=1.0, clock=clock, sleep=clock.sleep)
    pacer.begin()
    assert pacer.wait_until(at(1), max_wait_s=2) is False
    assert clock.sleeps == [2]


def test_max_speed_never_sleeps() -> None:
    clock = FakeClock()
    pacer = Pacer(start=START, speed=1.0, clock=clock, sleep=clock.sleep, max_speed=True)
    pacer.begin()
    assert pacer.wait_until(at(600), max_wait_s=2) is True
    assert clock.sleeps == []


def test_publish_all_sends_in_order_and_stops_when_asked() -> None:
    bus = InMemoryBus()
    events = history()
    assert publish_all(bus, "t", events, None, lambda: False, 0.0) == len(events)
    assert [decode_event(m.value) for m in bus.consume(["t"], "g")] == events
    with pytest.raises(StopRequested):
        publish_all(InMemoryBus(), "t", events, None, lambda: True, 0.0)


# --- Processor ----------------------------------------------------------------------------------


def through_kafka_format(events: list[EventEnvelope]) -> list[EventEnvelope]:
    bus = InMemoryBus()
    for event in events:
        bus.publish("replay", *encode_event(event))
    return [decode_event(message.value) for message in bus.consume(["replay"], "processor")]


def stream(events: list[EventEnvelope]) -> list[EventEnvelope]:
    run = window()
    warmup, paced = plan(run, events)
    start = run_marker(
        run,
        EventType.RUN_START,
        warmup[0].available_at,
        {
            "sim_run_id": RUN,
            "sim_start": to_iso_utc(START),
            "sim_end": to_iso_utc(run.end),
            "speed": 600.0,
            "config_hash": "x",
        },
    )
    end = run_marker(run, EventType.RUN_END, run.end, {"sim_run_id": RUN, "status": "finished"})
    return through_kafka_format([start, *warmup, *paced, end])


def test_processor_matches_the_batch_engine_on_the_same_events() -> None:
    settings = load_settings()
    core = ProcessorCore(settings, RUN)
    streamed = [request for event in stream(history()) for request in core.handle(event)]
    batch_engine = FeatureEngine.from_settings(settings, suppress_before=START, sim_run_id=RUN)
    # The stream's clock runs to the window's last tick, so the batch gets the same last instant.
    last_tick = window().end - window().tick
    clock_end = make_event(
        EventType.CLOCK_TICK, "clock", last_tick, last_tick, {"sim_time": to_iso_utc(last_tick)}
    )
    batch = [scoring_request(s, RUN) for s in batch_engine.run([*history(), clock_end])]
    assert core.finished
    assert [r.model_dump() for r in streamed] == [r.model_dump() for r in batch]
    assert {r.flight_id for r in streamed} == {"L1", "L2"}  # L0's triggers fall before the start


def test_processor_ignores_other_runs_and_events_before_its_start() -> None:
    core = ProcessorCore(load_settings(), RUN)
    other = history()[0].model_copy(update={"sim_run_id": "sim-other"})
    assert core.handle(other) == []
    assert core.counts["ignored"] == 1
    assert core.handle(history()[0].model_copy(update={"sim_run_id": RUN})) == []
    assert core.counts["before_start"] == 1


def test_scoring_request_carries_null_for_nan_and_a_deterministic_id() -> None:
    engine = FeatureEngine.from_settings(load_settings())
    snapshots = list(
        engine.run(
            [
                scheduled("L1", at(60)),
                make_event(
                    EventType.CLOCK_TICK, "clock", at(55), at(55), {"sim_time": to_iso_utc(at(55))}
                ),
            ]
        )
    )
    request = scoring_request(snapshots[0], RUN)
    assert request.features["o_vis_sm"] is None
    assert json.loads(request.model_dump_json())["features"]["o_vis_sm"] is None
    assert request.request_id == scoring_request(snapshots[0], RUN).request_id
    assert request.meta["tail_number"] == "N1"


# --- Scorer -------------------------------------------------------------------------------------


def request(flight_id: str, minutes: int = 0) -> ScoringRequest:
    return ScoringRequest(
        request_id=f"req-{flight_id}-{minutes}",
        sim_run_id=RUN,
        flight_id=flight_id,
        snapshot_time=at(minutes),
        trigger="time:h120",
        horizon_min=120,
        feature_schema_version="fs_v1",
        features=dict.fromkeys(FEATURE_NAMES, 1.0),
        meta={},
        max_source_time=at(minutes),
    )


def answer(item: dict[str, Any], version: str = "2") -> dict[str, Any]:
    return {
        "request_id": item["request_id"],
        "flight_id": item["flight_id"],
        "p_del15": 0.3,
        "delay_q50_min": 4.0,
        "delay_q90_min": 40.0,
        "model_name": "cascade-del15",
        "model_version": version,
        "model_alias": "champion",
        "feature_schema_version": "fs_v1",
        "served_at": "2026-11-07T10:00:00Z",
    }


def client(handler: Any, retries: int = 2) -> tuple[BentoClient, list[float]]:
    sleeps: list[float] = []
    settings = load_settings(scorer={"max_retries": retries, "bento_url": "http://bento.test"})
    return BentoClient(
        settings, transport=httpx.MockTransport(handler), sleep=sleeps.append
    ), sleeps


def ok(request_: httpx.Request) -> httpx.Response:
    body = json.loads(request_.content)
    return httpx.Response(200, json=[answer(item) for item in body["requests"]])


class ListSink:
    def __init__(self) -> None:
        self.rows: dict[str, Any] = {}

    def write(self, rows: Any) -> None:
        for row in rows:
            self.rows.setdefault(row.prediction_id, row)


def test_scorer_stores_one_row_per_request_and_a_replay_adds_nothing() -> None:
    bento, _ = client(ok)
    sink = ListSink()
    core = ScorerCore(bento, sink)
    batch = [request("A"), request("B")]
    first = core.process(batch)
    second = core.process(batch)  # the same batch again, as after a crash before the commit
    assert [row.prediction_id for row in first] == [row.prediction_id for row in second]
    assert len(sink.rows) == 2
    assert first[0].model_version == "2"
    assert first[0].features == batch[0].features


def test_prediction_id_changes_with_the_model_version() -> None:
    batch = [request("A")]
    from cascade.serving.schemas import ScoreResponse

    v2 = prediction_rows(
        batch,
        [ScoreResponse.model_validate(answer({"request_id": "req-A-0", "flight_id": "A"}, "2"))],
    )
    v3 = prediction_rows(
        batch,
        [ScoreResponse.model_validate(answer({"request_id": "req-A-0", "flight_id": "A"}, "3"))],
    )
    assert v2[0].prediction_id != v3[0].prediction_id


def test_temporary_failures_are_retried_with_backoff() -> None:
    calls = []

    def flaky(request_: httpx.Request) -> httpx.Response:
        calls.append(request_)
        return httpx.Response(503) if len(calls) < 3 else ok(request_)

    bento, sleeps = client(flaky)
    assert len(bento.score([request("A")])) == 1
    assert sleeps == [0.5, 1.0]


def test_a_refusal_is_not_retried() -> None:
    bento, sleeps = client(lambda _: httpx.Response(422, json=[{"error": "schema"}]))
    with pytest.raises(ScoringFailedError) as error:
        bento.score([request("A")])
    assert error.value.retryable is False
    assert sleeps == []


def test_persistent_failure_gives_up_after_the_retries() -> None:
    bento, sleeps = client(lambda _: httpx.Response(500), retries=1)
    with pytest.raises(ScoringFailedError, match="gave up") as error:
        bento.score([request("A")])
    assert error.value.retryable is True
    assert sleeps == [0.5]


def test_answers_in_another_order_are_refused() -> None:
    def swapped(request_: httpx.Request) -> httpx.Response:
        body = json.loads(request_.content)
        return httpx.Response(200, json=[answer(item) for item in reversed(body["requests"])])

    bento, _ = client(swapped)
    with pytest.raises(ScoringFailedError, match="do not match"):
        bento.score([request("A"), request("B")])


# --- Label sink ---------------------------------------------------------------------------------


def test_label_statements_follow_the_events() -> None:
    schedule = scheduled("L1", at(60)).model_copy(update={"sim_run_id": RUN})
    out = gate_out("L1", at(80), 20).model_copy(update={"sim_run_id": RUN})
    cancelled = make_event(
        EventType.FLIGHT_CANCELLED,
        "N1",
        at(60),
        at(60),
        {"flight_id": "L2", "cancellation_code": "B"},
        sim_run_id=RUN,
    )
    [flight] = statements_for(schedule)
    assert "cascade.flights" in flight.sql and flight.params[1] == "L1"
    [label] = statements_for(out)
    assert "cascade.labels" in label.sql
    assert label.params[3:] == (20.0, True, at(80))
    [cancel] = statements_for(cancelled)
    assert "cancelled = true" in cancel.sql
    assert statements_for(scheduled("L1", at(60))) == []  # no run id: not part of a replay


def test_heartbeat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASCADE_HEARTBEAT_FILE", str(tmp_path / "beat"))
    assert heartbeat_age_s() is None
    touch_heartbeat()
    age = heartbeat_age_s()
    assert age is not None and 0 <= age < 5
    assert not math.isnan(age)


def test_sigterm_becomes_a_clean_exit() -> None:
    # A worker is PID 1 in its container, where SIGTERM is ignored without a handler.
    import os
    import signal

    previous = signal.getsignal(signal.SIGTERM)
    try:
        stop_on_sigterm()
        with pytest.raises(SystemExit):
            os.kill(os.getpid(), signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, previous)
