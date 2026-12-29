"""The processor's run loop without Kafka: restart rebuild, run choice, DLQ, Feast push, metrics."""

import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from prometheus_client import CollectorRegistry

from cascade.common.config import Settings, load_settings
from cascade.common.timeutils import to_iso_utc
from cascade.events.bus import encode_event
from cascade.events.schemas import EventEnvelope, EventType, make_event
from cascade.features.airport_state import AirportState
from cascade.stream.health import start_health_server, touch_heartbeat
from cascade.stream.messages import DeadLetter, ScoringRequest
from cascade.stream.processor import (
    DLQ_TOPIC,
    FINISHED_RUN,
    SCORING_TOPIC,
    SUPERSEDED_RUN,
    ProcessorMetrics,
    RunLoop,
    choose_run,
    expected_wall_time,
    resume_offset,
)
from cascade.stream.replay import ReplayWindow, plan, run_marker
from cascade.stream.sim_runs import FINISHED, RUNNING, SimRun

START = datetime(2026, 7, 15, 12, tzinfo=UTC)
RUN = "sim-20261108-aaaaaa"
OFFSET = 1000


def at(minutes: int) -> datetime:
    return START + timedelta(minutes=minutes)


def scheduled(flight_id: str, dep: datetime, tail: str, origin: str, dest: str) -> EventEnvelope:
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


def gate_out(flight_id: str, when: datetime, delay: float, tail: str) -> EventEnvelope:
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


def run_events() -> list[EventEnvelope]:
    """A whole run as the replay publishes it: RUN_START, warm-up, paced events, RUN_END."""
    window = ReplayWindow(
        sim_run_id=RUN,
        start=START,
        end=START + timedelta(hours=6),
        speed=600.0,
        warmup=timedelta(hours=48),
        tick=timedelta(minutes=5),
    )
    history = sorted(
        [
            scheduled("L1", at(60), "N1", "AAA", "BBB"),
            scheduled("L2", at(180), "N1", "BBB", "CCC"),
            scheduled("L3", at(200), "N2", "AAA", "CCC"),
            gate_out("L1", at(100), 40, "N1"),
        ],
        key=EventEnvelope.sort_key,
    )
    warmup, paced = plan(window, history)
    start = run_marker(
        window,
        EventType.RUN_START,
        warmup[0].available_at,
        {
            "sim_run_id": RUN,
            "sim_start": to_iso_utc(START),
            "sim_end": to_iso_utc(window.end),
            "speed": 600.0,
            "config_hash": "x",
        },
    )
    end = run_marker(window, EventType.RUN_END, window.end, {"sim_run_id": RUN, "status": "ok"})
    return [start, *warmup, *paced, end]


@dataclass
class FakeMessage:
    payload: bytes
    position: int
    key_bytes: bytes = b"k"

    def value(self) -> bytes:
        return self.payload

    def key(self) -> bytes:
        return self.key_bytes

    def offset(self) -> int:
        return self.position

    def partition(self) -> int:
        return 0

    def error(self) -> None:
        return None


@dataclass
class FakeConsumer:
    """Serves messages from ``start``; ``crash_after`` raises once that many were served.

    ``stop_when_drained`` raises after the first empty poll, for streams with no ``RUN_END``.
    """

    messages: list[FakeMessage]
    start: int
    crash_after: int | None = None
    stop_when_drained: bool = False
    commits: list[int] = field(default_factory=list)
    served: int = 0
    drained: bool = False

    def __post_init__(self) -> None:
        self._iter: Iterator[FakeMessage] = iter(
            [m for m in self.messages if m.position >= self.start]
        )

    def poll(self, timeout: float) -> FakeMessage | None:
        if self.crash_after is not None and self.served >= self.crash_after:
            raise SystemExit("killed")
        self.served += 1
        message = next(self._iter, None)
        if message is None and self.stop_when_drained:
            if self.drained:
                raise SystemExit("drained")
            self.drained = True
        return message

    def commit(self, message: FakeMessage, asynchronous: bool) -> None:
        self.commits.append(message.position + 1)


@dataclass
class FakeBus:
    published: list[tuple[str, str, bytes]] = field(default_factory=list)
    delivered: int = 0

    def publish(self, topic: str, key: str, value: bytes, headers: dict[str, str]) -> None:
        self.published.append((topic, key, value))

    def flush(self) -> None:
        self.delivered = len(self.published)

    def requests(self) -> list[ScoringRequest]:
        return [
            ScoringRequest.model_validate_json(v)
            for t, _, v in self.published
            if t == SCORING_TOPIC
        ]


@dataclass
class ListPusher:
    states: list[AirportState] = field(default_factory=list)
    fail: bool = False

    def push(self, states: Any) -> None:
        if self.fail:
            raise ConnectionError("redis down")
        self.states.extend(states)


def messages(events: list[EventEnvelope]) -> list[FakeMessage]:
    return [FakeMessage(encode_event(e)[1], OFFSET + i) for i, e in enumerate(events)]


def sim_run(**overrides: Any) -> SimRun:
    values: dict[str, Any] = {
        "sim_run_id": RUN,
        "sim_start": START,
        "sim_end": START + timedelta(hours=6),
        "speed": 600.0,
        "status": RUNNING,
        "start_offset": OFFSET,
        "champion_version": "4",
        "config_hash": "x",
        "notes": {},
    }
    return SimRun(**{**values, **overrides})


def settings_() -> Settings:
    return load_settings(stream={"commit_every_messages": 50, "run_poll_s": 1e9})


def loop(
    consumer: FakeConsumer,
    bus: FakeBus,
    pusher: ListPusher | None = None,
    committed: int | None = None,
    refresh: Any = None,
) -> RunLoop:
    return RunLoop(
        settings_(),
        sim_run(),
        consumer,
        bus,
        pusher or ListPusher(),
        ProcessorMetrics.create(CollectorRegistry()),
        committed,
        refresh=refresh or (lambda: None),
    )


def sample(metrics: ProcessorMetrics, name: str, **labels: str) -> float:
    value = metrics.registry.get_sample_value(name, labels or None)
    return 0.0 if value is None else value


# --- Which run, and from where -------------------------------------------------------------------


def test_an_active_run_is_always_processed() -> None:
    assert choose_run(sim_run(), committed=None, finished_here=set()) == sim_run()
    assert choose_run(sim_run(), committed=OFFSET + 9999, finished_here=set()) == sim_run()


def test_an_ended_run_is_caught_up_only_if_the_group_is_short_of_its_end() -> None:
    ended = sim_run(status=FINISHED, notes={"end_offset": OFFSET + 500})
    assert choose_run(ended, committed=OFFSET + 200, finished_here=set()) == ended
    assert choose_run(ended, committed=None, finished_here=set()) == ended
    assert choose_run(ended, committed=OFFSET + 500, finished_here=set()) is None


def test_runs_ended_before_end_offsets_were_recorded_are_left_alone() -> None:
    assert choose_run(sim_run(status=FINISHED), committed=None, finished_here=set()) is None


def test_a_run_finished_by_this_process_is_not_taken_again() -> None:
    assert choose_run(sim_run(), committed=None, finished_here={RUN}) is None
    assert choose_run(None, committed=None, finished_here=set()) is None
    assert choose_run(sim_run(start_offset=None), None, set()) is None


def test_output_resumes_at_the_committed_offset_inside_the_run() -> None:
    assert resume_offset(sim_run(), None) == OFFSET
    assert resume_offset(sim_run(), OFFSET - 10) == OFFSET  # an earlier run's commit
    assert resume_offset(sim_run(), OFFSET + 42) == OFFSET + 42


def test_expected_wall_time_uses_the_replay_pacing_formula() -> None:
    wall_start = datetime(2026, 11, 8, 10, tzinfo=UTC)
    run = sim_run(notes={"wall_start": to_iso_utc(wall_start)})
    assert expected_wall_time(run, at(60)) == pytest.approx(wall_start.timestamp() + 6.0)
    assert expected_wall_time(run, at(-1)) is None  # warm-up is not paced
    assert expected_wall_time(sim_run(), at(60)) is None  # pacing has not begun
    max_speed = sim_run(notes={"wall_start": to_iso_utc(wall_start), "max_speed": True})
    assert expected_wall_time(max_speed, at(60)) is None


# --- One run -------------------------------------------------------------------------------------


def test_a_whole_run_publishes_every_request_pushes_states_and_commits_at_the_end() -> None:
    events = run_events()
    consumer, bus, pusher = FakeConsumer(messages(events), OFFSET), FakeBus(), ListPusher()
    run_loop = loop(consumer, bus, pusher)
    assert run_loop.process() == FINISHED_RUN
    requests = bus.requests()
    assert {r.flight_id for r in requests} == {"L1", "L2", "L3"}
    assert len({r.request_id for r in requests}) == len(requests)
    assert consumer.commits[-1] == OFFSET + len(events)
    assert consumer.commits == sorted(consumer.commits)
    assert bus.delivered == len(bus.published)  # flushed before the last commit
    # Airport states every 15 simulated minutes from the start, none from the warm-up.
    times = sorted({s.as_of for s in pusher.states})
    assert times[0] == START
    assert {b - a for a, b in pairwise(times)} == {timedelta(minutes=15)}
    metrics = run_loop.metrics
    assert sample(metrics, "cascade_feast_push_rows_total") == len(pusher.states)
    assert sample(metrics, "cascade_events_consumed_total", event_type="CLOCK_TICK") == 72
    by_trigger = sum(
        sample(metrics, "cascade_snapshots_emitted_total", trigger=t)
        for t in {r.trigger for r in requests}
    )
    assert by_trigger == len(requests)
    assert sample(metrics, "cascade_sim_time_seconds", sim_run_id=RUN) == pytest.approx(
        events[-1].available_at.timestamp()
    )
    assert sample(metrics, "cascade_processing_seconds_count") > 0


def test_a_restart_rebuilds_from_the_start_and_publishes_only_what_was_not_committed() -> None:
    """T4.8 at unit level: kill mid-run, restart, nothing lost and only uncommitted work again."""
    events = run_events()
    all_messages = messages(events)
    reference = FakeBus()
    loop(FakeConsumer(all_messages, OFFSET), reference).process()
    expected = {r.request_id for r in reference.requests()}

    first_bus = FakeBus()
    crashed = FakeConsumer(all_messages, OFFSET, crash_after=len(events) - 20)
    with pytest.raises(SystemExit):
        loop(crashed, first_bus).process()
    committed = crashed.commits[-1]
    assert OFFSET < committed < OFFSET + len(events)
    delivered = {r.request_id for r in first_bus.requests()[: first_bus.delivered]}

    second_bus = FakeBus()
    restarted = FakeConsumer(all_messages, OFFSET)
    second = loop(restarted, second_bus, committed=committed)
    assert second.process() == FINISHED_RUN
    republished = {r.request_id for r in second_bus.requests()}
    assert delivered | republished == expected  # nothing lost
    assert all(c >= committed for c in restarted.commits)  # never commits backwards
    assert sample(second.metrics, "cascade_processor_rebuilt_requests_total") > 0
    # What the messages before the commit produced was delivered and is not published again.
    prefix = FakeBus()
    with pytest.raises(SystemExit):
        loop(
            FakeConsumer(all_messages[: committed - OFFSET], OFFSET, stop_when_drained=True), prefix
        ).process()
    before_commit = {r.request_id for r in prefix.requests()}
    assert before_commit
    assert before_commit <= delivered
    assert before_commit.isdisjoint(republished)


def test_rebuilt_requests_equal_the_first_process_requests() -> None:
    events = run_events()
    reference = FakeBus()
    loop(FakeConsumer(messages(events), OFFSET), reference).process()
    resumed = FakeBus()
    loop(FakeConsumer(messages(events), OFFSET), resumed, committed=OFFSET + 30).process()
    by_id = {r.request_id: r for r in reference.requests()}
    for request in resumed.requests():
        assert request == by_id[request.request_id]


def test_a_malformed_event_goes_to_the_dlq_and_processing_continues() -> None:
    events = run_events()
    broken = [*messages(events[:5]), FakeMessage(b"{not json", OFFSET + 5)]
    broken += [replace(m, position=m.position + 1) for m in messages(events)[5:]]
    bus = FakeBus()
    run_loop = loop(FakeConsumer(broken, OFFSET), bus)
    assert run_loop.process() == FINISHED_RUN
    [letter] = [DeadLetter.model_validate_json(v) for t, _, v in bus.published if t == DLQ_TOPIC]
    assert letter.offset == OFFSET + 5
    assert letter.payload == "{not json"
    assert sample(run_loop.metrics, "cascade_dlq_total", reason="malformed_event") == 1
    assert {r.flight_id for r in bus.requests()} == {"L1", "L2", "L3"}


def test_a_feast_outage_is_counted_and_scoring_goes_on() -> None:
    bus = FakeBus()
    run_loop = loop(FakeConsumer(messages(run_events()), OFFSET), bus, ListPusher(fail=True))
    assert run_loop.process() == FINISHED_RUN
    assert {r.flight_id for r in bus.requests()} == {"L1", "L2", "L3"}
    assert sample(run_loop.metrics, "cascade_feast_push_failures_total") > 0
    assert sample(run_loop.metrics, "cascade_feast_push_rows_total") == 0


def test_a_newer_run_supersedes_one_that_never_ends() -> None:
    events = run_events()[:-1]  # the replay was killed: no RUN_END
    newer = sim_run(sim_run_id="sim-20261108-bbbbbb")
    calls = iter([None, None, newer])
    run_loop = RunLoop(
        load_settings(stream={"run_poll_s": 1e-9}),
        sim_run(),
        FakeConsumer(messages(events), OFFSET),
        FakeBus(),
        ListPusher(),
        ProcessorMetrics.create(CollectorRegistry()),
        None,
        refresh=lambda: next(calls, newer),
    )
    assert run_loop.process() == SUPERSEDED_RUN


def test_the_run_row_is_refreshed_so_the_wall_lag_appears_once_pacing_begins() -> None:
    wall_start = datetime.now(UTC) - timedelta(seconds=30)
    paced = sim_run(notes={"wall_start": to_iso_utc(wall_start)})
    run_loop = RunLoop(
        load_settings(stream={"run_poll_s": 1e-9}),
        sim_run(),
        FakeConsumer(messages(run_events()), OFFSET),
        FakeBus(),
        ListPusher(),
        ProcessorMetrics.create(CollectorRegistry()),
        None,
        refresh=lambda: paced,
    )
    run_loop.process()
    # The last event (RUN_END at +6 h) was due 36 s after wall_start at 600x: about 6 s early.
    assert sample(run_loop.metrics, "cascade_event_wall_lag_seconds") == pytest.approx(-6, abs=2)


# --- Health and metrics endpoint -----------------------------------------------------------------


def get(port: int, path: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_health_server_serves_metrics_and_a_heartbeat_based_healthz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CASCADE_HEARTBEAT_FILE", str(tmp_path / "hb"))
    metrics = ProcessorMetrics.create(CollectorRegistry())
    metrics.events.labels("FLIGHT_OUT").inc()
    server = start_health_server(0, metrics.registry, max_age_s=60, host="127.0.0.1")
    port = server.server_address[1]
    try:
        status, body = get(port, "/healthz")
        assert status == 503
        assert json.loads(body)["status"] == "stale"
        touch_heartbeat()
        status, body = get(port, "/healthz")
        assert status == 200
        assert json.loads(body)["status"] == "ok"
        status, body = get(port, "/metrics")
        assert status == 200
        assert b'cascade_events_consumed_total{event_type="FLIGHT_OUT"} 1.0' in body
        assert get(port, "/nope")[0] == 404
    finally:
        server.shutdown()


def test_a_failed_run_lookup_keeps_the_current_run_going() -> None:
    def broken() -> SimRun | None:
        raise ConnectionError("postgres is restarting")

    bus = FakeBus()
    run_loop = RunLoop(
        load_settings(stream={"run_poll_s": 1e-9}),
        sim_run(),
        FakeConsumer(messages(run_events()), OFFSET),
        bus,
        ListPusher(),
        ProcessorMetrics.create(CollectorRegistry()),
        None,
        refresh=broken,
    )
    assert run_loop.process() == FINISHED_RUN
    assert {r.flight_id for r in bus.requests()} == {"L1", "L2", "L3"}
