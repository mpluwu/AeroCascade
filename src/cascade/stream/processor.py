"""The streaming processor: the feature engine fed from Kafka (chapter 06 section 1).

Three layers, so that everything but moving bytes is tested without Kafka:

* ``ProcessorCore`` is the decision logic: one engine per run, created on ``RUN_START`` with
  triggers suppressed before the run's start, fed every event of that run, flushed on
  ``RUN_END``. Events of other runs are ignored (P0 runs one replay at a time). It returns
  scoring requests and collects the airport states the engine records every
  ``feast.push_interval_min`` simulated minutes.
* ``RunLoop`` processes one run from a consumer-like object: it publishes requests, pushes airport
  states to Feast, sends undecodable events to the DLQ, keeps the metrics of chapter 07 §2 and
  commits offsets after its output is delivered (at-least-once).
* ``run_processor`` connects them to Kafka, Postgres and Feast and serves ``/metrics`` and
  ``/healthz`` on ``stream.processor_metrics_port``.

**Restart rebuild.** The engine's state lives only in memory, so a restarted processor reads its run
again from ``start_offset`` and rebuilds it. Everything up to the group's committed offset was
already delivered before the commit, so during that rebuild nothing is published, pushed or
committed; from the committed offset on, output is published again. A message processed but not yet
committed when the old process died is therefore published twice, and the sinks' deterministic ids
store it once (``prediction_id``, chapter 06 §7).

**Which run.** Always the newest one. It is processed while it is active, and also after it ended if
the group's committed offset is still short of the run's ``end_offset`` (recorded by the replay
after ``RUN_END``): that is a processor that crashed, or was down, while the run finished. A newer
run that appears while one is being processed supersedes it, so a replay killed without
``RUN_END`` cannot block the next one.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Protocol, cast

from cascade.common.config import Settings
from cascade.common.logs import get_logger
from cascade.common.timeutils import parse_utc
from cascade.events.schemas import EventEnvelope, EventType
from cascade.features.airport_state import AirportState
from cascade.features.engine import FeatureEngine
from cascade.features.stats import StatsProvider
from cascade.stream.messages import DeadLetter, ScoringRequest, scoring_request
from cascade.stream.sim_runs import ACTIVE_STATUSES, SimRun

if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry

log = get_logger(__name__)

PROCESSOR_GROUP = "cascade-processor"
SCORING_TOPIC = "scoring.requests.v1"
DLQ_TOPIC = "dlq.v1"
_FAILURE_LOG_EVERY = 100


def load_run_stats(settings: Settings, start: datetime, end: datetime) -> StatsProvider | None:
    """Load the monthly statistics a run needs, from warm-up to end, as the backfill does.

    The same tables in batch and streaming are part of parity (ADR-002). A run without them on disk
    falls back to the documented defaults and says so.
    """
    from cascade.common.timeutils import month_range
    from cascade.features.stats_job import load_monthly_stats

    first = (start - timedelta(hours=settings.replay.warmup_hours)).strftime("%Y-%m")
    stats = load_monthly_stats(settings, month_range(first, end.strftime("%Y-%m")))
    if stats is None:
        log.warning("processor.run_without_stats", start=start.isoformat(), end=end.isoformat())
    return stats


@dataclass
class ProcessorCore:
    """Engine lifecycle for one run; returns the requests each event makes due."""

    settings: Settings
    sim_run_id: str
    engine: FeatureEngine | None = None
    finished: bool = False
    counts: dict[str, int] = field(default_factory=dict)

    def handle(self, event: EventEnvelope) -> list[ScoringRequest]:
        """Apply one event of this run; anything from another run is ignored."""
        if event.sim_run_id != self.sim_run_id or self.finished:
            self.counts["ignored"] = self.counts.get("ignored", 0) + 1
            return []
        if event.event_type is EventType.RUN_START:
            start: datetime = parse_utc(str(event.payload["sim_start"]))
            end: datetime = parse_utc(str(event.payload["sim_end"]))
            self.engine = FeatureEngine.from_settings(
                self.settings,
                stats=load_run_stats(self.settings, start, end),
                suppress_before=start,
                sim_run_id=self.sim_run_id,
                airport_states=True,
            )
            return []
        if self.engine is None:
            # The run's start was missed, so state cannot be trusted; nothing is scored.
            self.counts["before_start"] = self.counts.get("before_start", 0) + 1
            return []
        if event.event_type is EventType.RUN_END:
            self.finished = True
            snapshots = self.engine.flush()
        else:
            snapshots = self.engine.feed(event)
        self.counts["events"] = self.counts.get("events", 0) + 1
        return [scoring_request(snapshot, self.sim_run_id) for snapshot in snapshots]

    def drain_states(self) -> list[AirportState]:
        """Return the airport states recorded since the last call."""
        return [] if self.engine is None else self.engine.drain_airport_states()

    @property
    def groups(self) -> int:
        """Event groups the engine has processed, to time each one."""
        return 0 if self.engine is None else self.engine.counters.groups


def choose_run(
    latest: SimRun | None, committed: int | None, finished_here: set[str]
) -> SimRun | None:
    """Return the run to process now, if any (see "Which run" above).

    ``committed`` is the group's committed offset, the next offset it would read. A run that ended
    before ``end_offset`` was recorded (older versions) counts as processed.
    """
    if latest is None or latest.start_offset is None or latest.sim_run_id in finished_here:
        return None
    if latest.status in ACTIVE_STATUSES:
        return latest
    end = latest.notes.get("end_offset")
    if end is not None and (committed is None or committed < int(end)):
        return latest
    return None


def resume_offset(run: SimRun, committed: int | None) -> int:
    """Return the first offset whose output must be published again after a restart."""
    assert run.start_offset is not None
    if committed is None or committed <= run.start_offset:
        return run.start_offset
    return committed


def expected_wall_time(run: SimRun, available_at: datetime) -> float | None:
    """Return when the replay meant to publish an event (epoch seconds), if pacing applies.

    The replay's own formula: ``wall_start + (available_at - sim_start) / speed``. Warm-up events
    and ``--max-speed`` runs are not paced, so they have no expected time.
    """
    wall_start = run.notes.get("wall_start")
    if wall_start is None or run.notes.get("max_speed") or run.speed <= 0:
        return None
    if available_at < run.sim_start:
        return None
    offset = (available_at - run.sim_start).total_seconds() / run.speed
    return parse_utc(str(wall_start)).timestamp() + offset


# --- Metrics (chapter 07 section 2) --------------------------------------------------------------


@dataclass
class ProcessorMetrics:
    """The processor's Prometheus metrics, in their own registry."""

    registry: CollectorRegistry
    events: Any
    sim_time: Any
    wall_lag: Any
    snapshots: Any
    tails: Any
    pending_triggers: Any
    processing: Any
    dead_letters: Any
    feast_rows: Any
    feast_failures: Any
    rebuilt: Any

    @classmethod
    def create(cls, registry: CollectorRegistry | None = None) -> ProcessorMetrics:
        """Create every metric in ``registry`` (a new one by default)."""
        from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

        registry = registry or CollectorRegistry()
        return cls(
            registry=registry,
            events=Counter(
                "cascade_events_consumed_total",
                "Replay events applied by the engine",
                ["event_type"],
                registry=registry,
            ),
            sim_time=Gauge(
                "cascade_sim_time_seconds",
                "Simulated time of the last event, epoch seconds",
                ["sim_run_id"],
                registry=registry,
            ),
            wall_lag=Gauge(
                "cascade_event_wall_lag_seconds",
                "Wall now minus the wall time the replay meant to publish the last event",
                registry=registry,
            ),
            snapshots=Counter(
                "cascade_snapshots_emitted_total",
                "Scoring requests published",
                ["trigger"],
                registry=registry,
            ),
            tails=Gauge("cascade_engine_tails", "Aircraft held by the engine", registry=registry),
            pending_triggers=Gauge(
                "cascade_engine_pending_triggers", "Time triggers not fired yet", registry=registry
            ),
            processing=Histogram(
                "cascade_processing_seconds",
                "Engine time per event group",
                buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
                registry=registry,
            ),
            dead_letters=Counter(
                "cascade_dlq_total", "Messages sent to dlq.v1", ["reason"], registry=registry
            ),
            feast_rows=Counter(
                "cascade_feast_push_rows_total",
                "Airport-state rows pushed to Feast",
                registry=registry,
            ),
            feast_failures=Counter(
                "cascade_feast_push_failures_total",
                "Airport-state pushes that failed",
                registry=registry,
            ),
            rebuilt=Counter(
                "cascade_processor_rebuilt_requests_total",
                "Requests recomputed while rebuilding state and not published again",
                registry=registry,
            ),
        )


# --- Feast ---------------------------------------------------------------------------------------


class StatePusher(Protocol):
    """Where airport states go; Feast in production, a list in tests."""

    def push(self, states: Sequence[AirportState]) -> None:
        """Write the states; raise on failure."""
        ...


class FeastStatePusher:
    """Pushes airport states to the Feast sim project, opened on first use."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._store: Any = None

    def push(self, states: Sequence[AirportState]) -> None:
        """Write one batch of states to the online store."""
        from cascade.featurestore import store as fs

        if self._store is None:
            self._store = fs.open_store(self._settings, "sim")
        fs.push_states(self._store, states)


# --- One run -------------------------------------------------------------------------------------


class Consumer(Protocol):
    """The part of a Kafka consumer the loop uses."""

    def poll(self, timeout: float) -> Any:
        """Return the next message, or ``None`` after ``timeout`` seconds."""
        ...

    def commit(self, message: Any, asynchronous: bool) -> Any:
        """Commit the offset after ``message``."""
        ...


class Publisher(Protocol):
    """The part of ``KafkaBus`` the loop uses."""

    def publish(self, topic: str, key: str, value: bytes, headers: dict[str, str]) -> None:
        """Queue one message."""
        ...

    def flush(self) -> None:
        """Wait until every queued message is delivered."""
        ...


FINISHED_RUN = "finished"
SUPERSEDED_RUN = "superseded"


@dataclass
class RunLoop:
    """Processes one run from its start offset until ``RUN_END`` or a newer run appears.

    ``refresh`` returns the newest run row (status and notes change while a run plays), and is
    called every ``stream.run_poll_s`` seconds of wall time.
    """

    settings: Settings
    run: SimRun
    consumer: Consumer
    bus: Publisher
    pusher: StatePusher
    metrics: ProcessorMetrics
    committed: int | None
    refresh: Callable[[], SimRun | None]
    heartbeat: Callable[[], None] = lambda: None
    clock: Callable[[], float] = time.monotonic
    wall_clock: Callable[[], float] = time.time
    core: ProcessorCore = field(init=False)
    resume_from: int = field(init=False)
    push_failures: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.core = ProcessorCore(self.settings, self.run.sim_run_id)
        self.resume_from = resume_offset(self.run, self.committed)

    def process(self) -> str:
        """Run until the run ends (``"finished"``) or a newer one supersedes it."""
        from cascade.stream.kafka_bus import is_real

        stream = self.settings.stream
        pending = 0
        last: Any = None
        next_check = self.clock() + stream.run_poll_s
        if self.resume_from > (self.run.start_offset or 0):
            log.info(
                "processor.rebuilding",
                sim_run_id=self.run.sim_run_id,
                start_offset=self.run.start_offset,
                resume_from=self.resume_from,
            )
        while not self.core.finished:
            self.heartbeat()
            if self.clock() >= next_check:
                next_check = self.clock() + stream.run_poll_s
                newest = self._refresh()
                if newest is not None and newest.sim_run_id != self.run.sim_run_id:
                    log.warning(
                        "processor.run_superseded",
                        sim_run_id=self.run.sim_run_id,
                        newer=newest.sim_run_id,
                    )
                    return SUPERSEDED_RUN
                if newest is not None:
                    self.run = newest
            message = self.consumer.poll(stream.poll_timeout_s)
            if not is_real(message):
                if pending and last is not None:
                    # Caught up: commit now, which is how the replay sees the warm-up is done.
                    self._commit(last)
                    pending = 0
                continue
            self._handle(message)
            last = message
            pending += 1
            if pending >= stream.commit_every_messages or self.core.finished:
                self._commit(last)
                pending = 0
        log.info("processor.run_done", sim_run_id=self.run.sim_run_id, **self.core.counts)
        return FINISHED_RUN

    def _refresh(self) -> SimRun | None:
        """Read the newest run row; Postgres being away for a moment must not stop the run."""
        try:
            return self.refresh()
        except Exception as error:
            log.warning("processor.run_refresh_failed", error=str(error)[:300])
            return None

    def _replaying(self, message: Any) -> bool:
        return int(message.offset() or 0) < self.resume_from

    def _commit(self, message: Any) -> None:
        """Deliver what is queued, then commit; never below what an earlier process committed."""
        if self._replaying(message):
            return
        self.bus.flush()
        self.consumer.commit(message=message, asynchronous=False)

    def _handle(self, message: Any) -> None:
        """Process one message: engine, then (unless rebuilding) requests, states and the DLQ."""
        from cascade.events.bus import decode_event

        replaying = self._replaying(message)
        try:
            event = decode_event(message.value() or b"")
        except ValueError as error:
            if not replaying:
                self._dead_letter(message, str(error))
            return
        before = self.core.groups
        began = time.perf_counter()
        requests = self.core.handle(event)
        states = self.core.drain_states()
        if self.core.groups != before:
            self.metrics.processing.observe(time.perf_counter() - began)
        self.metrics.events.labels(event.event_type.value).inc()
        if replaying:
            self.metrics.rebuilt.inc(len(requests))
        else:
            for request in requests:
                self.bus.publish(
                    SCORING_TOPIC,
                    request.flight_id,
                    request.model_dump_json().encode(),
                    {"sim_run_id": request.sim_run_id, "trigger": request.trigger},
                )
                self.metrics.snapshots.labels(request.trigger).inc()
            self._push(states)
        self._observe(event)

    def _push(self, states: Sequence[AirportState]) -> None:
        """Push to Feast; a failure is counted and logged, and scoring goes on.

        Feast feeds the dashboard and what-if, never a score, so an unavailable Redis must not stop
        the predictions. The next boundary's push replaces the lost one.
        """
        if not states:
            return
        try:
            self.pusher.push(states)
        except Exception as error:
            self.push_failures += 1
            self.metrics.feast_failures.inc()
            if self.push_failures % _FAILURE_LOG_EVERY == 1:
                log.error(
                    "processor.feast_push_failed",
                    error=str(error)[:500],
                    failures=self.push_failures,
                    hint="is Redis up and the registry applied (make feast-apply)?",
                )
            return
        self.metrics.feast_rows.inc(len(states))

    def _dead_letter(self, message: Any, error: str) -> None:
        letter = DeadLetter(
            source_topic=self.settings.replay.topic,
            partition=message.partition() or 0,
            offset=message.offset() or 0,
            key=(message.key() or b"").decode() or None,
            error=error[:2000],
            payload=(message.value() or b"").decode(errors="replace")[:100_000],
        )
        self.bus.publish(DLQ_TOPIC, letter.key or "", letter.model_dump_json().encode(), {})
        self.metrics.dead_letters.labels("malformed_event").inc()

    def _observe(self, event: EventEnvelope) -> None:
        engine = self.core.engine
        if engine is not None:
            self.metrics.tails.set(engine.tail_count)
            self.metrics.pending_triggers.set(engine.pending_trigger_count)
        self.metrics.sim_time.labels(self.run.sim_run_id).set(event.available_at.timestamp())
        expected = expected_wall_time(self.run, event.available_at)
        if expected is not None:
            self.metrics.wall_lag.set(self.wall_clock() - expected)


# --- The worker ----------------------------------------------------------------------------------


def committed_offset(consumer: Any, topic: str) -> int | None:  # pragma: no cover - needs Kafka
    """Return the processor group's committed offset of the replay topic, if it has one."""
    from confluent_kafka import TopicPartition

    [position] = consumer.committed([TopicPartition(topic, 0)], timeout=10)
    return None if position.offset < 0 else int(position.offset)


def run_processor(settings: Settings) -> None:  # pragma: no cover - exercised by integration runs
    """Serve forever: pick the run to process, process it from its start offset, repeat."""
    from confluent_kafka import Consumer as KafkaConsumer
    from confluent_kafka import TopicPartition

    from cascade.common.db import connect
    from cascade.stream.health import start_health_server, stop_on_sigterm, touch_heartbeat
    from cascade.stream.kafka_bus import KafkaBus, consumer_config
    from cascade.stream.sim_runs import latest_run

    stop_on_sigterm()
    stream = settings.stream
    metrics = ProcessorMetrics.create()
    start_health_server(stream.processor_metrics_port, metrics.registry, stream.heartbeat_max_age_s)
    bus = KafkaBus(settings)
    pusher = FeastStatePusher(settings)
    topic = settings.replay.topic
    finished_here: set[str] = set()

    def newest() -> SimRun | None:
        with connect(settings.postgres) as connection:
            return latest_run(connection)

    while True:
        touch_heartbeat()
        try:
            latest = newest()
        except Exception as error:
            log.warning("processor.run_lookup_failed", error=str(error)[:300])
            time.sleep(stream.run_poll_s)
            continue
        if latest is None or latest.start_offset is None or latest.sim_run_id in finished_here:
            time.sleep(stream.run_poll_s)
            continue
        consumer = KafkaConsumer(consumer_config(settings, PROCESSOR_GROUP))
        try:
            committed = committed_offset(consumer, topic)
            run = choose_run(latest, committed, finished_here)
            if run is None or run.start_offset is None:
                # Ended and fully processed (or ended before end offsets were recorded).
                finished_here.add(latest.sim_run_id)
                continue
            log.info(
                "processor.run_found",
                sim_run_id=run.sim_run_id,
                status=run.status,
                start_offset=run.start_offset,
                committed=committed,
            )
            consumer.assign([TopicPartition(topic, 0, run.start_offset)])
            loop = RunLoop(
                settings,
                run,
                cast(Consumer, consumer),  # confluent's overloads hide that it fits the protocol
                bus,
                pusher,
                metrics,
                committed,
                refresh=newest,
                heartbeat=touch_heartbeat,
            )
            if loop.process() == FINISHED_RUN:
                finished_here.add(run.sim_run_id)
        finally:
            consumer.close()
