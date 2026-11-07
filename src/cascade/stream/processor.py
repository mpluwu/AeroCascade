"""The streaming processor: the feature engine fed from Kafka (chapter 06 section 1).

``ProcessorCore`` is the whole decision logic and touches no Kafka: one engine per run, created on
``RUN_START`` with triggers suppressed before the run's start, fed every event of that run, flushed
on ``RUN_END``. Events of other runs are ignored (P0 runs one replay at a time). The Kafka loop in
``run_processor`` only moves bytes: it reads from the active run's ``start_offset``, publishes the
requests and commits offsets after they are delivered (at-least-once). Restarting therefore
rebuilds the state from ``start_offset`` and re-emits requests whose ids are deterministic, so the
idempotent sinks store each prediction once.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from cascade.common.config import Settings
from cascade.common.logs import get_logger
from cascade.common.timeutils import parse_utc
from cascade.events.schemas import EventEnvelope, EventType
from cascade.features.engine import FeatureEngine
from cascade.features.stats import StatsProvider
from cascade.stream.messages import ScoringRequest, scoring_request

log = get_logger(__name__)

PROCESSOR_GROUP = "cascade-processor"
SCORING_TOPIC = "scoring.requests.v1"
DLQ_TOPIC = "dlq.v1"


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


def run_processor(settings: Settings) -> None:  # pragma: no cover - exercised by integration runs
    """Serve forever: wait for an active run, process it from its start offset, repeat."""
    from confluent_kafka import Consumer, TopicPartition
    from prometheus_client import Counter, start_http_server

    from cascade.common.db import connect
    from cascade.events.bus import decode_event
    from cascade.stream.health import stop_on_sigterm, touch_heartbeat
    from cascade.stream.kafka_bus import KafkaBus, consumer_config, is_real
    from cascade.stream.messages import DeadLetter
    from cascade.stream.sim_runs import active_run

    stop_on_sigterm()
    events_total = Counter("cascade_processor_events_total", "Replay events applied", ["type"])
    requests_total = Counter("cascade_processor_requests_total", "Scoring requests", ["trigger"])
    start_http_server(settings.stream.processor_metrics_port)
    bus = KafkaBus(settings)
    topic = settings.replay.topic
    stream = settings.stream
    while True:
        touch_heartbeat()
        with connect(settings.postgres) as connection:
            run = active_run(connection)
        if run is None or run.start_offset is None:
            time.sleep(stream.run_poll_s)
            continue
        log.info("processor.run_found", sim_run_id=run.sim_run_id, start_offset=run.start_offset)
        consumer = Consumer(consumer_config(settings, PROCESSOR_GROUP))
        consumer.assign([TopicPartition(topic, 0, run.start_offset)])
        core = ProcessorCore(settings, run.sim_run_id)
        pending = 0
        last = None
        try:
            while not core.finished:
                touch_heartbeat()
                message = consumer.poll(stream.poll_timeout_s)
                if not is_real(message):
                    if pending and last is not None:
                        # Caught up: commit now, which is how the replay sees the warm-up is done.
                        bus.flush()
                        consumer.commit(message=last, asynchronous=False)
                        pending = 0
                    continue
                assert message is not None
                last = message
                try:
                    event = decode_event(message.value() or b"")
                except ValueError as error:
                    letter = DeadLetter(
                        source_topic=topic,
                        partition=message.partition() or 0,
                        offset=message.offset() or 0,
                        key=(message.key() or b"").decode() or None,
                        error=str(error)[:2000],
                        payload=(message.value() or b"").decode(errors="replace")[:100_000],
                    )
                    bus.publish(DLQ_TOPIC, letter.key or "", letter.model_dump_json().encode(), {})
                    continue
                events_total.labels(event.event_type.value).inc()
                for request in core.handle(event):
                    bus.publish(
                        SCORING_TOPIC,
                        request.flight_id,
                        request.model_dump_json().encode(),
                        {"sim_run_id": request.sim_run_id, "trigger": request.trigger},
                    )
                    requests_total.labels(request.trigger.split(":")[0]).inc()
                pending += 1
                if pending >= stream.commit_every_messages or core.finished:
                    bus.flush()
                    consumer.commit(message=message, asynchronous=False)
                    pending = 0
            log.info("processor.run_done", sim_run_id=run.sim_run_id, **core.counts)
        finally:
            consumer.close()
        # Wait until the run's row leaves the active states, so it is not picked up again.
        while True:
            touch_heartbeat()
            with connect(settings.postgres) as connection:
                current = active_run(connection)
            if current is None or current.sim_run_id != run.sim_run_id:
                break
            time.sleep(stream.run_poll_s)
