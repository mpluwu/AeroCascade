"""``cascade replay run``: connects the replay plan to Kafka and Postgres (chapter 03 section 7)."""

from __future__ import annotations

import time
from datetime import datetime, timedelta

from cascade.common.config import Settings
from cascade.common.logs import get_logger
from cascade.common.timeutils import to_iso_utc, utc_now
from cascade.events.bus import encode_event
from cascade.events.schemas import EventType
from cascade.stream.replay import (
    Pacer,
    ReplayWindow,
    StopRequested,
    envelopes,
    load_window_events,
    plan,
    publish_all,
    run_marker,
)
from cascade.stream.sim_runs import (
    ABORTED,
    FINISHED,
    RUNNING,
    STARTING,
    STOP_REQUESTED,
    SimRun,
    create_run,
    get_status,
    new_run_id,
    set_status,
)

log = get_logger(__name__)

_WATERMARK_TIMEOUT_S = 10.0


def champion_version(settings: Settings) -> str | None:
    """Ask the registry which version is champion; ``None`` if MLflow cannot say."""
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=settings.mlflow.tracking_uri)
        version = client.get_model_version_by_alias(
            settings.registry.model_name, settings.registry.champion_alias
        )
    except Exception as error:
        log.warning("replay.champion_unknown", error=str(error))
        return None
    return str(version.version)


def topic_end_offset(settings: Settings, topic: str) -> int:
    """Return the next offset of the single-partition replay topic."""
    from confluent_kafka import Consumer, TopicPartition

    from cascade.stream.kafka_bus import consumer_config

    consumer = Consumer(consumer_config(settings, "cascade-replay-watermark"))
    try:
        _, high = consumer.get_watermark_offsets(
            TopicPartition(topic, 0), timeout=_WATERMARK_TIMEOUT_S
        )
    finally:
        consumer.close()
    return int(high)


def processor_caught_up(settings: Settings, topic: str, target: int, timeout_s: float) -> bool:
    """Wait until the processor group has committed offset ``target``; return whether it did.

    Pacing starts only after the processor has applied the warm-up. Otherwise the first simulated
    minutes are scored late while it works through the backlog, which a live system never sees:
    its history is loaded before it goes live. Reading committed offsets does not join the group.
    """
    from confluent_kafka import Consumer, TopicPartition

    from cascade.stream.kafka_bus import consumer_config
    from cascade.stream.processor import PROCESSOR_GROUP

    consumer = Consumer(consumer_config(settings, PROCESSOR_GROUP))
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            [committed] = consumer.committed(
                [TopicPartition(topic, 0)], timeout=_WATERMARK_TIMEOUT_S
            )
            if committed.offset >= target:
                return True
            time.sleep(0.5)
    finally:
        consumer.close()
    return False


def load_feast_stats(settings: Settings, as_of: datetime) -> bool:
    """Load Feast's statistics as of the run's start, for the dashboard and what-if.

    The processor reads the Parquet tables itself, so a failure here costs no score: it is logged,
    recorded in the run's notes, and the replay goes on.
    """
    try:
        from cascade.featurestore import store as fs

        fs.export_stats(settings)
        store = fs.open_store(settings, "sim")
        fs.apply(store, settings)
        fs.materialize(store, settings, as_of, airport_state=False)
    except Exception as error:
        log.error("replay.feast_stats_failed", error=str(error)[:500])
        return False
    return True


def run_replay(
    settings: Settings,
    start: datetime,
    end: datetime,
    speed: float,
    *,
    sim_run_id: str | None = None,
    max_speed: bool = False,
    drop_metar: frozenset[str] = frozenset(),
) -> str:
    """Replay ``[start, end)`` and return the run id; see ``cascade.stream.replay``."""
    from cascade.common.db import connect
    from cascade.stream.kafka_bus import KafkaBus

    window = ReplayWindow(
        sim_run_id=sim_run_id or new_run_id(),
        start=start,
        end=end,
        speed=speed,
        warmup=timedelta(hours=settings.replay.warmup_hours),
        tick=timedelta(minutes=settings.events.clock_tick_min),
        drop_metar=drop_metar,
    )
    warmup, paced = plan(window, list(envelopes(load_window_events(settings, window))))
    topic = settings.replay.topic
    bus = KafkaBus(settings)
    start_offset = topic_end_offset(settings, topic)
    notes: dict[str, object] = {
        "drop_metar": sorted(drop_metar),
        "max_speed": max_speed,
        "feast_stats": load_feast_stats(settings, start),
    }
    with connect(settings.postgres) as connection:
        create_run(
            connection,
            SimRun(
                sim_run_id=window.sim_run_id,
                sim_start=start,
                sim_end=end,
                speed=speed,
                status=STARTING,
                start_offset=start_offset,
                champion_version=champion_version(settings),
                config_hash=settings.config_hash(),
                notes=notes,
            ),
        )
    log.info(
        "replay.started",
        sim_run_id=window.sim_run_id,
        start_offset=start_offset,
        warmup_events=len(warmup),
        paced_events=len(paced),
    )
    first = warmup[0].available_at if warmup else start
    start_marker = run_marker(
        window,
        EventType.RUN_START,
        first,
        {
            "sim_run_id": window.sim_run_id,
            "sim_start": to_iso_utc(start),
            "sim_end": to_iso_utc(end),
            "speed": speed,
            "config_hash": settings.config_hash(),
        },
    )
    last_check = [time.monotonic()]

    def stop_requested() -> bool:
        if time.monotonic() - last_check[0] < settings.stream.replay_status_poll_s:
            return False
        last_check[0] = time.monotonic()
        with connect(settings.postgres) as connection:
            return get_status(connection, window.sim_run_id) == STOP_REQUESTED

    status = ABORTED
    try:
        bus.publish(topic, *_encoded(start_marker))
        publish_all(bus, topic, warmup, None, stop_requested, settings.stream.replay_status_poll_s)
        bus.flush()
        warmed_up = topic_end_offset(settings, topic)
        if not processor_caught_up(
            settings, topic, warmed_up, settings.stream.processor_ready_timeout_s
        ):
            log.warning(
                "replay.processor_not_ready", sim_run_id=window.sim_run_id, offset=warmed_up
            )
        pacer = Pacer(start=start, speed=speed, max_speed=max_speed)
        pacer.begin()
        with connect(settings.postgres) as connection:
            set_status(
                connection, window.sim_run_id, RUNNING, {"wall_start": to_iso_utc(utc_now())}
            )
        publish_all(bus, topic, paced, pacer, stop_requested, settings.stream.replay_status_poll_s)
        status = FINISHED
    except (KeyboardInterrupt, StopRequested):
        log.warning("replay.stopping", sim_run_id=window.sim_run_id)
    finally:
        end_marker = run_marker(
            window, EventType.RUN_END, end, {"sim_run_id": window.sim_run_id, "status": status}
        )
        bus.publish(topic, *_encoded(end_marker))
        bus.flush()
        # The offset after RUN_END: a processor whose committed offset is short of it has not
        # finished this run and catches up after a restart (cascade.stream.processor).
        end_offset = topic_end_offset(settings, topic)
        with connect(settings.postgres) as connection:
            set_status(
                connection,
                window.sim_run_id,
                status,
                {"wall_end": to_iso_utc(utc_now()), "end_offset": end_offset},
            )
        log.info("replay.ended", sim_run_id=window.sim_run_id, status=status)
    return window.sim_run_id


def _encoded(event: object) -> tuple[str, bytes, dict[str, str]]:
    from cascade.events.schemas import EventEnvelope

    assert isinstance(event, EventEnvelope)
    return encode_event(event)


def request_stop(settings: Settings, sim_run_id: str | None = None) -> str | None:
    """Ask the active run, or the named one, to stop; return the id asked, if any."""
    from cascade.common.db import connect
    from cascade.stream.sim_runs import active_run

    with connect(settings.postgres) as connection:
        if sim_run_id is None:
            run = active_run(connection)
            if run is None:
                return None
            sim_run_id = run.sim_run_id
        set_status(connection, sim_run_id, STOP_REQUESTED)
    return sim_run_id
