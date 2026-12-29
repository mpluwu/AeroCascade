"""The label sink: writes flights and labels as replayed events reveal them (chapter 06 §3).

A label exists only once the flight's gate departure is replayed, so labels arrive with the same
delay they would have live: monitoring can never join a prediction to an outcome it could not yet
have known. Each batch is one transaction of upserts, and offsets are committed after it, so a crash
only replays upserts that leave the same rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from cascade.common.config import Settings
from cascade.common.logs import get_logger
from cascade.common.timeutils import parse_utc
from cascade.events.schemas import EventEnvelope, EventType

log = get_logger(__name__)

LABEL_SINK_GROUP = "cascade-label-sink"
_BATCH_MESSAGES = 500

_FLIGHT = """
INSERT INTO cascade.flights (sim_run_id, flight_id, carrier, flight_number, tail_number, origin,
    dest, sched_dep_utc, sched_arr_utc)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (sim_run_id, flight_id) DO NOTHING
"""
_LABEL = """
INSERT INTO cascade.labels (sim_run_id, flight_id, act_out_utc, dep_delay_minutes, del15,
    label_available_at)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (sim_run_id, flight_id) DO UPDATE SET act_out_utc = EXCLUDED.act_out_utc,
    dep_delay_minutes = EXCLUDED.dep_delay_minutes, del15 = EXCLUDED.del15,
    label_available_at = EXCLUDED.label_available_at
"""
_CANCELLED = """
INSERT INTO cascade.labels (sim_run_id, flight_id, cancelled, label_available_at)
VALUES (%s, %s, true, %s)
ON CONFLICT (sim_run_id, flight_id) DO UPDATE SET cancelled = true
"""
_DIVERTED = """
INSERT INTO cascade.labels (sim_run_id, flight_id, diverted)
VALUES (%s, %s, true)
ON CONFLICT (sim_run_id, flight_id) DO UPDATE SET diverted = true
"""


@dataclass(frozen=True)
class Statement:
    """One parameterised statement to run."""

    sql: str
    params: tuple[Any, ...]


def statements_for(event: EventEnvelope) -> list[Statement]:
    """Return the upserts one event implies; events without a run or without a label give none."""
    run, payload = event.sim_run_id, event.payload
    if run is None:
        return []
    kind = event.event_type
    if kind is EventType.FLIGHT_SCHEDULED:
        return [
            Statement(
                _FLIGHT,
                (
                    run,
                    payload["flight_id"],
                    payload["carrier"],
                    payload["flight_number"],
                    payload.get("tail_number"),
                    payload["origin"],
                    payload["dest"],
                    parse_utc(payload["sched_dep_utc"]),
                    parse_utc(payload["sched_arr_utc"]),
                ),
            )
        ]
    if kind is EventType.FLIGHT_OUT:
        return [
            Statement(
                _LABEL,
                (
                    run,
                    payload["flight_id"],
                    parse_utc(payload["act_out_utc"]),
                    payload.get("dep_delay_minutes"),
                    payload.get("del15"),
                    event.available_at,
                ),
            )
        ]
    if kind is EventType.FLIGHT_CANCELLED:
        return [Statement(_CANCELLED, (run, payload["flight_id"], event.available_at))]
    if kind is EventType.FLIGHT_DIVERTED:
        return [Statement(_DIVERTED, (run, payload["flight_id"]))]
    return []


def write_statements(settings: Settings, statements: Sequence[Statement]) -> None:
    """Run a batch's upserts in one transaction."""
    from cascade.common.db import connect

    with connect(settings.postgres) as connection, connection.cursor() as cursor:
        for statement in statements:
            cursor.execute(statement.sql, statement.params)


def run_label_sink(settings: Settings) -> None:  # pragma: no cover - exercised by integration runs
    """Serve forever: consume replay events, upsert flights and labels, then commit."""
    from confluent_kafka import Consumer

    from cascade.events.bus import decode_event
    from cascade.stream.health import stop_on_sigterm, touch_heartbeat
    from cascade.stream.kafka_bus import consumer_config, is_real

    stop_on_sigterm()
    consumer = Consumer(consumer_config(settings, LABEL_SINK_GROUP))
    consumer.subscribe([settings.replay.topic])
    try:
        while True:
            touch_heartbeat()
            messages = [
                m
                for m in consumer.consume(_BATCH_MESSAGES, settings.stream.poll_timeout_s)
                if is_real(m)
            ]
            if not messages:
                continue
            statements: list[Statement] = []
            for message in messages:
                try:
                    statements.extend(statements_for(decode_event(message.value() or b"")))
                except ValueError as error:
                    log.error("label_sink.bad_event", offset=message.offset(), error=str(error))
            if statements:
                write_statements(settings, statements)
            consumer.commit(asynchronous=False)
    finally:
        consumer.close()
