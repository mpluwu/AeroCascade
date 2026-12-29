"""The bus abstraction (chapter 03 section 6): in memory for tests, Kafka for real runs.

The feature engine and the stream workers only see ``EventBus``, so the batch backfill, the parity
test and a real replay all drive the same code. ``KafkaBus`` lives in ``cascade.stream.kafka_bus``,
which imports confluent-kafka; this module stays importable without it.

Envelopes travel as JSON with the headers chapter 03 section 7 names. ``decode_event`` validates the
envelope and its payload, because a message from a topic is input from outside this process.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

from cascade.common.timeutils import to_epoch_ms
from cascade.events.schemas import EventEnvelope, validate_payload


@dataclass(frozen=True)
class Message:
    """One message as a consumer sees it."""

    topic: str
    key: str
    value: bytes
    headers: dict[str, str]
    partition: int = 0
    offset: int = 0


class EventBus(Protocol):
    """What the engine and the workers need from a message bus."""

    def publish(self, topic: str, key: str, value: bytes, headers: dict[str, str]) -> None:
        """Send one message."""
        ...

    def consume(self, topics: list[str], group: str) -> Iterator[Message]:
        """Yield messages for a consumer group, continuing where that group stopped."""
        ...


@dataclass
class InMemoryBus:
    """A single-partition bus held in lists, for tests, batch runs and the parity test.

    ``consume`` yields what was published so far and then stops, rather than waiting, so a test can
    publish, consume and assert in a straight line. Each group keeps its own position per topic,
    as Kafka consumer groups do, and topics are read in the order they are listed.
    """

    topics: dict[str, list[Message]] = field(default_factory=lambda: defaultdict(list))
    positions: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))

    def publish(self, topic: str, key: str, value: bytes, headers: dict[str, str]) -> None:
        """Append one message; its offset is its position in the topic."""
        log = self.topics[topic]
        log.append(Message(topic, key, value, dict(headers), 0, len(log)))

    def consume(self, topics: list[str], group: str) -> Iterator[Message]:
        """Yield the group's unread messages, advancing its position as each one is taken."""
        for topic in topics:
            log = self.topics[topic]
            while self.positions[(group, topic)] < len(log):
                message = log[self.positions[(group, topic)]]
                self.positions[(group, topic)] += 1
                yield message


def event_headers(event: EventEnvelope) -> dict[str, str]:
    """Return the Kafka headers of chapter 03 section 7."""
    return {
        "sim_run_id": event.sim_run_id or "",
        "event_type": event.event_type.value,
        "available_at_ms": str(to_epoch_ms(event.available_at)),
    }


def encode_event(event: EventEnvelope) -> tuple[str, bytes, dict[str, str]]:
    """Return (key, value, headers) for publishing one envelope."""
    return event.entity_key, event.model_dump_json().encode(), event_headers(event)


def decode_event(value: bytes) -> EventEnvelope:
    """Parse and validate one envelope and its payload; raises ``ValueError`` if either is wrong.

    Pydantic's ``ValidationError`` is a ``ValueError``, and a payload of an unknown type raises
    ``KeyError``, which is turned into one too, so a caller handles one exception for bad input.
    """
    event = EventEnvelope.model_validate(json.loads(value))
    try:
        validate_payload(event)
    except KeyError as error:
        raise ValueError(f"no payload model for {event.event_type.value}") from error
    return event
