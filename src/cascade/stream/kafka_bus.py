"""Kafka through confluent-kafka: the producer and consumer settings every worker shares.

``KafkaBus`` implements ``cascade.events.bus.EventBus`` for publishing, with the producer settings
of chapter 03 section 7: idempotence and ``acks=all``, so a retry inside the client can neither lose
nor duplicate a message, zstd compression and a short linger to batch small messages.

Workers own their consumers directly, because each needs a different start (an assigned offset for
the processor, the group's committed offset for the others) and commits only after its own output is
safe. Auto-commit is always off: an offset committed before the work is done would lose that work
on a crash, which is the one failure the idempotent sinks cannot repair.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from confluent_kafka import Consumer, KafkaError, Message, Producer

from cascade.common.config import Settings
from cascade.events.bus import Message as BusMessage

_FLUSH_TIMEOUT_S = 30.0


def producer_config(settings: Settings) -> dict[str, Any]:
    """Return the producer settings of chapter 03 section 7."""
    return {
        "bootstrap.servers": settings.kafka.bootstrap_servers,
        "enable.idempotence": True,
        "acks": "all",
        "linger.ms": 20,
        "compression.type": "zstd",
        "log_level": 3,
    }


def consumer_config(settings: Settings, group: str, **extra: Any) -> dict[str, Any]:
    """Return consumer settings with auto-commit off; offsets are committed after the work."""
    return {
        "bootstrap.servers": settings.kafka.bootstrap_servers,
        "group.id": group,
        "enable.auto.commit": False,
        "auto.offset.reset": "earliest",
        "log_level": 3,
        **extra,
    }


def headers_of(message: Message) -> dict[str, str]:
    """Return a Kafka message's headers as text."""
    headers = message.headers() or []
    items = headers.items() if isinstance(headers, dict) else headers
    return {
        str(key): value.decode() if isinstance(value, bytes) else str(value or "")
        for key, value in items
    }


def is_real(message: Message | None) -> bool:
    """Whether a polled message carries data, rather than nothing or a partition-end notice.

    Any other error raises, because a worker that quietly skipped broker errors would stall with
    nothing in its logs.
    """
    if message is None:
        return False
    error = message.error()
    if error is None:
        return True
    if error.code() == KafkaError._PARTITION_EOF:
        return False
    raise RuntimeError(f"Kafka error on {message.topic()}: {error}")


class KafkaBus:
    """Publishes through one idempotent producer; ``consume`` serves simple subscribers."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._producer = Producer(producer_config(settings))

    def publish(self, topic: str, key: str, value: bytes, headers: dict[str, str]) -> None:
        """Queue one message; the client sends it in the background."""
        while True:
            try:
                self._producer.produce(topic, key=key, value=value, headers=list(headers.items()))
                break
            except BufferError:
                # The local queue is full: let the client send what it holds, then try again.
                self._producer.poll(1.0)
        self._producer.poll(0)

    def flush(self) -> None:
        """Wait until every queued message is acknowledged; raise if some never were."""
        remaining = self._producer.flush(_FLUSH_TIMEOUT_S)
        if remaining:
            raise RuntimeError(f"{remaining} messages were not delivered to Kafka")

    def consume(self, topics: list[str], group: str) -> Iterator[BusMessage]:
        """Yield messages forever from the group's committed position, committing each one."""
        consumer = Consumer(consumer_config(self._settings, group))
        consumer.subscribe(topics)
        try:
            while True:
                message = consumer.poll(self._settings.stream.poll_timeout_s)
                if not is_real(message):
                    continue
                assert message is not None
                yield BusMessage(
                    topic=message.topic() or "",
                    key=(message.key() or b"").decode(),
                    value=message.value() or b"",
                    headers=headers_of(message),
                    partition=message.partition() or 0,
                    offset=message.offset() or 0,
                )
                consumer.commit(message=message, asynchronous=False)
        finally:
            consumer.close()
