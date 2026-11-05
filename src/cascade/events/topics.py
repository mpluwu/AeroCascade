"""Kafka topics as configuration: the config file says what must exist, this module makes it so.

Auto-creation is off on the broker (chapter 03 section 8), because a mistyped topic name would
otherwise create a topic with default settings and hide the bug. ``kafka-init`` runs
``create_topics`` on every ``up``, so it has to be idempotent:

* a missing topic is created;
* an existing topic has its retention brought to the config, since that change is always safe;
* a different partition count raises and changes nothing. Repartitioning cannot be undone, and it
  would break the total order that the single-partition replay topic exists to give (ADR-004). A
  person has to decide that, so it must not happen as a side effect of starting the stack.

``confluent_kafka`` is imported inside functions so ``cascade.events`` stays importable in images
without the ``stream`` extra.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Future, wait
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

from cascade.common.config import Settings

_RETENTION_CONFIG = "retention.ms"
_INTERNAL_PREFIX = "__"

TopicAction = Literal["created", "retention_updated", "unchanged"]


class TopicError(RuntimeError):
    """A topic operation failed; the message is safe to show and names the topic and the step."""


class TopicPartitionMismatchError(TopicError):
    """An existing topic has another partition count than the config, and nothing was changed."""


@dataclass(frozen=True)
class TopicSpec:
    """What the config asks for one topic."""

    name: str
    partitions: int
    replication_factor: int
    retention_ms: int


@dataclass(frozen=True)
class TopicState:
    """What the broker reports for one topic."""

    name: str
    partitions: int
    retention_ms: int | None


@dataclass(frozen=True)
class TopicResult:
    """What ``create_topics`` did to one topic."""

    name: str
    action: TopicAction


def topic_specs(settings: Settings) -> tuple[TopicSpec, ...]:
    """Map the config to topic specs; pure, so the mapping is testable without a broker."""
    return tuple(
        TopicSpec(
            name=name,
            partitions=topic.partitions,
            replication_factor=settings.kafka.replication_factor,
            retention_ms=timedelta(hours=topic.retention_hours) // timedelta(milliseconds=1),
        )
        for name, topic in settings.kafka.topics.items()
    )


def new_admin(settings: Settings) -> Any:
    """Build an admin client; librdkafka's own log is off because failures surface as exceptions.

    Left on, it writes plain text to stderr, which breaks the JSON log lines and the check table.
    """
    from confluent_kafka.admin import AdminClient

    return AdminClient({"bootstrap.servers": settings.kafka.bootstrap_servers, "log_level": 0})


def _result(future: Future[Any], step: str, timeout_s: float) -> Any:
    """Wait for one admin future, turning client errors into ``TopicError``.

    A timeout has to be named here because its exception has no text of its own, so the message
    would otherwise stop right after the step, with no cause.
    """
    from confluent_kafka import KafkaException

    try:
        return future.result(timeout=timeout_s)
    except FutureTimeoutError as error:
        raise TopicError(f"{step}: timed out") from error
    except KafkaException as error:
        raise TopicError(f"{step}: {error}") from error


def _partition_counts(admin: Any, timeout_s: float) -> dict[str, int]:
    """Return ``{topic: partitions}`` for the cluster's non-internal topics."""
    from confluent_kafka import KafkaException

    try:
        metadata = admin.list_topics(timeout=timeout_s)
    except KafkaException as error:
        raise TopicError(f"cannot reach the broker: {error}") from error
    return {
        name: len(topic.partitions)
        for name, topic in metadata.topics.items()
        if not name.startswith(_INTERNAL_PREFIX)
    }


def _retentions(admin: Any, names: Iterable[str], timeout_s: float) -> dict[str, int | None]:
    """Return ``{topic: retention.ms}`` as the broker reports it."""
    from confluent_kafka.admin import ConfigResource, ResourceType

    resources = [ConfigResource(ResourceType.TOPIC, name) for name in names]
    if not resources:
        return {}
    futures = admin.describe_configs(resources, request_timeout=timeout_s)
    retentions: dict[str, int | None] = {}
    for resource, future in futures.items():
        entries = _result(future, f"describe {resource.name}", timeout_s)
        entry = entries.get(_RETENTION_CONFIG)
        retentions[resource.name] = int(entry.value) if entry is not None else None
    return retentions


def list_topics(
    settings: Settings, *, admin: Any = None, timeout_s: float | None = None
) -> dict[str, TopicState]:
    """Return partitions and retention of every non-internal topic on the broker."""
    timeout = settings.kafka.admin_timeout_s if timeout_s is None else timeout_s
    client = new_admin(settings) if admin is None else admin
    counts = _partition_counts(client, timeout)
    retentions = _retentions(client, sorted(counts), timeout)
    return {
        name: TopicState(name=name, partitions=count, retention_ms=retentions.get(name))
        for name, count in sorted(counts.items())
    }


def topic_problems(settings: Settings, states: Mapping[str, TopicState]) -> list[str]:
    """Compare the broker with the config: one readable line per difference, none if they match."""
    problems: list[str] = []
    for spec in topic_specs(settings):
        state = states.get(spec.name)
        if state is None:
            problems.append(f"{spec.name}: missing")
            continue
        if state.partitions != spec.partitions:
            problems.append(
                f"{spec.name}: {state.partitions} partitions, config says {spec.partitions}"
            )
        if state.retention_ms != spec.retention_ms:
            problems.append(
                f"{spec.name}: retention.ms {state.retention_ms}, config says {spec.retention_ms}"
            )
    return problems


def _raise_on_partition_mismatch(specs: Sequence[TopicSpec], counts: Mapping[str, int]) -> None:
    """Stop before any change if an existing topic has another partition count."""
    mismatches = [
        f"{spec.name} has {counts[spec.name]}, config says {spec.partitions}"
        for spec in specs
        if spec.name in counts and counts[spec.name] != spec.partitions
    ]
    if mismatches:
        raise TopicPartitionMismatchError(
            "partition count differs from the config: "
            + "; ".join(mismatches)
            + ". Nothing was changed. Repartitioning changes key order and cannot be undone, "
            "and replay.events.v1 relies on a total order (ADR-004): fix the config, or delete "
            "and recreate the topic by hand."
        )


def _create_missing(admin: Any, missing: Sequence[TopicSpec], timeout_s: float) -> set[str]:
    """Create topics and return the names another process created first.

    Every result is collected before anything is raised. Stopping at the first failure would name
    one error per startup, and leave the operator unable to tell which topics now exist. All the
    requests went out together, so they also share one wait rather than one wait each, which a
    stalled broker would turn into six times the limit.
    """
    from confluent_kafka import KafkaError, KafkaException
    from confluent_kafka.admin import NewTopic

    if not missing:
        return set()
    futures = admin.create_topics(
        [
            NewTopic(
                spec.name,
                num_partitions=spec.partitions,
                replication_factor=spec.replication_factor,
                config={_RETENTION_CONFIG: str(spec.retention_ms)},
            )
            for spec in missing
        ],
        operation_timeout=timeout_s,
        request_timeout=timeout_s,
    )
    wait(futures.values(), timeout=timeout_s)
    raced: set[str] = set()
    created: list[str] = []
    failures: list[str] = []
    for name, future in futures.items():
        try:
            future.result(timeout=0)
        except KafkaException as error:
            if error.args[0].code() == KafkaError.TOPIC_ALREADY_EXISTS:
                raced.add(name)
            else:
                failures.append(f"create {name}: {error}")
        except FutureTimeoutError:
            failures.append(f"create {name}: timed out")
        else:
            created.append(name)
    if failures:
        raise TopicError(f"{'; '.join(failures)}; created: {', '.join(created) or 'none'}")
    return raced


def _align_retention(admin: Any, specs: Sequence[TopicSpec], timeout_s: float) -> set[str]:
    """Bring retention to the config; return the names that changed.

    This uses the incremental call on purpose: the older ``alter_configs`` replaces a topic's whole
    configuration, so it would quietly reset any other setting someone had changed.
    """
    from confluent_kafka.admin import AlterConfigOpType, ConfigEntry, ConfigResource, ResourceType

    wanted = {spec.name: spec.retention_ms for spec in specs}
    current = _retentions(admin, wanted, timeout_s)
    changes = [
        ConfigResource(
            ResourceType.TOPIC,
            name,
            incremental_configs=[
                ConfigEntry(
                    _RETENTION_CONFIG,
                    str(retention_ms),
                    incremental_operation=AlterConfigOpType.SET,
                )
            ],
        )
        for name, retention_ms in wanted.items()
        if current.get(name) != retention_ms
    ]
    if not changes:
        return set()
    futures = admin.incremental_alter_configs(changes, request_timeout=timeout_s)
    for resource, future in futures.items():
        _result(future, f"set retention of {resource.name}", timeout_s)
    return {resource.name for resource in changes}


def create_topics(settings: Settings, *, admin: Any = None) -> list[TopicResult]:
    """Make the broker match the config, or raise ``TopicError``; safe to run on every startup.

    Partition counts are checked before any change, so a mismatch leaves the broker untouched.
    """
    timeout = settings.kafka.admin_timeout_s
    client = new_admin(settings) if admin is None else admin
    specs = topic_specs(settings)

    counts = _partition_counts(client, timeout)
    _raise_on_partition_mismatch(specs, counts)

    missing = [spec for spec in specs if spec.name not in counts]
    raced = _create_missing(client, missing, timeout)
    if raced:
        # Another kafka-init created these between our list and our create, possibly with other
        # settings, so they get the same checks as any topic that already existed.
        _raise_on_partition_mismatch(specs, _partition_counts(client, timeout))
    created = {spec.name for spec in missing} - raced

    updated = _align_retention(
        client, [spec for spec in specs if spec.name not in created], timeout
    )

    def action(name: str) -> TopicAction:
        if name in created:
            return "created"
        return "retention_updated" if name in updated else "unchanged"

    return [TopicResult(name=spec.name, action=action(spec.name)) for spec in specs]
