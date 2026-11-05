"""Topic specs and ``create_topics`` against a fake admin that behaves like the real client."""

import threading
import time
from collections.abc import Iterable
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any

import pytest
from confluent_kafka import KafkaError, KafkaException
from confluent_kafka.admin import AlterConfigOpType, ConfigEntry, ConfigResource, NewTopic

from cascade.common.config import Settings, load_settings
from cascade.events.topics import (
    TopicError,
    TopicPartitionMismatchError,
    TopicResult,
    TopicSpec,
    TopicState,
    create_topics,
    list_topics,
    topic_problems,
    topic_specs,
)

TWO_TOPICS = {
    "replay.events.v1": {"partitions": 1, "retention_hours": 168},
    "scoring.requests.v1": {"partitions": 6, "retention_hours": 24},
}
WEEK_MS = 604_800_000
DAY_MS = 86_400_000


def settings_with_two_topics() -> Settings:
    """Return real settings narrowed to two topics, by giving the config file only those."""
    settings = load_settings()
    kafka = settings.kafka.model_copy(update={"topics": _as_topics(TWO_TOPICS)})
    return settings.model_copy(update={"kafka": kafka})


def _as_topics(raw: dict[str, dict[str, int]]) -> dict[str, Any]:
    return {name: SimpleNamespace(**values) for name, values in raw.items()}


def _done(value: Any = None, error: Exception | None = None) -> Future[Any]:
    future: Future[Any] = Future()
    if error is not None:
        future.set_exception(error)
    else:
        future.set_result(value)
    return future


class FakeAdmin:
    """Holds ``{topic: (partitions, retention_ms)}`` and applies what the real admin would."""

    def __init__(self, topics: dict[str, tuple[int, int]] | None = None) -> None:
        self.topics = dict(topics or {})
        self.created: list[str] = []
        self.altered: list[str] = []
        self.create_error: dict[str, KafkaError] = {}
        self.appear_on_create: dict[str, tuple[int, int]] = {}
        self.unreachable = False
        self.never_answers: set[str] = set()

    def list_topics(self, timeout: float) -> Any:
        if self.unreachable:
            raise KafkaException(KafkaError(KafkaError._TRANSPORT))
        names = {name: value[0] for name, value in self.topics.items()}
        names["__consumer_offsets"] = 50
        return SimpleNamespace(
            topics={
                name: SimpleNamespace(partitions=dict.fromkeys(range(count)))
                for name, count in names.items()
            }
        )

    def create_topics(
        self, new_topics: Iterable[NewTopic], operation_timeout: float, request_timeout: float
    ) -> dict[str, Future[Any]]:
        futures: dict[str, Future[Any]] = {}
        for topic in new_topics:
            if "create" in self.never_answers:
                futures[topic.topic] = Future()
                continue
            if topic.topic in self.create_error:
                self.topics.update(self.appear_on_create)
                futures[topic.topic] = _done(
                    error=KafkaException(self.create_error[topic.topic]),
                )
                continue
            self.created.append(topic.topic)
            retention = int(topic.config["retention.ms"])
            self.topics[topic.topic] = (topic.num_partitions, retention)
            futures[topic.topic] = _done()
        return futures

    def describe_configs(
        self, resources: Iterable[ConfigResource], request_timeout: float
    ) -> dict[ConfigResource, Future[Any]]:
        if "describe" in self.never_answers:
            return {resource: Future() for resource in resources}
        return {
            resource: _done(
                {"retention.ms": ConfigEntry("retention.ms", str(self.topics[resource.name][1]))}
            )
            for resource in resources
        }

    def incremental_alter_configs(
        self, resources: Iterable[ConfigResource], request_timeout: float
    ) -> dict[ConfigResource, Future[Any]]:
        futures: dict[ConfigResource, Future[Any]] = {}
        if "alter" in self.never_answers:
            return {resource: Future() for resource in resources}
        for resource in resources:
            entry = resource.incremental_configs[0]
            assert entry.name == "retention.ms"
            assert entry.incremental_operation == AlterConfigOpType.SET
            self.topics[resource.name] = (self.topics[resource.name][0], int(entry.value))
            self.altered.append(resource.name)
            futures[resource] = _done()
        return futures


# --- Pure specs -----------------------------------------------------------------------------------


def test_specs_cover_every_config_topic_with_retention_in_milliseconds() -> None:
    settings = load_settings()
    specs = {spec.name: spec for spec in topic_specs(settings)}
    assert set(specs) == set(settings.kafka.topics)
    assert specs["replay.events.v1"] == TopicSpec(
        name="replay.events.v1", partitions=1, replication_factor=1, retention_ms=WEEK_MS
    )
    assert specs["scoring.requests.v1"].partitions == 6
    assert specs["scoring.requests.v1"].retention_ms == DAY_MS


def test_retention_ms_is_an_exact_integer_for_every_topic() -> None:
    settings = load_settings()
    for spec in topic_specs(settings):
        assert isinstance(spec.retention_ms, int)
        assert spec.retention_ms == settings.kafka.topics[spec.name].retention_hours * 3_600_000


# --- create_topics --------------------------------------------------------------------------------


def test_missing_topics_are_created_with_their_config() -> None:
    admin = FakeAdmin()
    results = create_topics(settings_with_two_topics(), admin=admin)
    assert results == [
        TopicResult("replay.events.v1", "created"),
        TopicResult("scoring.requests.v1", "created"),
    ]
    assert admin.topics == {"replay.events.v1": (1, WEEK_MS), "scoring.requests.v1": (6, DAY_MS)}


def test_existing_matching_topics_are_left_alone() -> None:
    admin = FakeAdmin({"replay.events.v1": (1, WEEK_MS), "scoring.requests.v1": (6, DAY_MS)})
    results = create_topics(settings_with_two_topics(), admin=admin)
    assert {result.action for result in results} == {"unchanged"}
    assert admin.created == []
    assert admin.altered == []


def test_running_twice_is_idempotent() -> None:
    admin = FakeAdmin()
    settings = settings_with_two_topics()
    create_topics(settings, admin=admin)
    second = create_topics(settings, admin=admin)
    assert {result.action for result in second} == {"unchanged"}
    assert len(admin.created) == 2


def test_existing_topic_gets_its_retention_aligned_to_the_config() -> None:
    admin = FakeAdmin({"replay.events.v1": (1, 1_000), "scoring.requests.v1": (6, DAY_MS)})
    results = create_topics(settings_with_two_topics(), admin=admin)
    assert TopicResult("replay.events.v1", "retention_updated") in results
    assert TopicResult("scoring.requests.v1", "unchanged") in results
    assert admin.topics["replay.events.v1"] == (1, WEEK_MS)
    assert admin.altered == ["replay.events.v1"]


def test_partition_mismatch_raises_and_changes_nothing() -> None:
    # The replay topic is the case that matters: 3 partitions would destroy the total order.
    admin = FakeAdmin({"replay.events.v1": (3, 1_000)})
    with pytest.raises(TopicPartitionMismatchError) as caught:
        create_topics(settings_with_two_topics(), admin=admin)
    message = str(caught.value)
    assert "replay.events.v1 has 3" in message
    assert "config says 1" in message
    assert "ADR-004" in message
    # Neither the missing topic was created nor the wrong retention touched.
    assert admin.created == []
    assert admin.altered == []
    assert admin.topics == {"replay.events.v1": (3, 1_000)}


def test_topic_created_by_another_process_counts_as_existing() -> None:
    admin = FakeAdmin()
    admin.create_error["replay.events.v1"] = KafkaError(KafkaError.TOPIC_ALREADY_EXISTS)
    admin.appear_on_create["replay.events.v1"] = (1, 5_000)
    results = create_topics(settings_with_two_topics(), admin=admin)
    assert TopicResult("replay.events.v1", "retention_updated") in results
    assert TopicResult("scoring.requests.v1", "created") in results
    assert admin.topics["replay.events.v1"] == (1, WEEK_MS)


def test_topic_created_with_other_partitions_by_another_process_still_raises() -> None:
    admin = FakeAdmin()
    admin.create_error["replay.events.v1"] = KafkaError(KafkaError.TOPIC_ALREADY_EXISTS)
    admin.appear_on_create["replay.events.v1"] = (3, WEEK_MS)
    with pytest.raises(TopicPartitionMismatchError):
        create_topics(settings_with_two_topics(), admin=admin)


def test_other_create_error_raises_a_topic_error() -> None:
    admin = FakeAdmin()
    admin.create_error["replay.events.v1"] = KafkaError(KafkaError.INVALID_REPLICATION_FACTOR)
    with pytest.raises(TopicError, match=r"create replay\.events\.v1"):
        create_topics(settings_with_two_topics(), admin=admin)


def settings_with_short_timeout() -> Settings:
    """Return two-topic settings whose admin limit keeps a never-answered future short."""
    settings = settings_with_two_topics()
    kafka = settings.kafka.model_copy(update={"admin_timeout_s": 0.01})
    return settings.model_copy(update={"kafka": kafka})


def test_every_create_failure_and_every_created_topic_is_named() -> None:
    # With one error per message, a broken config takes one startup cycle per mistake to fix, and
    # the log says nothing about the topics that now exist.
    settings = load_settings()
    admin = FakeAdmin()
    admin.create_error["scoring.requests.v1"] = KafkaError(KafkaError.INVALID_REPLICATION_FACTOR)
    admin.create_error["live.metar.v1"] = KafkaError(KafkaError.POLICY_VIOLATION)
    with pytest.raises(TopicError) as caught:
        create_topics(settings, admin=admin)
    message = str(caught.value)
    assert "create scoring.requests.v1:" in message
    assert "INVALID_REPLICATION_FACTOR" in message
    assert "create live.metar.v1:" in message
    assert "POLICY_VIOLATION" in message
    assert "created: replay.events.v1, predictions.v1, dlq.v1, live.nas.v1" in message
    assert sorted(admin.created) == ["dlq.v1", "live.nas.v1", "predictions.v1", "replay.events.v1"]


def test_a_failure_with_nothing_created_says_so() -> None:
    admin = FakeAdmin()
    for name in TWO_TOPICS:
        admin.create_error[name] = KafkaError(KafkaError.POLICY_VIOLATION)
    with pytest.raises(TopicError, match="created: none"):
        create_topics(settings_with_two_topics(), admin=admin)


def test_create_that_never_answers_names_a_timeout_for_each_topic() -> None:
    admin = FakeAdmin()
    admin.never_answers.add("create")
    with pytest.raises(TopicError) as caught:
        create_topics(settings_with_short_timeout(), admin=admin)
    assert "create replay.events.v1: timed out" in str(caught.value)
    assert "create scoring.requests.v1: timed out" in str(caught.value)


def test_creates_that_answer_within_the_limit_succeed() -> None:
    # A broker takes a moment to answer. Reading the futures with no wait would call these failed.
    class SlowAdmin(FakeAdmin):
        def create_topics(
            self, new_topics: Iterable[NewTopic], operation_timeout: float, request_timeout: float
        ) -> dict[str, Future[Any]]:
            futures: dict[str, Future[Any]] = {}
            for topic in new_topics:
                self.topics[topic.topic] = (topic.num_partitions, int(topic.config["retention.ms"]))
                future: Future[Any] = Future()
                threading.Timer(0.05, future.set_result, [None]).start()
                futures[topic.topic] = future
            return futures

    results = create_topics(settings_with_two_topics(), admin=SlowAdmin())
    assert {result.action for result in results} == {"created"}


def test_unanswered_creates_share_one_wait() -> None:
    # One wait per topic would make the six shipped topics take six times the limit.
    settings = load_settings()
    kafka = settings.kafka.model_copy(update={"admin_timeout_s": 0.2})
    admin = FakeAdmin()
    admin.never_answers.add("create")
    started = time.monotonic()
    with pytest.raises(TopicError):
        create_topics(settings.model_copy(update={"kafka": kafka}), admin=admin)
    assert time.monotonic() - started < 0.2 * 3


def test_describe_that_never_answers_says_it_timed_out() -> None:
    # A broker that accepts the connection and then stays silent. TimeoutError has no text of its
    # own, so without the fallback the message ended right after the step.
    admin = FakeAdmin({"replay.events.v1": (1, WEEK_MS)})
    admin.never_answers.add("describe")
    with pytest.raises(TopicError, match=r"^describe replay\.events\.v1: timed out$"):
        list_topics(settings_with_short_timeout(), admin=admin)


def test_retention_change_that_never_answers_says_it_timed_out() -> None:
    admin = FakeAdmin({"replay.events.v1": (1, 1_000), "scoring.requests.v1": (6, DAY_MS)})
    admin.never_answers.add("alter")
    with pytest.raises(TopicError, match=r"^set retention of replay\.events\.v1: timed out$"):
        create_topics(settings_with_short_timeout(), admin=admin)


def test_a_kafka_error_keeps_its_own_text() -> None:
    error = KafkaException(KafkaError(KafkaError._TRANSPORT))
    admin = FakeAdmin({"replay.events.v1": (1, WEEK_MS)})
    admin.describe_configs = lambda resources, request_timeout: {  # type: ignore[method-assign]
        resource: _done(error=error) for resource in resources
    }
    with pytest.raises(TopicError) as caught:
        list_topics(settings_with_two_topics(), admin=admin)
    assert str(caught.value) == f"describe replay.events.v1: {error}"
    assert caught.value.__cause__ is error


def test_unreachable_broker_raises_a_topic_error() -> None:
    admin = FakeAdmin()
    admin.unreachable = True
    with pytest.raises(TopicError, match="cannot reach the broker"):
        create_topics(settings_with_two_topics(), admin=admin)


# --- list_topics and topic_problems ---------------------------------------------------------------


def test_list_topics_reports_broker_state_without_internal_topics() -> None:
    admin = FakeAdmin({"replay.events.v1": (1, WEEK_MS)})
    states = list_topics(settings_with_two_topics(), admin=admin)
    assert states == {"replay.events.v1": TopicState("replay.events.v1", 1, WEEK_MS)}


def test_topic_problems_is_empty_when_the_broker_matches() -> None:
    states = {
        "replay.events.v1": TopicState("replay.events.v1", 1, WEEK_MS),
        "scoring.requests.v1": TopicState("scoring.requests.v1", 6, DAY_MS),
    }
    assert topic_problems(settings_with_two_topics(), states) == []


def test_topic_problems_names_each_difference() -> None:
    states = {"replay.events.v1": TopicState("replay.events.v1", 2, 1_000)}
    problems = topic_problems(settings_with_two_topics(), states)
    assert problems == [
        "replay.events.v1: 2 partitions, config says 1",
        f"replay.events.v1: retention.ms 1000, config says {WEEK_MS}",
        "scoring.requests.v1: missing",
    ]
