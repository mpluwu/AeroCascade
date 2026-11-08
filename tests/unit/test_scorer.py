"""The scorer loop without Kafka, HTTP or Postgres: shadow rows, DLQ, pauses, buffering."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from prometheus_client import CollectorRegistry

from cascade.common.config import Settings, load_settings
from cascade.features.schema import FEATURE_NAMES
from cascade.serving.schemas import ScoreResponse, ShadowScore
from cascade.stream.messages import DeadLetter, ScoringRequest
from cascade.stream.scorer import (
    PREDICTIONS_TOPIC,
    BentoClient,
    PredictionRow,
    ScorerLoop,
    ScorerMetrics,
    ScoringFailedError,
    SinkUnavailableError,
    prediction_rows,
)

START = datetime(2026, 7, 15, 12, tzinfo=UTC)
RUN = "sim-20261108-cccccc"


def request(number: int) -> ScoringRequest:
    return ScoringRequest(
        request_id=f"req-{number}",
        sim_run_id=RUN,
        flight_id=f"F{number:03d}",
        snapshot_time=START + timedelta(minutes=number),
        trigger="time:h120",
        horizon_min=120,
        feature_schema_version="fs_v1",
        features=dict.fromkeys(FEATURE_NAMES, 1.0),
        meta={},
        max_source_time=START,
    )


@dataclass
class Message:
    payload: bytes
    position: int

    def value(self) -> bytes:
        return self.payload

    def key(self) -> bytes:
        return b"k"

    def offset(self) -> int:
        return self.position

    def partition(self) -> int:
        return 0

    def topic(self) -> str:
        return "scoring.requests.v1"

    def error(self) -> None:
        return None


@dataclass
class Consumer:
    """A single partition; ``committed`` is the next offset a restarted consumer would read."""

    messages: list[Message]
    position: int = 0
    committed: int = 0
    paused: bool = False
    leak_while_paused: bool = False

    def consume(self, num_messages: int, timeout: float) -> list[Message]:
        if self.paused and not self.leak_while_paused:
            return []
        if self.paused:
            self.leak_while_paused = False
            num_messages = 1
        batch = self.messages[self.position : self.position + num_messages]
        self.position += len(batch)
        return batch

    def commit(self, asynchronous: bool) -> None:
        self.committed = self.position

    def assignment(self) -> list[str]:
        return ["scoring.requests.v1[0]"]

    def pause(self, partitions: list[Any]) -> None:
        self.paused = True

    def resume(self, partitions: list[Any]) -> None:
        self.paused = False


@dataclass
class Client:
    """Answers each call from ``plan`` ('ok', 'down', 'refuse'); 'ok' once the plan is used up."""

    plan: list[str] = field(default_factory=list)
    shadow: bool = False
    calls: int = 0
    is_ready: bool = False

    def ready(self) -> bool:
        return self.is_ready

    def score(self, requests: Sequence[ScoringRequest]) -> list[ScoreResponse]:
        outcome = self.plan.pop(0) if self.plan else "ok"
        self.calls += 1
        if outcome == "down":
            raise ScoringFailedError("gave up after 4 attempts: ConnectError", retryable=True)
        if outcome == "refuse":
            raise ScoringFailedError("HTTP 422: feature_schema_version", retryable=False)
        return [
            ScoreResponse(
                request_id=r.request_id,
                flight_id=r.flight_id,
                p_del15=0.3,
                delay_q50_min=5.0,
                delay_q90_min=40.0,
                model_name="cascade-del15",
                model_version="4",
                model_alias="champion",
                feature_schema_version="fs_v1",
                served_at=START,
                shadow=ShadowScore(
                    model_version="5", p_del15=0.4, delay_q50_min=6.0, delay_q90_min=45.0
                )
                if self.shadow
                else None,
            )
            for r in requests
        ]


@dataclass
class Sink:
    rows: dict[str, PredictionRow] = field(default_factory=dict)
    down: bool = False
    writes: int = 0

    def write(self, rows: Sequence[PredictionRow]) -> None:
        if self.down:
            raise SinkUnavailableError("connection refused")
        self.writes += 1
        for row in rows:
            self.rows.setdefault(row.prediction_id, row)


@dataclass
class Bus:
    published: list[tuple[str, bytes]] = field(default_factory=list)

    def publish(self, topic: str, key: str, value: bytes, headers: dict[str, str]) -> None:
        self.published.append((topic, value))

    def flush(self) -> None:
        pass

    def letters(self) -> list[DeadLetter]:
        return [DeadLetter.model_validate_json(v) for t, v in self.published if t == "dlq.v1"]


def messages(count: int) -> list[Message]:
    return [Message(request(n).model_dump_json().encode(), n) for n in range(count)]


def settings_(**scorer: Any) -> Settings:
    values = {"max_batch": 4, "pause_after_failed_batches": 2, "max_buffered_batches": 2}
    return load_settings(scorer={**values, **scorer})


def make_loop(
    consumer: Consumer, client: Client, sink: Sink, settings: Settings | None = None
) -> tuple[ScorerLoop, Bus]:
    bus = Bus()
    loop = ScorerLoop(
        settings or settings_(),
        consumer,
        client,
        sink,
        bus,
        ScorerMetrics.create(CollectorRegistry()),
    )
    return loop, bus


def sample(loop: ScorerLoop, name: str, **labels: str) -> float:
    return loop.metrics.registry.get_sample_value(name, labels or None) or 0.0


def run(loop: ScorerLoop, steps: int) -> None:
    for _ in range(steps):
        loop.step()


def test_every_request_is_stored_once_published_and_committed() -> None:
    consumer, sink = Consumer(messages(10)), Sink()
    loop, bus = make_loop(consumer, Client(), sink)
    run(loop, 4)
    assert len(sink.rows) == 10
    assert consumer.committed == 10
    assert sum(t == PREDICTIONS_TOPIC for t, _ in bus.published) == 10
    assert sample(loop, "cascade_predictions_total", alias="champion", is_shadow="false") == 10
    assert sample(loop, "cascade_score_batch_size_count") == 3


def test_a_shadow_answer_becomes_a_second_row_with_the_challenger_identity() -> None:
    consumer, sink = Consumer(messages(3)), Sink()
    loop, _ = make_loop(consumer, Client(shadow=True), sink)
    run(loop, 2)
    rows = list(sink.rows.values())
    assert len(rows) == 6
    shadows = [row for row in rows if row.is_shadow]
    assert {(row.model_alias, row.model_version) for row in shadows} == {("challenger", "5")}
    assert {row.p_del15 for row in shadows} == {0.4}
    assert sample(loop, "cascade_predictions_total", alias="challenger", is_shadow="true") == 3


def test_shadow_rows_have_their_own_ids() -> None:
    requests = [request(1)]
    answers = Client(shadow=True).score(requests)
    champion, shadow = prediction_rows(requests, answers, "challenger")
    assert champion.prediction_id != shadow.prediction_id
    assert prediction_rows(requests, answers, "challenger")[1] == shadow  # deterministic


def test_a_refused_batch_goes_to_the_dlq_and_the_next_one_is_scored() -> None:
    consumer, sink = Consumer(messages(8)), Sink()
    loop, bus = make_loop(consumer, Client(plan=["refuse"]), sink)
    run(loop, 3)
    assert len(bus.letters()) == 4
    assert {letter.offset for letter in bus.letters()} == {0, 1, 2, 3}
    assert len(sink.rows) == 4
    assert consumer.committed == 8
    assert sample(loop, "cascade_dlq_total", reason="bento_refused") == 4
    assert not loop.paused


def test_a_bento_outage_dead_letters_a_few_batches_then_pauses_and_holds() -> None:
    consumer, sink, client = Consumer(messages(16)), Sink(), Client(plan=["down"] * 5)
    loop, bus = make_loop(consumer, client, sink)
    run(loop, 2)  # batch 1 to the DLQ; batch 2 reaches the limit and is held
    assert len(bus.letters()) == 4
    assert loop.paused and loop.held is not None and len(loop.held) == 4
    assert consumer.committed == 4  # past the dead letters, never past the held batch
    run(loop, 3)  # paused: the held batch is tried again, nothing new is consumed
    assert consumer.position == 8
    assert consumer.committed == 4
    assert sample(loop, "cascade_scorer_paused") == 1
    run(loop, 4)  # BentoML is back
    assert not loop.paused
    assert len(sink.rows) == 12  # all but the dead-lettered first batch
    assert consumer.committed == 16
    assert sample(loop, "cascade_dlq_total", reason="bento_unavailable") == 4


def test_a_postgres_outage_buffers_then_pauses_and_loses_nothing() -> None:
    consumer, sink = Consumer(messages(16)), Sink(down=True)
    loop, _ = make_loop(consumer, Client(), sink)
    run(loop, 3)
    assert loop.paused
    assert len(loop.buffer) == 2
    assert consumer.position == 8
    assert consumer.committed == 0  # nothing is committed while anything waits for Postgres
    assert sample(loop, "cascade_scorer_buffered_batches") == 2
    sink.down = False
    run(loop, 4)
    assert not loop.paused
    assert len(sink.rows) == 16
    assert [row.flight_id for row in sink.rows.values()][:8] == [f"F{n:03d}" for n in range(8)]
    assert consumer.committed == 16


def test_a_crash_while_buffering_redelivers_and_stores_each_prediction_once() -> None:
    all_messages = messages(12)
    consumer, sink = Consumer(all_messages), Sink()
    loop, _ = make_loop(consumer, Client(), sink)
    run(loop, 1)
    sink.down = True
    run(loop, 2)  # two batches scored, waiting for Postgres, when the process dies
    restarted = Consumer(all_messages, position=consumer.committed, committed=consumer.committed)
    sink.down = False
    loop, _ = make_loop(restarted, Client(), sink)
    run(loop, 4)
    assert len(sink.rows) == 12
    assert restarted.committed == 12


def test_a_malformed_request_is_dead_lettered_and_the_rest_scored() -> None:
    batch = [*messages(3), Message(b"{nope", 3)]
    consumer, sink = Consumer(batch), Sink()
    loop, bus = make_loop(consumer, Client(), sink)
    run(loop, 1)
    [letter] = bus.letters()
    assert letter.offset == 3 and letter.payload == "{nope"
    assert len(sink.rows) == 3
    assert sample(loop, "cascade_dlq_total", reason="malformed_request") == 1


def test_with_the_default_limit_an_outage_loses_nothing() -> None:
    consumer, sink = Consumer(messages(12)), Sink()
    loop, bus = make_loop(
        consumer, Client(plan=["down"] * 4), sink, settings_(pause_after_failed_batches=1)
    )
    run(loop, 1)
    assert loop.paused and consumer.committed == 0
    run(loop, 8)
    assert bus.letters() == []
    assert len(sink.rows) == 12 and consumer.committed == 12


def test_a_held_batch_that_fails_while_the_service_is_ready_is_dead_lettered() -> None:
    """A batch the service cannot score (5xx with the service up) must not stop the scorer."""
    consumer, sink = Consumer(messages(12)), Sink()
    client = Client(plan=["down", "down"], is_ready=True)
    loop, bus = make_loop(consumer, client, sink, settings_(pause_after_failed_batches=1))
    run(loop, 2)  # held, then tried again while /readyz says ready
    assert not loop.paused
    assert {letter.offset for letter in bus.letters()} == {0, 1, 2, 3}
    assert sample(loop, "cascade_dlq_total", reason="bento_error") == 4
    run(loop, 3)
    assert len(sink.rows) == 8 and consumer.committed == 12


def test_the_default_pauses_at_the_first_failed_batch() -> None:
    assert load_settings().scorer.pause_after_failed_batches == 1


def test_a_message_returned_while_paused_is_kept_for_after_the_resume() -> None:
    consumer, sink = Consumer(messages(9)), Sink()
    loop, _ = make_loop(consumer, Client(plan=["down", "down", "down"]), sink)
    run(loop, 2)
    assert loop.paused
    consumer.leak_while_paused = True
    run(loop, 6)
    assert not loop.paused
    assert len(sink.rows) == 5  # 9 minus the dead-lettered first batch
    assert consumer.committed == 9


def test_round_trips_are_observed_per_attempt() -> None:
    seen: list[float] = []
    calls = iter([500, 200])

    def handler(http_request: httpx.Request) -> httpx.Response:
        status = next(calls)
        if status != 200:
            return httpx.Response(status)
        return httpx.Response(
            200,
            json=[answer.model_dump(mode="json") for answer in Client().score([request(1)])],
        )

    client = BentoClient(
        load_settings(),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
        observe=seen.append,
    )
    assert [a.request_id for a in client.score([request(1)])] == ["req-1"]
    assert len(seen) == 2


@pytest.mark.parametrize("key", ["pause_after_failed_batches", "max_buffered_batches"])
def test_the_limits_must_be_positive(key: str) -> None:
    with pytest.raises(ValueError, match=key):
        load_settings(scorer={key: 0})


def test_postgres_sink_reports_an_unreachable_server_as_unavailable() -> None:
    """Found in the stack drill: a stopped container is a name that no longer resolves."""
    from cascade.stream.scorer import PostgresPredictionSink

    settings = load_settings(
        postgres={"host": "cascade-no-such-host.invalid", "connect_timeout_s": 1}
    )
    rows = prediction_rows([request(1)], Client().score([request(1)]))
    with pytest.raises(SinkUnavailableError):
        PostgresPredictionSink(settings).write(rows)
