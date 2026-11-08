"""The scorer worker: micro-batches requests, calls BentoML, stores predictions (chapter 06 §2).

The order of operations is what makes it safe to crash at any point:

1. take up to ``scorer.max_batch`` requests, waiting at most ``scorer.max_wait_ms``;
2. call ``/score``, retrying temporary failures (``scorer.max_retries``, exponential backoff);
3. insert the predictions with ``ON CONFLICT DO NOTHING`` and publish them to ``predictions.v1``;
4. only then commit the consumer offsets.

A crash before step 4 replays the batch, and because ``prediction_id`` is a uuid5 of run, flight,
snapshot time, trigger, model version and alias, the replayed rows collide with the stored ones
and are skipped: no duplicates. A champion answer that carries a ``shadow`` (the challenger's score
of the same request) becomes a second row with ``is_shadow = true`` and the challenger's alias and
version, so its id differs and monitoring can judge both models on the same snapshots.

**Failures (chapter 06 §7).** ``ScorerLoop`` holds the policy, with Kafka, HTTP and Postgres behind
small interfaces so that each case is unit-tested:

* a request the service refuses (HTTP 4xx, for example a schema mismatch) cannot succeed on retry:
  its batch goes to ``dlq.v1`` with the reason;
* BentoML down or slow: once ``scorer.pause_after_failed_batches`` batches in a row have failed
  every retry (the earlier ones go to the DLQ), the scorer pauses consumption, holds the last
  batch and tries it again every ``scorer.pause_probe_s``, resuming once it scores. With the
  default of 1 an outage, a restart included, loses nothing. A held batch that keeps failing while
  the service reports ready on ``/readyz`` is not an outage but a batch the service cannot score:
  it goes to the DLQ and consumption resumes, so one bad batch cannot stop the scorer for good;
* Postgres down: scored batches wait in memory, up to ``scorer.max_buffered_batches``, and are
  written in order once it is back. When the buffer is full, consumption pauses. Offsets are
  committed only when the buffer is empty, so a crash while buffering loses nothing: Kafka
  redelivers, and the ids make the rewrite harmless.

While paused, the loop keeps calling ``consume`` on the paused partitions, which returns nothing but
keeps the consumer in its group.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import httpx

from cascade.common.config import Settings
from cascade.common.ids import prediction_id
from cascade.common.logs import get_logger
from cascade.serving.schemas import ScoreResponse
from cascade.stream.messages import DeadLetter, PredictionMessage, ScoringRequest

if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry

log = get_logger(__name__)

SCORER_GROUP = "cascade-scorer"
PREDICTIONS_TOPIC = "predictions.v1"
_CLIENT_ERROR = 400
_SERVER_ERROR = 500


class ScoringFailedError(Exception):
    """The service could not score a batch; ``retryable`` says whether trying again can help."""

    def __init__(self, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class SinkUnavailableError(Exception):
    """The prediction store could not be reached; the rows can be written later."""


@dataclass(frozen=True)
class PredictionRow:
    """One row of ``cascade.predictions``."""

    prediction_id: str
    sim_run_id: str
    flight_id: str
    snapshot_time: Any
    horizon_min: int
    trigger: str
    model_name: str
    model_version: str
    model_alias: str
    is_shadow: bool
    p_del15: float
    delay_q50_min: float
    delay_q90_min: float
    feature_schema_version: str
    features: dict[str, Any]
    max_source_time: Any
    served_at: Any

    def message(self) -> PredictionMessage:
        """Return the row as published on ``predictions.v1``."""
        return PredictionMessage(
            prediction_id=self.prediction_id,
            sim_run_id=self.sim_run_id,
            flight_id=self.flight_id,
            snapshot_time=self.snapshot_time,
            horizon_min=self.horizon_min,
            trigger=self.trigger,
            model_name=self.model_name,
            model_version=self.model_version,
            model_alias=self.model_alias,
            is_shadow=self.is_shadow,
            p_del15=self.p_del15,
            delay_q50_min=self.delay_q50_min,
            delay_q90_min=self.delay_q90_min,
            feature_schema_version=self.feature_schema_version,
            served_at=self.served_at,
        )


class PredictionSink(Protocol):
    """Where predictions are stored; Postgres in production, a list in tests."""

    def write(self, rows: Sequence[PredictionRow]) -> None:
        """Store rows; a row whose id exists already is skipped. ``SinkUnavailableError`` when the
        store cannot be reached."""
        ...


class BentoClient:
    """Calls ``/score`` with retries for failures that can pass.

    ``observe`` receives the seconds of every HTTP round trip, retries included one by one, which is
    ``cascade_score_request_seconds`` in the worker.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        observe: Callable[[float], None] | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=settings.scorer.bento_url,
            timeout=settings.scorer.request_timeout_s,
            transport=transport,
        )
        self._retries = settings.scorer.max_retries
        self._backoff = settings.scorer.retry_backoff_s
        self._sleep = sleep
        self._observe = observe

    def close(self) -> None:
        """Release the connection pool."""
        self._client.close()

    def score(self, requests: Sequence[ScoringRequest]) -> list[ScoreResponse]:
        """Return one response per request, in order; raise ``ScoringFailedError`` otherwise."""
        body = {
            "requests": [
                {
                    "request_id": r.request_id,
                    "flight_id": r.flight_id,
                    "feature_schema_version": r.feature_schema_version,
                    "features": r.features,
                    "horizon_min": r.horizon_min,
                    "sim_run_id": r.sim_run_id,
                }
                for r in requests
            ]
        }
        reason = ""
        for attempt in range(self._retries + 1):
            began = time.perf_counter()
            try:
                response = self._client.post("/score", json=body)
            except httpx.TransportError as error:
                reason = f"{type(error).__name__}: {error}"
            else:
                if response.is_success:
                    self._timed(began)
                    answers = [ScoreResponse.model_validate(item) for item in response.json()]
                    if [a.request_id for a in answers] != [r.request_id for r in requests]:
                        raise ScoringFailedError("responses do not match the requests", False)
                    return answers
                if _CLIENT_ERROR <= response.status_code < _SERVER_ERROR:
                    self._timed(began)
                    raise ScoringFailedError(
                        f"HTTP {response.status_code}: {response.text[:500]}", retryable=False
                    )
                reason = f"HTTP {response.status_code}"
            self._timed(began)
            if attempt < self._retries:
                self._sleep(self._backoff * 2**attempt)
        raise ScoringFailedError(f"gave up after {self._retries + 1} attempts: {reason}", True)

    def ready(self) -> bool:
        """Whether the service reports ready, to tell an outage from a batch it cannot score."""
        try:
            return self._client.get("/readyz").is_success
        except httpx.HTTPError:
            return False

    def _timed(self, began: float) -> None:
        if self._observe is not None:
            self._observe(time.perf_counter() - began)


def prediction_rows(
    requests: Sequence[ScoringRequest],
    responses: Sequence[ScoreResponse],
    challenger_alias: str = "challenger",
) -> list[PredictionRow]:
    """Pair requests with their answers, champion rows first and a shadow row where there is one.

    The id makes a replayed row collide with the stored one; a shadow row has the challenger's
    version and alias in its id, so it never collides with the champion's.
    """
    rows = []
    shadows = []
    for request, answer in zip(requests, responses, strict=True):
        common: dict[str, Any] = {
            "sim_run_id": request.sim_run_id,
            "flight_id": request.flight_id,
            "snapshot_time": request.snapshot_time,
            "horizon_min": request.horizon_min,
            "trigger": request.trigger,
            "model_name": answer.model_name,
            "feature_schema_version": answer.feature_schema_version,
            "features": request.features,
            "max_source_time": request.max_source_time,
            "served_at": answer.served_at,
        }
        rows.append(
            PredictionRow(
                prediction_id=_id(request, answer.model_version, answer.model_alias),
                model_version=answer.model_version,
                model_alias=answer.model_alias,
                is_shadow=False,
                p_del15=answer.p_del15,
                delay_q50_min=answer.delay_q50_min,
                delay_q90_min=answer.delay_q90_min,
                **common,
            )
        )
        if answer.shadow is not None:
            shadow = answer.shadow
            shadows.append(
                PredictionRow(
                    prediction_id=_id(request, shadow.model_version, challenger_alias),
                    model_version=shadow.model_version,
                    model_alias=challenger_alias,
                    is_shadow=True,
                    p_del15=shadow.p_del15,
                    delay_q50_min=shadow.delay_q50_min,
                    delay_q90_min=shadow.delay_q90_min,
                    **common,
                )
            )
    return [*rows, *shadows]


def _id(request: ScoringRequest, version: str, alias: str) -> str:
    return prediction_id(
        request.sim_run_id,
        request.flight_id,
        request.snapshot_time,
        request.trigger,
        version,
        alias,
    )


_INSERT = """
INSERT INTO cascade.predictions (prediction_id, sim_run_id, flight_id, snapshot_time, horizon_min,
    trigger, model_name, model_version, model_alias, is_shadow, p_del15, delay_q50_min,
    delay_q90_min, feature_schema_version, features, max_source_time)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (prediction_id) DO NOTHING
"""


class PostgresPredictionSink:
    """Writes predictions in one transaction per batch."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def write(self, rows: Sequence[PredictionRow]) -> None:
        """Insert rows, skipping any id already stored; a lost connection is retryable."""
        import psycopg

        from cascade.common.db import DatabaseConnectionError, connect

        # A stopped container is also a name that no longer resolves, which connect() reports as
        # DatabaseConnectionError; a connection lost mid-write is psycopg's own error.
        try:
            with connect(self._settings.postgres) as connection, connection.cursor() as cursor:
                cursor.executemany(_INSERT, [_values(row) for row in rows])
        except (
            DatabaseConnectionError,
            psycopg.OperationalError,
            psycopg.InterfaceError,
        ) as error:
            raise SinkUnavailableError(str(error)) from error


def _values(row: PredictionRow) -> tuple[Any, ...]:
    return (
        row.prediction_id,
        row.sim_run_id,
        row.flight_id,
        row.snapshot_time,
        row.horizon_min,
        row.trigger,
        row.model_name,
        row.model_version,
        row.model_alias,
        row.is_shadow,
        row.p_del15,
        row.delay_q50_min,
        row.delay_q90_min,
        row.feature_schema_version,
        json.dumps(row.features),
        row.max_source_time,
    )


@dataclass
class ScorerCore:
    """One batch from parsed requests to stored rows, with no Kafka (``make smoke`` uses it)."""

    client: BentoClient
    sink: PredictionSink
    challenger_alias: str = "challenger"

    def process(self, requests: Sequence[ScoringRequest]) -> list[PredictionRow]:
        """Score and store a batch; raises ``ScoringFailedError`` when the service refuses it."""
        if not requests:
            return []
        rows = prediction_rows(requests, self.client.score(requests), self.challenger_alias)
        self.sink.write(rows)
        return rows


# --- Metrics (chapter 07 section 2) --------------------------------------------------------------


@dataclass
class ScorerMetrics:
    """The scorer's Prometheus metrics, in their own registry."""

    registry: CollectorRegistry
    batch_size: Any
    request_seconds: Any
    predictions: Any
    errors: Any
    dead_letters: Any
    paused: Any
    buffered: Any

    @classmethod
    def create(cls, registry: CollectorRegistry | None = None) -> ScorerMetrics:
        """Create every metric in ``registry`` (a new one by default)."""
        from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

        registry = registry or CollectorRegistry()
        return cls(
            registry=registry,
            batch_size=Histogram(
                "cascade_score_batch_size",
                "Requests per scored batch",
                buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
                registry=registry,
            ),
            request_seconds=Histogram(
                "cascade_score_request_seconds",
                "Round trip of one /score call",
                buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
                registry=registry,
            ),
            predictions=Counter(
                "cascade_predictions_total",
                "Prediction rows stored",
                ["alias", "is_shadow"],
                registry=registry,
            ),
            errors=Counter(
                "cascade_score_errors_total",
                "Failed attempts to score or store a batch",
                ["reason"],
                registry=registry,
            ),
            dead_letters=Counter(
                "cascade_dlq_total", "Messages sent to dlq.v1", ["reason"], registry=registry
            ),
            paused=Gauge(
                "cascade_scorer_paused", "1 while consumption is paused", registry=registry
            ),
            buffered=Gauge(
                "cascade_scorer_buffered_batches",
                "Scored batches waiting for Postgres",
                registry=registry,
            ),
        )


# --- The loop ------------------------------------------------------------------------------------


class Client(Protocol):
    """The part of ``BentoClient`` the loop uses."""

    def score(self, requests: Sequence[ScoringRequest]) -> list[ScoreResponse]:
        """Score a batch or raise ``ScoringFailedError``."""
        ...

    def ready(self) -> bool:
        """Whether the service reports ready."""
        ...


class Consumer(Protocol):
    """The part of a Kafka consumer the loop uses."""

    def consume(self, num_messages: int, timeout: float) -> list[Any]:
        """Return up to ``num_messages`` messages, waiting at most ``timeout`` seconds."""
        ...

    def commit(self, asynchronous: bool) -> Any:
        """Commit the current position of every assigned partition."""
        ...

    def assignment(self) -> list[Any]:
        """Return the assigned partitions."""
        ...

    def pause(self, partitions: list[Any]) -> None:
        """Stop fetching from the partitions."""
        ...

    def resume(self, partitions: list[Any]) -> None:
        """Fetch from the partitions again."""
        ...


class Publisher(Protocol):
    """The part of ``KafkaBus`` the loop uses."""

    def publish(self, topic: str, key: str, value: bytes, headers: dict[str, str]) -> None:
        """Queue one message."""
        ...

    def flush(self) -> None:
        """Wait until every queued message is delivered."""
        ...


@dataclass
class _Scored:
    rows: list[PredictionRow]


@dataclass
class ScorerLoop:
    """Consume, score, store, publish, commit; with the failure policy of the module docstring."""

    settings: Settings
    consumer: Consumer
    client: Client
    sink: PredictionSink
    bus: Publisher
    metrics: ScorerMetrics
    dlq_topic: str = "dlq.v1"
    heartbeat: Callable[[], None] = lambda: None
    buffer: list[_Scored] = field(default_factory=list)
    held: list[ScoringRequest] | None = None
    held_messages: list[Any] = field(default_factory=list)
    failed_in_a_row: int = 0
    paused: bool = False
    stash: list[Any] = field(default_factory=list)
    _uncommitted: bool = False

    def step(self) -> None:
        """One pass: recover while paused, otherwise take and handle one batch."""
        self.heartbeat()
        if self.paused:
            self._recover()
            return
        scorer = self.settings.scorer
        if self.stash:
            messages, self.stash = self.stash, []
        else:
            messages = self.consumer.consume(scorer.max_batch, scorer.max_wait_ms / 1000)
        messages = [m for m in messages if _is_real(m)]
        if not messages:
            self._flush()
            return
        self._uncommitted = True
        requests: list[ScoringRequest] = []
        for message in messages:
            try:
                requests.append(ScoringRequest.model_validate_json(message.value() or b""))
            except ValueError as error:
                self._dead_letter([message], "malformed_request", str(error))
        if requests:
            self._score(requests, messages)
        self._flush()

    def _score(self, requests: list[ScoringRequest], messages: Sequence[Any]) -> None:
        self.metrics.batch_size.observe(len(requests))
        try:
            answers = self.client.score(requests)
        except ScoringFailedError as error:
            reason = "bento_unavailable" if error.retryable else "bento_refused"
            self.metrics.errors.labels(reason).inc()
            if error.retryable:
                self.failed_in_a_row += 1
                if self.failed_in_a_row >= self.settings.scorer.pause_after_failed_batches:
                    log.error("scorer.paused_bento", error=str(error)[:500], held=len(requests))
                    self.held = requests
                    self.held_messages = list(messages)
                    self._pause()
                    return
            log.error("scorer.batch_failed", error=str(error)[:500], size=len(requests))
            self._dead_letter_requests(requests, messages, reason, str(error))
            return
        self.failed_in_a_row = 0
        rows = prediction_rows(requests, answers, self.settings.registry.challenger_alias)
        self.buffer.append(_Scored(rows))

    def _flush(self) -> None:
        """Write buffered batches in order; commit once none is left."""
        while self.buffer:
            batch = self.buffer[0]
            try:
                self.sink.write(batch.rows)
            except SinkUnavailableError as error:
                self.metrics.errors.labels("postgres_unavailable").inc()
                self.metrics.buffered.set(len(self.buffer))
                if (
                    len(self.buffer) >= self.settings.scorer.max_buffered_batches
                    and not self.paused
                ):
                    log.error(
                        "scorer.paused_postgres", error=str(error)[:500], buffered=len(self.buffer)
                    )
                    self._pause()
                return
            for row in batch.rows:
                self.bus.publish(
                    PREDICTIONS_TOPIC, row.flight_id, row.message().model_dump_json().encode(), {}
                )
                self.metrics.predictions.labels(row.model_alias, str(row.is_shadow).lower()).inc()
            self.buffer.pop(0)
        self.metrics.buffered.set(0)
        if self._uncommitted and self.held is None:
            self.bus.flush()
            self.consumer.commit(asynchronous=False)
            self._uncommitted = False

    def _recover(self) -> None:
        """While paused: keep the group alive, retry what is held, resume when it all went through.

        A paused partition should return nothing; anything that does arrive is kept for after the
        resume rather than dropped, since its offset may be committed with the next batch.
        """
        self.stash.extend(
            m for m in self.consumer.consume(1, self.settings.scorer.pause_probe_s) if _is_real(m)
        )
        if self.held is not None:
            try:
                answers = self.client.score(self.held)
            except ScoringFailedError as error:
                self.metrics.errors.labels(
                    "bento_unavailable" if error.retryable else "bento_refused"
                ).inc()
                if error.retryable and not self.client.ready():
                    return  # still an outage: keep holding
                reason = "bento_error" if error.retryable else "bento_refused"
                log.error("scorer.held_batch_dead_lettered", reason=reason, size=len(self.held))
                self._dead_letter_requests(self.held, self.held_messages, reason, str(error))
            else:
                rows = prediction_rows(self.held, answers, self.settings.registry.challenger_alias)
                self.buffer.append(_Scored(rows))
            self.held = None
            self.held_messages = []
            self.failed_in_a_row = 0
        self._flush()
        if not self.buffer and self.held is None:
            self._resume()

    def _pause(self) -> None:
        self.consumer.pause(self.consumer.assignment())
        self.paused = True
        self.metrics.paused.set(1)

    def _resume(self) -> None:
        self.consumer.resume(self.consumer.assignment())
        self.paused = False
        self.metrics.paused.set(0)
        log.info("scorer.resumed")

    def _dead_letter_requests(
        self,
        requests: Sequence[ScoringRequest],
        messages: Sequence[Any],
        reason: str,
        error: str,
    ) -> None:
        """Dead-letter a batch: its original messages when there are any, else the requests."""
        if messages:
            self._dead_letter(
                [m for m in messages if _parses(m)],
                reason,
                error,
            )
            return
        for request in requests:
            letter = DeadLetter(
                source_topic="scoring.requests.v1",
                partition=-1,
                offset=-1,
                key=request.flight_id,
                error=error[:2000],
                payload=request.model_dump_json()[:100_000],
            )
            self.bus.publish(
                self.dlq_topic, request.flight_id, letter.model_dump_json().encode(), {}
            )
            self.metrics.dead_letters.labels(reason).inc()

    def _dead_letter(self, messages: Sequence[Any], reason: str, error: str) -> None:
        for message in messages:
            letter = DeadLetter(
                source_topic=message.topic() or "",
                partition=message.partition() or 0,
                offset=message.offset() or 0,
                key=(message.key() or b"").decode() or None,
                error=error[:2000],
                payload=(message.value() or b"").decode(errors="replace")[:100_000],
            )
            self.bus.publish(
                self.dlq_topic, letter.key or "", letter.model_dump_json().encode(), {}
            )
            self.metrics.dead_letters.labels(reason).inc()


def _is_real(message: Any) -> bool:
    from cascade.stream.kafka_bus import is_real

    return is_real(message)


def _parses(message: Any) -> bool:
    try:
        ScoringRequest.model_validate_json(message.value() or b"")
    except ValueError:
        return False
    return True


def run_scorer(settings: Settings) -> None:  # pragma: no cover - exercised by integration runs
    """Serve forever: consume, score, store, publish, then commit."""
    from typing import cast

    from confluent_kafka import Consumer as KafkaConsumer

    from cascade.stream.health import start_health_server, stop_on_sigterm, touch_heartbeat
    from cascade.stream.kafka_bus import KafkaBus, consumer_config
    from cascade.stream.processor import DLQ_TOPIC, SCORING_TOPIC

    stop_on_sigterm()
    metrics = ScorerMetrics.create()
    start_health_server(
        settings.stream.scorer_metrics_port, metrics.registry, settings.stream.heartbeat_max_age_s
    )
    consumer = KafkaConsumer(consumer_config(settings, SCORER_GROUP))
    consumer.subscribe([SCORING_TOPIC])
    client = BentoClient(settings, observe=metrics.request_seconds.observe)
    loop = ScorerLoop(
        settings,
        cast(Consumer, consumer),
        client,
        PostgresPredictionSink(settings),
        KafkaBus(settings),
        metrics,
        dlq_topic=DLQ_TOPIC,
        heartbeat=touch_heartbeat,
    )
    try:
        while True:
            loop.step()
    finally:
        consumer.close()
        client.close()
