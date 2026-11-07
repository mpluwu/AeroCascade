"""The scorer worker: micro-batches requests, calls BentoML, stores predictions (chapter 06 §2).

The order of operations is what makes it safe to crash at any point:

1. take up to ``scorer.max_batch`` requests, waiting at most ``scorer.max_wait_ms``;
2. call ``/score``, retrying temporary failures (``scorer.max_retries``, exponential backoff);
3. insert the predictions with ``ON CONFLICT DO NOTHING`` and publish them to ``predictions.v1``;
4. only then commit the consumer offsets.

A crash before step 4 replays the batch, and because ``prediction_id`` is a uuid5 of run, flight,
snapshot time, trigger, model version and alias, the replayed rows collide with the stored ones
and are skipped: no duplicates. A request the service refuses (HTTP 4xx, for example a schema
mismatch) cannot succeed on retry, so it goes to ``dlq.v1`` with the reason, as do requests that
keep failing after every retry.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from cascade.common.config import Settings
from cascade.common.ids import prediction_id
from cascade.common.logs import get_logger
from cascade.serving.schemas import ScoreResponse
from cascade.stream.messages import PredictionMessage, ScoringRequest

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
        """Store rows; a row whose id exists already is skipped."""
        ...


class BentoClient:
    """Calls ``/score`` with retries for failures that can pass."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = httpx.Client(
            base_url=settings.scorer.bento_url,
            timeout=settings.scorer.request_timeout_s,
            transport=transport,
        )
        self._retries = settings.scorer.max_retries
        self._backoff = settings.scorer.retry_backoff_s
        self._sleep = sleep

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
            try:
                response = self._client.post("/score", json=body)
            except httpx.TransportError as error:
                reason = f"{type(error).__name__}: {error}"
            else:
                if response.is_success:
                    answers = [ScoreResponse.model_validate(item) for item in response.json()]
                    if [a.request_id for a in answers] != [r.request_id for r in requests]:
                        raise ScoringFailedError("responses do not match the requests", False)
                    return answers
                if _CLIENT_ERROR <= response.status_code < _SERVER_ERROR:
                    raise ScoringFailedError(
                        f"HTTP {response.status_code}: {response.text[:500]}", retryable=False
                    )
                reason = f"HTTP {response.status_code}"
            if attempt < self._retries:
                self._sleep(self._backoff * 2**attempt)
        raise ScoringFailedError(f"gave up after {self._retries + 1} attempts: {reason}", True)


def prediction_rows(
    requests: Sequence[ScoringRequest], responses: Sequence[ScoreResponse]
) -> list[PredictionRow]:
    """Pair requests with their answers; the id makes a replayed row collide with the stored one."""
    rows = []
    for request, answer in zip(requests, responses, strict=True):
        rows.append(
            PredictionRow(
                prediction_id=prediction_id(
                    request.sim_run_id,
                    request.flight_id,
                    request.snapshot_time,
                    request.trigger,
                    answer.model_version,
                    answer.model_alias,
                ),
                sim_run_id=request.sim_run_id,
                flight_id=request.flight_id,
                snapshot_time=request.snapshot_time,
                horizon_min=request.horizon_min,
                trigger=request.trigger,
                model_name=answer.model_name,
                model_version=answer.model_version,
                model_alias=answer.model_alias,
                is_shadow=False,
                p_del15=answer.p_del15,
                delay_q50_min=answer.delay_q50_min,
                delay_q90_min=answer.delay_q90_min,
                feature_schema_version=answer.feature_schema_version,
                features=request.features,
                max_source_time=request.max_source_time,
                served_at=answer.served_at,
            )
        )
    return rows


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
        """Insert rows, skipping any id already stored."""
        from cascade.common.db import connect

        with connect(self._settings.postgres) as connection, connection.cursor() as cursor:
            cursor.executemany(
                _INSERT,
                [
                    (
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
                    for row in rows
                ],
            )


@dataclass
class ScorerCore:
    """One batch from parsed requests to stored rows; Kafka stays outside."""

    client: BentoClient
    sink: PredictionSink

    def process(self, requests: Sequence[ScoringRequest]) -> list[PredictionRow]:
        """Score and store a batch; raises ``ScoringFailedError`` when the service refuses it."""
        if not requests:
            return []
        rows = prediction_rows(requests, self.client.score(requests))
        self.sink.write(rows)
        return rows


def run_scorer(settings: Settings) -> None:  # pragma: no cover - exercised by integration runs
    """Serve forever: consume, score, store, publish, then commit."""
    from confluent_kafka import Consumer
    from prometheus_client import Counter, Histogram, start_http_server

    from cascade.stream.health import stop_on_sigterm, touch_heartbeat
    from cascade.stream.kafka_bus import KafkaBus, consumer_config, is_real
    from cascade.stream.messages import DeadLetter
    from cascade.stream.processor import DLQ_TOPIC, SCORING_TOPIC

    stop_on_sigterm()
    predictions_total = Counter("cascade_scorer_predictions_total", "Predictions stored")
    dead_total = Counter("cascade_scorer_dead_letters_total", "Requests sent to the DLQ")
    batch_seconds = Histogram("cascade_scorer_batch_seconds", "Score and store one batch")
    start_http_server(settings.stream.scorer_metrics_port)
    bus = KafkaBus(settings)
    consumer = Consumer(consumer_config(settings, SCORER_GROUP))
    consumer.subscribe([SCORING_TOPIC])
    core = ScorerCore(BentoClient(settings), PostgresPredictionSink(settings))
    timeout_s = settings.scorer.max_wait_ms / 1000
    try:
        while True:
            touch_heartbeat()
            messages = [
                m for m in consumer.consume(settings.scorer.max_batch, timeout_s) if is_real(m)
            ]
            if not messages:
                continue
            requests: list[ScoringRequest] = []
            dead: list[DeadLetter] = []
            for message in messages:
                try:
                    requests.append(ScoringRequest.model_validate_json(message.value() or b""))
                except ValueError as error:
                    dead.append(_letter(message, str(error)))
            with batch_seconds.time():
                try:
                    rows = core.process(requests)
                except ScoringFailedError as error:
                    log.error("scorer.batch_failed", error=str(error), size=len(requests))
                    rows = []
                    dead.extend(
                        _letter(m, str(error))
                        for m in messages
                        if m.value() and not _is_dead(m, dead)
                    )
            for row in rows:
                bus.publish(
                    PREDICTIONS_TOPIC, row.flight_id, row.message().model_dump_json().encode(), {}
                )
            for letter in dead:
                bus.publish(DLQ_TOPIC, letter.key or "", letter.model_dump_json().encode(), {})
            bus.flush()
            consumer.commit(asynchronous=False)
            predictions_total.inc(len(rows))
            dead_total.inc(len(dead))
    finally:
        consumer.close()


def _letter(message: Any, error: str) -> Any:  # pragma: no cover - used by run_scorer
    from cascade.stream.messages import DeadLetter

    return DeadLetter(
        source_topic=message.topic() or "",
        partition=message.partition() or 0,
        offset=message.offset() or 0,
        key=(message.key() or b"").decode() or None,
        error=error[:2000],
        payload=(message.value() or b"").decode(errors="replace")[:100_000],
    )


def _is_dead(message: Any, dead: Sequence[Any]) -> bool:  # pragma: no cover - used by run_scorer
    return any(
        letter.offset == message.offset() and letter.partition == message.partition()
        for letter in dead
    )
