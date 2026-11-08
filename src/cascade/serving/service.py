"""The BentoML scoring service, ``cascade.serving.service:CascadeScorer`` (chapter 06 section 4).

Endpoints: ``/score`` (batches, with the challenger's shadow score), ``/explain`` (the champion's
largest log-odds contributions), ``/what_if`` (a hypothetical flight against the sim airport state,
``cascade.serving.what_if``) and ``/model_info``. BentoML adds ``/healthz``, ``/livez``,
``/readyz`` and ``/metrics``.

Rules applied to every request:

* a request built for another feature schema version gets HTTP 422 and nothing in the batch is
  scored, because the caller has a bug that a partial answer would hide;
* a missing feature is NaN, which the model handles natively, and is counted per feature in
  ``cascade_missing_features_total``; an unknown category becomes NaN inside the model bundle;
* the response names the model version and alias that produced each score, so a prediction stored
  in Postgres can always be traced back to its model;
* when ``scorer.shadow`` is on and a ``challenger`` is loaded with the same schema, every batch is
  scored by it too and each answer carries its ``shadow``. The challenger never changes the
  champion's answer, and a challenger failure costs only the shadow.

The aliases are polled every ``serving.alias_poll_s`` seconds, so a promotion or a rollback is
served within a minute, with no restart (ADR-011).

**Metrics.** BentoML's workers set ``PROMETHEUS_MULTIPROC_DIR`` after this module is imported, and
``prometheus_client`` decides its storage on first import. So the custom metrics are created when
the service is constructed, in the worker, never at import time.

Run locally with ``bentoml serve cascade.serving.service:CascadeScorer --port 3000``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import bentoml
import pandas as pd
from bentoml.exceptions import ServiceUnavailable, UnprocessableEntity

from cascade.common.config import get_settings
from cascade.common.logs import get_logger
from cascade.common.timeutils import utc_now
from cascade.features.labels import label
from cascade.serving.model_manager import LoadedModel, ModelManager, ModelNotLoadedError
from cascade.serving.schemas import (
    AirportStateOut,
    Contribution,
    Explanation,
    LoadedModelInfo,
    ModelInfo,
    ScoreRequest,
    ScoreResponse,
    ShadowScore,
    WhatIfRequest,
    WhatIfResponse,
)

log = get_logger(__name__)


class ServiceMetrics:
    """The service's own metrics (07 §2); one set per process, created in the worker."""

    def __init__(self) -> None:
        from prometheus_client import Counter, Gauge

        self.load_failures = Counter(
            "cascade_model_load_failures_total", "Failed model loads", ["alias"]
        )
        self.missing_features = Counter(
            "cascade_missing_features_total", "Features absent from a scoring request", ["feature"]
        )
        self.shadow_failures = Counter(
            "cascade_shadow_failures_total", "Batches the challenger could not score"
        )
        self.what_if = Counter("cascade_what_if_total", "What-if requests", ["outcome"])
        # The version number as the value, 0 when nothing is loaded: one series per alias, so a
        # promotion changes a value instead of adding a series. livemax drops a dead worker's value.
        self.model_version = Gauge(
            "cascade_model_version",
            "Registry version loaded per alias, 0 if none",
            ["alias"],
            multiprocess_mode="livemax",
        )

    def set_model_version(self, alias: str, version: str | None) -> None:
        """Record what an alias holds now; a version that is not a number counts as loaded, -1."""
        value = 0.0 if version is None else float(version) if version.isdigit() else -1.0
        self.model_version.labels(alias).set(value)


@lru_cache(maxsize=1)
def service_metrics() -> ServiceMetrics:
    """Return the process's metrics, creating them on first use."""
    return ServiceMetrics()


def build_model_manager() -> ModelManager:
    """Create the manager from the config and load the models; tests replace this function."""
    metrics = service_metrics()
    manager = ModelManager.from_settings(
        get_settings(),
        on_failure=lambda alias: metrics.load_failures.labels(alias).inc(),
        on_change=metrics.set_model_version,
    )
    manager.refresh()
    # An alias that has never been loaded hears no change, so it would have no series at all and
    # the board would show "No data" instead of "none".
    for alias in manager.aliases:
        if manager.find(alias) is None:
            metrics.set_model_version(alias, None)
    return manager


def _frame(model: LoadedModel, requests: list[ScoreRequest]) -> pd.DataFrame:
    """The model's input frame; absent features are NaN and counted."""
    names: list[str] = list(model.schema["features"])
    missing: dict[str, int] = {}
    for request in requests:
        for name in names:
            if name not in request.features:
                missing[name] = missing.get(name, 0) + 1
    if missing:
        metrics = service_metrics()
        for name, count in missing.items():
            metrics.missing_features.labels(name).inc(count)
        log.warning("serving.missing_features", count=sum(missing.values()), features=len(missing))
    return pd.DataFrame([r.features for r in requests], columns=names)


def _check_schema(model: LoadedModel, requests: list[ScoreRequest]) -> None:
    expected = model.feature_schema_version
    mismatched = sorted({r.feature_schema_version for r in requests} - {expected})
    if mismatched:
        raise UnprocessableEntity(
            f"feature_schema_version {mismatched} does not match the model's {expected!r}"
        )


def score_batch(
    model: LoadedModel, requests: list[ScoreRequest], shadow: LoadedModel | None = None
) -> list[ScoreResponse]:
    """Score requests with one model, and the shadow model when given; 422 on a schema mismatch."""
    if not requests:
        return []
    _check_schema(model, requests)
    frame = _frame(model, requests)
    scores = model.model.predict(frame)
    shadows: list[ShadowScore | None] = [None] * len(requests)
    if shadow is not None and shadow.feature_schema_version == model.feature_schema_version:
        try:
            shadow_scores = shadow.model.predict(frame[list(shadow.schema["features"])])
        except Exception as error:
            service_metrics().shadow_failures.inc()
            log.error("serving.shadow_failed", version=shadow.version, error=str(error)[:500])
        else:
            shadows = [
                ShadowScore(
                    model_version=shadow.version,
                    p_del15=float(row.p_del15),
                    delay_q50_min=float(row.delay_q50_min),
                    delay_q90_min=float(row.delay_q90_min),
                )
                for row in shadow_scores.itertuples(index=False)
            ]
    served_at = utc_now()
    return [
        ScoreResponse(
            request_id=request.request_id,
            flight_id=request.flight_id,
            p_del15=float(row.p_del15),
            delay_q50_min=float(row.delay_q50_min),
            delay_q90_min=float(row.delay_q90_min),
            model_name=model.name,
            model_version=model.version,
            model_alias=model.alias,
            feature_schema_version=model.feature_schema_version,
            served_at=served_at,
            shadow=shadow_score,
        )
        for request, row, shadow_score in zip(
            requests, scores.itertuples(index=False), shadows, strict=True
        )
    ]


def explain_request(model: LoadedModel, request: ScoreRequest, top_k: int) -> Explanation:
    """Return the champion's ``top_k`` largest contributions for one request."""
    _check_schema(model, [request])
    if top_k < 1:
        raise UnprocessableEntity("top_k must be at least 1")
    [explained] = model.model.unwrap_python_model().explain(_frame(model, [request]), top_k)
    return Explanation(
        flight_id=request.flight_id,
        base_value=float(explained["base_log_odds"]),
        contributions=[
            Contribution(
                feature=item["feature"],
                label=label(item["feature"]),
                value=item["value"],
                contribution=float(item["contribution"]),
            )
            for item in explained["contributions"]
        ],
        model_version=model.version,
    )


@bentoml.service(name="cascade_scorer", traffic={"timeout": 10})
class CascadeScorer:
    """Scores feature vectors with the champion (and the challenger in shadow) from MLflow."""

    def __init__(self) -> None:
        from cascade.common.logs import configure_logging

        # In the worker, after BentoML set up its own logging: its loggers then go through the same
        # JSON handler as ours, with the service name on every line (project conventions conventions).
        configure_logging("bento")
        settings = get_settings()
        self.models = build_model_manager()
        self.champion_alias = settings.registry.champion_alias
        self.challenger_alias = settings.registry.challenger_alias
        self.shadow_enabled = settings.scorer.shadow
        self.models.start_polling(settings.serving.alias_poll_s)
        self._what_if_sources: dict[str, Any] = {}
        self._zones: dict[str, str] | None = None

    def _champion(self) -> LoadedModel:
        try:
            return self.models.get(self.champion_alias)
        except ModelNotLoadedError as error:
            raise ServiceUnavailable(str(error)) from error

    def _shadow(self) -> LoadedModel | None:
        return self.models.find(self.challenger_alias) if self.shadow_enabled else None

    @bentoml.api
    def score(self, requests: list[ScoreRequest]) -> list[ScoreResponse]:
        """Score a batch of requests with the champion, plus the challenger's shadow score."""
        return score_batch(self._champion(), requests, self._shadow())

    @bentoml.api
    def explain(self, request: ScoreRequest, top_k: int = 5) -> Explanation:
        """Explain the champion's score of one request by its largest contributions."""
        return explain_request(self._champion(), request, top_k)

    @bentoml.api
    def what_if(self, request: WhatIfRequest) -> WhatIfResponse:
        """Score a hypothetical flight against the airport state of the sim clock."""
        from cascade.serving.what_if import (
            FeastWhatIfSource,
            WhatIfError,
            airport_zones,
            what_if_features,
        )

        settings = get_settings()
        model = self._champion()
        if self._zones is None:
            self._zones = airport_zones(settings)
        source = self._what_if_sources.setdefault(
            request.mode, FeastWhatIfSource(settings, request.mode)
        )
        metrics = service_metrics()
        try:
            built = what_if_features(request, settings, self._zones, source)
        except WhatIfError as error:
            metrics.what_if.labels("refused").inc()
            raise UnprocessableEntity(str(error)) from error
        except Exception as error:
            metrics.what_if.labels("unavailable").inc()
            log.error("serving.what_if_failed", error=str(error)[:500])
            raise ServiceUnavailable(f"airport state unavailable: {error}") from error
        score_request = ScoreRequest(
            request_id="what-if",
            flight_id="what-if",
            feature_schema_version=model.feature_schema_version,
            features=built.features,
            horizon_min=built.horizon_min,
        )
        [answer] = score_batch(model, [score_request])
        metrics.what_if.labels("scored").inc()
        return WhatIfResponse(
            p_del15=answer.p_del15,
            delay_q50_min=answer.delay_q50_min,
            delay_q90_min=answer.delay_q90_min,
            model_name=answer.model_name,
            model_version=answer.model_version,
            model_alias=answer.model_alias,
            feature_schema_version=answer.feature_schema_version,
            served_at=answer.served_at,
            as_of=built.as_of,
            state_as_of=built.state_as_of,
            horizon_min=built.horizon_min,
            features_used={
                name: None if isinstance(value, float) and value != value else value
                for name, value in built.features.items()
            },
            partial_features=built.partial_features,
        )

    @bentoml.api
    def airport_state(self, airports: list[str], mode: str = "sim") -> list[AirportStateOut]:
        """Return the latest Feast state of each airport (the dashboard reads Feast through here).

        One Feast client in the platform: the dashboard image stays without Feast and its
        dependencies (about 120 MB), and reads what the processor pushed.
        """
        from cascade.serving.what_if import FeastWhatIfSource

        if mode not in ("sim", "live"):
            raise UnprocessableEntity("mode is sim or live")
        codes = [code.strip().upper() for code in airports if code.strip()][:500]
        source = self._what_if_sources.setdefault(mode, FeastWhatIfSource(get_settings(), mode))
        try:
            states = source.states(codes)
        except Exception as error:
            log.error("serving.airport_state_failed", error=str(error)[:500])
            raise ServiceUnavailable(f"airport state unavailable: {error}") from error
        return [
            AirportStateOut(airport=code, as_of=state.as_of, values=dict(state.values))
            for code, state in states.items()
        ]

    @bentoml.api
    def model_info(self) -> ModelInfo:
        """Report the loaded models, their schema hashes and the load failures so far."""
        return ModelInfo(
            model_name=self.models.name,
            models=[
                LoadedModelInfo(
                    alias=model.alias,
                    version=model.version,
                    run_id=model.run_id,
                    feature_schema_version=model.feature_schema_version,
                    schema_hash=model.schema_hash,
                    loaded_at=model.loaded_at,
                )
                for model in self.models.loaded()
            ],
            load_failures=self.models.load_failures,
        )
