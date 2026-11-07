"""The BentoML scoring service, ``cascade.serving.service:CascadeScorer`` (chapter 06 section 4).

v0 (T1.7) serves ``/score`` and ``/model_info`` with the champion; ``/explain``, ``/what_if``, the
shadow challenger, alias polling and metrics come with T4.4. BentoML adds ``/healthz``, ``/livez``,
``/readyz`` and ``/metrics``.

Rules applied to every batch:

* a request built for another feature schema version gets HTTP 422 and nothing in the batch is
  scored, because the caller has a bug that a partial answer would hide;
* a missing feature is NaN, which the model handles natively, and the count is logged; an unknown
  category becomes NaN inside the model bundle;
* the response names the model version and alias that produced each score, so a prediction stored
  in Postgres can always be traced back to its model.

Run locally with ``bentoml serve cascade.serving.service:CascadeScorer --port 3000``.
"""

from __future__ import annotations

import bentoml
import pandas as pd
from bentoml.exceptions import ServiceUnavailable, UnprocessableEntity

from cascade.common.config import get_settings
from cascade.common.logs import get_logger
from cascade.common.timeutils import utc_now
from cascade.serving.model_manager import LoadedModel, ModelManager, ModelNotLoadedError
from cascade.serving.schemas import LoadedModelInfo, ModelInfo, ScoreRequest, ScoreResponse

log = get_logger(__name__)


def build_model_manager() -> ModelManager:
    """Create the manager from the config and load the champion; tests replace this function."""
    manager = ModelManager.from_settings(get_settings())
    manager.refresh()
    return manager


def score_batch(model: LoadedModel, requests: list[ScoreRequest]) -> list[ScoreResponse]:
    """Score requests with one model; raises ``UnprocessableEntity`` on a schema mismatch."""
    if not requests:
        return []
    expected = model.feature_schema_version
    mismatched = sorted({r.feature_schema_version for r in requests} - {expected})
    if mismatched:
        raise UnprocessableEntity(
            f"feature_schema_version {mismatched} does not match the model's {expected!r}"
        )
    names: list[str] = list(model.schema["features"])
    missing = sum(len(set(names) - set(r.features)) for r in requests)
    if missing:
        log.warning("serving.missing_features", count=missing, requests=len(requests))
    frame = pd.DataFrame([r.features for r in requests], columns=names)
    scores = model.model.predict(frame)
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
            feature_schema_version=expected,
            served_at=served_at,
        )
        for request, row in zip(requests, scores.itertuples(index=False), strict=True)
    ]


@bentoml.service(name="cascade_scorer", traffic={"timeout": 10})
class CascadeScorer:
    """Scores feature vectors with the champion loaded from the MLflow registry."""

    def __init__(self) -> None:
        self.models = build_model_manager()
        self.champion_alias = get_settings().registry.champion_alias

    def _champion(self) -> LoadedModel:
        try:
            return self.models.get(self.champion_alias)
        except ModelNotLoadedError as error:
            raise ServiceUnavailable(str(error)) from error

    @bentoml.api
    def score(self, requests: list[ScoreRequest]) -> list[ScoreResponse]:
        """Score a batch of requests with the champion."""
        return score_batch(self._champion(), requests)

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
