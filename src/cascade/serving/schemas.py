"""Request and response models of the scoring API (chapter 06 section 4).

Features travel as a name-to-value mapping rather than a positional list, so a client built for an
older or newer schema fails loudly on the version check instead of shifting every value by one.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

FeatureValue = float | int | str | None


class ScoreRequest(BaseModel):
    """One feature vector to score."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    flight_id: str
    feature_schema_version: str
    features: dict[str, FeatureValue]
    horizon_min: int
    sim_run_id: str | None = None


class ShadowScore(BaseModel):
    """The challenger's answer to the same request, shown as a shadow score only."""

    model_version: str
    p_del15: float
    delay_q50_min: float
    delay_q90_min: float


class ScoreResponse(BaseModel):
    """The champion's answer, with the model that gave it."""

    request_id: str
    flight_id: str
    p_del15: float = Field(ge=0.0, le=1.0)
    delay_q50_min: float
    delay_q90_min: float
    model_name: str
    model_version: str
    model_alias: str
    feature_schema_version: str
    served_at: datetime
    shadow: ShadowScore | None = None


class LoadedModelInfo(BaseModel):
    """One loaded model as ``/model_info`` reports it."""

    alias: str
    version: str
    run_id: str | None
    feature_schema_version: str
    schema_hash: str
    loaded_at: datetime


class ModelInfo(BaseModel):
    """What the service is serving right now."""

    model_name: str
    models: list[LoadedModelInfo]
    load_failures: int
