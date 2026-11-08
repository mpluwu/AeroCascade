"""Request and response models of the scoring API (chapter 06 section 4).

Features travel as a name-to-value mapping rather than a positional list, so a client built for an
older or newer schema fails loudly on the version check instead of shifting every value by one.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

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


class Contribution(BaseModel):
    """One feature's share of a score, in log-odds before calibration."""

    feature: str
    label: str
    value: FeatureValue
    contribution: float


class Explanation(BaseModel):
    """Why the champion gave a score: base log-odds plus the largest contributions.

    Contributions are LightGBM's SHAP values in log-odds, before the isotonic calibration. That
    calibration is non-decreasing, so a positive contribution always pushes the probability up, but
    the sizes are not percentage points (docs/model_card.md).
    """

    flight_id: str
    base_value: float
    contributions: list[Contribution]
    model_version: str
    space: str = "log_odds"


InboundStatus = Literal["none", "scheduled", "departed", "arrived"]


class InboundLeg(BaseModel):
    """The aircraft's previous leg, as far as it is known at ``as_of``."""

    model_config = ConfigDict(extra="forbid")

    status: InboundStatus
    sched_arr_utc: AwareDatetime | None = None
    sched_dep_utc: AwareDatetime | None = None
    dep_delay_min: float | None = None
    arr_delay_min: float | None = None


class WhatIfRequest(BaseModel):
    """A hypothetical flight to score against the airport state of the sim (or live) clock."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["sim", "live"] = "sim"
    carrier: str = Field(pattern=r"^[A-Z0-9]{2}$")
    origin: str = Field(pattern=r"^[A-Z0-9]{3}$")
    dest: str = Field(pattern=r"^[A-Z0-9]{3}$")
    sched_dep_local: datetime
    sched_block_min: float = Field(gt=0, le=1440)
    inbound: InboundLeg | None = None
    as_of: AwareDatetime | None = None


class WhatIfResponse(BaseModel):
    """The champion's score of a what-if flight, with what went into it."""

    p_del15: float = Field(ge=0.0, le=1.0)
    delay_q50_min: float
    delay_q90_min: float
    model_name: str
    model_version: str
    model_alias: str
    feature_schema_version: str
    served_at: datetime
    as_of: datetime
    state_as_of: dict[str, datetime | None]
    horizon_min: int
    features_used: dict[str, FeatureValue]
    partial_features: list[str]


class AirportStateOut(BaseModel):
    """One airport's latest state from Feast, for the dashboard's network page."""

    airport: str
    as_of: datetime | None
    values: dict[str, float | None]
