"""Messages between the stream workers (chapter 06 sections 1 and 2).

``ScoringRequest`` carries a whole feature vector, so the scorer never computes a feature
(ADR-003): what was scored is exactly what the engine built, and it is stored with the prediction.
NaN is not valid JSON, so missing feature values travel as ``null``.
"""

from __future__ import annotations

import math
from datetime import datetime

from pydantic import AwareDatetime, BaseModel, ConfigDict

from cascade.common.ids import request_id
from cascade.common.timeutils import to_iso_utc
from cascade.features.engine import Snapshot

FeatureValue = float | int | str | None


class ScoringRequest(BaseModel):
    """One snapshot on its way to the scorer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str
    sim_run_id: str
    flight_id: str
    snapshot_time: AwareDatetime
    trigger: str
    horizon_min: int
    feature_schema_version: str
    features: dict[str, FeatureValue]
    meta: dict[str, str]
    max_source_time: AwareDatetime


def _json_value(value: FeatureValue) -> FeatureValue:
    """Replace NaN with ``None``, the only way JSON can say "missing"."""
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def scoring_request(snapshot: Snapshot, sim_run_id: str) -> ScoringRequest:
    """Turn an engine snapshot into the message the processor publishes."""
    return ScoringRequest(
        request_id=request_id(
            sim_run_id, snapshot.flight_id, snapshot.snapshot_time, snapshot.trigger
        ),
        sim_run_id=sim_run_id,
        flight_id=snapshot.flight_id,
        snapshot_time=snapshot.snapshot_time,
        trigger=snapshot.trigger,
        horizon_min=snapshot.horizon_min,
        feature_schema_version=snapshot.feature_schema_version,
        features={name: _json_value(value) for name, value in snapshot.features.items()},
        meta={
            "origin": snapshot.origin,
            "dest": snapshot.dest,
            "tail_number": snapshot.tail_number or "",
            "sched_dep_utc": to_iso_utc(snapshot.sched_dep_utc),
        },
        max_source_time=snapshot.max_source_time,
    )


class PredictionMessage(BaseModel):
    """One stored prediction, as published on ``predictions.v1``."""

    model_config = ConfigDict(frozen=True)

    prediction_id: str
    sim_run_id: str
    flight_id: str
    snapshot_time: datetime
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
    served_at: datetime


class DeadLetter(BaseModel):
    """A message no worker could handle, kept with the reason for a person to look at."""

    source_topic: str
    partition: int
    offset: int
    key: str | None
    error: str
    payload: str
