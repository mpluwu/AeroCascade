"""Data quality of one window: stale weather, missing features and dead letters (chapter 07 §4).

These catch *silent* failures: a broken METAR feed does not stop scoring, it only makes the
weather features NaN, which the model accepts. So the monitor counts what is missing rather than
waiting for a crash. Stale METAR and missing rates are counted over every champion request in one
pass (``cascade.monitoring.job.RequestTally``); this module reads the dead letters.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

from cascade.common.timeutils import parse_utc
from cascade.monitoring import catalog
from cascade.monitoring.performance import MetricValue
from cascade.monitoring.windows import Window

METAR_AGE_FEATURE = "o_metar_age_min"


# --- Dead letters -------------------------------------------------------------------------------

# Words in a dead letter's error that say the message broke a schema, not that a service failed: a
# pydantic ValidationError (malformed event or request) or BentoML's 422 for a wrong schema version.
_SCHEMA_MARKERS = ("validation error", "ValidationError", "HTTP 422", "feature_schema_version")


@dataclass(frozen=True)
class LetterInfo:
    """What the monitor needs from one dead letter."""

    sim_run_id: str | None
    snapshot_time: datetime | None
    schema_violation: bool


def letter_info(letter: Mapping[str, Any]) -> LetterInfo:
    """Read the run, snapshot time and kind of one ``DeadLetter`` (``cascade.stream.messages``).

    A dead-lettered scoring request carries its run and snapshot time in the original payload. A
    malformed replay event may not, and is then attributed to no window.
    """
    error = str(letter.get("error", ""))
    schema = any(marker in error for marker in _SCHEMA_MARKERS)
    try:
        payload = json.loads(letter.get("payload") or "{}")
    except (TypeError, ValueError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    run = payload.get("sim_run_id")
    moment = payload.get("snapshot_time") or payload.get("available_at")
    try:
        when = parse_utc(moment) if isinstance(moment, str) else None
    except ValueError:
        when = None
    return LetterInfo(run if isinstance(run, str) else None, when, schema)


def dead_letter_values(
    letters: Iterable[LetterInfo], sim_run_id: str, window: Window
) -> list[MetricValue]:
    """``dlq_count`` and ``schema_violations`` of the run's letters inside the window."""
    inside = [
        letter
        for letter in letters
        if letter.sim_run_id == sim_run_id
        and letter.snapshot_time is not None
        and window.start <= letter.snapshot_time < window.end
    ]
    return [
        MetricValue(catalog.DLQ_COUNT, catalog.SLICE_ALL, float(len(inside))),
        MetricValue(
            catalog.SCHEMA_VIOLATIONS,
            catalog.SLICE_ALL,
            float(np.sum([letter.schema_violation for letter in inside])),
        ),
    ]
