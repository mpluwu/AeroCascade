"""What the dashboard says instead of the system's own names (chapter 09 section 1, UX rules).

``cascade.features.labels`` does this for features. This module covers the rest a controller meets:
why a flight was scored again, what a monitoring number means, and how sure a probability may look.
``tests/unit/test_dashboard_look.py`` fails when a trigger or a metric has no wording here.
"""

from __future__ import annotations

import math
from typing import Any, Final

from cascade.monitoring import catalog
from cascade.monitoring.alerts import (
    ACTION_ANNOTATE,
    ACTION_PIPELINE,
    ACTION_RECORD,
    ACTION_RETRAIN,
    ACTION_REVIEW,
    TRIGGER_FAILED,
)

# --- Probabilities -------------------------------------------------------------------------------

# Isotonic calibration can answer exactly 0 or 1. A forecast is never certain, so the screen stops
# one percent short of both; stored scores and metrics keep the model's own number.
LOWEST_SHOWN: Final = 0.01
HIGHEST_SHOWN: Final = 0.99


def percent(probability: Any) -> float | None:
    """Return a probability in percent for display, kept between 1 and 99."""
    if probability is None or math.isnan(float(probability)):
        return None
    return 100.0 * min(max(float(probability), LOWEST_SHOWN), HIGHEST_SHOWN)


def percent_text(probability: Any) -> str:
    """Return a probability as text such as ``72%``; empty when there is none."""
    value = percent(probability)
    return "" if value is None else f"{value:.0f}%"


# --- Score triggers ------------------------------------------------------------------------------

_EVENTS: Final = {
    "event:inbound_out": "inbound left the gate",
    "event:inbound_in": "inbound arrived",
    "event:inbound_cancelled": "inbound cancelled",
    "event:metar_fltcat": "origin weather category changed",
}


def trigger_text(trigger: Any) -> str:
    """Say why a flight was scored: a fixed time before departure or something that happened."""
    text = str(trigger or "")
    if text.startswith("time:h"):
        return f"{text.removeprefix('time:h')} min before departure"
    return _EVENTS.get(text, text)


# --- Monitoring numbers --------------------------------------------------------------------------

METRIC_NAMES: Final[dict[str, str]] = {
    catalog.PR_AUC: "PR-AUC",
    catalog.PR_AUC_EXPECTED: "PR-AUC expected at this base rate",
    catalog.PR_AUC_H120: "PR-AUC, 120 min before departure",
    catalog.BRIER: "Brier score",
    catalog.ECE: "Calibration error (ECE)",
    catalog.BASE_RATE: "Share delayed 15+ min",
    catalog.MEAN_P: "Mean predicted probability",
    catalog.RECALL_TOP10: "Delays caught in the top 10%",
    catalog.Q90_COVERAGE: "Delays at or below q90",
    catalog.N_LABELED: "Scores with a known outcome",
    catalog.SHARE_DRIFTED: "Features drifted",
    catalog.PSI_P_DEL15: "Score drift (PSI)",
    catalog.BASE_RATE_SHIFT: "Base-rate shift since training",
    catalog.STALE_METAR_SHARE: "Scores on stale weather",
    catalog.MISSING_RATE: "Missing rate",
    catalog.DLQ_COUNT: "Dead letters",
    catalog.SCHEMA_VIOLATIONS: "Schema violations",
    catalog.N_PREDICTIONS: "Scores",
    catalog.N_DRIFT_SAMPLE: "Scores in the drift sample",
}
_SHARES: Final = {
    catalog.BASE_RATE,
    catalog.MEAN_P,
    catalog.RECALL_TOP10,
    catalog.Q90_COVERAGE,
    catalog.SHARE_DRIFTED,
    catalog.BASE_RATE_SHIFT,
    catalog.STALE_METAR_SHARE,
    catalog.MISSING_RATE,
}
_COUNTS: Final = {
    catalog.N_LABELED,
    catalog.DLQ_COUNT,
    catalog.SCHEMA_VIOLATIONS,
    catalog.N_PREDICTIONS,
    catalog.N_DRIFT_SAMPLE,
}


def metric_value(metric: str, value: Any) -> str:
    """Format a monitoring number: shares in percent, counts whole, scores with three decimals."""
    if value is None or math.isnan(float(value)):
        return "n/a"
    if metric in _SHARES:
        return f"{float(value):.1%}"
    if metric in _COUNTS:
        return f"{float(value):,.0f}"
    return f"{float(value):.3f}"


# --- Alerts --------------------------------------------------------------------------------------

SEVERITY: Final = {"warn": "⚠️ warning", "crit": "🛑 critical"}
_ACTIONS: Final = {
    ACTION_RETRAIN: "retraining requested",
    ACTION_REVIEW: "asks for a human review",
    ACTION_PIPELINE: "asks to check the data pipeline",
    ACTION_ANNOTATE: "noted",
    ACTION_RECORD: "recorded",
}


def action_text(action: Any) -> str:
    """Say what the system did about an alert, from the action the monitor stored with it."""
    text = "" if action is None or action != action else str(action)
    if text.startswith("airflow:"):
        return "retraining started in Airflow"
    if text.startswith(TRIGGER_FAILED):
        return "retraining could not start, will be tried again"
    return _ACTIONS.get(text, text)


# --- Models --------------------------------------------------------------------------------------

_BASELINES: Final = {
    "B0": "hourly delay rate",
    "B1": "route and hour history",
    "B2": "rotation rule",
    "B3": "logistic regression",
}
_REASONS: Final = {
    "new_month": "a new month of data",
    "alert": "a quality alert",
    "manual": "started by hand",
}


def share_text(value: Any) -> str:
    """Return a share as text with one decimal, or ``n/a``."""
    return "n/a" if value is None or math.isnan(float(value)) else f"{float(value):.1%}"


def baseline_text(name: Any) -> str:
    """Say what a baseline does instead of its number."""
    return _BASELINES.get(str(name), str(name or "simple rule"))


def reason_text(tags: dict[str, Any]) -> str:
    """Say why a version was trained, from the tags the training job left on it."""
    if tags.get("skeleton") == "true":
        return "first end-to-end test"
    reason = str(tags.get("trigger_reason") or "")
    return _REASONS.get(reason, reason.replace("_", " ")) or "first full training"


def decision_text(tags: dict[str, Any], record: dict[str, Any]) -> str:
    """Say what happened to a version at the gate and after it."""
    if tags.get("rolled_back_at"):
        return "rolled back"
    if tags.get("manual_promotion"):
        return "promoted by a person"
    return str(record.get("decision") or "waiting")
