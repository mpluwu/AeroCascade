"""The names the monitor job writes to Postgres and the Grafana boards read (chapter 07 §3-4).

One row of ``cascade.monitoring_metrics`` is one number: ``metric`` says what it measures,
``slice`` which flights it covers, ``model_alias`` and ``model_version`` which model scored them
(empty for numbers that do not depend on a model), all for one tumbling window of sim time. Data
quality uses 6-hour windows and drift and performance daily ones (``cascade.monitoring.job``);
each row carries its own ``window_start`` and ``window_end``.

The names live here, not in the SQL of the boards or in the monitor code, so the two cannot drift
apart: ``tests/unit/test_observe_config.py`` fails when a board asks for a metric or a slice this
module does not define.

Slices are ``dimension=value`` text so a new dimension needs no schema change:

* ``all``: every labelled snapshot of the window;
* ``trigger=time`` and ``trigger=event``: the fixed horizons versus re-scores after an upstream
  event, which chapter 07 §4 asks to keep apart because event snapshots are scored when something
  has already gone wrong and so have a higher base rate;
* ``hub=hub`` and ``hub=non_hub``: origin in ``scope.hubs`` or not;
* ``o_fltcat=VFR`` (MVFR, IFR, LIFR, missing): the origin flight category at snapshot time;
* ``feature=<name>``: a per-feature number, such as its missing rate.
"""

from __future__ import annotations

from typing import Final

# --- Performance on delayed labels, per window, alias and slice --------------------------------
PR_AUC: Final = "pr_auc"
PR_AUC_H120: Final = "pr_auc_h120"  # snapshots at the primary horizon only
BRIER: Final = "brier"
ECE: Final = "ece"
BASE_RATE: Final = "base_rate"  # share of labelled snapshots whose flight was del15
MEAN_P: Final = "mean_p"  # mean predicted p_del15 over the same snapshots
RECALL_TOP10: Final = "recall_top10"  # recall of the window's top 10% by p_del15
Q90_COVERAGE: Final = "q90_coverage"  # share of delays at or below the predicted q90
N_LABELED: Final = "n_labeled"
# The PR-AUC the model's calibration expects for the window's base rate (monitoring.calibration);
# PerformanceDrop compares PR_AUC with it, on time-trigger snapshots like the calibration.
PR_AUC_EXPECTED: Final = "pr_auc_expected"

PERFORMANCE_METRICS: Final = (
    PR_AUC,
    PR_AUC_H120,
    BRIER,
    ECE,
    BASE_RATE,
    MEAN_P,
    RECALL_TOP10,
    Q90_COVERAGE,
    N_LABELED,
    PR_AUC_EXPECTED,
)

# --- Drift and data quality, per window (no labels needed) --------------------------------------
SHARE_DRIFTED: Final = "share_drifted"  # Evidently: share of drift_features that drifted
PSI_P_DEL15: Final = "psi_p_del15"  # prediction drift against the reference scores
BASE_RATE_SHIFT: Final = "base_rate_shift"  # |window base rate - reference base rate|
STALE_METAR_SHARE: Final = "stale_metar_share"
MISSING_RATE: Final = "missing_rate"  # slice feature=<name>
DLQ_COUNT: Final = "dlq_count"
SCHEMA_VIOLATIONS: Final = "schema_violations"
N_PREDICTIONS: Final = "n_predictions"
N_DRIFT_SAMPLE: Final = "n_drift_sample"  # time-trigger snapshots in the drift sample

WINDOW_METRICS: Final = (
    SHARE_DRIFTED,
    PSI_P_DEL15,
    BASE_RATE_SHIFT,
    STALE_METAR_SHARE,
    MISSING_RATE,
    DLQ_COUNT,
    SCHEMA_VIOLATIONS,
    N_PREDICTIONS,
    N_DRIFT_SAMPLE,
)

METRICS: Final = PERFORMANCE_METRICS + WINDOW_METRICS

# --- Slices -------------------------------------------------------------------------------------
SLICE_ALL: Final = "all"
SLICE_DIMENSIONS: Final = ("trigger", "hub", "o_fltcat", "feature")
TRIGGER_GROUPS: Final = ("time", "event")
HUB_GROUPS: Final = ("hub", "non_hub")
FLTCAT_GROUPS: Final = ("VFR", "MVFR", "IFR", "LIFR", "missing")


def slice_name(dimension: str, value: str) -> str:
    """Return the slice text for one dimension and value, e.g. ``slice_name("hub", "hub")``."""
    if dimension not in SLICE_DIMENSIONS:
        raise ValueError(f"unknown slice dimension {dimension!r}; known: {SLICE_DIMENSIONS}")
    return f"{dimension}={value}"


def is_known_slice(text: str) -> bool:
    """Whether a slice text is ``all`` or ``<known dimension>=<value>``."""
    if text == SLICE_ALL:
        return True
    dimension, sep, value = text.partition("=")
    return bool(sep) and bool(value) and dimension in SLICE_DIMENSIONS
