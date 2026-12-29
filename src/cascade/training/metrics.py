"""Evaluation metrics shared by training, evaluation and monitoring (chapter 05 section 5).

Metric names follow chapter 05 section 7: ``{split}_{metric}_h{h}`` per horizon and
``{split}_{metric}_all`` over every row. A metric that cannot be computed, such as PR-AUC on a slice
with one class, is NaN, never an exception: an empty monitoring window is a normal event.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

ECE_BINS = 15
_EPSILON = 1e-7


def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, bins: int = ECE_BINS) -> float:
    """Return the ECE over equal-width probability bins, weighted by bin size."""
    if len(y_true) == 0:
        return math.nan
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for bin_id in range(bins):
        mask = index == bin_id
        if mask.any():
            total += mask.mean() * abs(float(y_true[mask].mean()) - float(p[mask].mean()))
    return total


def probability_metrics(y_true: Iterable[float], p: Iterable[float]) -> dict[str, float]:
    """Return PR-AUC, ROC-AUC, Brier, log loss, ECE and the base rate of one set of rows."""
    y = np.asarray(list(y_true), dtype=float)
    prob = np.clip(np.asarray(list(p), dtype=float), _EPSILON, 1 - _EPSILON)
    metrics = {
        "n": float(len(y)),
        "base_rate": float(y.mean()) if len(y) else math.nan,
        "mean_p": float(prob.mean()) if len(y) else math.nan,
        "pr_auc": math.nan,
        "roc_auc": math.nan,
        "brier": math.nan,
        "log_loss": math.nan,
        "ece": expected_calibration_error(y, prob),
    }
    if len(y):
        metrics["brier"] = float(brier_score_loss(y, prob))
    if len(np.unique(y)) == 2:
        metrics["pr_auc"] = float(average_precision_score(y, prob))
        metrics["roc_auc"] = float(roc_auc_score(y, prob))
        metrics["log_loss"] = float(log_loss(y, prob, labels=[0, 1]))
    return metrics


def metrics_by_horizon(
    split: str, frame: pd.DataFrame, score_column: str, label_column: str = "y_del15"
) -> dict[str, float]:
    """Return named metrics per horizon and over all rows, ready to log."""
    named: dict[str, float] = {}
    groups = [("all", frame), *((f"h{int(h)}", g) for h, g in frame.groupby("horizon_min"))]
    for suffix, group in groups:
        for metric, value in probability_metrics(group[label_column], group[score_column]).items():
            named[f"{split}_{metric}_{suffix}"] = value
    return named
