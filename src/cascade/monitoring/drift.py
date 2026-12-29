"""Feature drift with Evidently 0.7 and prediction drift as PSI (chapter 07 §4).

Drift compares the current window's snapshots with the serving model's ``reference_sample.parquet``
(validation rows with their scores, written at training time). Two cautions shape the code:

* **Argument order.** Evidently 0.7's ``Report.run(current_data, reference_data)`` takes the
  *current* data first, the reverse of the legacy API. Swapping them flips every asymmetric test
  without any error, so ``feature_drift`` names both arguments.
* **Drift is not a retrain signal.** Weather drifts every day by nature. These numbers feed the
  ``FeatureDrift`` warning and the boards; only a performance drop on labels retrains (07 §5).

Evidently is imported inside the functions: it is heavy, and the CLI must stay light.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

PSI_EPSILON = 1e-4
FEW_VALUES = 5  # at most this many distinct values: compared as categories


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index of ``current`` against ``reference``.

    Bins are the reference's quantiles, so each holds about the same share of reference rows;
    repeated edges (a score with many equal values) are merged. Empty bins get ``PSI_EPSILON`` so
    the log stays finite. NaN values are ignored; an empty side gives NaN.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return math.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(ref, edges)[0] / len(ref)
    actual = np.histogram(cur, edges)[0] / len(cur)
    expected = np.clip(expected, PSI_EPSILON, None)
    actual = np.clip(actual, PSI_EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


@dataclass
class DriftResult:
    """Share of drifted features and each feature's score, plus the report for its HTML."""

    share_drifted: float
    features: dict[str, dict[str, Any]]
    snapshot: Any = field(default=None, repr=False)

    @property
    def drifted(self) -> list[str]:
        """Names of the features that drifted, in column order."""
        return [name for name, result in self.features.items() if result["drifted"]]

    def save_html(self, path: str) -> None:
        """Write Evidently's interactive report."""
        if self.snapshot is None:
            raise ValueError("no Evidently snapshot to save")
        self.snapshot.save_html(path)


def drift_methods(reference: pd.DataFrame, columns: Sequence[str]) -> dict[str, str]:
    """The Evidently method per column, fixed so calibration and monitoring measure alike.

    Few distinct values (flight categories 0 to 3) get Jensen-Shannon distance, the rest the
    normed Wasserstein distance: Evidently's own choices for large samples, written down so that
    a window with a different sample size can never switch method under a calibrated threshold.
    """
    return {
        name: (
            "jensenshannon" if reference[name].nunique(dropna=True) <= FEW_VALUES else "wasserstein"
        )
        for name in columns
    }


def feature_drift(
    *,
    current: pd.DataFrame,
    reference: pd.DataFrame,
    columns: list[str],
    drift_share: float,
    methods: Mapping[str, str] | None = None,
    thresholds: Mapping[str, float] | None = None,
) -> DriftResult:
    """Run ``DataDriftPreset`` over ``columns`` and read its numbers back.

    ``methods`` and ``thresholds`` name a method and a threshold per column; a column left out
    keeps Evidently's own choice (both at 0.1 on large samples). The monitor passes the champion's
    calibrated thresholds (``cascade.monitoring.calibration``). A column that is empty on either
    side cannot be tested and is reported as not drifted with a NaN score, so a dead feed is a
    data-quality finding (missing rate), not a drift one.
    """
    from evidently import Report
    from evidently.presets import DataDriftPreset

    usable = [
        name for name in columns if current[name].notna().any() and reference[name].notna().any()
    ]
    features: dict[str, dict[str, Any]] = {
        name: {"drift_score": math.nan, "drifted": False, "method": "untestable", "threshold": None}
        for name in columns
        if name not in usable
    }
    if not usable:
        return DriftResult(0.0, features)
    options: dict[str, Any] = {"columns": usable, "drift_share": drift_share}
    if methods:
        options["per_column_method"] = {k: v for k, v in methods.items() if k in usable}
    if thresholds:
        options["per_column_threshold"] = {
            k: float(v) for k, v in thresholds.items() if k in usable
        }
    # include_tests gives Evidently's own verdict per column (status FAIL = drifted), so the
    # direction of each test (a distance drifts when high, a p-value when low) is never guessed.
    snapshot = Report([DataDriftPreset(**options)], include_tests=True).run(
        current_data=current[usable].astype("float64"),
        reference_data=reference[usable].astype("float64"),
    )
    content = snapshot.dict()
    scores: dict[str, tuple[float, str, float]] = {}
    for metric in content["metrics"]:
        config = metric.get("config", {})
        if config.get("type", "").endswith("ValueDrift"):
            scores[config["column"]] = (
                float(metric["value"]),
                str(config["method"]),
                float(config["threshold"]),
            )
    verdicts: dict[str, bool] = {}
    for test in content["tests"]:
        params = test.get("metric_config", {}).get("params", {})
        if params.get("type", "").endswith("ValueDrift"):
            verdicts[params["column"]] = test.get("status") == "FAIL"
    for name in usable:
        score, used_method, limit = scores[name]
        features[name] = {
            "drift_score": score,
            "drifted": verdicts[name],
            "method": used_method,
            "threshold": limit,
        }
    ordered = {name: features[name] for name in columns}
    share = sum(1 for name in usable if ordered[name]["drifted"]) / len(columns)
    return DriftResult(share, ordered, snapshot)
