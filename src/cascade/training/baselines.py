"""The four baselines every model is measured against (chapter 05 section 2).

A model is only worth its complexity if it beats simple answers with the same harness:

* **B0 hourly prior**: the training del15 rate of each origin-local departure hour;
* **B1 historical lookup**: the ``origin_hour_del15_rate_12m`` statistic, the best answer a lookup
  table of the last year can give;
* **B2 propagation heuristic**: ``prop_delay_est_min`` as the score, "delayed if at least 15";
  it is a ranking score, not a probability, so probability metrics are not reported for it;
* **B3 logistic regression**: L2, median imputation with missing indicators, standardized numbers,
  one-hot hub codes. It trains on a seeded sample of at most ``training.baseline_max_rows`` rows,
  because a dense float64 design matrix of the whole training split would need several GB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from cascade.common.config import Settings
from cascade.features.schema import CATEGORICAL_FEATURES, FEATURE_NAMES

Kind = Literal["probability", "ranking"]
SCORE_CHUNK = 250_000


@dataclass
class Baseline:
    """A fitted baseline: a name, whether its score is a probability, and how to score rows."""

    name: str
    kind: Kind
    description: str
    state: dict[str, Any] = field(default_factory=dict)

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        """Score rows; higher means more likely delayed."""
        if self.name == "B0":
            rates = frame["sched_dep_hour_local"].map(self.state["rates"])
            return rates.fillna(self.state["prior"]).to_numpy(dtype=float)
        if self.name == "B1":
            values = frame["origin_hour_del15_rate_12m"].astype(float)
            return values.fillna(self.state["prior"]).to_numpy(dtype=float)
        if self.name == "B2":
            return frame["prop_delay_est_min"].astype(float).fillna(0.0).to_numpy()
        if self.name == "B3":
            # In chunks: the float64 design matrix with missing indicators is about 1.5 KB a row,
            # so two million validation rows at once would need about 3 GB.
            model, hubs = self.state["pipeline"], self.state["hubs"]
            parts = [
                model.predict_proba(_logistic_inputs(frame.iloc[low : low + SCORE_CHUNK], hubs))
                for low in range(0, len(frame), SCORE_CHUNK)
            ]
            return np.concatenate([part[:, 1] for part in parts]) if parts else np.empty(0)
        raise KeyError(self.name)

    @property
    def rule_threshold(self) -> float | None:
        """B2's own decision rule; the others get a threshold fitted on validation."""
        return self.state.get("rule_threshold")


def _logistic_inputs(frame: pd.DataFrame, hubs: list[str]) -> pd.DataFrame:
    """Numbers as they are, origin and destination as a hub code or ``OTHER``."""
    numeric = [name for name in FEATURE_NAMES if name not in CATEGORICAL_FEATURES]
    inputs = frame[numeric].astype("float64").copy()
    for column in ("origin", "dest"):
        codes = frame[column].astype("object")
        inputs[f"{column}_hub"] = codes.where(codes.isin(hubs), "OTHER").fillna("OTHER")
    return inputs


def logistic_sample_rows(total: int, limit: int, seed: int) -> np.ndarray:
    """Return the sorted row positions B3 trains on: all rows, or a seeded sample of ``limit``."""
    if total <= limit:
        return np.arange(total)
    return np.sort(np.random.default_rng(seed).choice(total, limit, replace=False))


def fit_baselines(
    train: pd.DataFrame, settings: Settings, logistic_rows: pd.DataFrame | None = None
) -> list[Baseline]:
    """Fit B0 to B3 on the training split.

    B0 and the prior use every row of ``train``, which only needs ``sched_dep_hour_local`` and
    ``y_del15``. B3 uses ``logistic_rows`` when given (the caller already drew
    ``logistic_sample_rows`` without loading the whole split), else that sample of ``train``.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    prior = float(train["y_del15"].mean())
    rates = train.groupby("sched_dep_hour_local")["y_del15"].mean().to_dict()
    b0 = Baseline(
        "B0",
        "probability",
        "train del15 rate by local departure hour",
        {"rates": rates, "prior": prior},
    )
    b1 = Baseline("B1", "probability", "origin_hour_del15_rate_12m", {"prior": prior})
    b2 = Baseline(
        "B2",
        "ranking",
        "prop_delay_est_min, delayed if >= threshold",
        {"rule_threshold": float(settings.prediction.delay_threshold_min)},
    )
    sample = logistic_rows
    if sample is None:
        positions = logistic_sample_rows(
            len(train), settings.training.baseline_max_rows, settings.project.seed
        )
        sample = train.iloc[positions]
    hubs = list(settings.scope.hubs)
    inputs = _logistic_inputs(sample, hubs)
    numeric = [column for column in inputs.columns if not column.endswith("_hub")]
    numeric = [column for column in numeric if inputs[column].notna().any()]
    columns = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                numeric,
            ),
            ("hubs", OneHotEncoder(handle_unknown="ignore"), ["origin_hub", "dest_hub"]),
        ]
    )
    pipeline = Pipeline(
        [
            ("inputs", columns),
            ("model", LogisticRegression(C=1.0, max_iter=500, random_state=settings.project.seed)),
        ]
    )
    pipeline.fit(inputs, sample["y_del15"].to_numpy())
    b3 = Baseline(
        "B3",
        "probability",
        f"L2 logistic regression on {len(sample)} training rows",
        {"pipeline": pipeline, "hubs": hubs},
    )
    return [b0, b1, b2, b3]
