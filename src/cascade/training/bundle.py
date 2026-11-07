"""The model bundle: one MLflow pyfunc that holds everything needed to score (chapter 05 section 4).

Serving loads ``models:/cascade-del15@champion`` and calls ``predict`` with raw feature rows: codes
as text and numbers as numbers, in any column order. The bundle itself turns them into the model's
input, so the category lists and dtypes used in training can never drift from those used in serving.

Artifacts: ``classifier.txt`` (LightGBM), ``calibrator.pkl`` (isotonic), ``q50.txt`` and ``q90.txt``
(quantile models), ``feature_schema.json`` (names, categories, version and hash), ``metrics.json``,
``reference_sample.parquet`` (validation rows with scores, for drift) and ``model_card.md``.

Rules applied on every prediction:

* a request built for another feature schema is refused (``SchemaMismatchError``): another schema
  version, another schema hash (the category lists differ), or a missing feature column. A silently
  misaligned vector gives confident wrong scores;
* the quantile models carry no monotone constraint (LightGBM refuses one for this objective, see
  project notes), so ``q50 >= 0`` and ``q90 >= q50`` are enforced here;
* the calibrated probability is clipped to [0, 1].

``explain`` (on the unwrapped model, ``model.unwrap_python_model().explain``) returns the top-k
LightGBM contributions (``pred_contrib``, SHAP values for trees) in log-odds space. They add up to
the classifier's raw score; calibration is a non-decreasing map applied afterwards, so it never
reverses which features pushed a flight's risk up or down.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from mlflow.pyfunc import PythonModel

from cascade.features.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from cascade.training.dataset import model_frame

CLASSIFIER = "classifier.txt"
CALIBRATOR = "calibrator.pkl"
Q50 = "q50.txt"
Q90 = "q90.txt"
FEATURE_SCHEMA = "feature_schema.json"
METRICS = "metrics.json"
REFERENCE_SAMPLE = "reference_sample.parquet"
MODEL_CARD = "model_card.md"
OUTPUT_COLUMNS = ["p_del15", "delay_q50_min", "delay_q90_min"]


class SchemaMismatchError(ValueError):
    """The input does not match the feature schema the model was trained on."""


_EPSILON = 1e-7


@dataclass(frozen=True)
class PlattCalibrator:
    """Platt scaling: a logistic regression on the classifier's log-odds.

    Isotonic regression is the default calibrator; Platt's two parameters are steadier when a
    horizon has few positives (chapter 05 section 3), so training compares them in that case.
    Pickled into ``calibrator.pkl`` like the isotonic model, with the same ``predict``.
    """

    coef: float
    intercept: float

    @staticmethod
    def logit(raw: np.ndarray) -> np.ndarray:
        """Return the log-odds of probabilities, clipped away from 0 and 1."""
        p = np.clip(np.asarray(raw, dtype=float), _EPSILON, 1 - _EPSILON)
        return np.asarray(np.log(p / (1 - p)))

    @classmethod
    def fit(cls, raw: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        """Fit on validation scores and labels, without regularisation."""
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(C=1e6, max_iter=1000)
        model.fit(cls.logit(raw).reshape(-1, 1), np.asarray(y))
        return cls(float(model.coef_[0, 0]), float(model.intercept_[0]))

    def predict(self, raw: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities."""
        return np.asarray(1 / (1 + np.exp(-(self.coef * self.logit(raw) + self.intercept))))


@dataclass
class ModelParts:
    """The loaded pieces of one bundle."""

    classifier: lgb.Booster
    calibrator: Any
    q50: lgb.Booster
    q90: lgb.Booster
    schema: dict[str, Any]

    @property
    def categories(self) -> dict[str, list[str]]:
        """The category lists fixed at training time."""
        categories: dict[str, list[str]] = self.schema["categories"]
        return categories


def load_parts(paths: dict[str, str]) -> ModelParts:
    """Load the pieces from artifact paths keyed by file name."""
    with open(paths[CALIBRATOR], "rb") as handle:
        calibrator = pickle.load(handle)
    return ModelParts(
        classifier=lgb.Booster(model_file=paths[CLASSIFIER]),
        calibrator=calibrator,
        q50=lgb.Booster(model_file=paths[Q50]),
        q90=lgb.Booster(model_file=paths[Q90]),
        schema=json.loads(Path(paths[FEATURE_SCHEMA]).read_text(encoding="utf-8")),
    )


def check_input(
    frame: pd.DataFrame,
    schema: dict[str, Any],
    version: str | None,
    schema_hash: str | None = None,
) -> None:
    """Refuse another schema version or hash, or missing feature columns."""
    if version is not None and version != schema["version"]:
        raise SchemaMismatchError(f"model expects {schema['version']}, request has {version}")
    if schema_hash is not None and schema_hash != schema["schema_hash"]:
        expected = str(schema["schema_hash"])[:12]
        raise SchemaMismatchError(
            f"model expects schema hash {expected}, request has {schema_hash[:12]}"
        )
    missing = [name for name in schema["features"] if name not in frame.columns]
    if missing:
        raise SchemaMismatchError(f"missing feature columns: {missing[:5]} ({len(missing)} total)")


def predict_frame(parts: ModelParts, features: pd.DataFrame) -> pd.DataFrame:
    """Score raw feature rows; returns ``p_del15``, ``delay_q50_min``, ``delay_q90_min``."""
    matrix = model_frame(features, parts.categories)
    raw = parts.classifier.predict(matrix)
    probability = np.clip(parts.calibrator.predict(raw), 0.0, 1.0)
    q50 = np.maximum(parts.q50.predict(matrix), 0.0)
    q90 = np.maximum(parts.q90.predict(matrix), q50)
    return pd.DataFrame(
        {"p_del15": probability, "delay_q50_min": q50, "delay_q90_min": q90},
        index=features.index,
    )


def explain_frame(parts: ModelParts, features: pd.DataFrame, top_k: int) -> list[dict[str, Any]]:
    """Return, per row, the base log-odds and the ``top_k`` largest contributions by size.

    Ties in size keep schema order, so the answer is the same on every call.
    """
    names = list(parts.schema["features"])
    matrix = model_frame(features, parts.categories)
    contributions = np.asarray(parts.classifier.predict(matrix, pred_contrib=True))
    values, base = contributions[:, :-1], contributions[:, -1]
    order = np.argsort(-np.abs(values), axis=1, kind="stable")[:, :top_k]
    explained = []
    for row, columns in enumerate(order):
        explained.append(
            {
                "base_log_odds": float(base[row]),
                "contributions": [
                    {
                        "feature": names[column],
                        "value": _plain(matrix.iat[row, column]),
                        "contribution": float(values[row, column]),
                    }
                    for column in columns
                ],
            }
        )
    return explained


def _plain(value: Any) -> Any:
    """Return a JSON-ready feature value: NaN and missing codes become ``None``."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return None
    return value if isinstance(value, str) else float(value)


class CascadeModel(PythonModel):  # type: ignore[misc]
    """MLflow wrapper around ``ModelParts``; see the module docstring for its rules."""

    parts: ModelParts

    def load_context(self, context: Any) -> None:
        """Load the artifacts once, when MLflow loads the model."""
        self.parts = load_parts(dict(context.artifacts))

    def predict(
        self, context: Any, model_input: pd.DataFrame, params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Score raw feature rows.

        ``params["feature_schema_version"]`` and ``params["schema_hash"]`` are checked when given.
        """
        given = params or {}
        check_input(
            model_input,
            self.parts.schema,
            given.get("feature_schema_version"),
            given.get("schema_hash"),
        )
        return predict_frame(self.parts, model_input)

    def explain(self, model_input: pd.DataFrame, top_k: int = 5) -> list[dict[str, Any]]:
        """Return each row's top ``top_k`` log-odds contributions (see the module docstring)."""
        check_input(model_input, self.parts.schema, None)
        return explain_frame(self.parts, model_input, top_k)


def schema_document(categories: dict[str, list[str]], schema_hash: str) -> dict[str, Any]:
    """Return what ``feature_schema.json`` holds."""
    return {
        "version": FEATURE_SCHEMA_VERSION,
        "features": list(FEATURE_NAMES),
        "categories": categories,
        "schema_hash": schema_hash,
    }


def write_artifacts(
    directory: Path,
    *,
    classifier: lgb.Booster,
    calibrator: Any,
    q50: lgb.Booster,
    q90: lgb.Booster,
    schema: dict[str, Any],
    metrics: dict[str, float],
    reference: pd.DataFrame,
    model_card: str,
) -> dict[str, str]:
    """Write every artifact into ``directory``; return the mapping MLflow's ``artifacts`` takes."""
    directory.mkdir(parents=True, exist_ok=True)
    classifier.save_model(str(directory / CLASSIFIER))
    q50.save_model(str(directory / Q50))
    q90.save_model(str(directory / Q90))
    with open(directory / CALIBRATOR, "wb") as handle:
        pickle.dump(calibrator, handle)
    (directory / FEATURE_SCHEMA).write_text(json.dumps(schema, indent=2), encoding="utf-8")
    (directory / METRICS).write_text(
        json.dumps(metrics, indent=2, sort_keys=True, default=float), encoding="utf-8"
    )
    reference.to_parquet(directory / REFERENCE_SAMPLE, index=False)
    (directory / MODEL_CARD).write_text(model_card, encoding="utf-8")
    names = (
        CLASSIFIER,
        CALIBRATOR,
        Q50,
        Q90,
        FEATURE_SCHEMA,
        METRICS,
        REFERENCE_SAMPLE,
        MODEL_CARD,
    )
    return {name: str(directory / name) for name in names}
