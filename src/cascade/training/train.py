"""Model v0 (T1.6): train, calibrate, log to MLflow and register the skeleton champion.

The skeleton exists to make every later layer real, so it uses the configured LightGBM parameters
without tuning and a split inside the sample month: the first ``training.skeleton_train_days`` days
train, the rest validate (early stopping, calibration and metrics). It is registered as
``champion`` with ``skeleton=true`` and a gate decision that says the gate was relaxed, so nobody
can mistake it for a model that passed chapter 05 section 6. T3.8 and T3.9 replace it.

Why each piece:

* ``monotone_constraints``: more propagated delay must never lower the risk (chapter 05 section 3);
  a model that learned the opposite from noise would be impossible to explain to a controller;
* isotonic calibration on validation: the dashboard ranks and the alert budget reads probabilities
  as probabilities, so they have to be calibrated (ECE is logged);
* two quantile models: the dashboard shows q50 and q90 beside every probability (chapter 09 UX
  rules), and building them now keeps the bundle's contract fixed from the first model on.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.isotonic import IsotonicRegression

from cascade.common.config import Settings
from cascade.common.logs import get_logger
from cascade.features.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, schema_hash
from cascade.training.bundle import (
    CascadeModel,
    load_parts,
    predict_frame,
    schema_document,
    write_artifacts,
)
from cascade.training.dataset import (
    fit_categories,
    load_labelled,
    model_frame,
    sample_horizons,
    split_by_day,
)
from cascade.training.metrics import metrics_by_horizon

log = get_logger(__name__)

EXPERIMENT = "cascade-del15"
_PIP_PACKAGES = ("lightgbm", "scikit-learn", "pandas", "pyarrow", "mlflow")


@dataclass(frozen=True)
class TrainResult:
    """What one training run produced."""

    run_id: str
    model_version: str | None
    metrics: dict[str, float]
    rows_train: int
    rows_valid: int


def _git(root: Path, *args: str) -> str | None:
    """Run one read-only git command; ``None`` outside a checkout or without git."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout


def git_state(root: Path) -> tuple[str, str]:
    """Return the commit and whether the tree had uncommitted changes, as run tags.

    A run from a dirty tree is not reproducible from its sha alone, so the tag says so rather than
    letting the sha suggest more than it can promise.
    """
    sha = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=no")
    if sha is None or status is None:
        return "unknown", "unknown"
    return sha.strip(), "true" if status.strip() else "false"


def champion_exists(settings: Settings) -> bool:
    """Whether the registry already has a champion, so ``--if-missing`` can skip training."""
    from mlflow.exceptions import MlflowException

    client = MlflowClient(tracking_uri=settings.mlflow.tracking_uri)
    try:
        client.get_model_version_by_alias(
            settings.registry.model_name, settings.registry.champion_alias
        )
    except MlflowException:
        return False
    return True


def lgbm_params(settings: Settings, objective: str, **extra: Any) -> dict[str, Any]:
    """Return LightGBM parameters from ``training.lgbm`` plus a fixed seed (golden rule 5)."""
    config = settings.training.lgbm
    return {
        "objective": objective,
        "learning_rate": config.learning_rate,
        "num_leaves": config.num_leaves,
        "min_data_in_leaf": config.min_data_in_leaf,
        "feature_fraction": config.feature_fraction,
        "bagging_fraction": config.bagging_fraction,
        "bagging_freq": config.bagging_freq,
        "lambda_l2": config.lambda_l2,
        "seed": settings.project.seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 4,
        "verbosity": -1,
        **extra,
    }


def _fit(
    params: dict[str, Any],
    train: tuple[pd.DataFrame, np.ndarray],
    valid: tuple[pd.DataFrame, np.ndarray],
    settings: Settings,
) -> lgb.Booster:
    """Train with early stopping on the validation split."""
    train_set = lgb.Dataset(train[0], label=train[1], free_raw_data=False)
    valid_set = lgb.Dataset(valid[0], label=valid[1], reference=train_set, free_raw_data=False)
    return lgb.train(
        params,
        train_set,
        num_boost_round=settings.training.lgbm.n_estimators,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(settings.training.lgbm.early_stopping_rounds, verbose=False)],
    )


def fit_models(
    settings: Settings, train: pd.DataFrame, valid: pd.DataFrame
) -> tuple[lgb.Booster, IsotonicRegression, lgb.Booster, lgb.Booster, dict[str, list[str]]]:
    """Fit the classifier, its calibrator and both quantile models; return them with categories."""
    categories = fit_categories(train)
    dtype = settings.training.float_dtype
    x_train, x_valid = model_frame(train, categories, dtype), model_frame(valid, categories, dtype)
    monotone = [1 if name in settings.training.monotone_increasing else 0 for name in FEATURE_NAMES]
    classifier = _fit(
        lgbm_params(settings, "binary", monotone_constraints=monotone, metric="binary_logloss"),
        (x_train, train["y_del15"].to_numpy()),
        (x_valid, valid["y_del15"].to_numpy()),
        settings,
    )
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrator.fit(classifier.predict(x_valid), valid["y_del15"].to_numpy())
    quantiles = []
    for alpha in settings.training.quantiles:
        quantiles.append(
            _fit(
                lgbm_params(settings, "quantile", alpha=alpha, metric="quantile"),
                (x_train, train["y_dep_delay_min"].to_numpy()),
                (x_valid, valid["y_dep_delay_min"].to_numpy()),
                settings,
            )
        )
    q50, q90 = quantiles
    return classifier, calibrator, q50, q90, categories


def hourly_prior(train: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    """Baseline B0: the training del15 rate of each local departure hour (chapter 05 section 2)."""
    rates = train.groupby("sched_dep_hour_local")["y_del15"].mean()
    prior = float(train["y_del15"].mean())
    return frame["sched_dep_hour_local"].map(rates).fillna(prior).to_numpy()


def model_card_text(settings: Settings, month: str, metrics: dict[str, float]) -> str:
    """Return a short card for the skeleton; the full generated card arrives with T3.9."""
    primary = settings.prediction.primary_horizon_min
    return "\n".join(
        [
            "# cascade-del15 skeleton model (T1.6)",
            "",
            "Not for decisions. This model exists so serving, streaming and the dashboard have",
            "something real to run. It skipped the promotion gate (`skeleton=true`).",
            "",
            f"- Trained on the first {settings.training.skeleton_train_days} days of {month}, "
            "validated on the rest of the month.",
            f"- Feature schema {FEATURE_SCHEMA_VERSION}; congestion, statistics, 3-hour weather "
            "and holiday features are NaN stubs at this stage.",
            f"- Validation PR-AUC at h={primary}: "
            f"{metrics.get(f'valid_pr_auc_h{primary}', float('nan')):.3f}.",
            "- Calibration was fitted on the same validation days it is measured on, so the logged",
            "  ECE is optimistic. Honest calibration numbers come with the test split in T3.8.",
            "",
        ]
    )


def train_skeleton(
    settings: Settings, month: str | None = None, *, register: bool = True
) -> TrainResult:
    """Train model v0 on one month, log it and, if asked, register it as the skeleton champion."""
    month = month or settings.scope.sample_month
    labelled = load_labelled(settings, [month])
    sampled = sample_horizons(labelled, settings.training.horizon_sampling, settings.project.seed)
    train, valid = split_by_day(sampled, settings.training.skeleton_train_days)
    classifier, calibrator, q50, q90, categories = fit_models(settings, train, valid)

    document = schema_document(categories, schema_hash(categories))
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        reference = valid.sample(
            n=min(len(valid), settings.monitoring.reference_rows),
            random_state=settings.project.seed,
        )
        provisional = write_artifacts(
            directory / "provisional",
            classifier=classifier,
            calibrator=calibrator,
            q50=q50,
            q90=q90,
            schema=document,
            metrics={},
            reference=reference,
            model_card="",
        )
        parts = load_parts(provisional)
        scored = valid.assign(**predict_frame(parts, valid[list(FEATURE_NAMES)]))
        scored["b0_score"] = hourly_prior(train, valid)
        metrics = metrics_by_horizon("valid", scored, "p_del15")
        metrics.update(
            {
                f"b0_{key}": value
                for key, value in metrics_by_horizon("valid", scored, "b0_score").items()
                if "pr_auc" in key
            }
        )
        metrics["best_iteration"] = float(classifier.best_iteration)
        reference_scored = scored.loc[reference.index]
        artifacts = write_artifacts(
            directory / "bundle",
            classifier=classifier,
            calibrator=calibrator,
            q50=q50,
            q90=q90,
            schema=document,
            metrics=metrics,
            reference=reference_scored,
            model_card=model_card_text(settings, month, metrics),
        )
        return _log_and_register(
            settings, month, artifacts, valid, scored, metrics, len(train), register
        )


def _log_and_register(
    settings: Settings,
    month: str,
    artifacts: dict[str, str],
    valid: pd.DataFrame,
    scored: pd.DataFrame,
    metrics: dict[str, float],
    rows_train: int,
    register: bool,
) -> TrainResult:
    """Log the run, the bundle and the metrics; register and alias the version when asked."""
    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    registry = settings.registry
    example = valid[list(FEATURE_NAMES)].head(5)
    signature = infer_signature(
        example, scored[["p_del15", "delay_q50_min", "delay_q90_min"]].head(5)
    )
    sha, dirty = git_state(settings.project_root)
    tags = {
        "git_sha": sha,
        "git_dirty": dirty,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "schema_hash": json.loads(Path(artifacts["feature_schema.json"]).read_text())[
            "schema_hash"
        ],
        "config_hash": settings.config_hash(),
        "data_start": month,
        "data_end": month,
        "splits": f"days 1-{settings.training.skeleton_train_days} train, rest valid",
        "carriers": ",".join(settings.scope.carriers),
        "horizons": ",".join(str(h) for h in settings.prediction.horizons_min),
        "trigger_reason": "manual",
        "skeleton": "true",
    }
    with mlflow.start_run(run_name=f"skeleton-{month}") as run:
        mlflow.set_tags(tags)
        mlflow.log_params(
            {
                **{
                    f"lgbm_{key}": value
                    for key, value in settings.training.lgbm.model_dump().items()
                },
                "rows_train": rows_train,
                "rows_valid": len(valid),
            }
        )
        mlflow.log_metrics({key: value for key, value in metrics.items() if np.isfinite(value)})
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=CascadeModel(),
            artifacts=artifacts,
            signature=signature,
            input_example=example,
            pip_requirements=[f"{package}=={version(package)}" for package in _PIP_PACKAGES],
            registered_model_name=registry.model_name if register else None,
        )
    model_version = None
    if register and info.registered_model_version is not None:
        model_version = str(info.registered_model_version)
        client = MlflowClient()
        decision = {"decision": "promoted", "gate": "relaxed for the skeleton (T1.6)"}
        client.set_model_version_tag(registry.model_name, model_version, "skeleton", "true")
        client.set_model_version_tag(
            registry.model_name, model_version, "gate_decision", json.dumps(decision)
        )
        client.set_model_version_tag(
            registry.model_name, model_version, "trained_on_end_month", month
        )
        client.set_registered_model_alias(
            registry.model_name, registry.champion_alias, model_version
        )
    log.info("train.skeleton_done", run_id=run.info.run_id, model_version=model_version)
    return TrainResult(run.info.run_id, model_version, metrics, rows_train, len(valid))
