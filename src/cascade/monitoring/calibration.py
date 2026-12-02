"""Per-model alert calibration from the model's own test period (decided 2026-11-08, project notes).

The spec's first rules compared every window with one number per model: PerformanceDrop with
the pooled test PR-AUC, FeatureDrift with Evidently's default threshold of 0.1. Measured on the
champion's test period (Jan to Jun 2026) with daily windows, both fired on about half of all days
for a model known to be healthy, for two reasons:

* PR-AUC moves with the day's delay rate. Its floor *is* the base rate, so a quiet day scores
  lower with no loss of skill (slope 1.55 PR-AUC per unit of base rate; day-to-day sd 0.13).
* Distances to the reference move with season and weather far beyond 0.1 on ordinary days.

So each model gets a calibration, computed once on daily windows of its test split, the latest
months it never trained on, and stored with it in MLflow (``monitoring/calibration.json``):

* ``expected_pr_auc(base_rate) = intercept + slope * base_rate``, a least-squares line over the
  test days, with its residual sd. PerformanceDrop fires when a window's PR-AUC falls
  ``monitoring.alerts.pr_auc_drop`` below the value expected *for that window's base rate*.
* A drift threshold per feature: the ``monitoring.drift_threshold_quantile`` quantile of its daily
  distance to the reference sample, with the method fixed per feature (``drift.drift_methods``).
  A feature then drifts only when a day is more unusual than 95% of the test days were.

Windows are ``monitoring.report_window_hours`` long from ``window_offset_hours``, the same windows
the monitor uses, and the drift sample is drawn the same way (seeded reservoir), so a calibrated
number and a monitored number measure the same thing.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from cascade.common.config import Settings
from cascade.common.timeutils import to_iso_utc
from cascade.monitoring.drift import drift_methods, feature_drift
from cascade.monitoring.sampling import reservoir_sample, stable_seed
from cascade.training.metrics import probability_metrics

CALIBRATION_ARTIFACT = "monitoring/calibration.json"
CALIBRATION_DAYS_ARTIFACT = "monitoring/calibration_days.csv"
MIN_WINDOWS = 3  # a line through fewer points says nothing


@dataclass(frozen=True)
class Calibration:
    """One model's alert calibration; see the module docstring."""

    model_version: str
    source: str
    window_hours: int
    window_offset_hours: int
    windows: int
    pr_auc_intercept: float
    pr_auc_slope: float
    pr_auc_residual_sd: float
    drift_quantile: float
    drift_methods: dict[str, str]
    drift_thresholds: dict[str, float]

    def expected_pr_auc(self, base_rate: float) -> float:
        """The PR-AUC the model showed on test days with this base rate."""
        return self.pr_auc_intercept + self.pr_auc_slope * base_rate

    def to_json(self) -> str:
        """The artifact text."""
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Calibration:
        """Read an artifact back."""
        data: dict[str, Any] = json.loads(text)
        return cls(**data)


def window_starts(times: pd.Series, hours: int, offset_hours: int) -> pd.Series:
    """The window start of each timestamp, vectorised ``windows.window_start``."""
    shift = pd.Timedelta(hours=offset_hours % hours)
    utc = pd.to_datetime(times, utc=True)
    return (utc - shift).dt.floor(f"{hours}h") + shift


def calibration_days(
    frame: pd.DataFrame,
    reference: pd.DataFrame,
    settings: Settings,
    methods: dict[str, str],
) -> pd.DataFrame:
    """One row per daily test window: size, base rate, PR-AUC and each feature's distance.

    ``frame`` holds time-trigger snapshots with ``snapshot_time``, ``y_del15``, ``p_del15`` and
    the drift features, as the training test split does.
    """
    config = settings.monitoring
    columns = list(config.drift_features)
    starts = window_starts(
        frame["snapshot_time"], config.report_window_hours, config.window_offset_hours
    )
    rows = []
    for start, group in frame.groupby(starts, sort=True):
        y = group["y_del15"].to_numpy(dtype=float)
        if len(group) < config.calibration_min_rows or len(np.unique(y)) < 2:
            continue
        metrics = probability_metrics(y, group["p_del15"].to_numpy(dtype=float))
        start_dt = start.to_pydatetime()
        ordered = group.sort_values("snapshot_time", kind="stable")
        sample = pd.DataFrame(
            reservoir_sample(
                ordered[columns].to_dict("records"),
                config.current_sample_rows,
                stable_seed(settings.project.seed, "calibration", to_iso_utc(start_dt)),
            ),
            columns=columns,
        )
        drift = feature_drift(
            current=sample,
            reference=reference,
            columns=columns,
            drift_share=config.alerts.drift_share_warn,
            methods=methods,
        )
        rows.append(
            {
                "window_start": start_dt,
                "n": len(group),
                "base_rate": metrics["base_rate"],
                "pr_auc": metrics["pr_auc"],
                **{f"distance_{k}": v["drift_score"] for k, v in drift.features.items()},
            }
        )
    return pd.DataFrame(rows)


def fit_calibration(
    days: pd.DataFrame,
    *,
    model_version: str,
    source: str,
    settings: Settings,
    methods: dict[str, str],
) -> Calibration | None:
    """Fit the PR-AUC line and the drift thresholds; ``None`` with too few usable days."""
    config = settings.monitoring
    usable = days.dropna(subset=["pr_auc", "base_rate"]) if len(days) else days
    if len(usable) < MIN_WINDOWS:
        return None
    slope, intercept = np.polyfit(usable["base_rate"], usable["pr_auc"], 1)
    residuals = usable["pr_auc"] - (intercept + slope * usable["base_rate"])
    sd = float(np.std(residuals, ddof=2)) if len(usable) > 2 else math.nan
    thresholds = {}
    for name in config.drift_features:
        distances = usable[f"distance_{name}"].dropna()
        if len(distances):
            thresholds[name] = float(np.quantile(distances, config.drift_threshold_quantile))
    return Calibration(
        model_version=model_version,
        source=source,
        window_hours=config.report_window_hours,
        window_offset_hours=config.window_offset_hours,
        windows=len(usable),
        pr_auc_intercept=float(intercept),
        pr_auc_slope=float(slope),
        pr_auc_residual_sd=sd,
        drift_quantile=config.drift_threshold_quantile,
        drift_methods=methods,
        drift_thresholds=thresholds,
    )


def calibrate(
    frame: pd.DataFrame,
    reference: pd.DataFrame,
    settings: Settings,
    *,
    model_version: str,
    source: str,
) -> tuple[Calibration | None, pd.DataFrame]:
    """Calibrate one model from its scored test snapshots; also return the per-day table."""
    methods = drift_methods(reference, list(settings.monitoring.drift_features))
    days = calibration_days(frame, reference, settings, methods)
    calibration = fit_calibration(
        days, model_version=model_version, source=source, settings=settings, methods=methods
    )
    return calibration, days


# --- MLflow -------------------------------------------------------------------------------------


def log_calibration(
    settings: Settings, run_id: str, calibration: Calibration | None, days: pd.DataFrame
) -> None:
    """Store the calibration and its per-day table with the model's training run."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=settings.mlflow.tracking_uri)
    if calibration is not None:
        client.log_text(run_id, calibration.to_json(), CALIBRATION_ARTIFACT)
    client.log_text(
        run_id, days.to_csv(index=False, float_format="%.6g"), CALIBRATION_DAYS_ARTIFACT
    )


def calibrate_version(settings: Settings, model_version: str) -> Calibration | None:
    """Calibrate a registered version on the test split and store it with its run.

    For a model trained before calibration existed (the champion of Phase 3); newer models get
    theirs at training time. The test split is the one in ``data/training`` (``make dataset``).
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    from cascade.common.logs import get_logger
    from cascade.features.schema import FEATURE_NAMES
    from cascade.monitoring.reference import load_reference
    from cascade.training.dataset import dataset_path

    log = get_logger(__name__)
    name = settings.registry.model_name
    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    run_id = MlflowClient().get_model_version(name, model_version).run_id
    if run_id is None:
        raise ValueError(f"{name} version {model_version} has no training run")
    test = pd.read_parquet(dataset_path(settings.data_path, "test", settings.training.dataset_dir))
    model = mlflow.pyfunc.load_model(f"models:/{name}/{model_version}")
    columns = ["snapshot_time", "y_del15", *settings.monitoring.drift_features]
    frame = test[list(dict.fromkeys(columns))].copy()
    frame["p_del15"] = model.predict(test[list(FEATURE_NAMES)])["p_del15"].to_numpy()
    del test
    calibration, days = calibrate(
        frame,
        load_reference(settings, model_version).sample,
        settings,
        model_version=model_version,
        source=f"test split {settings.splits.test[0]}..{settings.splits.test[1]}",
    )
    log_calibration(settings, run_id, calibration, days)
    log.info(
        "monitor.calibrated",
        model_version=model_version,
        windows=len(days),
        fitted=calibration is not None,
    )
    return calibration
