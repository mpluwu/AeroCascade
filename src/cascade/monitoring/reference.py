"""What the monitor compares a window with: the serving model's own reference (chapter 07 §4).

Every model version carries two files from training (``cascade.training.bundle``):

* ``reference_sample.parquet``: validation snapshots with the model's scores. It is the drift
  reference (feature distributions and the ``p_del15`` distribution for PSI). Validation rows are
  used, not training rows, so the scores have the spread the model shows on unseen data.
* ``metrics.json``: the evaluation numbers. The *test* split (the latest months the model never
  saw) gives the expected base rate and PR-AUC, which is what a live window should be judged
  against; validation was also used to fit the calibrator, so its numbers flatter the model.

A version is downloaded once and kept under ``data/cache/monitoring/{model}/{version}/``: a
registered version never changes, so the cache can never go stale.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from cascade.common.config import Settings
from cascade.common.logs import get_logger
from cascade.monitoring.calibration import CALIBRATION_ARTIFACT, Calibration

log = get_logger(__name__)

REFERENCE_FILES = ("reference_sample.parquet", "metrics.json")


@dataclass(frozen=True)
class ModelReference:
    """One model version's reference sample and the numbers a window is judged against.

    ``calibration`` is ``None`` for a version that was never calibrated; the monitor then falls
    back to the spec's first rules (pooled test PR-AUC, Evidently's default thresholds) and says
    so in its log, because those rules are known to fire on ordinary days.
    """

    model_version: str
    sample: pd.DataFrame
    metrics: dict[str, float]
    calibration: Calibration | None = None

    def metric(self, name: str) -> float:
        """One evaluation number, NaN when the model did not log it."""
        value = self.metrics.get(name, math.nan)
        return float(value) if value is not None else math.nan

    @property
    def base_rate(self) -> float:
        """The test split's base rate over every horizon (time triggers only)."""
        return self.metric("test_base_rate_all")

    def pr_auc(self, primary_horizon_min: int | None = None) -> float:
        """The test PR-AUC over every horizon, or at one horizon."""
        suffix = "all" if primary_horizon_min is None else f"h{primary_horizon_min}"
        return self.metric(f"test_pr_auc_{suffix}")


def cache_dir(settings: Settings, model_version: str) -> Path:
    """Where one version's reference files are kept."""
    return (
        settings.data_path / "cache" / "monitoring" / settings.registry.model_name / model_version
    )


def _download(settings: Settings, model_version: str, target: Path) -> None:
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    target.mkdir(parents=True, exist_ok=True)
    for name in REFERENCE_FILES:
        # MLflow keeps the artifact's own sub-path under dst_path, so the returned path is used.
        local = mlflow.artifacts.download_artifacts(
            artifact_uri=(
                f"models:/{settings.registry.model_name}/{model_version}/artifacts/{name}"
            ),
            dst_path=str(target),
        )
        Path(local).replace(target / name)


def _calibration(settings: Settings, model_version: str, target: Path) -> Calibration | None:
    """The version's calibration, from the cache or its training run; ``None`` if it has none.

    Not cached when missing: ``cascade monitor calibrate`` may add it to a running monitor's
    champion, and the next pass should pick it up.
    """
    path = target / Path(CALIBRATION_ARTIFACT).name
    if not path.is_file():
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        run_id = (
            MlflowClient().get_model_version(settings.registry.model_name, model_version).run_id
        )
        try:
            local = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path=CALIBRATION_ARTIFACT, dst_path=str(target)
            )
        except Exception as error:  # MLflow raises its own exception types per store
            log.warning(
                "monitor.uncalibrated",
                model_version=model_version,
                hint=f"run: cascade monitor calibrate --version {model_version}",
                error=str(error)[:200],
            )
            return None
        Path(local).replace(path)
    return Calibration.from_json(path.read_text(encoding="utf-8"))


def load_reference(settings: Settings, model_version: str) -> ModelReference:
    """Return a version's reference, downloading it from MLflow on first use."""
    directory = cache_dir(settings, model_version)
    if not all((directory / name).is_file() for name in REFERENCE_FILES):
        log.info("monitor.reference_download", model_version=model_version)
        _download(settings, model_version, directory)
    sample = pd.read_parquet(directory / "reference_sample.parquet")
    metrics: dict[str, Any] = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    return ModelReference(
        model_version,
        sample,
        {k: float(v) for k, v in metrics.items() if _is_number(v)},
        _calibration(settings, model_version, directory),
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
