"""The ablation study: what M1 loses without each feature group (chapter 05 section 5).

M1 is refitted once per group with that group's columns removed. Everything else stays as it is
for the champion: its hyperparameters, the splits, early stopping, calibration and the seed. The
difference in test PR-AUC at the primary horizon is then what the group is worth *given the other
groups*: features overlap, so the differences do not add up to the whole.

Two things keep the table honest:

* the first variant removes nothing. It must reproduce the champion's own PR-AUC; if it does not,
  the data or the parameters changed and the other rows cannot be compared with the paper's;
* each difference has a 95% interval from a paired bootstrap over departure days. Flights of one
  day share weather and congestion, so resampling rows would make the interval too narrow.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.logs import get_logger
from cascade.features.schema import FEATURE_NAMES, FEATURES
from cascade.training.dataset import fit_categories, model_frame
from cascade.training.metrics import probability_metrics
from cascade.training.model import (
    EVAL_COLUMNS,
    TRAIN_COLUMNS,
    choose_calibrator,
    classifier_params,
    fit_booster,
    lgb_dataset,
    load_split,
    monotone_vector,
)

log = get_logger(__name__)

EXPERIMENT = "cascade-ablations"
GROUPS = ("rotation", "weather", "congestion", "stats")
FULL = "nothing"  # the variant that removes no group
BOOTSTRAP_DRAWS = 200


class NoChampionError(RuntimeError):
    """There is no champion whose hyperparameters the variants could share."""


@dataclass(frozen=True)
class Champion:
    """What the variants take from the champion, and the number the first one must reproduce."""

    version: str
    params: dict[str, Any]
    test_pr_auc: float | None


def kept_features(removed: str) -> list[str]:
    """The model's columns without one group, in schema order."""
    return [spec.name for spec in FEATURES if spec.group != removed]


def load_champion(settings: Settings) -> Champion:
    """Read the champion's version, hyperparameters and test PR-AUC from MLflow."""
    from mlflow.tracking import MlflowClient

    from cascade.training.retrain import champion_params

    params = champion_params(settings)
    if params is None:
        raise NoChampionError("no champion in the registry: run make train and make initial-gate")
    client = MlflowClient(tracking_uri=settings.mlflow.tracking_uri)
    version = client.get_model_version_by_alias(
        settings.registry.model_name, settings.registry.champion_alias
    )
    metric = f"test_pr_auc_h{settings.prediction.primary_horizon_min}"
    value = client.get_run(str(version.run_id)).data.metrics.get(metric)
    return Champion(str(version.version), params, value)


def fit_scores(
    settings: Settings,
    params: Mapping[str, Any],
    keep: Sequence[str],
    frames: Mapping[str, pd.DataFrame],
    matrices: Mapping[str, pd.DataFrame],
) -> tuple[np.ndarray, int]:
    """Fit one variant on ``keep`` and return its calibrated test scores and its tree count."""
    monotone = dict(zip(FEATURE_NAMES, monotone_vector(settings), strict=True))
    columns = list(keep)
    lgbm = {
        **classifier_params(settings, params),
        "monotone_constraints": [monotone[name] for name in columns],
    }
    train, valid = frames["train"], frames["valid"]
    train_set = lgb_dataset(matrices["train"][columns], train["y_del15"].to_numpy())
    valid_set = lgb_dataset(matrices["valid"][columns], valid["y_del15"].to_numpy(), train_set)
    booster = fit_booster(lgbm, train_set, valid_set, settings)
    calibrator, _ = choose_calibrator(
        np.asarray(booster.predict(matrices["valid"][columns])),
        valid["y_del15"].to_numpy(),
        valid["horizon_min"].to_numpy(),
        valid["flight_id"].astype(str).to_numpy(),
    )
    raw = np.asarray(booster.predict(matrices["test"][columns]))
    return np.asarray(calibrator.predict(raw)), int(booster.best_iteration)


def day_bootstrap(
    y: np.ndarray,
    scores: Mapping[str, np.ndarray],
    days: np.ndarray,
    seed: int,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, tuple[float, float]]:
    """95% interval of each variant's PR-AUC minus the full model's, resampling whole days.

    Every draw weights each row by how often its day was drawn, and scores all variants on the
    same draw, so the interval is of the difference and not of two separate numbers.
    """
    rng = np.random.default_rng(seed)
    codes, names = pd.factorize(days)
    differences: dict[str, list[float]] = {name: [] for name in scores if name != FULL}
    for _ in range(draws):
        counts = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        weight = counts[codes].astype(float)
        rows = weight > 0
        full = average_precision_score(y[rows], scores[FULL][rows], sample_weight=weight[rows])
        for name, values in differences.items():
            value = average_precision_score(y[rows], scores[name][rows], sample_weight=weight[rows])
            values.append(float(value - full))
    return {
        name: (float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975)))
        for name, values in differences.items()
    }


def variant_row(
    removed: str, test: pd.DataFrame, score: np.ndarray, primary: int
) -> dict[str, Any]:
    """PR-AUC per horizon and over all rows, and the probability metrics at the primary one."""
    y, horizons = test["y_del15"].to_numpy(), test["horizon_min"].to_numpy()
    row: dict[str, Any] = {"removed": removed, "features": len(kept_features(removed))}
    for horizon in sorted(np.unique(horizons), reverse=True):
        mask = horizons == horizon
        metrics = probability_metrics(y[mask], score[mask])
        row[f"pr_auc_h{int(horizon)}"] = metrics["pr_auc"]
        if int(horizon) == primary:
            row |= {f"{name}_h{primary}": metrics[name] for name in ("roc_auc", "brier", "ece")}
    row["pr_auc_all"] = float(average_precision_score(y, score))
    return row


def plot_ablations(table: pd.DataFrame, primary: int, path: Path) -> None:
    """One bar per removed group: how much test PR-AUC falls, with its 95% interval."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cascade.reporting.assets import _save, _style
    from cascade.reporting.palette import GRID, SERIES_BLUE, SURFACE, TEXT, TEXT_SECONDARY

    rows = table[table["removed"] != FULL].sort_values("delta_pr_auc", ascending=False)
    loss = -rows["delta_pr_auc"].to_numpy()
    spread = np.vstack([loss + rows["delta_high"], -rows["delta_low"] - loss]).clip(min=0)
    figure, axis = plt.subplots(figsize=(6.5, 0.5 * len(rows) + 1.3), facecolor=SURFACE)
    axis.barh(rows["removed"], loss, height=0.55, color=SERIES_BLUE)
    axis.errorbar(loss, rows["removed"], xerr=spread, fmt="none", ecolor=TEXT, elinewidth=1.2)
    for value, edge, name in zip(loss, loss + spread[1], rows["removed"], strict=True):
        axis.annotate(
            f"{value:.3f}".replace("-", "\N{MINUS SIGN}"), (max(edge, 0), name), (6, 0),
            textcoords="offset points",
            va="center", color=TEXT, fontsize=9,
        )  # fmt: skip
    axis.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
    axis.margins(x=0.12)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_xlabel(f"Fall in test PR-AUC at h={primary} min, 95% interval", color=TEXT_SECONDARY)
    axis.set_title("What M1 loses without each feature group", loc="left", color=TEXT, fontsize=11)
    _style(axis)
    _save(figure, path)


def run_ablations(settings: Settings, mlflow_logging: bool = True) -> pd.DataFrame:
    """Refit M1 without each group; write ``ablations.{csv,json,png}`` and return the table."""
    from cascade.training.evaluate import run_tags

    champion = load_champion(settings)
    primary = settings.prediction.primary_horizon_min
    frames = {
        "train": load_split(settings, "train", TRAIN_COLUMNS),
        "valid": load_split(settings, "valid", EVAL_COLUMNS),
        "test": load_split(settings, "test", EVAL_COLUMNS),
    }
    categories = fit_categories(frames["train"])
    matrices = {
        split: model_frame(frame, categories, settings.training.float_dtype)
        for split, frame in frames.items()
    }
    # The matrices hold the features now; what is left of the frames is small.
    frames = {split: frame.drop(columns=_unused(frame)) for split, frame in frames.items()}
    test = frames["test"]
    scores: dict[str, np.ndarray] = {}
    rows = []
    for removed in (FULL, *GROUPS):
        began = time.perf_counter()
        score, trees = fit_scores(
            settings, champion.params, kept_features(removed), frames, matrices
        )
        scores[removed] = score
        row = variant_row(removed, test, score, primary)
        rows.append({**row, "trees": trees, "seconds": round(time.perf_counter() - began, 1)})
        log.info("ablation.variant_done", removed=removed, pr_auc=row[f"pr_auc_h{primary}"])
    table = pd.DataFrame(rows)
    at_primary = (test["horizon_min"] == primary).to_numpy()
    intervals = day_bootstrap(
        test["y_del15"].to_numpy()[at_primary],
        {name: score[at_primary] for name, score in scores.items()},
        test["sched_dep_utc"].dt.date.to_numpy()[at_primary],
        settings.project.seed,
    )
    full = float(table.loc[table["removed"] == FULL, f"pr_auc_h{primary}"].iloc[0])
    table.insert(2, "delta_pr_auc", table[f"pr_auc_h{primary}"] - full)
    table.insert(3, "delta_low", [intervals.get(name, (0.0, 0.0))[0] for name in table["removed"]])
    table.insert(4, "delta_high", [intervals.get(name, (0.0, 0.0))[1] for name in table["removed"]])
    out = settings.reports_path / "assets" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    with atomic_write(out / "ablations.csv") as temp:
        table.to_csv(temp, index=False, float_format="%.6g")
    record = {
        "champion_version": champion.version,
        "champion_test_pr_auc": champion.test_pr_auc,
        "reproduced_test_pr_auc": full,
        "primary_horizon_min": primary,
        "params": champion.params,
        "bootstrap": {"unit": "departure day (UTC)", "draws": BOOTSTRAP_DRAWS, "interval": 0.95},
        "rows_test_primary": int(at_primary.sum()),
        "seed": settings.project.seed,
    }
    with atomic_write(out / "ablations.json") as temp:
        temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    plot_ablations(table, primary, out / "ablations.png")
    if mlflow_logging:
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=f"ablations-v{champion.version}"):
            mlflow.set_tags(run_tags(settings))
            mlflow.log_params({**champion.params, "champion_version": champion.version})
            for row in table.itertuples(index=False):
                mlflow.log_metric(f"delta_pr_auc_without_{row.removed}", float(row.delta_pr_auc))
            for name in ("ablations.csv", "ablations.json", "ablations.png"):
                mlflow.log_artifact(str(out / name))
    return table


def _unused(frame: pd.DataFrame) -> list[str]:
    """Feature columns the study reads from the matrices and not from the frames."""
    return [name for name in FEATURE_NAMES if name in frame and name != "horizon_min"]


def summary_lines(table: pd.DataFrame, champion_pr_auc: float | None, primary: int) -> list[str]:
    """The result as the command prints it, with a warning when the first row does not match."""
    lines = [f"{'removed':<12} {'PR-AUC':>7} {'change':>8}   95% interval"]
    for row in table.itertuples(index=False):
        value = getattr(row, f"pr_auc_h{primary}")
        interval = (
            "" if row.removed == FULL else f"   {row.delta_low:+.4f} to {row.delta_high:+.4f}"
        )
        lines.append(f"{row.removed:<12} {value:>7.4f} {row.delta_pr_auc:>+8.4f}{interval}")
    full = float(table.loc[table["removed"] == FULL, f"pr_auc_h{primary}"].iloc[0])
    if champion_pr_auc is not None and abs(full - champion_pr_auc) > 1e-3:
        lines.append(
            f"WARNING: the full model gives {full:.4f} but the champion's run says "
            f"{champion_pr_auc:.4f}: it was trained on other data, so do not mix the two."
        )
    return lines
