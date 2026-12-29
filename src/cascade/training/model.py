"""M1, the main model: tuned, monotone, calibrated LightGBM plus delay quantiles (chapter 05 §3).

What is trained, and why each piece is there:

* a LightGBM classifier with native categoricals and ``monotone_constraints = +1`` for
  ``training.monotone_increasing``: more propagated delay, a later inbound or more overdue
  departures must never lower the risk. A model that learned the opposite from noise could not be
  explained to a controller, and ``monotone_violations`` checks the trained bundle, not only the
  parameter;
* an Optuna TPE search (seeded) over the space of chapter 05 §3, judged by PR-AUC at the primary
  horizon on validation. The configured parameters are enqueued as the first trial, so tuning can
  only keep or improve them. Each trial is a nested MLflow run;
* isotonic calibration fitted on validation. When a horizon has fewer than
  ``PLATT_CHECK_MIN_POSITIVES`` positives, Platt scaling is compared by cross-fitted log loss on
  validation and the better one is kept;
* quantile models q50 and q90 of the departure delay, without monotone constraints (LightGBM
  refuses them for this objective); the bundle enforces ``q50 >= 0`` and ``q90 >= q50``.

Every number about the model comes from ``cascade.training.evaluate``, the same harness that
judged the baselines, so M1 and B0 to B3 appear in one report and one table.

Reproducing a tuned model: the TPE sampler and LightGBM are seeded and deterministic, but a
timeout makes the number of trials depend on machine speed. The run logs ``tuning_trials``; rerun
with ``CASCADE__TRAINING__TUNING__N_TRIALS`` set to it and a long timeout to get the same model.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

from cascade.common.config import Settings
from cascade.common.logs import get_logger
from cascade.features.schema import CATEGORICAL_FEATURES, FEATURE_NAMES, schema_hash
from cascade.monitoring.calibration import calibrate, log_calibration
from cascade.training.bundle import (
    CascadeModel,
    ModelParts,
    PlattCalibrator,
    predict_frame,
    schema_document,
    write_artifacts,
)
from cascade.training.dataset import dataset_path, fit_categories, model_frame
from cascade.training.train import lgbm_params

log = get_logger(__name__)

EXPERIMENT = "cascade-del15"
PLATT_CHECK_MIN_POSITIVES = 1000  # chapter 05 section 3
CALIBRATION_FOLDS = 5
MONOTONE_CHECK_ROWS = 2000
MONOTONE_GRID_POINTS = 25
_PIP_PACKAGES = ("lightgbm", "scikit-learn", "pandas", "pyarrow", "mlflow")
TRAIN_COLUMNS = (*FEATURE_NAMES, "y_del15", "y_dep_delay_min")
EVAL_COLUMNS = ("flight_id", "snapshot_time", "sched_dep_utc", *TRAIN_COLUMNS)


@dataclass
class TrainedModel:
    """Everything one M1 fit produced, before it is written as a bundle."""

    classifier: lgb.Booster
    calibrator: Any
    q50: lgb.Booster
    q90: lgb.Booster
    categories: dict[str, list[str]]
    params: dict[str, Any]
    calibration: dict[str, Any] = field(default_factory=dict)
    tuning: dict[str, Any] = field(default_factory=dict)

    def parts(self) -> ModelParts:
        """Return the in-memory bundle pieces, so scoring here is exactly what serving does."""
        document = schema_document(self.categories, schema_hash(self.categories))
        return ModelParts(self.classifier, self.calibrator, self.q50, self.q90, document)


def load_split(settings: Settings, split: str, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read one split written by ``cascade train dataset``; codes become pandas categories."""
    frame = pd.read_parquet(
        dataset_path(settings.data_path, split, settings.training.dataset_dir),
        columns=list(columns),
    )
    for name in CATEGORICAL_FEATURES:
        frame[name] = frame[name].astype("category")
    return frame


def monotone_vector(settings: Settings) -> list[int]:
    """Return LightGBM's ``monotone_constraints``: +1 for the configured features, else 0."""
    return [1 if name in settings.training.monotone_increasing else 0 for name in FEATURE_NAMES]


def classifier_params(settings: Settings, overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Return the classifier's LightGBM parameters: config, monotone constraints, overrides."""
    return lgbm_params(
        settings,
        "binary",
        monotone_constraints=monotone_vector(settings),
        metric="binary_logloss",
        **overrides,
    )


def lgb_dataset(
    x: pd.DataFrame, y: np.ndarray, reference: lgb.Dataset | None = None
) -> lgb.Dataset:
    """Build a LightGBM dataset once, to be reused by every tuning trial.

    ``feature_pre_filter`` is off because the search changes ``min_data_in_leaf``, which LightGBM
    otherwise bakes into the binned dataset.
    """
    return lgb.Dataset(
        x,
        label=y,
        reference=reference,
        free_raw_data=False,
        params={"feature_pre_filter": False},
    )


def fit_booster(
    params: Mapping[str, Any], train: lgb.Dataset, valid: lgb.Dataset, settings: Settings
) -> lgb.Booster:
    """Train with early stopping on the validation split."""
    return lgb.train(
        dict(params),
        train,
        num_boost_round=settings.training.lgbm.n_estimators,
        valid_sets=[valid],
        callbacks=[lgb.early_stopping(settings.training.lgbm.early_stopping_rounds, verbose=False)],
    )


def search_space(trial: Any) -> dict[str, Any]:
    """The search space of chapter 05 section 3."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 31, 255),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 50, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 0.0, 10.0),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 4.0),
    }


def configured_trial(settings: Settings) -> dict[str, Any]:
    """The configured parameters as a point of the search space (the first trial)."""
    config = settings.training.lgbm
    return {
        "num_leaves": config.num_leaves,
        "min_data_in_leaf": config.min_data_in_leaf,
        "learning_rate": config.learning_rate,
        "feature_fraction": config.feature_fraction,
        "lambda_l2": config.lambda_l2,
        "scale_pos_weight": 1.0,
    }


def tune(
    settings: Settings,
    train: lgb.Dataset,
    valid: lgb.Dataset,
    x_primary: pd.DataFrame,
    y_primary: np.ndarray,
    on_trial: Callable[[int, dict[str, Any], dict[str, float]], None] | None = None,
) -> tuple[dict[str, Any], lgb.Booster, dict[str, Any]]:
    """Search the space with seeded TPE; return the best overrides, its booster and a summary.

    ``x_primary`` and ``y_primary`` are the validation rows at the primary horizon, the objective's
    rows. The best booster is kept in memory, so the final model is the trial's own model, not a
    refit.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tuning = settings.training.tuning
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=settings.project.seed)
    )
    study.enqueue_trial(configured_trial(settings))
    best: dict[str, Any] = {}

    def objective(trial: Any) -> float:
        overrides = search_space(trial)
        began = time.perf_counter()
        booster = fit_booster(classifier_params(settings, overrides), train, valid, settings)
        score = float(average_precision_score(y_primary, booster.predict(x_primary)))
        metrics = {
            "valid_pr_auc_primary": score,
            "best_iteration": float(booster.best_iteration),
            "seconds": round(time.perf_counter() - began, 1),
        }
        log.info("train.trial_done", trial=trial.number, **metrics)
        if on_trial is not None:
            on_trial(trial.number, overrides, metrics)
        if not best or score > best["score"]:
            best.update(score=score, overrides=overrides, booster=booster)
        return score

    study.optimize(objective, n_trials=tuning.n_trials, timeout=tuning.timeout_min * 60)
    summary = {
        "tuning_trials": len(study.trials),
        "tuning_best_trial": study.best_trial.number,
        "tuning_best_valid_pr_auc_primary": best["score"],
        "tuning_configured_valid_pr_auc_primary": study.trials[0].value,
    }
    return best["overrides"], best["booster"], summary


def choose_calibrator(
    raw: np.ndarray, y: np.ndarray, horizons: np.ndarray, groups: np.ndarray
) -> tuple[Any, dict[str, Any]]:
    """Fit isotonic calibration on validation; compare Platt when a horizon has few positives.

    The comparison is cross-fitted (``CALIBRATION_FOLDS`` folds grouped by flight), because judging
    a calibrator on the rows it was fitted on always favours the more flexible isotonic map.
    """
    positives = {int(h): int(y[horizons == h].sum()) for h in np.unique(horizons)}
    report: dict[str, Any] = {"positives_per_horizon": positives, "calibrator": "isotonic"}
    if min(positives.values()) < PLATT_CHECK_MIN_POSITIVES:
        from sklearn.metrics import log_loss
        from sklearn.model_selection import GroupKFold

        losses = {"isotonic": 0.0, "platt": 0.0}
        for fit_rows, test_rows in GroupKFold(CALIBRATION_FOLDS).split(raw, y, groups):
            isotonic = _isotonic().fit(raw[fit_rows], y[fit_rows])
            platt = PlattCalibrator.fit(raw[fit_rows], y[fit_rows])
            for name, model in (("isotonic", isotonic), ("platt", platt)):
                p = np.clip(model.predict(raw[test_rows]), 1e-7, 1 - 1e-7)
                losses[name] += log_loss(y[test_rows], p, labels=[0, 1]) * len(test_rows)
        report["cross_fitted_log_loss"] = {k: v / len(raw) for k, v in losses.items()}
        report["calibrator"] = min(losses, key=lambda name: losses[name])
    if report["calibrator"] == "platt":
        return PlattCalibrator.fit(raw, y), report
    return _isotonic().fit(raw, y), report


def _isotonic() -> IsotonicRegression:
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")


def fit_m1(
    settings: Settings,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    tune_params: bool,
    on_trial: Callable[[int, dict[str, Any], dict[str, float]], None] | None = None,
    fixed_params: Mapping[str, Any] | None = None,
) -> TrainedModel:
    """Fit the classifier (tuned, fixed or configured), its calibrator and both quantiles."""
    categories = fit_categories(train)
    dtype = settings.training.float_dtype
    x_train, x_valid = model_frame(train, categories, dtype), model_frame(valid, categories, dtype)
    y_train, y_valid = train["y_del15"].to_numpy(), valid["y_del15"].to_numpy()
    train_set = lgb_dataset(x_train, y_train)
    valid_set = lgb_dataset(x_valid, y_valid, reference=train_set)
    primary = (valid["horizon_min"] == settings.prediction.primary_horizon_min).to_numpy()
    tuning: dict[str, Any] = {"tuning_trials": 0}
    if tune_params:
        overrides, classifier, tuning = tune(
            settings, train_set, valid_set, x_valid[primary], y_valid[primary], on_trial
        )
    else:
        overrides = dict(fixed_params) if fixed_params else configured_trial(settings)
        classifier = fit_booster(
            classifier_params(settings, overrides), train_set, valid_set, settings
        )
    calibrator, calibration = choose_calibrator(
        np.asarray(classifier.predict(x_valid)),
        y_valid,
        valid["horizon_min"].to_numpy(),
        valid["flight_id"].astype(str).to_numpy(),
    )
    # The quantile models reuse the binned datasets with the delay as label: bins do not depend on
    # the label, and a second dataset of the training split would cost a float64 copy of it.
    train_set.set_label(train["y_dep_delay_min"].to_numpy(dtype=float))
    valid_set.set_label(valid["y_dep_delay_min"].to_numpy(dtype=float))
    quantiles = []
    for alpha in settings.training.quantiles:
        params = lgbm_params(settings, "quantile", alpha=alpha, metric="quantile")
        quantiles.append(fit_booster(params, train_set, valid_set, settings))
    q50, q90 = quantiles
    params = {**classifier_params(settings, overrides), "best_iteration": classifier.best_iteration}
    return TrainedModel(classifier, calibrator, q50, q90, categories, params, calibration, tuning)


def monotone_violations(
    parts: ModelParts, rows: pd.DataFrame, features: tuple[str, ...], grid_max: float = 240.0
) -> dict[str, int]:
    """Count rows whose calibrated probability falls as one monotone feature rises.

    Each feature is swept over ``MONOTONE_GRID_POINTS`` values from 0 to ``grid_max`` with the
    other features held at the row's values. LightGBM's constraint and the non-decreasing
    calibrator promise zero; this checks the trained bundle rather than trusting the parameter.
    """
    counts = {}
    for name in features:
        previous = None
        falling = np.zeros(len(rows), dtype=bool)
        for value in np.linspace(0.0, grid_max, MONOTONE_GRID_POINTS):
            current = predict_frame(parts, rows.assign(**{name: value}))["p_del15"].to_numpy()
            if previous is not None:
                falling |= current < previous - 1e-12
            previous = current
        counts[name] = int(falling.sum())
    return counts


def quantile_metrics(y: np.ndarray, q50: np.ndarray, q90: np.ndarray) -> dict[str, float]:
    """MAE and pinball loss of q50, pinball and coverage of q90, and the raw crossing rate.

    ``q50`` and ``q90`` are the raw model outputs; coverage uses the enforced
    ``max(q50, q90)``, which is what the dashboard shows.
    """
    if not len(y):
        return {}

    def pinball(prediction: np.ndarray, alpha: float) -> float:
        difference = y - prediction
        return float(np.mean(np.maximum(alpha * difference, (alpha - 1) * difference)))

    shown_q50 = np.maximum(q50, 0.0)
    shown_q90 = np.maximum(q90, shown_q50)
    return {
        "q50_mae": float(np.mean(np.abs(y - shown_q50))),
        "q50_pinball": pinball(shown_q50, 0.5),
        "q90_pinball": pinball(shown_q90, 0.9),
        "q90_coverage": float(np.mean(y <= shown_q90)),
        "quantile_crossing": float(np.mean(q90 < q50)),
    }


def quantile_metrics_by_horizon(
    split: str, frame: pd.DataFrame, parts: ModelParts
) -> dict[str, float]:
    """Quantile metrics per horizon and overall, with the standard metric names."""
    matrix = model_frame(frame, parts.categories)
    q50, q90 = parts.q50.predict(matrix), parts.q90.predict(matrix)
    y = frame["y_dep_delay_min"].to_numpy(dtype=float)
    horizons = frame["horizon_min"].to_numpy()
    named: dict[str, float] = {}
    groups = [("all", np.ones(len(frame), dtype=bool))]
    groups += [(f"h{int(h)}", horizons == h) for h in sorted(np.unique(horizons), reverse=True)]
    for suffix, mask in groups:
        for metric, value in quantile_metrics(y[mask], q50[mask], q90[mask]).items():
            named[f"{split}_{metric}_{suffix}"] = value
    return named


class MonotonicityError(AssertionError):
    """The trained bundle lowers the risk when a monotone feature rises."""


@dataclass(frozen=True)
class M1Result:
    """What one ``cascade train model`` run produced."""

    run_id: str
    model_version: str | None
    metrics: dict[str, float]
    report: Path


def importance_table(parts: ModelParts, rows: pd.DataFrame) -> pd.DataFrame:
    """Gain importance, split count and mean |contribution| (log-odds) of every feature."""
    matrix = model_frame(rows, parts.categories)
    contributions = np.asarray(parts.classifier.predict(matrix, pred_contrib=True))[:, :-1]
    table = pd.DataFrame(
        {
            "feature": list(FEATURE_NAMES),
            "gain": parts.classifier.feature_importance("gain"),
            "splits": parts.classifier.feature_importance("split"),
            "mean_abs_contribution": np.abs(contributions).mean(axis=0),
        }
    )
    table["gain_share"] = table["gain"] / table["gain"].sum()
    return table.sort_values(["gain", "feature"], ascending=[False, True]).reset_index(drop=True)


def model_figures(
    table: pd.DataFrame,
    y: np.ndarray,
    raw: np.ndarray,
    calibrated: np.ndarray,
    directory: Path,
    primary: int,
    top: int = 20,
) -> list[Path]:
    """Gain share, mean |contribution| and reliability before and after calibration."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve

    from cascade.reporting.assets import GRID, SURFACE, TEXT, TEXT_SECONDARY, _save, _style
    from cascade.training.evaluate import SERIES

    written = []
    for column, title, name in (
        ("gain_share", f"Share of total gain, top {top} features", "importance_gain.png"),
        (
            "mean_abs_contribution",
            f"Mean |contribution| in log-odds, test h={primary}, top {top} features",
            "importance_contribution.png",
        ),
    ):
        rows = table.nlargest(top, column).iloc[::-1]
        figure, axis = plt.subplots(figsize=(7.0, 0.28 * top + 1.2), facecolor=SURFACE)
        axis.barh(rows["feature"], rows[column], color=SERIES[0], height=0.7)
        axis.set_title(title, loc="left", color=TEXT, fontsize=11)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        _style(axis)
        _save(figure, directory / name)
        written.append(directory / name)
    figure, axis = plt.subplots(figsize=(6.5, 4.5), facecolor=SURFACE)
    axis.plot(
        [0, 1],
        [0, 1],
        color=TEXT_SECONDARY,
        linewidth=1,
        linestyle=(0, (3, 3)),
        label="perfect calibration",
    )
    for index, (label, scores) in enumerate((("before (raw)", raw), ("after", calibrated))):
        observed, predicted = calibration_curve(
            y, np.clip(scores, 0, 1), n_bins=15, strategy="quantile"
        )
        axis.plot(
            predicted,
            observed,
            color=SERIES[index],
            linewidth=2,
            marker="o",
            markersize=4,
            label=label,
        )
    axis.set_xlabel("Mean predicted probability (15 equal-count bins)", color=TEXT_SECONDARY)
    axis.set_ylabel("Observed delay rate", color=TEXT_SECONDARY)
    axis.set_title(f"M1 calibration, test, h={primary} min", loc="left", color=TEXT, fontsize=11)
    axis.grid(color=GRID, linewidth=0.8)
    legend = axis.legend(frameon=False, fontsize=8, loc="upper left")
    for text in legend.get_texts():
        text.set_color(TEXT_SECONDARY)
    _style(axis)
    _save(figure, directory / "calibration_m1.png")
    written.append(directory / "calibration_m1.png")
    return written


def model_card_text(settings: Settings, metrics: Mapping[str, float]) -> str:
    """A short card for the bundle; T3.9 generates the full card from the registry."""
    primary = settings.prediction.primary_horizon_min
    train = settings.splits.train
    return "\n".join(
        [
            "# cascade-del15 M1",
            "",
            "Decision support for an airline operations control center: the probability that a",
            "flight leaves its gate 15 minutes or more late, with delay quantiles.",
            "",
            f"- Trained on {train[0]} to {train[1]}; validated (early stopping, tuning,",
            "  calibration) on the valid split; measured on the test split.",
            f"- Test PR-AUC at h={primary}: {metrics.get(f'test_pr_auc_h{primary}', math.nan):.3f};"
            f" ECE {metrics.get(f'test_ece_h{primary}', math.nan):.3f}.",
            "- The promotion gate (chapter 05 section 6) decides whether it becomes champion.",
            "",
        ]
    )


def _signature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Feature rows the way requests arrive: numbers as float64, codes as plain strings.

    The signature is inferred from these rows and MLflow enforces it on every prediction. The
    training splits are float32 (``training.float_dtype``), but JSON numbers decode to float64,
    and MLflow refuses to narrow float64 to float32; a float32 signature made the served model
    reject every request (found when version 3 was first served). The bundle narrows the numbers
    itself, in ``model_frame``.
    """
    out = frame[list(FEATURE_NAMES)].copy()
    for name in FEATURE_NAMES:
        if name in CATEGORICAL_FEATURES:
            out[name] = out[name].astype(object).where(out[name].notna(), None)
        else:
            out[name] = out[name].astype("float64")
    return out


def train_model(
    settings: Settings,
    tune_params: bool | None = None,
    register: bool = True,
    *,
    fixed_params: Mapping[str, Any] | None = None,
    experiment: str = EXPERIMENT,
    run_tags_extra: Mapping[str, str] | None = None,
    version_tags: Mapping[str, str] | None = None,
) -> M1Result:
    """Train M1, evaluate it with the baselines, log it to MLflow and register a challenger.

    A retrain (``cascade.training.retrain``) passes the champion's hyperparameters as
    ``fixed_params`` (used when not tuning), its own experiment, and tags naming the cutoff and
    the holdout month.

    Memory is kept under about 7 GB by order: the baselines are fitted first, from the Arrow table;
    the training split is released after fitting; test is loaded only for evaluation.
    """
    import mlflow
    import mlflow.pyfunc
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    from cascade.reporting.data_report import load_anomalies
    from cascade.training.evaluate import (
        Scored,
        evaluate,
        evaluation_dir,
        fit_baselines_from_dataset,
        run_tags,
        score_baselines,
        write_report,
    )

    tune_params = settings.training.tuning.enabled if tune_params is None else tune_params
    primary = settings.prediction.primary_horizon_min
    seed = settings.project.seed
    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    mlflow.set_experiment(experiment)
    baselines = fit_baselines_from_dataset(settings)
    with mlflow.start_run(run_name="m1") as run:
        run_id = run.info.run_id
        mlflow.set_tags(
            {
                **run_tags(settings),
                "model": "M1",
                "tuned": str(tune_params).lower(),
                **(run_tags_extra or {}),
            }
        )

        def on_trial(number: int, overrides: dict[str, Any], metrics: dict[str, float]) -> None:
            with mlflow.start_run(run_name=f"trial-{number}", nested=True):
                mlflow.log_params(overrides)
                mlflow.log_metrics(metrics)

        began = time.perf_counter()
        train = load_split(settings, "train", TRAIN_COLUMNS)
        valid = load_split(settings, "valid", EVAL_COLUMNS)
        rows_train = len(train)
        trained = fit_m1(settings, train, valid, tune_params, on_trial, fixed_params)
        del train
        fit_seconds = round(time.perf_counter() - began, 1)
        parts = trained.parts()
        check_rows = valid.sample(n=min(len(valid), MONOTONE_CHECK_ROWS), random_state=seed)
        violations = monotone_violations(
            parts, check_rows[list(FEATURE_NAMES)], settings.training.monotone_increasing
        )
        if any(violations.values()):
            raise MonotonicityError(f"probability falls as a monotone feature rises: {violations}")
        splits = {"valid": valid, "test": load_split(settings, "test", EVAL_COLUMNS)}
        scored = {s: predict_frame(parts, f[list(FEATURE_NAMES)]) for s, f in splits.items()}
        scorers = [
            Scored(
                "M1",
                "probability",
                {s: frame["p_del15"].to_numpy() for s, frame in scored.items()},
                description="calibrated LightGBM, monotone in the propagation features",
            ),
            *score_baselines(baselines, splits),
        ]
        anomalies = load_anomalies(
            settings.project_root / "configs" / "anomalies.yaml", confirmed_only=True
        )
        evaluation = evaluate(splits, scorers, settings, anomalies)
        metrics = dict(evaluation.metrics["M1"])
        for split, frame in splits.items():
            metrics.update(quantile_metrics_by_horizon(split, frame, parts))
        best_baseline = max(
            (s.name for s in scorers[1:]),
            key=lambda name: evaluation.metrics[name][f"test_pr_auc_h{primary}"],
        )
        metrics.update(
            {
                **{k: float(v) for k, v in trained.tuning.items() if k != "tuning_best_trial"},
                "best_iteration": float(trained.classifier.best_iteration),
                "fit_seconds": fit_seconds,
                "rows_train": float(rows_train),
                "monotone_violations": float(sum(violations.values())),
                f"best_baseline_test_pr_auc_h{primary}": evaluation.metrics[best_baseline][
                    f"test_pr_auc_h{primary}"
                ],
            }
        )
        directory = evaluation_dir(settings, run_id)
        write_report(evaluation, scorers, splits, directory, settings)
        test = splits["test"]
        at_primary = (test["horizon_min"] == primary).to_numpy()
        explain_rows = test.loc[at_primary].sample(
            n=min(int(at_primary.sum()), settings.monitoring.reference_rows // 2),
            random_state=seed,
        )
        table = importance_table(parts, explain_rows[list(FEATURE_NAMES)])
        table.to_csv(directory / "importance.csv", index=False, float_format="%.6g")
        raw = np.asarray(
            parts.classifier.predict(model_frame(test.loc[at_primary], parts.categories))
        )
        model_figures(
            table,
            test["y_del15"].to_numpy()[at_primary],
            raw,
            scorers[0].scores["test"][at_primary],
            directory,
            primary,
        )
        (directory / "training.json").write_text(
            json.dumps(
                {
                    "calibration": trained.calibration,
                    "tuning": trained.tuning,
                    "monotone_violations": violations,
                    "best_baseline": best_baseline,
                    "params": trained.params,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        reference = valid.sample(
            n=min(len(valid), settings.monitoring.reference_rows), random_state=seed
        )
        reference = pd.concat(
            [
                _signature_frame(reference),
                reference[["horizon_min"]].rename(columns={"horizon_min": "ref_horizon_min"}),
                scored["valid"].loc[reference.index],
            ],
            axis=1,
        )
        mlflow.log_params(
            {
                **{
                    f"lgbm_{k}": v for k, v in trained.params.items() if k != "monotone_constraints"
                },
                "calibrator": trained.calibration["calibrator"],
                "best_baseline": best_baseline,
                "rows_valid": len(valid),
            }
        )
        mlflow.log_metrics({k: v for k, v in metrics.items() if math.isfinite(v)})
        mlflow.log_artifacts(str(directory), artifact_path="eval")
        calibration_frame = test[
            list(dict.fromkeys(["snapshot_time", "y_del15", *settings.monitoring.drift_features]))
        ].copy()
        calibration_frame["p_del15"] = scorers[0].scores["test"]
        example = _signature_frame(valid.head(5))
        signature = infer_signature(example, scored["valid"].head(5))
        with tempfile.TemporaryDirectory() as scratch:
            artifacts = write_artifacts(
                Path(scratch),
                classifier=trained.classifier,
                calibrator=trained.calibrator,
                q50=trained.q50,
                q90=trained.q90,
                schema=parts.schema,
                metrics=metrics,
                reference=reference,
                model_card=model_card_text(settings, metrics),
            )
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=CascadeModel(),
                artifacts=artifacts,
                signature=signature,
                input_example=example,
                pip_requirements=[f"{p}=={version(p)}" for p in _PIP_PACKAGES],
                registered_model_name=settings.registry.model_name if register else None,
            )
    model_version = None
    if register and info.registered_model_version is not None:
        model_version = str(info.registered_model_version)
        client = MlflowClient(tracking_uri=settings.mlflow.tracking_uri)
        name = settings.registry.model_name
        client.set_model_version_tag(name, model_version, "model", "M1")
        for key, value in (version_tags or {}).items():
            client.set_model_version_tag(name, model_version, key, value)
        client.set_model_version_tag(
            name, model_version, "trained_on_end_month", str(settings.splits.train[1])[:7]
        )
        client.set_registered_model_alias(name, settings.registry.challenger_alias, model_version)
        # The monitor's alert calibration on the test days (cascade.monitoring.calibration).
        calibration, days = calibrate(
            calibration_frame,
            reference,
            settings,
            model_version=model_version,
            source=f"test split {settings.splits.test[0]}..{settings.splits.test[1]}",
        )
        log_calibration(settings, run_id, calibration, days)
    log.info(
        "train.m1_done",
        run_id=run_id,
        model_version=model_version,
        pr_auc=metrics.get(f"test_pr_auc_h{primary}"),
    )
    return M1Result(run_id, model_version, metrics, directory)
