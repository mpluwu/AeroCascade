"""M1 (chapter 05 sections 3 and 4): calibration, tuning, quantiles, monotonicity, the bundle."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from cascade.common.config import Settings, load_settings
from cascade.features.schema import FEATURE_NAMES
from cascade.training.bundle import (
    ModelParts,
    PlattCalibrator,
    SchemaMismatchError,
    check_input,
    explain_frame,
)
from cascade.training.dataset import dataset_path, downcast, model_frame
from cascade.training.model import (
    choose_calibrator,
    fit_m1,
    load_split,
    monotone_violations,
    quantile_metrics,
    train_model,
)

SplitMaker = Callable[..., pd.DataFrame]
SMALL_LGBM = {
    "n_estimators": 60,
    "early_stopping_rounds": 10,
    "min_data_in_leaf": 20,
    "num_leaves": 15,
}
VALID_START = datetime(2026, 2, 2, tzinfo=UTC)
TEST_START = datetime(2026, 3, 2, tzinfo=UTC)


def small_settings(tracking_uri: str | None = None, **training: Any) -> Settings:
    overrides: dict[str, Any] = {
        "training": {
            "lgbm": SMALL_LGBM,
            "tuning": {"enabled": False, "n_trials": 3, "timeout_min": 30},
            "baseline_max_rows": 2000,
            **training,
        }
    }
    if tracking_uri is not None:
        overrides["mlflow"] = {"tracking_uri": tracking_uri}
    return load_settings(**overrides)


@pytest.fixture(scope="module")
def frames(make_split: SplitMaker) -> dict[str, pd.DataFrame]:
    return {
        "train": make_split(70, 6, seed=21),
        "valid": make_split(70, 3, seed=22, start=VALID_START),
        "test": make_split(70, 3, seed=23, start=TEST_START),
    }


@pytest.fixture(scope="module")
def trained(frames: dict[str, pd.DataFrame]) -> Any:
    return fit_m1(small_settings(), frames["train"], frames["valid"], tune_params=False)


def test_platt_recovers_a_logistic_map() -> None:
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.01, 0.99, 20000)
    truth = 1 / (1 + np.exp(-(2.0 * PlattCalibrator.logit(raw) + 0.5)))
    y = (rng.uniform(size=raw.size) < truth).astype(int)
    platt = PlattCalibrator.fit(raw, y)
    assert platt.coef == pytest.approx(2.0, abs=0.1)
    assert platt.intercept == pytest.approx(0.5, abs=0.1)
    assert np.all(np.diff(platt.predict(np.sort(raw))) >= 0)


def test_isotonic_is_kept_without_a_comparison_when_every_horizon_has_enough_positives() -> None:
    rng = np.random.default_rng(1)
    raw = rng.uniform(size=6000)
    y = (rng.uniform(size=raw.size) < raw).astype(int)
    horizons = np.repeat([120.0, 60.0], 3000)
    _, report = choose_calibrator(raw, y, horizons, np.arange(raw.size).astype(str))
    assert report["calibrator"] == "isotonic"
    assert "cross_fitted_log_loss" not in report


def test_few_positives_trigger_a_cross_fitted_comparison_with_platt() -> None:
    rng = np.random.default_rng(2)
    raw = rng.uniform(0.01, 0.6, 400)
    y = (rng.uniform(size=raw.size) < raw).astype(int)
    calibrator, report = choose_calibrator(
        raw, y, np.full(raw.size, 120.0), np.arange(raw.size).astype(str)
    )
    assert set(report["cross_fitted_log_loss"]) == {"isotonic", "platt"}
    assert report["calibrator"] == min(
        report["cross_fitted_log_loss"], key=report["cross_fitted_log_loss"].get
    )
    assert isinstance(calibrator, PlattCalibrator) == (report["calibrator"] == "platt")


def test_quantile_metrics_by_hand() -> None:
    y = np.array([0.0, 10.0, 40.0, -5.0])
    q50 = np.array([5.0, 5.0, 20.0, -3.0])  # the last becomes 0 when shown
    q90 = np.array([20.0, 4.0, 60.0, 10.0])  # the second crosses and becomes 5
    result = quantile_metrics(y, q50, q90)
    assert result["q50_mae"] == pytest.approx((5 + 5 + 20 + 5) / 4)
    assert result["q90_coverage"] == pytest.approx(3 / 4)  # 10 > 5 is the only miss
    assert result["quantile_crossing"] == pytest.approx(1 / 4)
    pinball_q50 = np.mean([0.5 * 5, 0.5 * 5, 0.5 * 20, 0.5 * 5])
    assert result["q50_pinball"] == pytest.approx(pinball_q50)


def test_m1_is_monotone_in_every_constrained_feature(
    trained: Any, frames: dict[str, pd.DataFrame]
) -> None:
    rows = frames["valid"][list(FEATURE_NAMES)].head(300)
    settings = small_settings()
    violations = monotone_violations(trained.parts(), rows, settings.training.monotone_increasing)
    assert set(violations) == set(settings.training.monotone_increasing)
    assert sum(violations.values()) == 0


def test_the_monotone_check_catches_a_decreasing_bundle(
    trained: Any, frames: dict[str, pd.DataFrame]
) -> None:
    class Reversed:
        def predict(self, raw: np.ndarray) -> np.ndarray:
            return 1 - np.asarray(raw)

    parts = trained.parts()
    flipped = ModelParts(parts.classifier, Reversed(), parts.q50, parts.q90, parts.schema)
    rows = frames["valid"][list(FEATURE_NAMES)].head(300)
    assert monotone_violations(flipped, rows, ("prop_delay_est_min",))["prop_delay_est_min"] > 0


def test_m1_fit_is_deterministic(trained: Any, frames: dict[str, pd.DataFrame]) -> None:
    again = fit_m1(small_settings(), frames["train"], frames["valid"], tune_params=False)
    x = model_frame(frames["test"], trained.categories)
    assert np.array_equal(trained.classifier.predict(x), again.classifier.predict(x))
    assert np.array_equal(trained.q90.predict(x), again.q90.predict(x))


def test_tuning_starts_from_the_configured_parameters_and_is_seeded(
    frames: dict[str, pd.DataFrame],
) -> None:
    settings = small_settings(tuning={"enabled": True, "n_trials": 3, "timeout_min": 30})
    seen: list[tuple[int, dict[str, Any]]] = []
    first = fit_m1(
        settings, frames["train"], frames["valid"], True, lambda n, p, m: seen.append((n, p))
    )
    assert first.tuning["tuning_trials"] == 3
    assert seen[0][1]["num_leaves"] == SMALL_LGBM["num_leaves"]
    assert seen[0][1]["scale_pos_weight"] == 1.0
    best = first.tuning["tuning_best_valid_pr_auc_primary"]
    assert best >= first.tuning["tuning_configured_valid_pr_auc_primary"]
    second = fit_m1(settings, frames["train"], frames["valid"], True)
    assert second.params == first.params


def test_explain_contributions_add_up_to_the_raw_log_odds(
    trained: Any, frames: dict[str, pd.DataFrame]
) -> None:
    parts = trained.parts()
    rows = frames["test"][list(FEATURE_NAMES)].head(5)
    explained = explain_frame(parts, rows, top_k=len(FEATURE_NAMES))
    raw = parts.classifier.predict(model_frame(rows, parts.categories), raw_score=True)
    for item, expected in zip(explained, raw, strict=True):
        total = item["base_log_odds"] + sum(c["contribution"] for c in item["contributions"])
        assert total == pytest.approx(expected, abs=1e-6)
    top = explain_frame(parts, rows, top_k=3)[0]["contributions"]
    sizes = [abs(c["contribution"]) for c in top]
    assert len(top) == 3 and sizes == sorted(sizes, reverse=True)
    json.dumps(explained)  # JSON-ready, for the API


def test_a_request_with_another_schema_hash_is_refused(trained: Any) -> None:
    parts = trained.parts()
    rows = pd.DataFrame([dict.fromkeys(FEATURE_NAMES, 1.0)])
    check_input(rows, parts.schema, "fs_v1", parts.schema["schema_hash"])
    with pytest.raises(SchemaMismatchError, match="schema hash"):
        check_input(rows, parts.schema, "fs_v1", "0" * 64)


def test_train_model_end_to_end(local_mlflow: str, frames: dict[str, pd.DataFrame]) -> None:
    settings = small_settings(
        local_mlflow, tuning={"enabled": True, "n_trials": 2, "timeout_min": 30}
    )
    for split, frame in frames.items():
        path = dataset_path(settings.data_path, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        downcast(frame, "float32").to_parquet(path, index=False)  # as the builder writes
    result = train_model(settings)
    assert result.model_version == "1"
    primary = settings.prediction.primary_horizon_min
    for key in (
        f"test_pr_auc_h{primary}",
        f"test_q90_coverage_h{primary}",
        f"best_baseline_test_pr_auc_h{primary}",
        "tuning_trials",
        "monotone_violations",
    ):
        assert key in result.metrics, key
    assert result.metrics["tuning_trials"] == 2
    names = {path.name for path in result.report.iterdir()}
    assert names >= {
        "summary.md",
        "importance.csv",
        "calibration_m1.png",
        "training.json",
        "importance_gain.png",
        "importance_contribution.png",
        "slices.csv",
    }
    assert "| M1 | test |" in (result.report / "summary.md").read_text()
    client = MlflowClient(tracking_uri=settings.mlflow.tracking_uri)
    name = settings.registry.model_name
    version = client.get_model_version_by_alias(name, settings.registry.challenger_alias)
    assert str(version.version) == "1" and version.tags["model"] == "M1"
    trials = client.search_runs(
        [client.get_run(result.run_id).info.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{result.run_id}'",
    )
    assert len(trials) == 2
    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    model = mlflow.pyfunc.load_model(f"models:/{name}@{settings.registry.challenger_alias}")
    rows = load_split(settings, "test", tuple(FEATURE_NAMES)).head(4)
    # Shaped like a scoring request: JSON numbers are float64, codes plain strings or None.
    codes = ("origin", "dest", "carrier")
    rows = rows.astype(dict.fromkeys(codes, object)).astype(
        {name: "float64" for name in FEATURE_NAMES if name not in codes}
    )
    rows.loc[rows.index[0], "dest"] = None
    assert len(model.predict(rows)) == 4
    assert len(model.unwrap_python_model().explain(rows, top_k=2)[0]["contributions"]) == 2
