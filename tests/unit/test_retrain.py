"""Cutoff retraining, the holdout gate, promotion and rollback (T5.5)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from cascade.cli import app
from cascade.common.config import Settings, load_settings
from cascade.training.dataset import dataset_path, label_snapshots
from cascade.training.model import train_model
from cascade.training.promotion import (
    GateInputs,
    aliases,
    apply_holdout_gate,
    gate_markdown,
    holdout_gate,
    promote,
    rollback,
)
from cascade.training.retrain import (
    champion_params,
    plan_retrain,
    retrain,
    retrain_settings,
)

SMALL_LGBM = {
    "n_estimators": 40,
    "early_stopping_rounds": 10,
    "min_data_in_leaf": 20,
    "num_leaves": 15,
}


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


# --- The plan -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cutoff", "train", "valid", "holdout"),
    [
        ("2026-07-18T12:00", ("2024-07-01", "2026-02-28"), ("2026-03-01", "2026-05-31"), "2026-06"),
        # A cutoff at midnight of the 1st: the month just ended is complete and is the holdout.
        ("2026-07-01T00:00", ("2024-07-01", "2026-02-28"), ("2026-03-01", "2026-05-31"), "2026-06"),
        ("2026-10-01T00:00", ("2024-10-01", "2026-05-31"), ("2026-06-01", "2026-08-31"), "2026-09"),
        # Clamped at scope.data_start: a model of 2023 only, for drill C.
        ("2024-01-01T00:00", ("2023-01-01", "2023-08-31"), ("2023-09-01", "2023-11-30"), "2023-12"),
    ],
)
def test_plan_follows_the_cutoff(
    cutoff: str, train: tuple[str, str], valid: tuple[str, str], holdout: str
) -> None:
    plan = plan_retrain(at(cutoff), load_settings())
    assert (str(plan.train[0]), str(plan.train[1])) == train
    assert (str(plan.valid[0]), str(plan.valid[1])) == valid
    assert plan.holdout_month == holdout
    # Every training and validation day comes before the holdout, which ends before the cutoff.
    assert plan.train[1] < plan.valid[0] and plan.valid[1] < plan.holdout[0]
    assert datetime.combine(plan.holdout[1] + timedelta(days=1), datetime.min.time(), UTC) <= (
        plan.cutoff
    )


def test_plan_refuses_naive_or_too_early_cutoffs() -> None:
    with pytest.raises(ValueError, match="timezone"):
        plan_retrain(datetime(2026, 7, 1), load_settings())
    with pytest.raises(ValueError, match="no training months"):
        plan_retrain(at("2023-03-15T00:00"), load_settings())


def test_retrain_settings_change_only_splits_dataset_and_tuning() -> None:
    settings = load_settings(postgres={**load_settings().postgres.model_dump(), "password": "pw"})
    plan = plan_retrain(at("2026-07-18T12:00"), settings)
    local = retrain_settings(settings, plan, tune=False)
    assert local.splits.test == (date(2026, 6, 1), date(2026, 6, 30))
    assert local.training.dataset_dir == "retrain/cutoff-20260718T1200Z"
    assert local.training.tuning.enabled is False
    assert local.postgres.password is not None
    assert local.data_path == settings.data_path
    assert local.training.lgbm == settings.training.lgbm


def test_labels_unknown_at_the_cutoff_are_left_out() -> None:
    snapshots = pd.DataFrame(
        {
            "flight_id": ["A", "B"],
            "trigger": ["time:h120", "time:h120"],
            "snapshot_time": [at("2026-06-30T20:00"), at("2026-06-30T21:00")],
        }
    )
    flights = pd.DataFrame(
        {
            "flight_id": ["A", "B"],
            "cancelled": [False, False],
            "diverted": [False, False],
            "del15": [False, True],
            "dep_delay_minutes": [0.0, 90.0],
            "act_out_utc": [at("2026-06-30T22:00"), at("2026-07-01T00:30")],
        }
    )
    kept = label_snapshots(snapshots, flights, 300, cutoff=at("2026-07-01T00:00"))
    assert list(kept["flight_id"]) == ["A"]
    assert len(label_snapshots(snapshots, flights, 300)) == 2


# --- The gate -----------------------------------------------------------------------------------


def holdout(n: int = 4000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.25).astype(int)
    frame = pd.DataFrame(
        {
            "y_del15": y,
            "horizon_min": np.where(rng.random(n) < 0.8, 120, 60),
            "origin": np.where(rng.random(n) < 0.5, "SFO", "BOI"),
            "o_fltcat": rng.integers(0, 4, n).astype(float),
        }
    )
    return frame, y


def scores(y: np.ndarray, skill: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(0.2 + skill * (y - 0.25) + rng.normal(0, 0.15, len(y)), 0.001, 0.999)


def decide(inputs: GateInputs, schema_ok: bool = True, **promotion: Any) -> Any:
    base = load_settings()
    settings = load_settings(promotion={**base.promotion.model_dump(), **promotion})
    return holdout_gate(
        inputs,
        settings,
        challenger_version="7",
        champion_version="4",
        run_id="r",
        schema_ok=schema_ok,
    )


def test_a_better_calibrated_challenger_passes() -> None:
    frame, y = holdout()
    decision = decide(GateInputs(frame, scores(y, 0.3, 1), scores(y, 0.6, 2)), max_ece=1.0)
    assert decision.passed, decision.checks
    assert decision.values["holdout_gain"] > 0.005
    assert "shadow_gain" not in decision.checks  # no shadow run, nothing to block
    assert "| holdout_gain | True |" in gate_markdown(decision)


def test_a_worse_or_uncalibrated_or_incompatible_challenger_fails() -> None:
    frame, y = holdout()
    worse = decide(GateInputs(frame, scores(y, 0.6, 1), scores(y, 0.3, 2)), max_ece=1.0)
    assert not worse.checks["holdout_gain"] and not worse.passed
    assert not worse.checks["no_slice_regression"]
    better = GateInputs(frame, scores(y, 0.3, 1), scores(y, 0.6, 2))
    assert not decide(better, max_ece=0.0).checks["calibrated"]
    assert not decide(better, schema_ok=False, max_ece=1.0).passed


def test_small_slices_are_reported_but_not_gated() -> None:
    frame, y = holdout()
    inputs = GateInputs(frame, scores(y, 0.6, 1), scores(y, 0.3, 2))
    decision = decide(inputs, max_ece=1.0, min_slice_rows=10**6, min_gain=-1.0)
    assert decision.checks["no_slice_regression"]
    assert decision.values["slice_rows:hub=hub"] > 0


def test_shadow_counts_only_with_enough_labels() -> None:
    frame, y = holdout()
    shadow = pd.DataFrame(
        {"y_del15": y, "p_champion": scores(y, 0.6, 3), "p_challenger": scores(y, 0.3, 4)}
    )
    inputs = GateInputs(frame, scores(y, 0.3, 1), scores(y, 0.6, 2), shadow)
    many = decide(inputs, max_ece=1.0, min_shadow_labels=1000)
    assert many.checks["shadow_gain"] is False and not many.passed
    few = decide(inputs, max_ece=1.0, min_shadow_labels=10**6)
    assert "shadow_gain" not in few.checks and few.passed


# --- End to end on a local registry -------------------------------------------------------------


def write_splits(
    settings: Settings,
    make_split: Callable[..., pd.DataFrame],
    directory: str,
    starts: dict[str, datetime],
) -> None:
    for seed, (split, start) in enumerate(starts.items()):
        path = dataset_path(settings.data_path, split, directory)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = make_split(50, 4 if split == "train" else 2, seed=40 + seed, start=start)
        frame.to_parquet(path, index=False)


def test_retrain_gate_promote_and_rollback(
    local_mlflow: str,
    make_split: Callable[..., pd.DataFrame],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "configs" / "default.yaml"
    config.parent.mkdir()
    repo = Path(__file__).resolve().parents[2]
    config.write_text((repo / "configs" / "default.yaml").read_text(encoding="utf-8"))
    client = MlflowClient(tracking_uri=local_mlflow)
    client.create_experiment(
        "cascade-retrain", artifact_location=(tmp_path / "artifacts" / "retrain").as_uri()
    )
    settings = load_settings(
        config_file=config,
        training={
            **load_settings().training.model_dump(mode="json"),
            "lgbm": {**load_settings().training.lgbm.model_dump(), **SMALL_LGBM},
            "tuning": {"enabled": False, "n_trials": 1, "timeout_min": 1},
            "baseline_max_rows": 2000,
        },
        mlflow={**load_settings().mlflow.model_dump(), "tracking_uri": local_mlflow},
        promotion={
            **load_settings().promotion.model_dump(),
            "max_ece": 1.0,
            "min_gain": -1.0,
            "max_slice_regression": 1.0,
        },
        monitoring={**load_settings().monitoring.model_dump(), "calibration_min_rows": 10},
    )
    name, registry = settings.registry.model_name, settings.registry
    # A first champion from the main splits.
    write_splits(
        settings,
        make_split,
        "training",
        {
            "train": at("2026-01-05T00:00"),
            "valid": at("2026-02-02T00:00"),
            "test": at("2026-03-02T00:00"),
        },
    )
    first = train_model(settings)
    client.set_registered_model_alias(name, registry.champion_alias, str(first.model_version))
    client.delete_registered_model_alias(name, registry.challenger_alias)
    fixed = champion_params(settings)
    assert fixed is not None and fixed["num_leaves"] == SMALL_LGBM["num_leaves"]
    # A retrain at a cutoff, its splits written where retrain_settings points.
    cutoff = at("2026-07-18T12:00")
    plan = plan_retrain(cutoff, settings)
    write_splits(
        settings,
        make_split,
        f"retrain/{plan.tag}",
        {
            "train": at("2026-02-02T00:00"),
            "valid": at("2026-04-06T00:00"),
            "test": at("2026-06-01T00:00"),
        },
    )
    result = retrain(settings, cutoff, reason="alert", sim_run_id="sim-x", build_dataset=False)
    version = str(result.model_version)
    record = client.get_model_version(name, version)
    assert record.tags["holdout_month"] == "2026-06" and record.tags["trigger_reason"] == "alert"
    assert client.get_run(result.run_id).data.tags["fixed_params_from"] == "champion"
    assert aliases(settings)[registry.challenger_alias] == version
    # The gate (thresholds opened) promotes it; the old champion becomes previous.
    decision = apply_holdout_gate(settings)
    assert decision.passed and decision.model_version == version
    assert aliases(settings) == {
        registry.champion_alias: version,
        registry.challenger_alias: None,
        registry.previous_alias: str(first.model_version),
    }
    tag = json.loads(client.get_model_version(name, version).tags["gate_decision"])
    assert tag["gate"] == "holdout" and tag["holdout_month"] == "2026-06"
    assert (settings.reports_path / "eval" / result.run_id / "gate.md").is_file()
    # A dry run names both versions and changes nothing: no alias, no tag, no alert row.
    before = aliases(settings)
    with monkeypatch.context() as patch:
        alerts: list[Any] = []
        patch.setattr("cascade.training.promotion._record_alert", lambda *a: alerts.append(a))
        patch.setattr("cascade.common.config.get_settings", lambda: settings)
        assert rollback(settings, dry_run=True) == (version, str(first.model_version))
        shown = CliRunner().invoke(app, ["registry", "rollback", "--dry-run"])
        assert shown.exit_code == 0, shown.output
        assert f"would withdraw v{version} and restore v{first.model_version}" in shown.output
        assert alerts == []
    assert aliases(settings) == before
    assert "rolled_back_at" not in client.get_model_version(name, version).tags
    # Rollback restores the old champion once; a second rollback has nothing to go back to.
    assert rollback(settings) == (version, str(first.model_version))
    assert aliases(settings)[registry.champion_alias] == str(first.model_version)
    with pytest.raises(LookupError, match="previous"):
        rollback(settings)
    with pytest.raises(LookupError, match="previous"):
        rollback(settings, dry_run=True)
    # A manual promotion (drill C) records why.
    assert promote(settings, version, "drill") == str(first.model_version)
    assert "manual_promotion" in client.get_model_version(name, version).tags
