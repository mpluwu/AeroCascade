"""The initial champion gate and the model card (chapter 05 sections 6 and 8)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from cascade.common.config import Settings, load_settings
from cascade.training.dataset import dataset_path
from cascade.training.model import train_model
from cascade.training.model_card import write_model_card
from cascade.training.registry import apply_initial_gate, gate_report, initial_gate

PRIMARY = 120
SMALL_LGBM = {
    "n_estimators": 40,
    "early_stopping_rounds": 10,
    "min_data_in_leaf": 20,
    "num_leaves": 15,
}


def metrics(pr_auc: float, baseline: float, ece: float) -> dict[str, float]:
    return {
        f"test_pr_auc_h{PRIMARY}": pr_auc,
        f"best_baseline_test_pr_auc_h{PRIMARY}": baseline,
        f"test_ece_h{PRIMARY}": ece,
    }


def settings_with(tracking_uri: str | None = None, **promotion: float) -> Settings:
    overrides: dict[str, Any] = {"promotion": promotion} if promotion else {}
    if tracking_uri:
        overrides["mlflow"] = {"tracking_uri": tracking_uri}
    return load_settings(**overrides)


@pytest.mark.parametrize(
    ("values", "passed", "failing"),
    [
        (metrics(0.60, 0.58, 0.01), True, []),
        (metrics(0.59, 0.58, 0.01), True, []),  # exactly the minimum gain passes
        (metrics(0.585, 0.58, 0.01), False, ["beats_best_baseline"]),
        (metrics(0.70, 0.58, 0.06), False, ["calibrated"]),
        (metrics(0.50, 0.58, 0.09), False, ["beats_best_baseline", "calibrated"]),
    ],
)
def test_initial_gate_checks(values: dict[str, float], passed: bool, failing: list[str]) -> None:
    decision = initial_gate(values, load_settings(), "3", "run")
    assert decision.passed is passed
    assert sorted(k for k, ok in decision.checks.items() if not ok) == failing
    assert json.loads(decision.as_json())["decision"] == ("promoted" if passed else "rejected")
    assert "| beats_best_baseline |" in gate_report(decision)


def register(client: MlflowClient, name: str, values: dict[str, float]) -> str:
    """Register a version whose run carries ``values``; no model files are needed by the gate."""
    experiment = client.get_experiment_by_name("cascade-del15")
    assert experiment is not None
    run = client.create_run(experiment.experiment_id)
    for key, value in values.items():
        client.log_metric(run.info.run_id, key, value)
    client.set_terminated(run.info.run_id)
    if not client.search_registered_models(f"name='{name}'"):
        client.create_registered_model(name)
    version = client.create_model_version(
        name, f"runs:/{run.info.run_id}/model", run_id=run.info.run_id
    )
    return str(version.version)


def test_a_passing_gate_moves_champion_and_keeps_the_old_one_as_previous(
    local_mlflow: str,
) -> None:
    settings = settings_with(local_mlflow)
    client = MlflowClient(tracking_uri=local_mlflow)
    name, registry = settings.registry.model_name, settings.registry
    skeleton = register(client, name, metrics(0.3, 0.3, 0.02))
    client.set_registered_model_alias(name, registry.champion_alias, skeleton)
    candidate = register(client, name, metrics(0.62, 0.58, 0.01))
    client.set_registered_model_alias(name, registry.challenger_alias, candidate)
    decision = apply_initial_gate(settings)
    assert decision.passed and decision.model_version == candidate
    # the sqlite store returns versions as int, the REST API as str
    aliases = {k: str(v) for k, v in client.get_registered_model(name).aliases.items()}
    assert aliases == {registry.champion_alias: candidate, registry.previous_alias: skeleton}
    tag = json.loads(client.get_model_version(name, candidate).tags["gate_decision"])
    assert tag["decision"] == "promoted" and tag["gate"] == "initial"
    assert "gate_decision" in client.get_run(decision.run_id).data.tags
    stored = settings.reports_path / "eval" / decision.run_id / "gate.json"
    assert json.loads(stored.read_text())["checks"] == decision.checks


def test_a_failing_gate_moves_no_alias(local_mlflow: str) -> None:
    settings = settings_with(local_mlflow)
    client = MlflowClient(tracking_uri=local_mlflow)
    name, registry = settings.registry.model_name, settings.registry
    skeleton = register(client, name, metrics(0.3, 0.3, 0.02))
    client.set_registered_model_alias(name, registry.champion_alias, skeleton)
    candidate = register(client, name, metrics(0.585, 0.58, 0.01))
    client.set_registered_model_alias(name, registry.challenger_alias, candidate)
    decision = apply_initial_gate(settings, candidate)
    assert not decision.passed
    # the sqlite store returns versions as int, the REST API as str
    aliases = {k: str(v) for k, v in client.get_registered_model(name).aliases.items()}
    assert aliases == {registry.champion_alias: skeleton, registry.challenger_alias: candidate}
    tag = json.loads(client.get_model_version(name, candidate).tags["gate_decision"])
    assert tag["decision"] == "rejected"


def test_no_version_and_no_challenger_is_an_error(local_mlflow: str) -> None:
    settings = settings_with(local_mlflow)
    MlflowClient(tracking_uri=local_mlflow).create_registered_model(settings.registry.model_name)
    with pytest.raises(LookupError, match="challenger"):
        apply_initial_gate(settings)


def test_model_card_from_a_trained_and_gated_model(
    local_mlflow: str, make_split: Callable[..., pd.DataFrame], tmp_path: Path
) -> None:
    config = tmp_path / "configs" / "default.yaml"
    config.parent.mkdir()
    repo = Path(__file__).resolve().parents[2]
    config.write_text((repo / "configs" / "default.yaml").read_text(encoding="utf-8"))
    settings = load_settings(
        config_file=config,
        training={
            "lgbm": SMALL_LGBM,
            "tuning": {"enabled": False, "n_trials": 1, "timeout_min": 1},
            "baseline_max_rows": 2000,
        },
        mlflow={"tracking_uri": local_mlflow},
        promotion={"initial_min_gain_vs_baseline": -1.0, "max_ece": 1.0},
    )
    starts = {
        "train": datetime(2026, 1, 5, tzinfo=UTC),
        "valid": datetime(2026, 2, 2, tzinfo=UTC),
        "test": datetime(2026, 3, 2, tzinfo=UTC),
    }
    for seed, (split, start) in enumerate(starts.items()):
        path = dataset_path(settings.data_path, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        make_split(50, 4 if split == "train" else 2, seed=30 + seed, start=start).to_parquet(
            path, index=False
        )
    result = train_model(settings)
    assert apply_initial_gate(settings).passed
    card = write_model_card(settings, "champion").read_text(encoding="utf-8")
    assert card.startswith(
        f"# Model card: {settings.registry.model_name} version {result.model_version}"
    )
    for section in (
        "## Intended use",
        "## Out-of-scope uses",
        "## Training data and windows",
        "## Features",
        "## Metrics",
        "### Slices",
        "## Calibration",
        "## Known limitations",
        "## Ethical considerations",
        "## Version history",
    ):
        assert section in card, section
    assert "| M1 |" in card and "| B3 |" in card
    assert "promoted" in card
    assert f"| {result.model_version} | champion | M1 | promoted |" in card
