"""The ablation study: one group out at a time, everything else as the champion (05 section 5)."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from cascade.common.config import Settings, load_settings
from cascade.features.schema import FEATURE_NAMES, FEATURES
from cascade.training import ablation
from cascade.training.dataset import dataset_path, downcast

SplitMaker = Callable[..., pd.DataFrame]
PARAMS = {"num_leaves": 15, "min_data_in_leaf": 20, "learning_rate": 0.05}
STARTS = {
    "train": datetime(2026, 1, 5, tzinfo=UTC),
    "valid": datetime(2026, 2, 2, tzinfo=UTC),
    "test": datetime(2026, 3, 2, tzinfo=UTC),
}


def settings_for(tracking_uri: str) -> Settings:
    return load_settings(
        training={"lgbm": {"n_estimators": 60, "early_stopping_rounds": 10}},
        mlflow={"tracking_uri": tracking_uri},
    )


def register_champion(settings: Settings, test_pr_auc: float) -> None:
    """A champion as the study reads it: parameters and a metric on a run, and the alias."""
    client = MlflowClient(tracking_uri=settings.mlflow.tracking_uri)
    experiment = client.get_experiment_by_name("cascade-del15")
    assert experiment is not None
    run = client.create_run(experiment.experiment_id)
    for name, value in PARAMS.items():
        client.log_param(run.info.run_id, f"lgbm_{name}", value)
    client.log_metric(run.info.run_id, "test_pr_auc_h120", test_pr_auc)
    name = settings.registry.model_name
    client.create_registered_model(name)
    version = client.create_model_version(name, "file:///unused", run_id=run.info.run_id)
    client.set_registered_model_alias(name, settings.registry.champion_alias, version.version)


@pytest.fixture
def study(make_split: SplitMaker, local_mlflow: str) -> tuple[Settings, pd.DataFrame]:
    settings = settings_for(local_mlflow)
    client = MlflowClient(tracking_uri=local_mlflow)
    client.create_experiment(ablation.EXPERIMENT, artifact_location=_artifacts(settings))
    for index, (split, start) in enumerate(STARTS.items()):
        frame = make_split(70, 6 if split == "train" else 4, seed=31 + index, start=start)
        path = dataset_path(settings.data_path, split, settings.training.dataset_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        downcast(frame, "float32").to_parquet(path, index=False)
    register_champion(settings, 0.5)
    return settings, ablation.run_ablations(settings)


def _artifacts(settings: Settings) -> str:
    return (settings.reports_path / "mlflow-artifacts").as_uri()


def test_a_variant_keeps_every_column_but_its_group() -> None:
    assert ablation.kept_features(ablation.FULL) == list(FEATURE_NAMES)
    groups = {spec.name: spec.group for spec in FEATURES}
    for group in ablation.GROUPS:
        kept = ablation.kept_features(group)
        assert kept == [name for name in FEATURE_NAMES if groups[name] != group]
        assert 0 < len(kept) < len(FEATURE_NAMES)
    # Schedule is what is left when the four are gone, so it has no variant of its own.
    assert set(groups.values()) == {*ablation.GROUPS, "schedule"}


def test_only_the_group_that_carries_the_signal_costs_anything(
    study: tuple[Settings, pd.DataFrame],
) -> None:
    settings, table = study
    rows = table.set_index("removed")
    assert list(rows.index) == ["nothing", "rotation", "weather", "congestion", "stats"]
    # The synthetic label follows prop_delay_est_min alone, a rotation feature.
    assert rows.loc["rotation", "delta_pr_auc"] < -0.2
    assert rows.loc["rotation", "delta_high"] < 0
    assert rows.loc[["weather", "congestion", "stats"], "delta_pr_auc"].abs().max() < 0.1
    full = rows.loc["nothing"]
    assert full["features"] == 70
    assert (full["delta_pr_auc"], full["delta_low"], full["delta_high"]) == (0, 0, 0)
    out = settings.reports_path / "assets" / "eval"
    assert {path.name for path in out.iterdir()} == {
        "ablations.csv",
        "ablations.json",
        "ablations.png",
    }


def test_the_full_variant_is_the_champions_own_fit(
    study: tuple[Settings, pd.DataFrame], make_split: SplitMaker
) -> None:
    from cascade.training.bundle import predict_frame
    from cascade.training.metrics import probability_metrics
    from cascade.training.model import TRAIN_COLUMNS, fit_m1, load_split

    settings, table = study
    train, valid = (load_split(settings, s, TRAIN_COLUMNS) for s in ("train", "valid"))
    valid["flight_id"] = make_split(70, 4, seed=32, start=STARTS["valid"])["flight_id"]
    trained = fit_m1(settings, train, valid, tune_params=False, fixed_params=PARAMS)
    test = load_split(settings, "test", TRAIN_COLUMNS)
    rows = test[test["horizon_min"] == 120]
    p = predict_frame(trained.parts(), rows[list(FEATURE_NAMES)])["p_del15"]
    expected = probability_metrics(rows["y_del15"], p)["pr_auc"]
    assert table.loc[0, "pr_auc_h120"] == pytest.approx(expected, abs=1e-12)


def test_the_study_is_logged_with_its_parameters(study: tuple[Settings, pd.DataFrame]) -> None:
    settings, table = study
    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    [run] = mlflow.search_runs(experiment_names=[ablation.EXPERIMENT], output_format="list")
    assert run.data.params["champion_version"] == "1"
    logged = run.data.metrics["delta_pr_auc_without_rotation"]
    assert logged == pytest.approx(table.set_index("removed").loc["rotation", "delta_pr_auc"])


def test_without_a_champion_the_study_does_not_start(local_mlflow: str) -> None:
    with pytest.raises(ablation.NoChampionError, match="make initial-gate"):
        ablation.load_champion(settings_for(local_mlflow))


def test_the_interval_follows_days_not_rows() -> None:
    rng = np.random.default_rng(0)
    days = np.repeat(np.arange(30), 40)
    y = (rng.uniform(size=days.size) < 0.3).astype(int)
    good = y + rng.normal(0, 0.4, days.size)
    # Worse on ten whole days only: resampling days must show that spread, rows would hide it.
    bad = np.where(days < 10, rng.normal(size=days.size), good)
    scores = {ablation.FULL: good, "rotation": bad, "stats": good.copy()}
    intervals = ablation.day_bootstrap(y, scores, days, seed=1, draws=100)
    low, high = intervals["rotation"]
    assert low < high < 0
    assert intervals["stats"] == (0.0, 0.0)
    rowwise = ablation.day_bootstrap(y, scores, np.arange(days.size), seed=1, draws=100)
    assert high - low > 1.5 * (rowwise["rotation"][1] - rowwise["rotation"][0])
    assert ablation.day_bootstrap(y, scores, days, seed=1, draws=100) == intervals


def test_the_summary_warns_when_the_champion_is_not_reproduced(
    study: tuple[Settings, pd.DataFrame],
) -> None:
    _, table = study
    full = float(table.loc[0, "pr_auc_h120"])
    matching = ablation.summary_lines(table, full, 120)
    assert len(matching) == 6
    assert not any("WARNING" in line for line in matching)
    assert "WARNING" in ablation.summary_lines(table, full + 0.01, 120)[-1]


def monotone_of(params: dict[str, Any]) -> list[int]:
    return list(params["monotone_constraints"])


def test_constraints_follow_their_columns(
    make_split: SplitMaker, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings()
    seen: list[dict[str, Any]] = []

    class Stop(Exception):
        pass

    def spy(params: dict[str, Any], *_: Any) -> None:
        seen.append(params)
        raise Stop

    monkeypatch.setattr(ablation, "fit_booster", spy)
    frame = make_split(5, 1, seed=1)
    keep = ablation.kept_features("rotation")
    matrices = {split: frame[list(FEATURE_NAMES)] for split in ("train", "valid", "test")}
    for split in matrices:
        for name in ("origin", "dest", "carrier"):
            matrices[split] = matrices[split].assign(**{name: frame[name].astype("category")})
    with pytest.raises(Stop):
        ablation.fit_scores(
            settings, PARAMS, keep, dict.fromkeys(("train", "valid"), frame), matrices
        )
    constrained = {name for name, sign in zip(keep, monotone_of(seen[0]), strict=True) if sign}
    assert constrained == set(settings.training.monotone_increasing) & set(keep)
