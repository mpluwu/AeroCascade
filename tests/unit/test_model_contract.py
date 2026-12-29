"""Model bundle contract (08 §7): loads, output ranges, monotonicity, schema rejection, registry."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from cascade.common.config import Settings, load_settings
from cascade.features.backfill import SNAPSHOT_COLUMNS, snapshots_path, typed_frame
from cascade.features.schema import FEATURE_NAMES, schema_hash
from cascade.normalize.flights import processed_path
from cascade.training.bundle import (
    CascadeModel,
    SchemaMismatchError,
    load_parts,
    predict_frame,
    schema_document,
    write_artifacts,
)
from cascade.training.dataset import split_by_day
from cascade.training.train import fit_models, git_state, train_skeleton

REPO_ROOT = Path(__file__).resolve().parents[2]
SMALL_LGBM = {
    "n_estimators": 60,
    "early_stopping_rounds": 10,
    "min_data_in_leaf": 20,
    "num_leaves": 15,
}


def synthetic_rows(flights: int = 1500, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Snapshots and flights for July in which a late inbound makes a delay likely."""
    rng = np.random.default_rng(seed)
    start = datetime(2026, 7, 1, 6, tzinfo=UTC)
    snapshots, labels = [], []
    for index in range(flights):
        departure = start + timedelta(minutes=int(rng.integers(0, 30 * 24 * 60)))
        propagated = float(rng.exponential(10.0))
        delayed = rng.random() < 1 / (1 + np.exp(-(propagated - 12.0) / 5.0))
        flight_id = f"2026-07-{departure.day:02d}_UA_{index}_SFO_ORD_0900"
        for horizon in (240, 180, 120, 60, 30):
            row = dict.fromkeys(SNAPSHOT_COLUMNS)
            row.update(dict.fromkeys(FEATURE_NAMES, np.nan))
            row.update(
                {
                    "flight_id": flight_id,
                    "snapshot_time": departure - timedelta(minutes=horizon),
                    "trigger": f"time:h{horizon}",
                    "sched_dep_utc": departure,
                    "max_source_time": departure - timedelta(minutes=horizon),
                    "feature_schema_version": "fs_v1",
                    "horizon_min": float(horizon),
                    "sched_dep_hour_local": float(departure.hour),
                    "prop_delay_est_min": propagated,
                    "o_vis_sm": float(rng.uniform(0, 10)),
                    "origin": rng.choice(["SFO", "ORD", "EWR"]),
                    "dest": rng.choice(["SFO", "ORD", "DEN"]),
                    "carrier": "UA",
                }
            )
            snapshots.append(row)
        labels.append(
            {
                "flight_id": flight_id,
                "del15": bool(delayed),
                "dep_delay_minutes": float(rng.uniform(15, 120) if delayed else rng.uniform(0, 14)),
                "cancelled": False,
                "diverted": False,
                "act_out_utc": departure + timedelta(minutes=5),
            }
        )
    return typed_frame(pd.DataFrame(snapshots)), pd.DataFrame(labels)


def project(tmp_path: Path, tracking_uri: str) -> Settings:
    config = tmp_path / "configs" / "default.yaml"
    config.parent.mkdir()
    config.write_text(
        (REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    settings = load_settings(
        config_file=config,
        training={"lgbm": SMALL_LGBM},
        mlflow={"tracking_uri": tracking_uri},
    )
    snapshots, flights = synthetic_rows()
    path = snapshots_path(settings.data_path, "2026-07")
    path.parent.mkdir(parents=True)
    snapshots.to_parquet(path)
    flight_path = processed_path(settings.data_path, "2026-07")
    flight_path.parent.mkdir(parents=True)
    flights.to_parquet(flight_path)
    return settings


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A trained bundle saved as an MLflow model, built once for the module."""
    root = tmp_path_factory.mktemp("bundle")
    settings = load_settings(training={"lgbm": SMALL_LGBM})
    snapshots, flights = synthetic_rows()
    from cascade.training.dataset import label_snapshots

    labelled = label_snapshots(snapshots, flights, 300)
    train, valid = split_by_day(labelled, 21)
    classifier, calibrator, q50, q90, categories = fit_models(settings, train, valid)
    artifacts = write_artifacts(
        root / "artifacts",
        classifier=classifier,
        calibrator=calibrator,
        q50=q50,
        q90=q90,
        schema=schema_document(categories, schema_hash(categories)),
        metrics={},
        reference=valid.head(10),
        model_card="test",
    )
    mlflow.pyfunc.save_model(root / "model", python_model=CascadeModel(), artifacts=artifacts)
    return root


def features(rows: int = 20) -> pd.DataFrame:
    snapshots, _ = synthetic_rows(flights=rows, seed=3)
    return snapshots[list(FEATURE_NAMES)].reset_index(drop=True)


def test_bundle_loads_and_outputs_are_in_range(bundle_dir: Path) -> None:
    model = mlflow.pyfunc.load_model(str(bundle_dir / "model"))
    output = model.predict(features())
    assert list(output.columns) == ["p_del15", "delay_q50_min", "delay_q90_min"]
    assert output["p_del15"].between(0, 1).all()
    assert (output["delay_q50_min"] >= 0).all()
    assert (output["delay_q90_min"] >= output["delay_q50_min"]).all()


def test_more_propagated_delay_never_lowers_the_probability(bundle_dir: Path) -> None:
    parts = load_parts({p.name: str(p) for p in (bundle_dir / "artifacts").iterdir()})
    base = features(30)
    previous = None
    for propagated in np.linspace(0, 120, 25):
        current = predict_frame(parts, base.assign(prop_delay_est_min=propagated))[
            "p_del15"
        ].to_numpy()
        if previous is not None:
            assert (current >= previous - 1e-12).all()
        previous = current


def test_bundle_refuses_another_schema_version_and_missing_columns(bundle_dir: Path) -> None:
    model = mlflow.pyfunc.load_model(str(bundle_dir / "model"))
    with pytest.raises(SchemaMismatchError, match="fs_v1"):
        model.unwrap_python_model().predict(
            None, features(), params={"feature_schema_version": "fs_v0"}
        )
    with pytest.raises(SchemaMismatchError, match="missing"):
        model.unwrap_python_model().predict(None, features().drop(columns=["o_vis_sm"]))


def test_bundle_scores_rows_with_unknown_and_missing_codes(bundle_dir: Path) -> None:
    model = mlflow.pyfunc.load_model(str(bundle_dir / "model"))
    rows = features(2)
    rows.loc[0, "origin"] = "NEW"
    rows.loc[1, "dest"] = None
    assert model.predict(rows)["p_del15"].notna().all()


def test_schema_document_records_version_names_and_hash(bundle_dir: Path) -> None:
    document = json.loads((bundle_dir / "artifacts" / "feature_schema.json").read_text())
    assert document["version"] == "fs_v1"
    assert document["features"] == list(FEATURE_NAMES)
    assert document["schema_hash"] == schema_hash(document["categories"])


def test_train_skeleton_registers_the_champion_with_its_tags(
    tmp_path: Path, local_mlflow: str
) -> None:
    settings = project(tmp_path, local_mlflow)
    result = train_skeleton(settings, "2026-07")
    assert result.model_version == "1"
    assert result.rows_train > 0 and result.rows_valid > 0
    assert np.isfinite(result.metrics["valid_pr_auc_h120"])
    client = MlflowClient(tracking_uri=settings.mlflow.tracking_uri)
    version = client.get_model_version_by_alias(settings.registry.model_name, "champion")
    assert str(version.version) == "1"  # the sqlite store returns an int, the REST API a str
    assert version.tags["skeleton"] == "true"
    assert json.loads(version.tags["gate_decision"])["gate"].startswith("relaxed")
    run = client.get_run(result.run_id)
    assert run.data.tags["feature_schema_version"] == "fs_v1"
    assert run.data.tags["config_hash"] == settings.config_hash()
    assert "valid_pr_auc_h120" in run.data.metrics
    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    loaded = mlflow.pyfunc.load_model(f"models:/{settings.registry.model_name}@champion")
    assert len(loaded.predict(features(3))) == 15


def test_git_state_outside_a_checkout_is_unknown(tmp_path: Path) -> None:
    assert git_state(tmp_path) == ("unknown", "unknown")


def test_service_scores_with_the_registered_champion(tmp_path: Path, local_mlflow: str) -> None:
    from cascade.serving.model_manager import ModelManager
    from cascade.serving.schemas import ScoreRequest
    from cascade.serving.service import score_batch

    settings = project(tmp_path, local_mlflow)
    train_skeleton(settings, "2026-07")
    models = ModelManager.from_settings(settings)
    assert models.refresh() is True
    champion = models.get("champion")
    assert champion.version == "1"
    rows = features(2).astype(object).where(features(2).notna(), None)
    requests = [
        ScoreRequest(
            request_id=str(index),
            flight_id=str(index),
            feature_schema_version="fs_v1",
            features=row.to_dict(),
            horizon_min=120,
        )
        for index, row in rows.iterrows()
    ]
    responses = score_batch(champion, requests)
    assert [r.model_version for r in responses] == ["1"] * len(requests)
    assert all(0 <= r.p_del15 <= 1 for r in responses)
