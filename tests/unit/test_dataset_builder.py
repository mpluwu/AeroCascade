"""Dataset builder (05 §1): date splits, sampling on train only, guards on the written result."""

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cascade.common.config import Settings, load_settings
from cascade.features.backfill import SNAPSHOT_COLUMNS, snapshots_path, typed_frame
from cascade.features.schema import FEATURE_NAMES
from cascade.normalize.flights import processed_path
from cascade.training.dataset import LeakageError, build_datasets, dataset_path, month_seed

REPO_ROOT = Path(__file__).resolve().parents[2]


def write_month(settings: Settings, flights: int = 300) -> None:
    rng = np.random.default_rng(1)
    start = datetime(2026, 7, 1, 6, tzinfo=UTC)
    snapshots, labels = [], []
    for index in range(flights):
        departure = start + timedelta(minutes=int(rng.integers(0, 29 * 24 * 60)))
        flight_id = f"2026-07-{departure.day:02d}_UA_{index}_SFO_ORD_0900"
        for horizon in (240, 180, 120, 60, 30):
            row: dict[str, Any] = dict.fromkeys(SNAPSHOT_COLUMNS)
            row.update(dict.fromkeys(FEATURE_NAMES, 1.0))
            row.update(
                flight_id=flight_id,
                snapshot_time=departure - timedelta(minutes=horizon),
                trigger=f"time:h{horizon}",
                sched_dep_utc=departure,
                max_source_time=departure - timedelta(minutes=horizon + 5),
                feature_schema_version="fs_v1",
                horizon_min=float(horizon),
                origin="SFO",
                dest="ORD",
                carrier="UA",
            )
            snapshots.append(row)
        snapshots.append({**row, "trigger": "event:inbound_out"})  # event triggers never train
        late = bool(rng.random() < 0.25)
        labels.append(
            {
                "flight_id": flight_id,
                "del15": late,
                "dep_delay_minutes": 30.0 if late else 0.0,
                "cancelled": False,
                "diverted": False,
                "act_out_utc": departure + timedelta(minutes=1),
            }
        )
    path = snapshots_path(settings.data_path, "2026-07")
    path.parent.mkdir(parents=True)
    typed_frame(pd.DataFrame(snapshots)).to_parquet(path)
    flights_path = processed_path(settings.data_path, "2026-07")
    flights_path.parent.mkdir(parents=True)
    pd.DataFrame(labels).to_parquet(flights_path)


SPLITS = {
    "train": ["2026-07-01", "2026-07-15"],
    "valid": ["2026-07-16", "2026-07-22"],
    "test": ["2026-07-23", "2026-07-31"],
    "replay": ["2026-08-01", None],
}


def project(tmp_path: Path, splits: dict[str, Any] | None = None, **training: Any) -> Settings:
    settings = load_settings(
        project={"data_dir": str(tmp_path / "data")},
        scope={"data_end": "2026-07"},
        splits=splits or SPLITS,
        training={"horizon_sampling": {"120": 1.0, "default": 0.35}, **training},
    )
    write_month(settings)
    return settings


def test_splits_by_date_with_sampling_on_train_only(tmp_path: Path) -> None:
    settings = project(tmp_path)
    manifest = build_datasets(settings)
    splits = {
        name: pd.read_parquet(dataset_path(settings.data_path, name))
        for name in ("train", "valid", "test")
    }
    assert set(splits["train"]["trigger"]) == {
        "time:h240",
        "time:h180",
        "time:h120",
        "time:h60",
        "time:h30",
    }
    for name in ("valid", "test"):
        per_horizon = splits[name]["horizon_min"].value_counts()
        assert per_horizon.nunique() == 1, f"{name} must keep every horizon of every flight"
    train = splits["train"]["horizon_min"].value_counts()
    assert train[120.0] > 2 * train[60.0]  # h120 kept whole, the others thinned to about 35%
    days = {name: frame["sched_dep_utc"].dt.date for name, frame in splits.items()}
    assert days["train"].max() <= date(2026, 7, 15) < days["valid"].min()
    assert days["valid"].max() <= date(2026, 7, 22) < days["test"].min()
    assert manifest["splits"]["valid"]["rows"] == len(splits["valid"])
    stored = json.loads((settings.data_path / "training" / "manifest.json").read_text())
    assert stored == manifest


def test_features_are_float32_and_labels_present(tmp_path: Path) -> None:
    settings = project(tmp_path)
    build_datasets(settings)
    train = pd.read_parquet(dataset_path(settings.data_path, "train"))
    assert train["horizon_min"].dtype == np.float32
    assert set(train["y_del15"].unique()) <= {0, 1}
    assert "del15" not in train.columns and "act_out_utc" not in train.columns


def test_the_build_is_deterministic(tmp_path: Path) -> None:
    settings = project(tmp_path)
    first = build_datasets(settings)
    second = build_datasets(settings)
    assert {s: v["content_hash"] for s, v in first["splits"].items()} == {
        s: v["content_hash"] for s, v in second["splits"].items()
    }


def test_max_rows_caps_the_training_split(tmp_path: Path) -> None:
    settings = project(tmp_path, max_rows=100)
    manifest = build_datasets(settings)
    assert manifest["splits"]["train"]["rows"] == 100


def test_month_seed_depends_on_the_month_only() -> None:
    assert month_seed(42, "2026-07") == [42, 2026, 7]
    assert month_seed(42, "2026-07") != month_seed(42, "2026-08")


def test_overlapping_splits_fail_and_leave_no_split_on_disk(tmp_path: Path) -> None:
    settings = project(tmp_path, splits={**SPLITS, "valid": ["2026-07-10", "2026-07-22"]})
    with pytest.raises(LeakageError):
        build_datasets(settings)
    for name in ("train", "valid", "test"):
        assert not dataset_path(settings.data_path, name).exists()
    assert not (settings.data_path / "training" / "manifest.json").exists()
