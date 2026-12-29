"""Shared fixtures of the unit tests: synthetic train, valid and test splits.

Every flight has a row at every horizon; the label follows ``prop_delay_est_min`` through a
logistic curve, so a scorer that reads that feature has something real to find.
"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cascade.features.schema import CATEGORICAL_FEATURES, FEATURE_NAMES

START = datetime(2026, 1, 5, tzinfo=UTC)
HORIZONS = (240, 180, 120, 60, 30)


def frame_of(flights: int, days: int, seed: int, start: datetime = START) -> pd.DataFrame:
    """Synthetic split: every flight at every horizon, a label driven by ``prop_delay_est_min``."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(days):
        for number in range(flights):
            dep = start + timedelta(days=day, hours=6 + number % 14, minutes=number)
            rows.append((f"F{day:02d}_{number:03d}", dep))
    base = pd.DataFrame(rows, columns=["flight_id", "sched_dep_utc"])
    count = len(base)
    features = {name: rng.normal(size=count) for name in FEATURE_NAMES}
    features["prop_delay_est_min"] = rng.exponential(20, size=count)
    features["sched_dep_hour_local"] = base["sched_dep_utc"].dt.hour.astype(float).to_numpy()
    features["origin_hour_del15_rate_12m"] = rng.uniform(0.1, 0.4, size=count)
    features["o_fltcat"] = rng.integers(0, 4, size=count).astype(float)
    features["leg_index_of_day"] = rng.integers(1, 7, size=count).astype(float)
    features["origin_is_hub"] = rng.integers(0, 2, size=count).astype(float)
    features["origin"] = rng.choice(["SFO", "EWR", "XYZ"], size=count)
    features["dest"] = rng.choice(["DEN", "ORD", "ABC"], size=count)
    features["carrier"] = np.full(count, "UA")
    for name in CATEGORICAL_FEATURES:
        features[name] = pd.Series(features[name], dtype="object")
    flights_frame = pd.concat([base, pd.DataFrame(features).drop(columns="horizon_min")], axis=1)
    risk = 1 / (1 + np.exp(-(flights_frame["prop_delay_est_min"].to_numpy() - 30) / 8))
    flights_frame["y_del15"] = (rng.uniform(size=count) < risk).astype(np.int8)
    flights_frame["y_dep_delay_min"] = np.where(
        flights_frame["y_del15"] == 1, rng.uniform(15, 120, size=count), rng.uniform(-5, 14, count)
    )
    expanded = []
    for horizon in HORIZONS:
        part = flights_frame.copy()
        part["horizon_min"] = float(horizon)
        part["snapshot_time"] = part["sched_dep_utc"] - timedelta(minutes=horizon)
        part["max_source_time"] = part["snapshot_time"]
        part["trigger"] = "time"
        part["tail_number"] = "N1"
        expanded.append(part)
    return pd.concat(expanded, ignore_index=True)


@pytest.fixture(scope="session")
def make_split() -> Callable[..., pd.DataFrame]:
    """Return ``frame_of``; test modules cannot import each other in importlib mode."""
    return frame_of


@pytest.fixture
def local_mlflow(tmp_path: Path) -> str:
    """Return a sqlite tracking URI whose experiments keep their artifacts in ``tmp_path``.

    Without an explicit artifact location MLflow writes artifacts under ``./mlruns`` of the
    current directory, which is the repository during a test run.
    """
    from mlflow.tracking import MlflowClient

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = MlflowClient(tracking_uri=uri)
    for name in ("cascade-del15", "cascade-baselines"):
        client.create_experiment(name, artifact_location=(tmp_path / "artifacts" / name).as_uri())
    return uri
