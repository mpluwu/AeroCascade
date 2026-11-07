"""The evaluation harness and the baselines (chapter 05 sections 2 and 5)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from cascade.common.config import Settings, load_settings
from cascade.features.schema import CATEGORICAL_FEATURES, FEATURE_NAMES
from cascade.reporting.data_report import Anomaly
from cascade.training.baselines import fit_baselines
from cascade.training.dataset import dataset_path
from cascade.training.evaluate import (
    Scored,
    at_threshold,
    best_f1_threshold,
    controller_metrics,
    daily_top,
    evaluate,
    evaluate_baselines,
    fit_baselines_from_dataset,
    load_eval_splits,
    score_baselines,
    slice_labels,
    write_report,
)

START = datetime(2026, 1, 5, tzinfo=UTC)
HORIZONS = (240, 180, 120, 60, 30)


def frame_of(flights: int, days: int, seed: int) -> pd.DataFrame:
    """Synthetic split: every flight at every horizon, a label driven by ``prop_delay_est_min``."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(days):
        for number in range(flights):
            dep = START + timedelta(days=day, hours=6 + number % 14, minutes=number)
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


@pytest.fixture
def settings() -> Settings:
    return load_settings()


@pytest.fixture(scope="module")
def splits() -> dict[str, pd.DataFrame]:
    return {"valid": frame_of(60, 4, seed=1), "test": frame_of(60, 4, seed=2)}


def test_at_threshold_counts_and_zero_precision() -> None:
    y = np.array([1, 1, 0, 0])
    result = at_threshold(y, np.array([0.9, 0.2, 0.8, 0.1]), 0.5)
    assert result == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert at_threshold(y, np.array([0.1, 0.1, 0.9, 0.9]), 0.5)["f1"] == 0.0
    assert math.isnan(at_threshold(y, np.zeros(4), 0.5)["precision"])


def test_best_f1_threshold_separates_clean_classes() -> None:
    y = np.array([0, 0, 0, 1, 1])
    assert best_f1_threshold(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8])) == pytest.approx(0.7)


def test_daily_top_takes_the_ceiling_per_day_and_horizon_with_stable_ties() -> None:
    frame = pd.DataFrame(
        {
            "sched_dep_utc": [START] * 11 + [START + timedelta(days=1)] * 3,
            "horizon_min": [120.0] * 14,
            "flight_id": [f"F{i:02d}" for i in range(14)],
        }
    )
    score = np.array([0.5] * 11 + [0.1, 0.9, 0.2])
    flags = daily_top(frame, score, 0.10)
    assert flags[:11].sum() == 2  # ceil(1.1); equal scores, so the two lowest flight ids
    assert list(np.flatnonzero(flags[:11])) == [0, 1]
    assert list(flags[11:]) == [False, True, False]


def test_notice_time_is_the_earliest_horizon_a_delayed_flight_was_listed() -> None:
    frame = pd.DataFrame(
        {
            "flight_id": ["A", "A", "B", "B"] + [f"N{i}" for i in range(18)],
            "sched_dep_utc": [START] * 22,
            "horizon_min": [240.0, 120.0, 240.0, 120.0] + [240.0] * 9 + [120.0] * 9,
            "y_del15": [1, 1, 1, 1] + [0] * 18,
            "y_dep_delay_min": [60.0, 60.0, 20.0, 20.0] + [0.0] * 18,
        }
    )
    # 11 rows per horizon -> 2 listed. A is listed at 240 and 120, B only at 120.
    score = np.array([0.9, 0.9, 0.1, 0.8] + [0.5] * 9 + [0.0] * 9)
    metrics, table = controller_metrics(frame, score, 0.10, primary_horizon=120)
    assert metrics["top_share_recall_h240"] == 0.5
    assert metrics["top_share_recall_h120"] == 1.0
    assert metrics["delay_minutes_caught_h240"] == pytest.approx(60 / 80)
    assert table.set_index("first_alert_horizon_min")["delayed_flights"].to_dict() == {
        "240": 1,
        "120": 1,
        "never": 0,
    }


def test_slices_cover_every_family_and_respect_airport_specific_anomalies() -> None:
    frame = pd.DataFrame(
        {
            "o_fltcat": [0.0, 3.0, np.nan],
            "leg_index_of_day": [1.0, 6.0, np.nan],
            "sched_dep_hour_local": [5.0, 12.0, 23.0],
            "sched_dep_utc": [START, START, START + timedelta(days=3)],
            "origin_is_hub": [1.0, 0.0, 1.0],
            "origin": ["EWR", "SFO", "EWR"],
            "dest": ["SFO", "DEN", "SFO"],
        }
    )
    anomaly = Anomaly("closure", "2026-01-05", "2026-01-06", "confirmed", ("EWR",))
    labels = slice_labels(frame, [anomaly])
    assert list(labels["origin_fltcat"]) == ["VFR", "LIFR", "unknown"]
    assert list(labels["leg_of_day"]) == ["1", "4+", "unknown"]
    assert list(labels["time_band"]) == ["00-06", "12-18", "18-24"]
    assert list(labels["anomaly"]) == ["anomaly", "normal", "normal"]
    assert list(labels["hub"]) == ["hub", "non-hub", "hub"]


def scorers_for(splits: dict[str, pd.DataFrame]) -> list[Scored]:
    def noisy(frame: pd.DataFrame, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        signal = frame["prop_delay_est_min"].to_numpy() / 100
        return np.clip(signal + rng.normal(0, 0.1, len(frame)), 0, 1)

    return [
        Scored("P", "probability", {s: noisy(f, 3) for s, f in splits.items()}),
        Scored(
            "R",
            "ranking",
            {s: f["prop_delay_est_min"].to_numpy() for s, f in splits.items()},
            rule_threshold=15.0,
        ),
    ]


def test_threshold_is_fitted_on_valid_and_frozen_for_test(
    splits: dict[str, pd.DataFrame], settings: Settings
) -> None:
    scorers = scorers_for(splits)
    first = evaluate(splits, scorers, settings)
    flipped = dict(splits, test=splits["test"].assign(y_del15=1 - splits["test"]["y_del15"]))
    second = evaluate(flipped, scorers, settings)
    assert first.thresholds == second.thresholds
    assert first.thresholds["R"] == 15.0
    valid = splits["valid"]
    assert first.thresholds["P"] == best_f1_threshold(
        valid["y_del15"].to_numpy(), scorers[0].scores["valid"]
    )


def test_ranking_scores_get_ranking_metrics_only(
    splits: dict[str, pd.DataFrame], settings: Settings
) -> None:
    evaluation = evaluate(splits, scorers_for(splits), settings)
    ranking = evaluation.metrics["R"]
    for metric in ("brier", "ece", "log_loss", "mean_p"):
        assert math.isnan(ranking[f"test_{metric}_h120"])
    test = splits["test"]
    mask = test["horizon_min"] == 120
    expected = average_precision_score(
        test.loc[mask, "y_del15"], test.loc[mask, "prop_delay_est_min"]
    )
    assert ranking["test_pr_auc_h120"] == pytest.approx(expected)
    assert not math.isnan(evaluation.metrics["P"]["test_ece_h120"])


def test_metric_names_follow_the_mlflow_convention(
    splits: dict[str, pd.DataFrame], settings: Settings
) -> None:
    named = evaluate(splits, scorers_for(splits), settings).metrics["P"]
    for split in ("valid", "test"):
        assert f"{split}_pr_auc_all" in named
        for horizon in HORIZONS:
            assert f"{split}_pr_auc_h{horizon}" in named
            assert f"{split}_top_share_recall_h{horizon}" in named
    assert "test_delay_minutes_caught_h240" in named
    assert "test_delay_minutes_caught_h60" not in named


def test_report_files_and_tables_only_summary(
    tmp_path: Path, splits: dict[str, pd.DataFrame], settings: Settings
) -> None:
    scorers = scorers_for(splits)
    evaluation = evaluate(splits, scorers, settings)
    written = write_report(evaluation, scorers, splits, tmp_path, settings)
    names = {path.name for path in written}
    assert names >= {
        "metrics.json",
        "horizons.csv",
        "controller.csv",
        "notice_time.csv",
        "slices.csv",
        "errors.csv",
        "pr_curves.png",
        "reliability.png",
        "pr_auc_by_horizon.png",
        "slices.png",
        "summary.md",
    }
    loaded = json.loads((tmp_path / "metrics.json").read_text())
    assert loaded["R"]["test_brier_h120"] is None
    summary = (tmp_path / "summary.md").read_text().splitlines()
    assert all(line == "" or line[0] in "#|" for line in summary)
    errors = pd.read_csv(tmp_path / "errors.csv")
    assert set(errors["error"]) == {"false_negative", "false_positive"}
    assert (errors.groupby(["model", "error"]).size() <= 20).all()


def test_baselines_follow_their_definitions(settings: Settings) -> None:
    train = frame_of(80, 5, seed=4)
    train.loc[train.index[:50], "origin_hour_del15_rate_12m"] = np.nan
    baselines = {b.name: b for b in fit_baselines(train, settings)}
    prior = train["y_del15"].mean()
    hourly = train.groupby("sched_dep_hour_local")["y_del15"].mean()
    rows = train.head(200)
    assert np.allclose(baselines["B0"].score(rows), rows["sched_dep_hour_local"].map(hourly))
    b1 = baselines["B1"].score(train.head(60))
    assert np.allclose(b1[:50], prior)
    assert baselines["B2"].kind == "ranking"
    assert baselines["B2"].rule_threshold == settings.prediction.delay_threshold_min
    assert baselines["B0"].rule_threshold is None
    p = baselines["B3"].score(rows)
    assert ((p > 0) & (p < 1)).all()
    again = {b.name: b for b in fit_baselines(train, settings)}
    assert np.array_equal(p, again["B3"].score(rows))


def test_b3_scores_in_chunks_without_changing_a_score(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = frame_of(80, 5, seed=4)
    b3 = next(b for b in fit_baselines(train, settings) if b.name == "B3")
    whole = b3.score(train)
    monkeypatch.setattr("cascade.training.baselines.SCORE_CHUNK", 7)
    assert np.allclose(b3.score(train), whole, rtol=0, atol=1e-12)
    assert len(b3.score(train.head(0))) == 0


def test_b3_learns_the_planted_signal(settings: Settings) -> None:
    train = frame_of(80, 5, seed=5)
    test = frame_of(80, 2, seed=6)
    b3 = next(b for b in fit_baselines(train, settings) if b.name == "B3")
    auc = average_precision_score(test["y_del15"], b3.score(test))
    assert auc > test["y_del15"].mean() + 0.2


def test_evaluate_baselines_end_to_end_without_mlflow(settings: Settings) -> None:
    for split, frame in {
        "train": frame_of(60, 5, seed=7),
        "valid": frame_of(60, 3, seed=8),
        "test": frame_of(60, 3, seed=9),
    }.items():
        path = dataset_path(settings.data_path, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    directory = evaluate_baselines(settings, "unit", mlflow_logging=False)
    assert directory == settings.reports_path / "eval" / "unit"
    metrics = json.loads((directory / "metrics.json").read_text())
    assert set(metrics) == {"B0", "B1", "B2", "B3"}
    first = (directory / "metrics.json").read_text()
    evaluate_baselines(settings, "unit", mlflow_logging=False)
    assert (directory / "metrics.json").read_text() == first


def test_the_arrow_path_fits_the_same_baselines_as_a_whole_frame(settings: Settings) -> None:
    train = frame_of(60, 5, seed=10)
    path = dataset_path(settings.data_path, "train")
    path.parent.mkdir(parents=True, exist_ok=True)
    train.to_parquet(path, index=False)
    for split, seed in (("valid", 11), ("test", 12)):
        frame_of(60, 2, seed=seed).to_parquet(dataset_path(settings.data_path, split), index=False)
    small = settings.model_copy(
        update={"training": settings.training.model_copy(update={"baseline_max_rows": 500})}
    )
    splits = load_eval_splits(small)
    assert splits["test"]["origin"].dtype == "category"
    scored = {s.name: s for s in score_baselines(fit_baselines_from_dataset(small), splits)}
    whole = {b.name: b for b in fit_baselines(train, small)}
    for name in ("B0", "B1", "B2", "B3"):
        assert np.allclose(scored[name].scores["test"], whole[name].score(splits["test"]))
