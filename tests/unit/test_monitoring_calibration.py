"""Per-model alert calibration: daily windows, the PR-AUC line and drift thresholds (T5.2)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from cascade.common.config import Settings, load_settings
from cascade.monitoring.calibration import (
    Calibration,
    calibrate,
    fit_calibration,
    window_starts,
)
from cascade.monitoring.drift import drift_methods
from cascade.monitoring.windows import window_start

DAY0 = datetime(2026, 1, 1, 8, tzinfo=UTC)


def settings() -> Settings:
    base = load_settings()
    return load_settings(monitoring={**base.monitoring.model_dump(), "calibration_min_rows": 200})


def test_vectorised_window_starts_agree_with_window_start() -> None:
    times = pd.Series(
        [DAY0 + timedelta(minutes=m) for m in range(-600, 3000, 37)], dtype="datetime64[ns, UTC]"
    )
    got = window_starts(times, 24, 8)
    expected = [window_start(t.to_pydatetime(), 24, 8) for t in times]
    assert [g.to_pydatetime() for g in got] == expected


def synthetic(days: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test-like snapshots: each day has its own base rate and an informative score."""
    names = list(load_settings().monitoring.drift_features)
    rows = []
    for day in range(days):
        rate = 0.1 + 0.3 * day / max(days - 1, 1)
        n = 400
        y = (rng.random(n) < rate).astype(int)
        p = np.clip(0.15 + 0.5 * y + rng.normal(0, 0.15, n), 0, 1)
        frame = pd.DataFrame({name: rng.normal(size=n) for name in names})
        frame["o_fltcat"] = rng.integers(0, 4, n).astype(float)
        frame["d_fltcat"] = rng.integers(0, 4, n).astype(float)
        frame["snapshot_time"] = [
            DAY0 + timedelta(days=day, minutes=int(m)) for m in rng.integers(0, 1440, n)
        ]
        frame["y_del15"] = y
        frame["p_del15"] = p
        rows.append(frame)
    reference = pd.DataFrame({name: rng.normal(size=3000) for name in names})
    reference["o_fltcat"] = rng.integers(0, 4, 3000).astype(float)
    reference["d_fltcat"] = rng.integers(0, 4, 3000).astype(float)
    return pd.concat(rows, ignore_index=True), reference


def test_calibration_fits_the_pr_auc_line_and_a_threshold_per_feature() -> None:
    rng = np.random.default_rng(0)
    frame, reference = synthetic(12, rng)
    calibration, days = calibrate(frame, reference, settings(), model_version="4", source="t")
    assert calibration is not None
    assert len(days) == 12 and calibration.windows == 12
    # PR-AUC rises with the base rate when skill is constant, so the slope is positive.
    assert calibration.pr_auc_slope > 0
    fitted = calibration.expected_pr_auc(days["base_rate"].to_numpy())
    assert np.sqrt(np.mean((fitted - days["pr_auc"]) ** 2)) < 0.1
    names = list(load_settings().monitoring.drift_features)
    assert set(calibration.drift_thresholds) == set(names)
    for name in names:
        assert calibration.drift_thresholds[name] == pytest.approx(
            np.quantile(days[f"distance_{name}"], 0.95)
        )
    assert calibration.drift_methods["o_fltcat"] == "jensenshannon"
    assert calibration.drift_methods["o_vis_sm"] == "wasserstein"


def test_calibration_is_deterministic() -> None:
    frame, reference = synthetic(5, np.random.default_rng(1))
    first, days_a = calibrate(frame, reference, settings(), model_version="4", source="t")
    second, days_b = calibrate(frame, reference, settings(), model_version="4", source="t")
    assert first == second
    pd.testing.assert_frame_equal(days_a, days_b)


def test_small_or_one_class_days_are_left_out_and_too_few_days_give_none() -> None:
    frame, reference = synthetic(4, np.random.default_rng(2))
    frame = frame.loc[frame["snapshot_time"] < DAY0 + timedelta(days=2)]
    frame.loc[frame["snapshot_time"] >= DAY0 + timedelta(days=1), "y_del15"] = 0
    calibration, days = calibrate(frame, reference, settings(), model_version="4", source="t")
    assert len(days) == 1  # the one-class day is dropped
    assert calibration is None


def test_fit_on_a_known_line() -> None:
    names = list(load_settings().monitoring.drift_features)
    days = pd.DataFrame(
        {
            "base_rate": [0.1, 0.2, 0.3, 0.4],
            "pr_auc": [0.4, 0.55, 0.7, 0.85],
            **{f"distance_{n}": [0.1, 0.2, 0.3, 0.4] for n in names},
        }
    )
    calibration = fit_calibration(
        days, model_version="4", source="t", settings=settings(), methods={}
    )
    assert calibration is not None
    assert calibration.pr_auc_slope == pytest.approx(1.5)
    assert calibration.pr_auc_intercept == pytest.approx(0.25)
    assert calibration.pr_auc_residual_sd == pytest.approx(0.0, abs=1e-9)
    assert calibration.expected_pr_auc(0.25) == pytest.approx(0.625)


def test_json_round_trip() -> None:
    calibration = Calibration(
        model_version="4",
        source="test split",
        window_hours=24,
        window_offset_hours=8,
        windows=181,
        pr_auc_intercept=0.3,
        pr_auc_slope=1.55,
        pr_auc_residual_sd=0.053,
        drift_quantile=0.95,
        drift_methods={"o_vis_sm": "wasserstein"},
        drift_thresholds={"o_vis_sm": 0.65},
    )
    assert Calibration.from_json(calibration.to_json()) == calibration


def test_drift_methods_follow_the_number_of_distinct_values() -> None:
    frame = pd.DataFrame({"few": [0.0, 1.0, 2.0, 3.0] * 10, "many": np.arange(40.0)})
    assert drift_methods(frame, ["few", "many"]) == {"few": "jensenshannon", "many": "wasserstein"}
