"""Training data rules: exclusions, sampling, splits, column guard and the model frame (05 §1)."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from cascade.features.schema import FEATURE_NAMES
from cascade.training.dataset import (
    LeakageError,
    assert_disjoint,
    check_feature_columns,
    fit_categories,
    label_snapshots,
    model_frame,
    sample_horizons,
    split_by_dates,
    split_by_day,
)
from cascade.training.metrics import (
    expected_calibration_error,
    metrics_by_horizon,
    probability_metrics,
)

DEP = datetime(2026, 7, 15, 12, tzinfo=UTC)


def snapshot(flight_id: str, minutes_before: int, trigger: str | None = None) -> dict[str, object]:
    return {
        "flight_id": flight_id,
        "snapshot_time": pd.Timestamp(DEP - timedelta(minutes=minutes_before)),
        "trigger": trigger or f"time:h{minutes_before}",
        "sched_dep_utc": pd.Timestamp(DEP),
        "horizon_min": float(minutes_before),
    }


def flight(flight_id: str, **overrides: object) -> dict[str, object]:
    base = {
        "flight_id": flight_id,
        "del15": True,
        "dep_delay_minutes": 400.0,
        "cancelled": False,
        "diverted": False,
        "act_out_utc": pd.Timestamp(DEP + timedelta(minutes=400)),
    }
    return {**base, **overrides}


def test_labels_and_exclusions() -> None:
    snapshots = pd.DataFrame(
        [
            snapshot("OK", 120),
            snapshot("OK", 120, trigger="event:inbound_out"),
            snapshot("CNX", 120),
            snapshot("DIV", 120),
            snapshot("EARLY", 60),
            snapshot("EARLY", 30),
        ]
    )
    flights = pd.DataFrame(
        [
            flight("OK"),
            flight("CNX", cancelled=True, del15=None, act_out_utc=pd.NaT),
            flight("DIV", diverted=True),
            # Left 45 minutes early: the 30-minute snapshot came after its own departure.
            flight(
                "EARLY",
                del15=False,
                dep_delay_minutes=0.0,
                act_out_utc=pd.Timestamp(DEP - timedelta(minutes=45)),
            ),
        ]
    )
    labelled = label_snapshots(snapshots, flights, delay_clip_min=300)
    assert sorted(zip(labelled["flight_id"], labelled["trigger"], strict=True)) == [
        ("EARLY", "time:h60"),
        ("OK", "time:h120"),
    ]
    ok = labelled[labelled["flight_id"] == "OK"].iloc[0]
    assert ok["y_del15"] == 1
    assert ok["y_dep_delay_min"] == 300  # clipped
    assert not {"del15", "dep_delay_minutes", "act_out_utc", "cancelled"} & set(labelled.columns)


def test_horizon_sampling_keeps_the_primary_horizon_and_is_seeded() -> None:
    frame = pd.DataFrame({"horizon_min": [120.0] * 1000 + [60.0] * 1000})
    sampling = {"120": 1.0, "default": 0.35}
    first = sample_horizons(frame, sampling, seed=42)
    assert (first["horizon_min"] == 120).sum() == 1000
    assert 0.30 < (first["horizon_min"] == 60).sum() / 1000 < 0.40
    pd.testing.assert_frame_equal(first, sample_horizons(frame, sampling, seed=42))


def test_split_by_day_and_by_dates_keep_flights_whole() -> None:
    days = pd.to_datetime(["2026-07-21 23:00", "2026-07-22 01:00"], utc=True)
    frame = pd.DataFrame({"flight_id": ["A", "B"], "sched_dep_utc": days})
    train, valid = split_by_day(frame, 21)
    assert list(train["flight_id"]) == ["A"]
    assert list(valid["flight_id"]) == ["B"]
    parts = split_by_dates(
        frame,
        {
            "train": (datetime(2026, 7, 1).date(), datetime(2026, 7, 21).date()),
            "rest": (datetime(2026, 7, 22).date(), None),
        },
    )
    assert list(parts["rest"]["flight_id"]) == ["B"]


def test_split_guard_refuses_a_flight_in_two_splits() -> None:
    with pytest.raises(LeakageError, match="two splits"):
        assert_disjoint(pd.DataFrame({"flight_id": ["A"]}), pd.DataFrame({"flight_id": ["A", "B"]}))


@pytest.mark.parametrize(
    "column", ["DepDelay", "y_del15", "act_out_utc", "ArrDelay", "DivArrDelay", "max_source_time"]
)
def test_column_guard_refuses_leakage(column: str) -> None:
    with pytest.raises(LeakageError):
        check_feature_columns([*FEATURE_NAMES, column])


def test_model_frame_fixes_order_types_and_unknown_codes() -> None:
    rows = pd.DataFrame([dict.fromkeys(FEATURE_NAMES, 1.0)] * 2)
    rows["origin"] = ["SFO", "ZZZ"]
    rows["dest"] = ["ORD", None]
    rows["carrier"] = "UA"
    categories = fit_categories(rows.iloc[:1])
    matrix = model_frame(rows, categories)
    assert tuple(matrix.columns) == FEATURE_NAMES
    assert matrix["horizon_min"].dtype == np.float32
    assert list(matrix["origin"].cat.categories) == ["SFO"]
    assert pd.isna(matrix["origin"].iloc[1])  # an unseen airport is unknown, not a new category
    assert pd.isna(matrix["dest"].iloc[1])


def test_ece_of_perfect_and_of_overconfident_scores() -> None:
    y = np.array([0, 1] * 50, dtype=float)
    assert expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert expected_calibration_error(y, np.full(100, 0.9)) == pytest.approx(0.4)


def test_one_class_gives_nan_ranking_metrics_not_an_error() -> None:
    metrics = probability_metrics([0, 0, 0], [0.1, 0.2, 0.3])
    assert np.isnan(metrics["pr_auc"])
    assert metrics["base_rate"] == 0.0


def test_metric_names_follow_the_convention() -> None:
    frame = pd.DataFrame(
        {
            "horizon_min": [120.0, 120.0, 60.0, 60.0],
            "y_del15": [0, 1, 0, 1],
            "p": [0.2, 0.8, 0.3, 0.7],
        }
    )
    names = metrics_by_horizon("valid", frame, "p")
    assert names["valid_pr_auc_h120"] == 1.0
    assert "valid_pr_auc_all" in names
    assert "valid_ece_h60" in names
