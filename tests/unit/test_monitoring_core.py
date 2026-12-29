"""Windows, reservoir sampling, performance, data quality and PSI of the monitor (T5.2)."""

from __future__ import annotations

import itertools
import json
import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cascade.monitoring import catalog
from cascade.monitoring.drift import psi
from cascade.monitoring.performance import (
    label_counts,
    labelled,
    recall_in_top,
    window_performance,
)
from cascade.monitoring.quality import dead_letter_values, letter_info
from cascade.monitoring.sampling import Reservoir, reservoir_sample, stable_seed
from cascade.monitoring.windows import (
    Window,
    is_complete,
    label_share,
    window_start,
    windows_between,
)
from cascade.training.metrics import probability_metrics

T0 = datetime(2026, 7, 15, tzinfo=UTC)


def at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


# --- Windows ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("moment", "hours", "offset", "expected"),
    [
        (at(13.5), 6, 0, at(12)),
        (at(12), 6, 0, at(12)),
        (at(5.99), 6, 0, at(0)),
        (at(13.5), 24, 8, at(8)),
        (at(7.5), 24, 8, at(-16)),  # before 08:00 belongs to the window that began yesterday
        (at(8), 24, 8, at(8)),
        (at(1), 6, 8, at(-4)),  # offset 8 with 6-hour windows means 02, 08, 14, 20
    ],
)
def test_window_start(moment: datetime, hours: int, offset: int, expected: datetime) -> None:
    assert window_start(moment, hours, offset) == expected


def test_window_hours_must_divide_a_day_and_times_must_be_aware() -> None:
    with pytest.raises(ValueError, match="divide 24"):
        window_start(at(1), 5)
    with pytest.raises(ValueError, match="timezone-aware"):
        window_start(datetime(2026, 7, 15), 6)
    with pytest.raises(ValueError, match="empty window"):
        Window(at(1), at(1))


def test_windows_between_cover_the_span_once_and_in_order() -> None:
    windows = list(windows_between(at(13), at(31), 6))
    assert [w.start for w in windows] == [at(12), at(18), at(24), at(30)]
    assert all(b.start == a.end for a, b in itertools.pairwise(windows))
    assert list(windows_between(at(5), at(5), 6)) == []


@given(st.integers(min_value=0, max_value=10_000), st.sampled_from([1, 2, 3, 4, 6, 8, 12, 24]))
def test_every_instant_lies_in_its_window(minutes: int, hours: int) -> None:
    moment = T0 + timedelta(minutes=minutes)
    start = window_start(moment, hours, 3)
    assert start <= moment < start + timedelta(hours=hours)


def test_completeness_needs_both_the_clock_and_the_labels() -> None:
    window = Window(at(6), at(12))
    common = {"scoring_window_min": 240, "label_completeness": 0.95}
    assert not is_complete(window, at(15.9), flights=100, labelled=100, **common)
    assert is_complete(window, at(16), flights=100, labelled=95, **common)
    assert not is_complete(window, at(30), flights=100, labelled=94, **common)
    assert label_share(0, 0) == 1.0
    with pytest.raises(ValueError):
        label_share(3, 4)


def test_window_key_is_stable_utc_text() -> None:
    # The project's one canonical form (cascade.common.timeutils.to_iso_utc), as in every id.
    assert Window(at(6), at(12)).key == "2026-07-15T06:00:00.000000Z"


# --- Reservoir sampling -------------------------------------------------------------------------


def test_reservoir_keeps_everything_below_k_and_k_above() -> None:
    assert reservoir_sample(range(5), 10, seed=1) == [0, 1, 2, 3, 4]
    sample = reservoir_sample(range(1000), 50, seed=1)
    assert len(sample) == 50 and len(set(sample)) == 50


def test_reservoir_is_deterministic_per_seed_and_differs_across_seeds() -> None:
    assert reservoir_sample(range(1000), 20, seed=7) == reservoir_sample(range(1000), 20, seed=7)
    assert reservoir_sample(range(1000), 20, seed=7) != reservoir_sample(range(1000), 20, seed=8)


def test_reservoir_is_uniform() -> None:
    # Each of 100 items should land in a 10-item sample about 10% of the time.
    counts = np.zeros(100)
    for seed in range(2000):
        for item in reservoir_sample(range(100), 10, seed):
            counts[item] += 1
    assert np.allclose(counts / 2000, 0.10, atol=0.025)


def test_reservoir_rejects_an_empty_size_and_seeds_are_stable() -> None:
    with pytest.raises(ValueError):
        Reservoir(0, 1)
    assert stable_seed(42, "sim-1", "2026-07-15T06:00:00Z") == stable_seed(
        42, "sim-1", "2026-07-15T06:00:00Z"
    )
    assert stable_seed(42, "sim-1", "a") != stable_seed(42, "sim-2", "a")


# --- Performance --------------------------------------------------------------------------------


def window_frame(n_flights: int = 200, seed: int = 3) -> pd.DataFrame:
    """Champion and challenger rows for ``n_flights`` flights at two horizons, with labels."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_flights):
        delay = float(rng.choice([0, 5, 20, 60], p=[0.5, 0.25, 0.15, 0.10]))
        out = at(10 + (i % 50) / 10)
        for trigger, horizon in (("time:h120", 120), ("time:h60", 60), ("event:inbound_out", 37)):
            for alias, version, noise in (("champion", "4", 0.2), ("challenger", "5", 0.4)):
                truth = 1.0 if delay >= 15 else 0.0
                rows.append(
                    {
                        "flight_id": f"F{i}",
                        "snapshot_time": out - timedelta(minutes=horizon),
                        "horizon_min": horizon,
                        "trigger": trigger,
                        "model_alias": alias,
                        "model_version": version,
                        "is_shadow": alias == "challenger",
                        "p_del15": float(np.clip(truth * 0.5 + rng.random() * noise, 0, 1)),
                        "delay_q90_min": 30.0,
                        "origin": "SFO" if i % 3 == 0 else "BOI",
                        "o_fltcat": float(i % 4) if i % 7 else np.nan,
                        "del15": truth == 1.0,  # object column below, so it can hold None
                        "cancelled": False,
                        "diverted": False,
                        "act_out_utc": out,
                        "dep_delay_minutes": delay,
                    }
                )
    frame = pd.DataFrame(rows)
    frame["del15"] = frame["del15"].astype(object)
    return frame


def values_of(values: list, metric: str, slice_: str = "all", alias: str = "champion") -> float:
    found = [
        v.value
        for v in values
        if v.metric == metric and v.slice == slice_ and v.model_alias == alias
    ]
    assert len(found) == 1, (metric, slice_, alias, found)
    return float(found[0])


def performance(frame: pd.DataFrame) -> list:
    return window_performance(
        frame, hubs=["SFO"], primary_horizon_min=120, delay_clip_min=300, top_share=0.10
    )


def test_labels_follow_the_training_rules() -> None:
    frame = window_frame(20)
    frame.loc[frame["flight_id"] == "F1", "cancelled"] = True
    frame.loc[frame["flight_id"] == "F2", "del15"] = None
    late = frame["flight_id"] == "F3"
    frame.loc[late, "act_out_utc"] = frame.loc[late, "snapshot_time"]  # left at the snapshot
    kept = labelled(frame, 300)
    assert not set(kept["flight_id"]) & {"F1", "F2", "F3"}
    assert set(kept["y_del15"]) <= {0, 1}


def test_performance_matches_the_training_metrics_per_alias() -> None:
    frame = window_frame()
    values = performance(frame)
    rows = labelled(frame, 300)
    for alias in ("champion", "challenger"):
        group = rows.loc[rows["model_alias"] == alias]
        expected = probability_metrics(group["y_del15"], group["p_del15"])
        assert values_of(values, catalog.PR_AUC, alias=alias) == pytest.approx(expected["pr_auc"])
        assert values_of(values, catalog.BRIER, alias=alias) == pytest.approx(expected["brier"])
        assert values_of(values, catalog.ECE, alias=alias) == pytest.approx(expected["ece"])
        assert values_of(values, catalog.N_LABELED, alias=alias) == len(group)
    h120 = rows.loc[(rows["model_alias"] == "champion") & (rows["trigger"] == "time:h120")]
    assert values_of(values, catalog.PR_AUC_H120) == pytest.approx(
        probability_metrics(h120["y_del15"], h120["p_del15"])["pr_auc"]
    )


def test_slices_partition_the_rows() -> None:
    values = performance(window_frame())
    n = values_of(values, catalog.N_LABELED)
    assert (
        values_of(values, catalog.N_LABELED, "trigger=time")
        + values_of(values, catalog.N_LABELED, "trigger=event")
        == n
    )
    assert (
        values_of(values, catalog.N_LABELED, "hub=hub")
        + values_of(values, catalog.N_LABELED, "hub=non_hub")
        == n
    )
    fltcat = [values_of(values, catalog.N_LABELED, f"o_fltcat={g}") for g in catalog.FLTCAT_GROUPS]
    assert sum(fltcat) == n
    assert all(catalog.is_known_slice(v.slice) for v in values)
    assert {v.metric for v in values} <= set(catalog.PERFORMANCE_METRICS)


def test_an_empty_slice_writes_only_its_count() -> None:
    frame = window_frame()
    frame["o_fltcat"] = 0.0  # every flight VFR, so LIFR is empty
    values = performance(frame)
    lifr = [v for v in values if v.slice == "o_fltcat=LIFR" and v.model_alias == "champion"]
    assert [(v.metric, v.value) for v in lifr] == [(catalog.N_LABELED, 0.0)]
    assert all(math.isfinite(v.value) for v in values)


def test_recall_in_top_and_q90_coverage() -> None:
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.1, 0, 0, 0, 0, 0, 0, 0.2])
    assert recall_in_top(y, p, 0.10) == pytest.approx(1 / 3)
    assert recall_in_top(y, p, 0.30) == pytest.approx(2 / 3)
    assert math.isnan(recall_in_top(np.zeros(4), p[:4], 0.5))
    values = performance(window_frame())
    rows = labelled(window_frame(), 300)
    champion = rows.loc[rows["model_alias"] == "champion"]
    assert values_of(values, catalog.Q90_COVERAGE) == pytest.approx(
        float((champion["y_dep_delay_min"] <= 30).mean())
    )


def test_label_counts_use_flights_not_snapshots_and_skip_cancelled() -> None:
    frame = window_frame(10)
    frame.loc[frame["flight_id"] == "F0", "cancelled"] = True
    frame.loc[frame["flight_id"] == "F1", "del15"] = None
    assert label_counts(frame) == (9, 8)


# --- Data quality and dead letters --------------------------------------------------------------


def test_dead_letters_are_attributed_by_run_and_snapshot_time() -> None:
    request = {
        "sim_run_id": "sim-1",
        "snapshot_time": "2026-07-15T07:00:00Z",
        "features": {},
    }
    letters = [
        letter_info({"error": "HTTP 503", "payload": json.dumps(request)}),
        letter_info({"error": "HTTP 422: feature_schema_version", "payload": json.dumps(request)}),
        letter_info(
            {"error": "1 validation error", "payload": json.dumps({**request, "sim_run_id": "x"})}
        ),
        letter_info({"error": "bad", "payload": "not json"}),
    ]
    assert letters[3] == letter_info({"error": "bad", "payload": "{}"})
    values = {
        v.metric: v.value for v in dead_letter_values(letters, "sim-1", Window(at(6), at(12)))
    }
    assert values == {catalog.DLQ_COUNT: 2.0, catalog.SCHEMA_VIOLATIONS: 1.0}
    outside = dead_letter_values(letters, "sim-1", Window(at(12), at(18)))
    assert {v.metric: v.value for v in outside}[catalog.DLQ_COUNT] == 0.0


# --- PSI ----------------------------------------------------------------------------------------


def test_psi_is_zero_for_the_same_distribution_and_grows_with_a_shift() -> None:
    rng = np.random.default_rng(0)
    reference = rng.beta(2, 8, 50_000)
    assert psi(reference, rng.beta(2, 8, 20_000)) < 0.01
    small = psi(reference, rng.beta(2.4, 8, 20_000))
    large = psi(reference, rng.beta(4, 6, 20_000))
    assert 0 < small < large
    assert large > 0.25  # the classic "major shift" line


def test_psi_handles_ties_nans_and_empty_sides() -> None:
    assert psi(np.zeros(100), np.zeros(10)) == 0.0
    assert math.isnan(psi(np.array([np.nan]), np.array([0.5])))
    assert math.isfinite(psi(np.array([0.1, 0.2, np.nan, 0.3]), np.array([0.9, 0.9])))
