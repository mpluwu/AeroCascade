"""The monitor pass on a fake store: what it writes, when, and that reruns change nothing (T5.2)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cascade.common.config import Settings, load_settings
from cascade.common.timeutils import to_iso_utc
from cascade.features.schema import FEATURE_NAMES
from cascade.monitoring import catalog
from cascade.monitoring.calibration import Calibration
from cascade.monitoring.drift import DriftResult, drift_methods
from cascade.monitoring.job import MonitorDeps, MonitorJob, tally_requests
from cascade.monitoring.performance import MetricValue
from cascade.monitoring.quality import LetterInfo
from cascade.monitoring.reference import ModelReference
from cascade.monitoring.store import DRIFT, FAMILY_MARKER, PERFORMANCE, QUALITY
from cascade.monitoring.windows import Window
from cascade.stream.sim_runs import FINISHED, RUNNING, SimRun

START = datetime(2026, 7, 15, 8, tzinfo=UTC)  # a day window starts at 08:00 UTC
TIME = "trigger=time"


def settings() -> Settings:
    return load_settings()


def features(rng: np.random.Generator, stale: bool = False) -> dict[str, Any]:
    row: dict[str, Any] = {name: float(rng.normal()) for name in FEATURE_NAMES}
    row.update(origin="SFO", dest="ORD", carrier="UA", o_fltcat=float(rng.integers(0, 4)))
    row["o_metar_age_min"] = None if stale else 30.0
    return row


class FakeStore:
    """Holds predictions in memory and records every write like the Postgres store would."""

    def __init__(self, run: SimRun, rows: pd.DataFrame, requests: list[tuple[Any, ...]]) -> None:
        self.run = run
        self.rows = rows
        self.requests = requests
        self.metrics: dict[tuple[datetime, str], list[MetricValue]] = {}
        self.drift: dict[datetime, dict[str, Any]] = {}
        self.alerts: dict[int, dict[str, Any]] = {}
        self.writes = 0

    def runs(self, sim_run_ids: Sequence[str] | None) -> list[SimRun]:
        return [self.run]

    def done_windows(self, sim_run_id: str, family: str) -> set[datetime]:
        marker = FAMILY_MARKER[family]
        return {
            start
            for (start, fam), values in self.metrics.items()
            if fam == family and any(v.metric == marker for v in values)
        }

    def window_rows(self, sim_run_id: str, window: Window) -> pd.DataFrame:
        inside = (self.rows["snapshot_time"] >= window.start) & (
            self.rows["snapshot_time"] < window.end
        )
        return self.rows.loc[inside].reset_index(drop=True)

    def champion_requests(
        self, sim_run_id: str, window: Window
    ) -> Iterator[tuple[dict[str, Any], float | None, str, str]]:
        for moment, item in self.requests:
            if window.start <= moment < window.end:
                yield item

    def write_family(
        self, sim_run_id: str, window: Window, family: str, values: Sequence[MetricValue]
    ) -> int:
        self.writes += 1
        self.metrics[(window.start, family)] = list(values)
        return len(values)

    def write_drift_report(self, sim_run_id: str, window: Window, **kwargs: Any) -> None:
        self.drift[window.start] = kwargs

    def rule_metrics(self, sim_run_id: str) -> pd.DataFrame:
        rows = []
        for (start, family), values in self.metrics.items():
            hours = 6 if family == QUALITY else 24
            for v in values:
                rows.append(
                    {
                        "window_start": start,
                        "window_end": start + timedelta(hours=hours),
                        "metric": v.metric,
                        "slice": v.slice,
                        "model_alias": v.model_alias,
                        "model_version": v.model_version,
                        "value": v.value,
                    }
                )
        return pd.DataFrame(
            rows,
            columns=[
                "window_start",
                "window_end",
                "metric",
                "slice",
                "model_alias",
                "model_version",
                "value",
            ],
        )

    def record_alert(self, alert: Any) -> int | None:
        if alert.dedupe_key in {a["alert"].dedupe_key for a in self.alerts.values()}:
            return None
        alert_id = len(self.alerts) + 1
        self.alerts[alert_id] = {"alert": alert, "action": alert.action}
        return alert_id

    def set_alert_action(self, alert_id: int, action: str) -> None:
        self.alerts[alert_id]["action"] = action

    def alerts_with_action(
        self, sim_run_id: str, actions: Sequence[str]
    ) -> list[tuple[int, str, str, str, str, dict[str, Any]]]:
        def matches(action: str) -> bool:
            return any(
                action.startswith(a[:-1]) if a.endswith("*") else action == a for a in actions
            )

        return [
            (
                alert_id,
                row["alert"].rule,
                row["alert"].severity,
                row["alert"].message,
                row["action"],
                json.loads(row["alert"].payload_json()),
            )
            for alert_id, row in self.alerts.items()
            if matches(row["action"])
        ]


def build(
    *,
    status: str = RUNNING,
    hours_run: float = 13.0,
    label_share: float = 1.0,
    seed: int = 1,
) -> tuple[FakeStore, SimRun]:
    """A run from 06:00 whose clock reads ``hours_run`` later, with one flight every 3 minutes."""
    rng = np.random.default_rng(seed)
    wall_start = datetime(2026, 11, 8, 12, tzinfo=UTC)
    notes = {"wall_start": to_iso_utc(wall_start)}
    if status == FINISHED:
        notes["wall_end"] = to_iso_utc(wall_start + timedelta(seconds=hours_run * 3600))
    run = SimRun(
        "sim-test", START, START + timedelta(hours=hours_run), 1.0, status, 0, "4", None, notes
    )
    rows, requests = [], []
    for i in range(int(hours_run * 20)):
        snapshot = START + timedelta(minutes=3 * i)
        delay = float(rng.choice([0, 30], p=[0.75, 0.25]))
        labelled = rng.random() < label_share
        row = features(rng, stale=i % 10 == 0)
        p = float(np.clip(0.2 + 0.5 * (delay > 15) + rng.normal(0, 0.1), 0, 1))
        rows.append(
            {
                "flight_id": f"F{i}",
                "snapshot_time": snapshot,
                "horizon_min": 120,
                "trigger": "time:h120",
                "model_alias": "champion",
                "model_version": "4",
                "is_shadow": False,
                "p_del15": p,
                "delay_q90_min": 40.0,
                "origin": "SFO",
                "o_fltcat": row["o_fltcat"],
                "del15": (delay >= 15) if labelled else None,
                "cancelled": False,
                "diverted": False,
                "act_out_utc": snapshot + timedelta(minutes=120 + delay) if labelled else None,
                "dep_delay_minutes": delay if labelled else None,
            }
        )
        requests.append((snapshot, (row, p, "4", "time:h120")))
    frame = pd.DataFrame(rows)
    frame["del15"] = frame["del15"].astype(object)
    return FakeStore(run, frame, requests), run


def reference(version: str, intercept: float = 0.3) -> ModelReference:
    rng = np.random.default_rng(99)
    sample = pd.DataFrame({name: rng.normal(size=500) for name in FEATURE_NAMES})
    sample["o_fltcat"] = rng.integers(0, 4, 500).astype(float)
    sample["p_del15"] = rng.beta(2, 6, 500)
    names = list(load_settings().monitoring.drift_features)
    calibration = Calibration(
        model_version=version,
        source="fake",
        window_hours=24,
        window_offset_hours=8,
        windows=100,
        pr_auc_intercept=intercept,
        pr_auc_slope=1.5,
        pr_auc_residual_sd=0.05,
        drift_quantile=0.95,
        drift_methods=drift_methods(sample, names),
        drift_thresholds=dict.fromkeys(names, 10.0),
    )
    return ModelReference(
        version, sample, {"test_base_rate_all": 0.2, "test_pr_auc_all": 0.6}, calibration
    )


def job(store: FakeStore, run: SimRun, hours_run: float, **deps: Any) -> MonitorJob:
    wall = datetime.fromisoformat(run.notes["wall_start"].replace("Z", "+00:00"))
    deps.setdefault("reference", reference)
    return MonitorJob(
        settings(),
        store,
        MonitorDeps(now=lambda: wall + timedelta(hours=hours_run), **deps),
    )


def metric(
    store: FakeStore, window: datetime, family: str, name: str, slice_: str = "all"
) -> float:
    found = [
        v.value for v in store.metrics[(window, family)] if v.metric == name and v.slice == slice_
    ]
    assert len(found) == 1, (name, slice_)
    return float(found[0])


DAY = timedelta(hours=24)


def test_short_windows_get_quality_and_the_day_gets_drift_then_performance() -> None:
    store, run = build(hours_run=30)
    [summary] = job(store, run, 30).run()
    # Clock at 14:00 on day 2: five 6-hour windows and the 08-08 day are closed, and the day's
    # labels were due at 12:00 (end + 240 min).
    assert summary.quality_windows == [to_iso_utc(START + timedelta(hours=6 * i)) for i in range(5)]
    assert summary.drift_windows == [to_iso_utc(START)]
    assert summary.performance_windows == [to_iso_utc(START)]
    assert metric(store, START, QUALITY, catalog.N_PREDICTIONS) == 120
    assert metric(store, START, QUALITY, catalog.STALE_METAR_SHARE) == pytest.approx(0.1)
    assert metric(store, START, DRIFT, catalog.N_DRIFT_SAMPLE) == 480
    assert metric(store, START, PERFORMANCE, catalog.N_LABELED) == 480
    assert 0 < metric(store, START, PERFORMANCE, catalog.PR_AUC) <= 1
    base = metric(store, START, PERFORMANCE, catalog.BASE_RATE, TIME)
    assert metric(store, START, PERFORMANCE, catalog.BASE_RATE_SHIFT, TIME) == pytest.approx(
        abs(base - 0.2)
    )
    assert metric(store, START, PERFORMANCE, catalog.PR_AUC_EXPECTED, TIME) == pytest.approx(
        0.3 + 1.5 * base
    )
    assert store.drift[START]["model_version"] == "4"


def test_drift_uses_the_calibrated_thresholds() -> None:
    store, run = build(hours_run=30)
    job(store, run, 30).run()
    features = store.drift[START]["features"]
    # The fake calibration puts every threshold at 10, which no distance reaches.
    assert not any(result["drifted"] for result in features.values())
    assert {result["threshold"] for result in features.values()} == {10.0}
    assert metric(store, START, DRIFT, catalog.SHARE_DRIFTED) == 0.0


def test_an_uncalibrated_model_falls_back_and_is_asked_again() -> None:
    store, run = build(hours_run=30)
    asked: list[str] = []

    def uncalibrated(version: str) -> ModelReference:
        asked.append(version)
        return replace(reference(version), calibration=None)

    monitor = job(store, run, 30, reference=uncalibrated)
    monitor.run()
    values = store.metrics[(START, PERFORMANCE)]
    assert not [v for v in values if v.metric == catalog.PR_AUC_EXPECTED]
    # Evidently's own defaults, which depend on the sample size (K-S p 0.05 below 1,000 rows).
    assert 10.0 not in {r["threshold"] for r in store.drift[START]["features"].values()}
    calls = len(asked)
    monitor.run(force=True)
    assert len(asked) > calls  # not kept in memory, so a later calibration is picked up


def test_a_rerun_writes_nothing_new_and_force_rewrites_the_same_numbers() -> None:
    store, run = build(hours_run=30)
    monitor = job(store, run, 30)
    monitor.run()
    first = {key: sorted(map(repr, values)) for key, values in store.metrics.items()}
    writes = store.writes
    [again] = monitor.run()
    assert again.quality_windows == again.drift_windows == again.performance_windows == []
    assert store.writes == writes
    monitor.run(force=True)
    assert {key: sorted(map(repr, values)) for key, values in store.metrics.items()} == first


def test_short_labels_wait_and_report_the_share() -> None:
    store, run = build(hours_run=30, label_share=0.5)
    [summary] = job(store, run, 30).run()
    assert summary.performance_windows == []
    assert summary.waiting_for_labels[to_iso_utc(START)] == pytest.approx(0.5, abs=0.1)
    assert (START, PERFORMANCE) not in store.metrics


def test_an_ended_run_closes_its_partial_last_windows() -> None:
    store, run = build(status=FINISHED, hours_run=8)
    [summary] = job(store, run, 30).run()  # long after the end, the clock stays at 16:00
    assert summary.sim_now == START + timedelta(hours=8)
    assert summary.quality_windows == [to_iso_utc(START), to_iso_utc(START + timedelta(hours=6))]
    assert summary.drift_windows == summary.performance_windows == []
    assert summary.partial_windows == [to_iso_utc(START)]  # 08:00 to 16:00 of a 24-hour day


def test_dead_letters_and_reports_reach_their_windows() -> None:
    store, run = build(hours_run=30)
    letters = [LetterInfo("sim-test", START + timedelta(hours=1), True)] * 3
    saved: list[tuple[str, str]] = []

    def save(sim_run_id: str, window: Window, drift: DriftResult) -> str:
        saved.append((sim_run_id, window.key))
        return f"s3://reports/drift/{sim_run_id}/{window.key}.html"

    job(store, run, 30, dead_letters=lambda: letters, save_report=save).run()
    assert metric(store, START, QUALITY, catalog.DLQ_COUNT) == 3
    assert metric(store, START, QUALITY, catalog.SCHEMA_VIOLATIONS) == 3
    assert metric(store, START + timedelta(hours=6), QUALITY, catalog.DLQ_COUNT) == 0
    assert saved == [("sim-test", to_iso_utc(START))]
    assert store.drift[START]["report_uri"].startswith("s3://reports/drift/sim-test/")


def test_a_failing_report_upload_or_dlq_never_stops_the_window() -> None:
    store, run = build(hours_run=30)

    def broken(*args: Any) -> Any:
        raise OSError("minio down")

    [summary] = job(store, run, 30, dead_letters=broken, save_report=broken).run()
    assert summary.errors == []
    assert store.drift[START]["report_uri"] is None
    assert metric(store, START, QUALITY, catalog.DLQ_COUNT) == 0


def test_one_failing_window_is_reported_and_the_rest_still_run() -> None:
    store, run = build(hours_run=56)
    original = store.window_rows

    def flaky(sim_run_id: str, window: Window) -> pd.DataFrame:
        if window.start == START:
            raise RuntimeError("query timed out")
        return original(sim_run_id, window)

    store.window_rows = flaky  # type: ignore[method-assign]
    [summary] = job(store, run, 56).run()  # clock at 16:00 on day 3: days 1 and 2 are due
    assert any("query timed out" in error for error in summary.errors)
    assert summary.performance_windows == [to_iso_utc(START + DAY)]


def test_the_drift_sample_is_seeded_and_holds_time_triggers_only() -> None:
    rng = np.random.default_rng(0)
    rows = [(features(rng), 0.5, "4", "time:h60") for _ in range(50)]
    rows += [(features(rng), 0.9, "4", "event:inbound_out") for _ in range(10)]
    first = tally_requests(rows, 20, seed=5, max_age_min=120)
    second = tally_requests(rows, 20, seed=5, max_age_min=120)
    assert first.n == 60 and first.reservoir.seen == 50
    assert json.dumps(first.reservoir.items, sort_keys=True) == json.dumps(
        second.reservoir.items, sort_keys=True
    )
    assert first.scores == [0.5] * 50
    assert first.champion_version == "4"


# --- Alerts (T5.3) ------------------------------------------------------------------------------


def stale_model(version: str) -> ModelReference:
    """A calibration that expects more than any model can give, so every day is a drop."""
    return reference(version, intercept=0.9)


def test_two_low_days_raise_one_performance_drop_and_trigger_one_retrain() -> None:
    store, run = build(hours_run=80)
    triggered: list[Any] = []

    def trigger(alert: Any) -> str:
        triggered.append(alert)
        return "manual__1"

    monitor = job(store, run, 80, reference=stale_model, trigger_retrain=trigger)
    [summary] = monitor.run()
    assert summary.alerts.count("PerformanceDrop") == 1
    assert summary.retrains == ["manual__1"]
    [alert] = triggered
    assert alert.payload["model_version"] == "4"
    assert alert.payload["cutoff"] == to_iso_utc(START + timedelta(hours=80))
    row = next(r for r in store.alerts.values() if r["alert"].rule == "PerformanceDrop")
    assert row["action"] == "airflow:cascade_retrain_on_alert:manual__1"
    [again] = monitor.run()  # a third low day: still one alert and one retraining per version
    assert "PerformanceDrop" not in again.alerts and again.retrains == []


def test_a_failed_trigger_is_retried_on_the_next_pass() -> None:
    store, run = build(hours_run=56)
    answers: list[Any] = [OSError("airflow down"), "manual__2"]

    def trigger(alert: Any) -> str:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return str(answer)

    monitor = job(store, run, 56, reference=stale_model, trigger_retrain=trigger)
    [first] = monitor.run()
    assert first.retrains == []
    row = next(r for r in store.alerts.values() if r["alert"].rule == "PerformanceDrop")
    assert row["action"].startswith("trigger_failed: airflow down")
    [second] = monitor.run()
    assert second.retrains == ["manual__2"]
    assert row["action"] == "airflow:cascade_retrain_on_alert:manual__2"


def test_a_healthy_model_raises_no_performance_drop() -> None:
    store, run = build(hours_run=56)
    monitor = job(store, run, 56)
    [summary] = monitor.run()
    assert "PerformanceDrop" not in summary.alerts
