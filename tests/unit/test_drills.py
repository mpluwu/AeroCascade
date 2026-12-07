"""Drill logs (T5.7): Airflow runs read back, the task table, the files and the manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from cascade.common.config import Settings, load_settings
from cascade.monitoring.airflow import AirflowClient, AirflowError
from cascade.reporting import drills
from cascade.reporting.assets import drill_assets
from cascade.reporting.drills import RunRecord, month_volume, task_table, write_drill_d
from cascade.training.registry import GateDecision

REPO_ROOT = Path(__file__).resolve().parents[2]


def project(tmp_path: Path) -> Settings:
    config = tmp_path / "configs" / "default.yaml"
    config.parent.mkdir()
    config.write_text((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    return load_settings(config_file=config)


def task(task_id: str, start: str | None, end: str | None, **extra: Any) -> dict[str, Any]:
    return {"task_id": task_id, "state": "success", "start_date": start, "end_date": end, **extra}


MONTHLY = RunRecord(
    "cascade_ingest_bts_monthly",
    {
        "dag_run_id": "scheduled__x",
        "run_type": "scheduled",
        "state": "success",
        "start_date": "2026-12-06T20:14:44Z",
        "end_date": "2026-12-06T20:18:58Z",
    },
    [
        task("download", "2026-12-06T20:14:51Z", "2026-12-06T20:16:04Z", duration=73.1),
        task("check_new_month", "2026-12-06T20:14:45Z", "2026-12-06T20:14:50Z", duration=5.6),
    ],
)
RETRAIN = RunRecord(
    "cascade_train_challenger",
    {
        "dag_run_id": "manual__y",
        "run_type": "operator_triggered",
        "state": "success",
        "start_date": "2026-12-06T20:18:58Z",
        "end_date": "2026-12-06T21:01:57Z",
        "conf": {"cutoff": "2026-10-01T00:00:00Z"},
    },
    [
        # No duration from Airflow: computed from the times.
        task("train_evaluate_register", "2026-12-06T20:19:54Z", "2026-12-06T21:01:56Z"),
        task("trigger_evaluate_and_promote", None, None, state="skipped"),
    ],
)
DECISION = GateDecision(
    gate="holdout",
    model_version="6",
    run_id="r6",
    passed=True,
    checks={"holdout_gain": True, "calibrated": True},
    values={"holdout_gain": 0.0089, "champion_pr_auc_h120": 0.646},
    thresholds={"min_gain": 0.005},
    decided_at="2026-12-07T00:00:00Z",
)


# --- Airflow ------------------------------------------------------------------------------------


def client_for(handler: Any) -> AirflowClient:
    return AirflowClient("http://airflow", "u", "p", 5, transport=httpx.MockTransport(handler))


def test_the_client_reads_a_run_and_its_tasks_with_a_token() -> None:
    seen: list[tuple[str, str | None]] = []

    def server(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, request.headers.get("authorization")))
        if request.url.path == "/auth/token":
            return httpx.Response(201, json={"access_token": "t"})
        if request.url.path.endswith("/taskInstances"):
            return httpx.Response(200, json={"task_instances": [{"task_id": "a"}]})
        return httpx.Response(200, json={"dag_run_id": "r", "state": "success"})

    client = client_for(server)
    assert client.dag_run("d", "r")["state"] == "success"
    assert client.task_instances("d", "r") == [{"task_id": "a"}]
    assert ("/api/v2/dags/d/dagRuns/r/taskInstances", "Bearer t") in seen


def test_the_client_says_which_read_was_refused() -> None:
    def server(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/auth/token":
            return httpx.Response(201, json={"access_token": "t"})
        return httpx.Response(404, json={"detail": "not found"})

    with pytest.raises(AirflowError, match="HTTP 404"):
        client_for(server).dag_run("d", "missing")


# --- Table, files, manifest ---------------------------------------------------------------------


def test_task_table_orders_by_start_and_keeps_tasks_that_never_ran_last() -> None:
    table = task_table([MONTHLY, RETRAIN])
    assert list(table["task_id"]) == [
        "check_new_month",
        "download",
        "train_evaluate_register",
        "trigger_evaluate_and_promote",
    ]
    assert table.loc[0, "offset_min"] == 0.0
    assert table.loc[2, "duration_s"] == 2522.0  # from the times
    assert pd.isna(table.loc[3, "start"])


def test_minutes_of_a_run() -> None:
    assert RETRAIN.minutes() == pytest.approx(42.98, abs=0.01)
    assert (
        RunRecord("d", {"dag_run_id": "r", "start_date": "2026-12-06T20:00:00Z"}, []).minutes()
        is None
    )


def test_the_log_says_whether_the_decision_was_applied(tmp_path: Path) -> None:
    settings = project(tmp_path)
    volume = {"month": "2026-09", "bts_zip_mb": 28.1, "snapshots": 465491}
    paths = write_drill_d(
        settings,
        MONTHLY,
        RETRAIN,
        volume,
        DECISION,
        {"champion": "4", "challenger": "7", "previous": "2"},
        note="kept v4 by human decision",
    )
    assert [path.name for path in paths] == [
        "drill_d.md",
        "drill_d.json",
        "drill_d_tasks.csv",
        "drill_d_timeline.png",
    ]
    text = paths[0].read_text(encoding="utf-8")
    assert "## Gate: version 6 passes (not applied: champion is v4)" in text
    assert "Note: kept v4 by human decision" in text
    assert "--challenger 6" in text
    record = json.loads(paths[1].read_text(encoding="utf-8"))
    assert record["gate_applied"] is False and record["gate"]["passed"] is True
    assert record["retrain_run"]["minutes"] == pytest.approx(43.0)
    assert len(pd.read_csv(paths[2])) == 4
    assert paths[3].stat().st_size > 0
    listed = drill_assets(settings.reports_path / "assets")
    assert [asset.path.name for asset in listed] == sorted(path.name for path in paths)
    assert all(asset.shows.endswith("(D)") for asset in listed)


def test_month_volume_counts_rows_and_marks_missing_stages(tmp_path: Path) -> None:
    settings = project(tmp_path)
    from cascade.ingest.bts import interim_path

    path = interim_path(settings.data_path, "2026-09")
    path.parent.mkdir(parents=True)
    pd.DataFrame({"a": range(3)}).to_parquet(path)
    volume = month_volume(settings, "2026-09")
    assert volume["bts_rows_in_scope"] == 3
    assert volume["snapshots"] is None and volume["bts_zip_mb"] is None


def test_drill_d_takes_the_month_from_the_retrain_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = project(tmp_path)

    class Reader:
        def dag_run(self, dag_id: str, dag_run_id: str) -> dict[str, Any]:
            return MONTHLY.run if dag_id == drills.MONTHLY_DAG else RETRAIN.run

        def task_instances(self, dag_id: str, dag_run_id: str) -> list[dict[str, Any]]:
            return MONTHLY.tasks if dag_id == drills.MONTHLY_DAG else RETRAIN.tasks

    gated: list[tuple[str | None, bool]] = []

    def gate(_settings: Settings, challenger_version: str | None = None, **kwargs: Any) -> Any:
        gated.append((challenger_version, kwargs["dry_run"]))
        return DECISION

    monkeypatch.setattr("cascade.training.promotion.apply_holdout_gate", gate)
    monkeypatch.setattr("cascade.training.promotion.aliases", lambda _s: {"champion": "4"})
    paths = drills.drill_d(settings, Reader(), "scheduled__x", "manual__y", "6")
    assert gated == [("6", True)]  # a dry run: the log never acts
    assert json.loads(paths[1].read_text(encoding="utf-8"))["month"] == "2026-09"


# --- Drills A, B, C -----------------------------------------------------------------------------


def metric_rows() -> pd.DataFrame:
    day = pd.Timestamp("2026-07-15T08:00Z")
    next_day = day + pd.Timedelta(hours=24)
    rows = []
    for start, drift, pr_auc in ((day, 0.6, 0.62), (next_day, 0.2, 0.45)):
        end = start + pd.Timedelta(hours=24)
        rows += [
            (start, end, "share_drifted", "all", "4", "champion", drift),
            (start, end, "pr_auc", "trigger=time", "4", "champion", pr_auc),
            (start, end, "pr_auc_expected", "trigger=time", "4", "champion", 0.60),
            (start, end, "pr_auc", "trigger=time", "7", "challenger", 0.10),  # shadow: ignored
            (start, end, "base_rate", "trigger=time", "4", "champion", 0.22),
        ]
    for hours, stale, missing in ((0, 0.0, 0.01), (6, 0.45, 0.30)):
        start = day + pd.Timedelta(hours=hours)
        end = start + pd.Timedelta(hours=6)
        rows += [
            (start, end, "stale_metar_share", "all", None, None, stale),
            (start, end, "missing_rate", "feature=o_vis_sm", None, None, missing),
            (start, end, "missing_rate", "feature=sched_dep_hour_local", None, None, 0.9),
            (start, end, "missing_rate", "feature=o_gust_kt", None, None, 0.88),  # by nature
            (start, end, "n_predictions", "all", None, None, 500.0 + hours),
        ]
    columns = [
        "window_start",
        "window_end",
        "metric",
        "slice",
        "model_version",
        "model_alias",
        "value",
    ]
    return pd.DataFrame(rows, columns=columns)


def drill_data(alerts: pd.DataFrame | None = None) -> drills.DrillData:
    run = {
        "sim_run_id": "sim-1",
        "sim_start": pd.Timestamp("2026-07-15T00:00Z"),
        "sim_end": pd.Timestamp("2026-07-17T12:00Z"),
        "speed": 300.0,
        "status": "finished",
        "champion_version": "4",
        "created_at": pd.Timestamp("2026-12-07T10:00Z"),
    }
    empty = pd.DataFrame(columns=["created_at", "severity", "rule", "message", "action", "payload"])
    return drills.DrillData(run, metric_rows(), empty if alerts is None else alerts)


def test_daily_table_keeps_the_champion_and_its_time_slice() -> None:
    table = drills.daily_table(metric_rows(), "champion")
    assert list(table["pr_auc"]) == [0.62, 0.45]
    assert list(table["share_drifted"]) == [0.6, 0.2]
    assert list(table["model_version"]) == ["4", "4"]


def test_quality_table_takes_the_worst_weather_feature_only() -> None:
    table = drills.quality_table(metric_rows())
    assert list(table["stale_metar_share"]) == [0.0, 0.45]
    # Neither the calendar feature nor gusts, which are missing on most reports by nature.
    assert list(table["max_core_metar_missing_rate"]) == [0.01, 0.30]
    assert list(table["n_predictions"]) == [500.0, 506.0]


def test_retrain_runs_are_found_from_the_alerts_dedupe_keys() -> None:
    alerts = pd.DataFrame(
        [
            (
                pd.Timestamp("2026-12-07T10:30Z"),
                "warn",
                "FeatureDrift",
                "m",
                "notify",
                {"dedupe_key": "FeatureDrift|sim-1|w"},
            ),
            (
                pd.Timestamp("2026-12-07T10:40Z"),
                "crit",
                "PerformanceDrop",
                "m",
                "trigger_retrain",
                json.dumps({"dedupe_key": "PerformanceDrop|sim-1|v4"}),
            ),
        ],
        columns=["created_at", "severity", "rule", "message", "action", "payload"],
    )
    assert drills.retrain_run_ids(alerts) == ["alert__PerformanceDrop_sim-1_v4"]
    # After the trigger the monitor rewrites the action to the run it started.
    triggered = alerts.assign(
        action=["notify", "airflow:cascade_retrain_on_alert:alert__PerformanceDrop_sim-1_v4"]
    )
    assert drills.retrain_run_ids(triggered) == ["alert__PerformanceDrop_sim-1_v4"]


def test_a_drill_log_sets_the_expectation_beside_what_happened(tmp_path: Path) -> None:
    settings = project(tmp_path)
    alerts = pd.DataFrame(
        [
            (
                pd.Timestamp("2026-12-07T10:30Z"),
                "warn",
                "StaleWeather",
                "SFO|EWR silent",
                "notify",
                {},
            )
        ],
        columns=["created_at", "severity", "rule", "message", "action", "payload"],
    )
    paths = drills.write_drill(settings, "B", drill_data(alerts), {"champion": "4"}, note="n")
    assert [path.name for path in paths] == [
        "drill_b.md",
        "drill_b.json",
        "drill_b_windows.csv",
        "drill_b_windows.png",
    ]
    text = paths[0].read_text(encoding="utf-8")
    assert "Expected (07 §8): StaleWeather alert" in text
    assert "SFO/EWR silent" in text  # a pipe would break the markdown table
    record = json.loads(paths[1].read_text(encoding="utf-8"))
    assert record["alerts_by_rule"] == {"StaleWeather": 1}
    assert set(pd.read_csv(paths[2])["window"]) == {"day", "6h"}
    assert [asset.shows[-3:] for asset in drill_assets(settings.reports_path / "assets")] == [
        "(B)"
    ] * 4


def test_a_drill_without_alerts_or_days_still_writes_its_log(tmp_path: Path) -> None:
    settings = project(tmp_path)
    data = drills.DrillData(drill_data().run, metric_rows().iloc[0:0], drill_data().alerts)
    paths = drills.write_drill(settings, "A", data, {"champion": "4"})
    text = paths[0].read_text(encoding="utf-8")
    assert "No complete day." in text and "## Alerts\n\nNone." in text


def test_a_run_shorter_than_a_day_has_quality_windows_only(tmp_path: Path) -> None:
    rows = metric_rows()
    data = drills.DrillData(
        drill_data().run,
        rows.loc[rows["metric"] != "share_drifted"].loc[
            ~rows["metric"].str.startswith(("pr_auc", "base_rate"))
        ],
        drill_data().alerts,
    )
    assert drills.daily_table(data.metrics, "champion").empty
    paths = drills.write_drill(project(tmp_path), "B", data, {"champion": "4"})
    assert "No complete day." in paths[0].read_text(encoding="utf-8")


def test_unknown_drills_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="drill must be one of"):
        drills.drill_log(project(tmp_path), "E", "sim-1")
