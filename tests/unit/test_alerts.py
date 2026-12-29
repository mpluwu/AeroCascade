"""Alert rules, the Alertmanager webhook and the Airflow trigger client (T5.3)."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from cascade.common.config import load_settings
from cascade.monitoring import catalog
from cascade.monitoring.airflow import AirflowClient, AirflowError
from cascade.monitoring.alerts import (
    Alert,
    alertmanager_alerts,
    dag_run_id,
    evaluate_rules,
    fingerprints_resolved,
    performance_drop,
    retrain_conf,
    threshold_alerts,
)
from cascade.monitoring.service import MonitorLoop, MonitorMetrics, create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
RULES = REPO_ROOT / "infra" / "prometheus" / "rules" / "cascade.yml"
DAY0 = datetime(2026, 7, 15, 8, tzinfo=UTC)
TIME = "trigger=time"


def rows(*items: tuple[int, str, str, float, str, int]) -> pd.DataFrame:
    """(day, metric, slice, value, version, hours) rows of monitoring_metrics."""
    out = []
    for day, metric, slice_, value, version, hours in items:
        start = DAY0 + timedelta(days=day)
        out.append(
            {
                "window_start": start,
                "window_end": start + timedelta(hours=hours),
                "metric": metric,
                "slice": slice_,
                "model_alias": "champion" if metric != catalog.STALE_METAR_SHARE else None,
                "model_version": version,
                "value": value,
            }
        )
    return pd.DataFrame(out)


def days(pr_aucs: list[float], expected: float = 0.6, versions: str = "4444") -> pd.DataFrame:
    items = []
    for day, value in enumerate(pr_aucs):
        items.append((day, catalog.PR_AUC, TIME, value, versions[day], 24))
        items.append((day, catalog.PR_AUC_EXPECTED, TIME, expected, versions[day], 24))
    return rows(*items)


# --- Prometheus rules ---------------------------------------------------------------------------


def test_the_prometheus_rules_are_the_four_of_chapter_07() -> None:
    [group] = yaml.safe_load(RULES.read_text(encoding="utf-8"))["groups"]
    rules = {rule["alert"]: rule for rule in group["rules"]}
    assert {name: rule["labels"]["severity"] for name, rule in rules.items()} == {
        "ServiceLatencyHigh": "warn",
        "ScorerErrors": "crit",
        "ConsumerLagHigh": "warn",
        "ModelLoadFailed": "crit",
    }
    assert rules["ServiceLatencyHigh"]["for"] == "5m"
    assert re.search(
        r"histogram_quantile\(0\.99,.*\) > 0\.5",
        " ".join(rules["ServiceLatencyHigh"]["expr"].split()),
    )
    assert 'endpoint="/score"' in rules["ServiceLatencyHigh"]["expr"]
    assert rules["ConsumerLagHigh"]["for"] == "5m"
    assert 'consumergroup="cascade-scorer"' in rules["ConsumerLagHigh"]["expr"]
    assert rules["ConsumerLagHigh"]["expr"].strip().endswith("> 5000")
    assert "rate(cascade_score_errors_total[5m])" in rules["ScorerErrors"]["expr"]
    assert "increase(cascade_model_load_failures_total[10m])" in rules["ModelLoadFailed"]["expr"]
    assert all(rule["annotations"]["summary"] for rule in rules.values())


def test_prometheus_loads_only_the_rules_file_not_its_tests() -> None:
    config = yaml.safe_load((REPO_ROOT / "infra" / "prometheus" / "prometheus.yml").read_text())
    assert config["rule_files"] == ["/etc/prometheus/rules/cascade.yml"]
    assert (RULES.parent / "rules_test.yml").is_file()


# --- PerformanceDrop ----------------------------------------------------------------------------


def test_two_adjacent_low_days_of_one_version_raise_one_drop() -> None:
    settings = load_settings()
    [alert] = performance_drop(days([0.45, 0.48, 0.70]), "sim-1", settings)
    assert alert.rule == "PerformanceDrop" and alert.severity == "crit"
    assert alert.action == "trigger_retrain"
    assert alert.dedupe_key == "PerformanceDrop|sim-1|v4"
    assert alert.payload["window_start"] == "2026-07-15T08:00:00.000000Z"
    assert alert.payload["window_end"] == "2026-07-17T08:00:00.000000Z"
    assert [d["pr_auc"] for d in alert.payload["days"]] == [0.45, 0.48]


def test_a_drop_needs_more_than_the_margin_and_a_streak() -> None:
    settings = load_settings()
    # 0.6 - 0.10 = 0.50: 0.51 is within the margin; 0.45 alone is one day.
    assert performance_drop(days([0.51, 0.51, 0.51]), "sim-1", settings) == []
    assert performance_drop(days([0.45, 0.70, 0.45]), "sim-1", settings) == []
    assert performance_drop(days([0.45, 0.45], versions="45"), "sim-1", settings) == []
    three = days([0.45, 0.45, 0.45])
    gap = three.loc[three["window_start"] != DAY0 + timedelta(days=1)]
    assert performance_drop(gap, "sim-1", settings) == []


def test_a_long_streak_raises_once_and_no_expectation_means_no_rule() -> None:
    settings = load_settings()
    assert len(performance_drop(days([0.4, 0.4, 0.4, 0.4]), "sim-1", settings)) == 1
    only_actual = days([0.4, 0.4]).query("metric == 'pr_auc'")
    assert performance_drop(only_actual, "sim-1", settings) == []


# --- Threshold rules ----------------------------------------------------------------------------


def test_threshold_rules_fire_at_their_limits() -> None:
    settings = load_settings()
    metrics = rows(
        (0, catalog.SHARE_DRIFTED, "all", 0.5, "4", 24),  # >= 0.5 fires
        (1, catalog.SHARE_DRIFTED, "all", 0.44, "4", 24),
        (0, catalog.STALE_METAR_SHARE, "all", 0.2, "", 6),  # > 0.2 only
        (1, catalog.STALE_METAR_SHARE, "all", 0.35, "", 6),
        (0, catalog.BASE_RATE_SHIFT, TIME, 0.12, "4", 24),
        (1, catalog.BASE_RATE_SHIFT, TIME, 0.05, "4", 24),
    )
    alerts = threshold_alerts(metrics, "sim-1", settings)
    assert sorted((a.rule, a.payload["window_start"][:10]) for a in alerts) == [
        ("BaseRateShift", "2026-07-15"),
        ("FeatureDrift", "2026-07-15"),
        ("StaleWeather", "2026-07-16"),
    ]
    by_rule = {a.rule: a for a in alerts}
    assert by_rule["FeatureDrift"].action == "human_review"
    assert by_rule["StaleWeather"].action == "check_data_pipeline"
    assert by_rule["BaseRateShift"].severity == "info" and by_rule["BaseRateShift"].acknowledged
    assert not by_rule["FeatureDrift"].acknowledged
    assert len({a.dedupe_key for a in alerts}) == 3


def test_evaluate_rules_on_nothing_is_nothing() -> None:
    empty = pd.DataFrame(
        columns=[
            "window_start",
            "window_end",
            "metric",
            "slice",
            "model_alias",
            "model_version",
            "value",
        ]
    )
    assert evaluate_rules(empty, "sim-1", load_settings()) == []


def test_retrain_conf_and_run_id_come_from_the_alert() -> None:
    alert = Alert(
        rule="PerformanceDrop",
        severity="crit",
        message="m",
        action="trigger_retrain",
        dedupe_key="PerformanceDrop|sim-20261108-abc|v4",
        sim_run_id="sim-20261108-abc",
        payload={"cutoff": "2026-07-18T12:00:00.000000Z", "model_version": "4"},
    )
    assert retrain_conf(alert) == {
        "cutoff": "2026-07-18T12:00:00.000000Z",
        "reason": "alert",
        "sim_run_id": "sim-20261108-abc",
        "rule": "PerformanceDrop",
        "model_version": "4",
    }
    assert dag_run_id(alert) == "alert__PerformanceDrop_sim-20261108-abc_v4"
    stored = json.loads(alert.payload_json())
    assert stored["dedupe_key"] == alert.dedupe_key


# --- Alertmanager payload -----------------------------------------------------------------------


def webhook_body(status: str = "firing") -> dict[str, Any]:
    return {
        "version": "4",
        "status": status,
        "receiver": "cascade-monitor",
        "alerts": [
            {
                "status": status,
                "labels": {"alertname": "ScorerErrors", "severity": "crit"},
                "annotations": {"summary": "The scorer fails to score or store batches"},
                "startsAt": "2026-11-08T20:00:00Z",
                "endsAt": "0001-01-01T00:00:00Z",
                "fingerprint": "abc123",
            }
        ],
    }


def test_alertmanager_firing_and_resolved_become_two_keys() -> None:
    [firing] = alertmanager_alerts(webhook_body(), "sim-1")
    [resolved] = alertmanager_alerts(webhook_body("resolved"), None)
    assert firing.rule == "ScorerErrors" and firing.severity == "crit"
    assert firing.sim_run_id == "sim-1" and not firing.acknowledged
    assert resolved.message.startswith("resolved: ") and resolved.acknowledged
    assert firing.dedupe_key != resolved.dedupe_key
    assert fingerprints_resolved([firing, resolved]) == [("abc123", "2026-11-08T20:00:00Z")]
    assert alertmanager_alerts({"alerts": None}, None) == []


class FakeAlertStore:
    def __init__(self, fail: bool = False) -> None:
        self.rows: dict[str, Alert] = {}
        self.resolved: list[tuple[str, str]] = []
        self.fail = fail

    def record_alert(self, alert: Alert) -> int | None:
        if self.fail:
            raise OSError("postgres down")
        if alert.dedupe_key in self.rows:
            return None
        self.rows[alert.dedupe_key] = alert
        return len(self.rows)

    def acknowledge_resolved(self, resolved: Any) -> int:
        self.resolved += list(resolved)
        return len(resolved)

    def active_run_id(self) -> str | None:
        return "sim-live"


class IdleJob:
    def run(self, sim_run_ids: Any = None, force: bool = False) -> list[Any]:
        return []


def app_client(store: FakeAlertStore) -> TestClient:
    loop = MonitorLoop(IdleJob(), 3600.0, MonitorMetrics.create())  # type: ignore[arg-type]
    return TestClient(create_app(loop, load_settings(), store))


def test_the_webhook_stores_each_alert_once_and_acknowledges_resolutions() -> None:
    store = FakeAlertStore()
    with app_client(store) as client:
        first = client.post("/alertmanager", json=webhook_body()).json()
        again = client.post("/alertmanager", json=webhook_body()).json()  # a resend
        done = client.post("/alertmanager", json=webhook_body("resolved")).json()
        metrics = client.get("/metrics").text
    assert first == {"received": 1, "written": 1, "acknowledged": 0}
    assert again["written"] == 0
    assert done == {"received": 1, "written": 1, "acknowledged": 1}
    assert [a.sim_run_id for a in store.rows.values()] == ["sim-live", "sim-live"]
    assert 'cascade_monitor_webhook_alerts_total{status="firing"} 2.0' in metrics


def test_the_webhook_answers_503_when_it_cannot_store() -> None:
    with app_client(FakeAlertStore(fail=True)) as client:
        assert client.post("/alertmanager", json=webhook_body()).status_code == 503


# --- Airflow client -----------------------------------------------------------------------------


def airflow(handler: Any) -> AirflowClient:
    return AirflowClient("http://airflow:8080/", "admin", "pw", 5, httpx.MockTransport(handler))


def test_trigger_gets_a_token_then_posts_the_run() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/auth/token":
            assert json.loads(request.content) == {"username": "admin", "password": "pw"}
            return httpx.Response(201, json={"access_token": "jwt-1"})
        assert request.headers["Authorization"] == "Bearer jwt-1"
        return httpx.Response(200, json={"dag_run_id": json.loads(request.content)["dag_run_id"]})

    run = airflow(handler).trigger("cascade_retrain_on_alert", "alert__x", {"cutoff": "c"}, "n")
    assert run == "alert__x"
    body = json.loads(seen[1].content)
    assert seen[1].url.path == "/api/v2/dags/cascade_retrain_on_alert/dagRuns"
    assert body == {
        "logical_date": None,
        "dag_run_id": "alert__x",
        "conf": {"cutoff": "c"},
        "note": "n",
    }


def test_an_existing_run_counts_as_triggered_and_errors_raise() -> None:
    def exists(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/auth/token":
            return httpx.Response(200, json={"access_token": "t"})
        return httpx.Response(409, json={"detail": "exists"})

    assert airflow(exists).trigger("d", "alert__x", {}) == "alert__x"

    def refused(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "bad credentials"})

    with pytest.raises(AirflowError, match="token refused: HTTP 401"):
        airflow(refused).trigger("d", "alert__x", {})

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(AirflowError, match="unreachable"):
        airflow(down).trigger("d", "alert__x", {})


def test_from_settings_needs_the_credentials() -> None:
    with pytest.raises(AirflowError, match="AIRFLOW_ADMIN_USER"):
        AirflowClient.from_settings(load_settings())
    settings = load_settings(
        airflow={
            "base_url": "http://a:8080",
            "retrain_dag_id": "d",
            "timeout_s": 1,
            "username": "u",
            "password": "p",
        }
    )
    AirflowClient.from_settings(settings).close()
