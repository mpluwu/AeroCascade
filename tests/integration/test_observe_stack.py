"""The observe profile against the real stack: `make up-stream up-observe`, then `-m integration`.

A provisioned board can look fine and still fail at view time: a renamed metric shows "No data",
a SQL typo shows a red triangle, and a datasource with the wrong password shows both. So each
test here asks Grafana itself, through its query API, exactly what a viewer's browser would ask.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from cascade.common.config import Settings, get_settings
from cascade.common.db import connect

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = REPO_ROOT / "infra" / "grafana" / "dashboards"
GRAFANA = "http://localhost:3001"
PROMETHEUS = "http://localhost:9090"
ALERTMANAGER = "http://localhost:9094"
STREAM_JOBS = {"bento", "processor", "scorer", "monitor"}
OBSERVE_JOBS = {"prometheus", "kafka-exporter", "alertmanager"}


@pytest.fixture(autouse=True)
def isolate_settings_environment() -> Iterator[None]:
    """Use the real ``.env`` (credentials), like ``tests/integration/test_core_stack.py``."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def env_value(name: str) -> str:
    """Read one variable from the project's ``.env``."""
    for line in (REPO_ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1]
    raise KeyError(name)


@pytest.fixture
def grafana() -> Iterator[httpx.Client]:
    """A client logged in as Grafana's admin."""
    auth = ("admin", env_value("GRAFANA_ADMIN_PASSWORD"))
    with httpx.Client(base_url=GRAFANA, auth=auth, timeout=20) as client:
        yield client


def latest_sim_run(settings: Settings) -> str:
    """The run the model-quality board selects by default, or a placeholder when there is none."""
    with connect(settings.postgres) as conn, conn.cursor() as cur:
        cur.execute("SELECT sim_run_id FROM cascade.sim_runs ORDER BY created_at DESC LIMIT 1")
        row = cur.fetchone()
    return str(row[0]) if row else "no-run"


def board_targets() -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Yield (board file, panel title, target) for every query of every committed board."""
    for path in sorted(DASHBOARD_DIR.glob("*.json")):
        board = json.loads(path.read_text(encoding="utf-8"))
        for panel in board["panels"]:
            for target in panel.get("targets", []):
                yield path.name, panel["title"], target


def run_query(grafana: httpx.Client, target: dict[str, Any], sim_run_id: str) -> dict[str, Any]:
    """Ask Grafana's query API what the panel would ask, variables filled in."""
    query = dict(target)
    if "rawSql" in query:
        query["rawSql"] = query["rawSql"].replace("${sim_run_id}", sim_run_id)
    query.setdefault("intervalMs", 5000)
    query.setdefault("maxDataPoints", 500)
    response = grafana.post(
        "/api/ds/query", json={"queries": [query], "from": "now-15m", "to": "now"}
    )
    assert response.status_code == 200, response.text[:500]
    result: dict[str, Any] = response.json()["results"][query["refId"]]
    return result


def test_every_target_is_scraped() -> None:
    targets = httpx.get(f"{PROMETHEUS}/api/v1/targets", timeout=10).json()["data"]["activeTargets"]
    health = {target["labels"]["job"]: target["health"] for target in targets}
    assert set(health) == STREAM_JOBS | OBSERVE_JOBS
    assert {job: state for job, state in health.items() if state != "up"} == {}


@pytest.mark.parametrize("uid", ["cascade-prometheus", "cascade-postgres"])
def test_datasources_are_healthy(grafana: httpx.Client, uid: str) -> None:
    answer = grafana.get(f"/api/datasources/uid/{uid}/health").json()
    assert answer["status"] == "OK", answer


def test_grafana_reads_postgres_as_the_read_only_role(grafana: httpx.Client) -> None:
    target = {
        "refId": "A",
        "datasource": {"uid": "cascade-postgres"},
        "rawSql": "SELECT current_user AS who",
        "format": "table",
    }
    result = run_query(grafana, target, "no-run")
    assert result["frames"][0]["data"]["values"] == [[env_value("POSTGRES_READONLY_USER")]]
    write = dict(target, rawSql="DELETE FROM cascade.alerts WHERE false")
    response = grafana.post(
        "/api/ds/query", json={"queries": [write], "from": "now-5m", "to": "now"}
    )
    assert "permission denied" in response.text


def test_the_three_boards_are_provisioned_in_the_cascade_folder(grafana: httpx.Client) -> None:
    found = grafana.get("/api/search", params={"type": "dash-db", "tag": "cascade"}).json()
    assert {(board["uid"], board["folderTitle"]) for board in found} == {
        ("cascade-service-health", "Cascade"),
        ("cascade-stream", "Cascade"),
        ("cascade-model-quality", "Cascade"),
    }


@pytest.mark.parametrize(
    ("board", "panel", "target"),
    list(board_targets()),
    ids=[f"{b}:{p}:{t['refId']}" for b, p, t in board_targets()],
)
def test_every_panel_query_runs_without_error(
    grafana: httpx.Client, board: str, panel: str, target: dict[str, Any]
) -> None:
    result = run_query(grafana, target, latest_sim_run(get_settings()))
    assert result.get("status") == 200, result
    assert "error" not in result, result["error"]


def test_the_stream_boards_have_data_while_the_stream_runs(grafana: httpx.Client) -> None:
    # Gauges and counters exist from the first scrape, even with no replay running.
    for expr in ("cascade_model_version", "cascade_engine_tails", "cascade_scorer_paused"):
        target = {
            "refId": "A",
            "datasource": {"uid": "cascade-prometheus"},
            "expr": expr,
            "instant": True,
        }
        frames = run_query(grafana, target, "no-run")["frames"]
        assert frames and frames[0]["data"]["values"], expr


def test_alertmanager_loaded_the_committed_route() -> None:
    # Alertmanager masks webhook URLs as <secret> in its API, so the URL itself is checked on the
    # committed file by tests/unit/test_observe_config.py; here, that the file is the one loaded.
    status = httpx.get(f"{ALERTMANAGER}/api/v2/status", timeout=10).json()
    config = status["config"]["original"]
    assert re.search(r"^  receiver: cascade-monitor$", config, re.MULTILINE)
    assert "max_alerts: 50" in config
    receivers = httpx.get(f"{ALERTMANAGER}/api/v2/receivers", timeout=10).json()
    assert [receiver["name"] for receiver in receivers] == ["cascade-monitor"]
