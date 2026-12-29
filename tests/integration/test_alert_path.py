"""The alert path on the real stack (T5.3): ``make up-stream up-observe`` first.

1. ``promtool`` checks the rule file and runs its unit tests (``rules_test.yml``) in the pinned
   Prometheus image, so the rules are proved against synthetic series without waiting for a fault.
2. Prometheus has loaded the four rules.
3. An alert posted to Alertmanager's API travels the real route (Alertmanager, webhook, monitor)
   and lands in ``cascade.alerts`` once, then its resolution acknowledges it.
"""

from __future__ import annotations

import subprocess
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from cascade.common.config import get_settings
from cascade.common.db import connect

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
RULES_DIR = REPO_ROOT / "infra" / "prometheus" / "rules"
PROMETHEUS = "http://localhost:9090"
ALERTMANAGER = "http://localhost:9094"
IMAGE = "prom/prometheus:v3.15.1"


@pytest.fixture(autouse=True)
def isolate_settings_environment() -> Iterator[None]:
    """Use the real ``.env`` (credentials), like ``tests/integration/test_core_stack.py``."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def promtool(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{RULES_DIR}:/rules:ro",
            "-w",
            "/rules",
            "--entrypoint",
            "/bin/promtool",
            IMAGE,
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_promtool_checks_and_unit_tests_the_rules() -> None:
    checked = promtool("check", "rules", "cascade.yml")
    assert checked.returncode == 0, checked.stdout + checked.stderr
    tested = promtool("test", "rules", "rules_test.yml")
    assert tested.returncode == 0, tested.stdout + tested.stderr


def test_prometheus_has_loaded_the_four_rules() -> None:
    groups = httpx.get(f"{PROMETHEUS}/api/v1/rules", timeout=10).json()["data"]["groups"]
    names = {rule["name"] for group in groups for rule in group["rules"]}
    assert names == {"ServiceLatencyHigh", "ScorerErrors", "ConsumerLagHigh", "ModelLoadFailed"}


def alert_rows(marker: str) -> list[tuple[str, str, bool]]:
    with connect(get_settings().postgres) as connection:
        rows = connection.execute(
            """SELECT payload->>'status', message, acknowledged FROM cascade.alerts
                WHERE payload->'labels'->>'test_marker' = %s ORDER BY id""",
            (marker,),
        ).fetchall()
    return [(str(r[0]), str(r[1]), bool(r[2])) for r in rows]


def wait_for(marker: str, count: int, timeout_s: float = 60) -> list[tuple[str, str, bool]]:
    deadline = time.monotonic() + timeout_s
    found = alert_rows(marker)
    while len(found) < count and time.monotonic() < deadline:
        time.sleep(1)
        found = alert_rows(marker)
    return found


@pytest.fixture
def marker() -> Iterator[str]:
    """A label value unique to this test; its rows are deleted afterwards."""
    value = uuid.uuid4().hex
    yield value
    with connect(get_settings().postgres) as connection:
        connection.execute(
            "DELETE FROM cascade.alerts WHERE payload->'labels'->>'test_marker' = %s", (value,)
        )


def test_an_alert_travels_from_alertmanager_to_the_alerts_table(marker: str) -> None:
    now = datetime.now(UTC)
    alert = {
        "labels": {"alertname": "PathTest", "severity": "warn", "test_marker": marker},
        "annotations": {"summary": "alert path test"},
        "startsAt": now.isoformat(),
    }
    response = httpx.post(f"{ALERTMANAGER}/api/v2/alerts", json=[alert], timeout=10)
    assert response.status_code == 200
    rows = wait_for(marker, 1)  # group_wait is 10 s
    assert rows == [("firing", "alert path test", False)]
    resolved = {**alert, "endsAt": (now + timedelta(seconds=1)).isoformat()}
    httpx.post(f"{ALERTMANAGER}/api/v2/alerts", json=[resolved], timeout=10)
    rows = wait_for(marker, 2, timeout_s=120)  # group_interval is 1 minute
    assert [(r[0], r[2]) for r in rows] == [("firing", True), ("resolved", True)]
