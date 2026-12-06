"""Airflow on the real stack (T5.4): ``make up-airflow`` first.

1. Every DAG file imports in the real Airflow 3.3 and the five DAGs of 07 §7 are there.
2. The Cascade CLI runs from its own venv, which cannot see Airflow (ADR-008).
3. The monitor's client gets a token and starts a DAG run through the REST API; a retried trigger
   with the same run id is not a second run, and the run succeeds.
4. ``airflow dags test`` runs the monitoring DAG in-process.

The heavy DAGs (a retrain, a new BTS month) were run once by hand and recorded in
project notes; a test suite that retrains a model on every run would not be run.
"""

from __future__ import annotations

import json
import subprocess
import time
import uuid
from collections.abc import Iterator

import httpx
import pytest

from cascade.common.config import get_settings
from cascade.monitoring.airflow import AirflowClient

pytestmark = pytest.mark.integration

DAGS = {
    "cascade_ingest_bts_monthly",
    "cascade_train_challenger",
    "cascade_evaluate_and_promote",
    "cascade_retrain_on_alert",
    "cascade_monitoring",
}
RUN_TIMEOUT_S = 300


@pytest.fixture(autouse=True)
def isolate_settings_environment() -> Iterator[None]:
    """Use the real ``.env`` (credentials), like ``tests/integration/test_core_stack.py``."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def in_airflow(*args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    """A command in the running Airflow container."""
    return subprocess.run(
        ["docker", "compose", "exec", "-T", "airflow", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_every_dag_imports_and_the_spec_dags_are_there() -> None:
    errors = in_airflow("airflow", "dags", "list-import-errors", "--output", "json")
    assert errors.returncode == 0, errors.stderr
    assert json.loads(errors.stdout or "[]") == []
    listed = in_airflow("airflow", "dags", "list", "--output", "json")
    assert listed.returncode == 0, listed.stderr
    assert {dag["dag_id"] for dag in json.loads(listed.stdout)} >= DAGS


def test_the_cli_runs_from_its_own_venv_which_cannot_see_airflow() -> None:
    cli = in_airflow("/opt/cascade-venv/bin/cascade", "--help")
    assert cli.returncode == 0, cli.stderr
    isolated = in_airflow("/opt/cascade-venv/bin/python", "-c", "import airflow")
    assert isolated.returncode != 0
    assert "No module named 'airflow'" in isolated.stderr


def test_files_the_tasks_write_stay_readable_by_the_other_containers() -> None:
    # The start script writes the passwords file under umask 077; Airflow, which every task
    # inherits its umask from, must not keep it, or the app containers cannot read data/.
    # PID 1 is the image's dumb-init; the process that matters is `airflow standalone`.
    found = in_airflow(
        "bash",
        "-c",
        'for p in /proc/[0-9]*; do tr "\\0" " " < "$p/cmdline" 2>/dev/null | grep -q '
        '"[a]irflow standalone" && grep Umask "$p/status"; done',
    )  # "[a]irflow" keeps this shell's own command line from matching
    umasks = [line.split()[1] for line in found.stdout.splitlines() if line.startswith("Umask")]
    assert umasks, found.stdout + found.stderr
    assert all(int(umask, 8) & 0o044 == 0 for umask in umasks), umasks
    mode = in_airflow("stat", "-c", "%a", "/opt/airflow/simple_auth_manager_passwords.json")
    assert mode.stdout.strip() == "600"


def run_state(client: AirflowClient, base_url: str, dag_id: str, run_id: str) -> str:
    response = httpx.get(
        f"{base_url}/api/v2/dags/{dag_id}/dagRuns/{run_id}",
        headers={"Authorization": f"Bearer {client.token()}"},
        timeout=10,
    )
    response.raise_for_status()
    return str(response.json()["state"])


def test_the_monitor_client_starts_a_run_once_and_it_succeeds() -> None:
    settings = get_settings()
    client = AirflowClient.from_settings(settings)
    run_id = f"t54__{uuid.uuid4().hex[:12]}"
    try:
        assert client.trigger("cascade_monitoring", run_id, {}, note="T5.4 test") == run_id
        # A retry asks for the same run and gets it back instead of a second run.
        assert client.trigger("cascade_monitoring", run_id, {}) == run_id
        deadline = time.monotonic() + RUN_TIMEOUT_S
        state = "queued"
        while state in {"queued", "running"} and time.monotonic() < deadline:
            time.sleep(5)
            state = run_state(client, settings.airflow.base_url, "cascade_monitoring", run_id)
        assert state == "success"
    finally:
        client.close()


def test_dags_test_runs_the_monitoring_dag() -> None:
    result = in_airflow("airflow", "dags", "test", "cascade_monitoring", timeout=600)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "state=success" in result.stdout + result.stderr
