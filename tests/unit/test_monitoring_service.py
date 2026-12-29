"""The monitor service: its loop, health, metrics and the CLI around the job (T5.2)."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from cascade.cli import app as cli
from cascade.common.config import load_settings
from cascade.monitoring.job import RunSummary
from cascade.monitoring.service import MonitorLoop, MonitorMetrics, create_app


class FakeJob:
    """Returns canned summaries, or raises."""

    def __init__(self, fail: bool = False, errors: bool = False) -> None:
        self.fail = fail
        self.errors = errors
        self.calls = 0

    def run(self, sim_run_ids: Any = None, force: bool = False) -> list[RunSummary]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("postgres down")
        summary = RunSummary("sim-1", datetime(2026, 7, 15, tzinfo=UTC))
        summary.quality_windows = ["a", "b"]
        summary.performance_windows = ["a"]
        if self.errors:
            summary.errors = ["a: boom"]
        return [summary]


def loop(job: FakeJob, now: list[float]) -> MonitorLoop:
    return MonitorLoop(job, 30.0, MonitorMetrics.create(), clock=lambda: now[0])  # type: ignore[arg-type]


def sample(metrics: MonitorMetrics, name: str, labels: dict[str, str] | None = None) -> float:
    value = metrics.registry.get_sample_value(name, labels or {})
    return 0.0 if value is None else float(value)


def test_a_pass_counts_outcomes_and_windows() -> None:
    now = [1000.0]
    ok = loop(FakeJob(), now)
    ok.run_pass()
    assert sample(ok.metrics, "cascade_monitor_passes_total", {"outcome": "ok"}) == 1
    assert sample(ok.metrics, "cascade_monitor_windows_written_total", {"family": "quality"}) == 2
    assert sample(ok.metrics, "cascade_monitor_last_pass_timestamp_seconds") == 1000.0
    partial = loop(FakeJob(errors=True), now)
    partial.run_pass()
    assert sample(partial.metrics, "cascade_monitor_passes_total", {"outcome": "partial"}) == 1


def test_a_failing_pass_is_counted_and_still_beats() -> None:
    now = [50.0]
    failing = loop(FakeJob(fail=True), now)
    assert failing.run_pass() == []
    assert sample(failing.metrics, "cascade_monitor_passes_total", {"outcome": "failed"}) == 1
    assert failing.last_beat == 50.0


def test_health_fails_after_three_missed_intervals() -> None:
    now = [0.0]
    watched = loop(FakeJob(), now)
    watched.run_pass()
    now[0] = 90.0
    assert watched.healthy()
    now[0] = 90.1
    assert not watched.healthy()


def test_the_app_serves_health_metrics_and_status() -> None:
    now = [0.0]
    watched = loop(FakeJob(), now)
    with TestClient(create_app(watched, load_settings())) as client:  # the lifespan starts it
        watched.stop()
        assert client.get("/healthz").status_code == 200
        assert "cascade_monitor_passes_total" in client.get("/metrics").text
        assert client.get("/status").json()["runs"][0]["sim_run_id"] == "sim-1"
        now[0] = 10_000.0
        assert client.get("/healthz").status_code == 503


@pytest.mark.parametrize("args", [[], ["--all-active", "--sim-run-id", "sim-1"]])
def test_monitor_run_needs_exactly_one_selector(args: list[str]) -> None:
    result = CliRunner().invoke(cli, ["monitor", "run", *args])
    assert result.exit_code != 0
    # On GitHub Actions the CLI prints in color, and the codes split the option names.
    output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--sim-run-id or --all-active" in output
