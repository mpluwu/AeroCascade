"""The ``monitor`` service: periodic passes, ``/healthz`` and ``/metrics`` on port 8003 (07 §4).

``cascade monitor serve`` starts one FastAPI app under uvicorn. A daemon thread runs a monitor
pass over the active runs every ``monitoring.run_interval_s`` wall seconds; at 300x that is one
pass per 2.5 simulated hours, so a 6-hour window is written within a pass of closing. The HTTP
side only reports on the loop, so a slow pass never blocks a health probe.

Health is the loop's heartbeat: the thread stamps the time at the end of every pass, failed or
not, and ``/healthz`` fails when the stamp is older than three intervals, which is what a hung
pass (a stuck query, say) looks like from outside.

``POST /alertmanager`` receives the Prometheus alerts (latency, scorer errors, consumer lag,
model loads) and writes them to ``cascade.alerts`` next to the monitor's own (07 §5).
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from cascade.common.config import Settings
from cascade.common.logs import get_logger
from cascade.monitoring.alerts import Alert, alertmanager_alerts, fingerprints_resolved
from cascade.monitoring.job import MonitorJob, RunSummary

log = get_logger(__name__)

HEALTHY_INTERVALS = 3


@dataclass
class MonitorMetrics:
    """The service's Prometheus metrics, in their own registry."""

    registry: Any
    passes: Any
    pass_seconds: Any
    windows: Any
    last_pass: Any
    webhook: Any

    @classmethod
    def create(cls) -> MonitorMetrics:
        """Create the metrics in a new registry."""
        from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

        registry = CollectorRegistry()
        return cls(
            registry=registry,
            passes=Counter(
                "cascade_monitor_passes_total", "Monitor passes", ["outcome"], registry=registry
            ),
            pass_seconds=Histogram(
                "cascade_monitor_pass_seconds",
                "Wall time of one monitor pass",
                buckets=(0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
                registry=registry,
            ),
            windows=Counter(
                "cascade_monitor_windows_written_total",
                "Windows written by the monitor",
                ["family"],
                registry=registry,
            ),
            last_pass=Gauge(
                "cascade_monitor_last_pass_timestamp_seconds",
                "Wall time at the end of the last pass",
                registry=registry,
            ),
            webhook=Counter(
                "cascade_monitor_webhook_alerts_total",
                "Alerts received from Alertmanager",
                ["status"],
                registry=registry,
            ),
        )


@dataclass
class MonitorLoop:
    """Runs a pass every ``interval_s`` seconds on a daemon thread."""

    job: MonitorJob
    interval_s: float
    metrics: MonitorMetrics
    clock: Callable[[], float] = time.time
    last_beat: float = field(default=0.0)
    last_summaries: list[RunSummary] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)

    def run_pass(self) -> list[RunSummary]:
        """One pass; failures are counted and logged, never raised to the thread."""
        started = time.monotonic()
        outcome = "ok"
        summaries: list[RunSummary] = []
        try:
            summaries = self.job.run()
            if any(summary.errors for summary in summaries):
                outcome = "partial"
            for summary in summaries:
                self.metrics.windows.labels("quality").inc(len(summary.quality_windows))
                self.metrics.windows.labels("drift").inc(len(summary.drift_windows))
                self.metrics.windows.labels("performance").inc(len(summary.performance_windows))
            self.last_summaries = summaries
        except Exception:
            outcome = "failed"
            log.exception("monitor.pass_failed", service="monitor")
        finally:
            self.metrics.passes.labels(outcome).inc()
            self.metrics.pass_seconds.observe(time.monotonic() - started)
            self.last_beat = self.clock()
            self.metrics.last_pass.set(self.last_beat)
        return summaries

    def healthy(self) -> bool:
        """Whether the last pass ended recently enough."""
        return self.clock() - self.last_beat <= HEALTHY_INTERVALS * self.interval_s

    def start(self) -> threading.Thread:
        """Start the loop: one pass at once, then one every ``interval_s``."""

        def loop() -> None:
            while True:
                self.run_pass()
                if self._stop.wait(self.interval_s):
                    return

        self.last_beat = self.clock()
        thread = threading.Thread(target=loop, name="monitor-loop", daemon=True)
        thread.start()
        return thread

    def stop(self) -> None:
        """Ask the loop to end after its current pass."""
        self._stop.set()


class AlertStore(Protocol):
    """What the webhook writes through; ``PostgresStore`` in production."""

    def record_alert(self, alert: Alert) -> int | None:
        """Store an alert unless its key exists."""

    def acknowledge_resolved(self, resolved: Sequence[tuple[str, str]]) -> int:
        """Acknowledge the firing rows of resolved alerts."""

    def active_run_id(self) -> str | None:
        """The run going on now, if any."""


def create_app(loop: MonitorLoop, settings: Settings, alert_store: AlertStore | None = None) -> Any:
    """The FastAPI app around a loop (started by the app's lifespan, stopped with it).

    ``POST /alertmanager`` takes Alertmanager's webhook (payload version 4). A failure to store
    answers 503, which makes Alertmanager send the group again; the dedupe keys make that safe.
    """
    from contextlib import asynccontextmanager

    from fastapi import Body, FastAPI, Response
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    store = alert_store if alert_store is not None else getattr(loop.job, "store", None)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        loop.start()
        yield
        loop.stop()

    app = FastAPI(title="cascade-monitor", lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> Response:
        if loop.healthy():
            return Response("ok\n", media_type="text/plain")
        return Response("monitor loop is stale\n", status_code=503, media_type="text/plain")

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(loop.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/alertmanager")
    def alertmanager(body: dict[str, Any] = Body(...)) -> Response:  # noqa: B008
        if store is None:
            return Response("no alert store\n", status_code=503, media_type="text/plain")
        try:
            try:
                run = store.active_run_id()
            except Exception:
                run = None  # the alert matters more than its run
            alerts = alertmanager_alerts(body, run)
            written = sum(store.record_alert(alert) is not None for alert in alerts)
            acknowledged = store.acknowledge_resolved(fingerprints_resolved(alerts))
        except Exception:
            log.exception("monitor.webhook_failed", service="monitor")
            return Response("could not store\n", status_code=503, media_type="text/plain")
        for alert in alerts:
            loop.metrics.webhook.labels(alert.payload.get("status", "firing")).inc()
            log.warning(
                "monitor.service_alert",
                service="monitor",
                rule=alert.rule,
                status=alert.payload.get("status"),
                severity=alert.severity,
            )
        return Response(
            json.dumps({"received": len(alerts), "written": written, "acknowledged": acknowledged}),
            media_type="application/json",
        )

    @app.get("/status")
    def status() -> dict[str, Any]:
        return {
            "runs": [
                {
                    "sim_run_id": summary.sim_run_id,
                    "sim_now": summary.sim_now.isoformat(),
                    "quality_windows": summary.quality_windows,
                    "drift_windows": summary.drift_windows,
                    "performance_windows": summary.performance_windows,
                    "waiting_for_labels": summary.waiting_for_labels,
                    "partial_windows": summary.partial_windows,
                    "alerts": summary.alerts,
                    "retrains": summary.retrains,
                    "errors": summary.errors,
                }
                for summary in loop.last_summaries
            ]
        }

    return app


def serve(settings: Settings) -> None:
    """Run the monitor service until interrupted (``cascade monitor serve``)."""
    import uvicorn

    from cascade.monitoring.runtime import production_job

    loop = MonitorLoop(
        production_job(settings), settings.monitoring.run_interval_s, MonitorMetrics.create()
    )
    app = create_app(loop, settings)
    # No access log: the healthcheck and the 5 s Prometheus scrape would be most of the output.
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=settings.monitoring.service_port,
        log_config=None,
        access_log=False,
    )
