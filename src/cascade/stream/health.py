"""Worker liveness: a heartbeat file each loop touches and the container healthcheck reads.

A worker blocked on Kafka or Postgres still has a running process, so "the process exists" says
nothing. Every loop iteration touches the file, waiting included, and the healthcheck fails once
the file is older than ``stream.heartbeat_max_age_s``. One file per container, so the path is fixed
unless ``CASCADE_HEARTBEAT_FILE`` says otherwise (tests, or two workers on one host).
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry

_DEFAULT_PATH = "/tmp/cascade-heartbeat"


def stop_on_sigterm() -> None:
    """Turn SIGTERM into ``SystemExit``, so a worker's ``finally`` closes its Kafka consumer.

    A worker runs as PID 1 in its container, and PID 1 ignores SIGTERM unless it installs a
    handler, so ``docker compose stop`` would wait and then kill it. A killed consumer never leaves
    its group: the group then waits for the session timeout (45 s by default) before a new
    consumer gets the partitions, and every prediction in that gap is late. Measured: a 25 s stall
    after the scorer container was recreated.
    """

    def _exit(signum: int, frame: object) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _exit)


def heartbeat_path() -> Path:
    """Return the heartbeat file of this process."""
    return Path(os.environ.get("CASCADE_HEARTBEAT_FILE", _DEFAULT_PATH))


def touch_heartbeat() -> None:
    """Record that the loop is alive."""
    path = heartbeat_path()
    path.touch(exist_ok=True)
    os.utime(path)


def heartbeat_age_s() -> float | None:
    """Return the heartbeat's age in seconds, or ``None`` if there is none."""
    try:
        return time.time() - heartbeat_path().stat().st_mtime
    except FileNotFoundError:
        return None


def health_status(max_age_s: float) -> tuple[int, dict[str, object]]:
    """Return the HTTP status and body of ``/healthz``: 200 while the heartbeat is fresh."""
    age = heartbeat_age_s()
    healthy = age is not None and age <= max_age_s
    body: dict[str, object] = {
        "status": "ok" if healthy else "stale",
        "heartbeat_age_s": None if age is None else round(age, 1),
        "max_age_s": max_age_s,
    }
    return (200 if healthy else 503), body


def start_health_server(
    port: int, registry: CollectorRegistry, max_age_s: float, host: str = "0.0.0.0"
) -> ThreadingHTTPServer:
    """Serve ``/metrics`` (Prometheus text) and ``/healthz`` (heartbeat) on a daemon thread.

    One port per worker, as chapter 06 asks (processor 8001, scorer 8002). ``/healthz`` answers from
    the heartbeat file, the same signal as the container healthcheck, so the two cannot disagree.
    The worker's metrics live in their own registry, which also keeps tests free of global state.
    Port 0 picks a free port; the bound one is ``server.server_address[1]``.
    """
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/metrics":
                self._send(200, generate_latest(registry), CONTENT_TYPE_LATEST)
            elif path == "/healthz":
                status, body = health_status(max_age_s)
                self._send(status, json.dumps(body).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            """Stay quiet: Prometheus scrapes every few seconds, and stderr is not JSON."""

    server = ThreadingHTTPServer((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, name="health-server", daemon=True)
    thread.start()
    return server
