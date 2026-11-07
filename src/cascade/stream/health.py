"""Worker liveness: a heartbeat file each loop touches and the container healthcheck reads.

A worker blocked on Kafka or Postgres still has a running process, so "the process exists" says
nothing. Every loop iteration touches the file, waiting included, and the healthcheck fails once
the file is older than ``stream.heartbeat_max_age_s``. One file per container, so the path is fixed
unless ``CASCADE_HEARTBEAT_FILE`` says otherwise (tests, or two workers on one host).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

_DEFAULT_PATH = "/tmp/cascade-heartbeat"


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
