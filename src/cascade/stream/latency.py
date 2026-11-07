"""How long a prediction takes to become visible after its trigger (T1.10 acceptance criterion).

A trigger at simulated time ``s`` happens, in wall time, at
``wall_start + (s - sim_start) / speed``: that is the replay's own pacing formula. A prediction is
visible once its row is in Postgres, at ``created_at``. The difference is the end-to-end latency of
processor, Kafka, scorer, BentoML and the database together.

Postgres stamps ``created_at`` with its own clock, and the replay stamped ``wall_start`` with the
host's. The offset between the two is measured and removed, so a drifting container clock cannot
pass for latency.
"""

from __future__ import annotations

import json
import time
from datetime import timedelta
from typing import Any

import pandas as pd

from cascade.common.config import Settings
from cascade.common.timeutils import parse_utc, utc_now

THRESHOLD_S = 5.0


def clock_offset_s(connection: Any) -> float:
    """Return Postgres's clock minus the host's, in seconds, from one round trip."""
    before = utc_now()
    database_now = connection.execute("SELECT clock_timestamp()").fetchone()[0]
    after = utc_now()
    midpoint = before + (after - before) / 2
    return float((database_now - midpoint).total_seconds())


def measure(settings: Settings, sim_run_id: str) -> dict[str, Any]:
    """Return latency statistics for one run's predictions made after its start."""
    from cascade.common.db import connect

    with connect(settings.postgres) as connection:
        offset = clock_offset_s(connection)
        run = connection.execute(
            "SELECT sim_start, speed, notes FROM cascade.sim_runs WHERE sim_run_id = %s",
            (sim_run_id,),
        ).fetchone()
        rows = connection.execute(
            "SELECT snapshot_time, created_at, trigger FROM cascade.predictions "
            "WHERE sim_run_id = %s",
            (sim_run_id,),
        ).fetchall()
    if run is None or not rows:
        raise ValueError(f"no predictions for {sim_run_id}")
    sim_start, speed, notes = run[0], float(run[1]), json.loads(run[2])
    frame = pd.DataFrame(rows, columns=["snapshot_time", "created_at", "trigger"])
    stats = latency_stats(frame, sim_start, speed, parse_utc(notes["wall_start"]), offset)
    return {"sim_run_id": sim_run_id, **stats}


def latency_stats(
    frame: pd.DataFrame, sim_start: Any, speed: float, wall_start: Any, offset_s: float
) -> dict[str, Any]:
    """Return latency statistics from ``snapshot_time``, ``created_at`` and ``trigger`` columns."""
    due = wall_start + (frame["snapshot_time"] - sim_start) / speed
    visible = frame["created_at"] - timedelta(seconds=offset_s)
    latency = (visible - due).dt.total_seconds()
    return {
        "speed": speed,
        "predictions": len(frame),
        "clock_offset_s": round(offset_s, 3),
        "p50_s": round(float(latency.quantile(0.5)), 3),
        "p95_s": round(float(latency.quantile(0.95)), 3),
        "p99_s": round(float(latency.quantile(0.99)), 3),
        "max_s": round(float(latency.max()), 3),
        "share_within_5s": round(float((latency <= THRESHOLD_S).mean()), 4),
        "threshold_s": THRESHOLD_S,
        "by_trigger_p95_s": {
            str(kind): round(float(group.quantile(0.95)), 3)
            for kind, group in latency.groupby(frame["trigger"].str.split(":").str[0])
        },
    }


def wait_until_drained(
    settings: Settings, sim_run_id: str, quiet_s: float, timeout_s: float
) -> int:
    """Wait until the run's prediction count stops growing for ``quiet_s``; return the count."""
    from cascade.common.db import connect

    deadline = time.monotonic() + timeout_s
    last, stable_since = -1, time.monotonic()
    while time.monotonic() < deadline:
        with connect(settings.postgres) as connection:
            row = connection.execute(
                "SELECT count(*) FROM cascade.predictions WHERE sim_run_id = %s", (sim_run_id,)
            ).fetchone()
        count = int(row[0]) if row is not None else 0
        if count != last:
            last, stable_since = count, time.monotonic()
        elif time.monotonic() - stable_since >= quiet_s:
            break
        time.sleep(1.0)
    return int(last)
