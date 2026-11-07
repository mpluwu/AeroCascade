"""What the dashboard reads, as plain functions over a read-only connection (chapter 09 §1).

The dashboard logs in as the read-only role, so a bug or an injected query here cannot change data.
Ranking happens in Python on the latest prediction per flight, with the weights of chapter 09:
``risk = alpha * p_del15 + beta * min(q90 / 120, 1)``. Probability and delay size are different
questions, and a controller may care about either, which is why both weights are adjustable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from cascade.common.timeutils import parse_utc, utc_now

Q90_SCALE_MIN = 120.0
LOOKAHEAD = timedelta(hours=4)


@dataclass(frozen=True)
class RunView:
    """The header's facts about one sim run."""

    sim_run_id: str
    status: str
    speed: float
    sim_start: datetime
    sim_end: datetime | None
    champion_version: str | None
    sim_now: datetime


def sim_clock(
    sim_start: datetime,
    sim_end: datetime | None,
    speed: float,
    notes: dict[str, Any],
    status: str,
    now: datetime | None = None,
) -> datetime:
    """Return the simulated instant the replay has reached.

    It is the replay's own formula, ``sim_start + (wall_now - wall_start) * speed``, from the wall
    start the producer stored in ``notes``; a run that has ended stays at its end.
    """
    if "wall_start" not in notes:
        return sim_start
    if status in ("finished", "aborted") and "wall_end" in notes:
        now = parse_utc(notes["wall_end"])
    elapsed = (now or utc_now()) - parse_utc(notes["wall_start"])
    moment = sim_start + elapsed * speed
    return min(moment, sim_end) if sim_end is not None else moment


def latest_run(connection: Any) -> RunView | None:
    """Return the newest sim run with its simulated clock."""
    row = connection.execute(
        """SELECT sim_run_id, status, speed, sim_start, sim_end, champion_version, notes
           FROM cascade.sim_runs ORDER BY created_at DESC LIMIT 1"""
    ).fetchone()
    if row is None:
        return None
    notes = json.loads(row[6]) if row[6] else {}
    speed = float(row[2] or 0.0)
    return RunView(
        sim_run_id=row[0],
        status=row[1],
        speed=speed,
        sim_start=row[3],
        sim_end=row[4],
        champion_version=row[5],
        sim_now=sim_clock(row[3], row[4], speed, notes, row[1]),
    )


_LATEST_PREDICTIONS = """
SELECT DISTINCT ON (p.flight_id)
       p.flight_id, f.origin, f.dest, f.tail_number, f.sched_dep_utc, p.snapshot_time,
       p.horizon_min, p.trigger, p.p_del15, p.delay_q50_min, p.delay_q90_min, p.model_version
FROM cascade.predictions p
JOIN cascade.flights f ON f.sim_run_id = p.sim_run_id AND f.flight_id = p.flight_id
LEFT JOIN cascade.labels l ON l.sim_run_id = p.sim_run_id AND l.flight_id = p.flight_id
WHERE p.sim_run_id = %(run)s AND NOT p.is_shadow
  AND p.snapshot_time <= %(now)s
  AND f.sched_dep_utc > %(now)s AND f.sched_dep_utc <= %(until)s
  AND (l.label_available_at IS NULL OR l.label_available_at > %(now)s)
ORDER BY p.flight_id, p.snapshot_time DESC, p.created_at DESC
"""


def at_risk(connection: Any, run: RunView, alpha: float, beta: float) -> pd.DataFrame:
    """Return flights departing in the next 4 simulated hours, highest risk first.

    Only what the sim clock has reached is shown: a prediction made after ``sim_now`` or a flight
    whose gate departure is already known would show the future to the controller.
    """
    rows = connection.execute(
        _LATEST_PREDICTIONS,
        {"run": run.sim_run_id, "now": run.sim_now, "until": run.sim_now + LOOKAHEAD},
    ).fetchall()
    columns = [
        "flight_id",
        "origin",
        "dest",
        "tail_number",
        "sched_dep_utc",
        "snapshot_time",
        "horizon_min",
        "trigger",
        "p_del15",
        "delay_q50_min",
        "delay_q90_min",
        "model_version",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    return rank(frame, alpha, beta)


def rank(frame: pd.DataFrame, alpha: float, beta: float) -> pd.DataFrame:
    """Add ``risk`` and sort by it, highest first; ties by departure time, then flight."""
    if frame.empty:
        return frame.assign(risk=pd.Series(dtype=float))
    size = (frame["delay_q90_min"].astype(float) / Q90_SCALE_MIN).clip(upper=1.0)
    ranked = frame.assign(risk=alpha * frame["p_del15"].astype(float) + beta * size)
    return ranked.sort_values(
        ["risk", "sched_dep_utc", "flight_id"], ascending=[False, True, True], kind="mergesort"
    ).reset_index(drop=True)
