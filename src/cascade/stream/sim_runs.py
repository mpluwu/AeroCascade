"""The ``cascade.sim_runs`` table: one row per replay (chapter 03 section 9).

A run's row is how the services agree on what is happening: the processor reads the active run's
``start_offset`` to know where its events begin, ``make replay-stop`` asks a run to stop by changing
its status, and the dashboard shows the sim clock from it. ``notes`` holds a small JSON document
with what the spec's columns do not cover, such as the wall-clock instant the paced part began,
which latency measurements need.
"""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import psycopg

from cascade.common.timeutils import utc_now

STARTING = "starting"
RUNNING = "running"
STOP_REQUESTED = "stop_requested"
FINISHED = "finished"
ABORTED = "aborted"
ACTIVE_STATUSES = (STARTING, RUNNING, STOP_REQUESTED)


@dataclass(frozen=True)
class SimRun:
    """One row of ``cascade.sim_runs``."""

    sim_run_id: str
    sim_start: datetime
    sim_end: datetime | None
    speed: float
    status: str
    start_offset: int | None
    champion_version: str | None
    config_hash: str | None
    notes: dict[str, Any]


def new_run_id(now: datetime | None = None) -> str:
    """Return an id like ``sim-20261205-a1b2c3``: creation date plus six random hex digits."""
    return f"sim-{(now or utc_now()):%Y%m%d}-{secrets.token_hex(3)}"


def create_run(connection: psycopg.Connection[Any], run: SimRun) -> None:
    """Insert a run; an existing id is an error, because two replays must not share one."""
    connection.execute(
        """INSERT INTO cascade.sim_runs (sim_run_id, sim_start, sim_end, speed, status,
               start_offset, champion_version, config_hash, notes)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (
            run.sim_run_id,
            run.sim_start,
            run.sim_end,
            run.speed,
            run.status,
            run.start_offset,
            run.champion_version,
            run.config_hash,
            json.dumps(run.notes, sort_keys=True),
        ),
    )


def set_status(
    connection: psycopg.Connection[Any],
    sim_run_id: str,
    status: str,
    notes: dict[str, Any] | None = None,
) -> None:
    """Change a run's status, and merge extra notes into its JSON when given."""
    if notes is None:
        connection.execute(
            "UPDATE cascade.sim_runs SET status = %s WHERE sim_run_id = %s", (status, sim_run_id)
        )
        return
    row = connection.execute(
        "SELECT notes FROM cascade.sim_runs WHERE sim_run_id = %s", (sim_run_id,)
    ).fetchone()
    merged = {**(json.loads(row[0]) if row and row[0] else {}), **notes}
    connection.execute(
        "UPDATE cascade.sim_runs SET status = %s, notes = %s WHERE sim_run_id = %s",
        (status, json.dumps(merged, sort_keys=True), sim_run_id),
    )


def get_status(connection: psycopg.Connection[Any], sim_run_id: str) -> str | None:
    """Return a run's status, or ``None`` if the run does not exist."""
    row = connection.execute(
        "SELECT status FROM cascade.sim_runs WHERE sim_run_id = %s", (sim_run_id,)
    ).fetchone()
    return None if row is None else str(row[0])


def _from_row(row: tuple[Any, ...]) -> SimRun:
    return SimRun(
        sim_run_id=row[0],
        sim_start=row[1],
        sim_end=row[2],
        speed=float(row[3]) if row[3] is not None else 0.0,
        status=row[4],
        start_offset=row[5],
        champion_version=row[6],
        config_hash=row[7],
        notes=json.loads(row[8]) if row[8] else {},
    )


_COLUMNS = (
    "sim_run_id, sim_start, sim_end, speed, status, start_offset, champion_version, config_hash, "
    "notes"
)


def active_run(connection: psycopg.Connection[Any]) -> SimRun | None:
    """Return the newest run that has not ended; P0 supports one at a time."""
    row = connection.execute(
        f"SELECT {_COLUMNS} FROM cascade.sim_runs WHERE status = ANY(%s) "
        "ORDER BY created_at DESC LIMIT 1",
        (list(ACTIVE_STATUSES),),
    ).fetchone()
    return None if row is None else _from_row(row)


def latest_run(connection: psycopg.Connection[Any]) -> SimRun | None:
    """Return the newest run whatever its status, for the dashboard."""
    row = connection.execute(
        f"SELECT {_COLUMNS} FROM cascade.sim_runs ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    return None if row is None else _from_row(row)


def get_run(connection: psycopg.Connection[Any], sim_run_id: str) -> SimRun | None:
    """Return one run by id, or ``None`` if it does not exist."""
    row = connection.execute(
        f"SELECT {_COLUMNS} FROM cascade.sim_runs WHERE sim_run_id = %s", (sim_run_id,)
    ).fetchone()
    return None if row is None else _from_row(row)
