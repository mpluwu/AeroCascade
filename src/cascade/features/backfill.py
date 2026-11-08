"""Batch backfill: run the feature engine over the event log and store the snapshots.

This is the same ``FeatureEngine`` the streaming processor runs, fed from Parquet instead of Kafka
(golden rule 4). Each flight month starts ``replay.warmup_hours`` early, so a flight departing just
after midnight on the 1st still sees its schedule, its inbound chain and recent weather.

Statistics come from ``data/features/stats`` (``cascade features stats``); without them the engine
uses the documented fallbacks and logs a warning.

Snapshots go to ``data/features/snapshots/{YYYY-MM}.parquet`` by the flight's scheduled departure
month in UTC, sorted in firing order. Rows are collected in column chunks: a month holds about half
a million snapshots of 78 columns, and one Python dict per row would need gigabytes.

The same run records every airport's state each ``feast.push_interval_min`` minutes into
``data/features/airport_state/{YYYY-MM}.parquet`` (by the state's own time), the batch source of the
Feast view ``airport_state`` that the streaming processor pushes to online (chapter 04 §11).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.logs import get_logger
from cascade.common.timeutils import month_range, month_start, next_month_start
from cascade.events.builder import iter_envelopes, read_events
from cascade.features.airport_state import AIRPORT_STATE_FIELDS, AirportState
from cascade.features.engine import FeatureEngine, Snapshot
from cascade.features.guards import assert_point_in_time
from cascade.features.schema import CATEGORICAL_FEATURES, FEATURE_NAMES, METADATA_COLUMNS

log = get_logger(__name__)

SNAPSHOT_COLUMNS = (*METADATA_COLUMNS, *FEATURE_NAMES)
_CHUNK_ROWS = 50_000
_TEXT_COLUMNS = ("flight_id", "trigger", "sim_run_id", "tail_number", "feature_schema_version")


@dataclass(frozen=True)
class BackfillResult:
    """One month of snapshots on disk, and how long it took."""

    month: str
    rows: int
    content_hash: str
    path: Path
    seconds: float = 0.0


class SnapshotTable:
    """Collects snapshots column-wise in chunks and returns them as one typed DataFrame."""

    def __init__(self) -> None:
        self._chunks: list[pd.DataFrame] = []
        self._columns: dict[str, list[Any]] = {name: [] for name in SNAPSHOT_COLUMNS}
        self._size = 0

    def add(self, snapshot: Snapshot) -> None:
        """Append one snapshot."""
        row = snapshot.as_row()
        for name, values in self._columns.items():
            values.append(row[name])
        self._size += 1
        if self._size >= _CHUNK_ROWS:
            self._seal()

    def _seal(self) -> None:
        if self._size:
            self._chunks.append(typed_frame(pd.DataFrame(self._columns)))
            self._columns = {name: [] for name in SNAPSHOT_COLUMNS}
            self._size = 0

    def frame(self) -> pd.DataFrame:
        """Return every snapshot so far as one DataFrame."""
        self._seal()
        if not self._chunks:
            return typed_frame(pd.DataFrame({name: [] for name in SNAPSHOT_COLUMNS}))
        return pd.concat(self._chunks, ignore_index=True)


AIRPORT_STATE_COLUMNS = ("airport", "event_timestamp", "max_source_time", *AIRPORT_STATE_FIELDS)


class AirportStateTable:
    """Collects airport states column-wise, like ``SnapshotTable``; about 400,000 rows a month."""

    def __init__(self) -> None:
        self._chunks: list[pd.DataFrame] = []
        self._columns: dict[str, list[Any]] = {name: [] for name in AIRPORT_STATE_COLUMNS}
        self._size = 0

    def add(self, state: AirportState) -> None:
        """Append one state; ``event_timestamp`` is the name Feast sources expect."""
        self._columns["airport"].append(state.airport)
        self._columns["event_timestamp"].append(state.as_of)
        self._columns["max_source_time"].append(state.max_source_time)
        for name in AIRPORT_STATE_FIELDS:
            self._columns[name].append(state.values[name])
        self._size += 1
        if self._size >= _CHUNK_ROWS:
            self._seal()

    def _seal(self) -> None:
        if self._size:
            self._chunks.append(typed_state_frame(pd.DataFrame(self._columns)))
            self._columns = {name: [] for name in AIRPORT_STATE_COLUMNS}
            self._size = 0

    def frame(self) -> pd.DataFrame:
        """Return every state so far as one DataFrame."""
        self._seal()
        if not self._chunks:
            return typed_state_frame(pd.DataFrame({name: [] for name in AIRPORT_STATE_COLUMNS}))
        return pd.concat(self._chunks, ignore_index=True)


def typed_state_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Give airport-state columns fixed types, the schema of the Feast batch source."""
    frame["airport"] = frame["airport"].astype("string")
    for name in ("event_timestamp", "max_source_time"):
        frame[name] = pd.to_datetime(frame[name], utc=True)
    for name in AIRPORT_STATE_FIELDS:
        frame[name] = pd.to_numeric(frame[name]).astype("float64")
    return frame


def typed_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Give snapshot columns fixed types, so every month's file has the same schema."""
    for name in ("snapshot_time", "sched_dep_utc", "max_source_time"):
        frame[name] = pd.to_datetime(frame[name], utc=True)
    for name in (*_TEXT_COLUMNS, *CATEGORICAL_FEATURES):
        frame[name] = frame[name].astype("string")
    for name in FEATURE_NAMES:
        if name not in CATEGORICAL_FEATURES:
            frame[name] = pd.to_numeric(frame[name]).astype("float64")
    return frame


def snapshot_hash(frame: pd.DataFrame) -> str:
    """Hash a snapshot table's content, independent of how Parquet lays it out."""
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    digest = hashlib.sha256(hashed.tobytes())
    digest.update(",".join(frame.columns).encode())
    return digest.hexdigest()


def snapshots_path(data_path: Path, month: str) -> Path:
    """Return one month's snapshot file (chapter 01 section 5)."""
    return data_path / "features" / "snapshots" / f"{month}.parquet"


def airport_state_path(data_path: Path, month: str) -> Path:
    """Return one month's airport-state file (chapter 01 section 5)."""
    return data_path / "features" / "airport_state" / f"{month}.parquet"


def run_backfill(settings: Settings, start: str, end: str) -> pd.DataFrame:
    """Run the engine over the months plus their warm-up; return snapshots of those months only."""
    return run_backfill_with_states(settings, start, end)[0]


def run_backfill_with_states(
    settings: Settings, start: str, end: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the snapshots of months ``start..end`` and the airport states inside them."""
    lower = month_start(start) - timedelta(hours=settings.replay.warmup_hours)
    upper = next_month_start(end)
    events = read_events(settings.data_path, lower, upper)
    if events.empty:
        raise FileNotFoundError(f"no events for {start}..{end}: run `cascade events build` first")
    from cascade.features.stats_job import load_monthly_stats

    stats = load_monthly_stats(settings, month_range(lower.strftime("%Y-%m"), end))
    if stats is None:
        log.warning("features.backfill_without_stats", start=start, end=end)
    engine = FeatureEngine.from_settings(settings, stats=stats, airport_states=True)
    table = SnapshotTable()
    states = AirportStateTable()
    first = month_start(start)
    for snapshot in engine.run(iter_envelopes(events)):
        if first <= snapshot.sched_dep_utc < upper:
            table.add(snapshot)
        # Drained as they come, so a month of states never sits in memory as Python objects.
        for state in engine.drain_airport_states():
            if first <= state.as_of < upper:
                states.add(state)
    for state in engine.drain_airport_states():
        if first <= state.as_of < upper:
            states.add(state)
    log.info("features.backfill_engine_done", events=len(events), **vars(engine.counters))
    frame = table.frame()
    assert_point_in_time(frame, settings.prediction.scoring_window_min)
    return frame, states.frame()


def backfill_month(settings: Settings, month: str) -> BackfillResult:
    """Backfill one flight month from its own warm-up; months are independent of each other.

    The warm-up (``replay.warmup_hours``) covers the schedule lead plus the chain look-back, and
    every other window is shorter, so a month started 48 hours early sees exactly what a run started
    years earlier would (``test_backfill.py`` checks this against one continuous run).
    """
    began = time.perf_counter()
    frame, states = run_backfill_with_states(settings, month, month)
    path = snapshots_path(settings.data_path, month)
    with atomic_write(path) as temp:
        frame.to_parquet(temp, compression="zstd", index=False)
    with atomic_write(airport_state_path(settings.data_path, month)) as temp:
        states.to_parquet(temp, compression="zstd", index=False)
    result = BackfillResult(
        month, len(frame), snapshot_hash(frame), path, round(time.perf_counter() - began, 1)
    )
    log.info("features.snapshots_ready", month=month, rows=result.rows, seconds=result.seconds)
    return result


def backfill(
    settings: Settings, start: str, end: str, workers: int | None = None
) -> list[BackfillResult]:
    """Write snapshot files for flight months ``start..end``, in parallel; safe to run again.

    Workers are spawned, not forked: pyarrow keeps threads and allocators that a fork copies in an
    unknown state. A spawned worker starts with no logging set up, so the pool's initializer
    configures it there; the calling process keeps its own configuration. Results come back in
    month order whatever order the workers finish in.
    """
    months = month_range(start, end)
    count = min(workers or settings.features.backfill_workers, len(months))
    if count == 1:
        return [backfill_month(settings, month) for month in months]
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from cascade.common.logs import configure_logging

    with ProcessPoolExecutor(
        max_workers=count,
        mp_context=get_context("spawn"),
        initializer=configure_logging,
        initargs=("features-backfill",),
    ) as pool:
        return list(pool.map(backfill_month, [settings] * len(months), months))
