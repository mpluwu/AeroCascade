"""Batch backfill: run the feature engine over the event log and store the snapshots.

This is the same ``FeatureEngine`` the streaming processor runs, fed from Parquet instead of Kafka
(golden rule 4). Each flight month starts ``replay.warmup_hours`` early, so a flight departing just
after midnight on the 1st still sees its schedule, its inbound chain and recent weather.

Statistics come from ``data/features/stats`` (``cascade features stats``); without them the engine
uses the documented fallbacks and logs a warning.

Snapshots go to ``data/features/snapshots/{YYYY-MM}.parquet`` by the flight's scheduled departure
month in UTC, sorted in firing order. Rows are collected in column chunks: a month holds about half
a million snapshots of 78 columns, and one Python dict per row would need gigabytes.
"""

from __future__ import annotations

import hashlib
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
from cascade.features.engine import FeatureEngine, Snapshot
from cascade.features.guards import assert_point_in_time
from cascade.features.schema import CATEGORICAL_FEATURES, FEATURE_NAMES, METADATA_COLUMNS

log = get_logger(__name__)

SNAPSHOT_COLUMNS = (*METADATA_COLUMNS, *FEATURE_NAMES)
_CHUNK_ROWS = 50_000
_TEXT_COLUMNS = ("flight_id", "trigger", "sim_run_id", "tail_number", "feature_schema_version")


@dataclass(frozen=True)
class BackfillResult:
    """One month of snapshots on disk."""

    month: str
    rows: int
    content_hash: str
    path: Path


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


def run_backfill(settings: Settings, start: str, end: str) -> pd.DataFrame:
    """Run the engine over the months plus their warm-up; return snapshots of those months only."""
    lower = month_start(start) - timedelta(hours=settings.replay.warmup_hours)
    upper = next_month_start(end)
    events = read_events(settings.data_path, lower, upper)
    if events.empty:
        raise FileNotFoundError(f"no events for {start}..{end}: run `cascade events build` first")
    from cascade.features.stats_job import load_monthly_stats

    stats = load_monthly_stats(settings, month_range(lower.strftime("%Y-%m"), end))
    if stats is None:
        log.warning("features.backfill_without_stats", start=start, end=end)
    engine = FeatureEngine.from_settings(settings, stats=stats)
    table = SnapshotTable()
    for snapshot in engine.run(iter_envelopes(events)):
        if month_start(start) <= snapshot.sched_dep_utc < upper:
            table.add(snapshot)
    log.info("features.backfill_engine_done", events=len(events), **vars(engine.counters))
    frame = table.frame()
    assert_point_in_time(frame, settings.prediction.scoring_window_min)
    return frame


def backfill(settings: Settings, start: str, end: str) -> list[BackfillResult]:
    """Write snapshot files for flight months ``start..end``; safe to run again."""
    frame = run_backfill(settings, start, end)
    months = frame["sched_dep_utc"].dt.strftime("%Y-%m")
    results: list[BackfillResult] = []
    for month in month_range(start, end):
        part = frame.loc[months == month].reset_index(drop=True)
        path = snapshots_path(settings.data_path, month)
        with atomic_write(path) as temp:
            part.to_parquet(temp, compression="zstd", index=False)
        result = BackfillResult(month, len(part), snapshot_hash(part), path)
        log.info(
            "features.snapshots_ready", month=month, rows=result.rows, hash=result.content_hash
        )
        results.append(result)
    return results
