"""Batch/stream parity: the same snapshots, triggers and feature values both ways (ADR-002, T4.2).

Golden rule 4 says batch backfill and streaming call the same engine. This module checks the
promise where it can break in practice: Kafka's wire format (NaN travels as ``null``), the replay's
warm-up instead of a month's, clock ticks the batch never sees, and Postgres's JSONB on the way to
the predictions table. Both sides are turned into one frame shape, keyed by
``(flight_id, snapshot_time, trigger)``, and every feature plus ``max_source_time`` is compared.

**The window.** Streaming begins scoring at the run's ``sim_start`` and stops at ``RUN_END``; its
last clock tick is at ``sim_end - tick``. Triggers due after the last tick are fired by the batch
run (which reads on) but not by the stream, which is not a difference in content. So both sides are
compared on ``[sim_start, sim_end - tick]``.

**Equality.** Exact, not approximate: both sides run the same arithmetic, and a JSON round trip of a
float is exact in Python. NaN equals NaN (missing on both sides), and ``None`` counts as NaN.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from cascade.features.schema import CATEGORICAL_FEATURES, FEATURE_NAMES
from cascade.stream.messages import ScoringRequest

KEY = ["flight_id", "snapshot_time", "trigger"]
_EXAMPLES = 5


@dataclass(frozen=True)
class ParityReport:
    """What differs between the batch and the stream snapshots of one window."""

    window_start: datetime
    window_end: datetime
    batch_rows: int
    stream_rows: int
    matched_rows: int
    only_batch: list[tuple[str, str, str]]
    only_stream: list[tuple[str, str, str]]
    feature_mismatches: dict[str, int]
    max_source_time_mismatches: int
    examples: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether both sides hold the same snapshots with the same values."""
        return (
            not self.only_batch
            and not self.only_stream
            and not self.feature_mismatches
            and self.max_source_time_mismatches == 0
            and self.matched_rows > 0
        )

    def as_dict(self) -> dict[str, Any]:
        """Return the report as JSON-friendly values, for ``reports/assets``."""
        return {
            "ok": self.ok,
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "batch_rows": self.batch_rows,
            "stream_rows": self.stream_rows,
            "matched_rows": self.matched_rows,
            "features_compared": len(FEATURE_NAMES),
            "only_batch": len(self.only_batch),
            "only_stream": len(self.only_stream),
            "only_batch_examples": [list(key) for key in self.only_batch[:_EXAMPLES]],
            "only_stream_examples": [list(key) for key in self.only_stream[:_EXAMPLES]],
            "feature_mismatches": dict(sorted(self.feature_mismatches.items())),
            "max_source_time_mismatches": self.max_source_time_mismatches,
            "examples": self.examples[:_EXAMPLES],
        }


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def stream_frame(
    rows: Iterable[tuple[str, Any, str, Any, dict[str, Any]]],
) -> pd.DataFrame:
    """Build the comparison frame from ``(flight_id, snapshot_time, trigger, max_source_time,
    features)`` rows, the shape of both a ``ScoringRequest`` and a stored prediction."""
    records = []
    for flight_id, snapshot_time, trigger, max_source_time, features in rows:
        record = {
            "flight_id": flight_id,
            "snapshot_time": snapshot_time,
            "trigger": trigger,
            "max_source_time": max_source_time,
        }
        for name in FEATURE_NAMES:
            value = features.get(name)
            record[name] = None if _missing(value) else value
        records.append(record)
    return normalized(pd.DataFrame(records, columns=[*KEY, "max_source_time", *FEATURE_NAMES]))


def requests_frame(requests: Iterable[ScoringRequest]) -> pd.DataFrame:
    """The comparison frame of scoring requests, as the processor publishes them."""
    return stream_frame(
        (r.flight_id, r.snapshot_time, r.trigger, r.max_source_time, r.features) for r in requests
    )


def normalized(frame: pd.DataFrame) -> pd.DataFrame:
    """Give both sides the same types: UTC times, float numbers, object categories."""
    frame = frame.copy()
    for name in ("snapshot_time", "max_source_time"):
        frame[name] = pd.to_datetime(frame[name], utc=True)
    for name in FEATURE_NAMES:
        if name in CATEGORICAL_FEATURES:
            frame[name] = frame[name].astype(object).where(frame[name].notna(), None)
        else:
            frame[name] = pd.to_numeric(frame[name], errors="coerce").astype("float64")
    frame["flight_id"] = frame["flight_id"].astype(str)
    frame["trigger"] = frame["trigger"].astype(str)
    return frame


def _keys(frame: pd.DataFrame) -> set[tuple[str, str, str]]:
    return {
        (flight, time.isoformat(), trigger)
        for flight, time, trigger in zip(
            frame["flight_id"], frame["snapshot_time"], frame["trigger"], strict=True
        )
    }


def compare(
    batch: pd.DataFrame, stream: pd.DataFrame, window_start: datetime, window_end: datetime
) -> ParityReport:
    """Compare the snapshots with ``window_start <= snapshot_time <= window_end`` on both sides."""
    batch = normalized(batch[[*KEY, "max_source_time", *FEATURE_NAMES]])
    stream = normalized(stream)
    start, end = pd.Timestamp(window_start), pd.Timestamp(window_end)
    batch = batch[(batch["snapshot_time"] >= start) & (batch["snapshot_time"] <= end)]
    stream = stream[(stream["snapshot_time"] >= start) & (stream["snapshot_time"] <= end)]
    duplicated = stream.duplicated(KEY)
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} stream snapshots share a key")
    batch_keys, stream_keys = _keys(batch), _keys(stream)
    merged = batch.merge(stream, on=KEY, suffixes=("_batch", "_stream"), how="inner")
    mismatches: dict[str, int] = {}
    examples: list[dict[str, Any]] = []
    for name in ("max_source_time", *FEATURE_NAMES):
        left, right = merged[f"{name}_batch"], merged[f"{name}_stream"]
        same = (left == right) | (left.isna() & right.isna())
        different = ~same.fillna(False).astype(bool)
        count = int(different.sum())
        if not count:
            continue
        if name != "max_source_time":
            mismatches[name] = count
        for index in merged.index[different][: _EXAMPLES - len(examples)]:
            examples.append(
                {
                    "flight_id": merged.at[index, "flight_id"],
                    "snapshot_time": merged.at[index, "snapshot_time"].isoformat(),
                    "trigger": merged.at[index, "trigger"],
                    "feature": name,
                    "batch": str(left[index]),
                    "stream": str(right[index]),
                }
            )
    msot = merged["max_source_time_batch"] != merged["max_source_time_stream"]
    return ParityReport(
        window_start=window_start,
        window_end=window_end,
        batch_rows=len(batch),
        stream_rows=len(stream),
        matched_rows=len(merged),
        only_batch=sorted(batch_keys - stream_keys),
        only_stream=sorted(stream_keys - batch_keys),
        feature_mismatches=mismatches,
        max_source_time_mismatches=int(msot.sum()),
        examples=examples,
    )


def stored_frame(connection: Any, sim_run_id: str, alias: str) -> pd.DataFrame:
    """The comparison frame of a run's stored predictions: what went through Kafka and Postgres.

    One row per snapshot: a champion that changed mid-run scores some snapshots twice, with the same
    request and therefore the same features, so any one of them stands for the snapshot.
    """
    rows = connection.execute(
        """SELECT DISTINCT ON (flight_id, snapshot_time, trigger)
                  flight_id, snapshot_time, trigger, max_source_time, features
             FROM cascade.predictions
            WHERE sim_run_id = %s AND model_alias = %s AND NOT is_shadow
            ORDER BY flight_id, snapshot_time, trigger, model_version""",
        (sim_run_id, alias),
    ).fetchall()
    return stream_frame(
        (flight, time, trigger, source, features or {})
        for flight, time, trigger, source, features in rows
    )


def batch_frame(settings: Any, start: datetime, end: datetime) -> pd.DataFrame:
    """The backfill's snapshots of every departure month a window's snapshots can belong to."""
    from datetime import timedelta

    from cascade.common.timeutils import month_range
    from cascade.features.backfill import snapshots_path

    last = end + timedelta(minutes=settings.prediction.scoring_window_min)
    months = month_range(start.strftime("%Y-%m"), last.strftime("%Y-%m"))
    paths = [snapshots_path(settings.data_path, month) for month in months]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"no backfill for {missing}: run `cascade features backfill`")
    columns = [*KEY, "max_source_time", *FEATURE_NAMES]
    return pd.concat([pd.read_parquet(path, columns=columns) for path in paths], ignore_index=True)


def run_parity(settings: Any, sim_run_id: str) -> ParityReport:
    """Compare a finished sim run's stored predictions with the batch backfill of its window."""
    from datetime import timedelta

    from cascade.common.db import connect
    from cascade.stream.sim_runs import ACTIVE_STATUSES, get_run

    with connect(settings.postgres) as connection:
        run = get_run(connection, sim_run_id)
        if run is None:
            raise LookupError(f"no sim run {sim_run_id}")
        if run.status in ACTIVE_STATUSES or run.sim_end is None:
            raise ValueError(f"sim run {sim_run_id} is {run.status}: compare a finished run")
        stream = stored_frame(connection, sim_run_id, settings.registry.champion_alias)
    tick = timedelta(minutes=settings.events.clock_tick_min)
    return compare(
        batch_frame(settings, run.sim_start, run.sim_end), stream, run.sim_start, run.sim_end - tick
    )
