"""Leakage guards that run with the data, not only in tests (chapter 04 section 10).

The unit tests prove the engine cannot read the future on random streams. These checks repeat the
cheapest of those promises on every real snapshot table before it is written, because a table that
breaks golden rule 1 would train a model that looks excellent and is useless live: such a result
must stop the pipeline, never be discovered later in a paper figure.
"""

from __future__ import annotations

from typing import Any


class PointInTimeError(ValueError):
    """A snapshot table holds a row that read something from after its own snapshot time."""


def assert_point_in_time(frame: Any, scoring_window_min: int) -> None:
    """Raise ``PointInTimeError`` unless every row is inside the point-in-time rules.

    * ``max_source_time <= snapshot_time``: nothing read was available after the snapshot;
    * ``snapshot_time <= sched_dep_utc``: no flight is scored after it was due to leave;
    * ``0 <= horizon_min <= scoring_window_min``: the scoring window of chapter 04 section 1.
    """
    if len(frame) == 0:
        return
    problems = {
        "max_source_time > snapshot_time": int(
            (frame["max_source_time"] > frame["snapshot_time"]).sum()
        ),
        "snapshot_time > sched_dep_utc": int(
            (frame["snapshot_time"] > frame["sched_dep_utc"]).sum()
        ),
        "horizon outside the scoring window": int(
            ((frame["horizon_min"] < 0) | (frame["horizon_min"] > scoring_window_min)).sum()
        ),
    }
    broken = {name: count for name, count in problems.items() if count}
    if broken:
        raise PointInTimeError(f"{len(frame)} snapshots checked, violations: {broken}")
