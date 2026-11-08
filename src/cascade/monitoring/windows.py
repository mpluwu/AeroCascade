"""Tumbling windows of simulated time and the rule for when a window is complete (chapter 07 §4).

A window is a half-open span ``[start, end)`` of ``snapshot_time``. Windows are aligned to whole
multiples of their length counted from midnight UTC, shifted by an offset: with 24-hour windows and
an offset of 8 hours every window runs 08:00 to 08:00 UTC, so the same window means the same thing
in every sim run, and a run that starts mid-window simply has a partial first window.

Two clocks decide what can be computed:

* *closed*: the sim clock has passed ``end``, so every snapshot of the window has been taken and
  scored. Drift and data quality need nothing more.
* *complete*: the sim clock has also passed ``end + prediction.scoring_window_min`` (the last
  snapshot of the window is for a flight leaving at most that much later), and labels exist for at
  least ``monitoring.label_completeness`` of the window's non-cancelled flights. Only then is
  performance computed, because a window scored on its first labels would be biased towards
  flights that left on time: a delayed flight's label arrives late by definition.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from cascade.common.timeutils import to_iso_utc


@dataclass(frozen=True, order=True)
class Window:
    """One tumbling window ``[start, end)`` of simulated UTC time."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("window bounds must be timezone-aware UTC")
        if self.end <= self.start:
            raise ValueError(f"empty window {self.start} .. {self.end}")

    @property
    def key(self) -> str:
        """A stable text form, used in report names and seeds: ``2026-07-15T08:00:00Z``."""
        return to_iso_utc(self.start)

    def is_closed(self, sim_now: datetime) -> bool:
        """Whether every snapshot of the window has been taken."""
        return sim_now >= self.end

    def labels_due(self, sim_now: datetime, scoring_window_min: int) -> bool:
        """Whether every flight of the window was due to leave by now (labels can be complete)."""
        return sim_now >= self.end + timedelta(minutes=scoring_window_min)


def window_start(moment: datetime, hours: int, offset_hours: int = 0) -> datetime:
    """Return the start of the window holding ``moment``."""
    if moment.tzinfo is None:
        raise ValueError("moment must be timezone-aware")
    if not 0 < hours <= 24 or 24 % hours:
        raise ValueError(f"window_hours must divide 24, got {hours}")
    utc = moment.astimezone(UTC)
    anchor = datetime(utc.year, utc.month, utc.day, tzinfo=UTC) + timedelta(
        hours=offset_hours % hours
    )
    if anchor > utc:
        anchor -= timedelta(hours=hours)
    steps = (utc - anchor) // timedelta(hours=hours)
    return anchor + steps * timedelta(hours=hours)


def windows_between(
    first: datetime, last: datetime, hours: int, offset_hours: int = 0
) -> Iterator[Window]:
    """Yield every window that holds an instant of ``[first, last)``, in order."""
    if last <= first:
        return
    start = window_start(first, hours, offset_hours)
    step = timedelta(hours=hours)
    while start < last:
        yield Window(start, start + step)
        start += step


def label_share(flights: int, labelled: int) -> float:
    """Share of a window's non-cancelled flights that have a label; 1.0 for an empty window."""
    if flights < 0 or labelled < 0 or labelled > flights:
        raise ValueError(f"bad counts: {labelled} labelled of {flights}")
    return 1.0 if flights == 0 else labelled / flights


def is_complete(
    window: Window,
    sim_now: datetime,
    *,
    scoring_window_min: int,
    flights: int,
    labelled: int,
    label_completeness: float,
) -> bool:
    """Whether performance may be computed for ``window`` (the module docstring's two rules)."""
    return window.labels_due(sim_now, scoring_window_min) and (
        label_share(flights, labelled) >= label_completeness
    )
