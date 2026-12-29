"""Airport congestion as of T, from in-scope flights only (chapter 04 section 7).

Each airport keeps what happened there, in ``available_at`` order:

* ``departures``: one entry per gate-out (``FLIGHT_OUT``), with its delay and whether it was a
  15-minute delay; ``arrivals``: one entry per gate-in (``FLIGHT_IN``), with its arrival delay;
* ``scheduled_out`` and ``scheduled_in``: the legs leaving and reaching it, ordered by scheduled
  departure or arrival, so "what is due in the next hour" and "what is overdue" are slices.

Windows are half-open on the left, ``(T - 60 min, T]``, and every record read is checked against T,
so a function call on a state that already holds later events still answers "as of T". The window
lengths are part of the feature names (``_60m``, ``_120m``); only the overdue look-back is a
setting (``features.overdue_lookback_min``).

The gate-out and gate-in payloads carry origin and destination, so a flight whose schedule event
fell before the warm-up still counts in the queues.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right, insort
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Protocol, TypeVar

from cascade.rotation.chains import Leg

NAN = math.nan
WINDOW_60 = timedelta(minutes=60)
WINDOW_120 = timedelta(minutes=120)

CONGESTION_FEATURES = (
    "o_dep_delay_mean_60m",
    "o_dep_del15_share_120m",
    "o_departures_60m",
    "o_sched_deps_next_60m",
    "o_overdue_deps_now",
    "d_arr_delay_mean_60m",
    "d_overdue_arrs_now",
    "d_sched_arrs_next_60m",
)


@dataclass(frozen=True, slots=True)
class Departure:
    """One gate-out at the airport."""

    available_at: datetime
    delay_min: float
    del15: bool


@dataclass(frozen=True, slots=True)
class Arrival:
    """One gate-in at the airport."""

    available_at: datetime
    delay_min: float | None


def _scheduled_dep(leg: Leg) -> tuple[datetime, str]:
    return (leg.sched_dep, leg.flight_id)


def _scheduled_arr(leg: Leg) -> tuple[datetime, str]:
    return (leg.sched_arr, leg.flight_id)


@dataclass
class AirportTraffic:
    """One airport's queues; events are appended as they are applied."""

    departures: list[Departure] = field(default_factory=list)
    arrivals: list[Arrival] = field(default_factory=list)
    scheduled_out: list[Leg] = field(default_factory=list)
    scheduled_in: list[Leg] = field(default_factory=list)

    def add_departure(self, departure: Departure) -> None:
        """Record a gate-out; out-of-order input is inserted in place."""
        insort(self.departures, departure, key=lambda d: d.available_at)

    def add_arrival(self, arrival: Arrival) -> None:
        """Record a gate-in; out-of-order input is inserted in place."""
        insort(self.arrivals, arrival, key=lambda a: a.available_at)

    def add_scheduled_out(self, leg: Leg) -> None:
        """Index a leg that leaves this airport."""
        insort(self.scheduled_out, leg, key=_scheduled_dep)

    def add_scheduled_in(self, leg: Leg) -> None:
        """Index a leg that lands at this airport."""
        insort(self.scheduled_in, leg, key=_scheduled_arr)

    def evict_before(self, cutoff: datetime) -> None:
        """Forget events and schedules older than ``cutoff``; no window reaches that far back."""
        del self.departures[: bisect_left(self.departures, cutoff, key=lambda d: d.available_at)]
        del self.arrivals[: bisect_left(self.arrivals, cutoff, key=lambda a: a.available_at)]
        del self.scheduled_out[: bisect_left(self.scheduled_out, cutoff, key=_departs)]
        del self.scheduled_in[: bisect_left(self.scheduled_in, cutoff, key=_arrives)]


class _Stamped(Protocol):
    @property
    def available_at(self) -> datetime: ...


_E = TypeVar("_E", bound=_Stamped)


def _window(items: Sequence[_E], start: datetime, end: datetime) -> Sequence[_E]:
    """Return the entries with ``start < available_at <= end``."""
    low = bisect_right(items, start, key=lambda item: item.available_at)
    high = bisect_right(items, end, key=lambda item: item.available_at)
    return items[low:high]


def _departs(leg: Leg) -> datetime:
    return leg.sched_dep


def _arrives(leg: Leg) -> datetime:
    return leg.sched_arr


def _known_cancelled(leg: Leg, as_of: datetime) -> bool:
    return leg.cancelled_at is not None and leg.cancelled_at <= as_of


def _known_diverted(leg: Leg, as_of: datetime) -> bool:
    return leg.diverted_at is not None and leg.diverted_at <= as_of


def origin_features(
    traffic: AirportTraffic | None, as_of: datetime, overdue_lookback: timedelta
) -> tuple[dict[str, float], list[datetime]]:
    """Return the five ``o_`` congestion features and the stamps of the records read."""
    if traffic is None:
        return {name: NAN for name in CONGESTION_FEATURES if name.startswith("o_")}, []
    sources: list[datetime] = []
    last_hour = _window(traffic.departures, as_of - WINDOW_60, as_of)
    two_hours = _window(traffic.departures, as_of - WINDOW_120, as_of)
    sources.extend(d.available_at for d in two_hours)
    next_hour = [
        leg
        for leg in _slice(traffic.scheduled_out, as_of, as_of + WINDOW_60, _departs)
        if leg.scheduled_at <= as_of and not _known_cancelled(leg, as_of)
    ]
    overdue = [
        leg
        for leg in _slice(traffic.scheduled_out, as_of - overdue_lookback, as_of, _departs)
        if leg.scheduled_at <= as_of
        and not leg.departed_by(as_of)
        and not _known_cancelled(leg, as_of)
    ]
    sources.extend(leg.scheduled_at for leg in (*next_hour, *overdue))
    features = {
        "o_dep_delay_mean_60m": _mean(d.delay_min for d in last_hour),
        "o_dep_del15_share_120m": _mean(float(d.del15) for d in two_hours),
        "o_departures_60m": float(len(last_hour)),
        "o_sched_deps_next_60m": float(len(next_hour)),
        "o_overdue_deps_now": float(len(overdue)),
    }
    return features, sources


def destination_features(
    traffic: AirportTraffic | None, as_of: datetime, overdue_lookback: timedelta
) -> tuple[dict[str, float], list[datetime]]:
    """Return the three ``d_`` congestion features and the stamps of the records read."""
    if traffic is None:
        return {name: NAN for name in CONGESTION_FEATURES if name.startswith("d_")}, []
    last_hour = _window(traffic.arrivals, as_of - WINDOW_60, as_of)
    next_hour = [
        leg
        for leg in _slice(traffic.scheduled_in, as_of, as_of + WINDOW_60, _arrives)
        if leg.scheduled_at <= as_of
    ]
    overdue = [
        leg
        for leg in _slice(traffic.scheduled_in, as_of - overdue_lookback, as_of, _arrives)
        if leg.scheduled_at <= as_of
        and not leg.arrived_by(as_of)
        and not _known_cancelled(leg, as_of)
        and not _known_diverted(leg, as_of)
    ]
    sources = [a.available_at for a in last_hour]
    sources.extend(leg.scheduled_at for leg in (*next_hour, *overdue))
    features = {
        "d_arr_delay_mean_60m": _mean(a.delay_min for a in last_hour if a.delay_min is not None),
        "d_overdue_arrs_now": float(len(overdue)),
        "d_sched_arrs_next_60m": float(len(next_hour)),
    }
    return features, sources


def _slice(
    legs: Sequence[Leg], start: datetime, end: datetime, by_time: Callable[[Leg], datetime]
) -> Sequence[Leg]:
    """Return the legs whose scheduled time (``by_time``) is in ``(start, end]``."""
    low = bisect_right(legs, start, key=by_time)
    high = bisect_right(legs, end, key=by_time)
    return legs[low:high]


def _mean(values: Iterable[float]) -> float:
    """Return the mean, or NaN for no values."""
    items = list(values)
    return sum(items) / len(items) if items else NAN


def congestion_features(
    origin: AirportTraffic | None,
    dest: AirportTraffic | None,
    as_of: datetime,
    overdue_lookback: timedelta,
) -> tuple[dict[str, float], list[datetime]]:
    """Return the eight congestion features in schema order and every stamp read."""
    o_features, o_sources = origin_features(origin, as_of, overdue_lookback)
    d_features, d_sources = destination_features(dest, as_of, overdue_lookback)
    merged = {**o_features, **d_features}
    return {name: merged[name] for name in CONGESTION_FEATURES}, [*o_sources, *d_sources]
