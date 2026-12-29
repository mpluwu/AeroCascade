"""Historical statistics as the engine reads them (chapter 04 section 8).

``MonthlyStats`` serves the tables ``cascade features stats`` writes: one set per month M, built
only from flights before M whose source event was available before M. A snapshot reads the set of
the month that contains its ``snapshot_time``, so the stats it sees were knowable at the start of
that month (``available_at``), which keeps them inside the point-in-time rule.

Lookups fall back along the parent chain the stats job also uses for smoothing: a route, then its
origin (``UA|SFO|*``), then the carrier (``UA|*|*``); an origin hour (``SFO|07``), then the origin
(``SFO|*``), then all origins (``*|*``). A month with no tables gives the documented fallbacks:
NaN features, the default minimum turn and no padding.

``TableStats`` holds hand-filled tables for tests, such as the paddings of the worked examples.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

NAN = math.nan
ALL = "*"


class StatsProvider(Protocol):
    """What the engine asks of the statistics for one snapshot."""

    def min_turn_min(self, airport: str, as_of: datetime) -> float:
        """Minimum turn time at an airport, for slack (never missing: a fallback exists)."""
        ...

    def padding_min(self, route_key: str, as_of: datetime) -> float | None:
        """Schedule padding of a route; ``None`` when unknown."""
        ...

    def features(
        self, route_key: str, origin: str, local_hour: int, as_of: datetime
    ) -> dict[str, float]:
        """The five statistic features of the stats group."""
        ...

    def available_at(self, as_of: datetime) -> datetime | None:
        """When the statistics read at ``as_of`` became known, for ``max_source_time``."""
        ...


@dataclass(frozen=True)
class TableStats:
    """Statistics from in-memory tables; empty tables give the documented fallbacks."""

    min_turn_default_min: float
    min_turn: Mapping[str, float] = field(default_factory=dict)
    padding: Mapping[str, float] = field(default_factory=dict)

    def min_turn_min(self, airport: str, as_of: datetime) -> float:
        """Return the airport's minimum turn, or the configured default."""
        return self.min_turn.get(airport, self.min_turn_default_min)

    def padding_min(self, route_key: str, as_of: datetime) -> float | None:
        """Return the route's padding, or ``None``."""
        return self.padding.get(route_key)

    def features(
        self, route_key: str, origin: str, local_hour: int, as_of: datetime
    ) -> dict[str, float]:
        """Return the statistic features; rates are NaN because these tables hold none."""
        padding = self.padding.get(route_key)
        return {
            "route_del15_rate_12m": NAN,
            "route_dep_delay_p75_12m": NAN,
            "origin_hour_del15_rate_12m": NAN,
            "route_padding_min": NAN if padding is None else padding,
            "origin_min_turn_min": self.min_turn_min(origin, as_of),
        }

    def available_at(self, as_of: datetime) -> datetime | None:
        """Hand-filled tables carry no time of their own."""
        return None


def route_parents(route_key: str) -> list[str]:
    """Return a route key and its parents: ``UA|SFO|ORD``, ``UA|SFO|*``, ``UA|*|*``."""
    carrier, origin, _ = route_key.split("|")
    return [route_key, f"{carrier}|{origin}|{ALL}", f"{carrier}|{ALL}|{ALL}"]


def origin_hour_key(origin: str, hour: int) -> str:
    """Return the origin-hour key of chapter 04 section 11, for example ``SFO|07``."""
    return f"{origin}|{hour:02d}"


def origin_hour_parents(origin: str, hour: int) -> list[str]:
    """Return an origin hour and its parents: ``SFO|07``, ``SFO|*``, ``*|*``."""
    return [origin_hour_key(origin, hour), f"{origin}|{ALL}", f"{ALL}|{ALL}"]


def _first(table: Mapping[str, float], keys: Sequence[str]) -> float | None:
    """Return the value of the first key present, walking up the parent chain."""
    for key in keys:
        value = table.get(key)
        if value is not None and not math.isnan(value):
            return value
    return None


@dataclass(frozen=True)
class StatsMonth:
    """One month's tables, keyed as written by the stats job."""

    route_rate: Mapping[str, float]
    route_p75: Mapping[str, float]
    origin_hour_rate: Mapping[str, float]
    padding: Mapping[str, float]
    min_turn: Mapping[str, float]
    available_at: datetime


@dataclass(frozen=True)
class MonthlyStats:
    """Statistics by month; a snapshot reads the month that contains it."""

    months: Mapping[str, StatsMonth]
    min_turn_default_min: float

    def _month(self, as_of: datetime) -> StatsMonth | None:
        return self.months.get(as_of.astimezone(UTC).strftime("%Y-%m"))

    def min_turn_min(self, airport: str, as_of: datetime) -> float:
        """Return the airport's minimum turn for that month, or the configured default."""
        month = self._month(as_of)
        value = None if month is None else month.min_turn.get(airport)
        return self.min_turn_default_min if value is None else value

    def padding_min(self, route_key: str, as_of: datetime) -> float | None:
        """Return the route's padding, falling back to the carrier median, else ``None``."""
        month = self._month(as_of)
        if month is None:
            return None
        carrier = route_key.split("|")[0]
        return _first(month.padding, [route_key, f"{carrier}|{ALL}|{ALL}"])

    def features(
        self, route_key: str, origin: str, local_hour: int, as_of: datetime
    ) -> dict[str, float]:
        """Return the five statistic features, each walking its parent chain."""
        month = self._month(as_of)
        if month is None:
            return TableStats(self.min_turn_default_min).features(
                route_key, origin, local_hour, as_of
            )
        rate = _first(month.route_rate, route_parents(route_key))
        p75 = _first(month.route_p75, route_parents(route_key))
        hour_rate = _first(month.origin_hour_rate, origin_hour_parents(origin, local_hour))
        padding = self.padding_min(route_key, as_of)
        return {
            "route_del15_rate_12m": NAN if rate is None else rate,
            "route_dep_delay_p75_12m": NAN if p75 is None else p75,
            "origin_hour_del15_rate_12m": NAN if hour_rate is None else hour_rate,
            "route_padding_min": NAN if padding is None else padding,
            "origin_min_turn_min": self.min_turn_min(origin, as_of),
        }

    def available_at(self, as_of: datetime) -> datetime | None:
        """Return the start of the month whose tables were read, or ``None`` if there were none."""
        month = self._month(as_of)
        return None if month is None else month.available_at
