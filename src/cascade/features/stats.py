"""Historical statistics as the engine reads them (chapter 04 section 8).

The monthly stats job arrives with T3.1. Until then ``TableStats`` with empty tables gives the
fallbacks the spec defines: the default minimum turn for every airport, no padding for propagation,
and NaN for every statistic feature except ``origin_min_turn_min``, whose fallback is the default.
Tests use filled tables to set the paddings of the worked examples.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

NAN = math.nan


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
        """Return the statistic features; rates stay NaN until T3.1 fills real tables."""
        padding = self.padding.get(route_key)
        return {
            "route_del15_rate_12m": NAN,
            "route_dep_delay_p75_12m": NAN,
            "origin_hour_del15_rate_12m": NAN,
            "route_padding_min": NAN if padding is None else padding,
            "origin_min_turn_min": self.min_turn_min(origin, as_of),
        }
