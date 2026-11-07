"""Schedule and calendar features, known when the schedule is published (chapter 04 section 4 A).

Local hour, weekday and month come from the scheduled departure in the origin's time zone: crews and
airports run on local time, so 07:00 means a morning bank whatever the UTC offset (golden rule 3
allows local time for exactly this). The holiday window needs the ``holidays`` package and arrives
with T3.3; until then it is NaN.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from datetime import datetime
from functools import lru_cache
from zoneinfo import ZoneInfo

from cascade.rotation.chains import Leg

NAN = math.nan


@lru_cache(maxsize=512)
def _zone(name: str) -> ZoneInfo:
    """Return a cached time zone; there are only a few hundred airports."""
    return ZoneInfo(name)


def calendar_features(leg: Leg, as_of: datetime, hubs: Collection[str]) -> dict[str, float | str]:
    """Return the schedule group's features except the rotation-dependent ones."""
    local = leg.sched_dep.astimezone(_zone(leg.origin_tz))
    return {
        "horizon_min": (leg.sched_dep - as_of).total_seconds() // 60,
        "sched_dep_hour_local": float(local.hour),
        "sched_dep_dow_local": float(local.weekday()),
        "sched_dep_month": float(local.month),
        "is_holiday_window": NAN,
        "sched_block_min": leg.sched_block_min,
        "distance_mi": NAN if leg.distance_mi is None else leg.distance_mi,
        "origin": leg.origin,
        "dest": leg.dest,
        "carrier": leg.carrier,
        "origin_is_hub": float(leg.origin in hubs),
        "dest_is_hub": float(leg.dest in hubs),
    }


def local_hour(leg: Leg) -> int:
    """Return the origin-local hour of the scheduled departure."""
    return leg.sched_dep.astimezone(_zone(leg.origin_tz)).hour
