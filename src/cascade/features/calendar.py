"""Schedule and calendar features, known when the schedule is published (chapter 04 section 4 A).

Local hour, weekday and month come from the scheduled departure in the origin's time zone: crews and
airports run on local time, so 07:00 means a morning bank whatever the UTC offset (golden rule 3
allows local time for exactly this).

``is_holiday_window`` is 1 within ``features.holiday_window_days`` of a US federal holiday or its
observed day (the ``holidays`` package), on the origin-local date: travel peaks around holidays,
and a calendar is known years ahead, so this reads nothing from the future.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from datetime import date, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from cascade.rotation.chains import Leg

NAN = math.nan


@lru_cache(maxsize=512)
def _zone(name: str) -> ZoneInfo:
    """Return a cached time zone; there are only a few hundred airports."""
    return ZoneInfo(name)


@lru_cache(maxsize=64)
def holiday_window_dates(year: int, window_days: int) -> frozenset[date]:
    """Return every date of ``year`` within ``window_days`` of a US federal holiday."""
    import holidays

    days = holidays.country_holidays("US", years=[year - 1, year, year + 1])
    near = {
        holiday + timedelta(days=offset)
        for holiday in days
        for offset in range(-window_days, window_days + 1)
    }
    return frozenset(day for day in near if day.year == year)


def is_holiday_window(day: date, window_days: int) -> float:
    """Return 1.0 if ``day`` is within the window of a holiday, else 0.0."""
    return float(day in holiday_window_dates(day.year, window_days))


def calendar_features(
    leg: Leg, as_of: datetime, hubs: Collection[str], holiday_window_days: int = 2
) -> dict[str, float | str]:
    """Return the schedule group's features except the rotation-dependent ones."""
    local = leg.sched_dep.astimezone(_zone(leg.origin_tz))
    return {
        "horizon_min": (leg.sched_dep - as_of).total_seconds() // 60,
        "sched_dep_hour_local": float(local.hour),
        "sched_dep_dow_local": float(local.weekday()),
        "sched_dep_month": float(local.month),
        "is_holiday_window": is_holiday_window(local.date(), holiday_window_days),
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
