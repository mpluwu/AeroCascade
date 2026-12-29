"""Per-station weather state and the weather features of one airport as of T (chapter 04 section 6).

Observations arrive in ``available_at`` order, so a station's history is an append-only list and
"the latest report available at T" is a binary search. A report older than
``features.metar_max_age_min`` describes weather that may be gone, so every feature except its age
is then NaN: an old "clear" must not pass for current conditions.

The 3-hour features (T3.3) look at every report of the last ``features.weather_lookback_hours``; the
newest one in that window is the latest report, so the window's stamps never exceed its stamp.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

NAN = math.nan


@dataclass(frozen=True, slots=True)
class MetarObs:
    """The fields of one report the features use, with its availability stamp."""

    available_at: datetime
    obs_time: datetime
    vis_sm: float
    ceiling_ft: float
    wind_kt: float
    gust_kt: float
    fltcat: float
    wx_ts: int
    wx_fog: int
    wx_snow: int
    wx_freezing: int
    wx_rain: int
    temp_c: float
    dewpoint_c: float


def _number(value: Any) -> float:
    """Read an optional number from a payload; ``None`` becomes NaN."""
    return NAN if value is None else float(value)


def obs_from_payload(
    payload: dict[str, Any], available_at: datetime, obs_time: datetime
) -> MetarObs:
    """Build an observation from a ``METAR_OBSERVED`` payload."""
    return MetarObs(
        available_at=available_at,
        obs_time=obs_time,
        vis_sm=_number(payload.get("vis_sm")),
        ceiling_ft=_number(payload.get("ceiling_ft")),
        wind_kt=_number(payload.get("wind_kt")),
        gust_kt=_number(payload.get("gust_kt")),
        fltcat=_number(payload.get("fltcat")),
        wx_ts=int(payload.get("wx_ts") or 0),
        wx_fog=int(payload.get("wx_fog") or 0),
        wx_snow=int(payload.get("wx_snow") or 0),
        wx_freezing=int(payload.get("wx_freezing") or 0),
        wx_rain=int(payload.get("wx_rain") or 0),
        temp_c=_number(payload.get("temp_c")),
        dewpoint_c=_number(payload.get("dewpoint_c")),
    )


@dataclass
class StationWeather:
    """One station's reports in ``available_at`` order."""

    reports: list[MetarObs] = field(default_factory=list)

    def add(self, obs: MetarObs) -> None:
        """Append a report; one that arrives out of order is inserted in place."""
        if self.reports and obs.available_at < self.reports[-1].available_at:
            index = bisect_right(self.reports, obs.available_at, key=lambda r: r.available_at)
            self.reports.insert(index, obs)
        else:
            self.reports.append(obs)

    def latest(self, as_of: datetime) -> MetarObs | None:
        """Return the newest report with ``available_at <= as_of``."""
        index = bisect_right(self.reports, as_of, key=lambda r: r.available_at)
        return self.reports[index - 1] if index else None

    def between(self, start: datetime, end: datetime) -> list[MetarObs]:
        """Return the reports with ``start < available_at <= end``."""
        low = bisect_right(self.reports, start, key=lambda r: r.available_at)
        high = bisect_right(self.reports, end, key=lambda r: r.available_at)
        return self.reports[low:high]

    def evict_before(self, cutoff: datetime) -> None:
        """Forget reports older than ``cutoff`` but always keep the newest one."""
        index = bisect_right(self.reports, cutoff, key=lambda r: r.available_at)
        if index >= len(self.reports):
            index = len(self.reports) - 1
        if index > 0:
            del self.reports[:index]


def _worst(values: list[float], pick: str) -> float:
    """Return the min or max of the values that are not NaN; NaN when none is."""
    known = [value for value in values if not math.isnan(value)]
    if not known:
        return NAN
    return min(known) if pick == "min" else max(known)


def weather_features(
    prefix: str,
    station: StationWeather | None,
    as_of: datetime,
    max_age: timedelta,
    lookback: timedelta = timedelta(hours=3),
) -> tuple[dict[str, float], datetime | None]:
    """Return one airport's 16 weather features and the latest stamp read, if any.

    The 3-hour features summarise reports with ``available_at`` in ``(T - lookback, T]``: the lowest
    visibility and ceiling and the worst flight category, so a fog patch that lifted twenty minutes
    ago is still visible to the model. They follow the latest report's age rule like the rest.
    """
    names = (
        "vis_sm",
        "ceiling_ft",
        "wind_kt",
        "gust_kt",
        "fltcat",
        "wx_ts",
        "wx_fog",
        "wx_snow",
        "wx_freezing",
        "wx_rain",
        "temp_c",
        "dewpt_spread_c",
        "vis_min_3h",
        "ceiling_min_3h",
        "fltcat_max_3h",
        "metar_age_min",
    )
    features = {f"{prefix}_{name}": NAN for name in names}
    obs = station.latest(as_of) if station is not None else None
    if obs is None:
        return features, None
    age = as_of - obs.obs_time
    features[f"{prefix}_metar_age_min"] = age.total_seconds() / 60.0
    if age > max_age:
        return features, obs.available_at
    features.update(
        {
            f"{prefix}_vis_sm": obs.vis_sm,
            f"{prefix}_ceiling_ft": obs.ceiling_ft,
            f"{prefix}_wind_kt": obs.wind_kt,
            f"{prefix}_gust_kt": obs.gust_kt,
            f"{prefix}_fltcat": obs.fltcat,
            f"{prefix}_wx_ts": float(obs.wx_ts),
            f"{prefix}_wx_fog": float(obs.wx_fog),
            f"{prefix}_wx_snow": float(obs.wx_snow),
            f"{prefix}_wx_freezing": float(obs.wx_freezing),
            f"{prefix}_wx_rain": float(obs.wx_rain),
            f"{prefix}_temp_c": obs.temp_c,
            f"{prefix}_dewpt_spread_c": obs.temp_c - obs.dewpoint_c,
        }
    )
    assert station is not None
    recent = station.between(as_of - lookback, as_of)
    features.update(
        {
            f"{prefix}_vis_min_3h": _worst([r.vis_sm for r in recent], "min"),
            f"{prefix}_ceiling_min_3h": _worst([r.ceiling_ft for r in recent], "min"),
            f"{prefix}_fltcat_max_3h": _worst([r.fltcat for r in recent], "max"),
        }
    )
    return features, obs.available_at
