"""The one place a feature vector is built (chapter 04 section 9, golden rule 4).

Batch backfill, the streaming processor and the what-if API all call ``assemble_feature_vector``
with a ``FeatureContext``. Each group's function also reports the availability stamp of every record
it read; the context's tracker keeps the latest, which becomes the snapshot's ``max_source_time``.
That number is what the point-in-time tests check (golden rule 1).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from cascade.features.calendar import calendar_features, local_hour
from cascade.features.congestion import AirportTraffic, congestion_features
from cascade.features.rotation import rotation_features
from cascade.features.schema import FEATURE_NAMES
from cascade.features.stats import StatsProvider
from cascade.features.weather import StationWeather, weather_features
from cascade.rotation.chains import Leg

FeatureValue = float | int | str | None


@dataclass
class SourceTracker:
    """Keeps the latest availability stamp of everything a snapshot read."""

    latest: datetime

    def read(self, stamps: Iterable[datetime | None]) -> None:
        """Record stamps; ``None`` means nothing was read."""
        for stamp in stamps:
            if stamp is not None and stamp > self.latest:
                self.latest = stamp


@dataclass
class FeatureContext:
    """Everything one snapshot may read, as of ``as_of``."""

    leg: Leg
    as_of: datetime
    chain: Sequence[Leg]
    origin_weather: StationWeather | None
    dest_weather: StationWeather | None
    stats: StatsProvider
    hubs: Collection[str]
    metar_max_age: timedelta
    origin_traffic: AirportTraffic | None = None
    dest_traffic: AirportTraffic | None = None
    overdue_lookback: timedelta = timedelta(minutes=120)
    weather_lookback: timedelta = timedelta(hours=3)
    holiday_window_days: int = 2
    tracker: SourceTracker = field(init=False)

    def __post_init__(self) -> None:
        self.tracker = SourceTracker(self.leg.scheduled_at)


def assemble_feature_vector(ctx: FeatureContext) -> dict[str, FeatureValue]:
    """Return the feature vector in schema order and record what it read in ``ctx.tracker``."""
    values: dict[str, FeatureValue] = {}
    values.update(calendar_features(ctx.leg, ctx.as_of, ctx.hubs, ctx.holiday_window_days))
    rotation, rotation_sources = rotation_features(ctx.leg, ctx.chain, ctx.as_of, ctx.stats)
    values.update(rotation)
    ctx.tracker.read(rotation_sources)
    ctx.tracker.read(leg.scheduled_at for leg in ctx.chain)
    for prefix, station in (("o", ctx.origin_weather), ("d", ctx.dest_weather)):
        weather, stamp = weather_features(
            prefix, station, ctx.as_of, ctx.metar_max_age, ctx.weather_lookback
        )
        values.update(weather)
        ctx.tracker.read([stamp])
    congestion, congestion_sources = congestion_features(
        ctx.origin_traffic, ctx.dest_traffic, ctx.as_of, ctx.overdue_lookback
    )
    values.update(congestion)
    ctx.tracker.read(congestion_sources)
    values.update(
        ctx.stats.features(ctx.leg.route_key, ctx.leg.origin, local_hour(ctx.leg), ctx.as_of)
    )
    ctx.tracker.read([ctx.stats.available_at(ctx.as_of)])
    return {name: values[name] for name in FEATURE_NAMES}
