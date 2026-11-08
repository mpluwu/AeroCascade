"""One airport's state as of T: the weather and congestion groups without prefixes (04 §11).

A flight's snapshot reads its origin's weather and departure queues as ``o_*`` and its
destination's weather and arrival queues as ``d_*``. The dashboard and the what-if API instead ask
about an airport: "what is the weather at SFO and how late are its departures now?". That answer is
``airport_state``, the Feast feature view the processor pushes every ``feast.push_interval_min``
simulated minutes.

It is computed by calling the very functions that build a snapshot (``weather_features``,
``origin_features``, ``destination_features``) and dropping the prefix, so the value Feast serves
for SFO at T is, by construction, the ``o_*`` value a flight leaving SFO at T would get (golden
rule 4; ``test_airport_state.py`` checks it). Nothing here is a model input: models only ever see
the vector inside the scoring request (ADR-003).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from cascade.features.congestion import AirportTraffic, destination_features, origin_features
from cascade.features.schema import WEATHER_FIELDS
from cascade.features.weather import StationWeather, weather_features

AIRPORT_CONGESTION_FIELDS: tuple[str, ...] = (
    "dep_delay_mean_60m",
    "dep_del15_share_120m",
    "departures_60m",
    "sched_deps_next_60m",
    "overdue_deps_now",
    "arr_delay_mean_60m",
    "overdue_arrs_now",
    "sched_arrs_next_60m",
)
AIRPORT_STATE_FIELDS: tuple[str, ...] = (*WEATHER_FIELDS, *AIRPORT_CONGESTION_FIELDS)
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class AirportState:
    """The 24 unprefixed weather and congestion values of one airport at one moment.

    ``max_source_time`` is the latest ``available_at`` of every record read, as for a snapshot, so
    the same point-in-time check applies; ``None`` means nothing at all was known about the airport.
    """

    airport: str
    as_of: datetime
    values: dict[str, float]
    max_source_time: datetime | None


def _strip(prefix: str, values: dict[str, float]) -> dict[str, float]:
    return {name.removeprefix(f"{prefix}_"): value for name, value in values.items()}


def airport_state(
    airport: str,
    as_of: datetime,
    weather: StationWeather | None,
    traffic: AirportTraffic | None,
    *,
    metar_max_age: timedelta,
    weather_lookback: timedelta,
    overdue_lookback: timedelta,
) -> AirportState:
    """Return one airport's state as of ``as_of``, from the snapshot feature functions."""
    sources: list[datetime] = []
    weather_values, stamp = weather_features("o", weather, as_of, metar_max_age, weather_lookback)
    if stamp is not None:
        sources.append(stamp)
    departures, dep_sources = origin_features(traffic, as_of, overdue_lookback)
    arrivals, arr_sources = destination_features(traffic, as_of, overdue_lookback)
    sources.extend(dep_sources)
    sources.extend(arr_sources)
    merged = {
        **_strip("o", weather_values),
        **_strip("o", departures),
        **_strip("d", arrivals),
    }
    return AirportState(
        airport=airport,
        as_of=as_of,
        values={name: merged[name] for name in AIRPORT_STATE_FIELDS},
        max_source_time=max(sources) if sources else None,
    )


def first_boundary_at_or_after(moment: datetime, interval: timedelta) -> datetime:
    """Return the first multiple of ``interval`` since the Unix epoch that is not before ``moment``.

    Boundaries are fixed on the UTC clock (for 15 minutes: :00, :15, :30, :45), not counted from
    the first event, so batch and streaming runs that start at different moments still produce
    states at the same instants and can be compared row by row.
    """
    steps = -((_EPOCH - moment) // interval)
    return _EPOCH + steps * interval


def boundaries(start: datetime, end: datetime, interval: timedelta) -> Iterable[datetime]:
    """Yield the boundaries in ``[start, end)``."""
    current = first_boundary_at_or_after(start, interval)
    while current < end:
        yield current
        current += interval
