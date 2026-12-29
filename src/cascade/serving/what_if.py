"""Features of a hypothetical flight, for ``/what_if`` (chapter 06 section 4, golden rule 4).

A controller asks "what if UA flew SFO to ORD at 18:30 local, with its inbound 40 minutes late?".
There is no snapshot to look up, so the vector is built here, from the same parts the engine uses:

* the flight and its inbound become ``Leg`` objects, a synthetic one-leg chain that the engine's
  own ``chain_before`` links (or refuses, with the engine's reasons);
* ``assemble_feature_vector`` computes the schedule, calendar, rotation and propagation groups,
  with statistics read from Feast through ``MonthlyStats``, the class the engine reads;
* the weather and congestion groups come from Feast's ``airport_state``, which the processor
  computed with the snapshot functions (``cascade.features.airport_state``), prefixed back to
  ``o_*`` for the origin (weather and departures) and ``d_*`` for the destination (weather and
  arrivals).

**The clock.** In sim mode ``as_of`` defaults to the origin's latest pushed state, which is the sim
clock rounded down to ``feast.push_interval_min``; an explicit ``as_of`` may be later, and then the
state is up to that much older, which ``state_as_of`` shows. A state from after ``as_of`` would be
the future and one older than ``feast.airport_state_ttl_hours`` is stale: both are left out and
their features reported in ``partial_features``. Live mode (P1) reads the live project, which holds
weather but no flights, so congestion is always partial there.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from cascade.common.config import Settings
from cascade.common.timeutils import utc_now
from cascade.features.airport_state import AIRPORT_CONGESTION_FIELDS
from cascade.features.assemble import FeatureContext, FeatureValue, assemble_feature_vector
from cascade.features.calendar import local_hour
from cascade.features.schema import WEATHER_FIELDS
from cascade.features.stats import StatsProvider
from cascade.rotation.chains import Leg, chain_before
from cascade.serving.schemas import InboundLeg, WhatIfRequest

WHAT_IF_TAIL = "WHATIF"
UNKNOWN_AIRPORT = (
    "UNK"  # the inbound's origin is not asked for; its route falls back to the carrier
)
_ORIGIN_FIELDS = (*WEATHER_FIELDS, *AIRPORT_CONGESTION_FIELDS[:5])
_DEST_FIELDS = (*WEATHER_FIELDS, *AIRPORT_CONGESTION_FIELDS[5:])


class WhatIfError(ValueError):
    """The request cannot be scored as asked; the message says why (HTTP 422)."""


@dataclass(frozen=True)
class AirportSnapshot:
    """One airport's latest state from Feast: when it was computed, and its values."""

    as_of: datetime | None
    values: Mapping[str, float | None]


class WhatIfSource(Protocol):
    """Where airport states and statistics come from; Feast in the service, a dict in tests."""

    def states(self, airports: Sequence[str]) -> dict[str, AirportSnapshot]:
        """Return the latest state of each airport."""
        ...

    def stats(self, route_key: str, origin: str, local_hour: int, as_of: datetime) -> StatsProvider:
        """Return the statistics one flight reads."""
        ...


@dataclass(frozen=True)
class WhatIfFeatures:
    """The vector and what it was built from."""

    features: dict[str, FeatureValue]
    as_of: datetime
    horizon_min: int
    state_as_of: dict[str, datetime | None]
    partial_features: list[str]


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _zone(zones: Mapping[str, str], airport: str) -> str:
    zone = zones.get(airport)
    if zone is None:
        raise WhatIfError(f"unknown airport {airport!r}: not in the airport reference")
    return zone


def _clock(
    request: WhatIfRequest, states: Mapping[str, AirportSnapshot], now: datetime
) -> datetime:
    if request.as_of is not None:
        return request.as_of.astimezone(UTC)
    if request.mode == "live":
        return now
    stamps = [states[a].as_of for a in (request.origin, request.dest) if states[a].as_of]
    if not stamps:
        raise WhatIfError(
            "no airport state in the sim project: start a replay, or give as_of after "
            "`make feast-materialize`"
        )
    return max(stamp for stamp in stamps if stamp is not None)


def _inbound_leg(request: WhatIfRequest, inbound: InboundLeg, as_of: datetime) -> Leg:
    if inbound.sched_arr_utc is None:
        raise WhatIfError("inbound.sched_arr_utc is required when an inbound is given")
    sched_arr = inbound.sched_arr_utc.astimezone(UTC)
    sched_dep = (
        inbound.sched_dep_utc.astimezone(UTC)
        if inbound.sched_dep_utc is not None
        else sched_arr - timedelta(minutes=request.sched_block_min)
    )
    if sched_dep >= sched_arr:
        raise WhatIfError("inbound.sched_dep_utc must be before inbound.sched_arr_utc")
    leg = Leg(
        flight_id="what-if-inbound",
        carrier=request.carrier,
        flight_number="0",
        tail_number=WHAT_IF_TAIL,
        origin=UNKNOWN_AIRPORT,
        dest=request.origin,
        origin_tz="UTC",
        dest_tz="UTC",
        sched_dep=sched_dep,
        sched_arr=sched_arr,
        sched_block_min=(sched_arr - sched_dep).total_seconds() / 60,
        distance_mi=None,
        flight_date_local=sched_dep.date(),
        scheduled_at=min(as_of, sched_dep - timedelta(hours=24)),
    )
    if inbound.status in ("departed", "arrived"):
        if inbound.dep_delay_min is None:
            raise WhatIfError(f"inbound.dep_delay_min is required for status {inbound.status!r}")
        leg.out_at = as_of
        leg.act_out = sched_dep + timedelta(minutes=inbound.dep_delay_min)
        leg.dep_delay_min = inbound.dep_delay_min
    if inbound.status == "arrived":
        if inbound.arr_delay_min is None:
            raise WhatIfError("inbound.arr_delay_min is required for status 'arrived'")
        leg.in_at = as_of
        leg.act_in = sched_arr + timedelta(minutes=inbound.arr_delay_min)
        leg.arr_delay_min = inbound.arr_delay_min
    return leg


def what_if_features(
    request: WhatIfRequest,
    settings: Settings,
    zones: Mapping[str, str],
    source: WhatIfSource,
    now: datetime | None = None,
) -> WhatIfFeatures:
    """Build the feature vector of a what-if flight; ``WhatIfError`` if it cannot be scored."""
    origin_tz, dest_tz = _zone(zones, request.origin), _zone(zones, request.dest)
    local = request.sched_dep_local
    if local.tzinfo is None:
        local = local.replace(tzinfo=ZoneInfo(origin_tz))
    sched_dep = local.astimezone(UTC)
    states = source.states([request.origin, request.dest])
    as_of = _clock(request, states, now or utc_now())
    horizon = int((sched_dep - as_of) // timedelta(minutes=1))
    window = settings.prediction.scoring_window_min
    if not 0 <= horizon <= window:
        raise WhatIfError(
            f"scheduled departure is {horizon} min after as_of {as_of.isoformat()}; "
            f"the model scores 0 to {window} min ahead"
        )
    leg = Leg(
        flight_id="what-if",
        carrier=request.carrier,
        flight_number="0",
        tail_number=WHAT_IF_TAIL if request.inbound and request.inbound.status != "none" else None,
        origin=request.origin,
        dest=request.dest,
        origin_tz=origin_tz,
        dest_tz=dest_tz,
        sched_dep=sched_dep,
        sched_arr=sched_dep + timedelta(minutes=request.sched_block_min),
        sched_block_min=request.sched_block_min,
        distance_mi=None,
        flight_date_local=local.date(),
        scheduled_at=as_of,
    )
    chain: tuple[Leg, ...] = ()
    if leg.tail_number is not None:
        assert request.inbound is not None
        inbound = _inbound_leg(request, request.inbound, as_of)
        view = chain_before(
            [inbound, leg],
            1,
            as_of,
            timedelta(hours=settings.rotation.max_turn_hours),
            timedelta(hours=settings.rotation.chain_lookback_hours),
        )
        if not view.legs:
            raise WhatIfError(
                "the inbound does not link to this flight: its arrival must come before the "
                f"departure, within {settings.rotation.max_turn_hours} h, and depart within "
                f"{settings.rotation.chain_lookback_hours} h before it"
            )
        chain = view.legs
    stats = source.stats(leg.route_key, leg.origin, local_hour(leg), as_of)
    features = assemble_feature_vector(
        FeatureContext(
            leg=leg,
            as_of=as_of,
            chain=chain,
            origin_weather=None,
            dest_weather=None,
            stats=stats,
            hubs=frozenset(settings.scope.hubs),
            metar_max_age=timedelta(minutes=settings.features.metar_max_age_min),
            origin_traffic=None,
            dest_traffic=None,
            overdue_lookback=timedelta(minutes=settings.features.overdue_lookback_min),
            weather_lookback=timedelta(hours=settings.features.weather_lookback_hours),
            holiday_window_days=settings.features.holiday_window_days,
        )
    )
    ttl = timedelta(hours=settings.feast.airport_state_ttl_hours)
    used: dict[str, datetime | None] = {}
    for prefix, airport, fields in (
        ("o", request.origin, _ORIGIN_FIELDS),
        ("d", request.dest, _DEST_FIELDS),
    ):
        state = states[airport]
        fresh = state.as_of is not None and as_of - ttl <= state.as_of <= as_of
        used[airport] = state.as_of if fresh else None
        if not fresh:
            continue
        for name in fields:
            value = state.values.get(name)
            features[f"{prefix}_{name}"] = math.nan if value is None else float(value)
    partial = [name for name, value in features.items() if _missing(value)]
    return WhatIfFeatures(features, as_of, horizon, used, partial)


# --- Feast and the reference, as the service reads them ------------------------------------------


class FeastWhatIfSource:
    """Airport states and statistics from a Feast project, opened on first use."""

    def __init__(self, settings: Settings, mode: str) -> None:
        self._settings = settings
        self._mode = mode
        self._store: Any = None

    def _open(self) -> Any:
        if self._store is None:
            from cascade.featurestore import store as fs

            self._store = fs.open_store(self._settings, "live" if self._mode == "live" else "sim")
        return self._store

    def states(self, airports: Sequence[str]) -> dict[str, AirportSnapshot]:
        """Return the latest pushed state of each airport."""
        from cascade.features.airport_state import AIRPORT_STATE_FIELDS
        from cascade.featurestore import store as fs

        frame = fs.read_airport_states(self._open(), list(dict.fromkeys(airports)))
        snapshots: dict[str, AirportSnapshot] = {}
        for row in frame.to_dict("records"):
            stamp = row["event_timestamp"]
            stamp = None if stamp is None or stamp != stamp else stamp.to_pydatetime()
            values = {
                name: None if _missing(row[name]) else float(row[name])
                for name in AIRPORT_STATE_FIELDS
            }
            snapshots[str(row["airport"])] = AirportSnapshot(stamp, values)
        return snapshots

    def stats(self, route_key: str, origin: str, local_hour: int, as_of: datetime) -> StatsProvider:
        """Return the online statistics as a ``MonthlyStats`` for this flight's keys."""
        from cascade.featurestore import store as fs

        return fs.read_stats(
            self._open(),
            self._settings,
            route_key=route_key,
            origin=origin,
            local_hour=local_hour,
            as_of=as_of,
        )


def airport_zones(settings: Settings) -> dict[str, str]:
    """Return the IANA time zone of every airport in the reference (``data/reference``)."""
    import pandas as pd

    path = settings.data_path / "reference" / "airports.parquet"
    if not path.is_file():
        return {}
    frame = pd.read_parquet(path, columns=["airport", "tz"])
    return dict(zip(frame["airport"].astype(str), frame["tz"].astype(str), strict=True))
