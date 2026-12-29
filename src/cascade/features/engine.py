"""The feature engine: one state machine for batch backfill and streaming (chapter 03 section 5).

Events arrive in the log's total order. The engine handles them in groups that share one
``available_at`` value t:

1. fire pending triggers with ``trigger_time < t``. Everything available at or before their time is
   already applied, and nothing from t is, so each snapshot sees exactly its own past;
2. apply the group's events in sort-key order;
3. fire triggers at exactly t, plus the event triggers step 2 created (their snapshot time is t).

Triggers fire in ``(snapshot_time, flight_id, trigger)`` order. ``CLOCK_TICK`` is an empty group: it
moves time forward so triggers fire even when no data arrives, which matters only for how soon a
streaming snapshot appears, never for its content. That is why batch (no ticks) and streaming
(ticks) produce identical snapshots, which the parity test checks.

**Triggers.** A schedule registers one time trigger per horizon (``time:h120`` ...). After a leg's
gate departure, arrival or cancellation, the same aircraft's later legs inside the scoring window
are re-scored (``event:inbound_out``, ``event:inbound_in``, ``event:inbound_cancelled``): this is
how a delay is seen travelling down the rotation. A change of a station's flight category re-scores
the flights about to leave it (``event:metar_fltcat``). A flight's pending triggers are dropped once
its departure or cancellation is applied, so it is never scored after it left.

**Airport states.** An engine built with ``airport_states=True`` also records every airport's
unprefixed weather and congestion (``cascade.features.airport_state``) at fixed UTC boundaries every
``feast.push_interval_min`` minutes. They follow the snapshot rule exactly: a boundary b is computed
after every group with time <= b is applied and before any later one, and callers collect them with
``drain_airport_states``. The processor pushes them to Feast; the backfill writes them to Parquet,
the Feast batch source of the same view.

**Memory.** State older than any future snapshot can read is dropped as time advances, which keeps a
month-long run small and never changes a feature (see ``_evict``).
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from cascade.common.config import Settings
from cascade.common.timeutils import parse_utc
from cascade.events.schemas import EventEnvelope, EventType
from cascade.features.airport_state import AirportState, first_boundary_at_or_after
from cascade.features.airport_state import airport_state as compute_airport_state
from cascade.features.assemble import FeatureContext, FeatureValue, assemble_feature_vector
from cascade.features.congestion import WINDOW_120, AirportTraffic, Arrival, Departure
from cascade.features.schema import FEATURE_SCHEMA_VERSION
from cascade.features.stats import StatsProvider, TableStats
from cascade.features.weather import StationWeather, obs_from_payload
from cascade.rotation.chains import Leg, chain_before, later_legs, position_of

TRIGGER_INBOUND_OUT = "event:inbound_out"
TRIGGER_INBOUND_IN = "event:inbound_in"
TRIGGER_INBOUND_CANCELLED = "event:inbound_cancelled"
TRIGGER_METAR_FLTCAT = "event:metar_fltcat"
_EVICT_EVERY = timedelta(hours=1)
_EVICT_MARGIN = timedelta(hours=1)


class OutOfOrderEventError(ValueError):
    """An event arrived with an ``available_at`` earlier than time the engine already processed."""


def time_trigger(horizon_min: int) -> str:
    """Return the trigger name of a horizon, for example ``time:h120``."""
    return f"time:h{horizon_min}"


@dataclass(frozen=True)
class EngineConfig:
    """The settings the engine reads, gathered once."""

    horizons_min: tuple[int, ...]
    scoring_window: timedelta
    cascade_lookahead: timedelta
    max_turn: timedelta
    chain_lookback: timedelta
    metar_max_age: timedelta
    weather_lookback: timedelta
    overdue_lookback: timedelta
    holiday_window_days: int
    hubs: frozenset[str]
    metar_retrigger: bool
    min_turn_default_min: float
    airport_state_every: timedelta

    @classmethod
    def from_settings(cls, settings: Settings) -> EngineConfig:
        """Read the engine's part of the config."""
        return cls(
            horizons_min=settings.prediction.horizons_min,
            scoring_window=timedelta(minutes=settings.prediction.scoring_window_min),
            cascade_lookahead=timedelta(hours=settings.prediction.cascade_lookahead_hours),
            max_turn=timedelta(hours=settings.rotation.max_turn_hours),
            chain_lookback=timedelta(hours=settings.rotation.chain_lookback_hours),
            metar_max_age=timedelta(minutes=settings.features.metar_max_age_min),
            weather_lookback=timedelta(hours=settings.features.weather_lookback_hours),
            overdue_lookback=timedelta(minutes=settings.features.overdue_lookback_min),
            holiday_window_days=settings.features.holiday_window_days,
            hubs=frozenset(settings.scope.hubs),
            metar_retrigger=settings.prediction.metar_retrigger == "fltcat_change",
            min_turn_default_min=float(settings.rotation.min_turn_default_min),
            airport_state_every=timedelta(minutes=settings.feast.push_interval_min),
        )


@dataclass(frozen=True)
class Snapshot:
    """One point-in-time feature vector for one flight, with what is needed to score and audit
    it."""

    flight_id: str
    snapshot_time: datetime
    trigger: str
    horizon_min: int
    sched_dep_utc: datetime
    tail_number: str | None
    origin: str
    dest: str
    max_source_time: datetime
    features: dict[str, FeatureValue]
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    sim_run_id: str | None = None

    def as_row(self) -> dict[str, Any]:
        """Return metadata and features as one flat row for a table."""
        return {
            "flight_id": self.flight_id,
            "snapshot_time": self.snapshot_time,
            "trigger": self.trigger,
            "sim_run_id": self.sim_run_id,
            "tail_number": self.tail_number,
            "sched_dep_utc": self.sched_dep_utc,
            "max_source_time": self.max_source_time,
            "feature_schema_version": self.feature_schema_version,
            **self.features,
        }


def _closed_by(leg: Leg, when: datetime) -> bool:
    """Whether the flight's departure or cancellation was known at ``when``.

    The lifecycle rule asks "as of when", like every feature does, rather than "has it happened in
    the state". In the engine's order the two agree; asked this way, a state that already holds a
    later event still cannot drop a snapshot that was due before it (see test_future_invariance).
    """
    return leg.departed_by(when) or (leg.cancelled_at is not None and leg.cancelled_at <= when)


def _optional_float(value: Any) -> float | None:
    """Read an optional number; NaN counts as missing."""
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


@dataclass
class EngineCounters:
    """Things the engine skipped, for logs and metrics; none of them is an error by itself."""

    unknown_flight_events: int = 0
    duplicate_schedules: int = 0
    triggers_in_the_past: int = 0
    suppressed_triggers: int = 0
    snapshots: int = 0
    groups: int = 0


@dataclass
class FeatureEngine:
    """Rotation and weather state plus triggers; feed it events, collect snapshots."""

    config: EngineConfig
    stats: StatsProvider
    suppress_before: datetime | None = None
    sim_run_id: str | None = None
    airport_states: bool = False
    counters: EngineCounters = field(default_factory=EngineCounters)
    _legs: dict[str, Leg] = field(default_factory=dict)
    _tails: dict[str, list[Leg]] = field(default_factory=dict)
    _open_by_origin: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    _closed: set[str] = field(default_factory=set)
    _stations: dict[str, StationWeather] = field(default_factory=dict)
    _traffic: dict[str, AirportTraffic] = field(default_factory=dict)
    _last_fltcat: dict[str, float] = field(default_factory=dict)
    _triggers: list[tuple[datetime, str, str]] = field(default_factory=list)
    _group_time: datetime | None = None
    _group: list[EventEnvelope] = field(default_factory=list)
    _clock: datetime | None = None
    _last_evicted: datetime | None = None
    _next_state: datetime | None = None
    _states: list[AirportState] = field(default_factory=list)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        stats: StatsProvider | None = None,
        suppress_before: datetime | None = None,
        sim_run_id: str | None = None,
        airport_states: bool = False,
    ) -> FeatureEngine:
        """Build an engine from the config; v0 statistics are the documented fallbacks."""
        config = EngineConfig.from_settings(settings)
        return cls(
            config=config,
            stats=stats or TableStats(config.min_turn_default_min),
            suppress_before=suppress_before,
            sim_run_id=sim_run_id,
            airport_states=airport_states,
        )

    # --- Feeding ---------------------------------------------------------------------------------

    def feed(self, event: EventEnvelope) -> list[Snapshot]:
        """Take one event; return the snapshots that became due, in firing order."""
        moment = event.available_at
        if self._clock is not None and moment < self._clock:
            raise OutOfOrderEventError(
                f"{event.event_type.value} at {moment.isoformat()} after {self._clock.isoformat()}"
            )
        if self._group_time is not None and moment < self._group_time:
            raise OutOfOrderEventError(
                f"{event.event_type.value} at {moment.isoformat()} "
                f"inside a group at {self._group_time.isoformat()}"
            )
        snapshots: list[Snapshot] = []
        if self._group_time is not None and moment > self._group_time:
            snapshots.extend(self._close_group())
        if event.event_type is EventType.CLOCK_TICK:
            # A tick sorts after every data event of its instant, so its group is complete now.
            group = self._group if self._group_time == moment else []
            self._group, self._group_time = [], None
            snapshots.extend(self._process(moment, group))
            return snapshots
        self._group_time = moment
        self._group.append(event)
        return snapshots

    def flush(self) -> list[Snapshot]:
        """Process the open group; call at the end of a batch run."""
        return self._close_group()

    def run(self, events: Iterable[EventEnvelope]) -> Iterator[Snapshot]:
        """Feed every event and yield snapshots as they fire, flushing at the end."""
        for event in events:
            yield from self.feed(event)
        yield from self.flush()

    def leg(self, flight_id: str) -> Leg | None:
        """Return a leg the engine knows, for workers that need its schedule."""
        return self._legs.get(flight_id)

    def airport_state(self, airport: str, as_of: datetime) -> AirportState:
        """Return one airport's unprefixed weather and congestion as of ``as_of``."""
        return compute_airport_state(
            airport,
            as_of,
            self._stations.get(airport),
            self._traffic.get(airport),
            metar_max_age=self.config.metar_max_age,
            weather_lookback=self.config.weather_lookback,
            overdue_lookback=self.config.overdue_lookback,
        )

    @property
    def tail_count(self) -> int:
        """Aircraft whose legs the engine holds now (a gauge for the processor)."""
        return len(self._tails)

    @property
    def pending_trigger_count(self) -> int:
        """Time triggers registered and not yet fired (a gauge for the processor)."""
        return len(self._triggers)

    @property
    def clock(self) -> datetime | None:
        """The ``available_at`` of the last group processed: the engine's simulated now."""
        return self._clock

    def drain_airport_states(self) -> list[AirportState]:
        """Return the airport states recorded since the last call, in time then airport order."""
        states, self._states = self._states, []
        return states

    # --- Groups ----------------------------------------------------------------------------------

    def _close_group(self) -> list[Snapshot]:
        if self._group_time is None:
            return []
        moment, group = self._group_time, self._group
        self._group, self._group_time = [], None
        return self._process(moment, group)

    def _process(self, moment: datetime, group: list[EventEnvelope]) -> list[Snapshot]:
        self.counters.groups += 1
        snapshots = self._fire_before(moment)
        self._record_states(moment, inclusive=False)
        event_triggers: set[tuple[str, str]] = set()
        for event in sorted(group, key=EventEnvelope.sort_key):
            self._apply(event, moment, event_triggers)
        snapshots.extend(self._fire_at(moment, event_triggers))
        self._record_states(moment, inclusive=True)
        self._clock = moment
        if self._last_evicted is None or moment - self._last_evicted >= _EVICT_EVERY:
            self._evict(moment)
        return snapshots

    def _fire_before(self, moment: datetime) -> list[Snapshot]:
        snapshots: list[Snapshot] = []
        while self._triggers and self._triggers[0][0] < moment:
            when, flight_id, trigger = heapq.heappop(self._triggers)
            snapshot = self._snapshot(flight_id, when, trigger)
            if snapshot is not None:
                snapshots.append(snapshot)
        return snapshots

    def _fire_at(self, moment: datetime, event_triggers: set[tuple[str, str]]) -> list[Snapshot]:
        due = set(event_triggers)
        while self._triggers and self._triggers[0][0] == moment:
            _, flight_id, trigger = heapq.heappop(self._triggers)
            due.add((flight_id, trigger))
        snapshots: list[Snapshot] = []
        for flight_id, trigger in sorted(due):
            snapshot = self._snapshot(flight_id, moment, trigger)
            if snapshot is not None:
                snapshots.append(snapshot)
        return snapshots

    def _record_states(self, moment: datetime, *, inclusive: bool) -> None:
        """Record airport states at the boundaries before ``moment`` (or at it, once applied).

        Like ``_fire_before`` and ``_fire_at``: before the group at ``moment`` is applied the state
        holds exactly what was known at any boundary before ``moment``; after it, what was known at
        ``moment`` itself. Boundaries before ``suppress_before`` (a replay's warm-up) are skipped.
        """
        if not self.airport_states:
            return
        interval = self.config.airport_state_every
        if self._next_state is None:
            self._next_state = first_boundary_at_or_after(moment, interval)
        while self._next_state < moment or (inclusive and self._next_state == moment):
            when = self._next_state
            self._next_state = when + interval
            if self.suppress_before is not None and when < self.suppress_before:
                continue
            for airport in sorted(self._stations.keys() | self._traffic.keys()):
                self._states.append(self.airport_state(airport, when))

    # --- Applying events -------------------------------------------------------------------------

    def _apply(
        self, event: EventEnvelope, moment: datetime, event_triggers: set[tuple[str, str]]
    ) -> None:
        kind, payload = event.event_type, event.payload
        if kind is EventType.FLIGHT_SCHEDULED:
            self._schedule(payload, moment)
        elif kind is EventType.METAR_OBSERVED:
            self._observe(payload, moment, event_triggers)
        elif kind in (EventType.FLIGHT_OUT, EventType.FLIGHT_IN, EventType.FLIGHT_CANCELLED):
            # Airport queues come first: the payload names the airports, so a movement counts
            # there even when the flight's schedule fell before the warm-up.
            self._count_movement(kind, payload, moment)
            leg = self._legs.get(str(payload["flight_id"]))
            if leg is None:
                self.counters.unknown_flight_events += 1
                return
            if kind is EventType.FLIGHT_OUT:
                leg.out_at = moment
                leg.act_out = parse_utc(payload["act_out_utc"])
                leg.dep_delay_min = float(payload["dep_delay_min"])
                self._close(leg)
                self._cascade(leg, moment, TRIGGER_INBOUND_OUT, event_triggers)
            elif kind is EventType.FLIGHT_IN:
                leg.in_at = moment
                leg.act_in = parse_utc(payload["act_in_utc"])
                leg.arr_delay_min = _optional_float(payload.get("arr_delay_min"))
                self._cascade(leg, moment, TRIGGER_INBOUND_IN, event_triggers)
            else:
                leg.cancelled_at = moment
                self._close(leg)
                self._cascade(leg, moment, TRIGGER_INBOUND_CANCELLED, event_triggers)
        elif kind is EventType.FLIGHT_DIVERTED:
            leg = self._legs.get(str(payload["flight_id"]))
            if leg is None:
                self.counters.unknown_flight_events += 1
                return
            leg.diverted_at = moment

    def _schedule(self, payload: dict[str, Any], moment: datetime) -> None:
        flight_id = str(payload["flight_id"])
        if flight_id in self._legs:
            self.counters.duplicate_schedules += 1
            return
        tail = payload.get("tail_number")
        leg = Leg(
            flight_id=flight_id,
            carrier=str(payload["carrier"]),
            flight_number=str(payload["flight_number"]),
            tail_number=str(tail) if tail else None,
            origin=str(payload["origin"]),
            dest=str(payload["dest"]),
            origin_tz=str(payload["origin_tz"]),
            dest_tz=str(payload["dest_tz"]),
            sched_dep=parse_utc(payload["sched_dep_utc"]),
            sched_arr=parse_utc(payload["sched_arr_utc"]),
            sched_block_min=float(payload["sched_block_min"]),
            distance_mi=_optional_float(payload.get("distance_mi")),
            flight_date_local=date.fromisoformat(str(payload["flight_date_local"])),
            scheduled_at=moment,
        )
        self._legs[flight_id] = leg
        if leg.tail_number is not None:
            legs = self._tails.setdefault(leg.tail_number, [])
            legs.append(leg)
            if len(legs) > 1 and legs[-2].sort_key() > leg.sort_key():
                legs.sort(key=Leg.sort_key)
        self._open_by_origin[leg.origin].add(flight_id)
        self._airport(leg.origin).add_scheduled_out(leg)
        self._airport(leg.dest).add_scheduled_in(leg)
        for horizon in self.config.horizons_min:
            when = leg.sched_dep - timedelta(minutes=horizon)
            if when < moment:
                self.counters.triggers_in_the_past += 1
                continue
            heapq.heappush(self._triggers, (when, flight_id, time_trigger(horizon)))

    def _airport(self, code: str) -> AirportTraffic:
        return self._traffic.setdefault(code, AirportTraffic())

    def _count_movement(self, kind: EventType, payload: dict[str, Any], moment: datetime) -> None:
        if kind is EventType.FLIGHT_OUT:
            minutes = _optional_float(payload.get("dep_delay_minutes"))
            if minutes is None:
                minutes = max(0.0, float(payload["dep_delay_min"]))
            self._airport(str(payload["origin"])).add_departure(
                Departure(moment, minutes, bool(payload.get("del15")))
            )
        elif kind is EventType.FLIGHT_IN:
            self._airport(str(payload["dest"])).add_arrival(
                Arrival(moment, _optional_float(payload.get("arr_delay_min")))
            )

    def _observe(
        self, payload: dict[str, Any], moment: datetime, event_triggers: set[tuple[str, str]]
    ) -> None:
        station = str(payload["station"])
        obs = obs_from_payload(payload, moment, parse_utc(payload["obs_time_utc"]))
        self._stations.setdefault(station, StationWeather()).add(obs)
        if math.isnan(obs.fltcat):
            return
        previous = self._last_fltcat.get(station)
        self._last_fltcat[station] = obs.fltcat
        if previous is None or previous == obs.fltcat or not self.config.metar_retrigger:
            return
        for flight_id in self._open_by_origin.get(station, ()):
            if self._in_window(self._legs[flight_id], moment):
                event_triggers.add((flight_id, TRIGGER_METAR_FLTCAT))

    def _close(self, leg: Leg) -> None:
        self._closed.add(leg.flight_id)
        self._open_by_origin[leg.origin].discard(leg.flight_id)

    def _in_window(self, leg: Leg, moment: datetime) -> bool:
        return timedelta(0) <= leg.sched_dep - moment <= self.config.scoring_window

    def _cascade(
        self, leg: Leg, moment: datetime, trigger: str, event_triggers: set[tuple[str, str]]
    ) -> None:
        if leg.tail_number is None:
            return
        horizon_end = moment + self.config.cascade_lookahead
        for later in later_legs(self._tails[leg.tail_number], leg):
            if later.sched_dep > horizon_end:
                break
            if later.flight_id in self._closed or later.sched_dep <= moment:
                continue
            if self._in_window(later, moment):
                event_triggers.add((later.flight_id, trigger))

    # --- Snapshots -------------------------------------------------------------------------------

    def _snapshot(self, flight_id: str, when: datetime, trigger: str) -> Snapshot | None:
        leg = self._legs.get(flight_id)
        if leg is None or _closed_by(leg, when) or not self._in_window(leg, when):
            return None
        if self.suppress_before is not None and when < self.suppress_before:
            self.counters.suppressed_triggers += 1
            return None
        chain: tuple[Leg, ...] = ()
        chain_sources: tuple[datetime, ...] = ()
        if leg.tail_number is not None:
            legs = self._tails[leg.tail_number]
            view = chain_before(
                legs,
                position_of(legs, leg),
                when,
                self.config.max_turn,
                self.config.chain_lookback,
            )
            chain, chain_sources = view.legs, view.sources
        ctx = FeatureContext(
            leg=leg,
            as_of=when,
            chain=chain,
            origin_weather=self._stations.get(leg.origin),
            dest_weather=self._stations.get(leg.dest),
            stats=self.stats,
            hubs=self.config.hubs,
            metar_max_age=self.config.metar_max_age,
            origin_traffic=self._traffic.get(leg.origin),
            dest_traffic=self._traffic.get(leg.dest),
            overdue_lookback=self.config.overdue_lookback,
            weather_lookback=self.config.weather_lookback,
            holiday_window_days=self.config.holiday_window_days,
        )
        features = assemble_feature_vector(ctx)
        ctx.tracker.read(chain_sources)
        self.counters.snapshots += 1
        return Snapshot(
            flight_id=flight_id,
            snapshot_time=when,
            trigger=trigger,
            horizon_min=int((leg.sched_dep - when) // timedelta(minutes=1)),
            sched_dep_utc=leg.sched_dep,
            tail_number=leg.tail_number,
            origin=leg.origin,
            dest=leg.dest,
            max_source_time=ctx.tracker.latest,
            features=features,
            sim_run_id=self.sim_run_id,
        )

    # --- Memory ----------------------------------------------------------------------------------

    def _evict(self, moment: datetime) -> None:
        """Drop state no future snapshot can read.

        A snapshot at time >= ``moment`` is for a leg departing at or after ``moment``, and its
        chain only reaches legs that departed within ``chain_lookback`` before it. Legs older than
        that, less a margin, can never be read again. A station keeps reports for the longer of the
        weather window and the maximum age, and always its newest report.
        """
        self._last_evicted = moment
        leg_cutoff = moment - self.config.chain_lookback - _EVICT_MARGIN
        for tail, legs in list(self._tails.items()):
            keep = [leg for leg in legs if leg.sched_dep >= leg_cutoff]
            if keep:
                self._tails[tail] = keep
            else:
                del self._tails[tail]
        for flight_id, leg in list(self._legs.items()):
            if leg.sched_dep < leg_cutoff:
                del self._legs[flight_id]
                self._closed.discard(flight_id)
                self._open_by_origin[leg.origin].discard(flight_id)
        weather_cutoff = (
            moment - max(self.config.metar_max_age, self.config.weather_lookback) - _EVICT_MARGIN
        )
        for station in self._stations.values():
            station.evict_before(weather_cutoff)
        traffic_cutoff = moment - max(WINDOW_120, self.config.overdue_lookback) - _EVICT_MARGIN
        for airport in self._traffic.values():
            airport.evict_before(traffic_cutoff)
