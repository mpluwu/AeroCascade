"""Event envelope and payload models (chapter 03 sections 3 and 4).

One envelope shape carries every kind of event, so the event log, the Kafka topic and the feature
engine all speak the same language. Two fields matter more than the rest:

* ``available_at`` is when the system may know the event. Consumers order and filter by it, never
  by ``event_time``, which is what makes a snapshot "as of T" checkable (golden rule 1).
* ``event_id`` is a uuid5 of type, entity and event time, so rebuilding the log gives the same ids
  and a re-sent event can be recognised downstream (golden rule 5).

Payloads are plain dicts on the envelope, because that is what JSON and Parquet hold, and each type
has a model that ``validate_payload`` checks them against at the edges (Kafka in, tests). Timestamps
inside payloads are the canonical UTC text of ``cascade.common.timeutils.to_iso_utc``.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, field_validator

from cascade.common.ids import event_id
from cascade.common.timeutils import ensure_utc


class EventType(StrEnum):
    """Every kind of event the log and the replay topic carry."""

    RUN_START = "RUN_START"
    METAR_OBSERVED = "METAR_OBSERVED"
    TAF_ISSUED = "TAF_ISSUED"
    FLIGHT_SCHEDULED = "FLIGHT_SCHEDULED"
    FLIGHT_CANCELLED = "FLIGHT_CANCELLED"
    FLIGHT_OUT = "FLIGHT_OUT"
    FLIGHT_OFF = "FLIGHT_OFF"
    FLIGHT_ON = "FLIGHT_ON"
    FLIGHT_IN = "FLIGHT_IN"
    FLIGHT_DIVERTED = "FLIGHT_DIVERTED"
    CLOCK_TICK = "CLOCK_TICK"
    RUN_END = "RUN_END"


# Ties at one available_at are broken by this priority (chapter 03 section 4). Weather comes first
# so a snapshot taken at that instant sees it; a flight's schedule comes before its own movements.
TYPE_PRIORITY: dict[EventType, int] = {
    EventType.RUN_START: 0,
    EventType.METAR_OBSERVED: 1,
    EventType.TAF_ISSUED: 2,
    EventType.FLIGHT_SCHEDULED: 3,
    EventType.FLIGHT_CANCELLED: 4,
    EventType.FLIGHT_OUT: 5,
    EventType.FLIGHT_OFF: 6,
    EventType.FLIGHT_ON: 7,
    EventType.FLIGHT_IN: 8,
    EventType.FLIGHT_DIVERTED: 9,
    EventType.CLOCK_TICK: 10,
    EventType.RUN_END: 11,
}

FLIGHT_EVENT_TYPES = frozenset(
    {
        EventType.FLIGHT_SCHEDULED,
        EventType.FLIGHT_CANCELLED,
        EventType.FLIGHT_OUT,
        EventType.FLIGHT_OFF,
        EventType.FLIGHT_ON,
        EventType.FLIGHT_IN,
        EventType.FLIGHT_DIVERTED,
    }
)


class EventEnvelope(BaseModel):
    """One event as it travels through the log, Kafka and the engine; frozen once built."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1"] = "1"
    event_id: str
    event_type: EventType
    entity_key: str
    event_time: AwareDatetime
    available_at: AwareDatetime
    sim_run_id: str | None = None
    warmup: bool = False
    payload: dict[str, Any]

    @field_validator("event_time", "available_at")
    @classmethod
    def _to_utc(cls, value: datetime) -> datetime:
        """Store every instant in UTC, whatever offset it arrived with (golden rule 3)."""
        return ensure_utc(value)

    def sort_key(self) -> tuple[datetime, int, str, str]:
        """Return the total order of chapter 03 section 4."""
        return (self.available_at, TYPE_PRIORITY[self.event_type], self.entity_key, self.event_id)


class _Payload(BaseModel):
    """Base for payload models: unknown fields are errors, so a typo cannot pass as data."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class FlightScheduledPayload(_Payload):
    """The schedule of one leg, published ``events.schedule_lead_hours`` before departure.

    ``origin_tz`` and ``dest_tz`` travel with it so the engine can derive local calendar features
    without reading the airports reference, which a streaming worker does not have.
    """

    flight_id: str
    carrier: str
    flight_number: str
    tail_number: str | None
    origin: str
    dest: str
    origin_tz: str
    dest_tz: str
    sched_dep_utc: AwareDatetime
    sched_arr_utc: AwareDatetime
    sched_block_min: float
    distance_mi: float | None
    flight_date_local: date


class FlightOutPayload(_Payload):
    """Gate departure; it is also the label's moment (chapter 04 section 2)."""

    flight_id: str
    origin: str
    dest: str
    act_out_utc: AwareDatetime
    dep_delay_min: float
    dep_delay_minutes: float | None
    del15: bool | None


class FlightOffPayload(_Payload):
    """Wheels-off."""

    flight_id: str
    act_off_utc: AwareDatetime


class FlightOnPayload(_Payload):
    """Wheels-on."""

    flight_id: str
    act_on_utc: AwareDatetime


class FlightInPayload(_Payload):
    """Gate arrival; origin and dest let congestion work without the schedule event."""

    flight_id: str
    origin: str
    dest: str
    act_in_utc: AwareDatetime
    arr_delay_min: float | None


class FlightCancelledPayload(_Payload):
    """Cancellation, known at scheduled departure because BTS has no cancellation time."""

    flight_id: str
    cancellation_code: str | None


class FlightDivertedPayload(_Payload):
    """Diversion, known at scheduled arrival (``events.divert_known_at``)."""

    flight_id: str


class MetarObservedPayload(_Payload):
    """The normalized METAR fields the engine reads (chapter 02 section 5)."""

    station: str
    iem_sid: str | None
    obs_time_utc: AwareDatetime
    temp_c: float | None
    dewpoint_c: float | None
    wind_dir_deg: float | None
    wind_kt: float | None
    gust_kt: float | None
    vis_sm: float | None
    ceiling_ft: float | None
    fltcat: float | None
    wx_codes: str | None
    wx_ts: int
    wx_fog: int
    wx_snow: int
    wx_freezing: int
    wx_rain: int
    precip_1h_in: float | None
    raw_metar: str | None


class ClockTickPayload(_Payload):
    """A replay heartbeat, so time-triggered snapshots fire even when no data arrives."""

    sim_time: AwareDatetime


class RunStartPayload(_Payload):
    """Start of a simulation run, as the replay producer announces it."""

    sim_run_id: str
    sim_start: AwareDatetime
    sim_end: AwareDatetime
    speed: float
    config_hash: str


class RunEndPayload(_Payload):
    """End of a simulation run: ``finished`` or ``aborted``."""

    sim_run_id: str
    status: str


PAYLOAD_MODELS: dict[EventType, type[_Payload]] = {
    EventType.FLIGHT_SCHEDULED: FlightScheduledPayload,
    EventType.FLIGHT_OUT: FlightOutPayload,
    EventType.FLIGHT_OFF: FlightOffPayload,
    EventType.FLIGHT_ON: FlightOnPayload,
    EventType.FLIGHT_IN: FlightInPayload,
    EventType.FLIGHT_CANCELLED: FlightCancelledPayload,
    EventType.FLIGHT_DIVERTED: FlightDivertedPayload,
    EventType.METAR_OBSERVED: MetarObservedPayload,
    EventType.CLOCK_TICK: ClockTickPayload,
    EventType.RUN_START: RunStartPayload,
    EventType.RUN_END: RunEndPayload,
}


def validate_payload(event: EventEnvelope) -> _Payload:
    """Check an envelope's payload against its type's model; raises ``ValidationError`` if wrong.

    ``TAF_ISSUED`` has no model until the TAF task (P1), so it raises ``KeyError``.
    """
    return PAYLOAD_MODELS[event.event_type].model_validate(event.payload)


def make_event(
    event_type: EventType,
    entity_key: str,
    event_time: datetime,
    available_at: datetime,
    payload: dict[str, Any],
    *,
    sim_run_id: str | None = None,
    warmup: bool = False,
) -> EventEnvelope:
    """Build an envelope with its deterministic id."""
    return EventEnvelope(
        event_id=event_id(event_type.value, entity_key, event_time),
        event_type=event_type,
        entity_key=entity_key,
        event_time=event_time,
        available_at=available_at,
        sim_run_id=sim_run_id,
        warmup=warmup,
        payload=payload,
    )
