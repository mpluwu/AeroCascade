"""Build the time-ordered event log from processed flights and METAR (chapter 03 section 4).

Partitions are by **available_at month**, the order consumers read in, so a flight's events can land
in three files: its schedule in the month before when it departs early on the 1st, and its arrival
in the month after when it lands after midnight UTC on the last day. Building flight months
``start..end`` therefore writes partitions ``start-1..end+1``, and each partition reads the flight
months around it. A partition is complete for whatever data is on disk; adding a neighbouring month
later means rebuilding it.

Everything here is vectorised, because the full window holds tens of millions of events, and
deterministic: the same inputs give byte-identical content, which ``content_hash`` checks (golden
rule 5). Ids come from the same text ``cascade.common.ids.event_id`` hashes; a test holds the two
together.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.ids import NAMESPACE
from cascade.common.logs import get_logger
from cascade.common.timeutils import month_range, month_start, next_month_start
from cascade.events.schemas import TYPE_PRIORITY, EventEnvelope, EventType

log = get_logger(__name__)

EVENT_COLUMNS = [
    "event_id",
    "event_type",
    "entity_key",
    "event_time",
    "available_at",
    "flight_id",
    "station",
    "payload_json",
]

# The canonical text form of an instant, as cascade.common.timeutils.to_iso_utc writes it.
_ISO_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
_KNOWN_AT_COLUMNS = {"sched_dep": "sched_dep_utc", "sched_arr": "sched_arr_utc"}

_SCHEDULED_FIELDS = (
    "flight_id",
    "carrier",
    "flight_number",
    "tail_number",
    "origin",
    "dest",
    "origin_tz",
    "dest_tz",
    "sched_dep_utc",
    "sched_arr_utc",
    "sched_block_min",
    "distance_mi",
    "flight_date_local",
)
_OUT_FIELDS = (
    "flight_id",
    "origin",
    "dest",
    "act_out_utc",
    "dep_delay_min",
    "dep_delay_minutes",
    "del15",
)
_IN_FIELDS = ("flight_id", "origin", "dest", "act_in_utc", "arr_delay_min")
_METAR_FIELDS = (
    "iem_sid",
    "obs_time_utc",
    "temp_c",
    "dewpoint_c",
    "wind_dir_deg",
    "wind_kt",
    "gust_kt",
    "vis_sm",
    "ceiling_ft",
    "fltcat",
    "wx_codes",
    "wx_ts",
    "wx_fog",
    "wx_snow",
    "wx_freezing",
    "wx_rain",
    "precip_1h_in",
    "raw_metar",
)


@dataclass(frozen=True)
class PartitionResult:
    """One written partition: its month, its size and its content hash."""

    month: str
    rows: int
    content_hash: str
    path: Path


def _shift_month(month: str, offset: int) -> str:
    """Move a ``YYYY-MM`` month by ``offset`` months."""
    year, number = (int(part) for part in month.split("-"))
    index = year * 12 + number - 1 + offset
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def _json_ready(series: pd.Series) -> list[Any]:
    """Turn a column into plain Python values for JSON; every missing value becomes ``None``."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return [None if pd.isna(v) else v for v in series.dt.strftime(_ISO_FORMAT)]
    if pd.api.types.is_bool_dtype(series) and not isinstance(series.dtype, pd.BooleanDtype):
        return [bool(v) for v in series]
    if pd.api.types.is_integer_dtype(series) and not isinstance(series.dtype, pd.Int64Dtype):
        return [int(v) for v in series]
    if pd.api.types.is_float_dtype(series):
        return [None if pd.isna(v) else float(v) for v in series]
    values: list[Any] = []
    for value in series.astype("object"):
        if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value)):
            values.append(None)
        elif hasattr(value, "isoformat"):
            values.append(value.isoformat())
        elif isinstance(value, bool | int | float | str):
            values.append(value)
        else:
            values.append(value.item() if hasattr(value, "item") else str(value))
    return values


def _payloads(frame: pd.DataFrame, fields: tuple[str, ...], rename: dict[str, str]) -> list[str]:
    """Serialise one payload per row with sorted keys, so equal content gives equal text."""
    columns = {rename.get(field, field): _json_ready(frame[field]) for field in fields}
    names = list(columns)
    rows = zip(*columns.values(), strict=True)
    return [json.dumps(dict(zip(names, row, strict=True)), sort_keys=True) for row in rows]


def _event_ids(event_type: str, entity_keys: pd.Series, event_times: pd.Series) -> list[str]:
    """Compute uuid5 ids from the same text ``cascade.common.ids.event_id`` would hash."""
    iso = event_times.dt.strftime(_ISO_FORMAT)
    return [
        str(uuid.uuid5(NAMESPACE, f"{event_type}|{key}|{when}"))
        for key, when in zip(entity_keys, iso, strict=True)
    ]


def _frame_of(
    event_type: EventType,
    rows: pd.DataFrame,
    entity_keys: pd.Series,
    event_time: pd.Series,
    available_at: pd.Series,
    payloads: list[str],
    *,
    flight_ids: pd.Series | None = None,
    stations: pd.Series | None = None,
) -> pd.DataFrame:
    """Assemble one event type's rows in the log's column layout."""
    return pd.DataFrame(
        {
            "event_id": _event_ids(event_type.value, entity_keys, event_time),
            "event_type": event_type.value,
            "entity_key": entity_keys.to_numpy(dtype=object),
            "event_time": event_time.to_numpy(),
            "available_at": available_at.to_numpy(),
            "flight_id": None if flight_ids is None else flight_ids.to_numpy(dtype=object),
            "station": None if stations is None else stations.to_numpy(dtype=object),
            "payload_json": payloads,
        },
        index=rows.index,
    )


def flight_events(flights: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Turn processed flights into schedule, OOOI, cancellation and diversion events.

    The entity is the tail number, or the flight id when the tail is missing (chapter 03 section 3).
    Diverted flights keep OUT and OFF, which happened, then ``FLIGHT_DIVERTED`` and no ON or IN.
    """
    events = settings.events
    entity = (
        flights["tail_number"]
        .astype("object")
        .where(flights["tail_number"].notna(), flights["flight_id"])
    )
    parts: list[pd.DataFrame] = []

    lead = pd.Timedelta(hours=events.schedule_lead_hours)
    published = flights["sched_dep_utc"] - lead
    parts.append(
        _frame_of(
            EventType.FLIGHT_SCHEDULED,
            flights,
            entity,
            published,
            published,
            _payloads(flights, _SCHEDULED_FIELDS, {}),
            flight_ids=flights["flight_id"],
        )
    )

    def movement(event_type: EventType, column: str, fields: tuple[str, ...]) -> None:
        rows = flights.loc[flights[column].notna()]
        parts.append(
            _frame_of(
                event_type,
                rows,
                entity.loc[rows.index],
                rows[column],
                rows[column],
                _payloads(rows, fields, {}),
                flight_ids=rows["flight_id"],
            )
        )

    movement(EventType.FLIGHT_OUT, "act_out_utc", _OUT_FIELDS)
    movement(EventType.FLIGHT_OFF, "act_off_utc", ("flight_id", "act_off_utc"))
    movement(EventType.FLIGHT_ON, "act_on_utc", ("flight_id", "act_on_utc"))
    movement(EventType.FLIGHT_IN, "act_in_utc", _IN_FIELDS)

    for event_type, flag, known_at, fields in (
        (
            EventType.FLIGHT_CANCELLED,
            "cancelled",
            events.cancel_known_at,
            ("flight_id", "cancellation_code"),
        ),
        (EventType.FLIGHT_DIVERTED, "diverted", events.divert_known_at, ("flight_id",)),
    ):
        if known_at not in _KNOWN_AT_COLUMNS:
            raise ValueError(f"{event_type.value}: unknown known-at rule {known_at!r}")
        rows = flights.loc[flights[flag].astype(bool)]
        when = rows[_KNOWN_AT_COLUMNS[known_at]]
        parts.append(
            _frame_of(
                event_type,
                rows,
                entity.loc[rows.index],
                when,
                when,
                _payloads(rows, fields, {}),
                flight_ids=rows["flight_id"],
            )
        )
    return pd.concat([part for part in parts if not part.empty], ignore_index=True)


def metar_events(metar: pd.DataFrame) -> pd.DataFrame:
    """Turn normalized METAR rows into ``METAR_OBSERVED`` events keyed by airport code.

    Two reports of one station in one minute share an id, because the id hashes type, entity and
    time. Only the last one in a stable order is kept, so the log stays unique by ``event_id``; the
    count of dropped rows is logged.
    """
    ordered = metar.sort_values(
        ["station_iata", "obs_time_utc", "raw_metar"], kind="mergesort", na_position="first"
    )
    duplicate = ordered.duplicated(["station_iata", "obs_time_utc"], keep="last")
    if duplicate.any():
        log.info("events.metar_same_minute_dropped", rows=int(duplicate.sum()))
    rows = ordered.loc[~duplicate]
    payloads = _payloads(rows, ("station_iata", *_METAR_FIELDS), {"station_iata": "station"})
    return _frame_of(
        EventType.METAR_OBSERVED,
        rows,
        rows["station_iata"],
        rows["obs_time_utc"],
        rows["available_at"],
        payloads,
        stations=rows["station_iata"],
    )


def order_events(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort into the total order of chapter 03 section 4 and keep the log's columns."""
    priority = frame["event_type"].map({kind.value: rank for kind, rank in TYPE_PRIORITY.items()})
    ordered = frame.assign(_priority=priority).sort_values(
        ["available_at", "_priority", "entity_key", "event_id"], kind="mergesort"
    )
    return ordered[EVENT_COLUMNS].reset_index(drop=True)


def content_hash(frame: pd.DataFrame) -> str:
    """Hash every row's canonical text, so two builds can be compared without trusting Parquet."""
    digest = hashlib.sha256()
    text = pd.Series([""] * len(frame), index=frame.index, dtype="object")
    for column in EVENT_COLUMNS:
        values = frame[column]
        if pd.api.types.is_datetime64_any_dtype(values):
            rendered = values.dt.strftime(_ISO_FORMAT).fillna("")
        else:
            rendered = values.astype("object").where(values.notna(), "").astype(str)
        text = text + rendered + "\x1f"
    for line in text:
        digest.update(line.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def partition_path(data_path: Path, month: str) -> Path:
    """Return one event partition's path (chapter 01 section 5)."""
    return data_path / "events" / f"{month}.parquet"


def _read_metar(data_path: Path, start: datetime, end: datetime) -> pd.DataFrame | None:
    """Read normalized METAR with ``available_at`` in ``[start, end)``; ``None`` if there is
    none."""
    from cascade.normalize.metar import processed_path

    years = sorted({start.year - 1, start.year, end.year})
    frames: list[pd.DataFrame] = []
    for year in years:
        path = processed_path(data_path, year)
        if not path.is_file():
            continue
        frame = pd.read_parquet(
            path, filters=[("available_at", ">=", start), ("available_at", "<", end)]
        )
        frames.append(frame)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def build_event_log(settings: Settings, start: str, end: str) -> list[PartitionResult]:
    """Write every partition that flight months ``start..end`` touch; safe to run again.

    Partition P can only hold events of flights from months P-1 (late arrivals), P and P+1
    (schedules published a day ahead), so the build walks the months with a three-month window of
    flight events, each month computed once. Holding the whole window at once would need several
    GB for the full 44 months, and the output is the same either way.
    """
    from cascade.normalize.flights import processed_path

    data_path = settings.data_path
    partitions = month_range(_shift_month(start, -1), _shift_month(end, 1))
    flight_months = month_range(_shift_month(start, -2), _shift_month(end, 2))
    if not any(processed_path(data_path, month).is_file() for month in flight_months):
        raise FileNotFoundError(f"no processed flights for {flight_months[0]}..{flight_months[-1]}")
    window: dict[str, pd.DataFrame] = {}

    def events_of(month: str) -> pd.DataFrame | None:
        if month not in window:
            path = processed_path(data_path, month)
            window[month] = (
                flight_events(pd.read_parquet(path), settings) if path.is_file() else pd.DataFrame()
            )
        return window[month] if not window[month].empty else None

    results: list[PartitionResult] = []
    for month in partitions:
        lower, upper = month_start(month), next_month_start(month)
        for stale in [m for m in window if m < _shift_month(month, -1)]:
            del window[stale]
        candidates = [
            events
            for neighbour in (_shift_month(month, -1), month, _shift_month(month, 1))
            if (events := events_of(neighbour)) is not None
        ]
        flight_part = (
            pd.concat(candidates, ignore_index=True)
            if candidates
            else pd.DataFrame(columns=EVENT_COLUMNS)
        )
        in_month = (flight_part["available_at"] >= lower) & (flight_part["available_at"] < upper)
        parts = [flight_part.loc[in_month]]
        metar = _read_metar(data_path, lower, upper)
        if metar is None:
            log.warning("events.no_metar", month=month)
        elif not metar.empty:
            parts.append(metar_events(metar))
        frame = order_events(pd.concat(parts, ignore_index=True))
        duplicates = int(frame["event_id"].duplicated().sum())
        if duplicates:
            log.warning("events.duplicate_ids", month=month, rows=duplicates)
        path = partition_path(data_path, month)
        with atomic_write(path) as temp:
            frame.to_parquet(temp, compression="zstd", index=False)
        result = PartitionResult(month, len(frame), content_hash(frame), path)
        log.info("events.partition_ready", month=month, rows=result.rows, hash=result.content_hash)
        results.append(result)
    return results


def read_events(data_path: Path, start: datetime, end: datetime) -> pd.DataFrame:
    """Read the log with ``available_at`` in ``[start, end)``, in its total order."""
    months = month_range(
        start.strftime("%Y-%m"), (end - timedelta(microseconds=1)).strftime("%Y-%m")
    )
    frames = [
        pd.read_parquet(
            partition_path(data_path, month),
            filters=[("available_at", ">=", start), ("available_at", "<", end)],
        )
        for month in months
        if partition_path(data_path, month).is_file()
    ]
    if not frames:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return order_events(pd.concat(frames, ignore_index=True))


def iter_envelopes(frame: pd.DataFrame) -> Iterator[EventEnvelope]:
    """Yield the log's rows as envelopes, in the frame's order.

    ``model_construct`` skips validation: the rows were built by this module and validated by its
    tests, and validating millions of trusted rows would only cost time. Data from outside, such as
    a Kafka message, goes through ``cascade.events.bus.decode_event``, which validates.
    """
    columns = zip(
        frame["event_id"],
        frame["event_type"],
        frame["entity_key"],
        frame["event_time"],
        frame["available_at"],
        frame["payload_json"],
        strict=True,
    )
    for identifier, kind, entity, event_time, available_at, payload in columns:
        yield EventEnvelope.model_construct(
            schema_version="1",
            event_id=identifier,
            event_type=EventType(kind),
            entity_key=entity,
            event_time=event_time.to_pydatetime(),
            available_at=available_at.to_pydatetime(),
            sim_run_id=None,
            warmup=False,
            payload=json.loads(payload),
        )
