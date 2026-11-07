"""Event envelope, event-log builder and ordering (chapter 03 sections 3 and 4)."""

import json
import random
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cascade.common.config import Settings, load_settings
from cascade.common.ids import event_id
from cascade.events.builder import (
    EVENT_COLUMNS,
    build_event_log,
    content_hash,
    flight_events,
    iter_envelopes,
    metar_events,
    order_events,
    partition_path,
    read_events,
)
from cascade.events.schemas import TYPE_PRIORITY, EventType, make_event, validate_payload
from cascade.normalize.flights import normalize_flights, processed_path
from cascade.normalize.metar import normalize_metar
from cascade.normalize.metar import processed_path as metar_path

REPO_ROOT = Path(__file__).resolve().parents[2]
AIRPORTS = pd.DataFrame(
    {
        "airport": ["SFO", "ORD", "EWR"],
        "tz": ["America/Los_Angeles", "America/Chicago", "America/New_York"],
    }
)


def bts_row(**overrides: Any) -> dict[str, Any]:
    base = {
        "FlightDate": "2026-07-15",
        "Reporting_Airline": "UA",
        "Tail_Number": "N1",
        "Flight_Number_Reporting_Airline": "100",
        "Origin": "SFO",
        "Dest": "ORD",
        "CRSDepTime": "0900",
        "CRSElapsedTime": "240.00",
        "Distance": "1846.00",
        "DepDelay": "10.00",
        "DepDelayMinutes": "10.00",
        "DepDel15": "0.00",
        "TaxiOut": "20.00",
        "AirTime": "200.00",
        "TaxiIn": "10.00",
        "ArrDelay": "0.00",
        "Cancelled": "0.00",
        "CancellationCode": None,
        "Diverted": "0.00",
        "CarrierDelay": None,
        "WeatherDelay": None,
        "NASDelay": None,
        "SecurityDelay": None,
        "LateAircraftDelay": None,
        "source_file": "m.zip",
        "source_row": 0,
    }
    return {**base, **overrides}


def flights(*rows: dict[str, Any], settings: Settings | None = None) -> pd.DataFrame:
    frame, _ = normalize_flights(pd.DataFrame(list(rows)), AIRPORTS, settings or load_settings())
    return frame


def metar_rows(
    station: str = "SFO", times: tuple[str, ...] = ("2026-07-15 15:56",)
) -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "station": station,
            "valid": list(times),
            "tmpf": "60.00",
            "dwpf": "50.00",
            "sknt": "10.00",
            "vsby": "10.00",
            "skyc1": "OVC",
            "skyl1": "800.00",
            "wxcodes": "M",
            "metar": [f"K{station} {t}" for t in times],
        }
    )
    return normalize_metar(
        raw,
        station_iata=station,
        station_icao=f"K{station}",
        iem_sid=station,
        settings=load_settings(),
    )


def by_type(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return dict(iter(frame.groupby("event_type")))


# --- Envelope -----------------------------------------------------------------------------------


def test_make_event_uses_the_documented_id() -> None:
    when = datetime(2026, 7, 15, 16, tzinfo=UTC)
    event = make_event(EventType.FLIGHT_OUT, "N1", when, when, {"flight_id": "x"})
    assert event.event_id == event_id("FLIGHT_OUT", "N1", when)


def test_envelope_rejects_naive_times() -> None:
    with pytest.raises(ValueError, match="naive"):
        make_event(EventType.CLOCK_TICK, "clock", datetime(2026, 7, 15), datetime(2026, 7, 15), {})


def test_envelope_stores_utc_whatever_offset_arrives() -> None:
    istanbul = datetime(2026, 7, 15, 19, tzinfo=UTC).astimezone()
    event = make_event(EventType.CLOCK_TICK, "clock", istanbul, istanbul, {})
    assert event.available_at.utcoffset() == timedelta(0)


def test_priority_covers_every_event_type_once() -> None:
    assert set(TYPE_PRIORITY) == set(EventType)
    assert sorted(TYPE_PRIORITY.values()) == list(range(len(EventType)))


# --- Flight events ------------------------------------------------------------------------------


def test_normal_flight_gives_schedule_and_four_movements_at_their_times() -> None:
    events = by_type(flight_events(flights(bts_row()), load_settings()))
    assert sorted(events) == [
        "FLIGHT_IN",
        "FLIGHT_OFF",
        "FLIGHT_ON",
        "FLIGHT_OUT",
        "FLIGHT_SCHEDULED",
    ]
    scheduled = events["FLIGHT_SCHEDULED"].iloc[0]
    # Departure 16:00 UTC, published 24 hours earlier.
    assert scheduled["available_at"] == pd.Timestamp("2026-07-14 16:00", tz="UTC")
    assert scheduled["event_time"] == scheduled["available_at"]
    assert events["FLIGHT_OUT"].iloc[0]["available_at"] == pd.Timestamp(
        "2026-07-15 16:10", tz="UTC"
    )
    assert events["FLIGHT_IN"].iloc[0]["available_at"] == pd.Timestamp("2026-07-15 20:00", tz="UTC")


def test_every_payload_validates_against_its_model() -> None:
    frame = flight_events(
        flights(
            bts_row(),
            bts_row(Flight_Number_Reporting_Airline="101", Cancelled="1.00", CancellationCode="B"),
            bts_row(Flight_Number_Reporting_Airline="102", Diverted="1.00", ArrDelay=None),
        ),
        load_settings(),
    )
    frame = pd.concat([frame, metar_events(metar_rows())], ignore_index=True)
    envelopes = list(iter_envelopes(order_events(frame)))
    assert {event.event_type for event in envelopes} == {
        EventType.FLIGHT_SCHEDULED,
        EventType.FLIGHT_OUT,
        EventType.FLIGHT_OFF,
        EventType.FLIGHT_ON,
        EventType.FLIGHT_IN,
        EventType.FLIGHT_CANCELLED,
        EventType.FLIGHT_DIVERTED,
        EventType.METAR_OBSERVED,
    }
    for event in envelopes:
        validate_payload(event)


def test_builder_ids_equal_the_common_id_function() -> None:
    frame = flight_events(flights(bts_row()), load_settings())
    for row in frame.itertuples():
        assert row.event_id == event_id(
            row.event_type, row.entity_key, row.event_time.to_pydatetime()
        )


def test_scheduled_payload_carries_time_zones_and_canonical_times() -> None:
    frame = flight_events(flights(bts_row()), load_settings())
    payload = json.loads(by_type(frame)["FLIGHT_SCHEDULED"].iloc[0]["payload_json"])
    assert payload["origin_tz"] == "America/Los_Angeles"
    assert payload["sched_dep_utc"] == "2026-07-15T16:00:00.000000Z"
    assert payload["flight_date_local"] == "2026-07-15"
    assert payload["flight_number"] == "100"


def test_cancelled_flight_gives_schedule_and_cancellation_at_scheduled_departure() -> None:
    frame = flight_events(flights(bts_row(Cancelled="1.00", CancellationCode="B")), load_settings())
    events = by_type(frame)
    assert sorted(events) == ["FLIGHT_CANCELLED", "FLIGHT_SCHEDULED"]
    assert events["FLIGHT_CANCELLED"].iloc[0]["available_at"] == pd.Timestamp(
        "2026-07-15 16:00", tz="UTC"
    )


def test_diverted_flight_has_out_off_and_diversion_at_scheduled_arrival() -> None:
    frame = flight_events(flights(bts_row(Diverted="1.00", ArrDelay=None)), load_settings())
    events = by_type(frame)
    assert sorted(events) == ["FLIGHT_DIVERTED", "FLIGHT_OFF", "FLIGHT_OUT", "FLIGHT_SCHEDULED"]
    assert events["FLIGHT_DIVERTED"].iloc[0]["available_at"] == pd.Timestamp(
        "2026-07-15 20:00", tz="UTC"
    )


def test_missing_tail_uses_the_flight_id_as_entity() -> None:
    frame = flight_events(flights(bts_row(Tail_Number=None)), load_settings())
    assert set(frame["entity_key"]) == {"2026-07-15_UA_100_SFO_ORD_0900"}


def test_schedule_lead_comes_from_config() -> None:
    settings = load_settings(events={"schedule_lead_hours": 6})
    frame = flight_events(flights(bts_row(), settings=settings), settings)
    assert by_type(frame)["FLIGHT_SCHEDULED"].iloc[0]["available_at"] == pd.Timestamp(
        "2026-07-15 10:00", tz="UTC"
    )


def test_metar_event_is_available_after_the_latency() -> None:
    event = metar_events(metar_rows()).iloc[0]
    assert event["event_time"] == pd.Timestamp("2026-07-15 15:56", tz="UTC")
    assert event["available_at"] == pd.Timestamp("2026-07-15 16:06", tz="UTC")
    assert event["entity_key"] == event["station"] == "SFO"


def test_two_reports_in_one_minute_keep_one_event() -> None:
    rows = metar_rows(times=("2026-07-15 15:56", "2026-07-15 15:56"))
    assert len(rows) == 1  # exact duplicates are already gone after normalizing
    special = rows.assign(raw_metar="KSFO SPECI later", vis_sm=2.0)
    events = metar_events(pd.concat([rows, special], ignore_index=True))
    assert len(events) == 1
    assert json.loads(events.iloc[0]["payload_json"])["raw_metar"] == "KSFO SPECI later"


# --- Order --------------------------------------------------------------------------------------


def test_schedule_publication_and_weather_at_one_instant_follow_the_priority() -> None:
    # A METAR and the flight's schedule become available at the same instant.
    frame = flight_events(flights(bts_row()), load_settings())
    weather = metar_events(metar_rows(times=("2026-07-14 15:50",)))
    ordered = order_events(pd.concat([frame, weather], ignore_index=True))
    first_two = list(ordered["event_type"].iloc[:2])
    assert first_two == ["METAR_OBSERVED", "FLIGHT_SCHEDULED"]


event_types = st.sampled_from([kind.value for kind in EventType])
event_rows = st.lists(
    st.tuples(
        event_types,
        st.sampled_from(["N1", "N2", "SFO", "ORD"]),
        st.integers(min_value=0, max_value=30),
    ),
    min_size=1,
    max_size=40,
    unique=True,
)


def frame_from(rows: list[tuple[str, str, int]]) -> pd.DataFrame:
    base = datetime(2026, 7, 15, tzinfo=UTC)
    records = []
    for kind, entity, minute in rows:
        when = base + timedelta(minutes=minute)
        records.append(
            {
                "event_id": event_id(kind, entity, when),
                "event_type": kind,
                "entity_key": entity,
                "event_time": pd.Timestamp(when),
                "available_at": pd.Timestamp(when),
                "flight_id": None,
                "station": None,
                "payload_json": "{}",
            }
        )
    return pd.DataFrame(records, columns=EVENT_COLUMNS)


@given(event_rows, st.randoms(use_true_random=False))
def test_order_is_total_and_ignores_input_order(
    rows: list[tuple[str, str, int]], shuffle: random.Random
) -> None:
    ordered = order_events(frame_from(rows))
    keys = [
        (row.available_at, TYPE_PRIORITY[EventType(row.event_type)], row.entity_key, row.event_id)
        for row in ordered.itertuples()
    ]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)
    shuffled = list(rows)
    shuffle.shuffle(shuffled)
    pd.testing.assert_frame_equal(order_events(frame_from(shuffled)), ordered)


@given(event_rows)
def test_content_hash_sees_any_change(rows: list[tuple[str, str, int]]) -> None:
    ordered = order_events(frame_from(rows))
    changed = ordered.copy()
    changed.loc[0, "payload_json"] = '{"x": 1}'
    assert content_hash(ordered) == content_hash(ordered.copy())
    assert content_hash(changed) != content_hash(ordered)


# --- Partitions ---------------------------------------------------------------------------------


def project(tmp_path: Path) -> Settings:
    config = tmp_path / "configs" / "default.yaml"
    config.parent.mkdir()
    config.write_text(
        (REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    settings = load_settings(config_file=config)
    month = flights(
        bts_row(FlightDate="2026-07-01", CRSDepTime="0600"),  # published on June 30
        bts_row(FlightDate="2026-07-15", Flight_Number_Reporting_Airline="101"),
        # Leaves July 31 at 22:00 local, which is August 1 in UTC.
        bts_row(FlightDate="2026-07-31", CRSDepTime="2200", Flight_Number_Reporting_Airline="102"),
    )
    path = processed_path(settings.data_path, "2026-07")
    path.parent.mkdir(parents=True)
    month.to_parquet(path)
    weather = metar_rows(times=("2026-06-30 23:00", "2026-07-15 15:56", "2026-08-01 05:00"))
    metar_path(settings.data_path, 2026).parent.mkdir(parents=True)
    weather.to_parquet(metar_path(settings.data_path, 2026))
    return settings


def test_build_writes_the_month_and_its_neighbours(tmp_path: Path) -> None:
    settings = project(tmp_path)
    results = build_event_log(settings, "2026-07", "2026-07")
    assert [result.month for result in results] == ["2026-06", "2026-07", "2026-08"]
    june = pd.read_parquet(partition_path(settings.data_path, "2026-06"))
    assert set(june["event_type"]) == {"FLIGHT_SCHEDULED", "METAR_OBSERVED"}
    august = pd.read_parquet(partition_path(settings.data_path, "2026-08"))
    assert "FLIGHT_OUT" in set(august["event_type"])
    total = sum(result.rows for result in results)
    assert total == 3 * 5 + 3


def test_build_twice_gives_identical_hashes_and_bytes(tmp_path: Path) -> None:
    settings = project(tmp_path)
    first = build_event_log(settings, "2026-07", "2026-07")
    first_bytes = [result.path.read_bytes() for result in first]
    second = build_event_log(settings, "2026-07", "2026-07")
    assert [r.content_hash for r in first] == [r.content_hash for r in second]
    assert first_bytes == [result.path.read_bytes() for result in second]


def test_partitions_hold_only_their_month_and_are_sorted_and_unique(tmp_path: Path) -> None:
    settings = project(tmp_path)
    for result in build_event_log(settings, "2026-07", "2026-07"):
        frame = pd.read_parquet(result.path)
        assert frame["available_at"].dt.strftime("%Y-%m").eq(result.month).all()
        assert frame["event_id"].is_unique
        pd.testing.assert_frame_equal(order_events(frame), frame)


def test_read_events_spans_partitions_and_cuts_at_the_bounds(tmp_path: Path) -> None:
    settings = project(tmp_path)
    build_event_log(settings, "2026-07", "2026-07")
    start = datetime(2026, 6, 30, 12, tzinfo=UTC)
    end = datetime(2026, 7, 1, 13, 15, tzinfo=UTC)  # after the July 1 departure at 13:10
    frame = read_events(settings.data_path, start, end)
    assert not frame.empty
    assert (frame["available_at"] >= start).all()
    assert (frame["available_at"] < end).all()
    assert frame["available_at"].dt.month.nunique() == 2


def test_build_without_flights_says_what_is_missing(tmp_path: Path) -> None:
    settings = project(tmp_path)
    with pytest.raises(FileNotFoundError, match="no processed flights"):
        build_event_log(settings, "2025-01", "2025-01")


def test_iter_envelopes_keeps_types_times_and_payloads() -> None:
    frame = order_events(flight_events(flights(bts_row()), load_settings()))
    events = list(iter_envelopes(frame))
    assert events[0].event_type is EventType.FLIGHT_SCHEDULED
    assert events[0].available_at == datetime(2026, 7, 14, 16, tzinfo=UTC)
    assert events[0].payload["flight_date_local"] == date(2026, 7, 15).isoformat()
