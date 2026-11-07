"""UTC and OOOI rules, each pinned by a hand-computed row (chapter 03 section 2)."""

from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
import pytest

from cascade.common.config import load_settings
from cascade.normalize.flights import PROCESSED_COLUMNS, NormalizeReport, normalize_flights

AIRPORTS = pd.DataFrame(
    {
        "airport": ["SFO", "ORD", "EWR", "HNL", "NOTZ"],
        "tz": [
            "America/Los_Angeles",
            "America/Chicago",
            "America/New_York",
            "Pacific/Honolulu",
            None,
        ],
    }
)


def row(**overrides: Any) -> dict[str, Any]:
    """A normal 2026-07-15 SFO-ORD flight with the text values BTS writes."""
    base = {
        "FlightDate": "2026-07-15",
        "Reporting_Airline": "UA",
        "Tail_Number": "N12345",
        "Flight_Number_Reporting_Airline": "123",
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
        "source_row": 7,
    }
    return {**base, **overrides}


def normalize(*rows: dict[str, Any]) -> tuple[pd.DataFrame, NormalizeReport]:
    return normalize_flights(pd.DataFrame(list(rows)), AIRPORTS, load_settings())


def one(**overrides: Any) -> pd.Series:
    frame, _ = normalize(row(**overrides))
    assert len(frame) == 1
    return frame.iloc[0]


def utc(year: int, month: int, day: int, hour: int, minute: int = 0) -> pd.Timestamp:
    return pd.Timestamp(datetime(year, month, day, hour, minute, tzinfo=UTC))


def test_schema_has_every_column_of_the_spec_in_order() -> None:
    frame, _ = normalize(row())
    assert list(frame.columns) == PROCESSED_COLUMNS
    assert str(frame["sched_dep_utc"].dtype) == "datetime64[ns, UTC]"
    assert one()["flight_date_local"] == date(2026, 7, 15)


def test_ordinary_flight_all_oooi_offsets() -> None:
    flight = one()
    # 09:00 in Los Angeles in July is 16:00 UTC.
    assert flight["sched_dep_utc"] == utc(2026, 7, 15, 16)
    assert flight["sched_arr_utc"] == utc(2026, 7, 15, 20)
    assert flight["act_out_utc"] == utc(2026, 7, 15, 16, 10)
    assert flight["act_off_utc"] == utc(2026, 7, 15, 16, 30)
    assert flight["act_on_utc"] == utc(2026, 7, 15, 19, 50)
    assert flight["act_in_utc"] == utc(2026, 7, 15, 20, 0)
    assert not flight["time_inconsistent"]


def test_flight_id_keeps_the_scheduled_text_and_a_canonical_number() -> None:
    flight = one(Flight_Number_Reporting_Airline="0123", CRSDepTime="905")
    assert flight["flight_id"] == "2026-07-15_UA_123_SFO_ORD_0905"
    assert flight["flight_number"] == "123"


def test_2400_means_midnight_at_the_end_of_that_day() -> None:
    flight = one(CRSDepTime="2400")
    # 00:00 local on July 16 is 07:00 UTC on July 16.
    assert flight["sched_dep_utc"] == utc(2026, 7, 16, 7)
    assert flight["flight_date_local"] == date(2026, 7, 15)
    assert flight["flight_id"].endswith("_2400")


@pytest.mark.parametrize("value", ["2500", "1260", "2401", "abcd", None])
def test_impossible_departure_times_are_dropped_and_counted(value: str | None) -> None:
    frame, report = normalize(row(CRSDepTime=value))
    assert frame.empty
    assert report.dropped_bad_schedule == 1


@pytest.mark.parametrize("value", [None, "abc", "12.5x"])
def test_unusable_flight_numbers_are_dropped_and_counted(value: str | None) -> None:
    frame, report = normalize(row(Flight_Number_Reporting_Airline=value), row(source_row=9))
    assert list(frame["source_row"]) == [9]
    assert report.dropped_bad_schedule == 1


def test_missing_elapsed_time_is_dropped_and_counted() -> None:
    # Without it there is no scheduled arrival, which chapter 02 section 3 makes a critical field.
    frame, report = normalize(row(CRSElapsedTime=None))
    assert frame.empty
    assert report.dropped_bad_schedule == 1


def test_decimal_departure_time_is_accepted() -> None:
    assert one(CRSDepTime="905.00")["sched_dep_utc"] == utc(2026, 7, 15, 16, 5)


def test_red_eye_across_midnight_and_time_zones() -> None:
    # HNL 22:00 on July 15 is 08:00 UTC on July 16. Elapsed 500 min lands at 16:20 UTC, which is
    # 12:20 local in Newark: local clocks alone could not place this flight.
    flight = one(
        Origin="HNL",
        Dest="EWR",
        CRSDepTime="2200",
        CRSElapsedTime="500.00",
        DepDelay="-5.00",
        DepDelayMinutes="0.00",
        TaxiOut="15.00",
        AirTime="480.00",
        TaxiIn="5.00",
        ArrDelay="-5.00",
    )
    assert flight["sched_dep_utc"] == utc(2026, 7, 16, 8)
    assert flight["sched_arr_utc"] == utc(2026, 7, 16, 16, 20)
    assert flight["act_in_utc"] == utc(2026, 7, 16, 16, 15)
    assert not flight["time_inconsistent"]


def test_negative_delay_moves_actual_out_before_schedule() -> None:
    flight = one(DepDelay="-7.00", DepDelayMinutes="0.00", ArrDelay="-7.00")
    assert flight["act_out_utc"] == utc(2026, 7, 15, 15, 53)
    assert flight["dep_delay_min"] == -7.0
    assert flight["dep_delay_minutes"] == 0.0


def test_spring_forward_gap_shifts_forward_not_dropped() -> None:
    # 02:30 on 2026-03-08 does not exist in Los Angeles; the clock jumps from 02:00 to 03:00 PDT.
    flight = one(FlightDate="2026-03-08", CRSDepTime="0230")
    assert flight["sched_dep_utc"] == utc(2026, 3, 8, 10)  # 03:00 PDT


def test_spring_forward_elapsed_minutes_are_true_minutes() -> None:
    # 01:30 PST + 120 elapsed minutes is 04:30 PDT on the clock, but exactly 2 hours later in UTC.
    flight = one(FlightDate="2026-03-08", CRSDepTime="0130", CRSElapsedTime="120.00")
    assert flight["sched_dep_utc"] == utc(2026, 3, 8, 9, 30)
    assert flight["sched_arr_utc"] == utc(2026, 3, 8, 11, 30)


def test_fall_back_hour_is_dropped_and_counted() -> None:
    # 01:30 on 2026-11-01 happens twice in Los Angeles.
    frame, report = normalize(row(FlightDate="2026-11-01", CRSDepTime="0130"))
    assert frame.empty
    assert report.dropped_ambiguous_local_time == 1


def test_fall_back_day_outside_the_repeated_hour_is_fine() -> None:
    before = one(FlightDate="2026-11-01", CRSDepTime="0030")
    after = one(FlightDate="2026-11-01", CRSDepTime="0300")
    assert before["sched_dep_utc"] == utc(2026, 11, 1, 7, 30)  # PDT
    assert after["sched_dep_utc"] == utc(2026, 11, 1, 11)  # PST


def test_cancelled_flight_keeps_its_row_with_no_actual_times() -> None:
    flight = one(
        Cancelled="1.00",
        CancellationCode="B",
        DepDelay=None,
        DepDelayMinutes=None,
        DepDel15=None,
        TaxiOut=None,
        AirTime=None,
        TaxiIn=None,
        ArrDelay=None,
    )
    assert flight["cancelled"]
    assert flight["cancellation_code"] == "B"
    for column in ("act_out_utc", "act_off_utc", "act_on_utc", "act_in_utc"):
        assert pd.isna(flight[column]), column
    assert pd.isna(flight["del15"])
    assert not flight["time_inconsistent"]


def test_cancelled_flight_that_left_the_gate_still_has_no_actual_times() -> None:
    # BTS can carry a departure delay on a flight that came back; the spec has no OOOI for those.
    flight = one(Cancelled="1.00", CancellationCode="A")
    assert pd.isna(flight["act_out_utc"])


def test_diverted_flight_has_out_and_off_but_no_on_or_in() -> None:
    flight = one(Diverted="1.00", ArrDelay=None, TaxiIn=None)
    assert flight["diverted"]
    assert flight["act_out_utc"] == utc(2026, 7, 15, 16, 10)
    assert flight["act_off_utc"] == utc(2026, 7, 15, 16, 30)
    assert pd.isna(flight["act_on_utc"])
    assert pd.isna(flight["act_in_utc"])
    assert not flight["time_inconsistent"]


def test_del15_keeps_the_bts_value() -> None:
    assert bool(one(DepDelay="20.00", DepDelayMinutes="20.00", DepDel15="1.00")["del15"]) is True
    assert bool(one(DepDel15="0.00")["del15"]) is False


def test_missing_tail_stays_missing_and_is_counted() -> None:
    frame, report = normalize(row(Tail_Number=None))
    assert pd.isna(frame.iloc[0]["tail_number"])
    assert report.missing_tail == 1


def test_inconsistent_times_are_flagged_and_kept() -> None:
    # OOOI gives act_in 20:00; ArrDelay 30 expects 20:30.
    frame, report = normalize(row(ArrDelay="30.00"))
    assert frame.iloc[0]["time_inconsistent"]
    assert report.time_inconsistent == 1
    assert report.arrived_checked == 1
    assert report.time_consistency == 0.0


def test_tolerance_boundary_is_inclusive() -> None:
    assert not one(ArrDelay="5.00")["time_inconsistent"]
    assert one(ArrDelay="6.00")["time_inconsistent"]


def test_a_row_that_cannot_be_checked_is_not_called_inconsistent() -> None:
    flight = one(TaxiIn=None)
    assert pd.isna(flight["act_in_utc"])
    assert not flight["time_inconsistent"]


def test_unknown_airport_and_airport_without_a_time_zone_are_dropped_and_counted() -> None:
    frame, report = normalize(row(Dest="ZZZ"), row(Origin="NOTZ"), row())
    assert len(frame) == 1
    assert report.dropped_unknown_airport == 2


def test_excluded_airport_is_dropped_and_counted() -> None:
    settings = load_settings(
        scope={"exclude_airports": ["ORD"]},
    )
    frame, report = normalize_flights(pd.DataFrame([row(), row(Dest="EWR")]), AIRPORTS, settings)
    assert list(frame["dest"]) == ["EWR"]
    assert report.dropped_excluded_airport == 1


def test_one_tail_on_two_legs_at_the_same_instant_loses_its_tail_on_both() -> None:
    frame, report = normalize(
        row(Flight_Number_Reporting_Airline="1"),
        row(Flight_Number_Reporting_Airline="2", Origin="EWR", Dest="ORD", CRSDepTime="1200"),
        row(Flight_Number_Reporting_Airline="3", CRSDepTime="1300"),
    )
    # 09:00 in Los Angeles and 12:00 in Newark are the same instant; 13:00 is not.
    assert frame["tail_number"].isna().tolist() == [True, True, False]
    assert report.tail_conflicts_cleared == 2
    assert report.missing_tail == 2


def test_duplicate_flight_ids_keep_the_first_row_in_source_order() -> None:
    frame, report = normalize(row(source_row=1), row(source_row=2, DepDelay="99.00"))
    assert list(frame["source_row"]) == [1]
    assert report.dropped_duplicate_flight_id == 1


def test_every_input_row_is_accounted_for() -> None:
    frame, report = normalize(
        row(),
        row(Dest="ZZZ"),
        row(CRSDepTime="9999"),
        row(FlightDate="2026-11-01", CRSDepTime="0130"),
        row(source_row=9),
    )
    dropped = (
        report.dropped_unknown_airport
        + report.dropped_bad_schedule
        + report.dropped_ambiguous_local_time
        + report.dropped_duplicate_flight_id
        + report.dropped_excluded_airport
    )
    assert report.rows_in == 5
    assert report.rows_out == len(frame) == 1
    assert report.rows_out + dropped == report.rows_in


def test_output_order_is_stable_whatever_the_input_order() -> None:
    rows = [row(CRSDepTime=f"{hour:02d}00", source_row=hour) for hour in range(5, 12)]
    forward, _ = normalize(*rows)
    backward, _ = normalize(*reversed(rows))
    pd.testing.assert_frame_equal(forward, backward)


def test_analysis_only_delay_causes_are_kept_as_numbers() -> None:
    assert one(WeatherDelay="12.00")["cause_weather_min"] == 12.0
