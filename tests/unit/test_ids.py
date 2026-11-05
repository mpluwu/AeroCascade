"""Deterministic ids: golden literals lock the formats, because stored rows depend on them forever.

The golden uuids were computed once from the namespace literal and the format strings below with
plain ``uuid.uuid5``, not through ``cascade.common.ids``. If one of these tests fails, the code has
changed an id format, and the fix is to restore the format rather than update the literal.
"""

import subprocess
import sys
import uuid
from datetime import UTC, date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cascade.common.ids import NAMESPACE, event_id, flight_id, prediction_id, request_id

NAMESPACE_LITERAL = "7ea521dd-e4ec-5d85-b870-735355142ac0"
SIM_RUN = "sim-20261205-a1b2c3"
FLIGHT = "2026-07-15_UA_123_SFO_ORD_0905"
EVENT_TIME = datetime(2026, 7, 15, 10, 0, tzinfo=UTC)
SNAPSHOT = datetime(2026, 7, 15, 14, 0, tzinfo=UTC)

instants = st.datetimes(
    min_value=datetime(1990, 1, 1), max_value=datetime(2100, 1, 1), timezones=st.just(UTC)
)
offsets = st.integers(min_value=-14 * 60, max_value=14 * 60).map(
    lambda minutes: timezone(timedelta(minutes=minutes))
)
# "|" separates fields, so a value holding it could collide; real keys never contain one.
fields = st.text(st.characters(exclude_characters="|", codec="utf-8"), min_size=1, max_size=20)


def test_namespace_is_the_fixed_literal() -> None:
    assert uuid.UUID(NAMESPACE_LITERAL) == NAMESPACE


# --- Golden values --------------------------------------------------------------------------------


def test_golden_flight_id() -> None:
    assert flight_id("2026-07-15", "UA", 123, "SFO", "ORD", "0905") == FLIGHT


def test_golden_event_id() -> None:
    assert event_id("FLIGHT_OUT", "N12345", EVENT_TIME) == "64c38825-20d4-527e-a896-a5cd951d30fe"


def test_golden_request_id() -> None:
    assert (
        request_id(SIM_RUN, FLIGHT, SNAPSHOT, "time:h120") == "0f55d1b7-e9e3-5420-bf9e-8624006e68b5"
    )


def test_golden_prediction_id() -> None:
    assert (
        prediction_id(SIM_RUN, FLIGHT, SNAPSHOT, "time:h120", 7, "champion")
        == "dbc0c1eb-6eed-5cf4-937d-81e7b0ed21c8"
    )


def test_ids_follow_the_documented_formats() -> None:
    namespace = uuid.UUID(NAMESPACE_LITERAL)
    iso = "2026-07-15T14:00:00.000000Z"
    assert event_id("X", "K", SNAPSHOT) == str(uuid.uuid5(namespace, f"X|K|{iso}"))
    assert request_id("R", "F", SNAPSHOT, "T") == str(uuid.uuid5(namespace, f"R|F|{iso}|T"))
    assert prediction_id("R", "F", SNAPSHOT, "T", "9", "A") == str(
        uuid.uuid5(namespace, f"R|F|{iso}|T|9|A")
    )


# --- flight_id input handling ---------------------------------------------------------------------


@pytest.mark.parametrize("flight_date", [date(2026, 7, 5), "2026-07-05", "20260705"])
def test_flight_date_always_renders_as_yyyy_mm_dd(flight_date: date | str) -> None:
    assert flight_id(flight_date, "UA", 1, "SFO", "ORD", "0100") == "2026-07-05_UA_1_SFO_ORD_0100"


@pytest.mark.parametrize(
    "flight_date",
    [
        datetime(2026, 7, 5, 23, 59),
        datetime(2026, 7, 6, 2, 0, tzinfo=UTC),
        datetime(2026, 7, 5, 19, 0, tzinfo=timezone(timedelta(hours=-7))),
        pd.Timestamp("2026-07-05 23:59"),
        pd.Timestamp("2026-07-06 02:00", tz="UTC"),
    ],
)
def test_a_datetime_is_not_a_flight_date(flight_date: datetime) -> None:
    # One instant has two calendar dates in two zones, so a datetime could give one flight two ids.
    with pytest.raises(ValueError, match="flight_date"):
        flight_id(flight_date, "UA", 1, "SFO", "ORD", "0100")


@pytest.mark.parametrize("bad", ["2026-07-05T10:00", "07/05/2026", "not a date", ""])
def test_bad_flight_date_is_rejected(bad: str) -> None:
    with pytest.raises(ValueError):
        flight_id(bad, "UA", 1, "SFO", "ORD", "0100")


@pytest.mark.parametrize("bad", ["905", "09050", "9:05", "09a5", "", " 905", "٠٩٠٥", "0905\n"])
def test_crs_dep_must_be_four_ascii_digits(bad: str) -> None:
    with pytest.raises(ValueError, match="crs_dep_hhmm"):
        flight_id("2026-07-05", "UA", 1, "SFO", "ORD", bad)


@pytest.mark.parametrize("value", ["0000", "0905", "2359", "2400"])
def test_crs_dep_accepts_real_values_including_2400(value: str) -> None:
    assert flight_id("2026-07-05", "UA", 1, "SFO", "ORD", value).endswith(f"_{value}")


def test_flight_number_as_int_or_str_gives_the_same_id() -> None:
    assert flight_id("2026-07-05", "UA", 123, "SFO", "ORD", "0100") == flight_id(
        "2026-07-05", "UA", "123", "SFO", "ORD", "0100"
    )


@pytest.mark.parametrize("number", ["0123", "00123", np.int64(123), np.int32(123), np.uint16(123)])
def test_every_spelling_of_a_flight_number_gives_one_id(number: object) -> None:
    # A numpy integer is what a pandas row holds, so it has to work the same as an int.
    assert flight_id("2026-07-05", "UA", number, "SFO", "ORD", "0905") == (
        "2026-07-05_UA_123_SFO_ORD_0905"
    )


def test_flight_number_zero_is_a_number() -> None:
    assert flight_id("2026-07-05", "UA", "000", "SFO", "ORD", "0100") == (
        "2026-07-05_UA_0_SFO_ORD_0100"
    )


@pytest.mark.parametrize(
    "bad",
    [
        123.0,
        np.float64(123.0),
        np.float32(123.0),
        float("nan"),
        "123.0",
        "1e3",
        "12a",
        "",
        " 123",
        "123\n",
        "-123",
        "+123",
        "١٢٣",
        -123,
        True,
        np.True_,
        None,
        pd.NA,
    ],
)
def test_flight_number_rejects_floats_text_and_missing_values(bad: object) -> None:
    with pytest.raises(ValueError, match="flight_number"):
        flight_id("2026-07-05", "UA", bad, "SFO", "ORD", "0100")


def test_a_pandas_column_with_a_missing_value_is_refused() -> None:
    # The real way this goes wrong: one NaN turns the whole column into floats.
    column = pd.Series([123, None])
    with pytest.raises(ValueError, match="flight_number"):
        flight_id("2026-07-05", "UA", column.iloc[0], "SFO", "ORD", "0100")


def test_flight_number_from_an_integer_pandas_column_works() -> None:
    assert flight_id("2026-07-05", "UA", pd.Series([123]).iloc[0], "SFO", "ORD", "0100") == (
        "2026-07-05_UA_123_SFO_ORD_0100"
    )


@pytest.mark.parametrize("field", ["carrier", "origin", "dest"])
@pytest.mark.parametrize("bad", ["ua", "Ua", " UA", "UA ", "U A", "", "U_A", "Ü", "UA\n"])
def test_codes_must_be_uppercase_alphanumeric(field: str, bad: str) -> None:
    parts = {"carrier": "UA", "origin": "SFO", "dest": "ORD"}
    parts[field] = bad
    with pytest.raises(ValueError, match=field):
        flight_id("2026-07-05", parts["carrier"], 1, parts["origin"], parts["dest"], "0100")


@pytest.mark.parametrize("field", ["carrier", "origin", "dest"])
@pytest.mark.parametrize("bad", [None, 7, float("nan")])
def test_a_code_must_be_text(field: str, bad: object) -> None:
    parts: dict[str, object] = {"carrier": "UA", "origin": "SFO", "dest": "ORD"}
    parts[field] = bad
    with pytest.raises(ValueError, match=field):
        flight_id("2026-07-05", parts["carrier"], 1, parts["origin"], parts["dest"], "0100")


@pytest.mark.parametrize(("carrier", "airport"), [("9E", "BQN"), ("G4", "1B1"), ("B6", "SJU")])
def test_codes_may_hold_digits_as_real_ones_do(carrier: str, airport: str) -> None:
    assert flight_id("2026-07-05", carrier, 1, airport, "ORD", "0100") == (
        f"2026-07-05_{carrier}_1_{airport}_ORD_0100"
    )


@given(
    st.integers(min_value=0, max_value=9999),
    st.from_regex(r"[A-Z0-9]{2}", fullmatch=True),
    st.from_regex(r"[A-Z0-9]{3}", fullmatch=True),
    st.from_regex(r"[A-Z0-9]{3}", fullmatch=True),
)
def test_a_valid_flight_id_always_splits_back_into_its_parts(
    number: int, carrier: str, origin: str, dest: str
) -> None:
    built = flight_id("2026-07-05", carrier, number, origin, dest, "0100")
    assert built.split("_") == ["2026-07-05", carrier, str(number), origin, dest, "0100"]
    assert built == flight_id("2026-07-05", carrier, f"{number:04d}", origin, dest, "0100")


# --- Determinism ----------------------------------------------------------------------------------


@given(instants, offsets)
def test_equal_instants_in_any_offset_give_equal_ids(instant: datetime, offset: timezone) -> None:
    shifted = instant.astimezone(offset)
    assert event_id("FLIGHT_OUT", "N1", shifted) == event_id("FLIGHT_OUT", "N1", instant)
    assert request_id("R", "F", shifted, "T") == request_id("R", "F", instant, "T")
    assert prediction_id("R", "F", shifted, "T", 1, "A") == prediction_id(
        "R", "F", instant, "T", 1, "A"
    )


def test_same_inputs_give_the_same_id_in_a_fresh_interpreter() -> None:
    # Guards against anything process-specific, such as hash randomization, entering an id.
    code = (
        "from datetime import datetime, UTC\n"
        "from cascade.common.ids import event_id\n"
        "print(event_id('E', 'K', datetime(2026, 1, 1, tzinfo=UTC)))"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("1", "2")
    }
    assert outputs == {event_id("E", "K", datetime(2026, 1, 1, tzinfo=UTC)) + "\n"}


@given(fields, fields, instants, fields, instants)
def test_changing_any_event_field_changes_the_id(
    event_type: str, key: str, when: datetime, other: str, other_when: datetime
) -> None:
    base = event_id(event_type, key, when)
    if other != event_type:
        assert event_id(other, key, when) != base
    if other != key:
        assert event_id(event_type, other, when) != base
    if other_when != when:
        assert event_id(event_type, key, other_when) != base


@given(fields, fields, instants, fields, fields, fields, fields, instants)
def test_changing_any_prediction_field_changes_the_id(
    sim_run: str,
    flight: str,
    when: datetime,
    trigger: str,
    version: str,
    alias: str,
    other: str,
    other_when: datetime,
) -> None:
    base = prediction_id(sim_run, flight, when, trigger, version, alias)
    if other != sim_run:
        assert prediction_id(other, flight, when, trigger, version, alias) != base
    if other != flight:
        assert prediction_id(sim_run, other, when, trigger, version, alias) != base
    if other_when != when:
        assert prediction_id(sim_run, flight, other_when, trigger, version, alias) != base
    if other != trigger:
        assert prediction_id(sim_run, flight, when, other, version, alias) != base
    if other != version:
        assert prediction_id(sim_run, flight, when, trigger, other, alias) != base
    if other != alias:
        assert prediction_id(sim_run, flight, when, trigger, version, other) != base


@given(fields, fields, instants, fields, fields, instants)
def test_changing_any_request_field_changes_the_id(
    sim_run: str, flight: str, when: datetime, trigger: str, other: str, other_when: datetime
) -> None:
    base = request_id(sim_run, flight, when, trigger)
    if other != sim_run:
        assert request_id(other, flight, when, trigger) != base
    if other != flight:
        assert request_id(sim_run, other, when, trigger) != base
    if other_when != when:
        assert request_id(sim_run, flight, other_when, trigger) != base
    if other != trigger:
        assert request_id(sim_run, flight, when, other) != base


def test_flight_id_changes_with_every_field() -> None:
    base = ("2026-07-05", "UA", 1, "SFO", "ORD", "0100")
    changed = (
        ("2026-07-06", "UA", 1, "SFO", "ORD", "0100"),
        ("2026-07-05", "DL", 1, "SFO", "ORD", "0100"),
        ("2026-07-05", "UA", 2, "SFO", "ORD", "0100"),
        ("2026-07-05", "UA", 1, "LAX", "ORD", "0100"),
        ("2026-07-05", "UA", 1, "SFO", "DEN", "0100"),
        ("2026-07-05", "UA", 1, "SFO", "ORD", "0200"),
    )
    assert all(flight_id(*other) != flight_id(*base) for other in changed)


def test_naive_times_are_rejected_in_every_id() -> None:
    naive = datetime(2026, 7, 15, 10, 0)
    with pytest.raises(ValueError, match="naive"):
        flight_id(naive, "UA", 1, "SFO", "ORD", "0100")
    with pytest.raises(ValueError, match="naive"):
        event_id("E", "K", naive)
    with pytest.raises(ValueError, match="naive"):
        request_id("R", "F", naive, "T")
    with pytest.raises(ValueError, match="naive"):
        prediction_id("R", "F", naive, "T", 1, "A")
