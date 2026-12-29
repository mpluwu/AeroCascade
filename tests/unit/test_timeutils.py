"""UTC helpers: naive input is rejected, offsets are normalized, the canonical form is unique."""

from datetime import UTC, datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cascade.common.timeutils import (
    ensure_utc,
    from_epoch_ms,
    month_range,
    month_start,
    next_month_start,
    parse_utc,
    to_epoch_ms,
    to_iso_utc,
    utc_now,
)

NAIVE = datetime(2026, 7, 15, 10, 0)
ISTANBUL = timezone(timedelta(hours=3))

# Bounded so that shifting by a time zone offset cannot overflow datetime's range.
instants = st.datetimes(
    min_value=datetime(1900, 1, 1), max_value=datetime(2100, 1, 1), timezones=st.just(UTC)
)
offsets = st.integers(min_value=-14 * 60, max_value=14 * 60).map(
    lambda minutes: timezone(timedelta(minutes=minutes))
)
epoch_ms = st.integers(min_value=-(10**12), max_value=4 * 10**12)


def test_utc_now_is_aware_utc() -> None:
    now = utc_now()
    assert now.tzinfo is UTC


@pytest.mark.parametrize("function", [ensure_utc, to_iso_utc, to_epoch_ms])
def test_naive_datetime_is_rejected(function: object) -> None:
    with pytest.raises(ValueError, match="naive"):
        function(NAIVE)  # type: ignore[operator]


def test_tzinfo_without_an_offset_counts_as_naive() -> None:
    class NoOffset(tzinfo):
        def utcoffset(self, _dt: datetime | None) -> None:
            return None

    with pytest.raises(ValueError, match="naive"):
        ensure_utc(datetime(2026, 7, 15, tzinfo=NoOffset()))


def test_ensure_utc_normalizes_offsets() -> None:
    converted = ensure_utc(datetime(2026, 7, 15, 13, 0, tzinfo=ISTANBUL))
    assert converted == datetime(2026, 7, 15, 10, 0, tzinfo=UTC)
    assert converted.utcoffset() == timedelta(0)


def test_ensure_utc_respects_dst_fold() -> None:
    # 01:30 happens twice in Chicago on 2026-11-01; fold says which, and they are an hour apart.
    chicago = ZoneInfo("America/Chicago")
    first = ensure_utc(datetime(2026, 11, 1, 1, 30, tzinfo=chicago, fold=0))
    second = ensure_utc(datetime(2026, 11, 1, 1, 30, tzinfo=chicago, fold=1))
    assert second - first == timedelta(hours=1)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-07-15T10:00:00Z", datetime(2026, 7, 15, 10, 0, tzinfo=UTC)),
        ("2026-07-15T00:00Z", datetime(2026, 7, 15, 0, 0, tzinfo=UTC)),  # replay CLI's form
        ("2026-07-15T13:00:00+03:00", datetime(2026, 7, 15, 10, 0, tzinfo=UTC)),
        ("2026-07-15T05:00:00-05:00", datetime(2026, 7, 15, 10, 0, tzinfo=UTC)),
        ("2026-07-15T10:00:00.250000+00:00", datetime(2026, 7, 15, 10, 0, 0, 250000, tzinfo=UTC)),
    ],
)
def test_parse_utc_accepts_z_and_offsets(text: str, expected: datetime) -> None:
    parsed = parse_utc(text)
    assert parsed == expected
    assert parsed.utcoffset() == timedelta(0)


@pytest.mark.parametrize("text", ["2026-07-15T10:00:00", "2026-07-15", "2026-07-15 10:00"])
def test_parse_utc_rejects_naive_text(text: str) -> None:
    with pytest.raises(ValueError, match="naive"):
        parse_utc(text)


def test_parse_utc_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_utc("not a time")


def test_canonical_form_has_a_fixed_shape() -> None:
    assert to_iso_utc(datetime(2026, 7, 15, 10, 0, tzinfo=UTC)) == "2026-07-15T10:00:00.000000Z"
    assert to_iso_utc(datetime(2026, 7, 15, 13, 0, tzinfo=ISTANBUL)) == (
        "2026-07-15T10:00:00.000000Z"
    )
    assert to_iso_utc(datetime(2026, 7, 15, 10, 0, 0, 5, tzinfo=UTC)) == (
        "2026-07-15T10:00:00.000005Z"
    )


@given(instants, offsets)
def test_same_instant_in_any_offset_has_the_same_canonical_form(
    instant: datetime, offset: timezone
) -> None:
    assert to_iso_utc(instant.astimezone(offset)) == to_iso_utc(instant)


@given(instants)
def test_canonical_form_round_trips_through_parse(instant: datetime) -> None:
    assert parse_utc(to_iso_utc(instant)) == instant


@given(instants, instants)
def test_canonical_form_sorts_by_time(first: datetime, second: datetime) -> None:
    assert (to_iso_utc(first) < to_iso_utc(second)) == (first < second)


def test_epoch_ms_known_values() -> None:
    assert to_epoch_ms(datetime(1970, 1, 1, tzinfo=UTC)) == 0
    assert to_epoch_ms(datetime(2026, 7, 15, 10, 0, tzinfo=UTC)) == 1784109600000
    assert from_epoch_ms(1784109600000) == datetime(2026, 7, 15, 10, 0, tzinfo=UTC)


def test_epoch_ms_is_exact_where_float_arithmetic_would_slip() -> None:
    # The float route gives int(1.001 * 1000) == 1000, one millisecond short.
    assert int(datetime(1970, 1, 1, 0, 0, 1, 1000, tzinfo=UTC).timestamp() * 1000) == 1000
    assert to_epoch_ms(datetime(1970, 1, 1, 0, 0, 1, 1000, tzinfo=UTC)) == 1001


def test_epoch_ms_floors_sub_millisecond_parts() -> None:
    assert to_epoch_ms(datetime(1970, 1, 1, 0, 0, 0, 1999, tzinfo=UTC)) == 1
    assert to_epoch_ms(datetime(1969, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)) == -1


def test_from_epoch_ms_is_utc() -> None:
    assert from_epoch_ms(0).tzinfo is UTC


@given(epoch_ms)
def test_epoch_ms_round_trip_from_integers(ms: int) -> None:
    assert to_epoch_ms(from_epoch_ms(ms)) == ms


@given(instants, offsets)
def test_epoch_ms_round_trip_from_datetimes(instant: datetime, offset: timezone) -> None:
    whole_ms = instant.replace(microsecond=instant.microsecond // 1000 * 1000)
    assert from_epoch_ms(to_epoch_ms(whole_ms.astimezone(offset))) == whole_ms


def test_month_range_includes_both_ends_and_crosses_a_year() -> None:
    assert month_range("2025-11", "2026-02") == ["2025-11", "2025-12", "2026-01", "2026-02"]
    assert month_range("2026-07", "2026-07") == ["2026-07"]


def test_inverted_month_range_raises() -> None:
    with pytest.raises(ValueError, match="inverted"):
        month_range("2026-08", "2026-07")


def test_malformed_month_raises() -> None:
    with pytest.raises(ValueError):
        month_range("2026-13", "2026-14")


def test_month_boundaries_are_utc_and_cross_a_year() -> None:
    assert month_start("2026-07") == datetime(2026, 7, 1, tzinfo=UTC)
    assert next_month_start("2026-12") == datetime(2027, 1, 1, tzinfo=UTC)
    assert next_month_start("2026-07") == datetime(2026, 8, 1, tzinfo=UTC)
