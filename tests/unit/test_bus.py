"""InMemoryBus and the envelope wire format (chapter 03 sections 6 and 7)."""

from datetime import UTC, datetime

import pytest

from cascade.common.timeutils import to_epoch_ms
from cascade.events.bus import InMemoryBus, decode_event, encode_event
from cascade.events.schemas import EventType, make_event

WHEN = datetime(2026, 7, 15, 16, tzinfo=UTC)


def test_groups_read_independently_and_continue_where_they_stopped() -> None:
    bus = InMemoryBus()
    bus.publish("t", "k1", b"1", {})
    bus.publish("t", "k2", b"2", {})
    assert [m.value for m in bus.consume(["t"], "a")] == [b"1", b"2"]
    assert list(bus.consume(["t"], "a")) == []
    bus.publish("t", "k3", b"3", {})
    assert [m.value for m in bus.consume(["t"], "a")] == [b"3"]
    assert [m.offset for m in bus.consume(["t"], "b")] == [0, 1, 2]


def test_a_partly_read_iterator_keeps_the_rest_for_later() -> None:
    bus = InMemoryBus()
    for index in range(3):
        bus.publish("t", "k", str(index).encode(), {})
    first = next(bus.consume(["t"], "g"))
    assert first.value == b"0"
    assert [m.value for m in bus.consume(["t"], "g")] == [b"1", b"2"]


def test_published_headers_cannot_be_changed_through_the_callers_dict() -> None:
    bus = InMemoryBus()
    headers = {"a": "1"}
    bus.publish("t", "k", b"", headers)
    headers["a"] = "2"
    assert next(bus.consume(["t"], "g")).headers == {"a": "1"}


def test_round_trip_keeps_the_envelope_and_sets_the_headers() -> None:
    event = make_event(
        EventType.FLIGHT_CANCELLED,
        "N1",
        WHEN,
        WHEN,
        {"flight_id": "f", "cancellation_code": "B"},
        sim_run_id="sim-1",
    )
    key, value, headers = encode_event(event)
    assert key == "N1"
    assert headers == {
        "sim_run_id": "sim-1",
        "event_type": "FLIGHT_CANCELLED",
        "available_at_ms": str(to_epoch_ms(WHEN)),
    }
    assert decode_event(value) == event


def test_decode_rejects_a_bad_payload() -> None:
    event = make_event(EventType.FLIGHT_CANCELLED, "N1", WHEN, WHEN, {"flight": "f"})
    with pytest.raises(ValueError):
        decode_event(encode_event(event)[1])


def test_decode_rejects_a_type_with_no_payload_model() -> None:
    event = make_event(EventType.TAF_ISSUED, "SFO", WHEN, WHEN, {})
    with pytest.raises(ValueError, match="no payload model"):
        decode_event(encode_event(event)[1])


def test_decode_rejects_text_that_is_not_an_envelope() -> None:
    with pytest.raises(ValueError):
        decode_event(b'{"event_type": "FLIGHT_OUT"}')
