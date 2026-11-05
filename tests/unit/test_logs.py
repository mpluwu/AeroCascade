"""Structured logging: every line is JSON with a service name, from threads and libraries too."""

import io
import json
import logging
import threading
from collections.abc import Iterator
from typing import Any

import pytest
import structlog

from cascade.common.logs import configure_logging, get_logger
from cascade.common.timeutils import parse_utc


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    """Put global logging state back, so a handler on a closed stream cannot outlive its test."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
    structlog.contextvars.clear_contextvars()
    structlog.reset_defaults()


@pytest.fixture
def stream() -> io.StringIO:
    """Return an in-memory stream for one test's log output."""
    return io.StringIO()


def lines(stream: io.StringIO) -> list[dict[str, Any]]:
    """Parse every output line as JSON; a non-JSON line fails the test."""
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_structlog_line_has_the_required_fields(stream: io.StringIO) -> None:
    configure_logging("scorer", level="INFO", stream=stream)
    get_logger("cascade.test").info("scored", flight_id="F1", count=3)
    [line] = lines(stream)
    assert line["event"] == "scored"
    assert line["level"] == "info"
    assert line["service"] == "scorer"
    assert line["logger"] == "cascade.test"
    assert line["flight_id"] == "F1"
    assert line["count"] == 3


def test_timestamp_is_utc_iso(stream: io.StringIO) -> None:
    configure_logging("scorer", level="INFO", stream=stream)
    get_logger("x").info("hello")
    [line] = lines(stream)
    assert line["timestamp"].endswith("Z")
    assert parse_utc(line["timestamp"]).utcoffset().total_seconds() == 0


def test_stdlib_logs_use_the_same_format(stream: io.StringIO) -> None:
    configure_logging("scorer", level="INFO", stream=stream)
    logging.getLogger("httpx").info("HTTP Request: %s %s", "GET", "https://example.test/")
    [line] = lines(stream)
    assert line["event"] == "HTTP Request: GET https://example.test/"
    assert line["level"] == "info"
    assert line["service"] == "scorer"
    assert line["logger"] == "httpx"
    assert parse_utc(line["timestamp"]).utcoffset().total_seconds() == 0


def test_service_is_on_lines_from_worker_threads(stream: io.StringIO) -> None:
    configure_logging("processor", level="INFO", stream=stream)

    def work() -> None:
        get_logger("worker").info("from structlog")
        logging.getLogger("library").info("from stdlib")

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert [(line["event"], line["service"]) for line in lines(stream)] == [
        ("from structlog", "processor"),
        ("from stdlib", "processor"),
    ]


def test_contextvars_reach_both_kinds_of_line(stream: io.StringIO) -> None:
    configure_logging("processor", level="INFO", stream=stream)
    structlog.contextvars.bind_contextvars(sim_run_id="sim-1", event_id="e-1")
    get_logger("x").info("own")
    logging.getLogger("library").info("foreign")
    for line in lines(stream):
        assert line["sim_run_id"] == "sim-1"
        assert line["event_id"] == "e-1"


@pytest.mark.parametrize(
    "key",
    [
        "password",
        "POSTGRES_PASSWORD",
        "aws_secret_access_key",
        "auth_token",
        "api_key",
        "X-Api-Key",
    ],
)
def test_secret_named_keys_are_masked(key: str, stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("connecting", **{key: "hunter2"})
    assert "hunter2" not in stream.getvalue()
    assert lines(stream)[0][key] == "***"


def test_masking_reaches_nested_values(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info(
        "sent",
        headers={"X-Api-Key": "hunter2", "Accept": "json"},
        attempts=[{"token": "hunter2", "n": 1}],
    )
    assert "hunter2" not in stream.getvalue()
    [line] = lines(stream)
    assert line["headers"] == {"X-Api-Key": "***", "Accept": "json"}
    assert line["attempts"] == [{"token": "***", "n": 1}]


def test_masking_covers_bound_context(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    structlog.contextvars.bind_contextvars(password="hunter2")
    get_logger("x").info("hello")
    assert "hunter2" not in stream.getvalue()


def test_ordinary_keys_are_left_alone(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("hello", user="cascade", host="localhost")
    [line] = lines(stream)
    assert (line["user"], line["host"]) == ("cascade", "localhost")


def test_setup_is_idempotent(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("once")
    logging.getLogger("library").info("once too")
    assert len(lines(stream)) == 2


def test_reconfiguring_replaces_service_and_stream(stream: io.StringIO) -> None:
    other = io.StringIO()
    logger = get_logger("x")
    configure_logging("first", level="INFO", stream=other)
    logger.info("a")
    configure_logging("second", level="INFO", stream=stream)
    logger.info("b")
    assert [line["service"] for line in lines(other)] == ["first"]
    assert [line["service"] for line in lines(stream)] == ["second"]


def test_logger_used_before_setup_still_follows_it(stream: io.StringIO) -> None:
    logger = get_logger("early")
    configure_logging("svc", level="INFO", stream=io.StringIO())
    logger.info("cached?")
    configure_logging("svc-later", level="INFO", stream=stream)
    logger.info("after")
    assert lines(stream)[0]["service"] == "svc-later"


def test_level_filters_both_kinds_of_line(stream: io.StringIO) -> None:
    configure_logging("svc", level="WARNING", stream=stream)
    get_logger("x").info("hidden")
    logging.getLogger("library").info("hidden")
    get_logger("x").warning("shown")
    assert [line["event"] for line in lines(stream)] == ["shown"]


def test_level_defaults_to_the_config_value(stream: io.StringIO) -> None:
    configure_logging("svc", stream=stream)
    assert logging.getLogger().level == logging.INFO


def test_default_stream_is_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("svc", level="INFO")
    get_logger("x").info("to stdout")
    captured = capsys.readouterr()
    assert json.loads(captured.out)["event"] == "to stdout"
    assert captured.err == ""


def test_exceptions_stay_on_one_json_line(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        get_logger("x").exception("own failure")
        logging.getLogger("library").exception("foreign failure")
    own, foreign = lines(stream)
    assert "RuntimeError: boom" in own["exception"]
    assert "RuntimeError: boom" in foreign["exception"]
    assert own["level"] == "error"
