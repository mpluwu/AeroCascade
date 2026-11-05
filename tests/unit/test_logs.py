"""Structured logging: every line is JSON with a service name, from threads and libraries too."""

import io
import json
import logging
import string
import threading
import time
from collections.abc import Iterator
from typing import Any, NoReturn
from urllib.parse import quote

import numpy as np
import pytest
import structlog
from hypothesis import given
from hypothesis import strategies as st

from cascade.common.config import PostgresSettings
from cascade.common.db import build_conninfo
from cascade.common.logs import configure_logging, get_logger
from cascade.common.timeutils import parse_utc

SECRET = "hunter2"
# Bracket generated passwords with a marker, so a leaked tail fails as surely as a leaked head.
MARKER = "zqx"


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


def _reject_constant(name: str) -> NoReturn:
    """Fail on ``NaN`` and ``Infinity``: Python's parser accepts them, RFC 8259 parsers do not."""
    raise ValueError(f"{name} is not valid JSON")


def lines(stream: io.StringIO) -> list[dict[str, Any]]:
    """Parse every output line as strict JSON; anything else fails the test."""
    return [
        json.loads(line, parse_constant=_reject_constant) for line in stream.getvalue().splitlines()
    ]


def postgres_settings(password: str) -> PostgresSettings:
    """Build a postgres section that holds ``password``, for real connection strings."""
    return PostgresSettings(
        host="localhost",
        port=5432,
        database="cascade",
        user="cascade",
        readonly_user="cascade_ro",
        connect_timeout_s=5,
        password=password,
    )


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


# --- Secrets under other names and inside text ----------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        "pwd",
        "passwd",
        "DB_PASSWD",
        "passphrase",
        "apikey",
        "access_key_id",
        "AWS_ACCESS_KEY_ID",
        "credentials",
        "authorization",
        "Proxy-Authorization",
    ],
)
def test_other_secret_names_are_masked(key: str, stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("connecting", **{key: f"Bearer {SECRET}"})
    assert SECRET not in stream.getvalue()
    assert lines(stream)[0][key] == "***"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("login password=hunter2", "login password=***"),
        ("login password = hunter2 ok", "login password = *** ok"),
        ("POSTGRES_PASSWORD=hunter2", "POSTGRES_PASSWORD=***"),
        ("AWS_SECRET_ACCESS_KEY: hunter2", "AWS_SECRET_ACCESS_KEY: ***"),
        ("GET /x?api_key=hunter2", "GET /x?api_key=***"),
        ("X-Api-Key: hunter2", "X-Api-Key: ***"),
        ("Authorization: Bearer hunter2", "Authorization: ***"),
        ("Authorization: Basic aHVudGVyMg== sent", "Authorization: *** sent"),
        ("sent Bearer hunter2 upstream", "sent Bearer *** upstream"),
        ("""{"password": "hun ter2", "user": "x"}""", """{"password": *** "user": "x"}"""),
        ("""{'token': 'hunter2'}""", """{'token': ***"""),
        (
            "postgresql+psycopg2://cascade:hunter2@postgres:5432/mlflow",
            "postgresql+psycopg2://cascade:***@postgres:5432/mlflow",
        ),
        ("redis://:hunter2@redis:6379/0", "redis://:***@redis:6379/0"),
        ("s3://user:hun@ter2@minio:9000/b", "s3://user:***@minio:9000/b"),
        ("try http://u:hunter2@h:1/x then", "try http://u:***@h:1/x then"),
    ],
)
def test_secrets_inside_text_are_masked(text: str, expected: str, stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("own").info(text)
    logging.getLogger("foreign").info(text)
    get_logger("own").info("value", detail=text, nested={"items": [text]})
    assert "hunter2" not in stream.getvalue()
    assert "ter2" not in stream.getvalue()
    own, foreign, values = lines(stream)
    assert own["event"] == expected
    assert foreign["event"] == expected
    assert values["detail"] == expected
    assert values["nested"] == {"items": [expected]}


def test_stdlib_message_arguments_are_masked(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    logging.getLogger("lib").info("login password=%s", SECRET)
    assert lines(stream)[0]["event"] == "login password=***"


def test_conninfo_from_the_db_helper_is_masked_and_stays_readable(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("connecting", conninfo=build_conninfo(postgres_settings(SECRET)))
    assert lines(stream)[0]["conninfo"] == (
        "host=localhost port=5432 dbname=cascade user=cascade password=*** connect_timeout=5 "
        "options='-c timezone=UTC'"
    )


@given(st.text(st.characters(min_codepoint=32, max_codepoint=126), max_size=30))
def test_no_password_survives_in_a_conninfo(password: str) -> None:
    # libpq quoting depends on the characters, so spaces, quotes and backslashes all get a turn.
    stream = io.StringIO()
    configure_logging("svc", level="INFO", stream=stream)
    conninfo = build_conninfo(postgres_settings(f"{MARKER}{password}{MARKER}"))
    get_logger("x").info("connecting", conninfo=conninfo)
    logging.getLogger("lib").info("connecting %s", conninfo)
    assert MARKER not in stream.getvalue()


@given(st.text(string.ascii_letters + string.digits + "-_.~", max_size=30))
def test_no_url_safe_password_survives_in_a_backend_uri(password: str) -> None:
    # .env.example limits passwords to this alphabet because the MLflow backend URI embeds them.
    stream = io.StringIO()
    configure_logging("svc", level="INFO", stream=stream)
    uri = f"postgresql+psycopg2://cascade:{MARKER}{password}{MARKER}@postgres:5432/mlflow"
    get_logger("x").info("connecting", uri=uri)
    assert MARKER not in stream.getvalue()
    assert lines(stream)[0]["uri"] == "postgresql+psycopg2://cascade:***@postgres:5432/mlflow"


@given(st.text(st.characters(min_codepoint=32, max_codepoint=126), max_size=30))
def test_no_percent_encoded_password_survives_in_a_uri(password: str) -> None:
    stream = io.StringIO()
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("uri", uri=f"redis://u:{quote(MARKER + password + MARKER, safe='')}@h:1/0")
    assert lines(stream)[0]["uri"] == "redis://u:***@h:1/0"


def test_secrets_in_tracebacks_are_masked(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    try:
        raise RuntimeError(f"could not connect: host=db password={SECRET}")
    except RuntimeError:
        get_logger("x").exception("own failure")
        logging.getLogger("library").exception("foreign failure")
    assert SECRET not in stream.getvalue()
    assert all("password=***" in line["exception"] for line in lines(stream))


def test_objects_rendered_by_repr_are_masked(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("failed", error=RuntimeError(f"password={SECRET}"))
    assert SECRET not in stream.getvalue()
    # Masking runs to the next whitespace, so the closing "')" of the repr goes with the password.
    assert lines(stream)[0]["error"] == "RuntimeError('password=***"


@pytest.mark.parametrize(
    "text",
    [
        "token" * 20_000,
        "password=" * 11_000,
        'password="' + "a" * 100_000,
        "://u:" * 20_000,
        "a-" * 50_000,
    ],
)
def test_masking_stays_fast_on_long_repetitive_text(text: str, stream: io.StringIO) -> None:
    # A log call must never stall a service. The limit is about 100 times the normal time, so a
    # slow machine does not trip it, while the quadratic pattern this guards against took 20 s.
    configure_logging("svc", level="INFO", stream=stream)
    started = time.perf_counter()
    get_logger("x").info("long", detail=text)
    assert time.perf_counter() - started < 5
    assert len(lines(stream)) == 1


@pytest.mark.parametrize(
    "text",
    [
        "HTTP Request: GET https://example.test/ 200 OK",
        "http://localhost:5000/path/user@example.test",
        "http://localhost:5000?contact=user@example.test",
        "postgresql://cascade@postgres:5432/mlflow",
        "host=localhost port=5432 dbname=cascade user=cascade",
        "2026-07-15_UA_123_SFO_ORD_0905",
        "12:30 UTC, ratio=0.5",
    ],
)
def test_ordinary_text_is_left_alone(text: str, stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info(text, detail=text)
    [line] = lines(stream)
    assert (line["event"], line["detail"]) == (text, text)


# --- Every line is valid JSON ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "rendered"),
    [
        (float("nan"), "NaN"),
        (float("inf"), "Infinity"),
        (float("-inf"), "-Infinity"),
        (np.float64("nan"), "NaN"),
        (np.float64("inf"), "Infinity"),
    ],
)
def test_non_finite_floats_stay_valid_json_at_every_depth(
    value: float, rendered: str, stream: io.StringIO
) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info(
        "metric",
        top=value,
        mapping={"inner": {"pr_auc": value}},
        sequence=[value, 1.5],
        pair=(value,),
    )
    [line] = lines(stream)
    assert line["top"] == rendered
    assert line["mapping"] == {"inner": {"pr_auc": rendered}}
    assert line["sequence"] == [rendered, 1.5]
    assert line["pair"] == [rendered]


def test_non_finite_floats_from_context_reach_foreign_lines_as_valid_json(
    stream: io.StringIO,
) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    structlog.contextvars.bind_contextvars(pr_auc=float("nan"))
    logging.getLogger("library").info("foreign")
    assert lines(stream)[0]["pr_auc"] == "NaN"


def test_finite_numbers_keep_their_type(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("metric", ratio=0.25, count=3, flag=True, nothing=None)
    [line] = lines(stream)
    assert (line["ratio"], line["count"], line["flag"], line["nothing"]) == (0.25, 3, True, None)


def test_keys_json_cannot_encode_do_not_lose_the_line(stream: io.StringIO) -> None:
    # json.dumps raises on a tuple key, and logging would then drop the line and print to stderr.
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("grouped", counts={("SFO", "ORD"): 3, 120: 1})
    assert lines(stream)[0]["counts"] == {"('SFO', 'ORD')": 3, "120": 1}


# --- Setup ----------------------------------------------------------------------------------------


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
