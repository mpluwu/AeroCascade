"""Structured logging: every line is JSON with a service name, from threads and libraries too."""

import io
import json
import logging
import os
import string
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, NoReturn
from urllib.parse import quote

import numpy as np
import pandas as pd
import pytest
import structlog
from hypothesis import given
from hypothesis import strategies as st

from cascade.common.config import PostgresSettings, get_settings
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
    logging.captureWarnings(False)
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
    get_logger("x").info("hello", user="cascade", host="localhost", author="alice")
    [line] = lines(stream)
    assert (line["user"], line["host"], line["author"]) == ("cascade", "localhost", "alice")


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
        "cookie",
        "Set-Cookie",
        "session_cookies",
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
        ("password => hunter2", "password => ***"),
        ("password=>hunter2 ok", "password=>*** ok"),
        ("""{"password" => "hun ter2", "user" => "x"}""", """{"password" => *** "user" => "x"}"""),
        (":api_key => hunter2", ":api_key => ***"),
        ("db_passwd: hunter2", "db_passwd: ***"),
        ("PWD=hunter2", "PWD=***"),
        ("Cookie: session=hunter2", "Cookie: ***"),
        ("Cookie: a=1; session=hunter2; b=ter2", "Cookie: ***"),
        ("Set-Cookie: session=hunter2; Path=/; HttpOnly", "Set-Cookie: ***"),
        ("sent\nCookie: a=hunter2; b=ter2\nnext line", "sent\nCookie: ***\nnext line"),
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
        "cookie" * 20_000,
        "cookie=" * 11_000,
        "password=>" * 11_000,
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
        "author=alice",
        "author: alice",
        "authored_by=alice",
        "authorized=true",
        "duration => 5",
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
        (np.float32("nan"), "NaN"),
        (np.float32("-inf"), "-Infinity"),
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


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.int64(6), 6),
        (np.int32(6), 6),
        (np.uint8(6), 6),
        (np.float32(0.5), 0.5),
        (np.float64(0.5), 0.5),
        (np.True_, True),
    ],
)
def test_numpy_scalars_stay_numbers_at_every_depth(
    value: Any, expected: Any, stream: io.StringIO
) -> None:
    # df["x"].sum() logged as a count must stay searchable as a number, not "np.int64(6)".
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("metric", top=value, nested={"inner": [value]})
    [line] = lines(stream)
    assert line["top"] == expected
    assert type(line["top"]) is type(expected)
    assert line["nested"] == {"inner": [expected]}


@pytest.mark.parametrize(
    "value",
    [
        datetime(2026, 7, 5, 12, 0, tzinfo=UTC),
        datetime(2026, 7, 5, 5, 0, tzinfo=timezone(timedelta(hours=-7))),
        pd.Timestamp("2026-07-05 12:00:00", tz="UTC"),
    ],
)
def test_aware_datetimes_use_the_canonical_utc_text(value: datetime, stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("when", at=value, nested=[value])
    [line] = lines(stream)
    assert line["at"] == "2026-07-05T12:00:00.000000Z"
    assert line["nested"] == ["2026-07-05T12:00:00.000000Z"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (datetime(2026, 7, 5, 12, 0), "2026-07-05T12:00:00"),
        (pd.Timestamp("2026-07-05 12:00:00"), "2026-07-05T12:00:00"),
        (pd.NaT, "NaT"),
    ],
)
def test_naive_datetimes_are_not_made_to_look_like_utc(
    value: datetime, expected: str, stream: io.StringIO
) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("when", at=value)
    assert lines(stream)[0]["at"] == expected


def test_keys_json_cannot_encode_do_not_lose_the_line(stream: io.StringIO) -> None:
    # json.dumps raises on a tuple key, and logging would then drop the line and print to stderr.
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("grouped", counts={("SFO", "ORD"): 3, 120: 1})
    assert lines(stream)[0]["counts"] == {"('SFO', 'ORD')": 3, "120": 1}


# --- A log call never raises into its caller ------------------------------------------------------


def nested_list(depth: int) -> list[Any]:
    """Build a list nested ``depth`` levels deep."""
    value: list[Any] = []
    for _ in range(depth):
        value = [value]
    return value


def test_a_cyclic_dict_is_logged_with_a_marker(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    cyclic: dict[str, Any] = {"n": 1}
    cyclic["self"] = cyclic
    get_logger("x").info("state", value=cyclic)
    assert lines(stream)[0]["value"] == {"n": 1, "self": "<cycle>"}


def test_a_cyclic_list_is_logged_with_a_marker(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    cyclic: list[Any] = [1]
    cyclic.append(cyclic)
    get_logger("x").info("state", value=cyclic)
    assert lines(stream)[0]["value"] == [1, "<cycle>"]


def test_a_cycle_through_a_tuple_is_found(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    inner: list[Any] = []
    pair = (inner,)
    inner.append(pair)
    get_logger("x").info("state", value=pair)
    assert lines(stream)[0]["value"] == [["<cycle>"]]


def test_the_same_object_twice_is_not_a_cycle(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    shared = {"n": 1}
    get_logger("x").info("state", first=shared, second=shared, both=[shared, shared])
    [line] = lines(stream)
    assert line["first"] == line["second"] == {"n": 1}
    assert line["both"] == [{"n": 1}, {"n": 1}]


def test_a_value_deeper_than_python_can_recurse_is_logged(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info("state", value=nested_list(5000))
    assert "<too deep>" in stream.getvalue()
    assert lines(stream)[0]["event"] == "state"


def test_the_depth_limit_comes_from_the_config(
    stream: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CASCADE__PROJECT__LOG_MAX_DEPTH", "3")
    get_settings.cache_clear()
    configure_logging("svc", level="INFO", stream=stream)
    # The line itself is the first of the 3 levels, so a value keeps 2 levels of its own.
    get_logger("x").info("state", kept=nested_list(1), cut=nested_list(2))
    [line] = lines(stream)
    assert line["kept"] == [[]]
    assert line["cut"] == [["<too deep>"]]


class Unprintable:
    """A key whose text form raises, so no amount of guarding the depth would save the line."""

    def __str__(self) -> str:
        raise RuntimeError("no text form")


def test_an_unrenderable_value_degrades_to_a_line_instead_of_raising(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("x").info(
        f"failed password={SECRET}", bad={Unprintable(): 1}, flight_id="F1", api_key=SECRET
    )
    [line] = lines(stream)
    assert SECRET not in stream.getvalue()
    assert line["event"] == "failed password=***"
    assert line["flight_id"] == "F1"
    assert line["service"] == "svc"
    assert line["log_error"] == "could not render this line: RuntimeError"
    assert "bad" not in line
    assert "api_key" not in line


# --- Positional arguments -------------------------------------------------------------------------


def test_positional_arguments_are_interpolated_on_both_kinds_of_line(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("own").info("rows %d of %s", 3, "x")
    logging.getLogger("foreign").info("rows %d of %s", 3, "x")
    own, foreign = lines(stream)
    assert own["event"] == foreign["event"] == "rows 3 of x"
    assert "positional_args" not in own


def test_positional_mapping_argument_is_interpolated(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("own").info("rows %(n)d", {"n": 3})
    assert lines(stream)[0]["event"] == "rows 3"


def test_interpolated_arguments_are_masked(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("own").info("login password=%s", SECRET)
    assert lines(stream)[0]["event"] == "login password=***"


def test_a_mismatched_format_string_does_not_raise(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    get_logger("own").info("rows %d", "x")
    [line] = lines(stream)
    assert line["event"] == "rows %d"
    assert line["positional_args"] == ["x"]


# --- Loggers that set up their own output ---------------------------------------------------------


def own_output_logger(name: str) -> logging.Logger:
    """Build a logger the way MLflow and uvicorn do: own handler and level, no propagation."""
    logger = logging.getLogger(name)
    logger.addHandler(logging.StreamHandler(io.StringIO()))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def test_logger_with_its_own_handler_is_taken_back(stream: io.StringIO) -> None:
    logger = own_output_logger("cascade_test_lib.own_handler")
    configure_logging("svc", level="INFO", stream=stream)
    logger.warning(f"connect failed password={SECRET}")
    assert logger.handlers == []
    assert logger.propagate is True
    [line] = lines(stream)
    assert line["event"] == "connect failed password=***"
    assert line["service"] == "svc"
    assert line["logger"] == "cascade_test_lib.own_handler"


def test_a_library_level_cannot_get_past_the_configured_one(stream: io.StringIO) -> None:
    # MLflow sets INFO on its own logger. Kept, it would let INFO lines through a WARNING root, and
    # only when MLflow happened to be imported first.
    logger = own_output_logger("cascade_test_lib.chatty")
    configure_logging("svc", level="WARNING", stream=stream)
    logger.info("hidden")
    logger.warning("shown")
    assert [line["event"] for line in lines(stream)] == ["shown"]


def test_feast_internals_stay_below_warning_even_at_info(stream: io.StringIO) -> None:
    # Feast's registry logs "Registry cache expired" at INFO on every read once its cache lapses.
    configure_logging("svc", level="INFO", stream=stream)
    registry = logging.getLogger("feast.infra.registry.registry")
    registry.info("Registry cache expired, so refreshing")
    registry.warning("registry unreadable")
    logging.getLogger("cascade.featurestore").info("ours")
    assert [line["event"] for line in lines(stream)] == ["registry unreadable", "ours"]


def test_a_logger_that_writes_nothing_keeps_its_chosen_level(stream: io.StringIO) -> None:
    quiet = logging.getLogger("cascade_test_lib.quiet")
    quiet.addHandler(logging.NullHandler())
    quiet.setLevel(logging.ERROR)
    configure_logging("svc", level="INFO", stream=stream)
    quiet.warning("hidden")
    assert quiet.level == logging.ERROR
    assert lines(stream) == []


def test_calling_again_takes_back_a_logger_set_up_since_the_first_call(
    stream: io.StringIO,
) -> None:
    configure_logging("svc", level="INFO", stream=io.StringIO())
    logger = own_output_logger("cascade_test_lib.late")
    configure_logging("svc", level="INFO", stream=stream)
    logger.info("routed")
    assert lines(stream)[0]["event"] == "routed"


def test_python_warnings_become_masked_json_lines(stream: io.StringIO) -> None:
    configure_logging("svc", level="INFO", stream=stream)
    warnings.warn(f"library deprecation, password={SECRET}", UserWarning, stacklevel=1)
    [line] = lines(stream)
    assert SECRET not in stream.getvalue()
    assert line["logger"] == "py.warnings"
    assert line["level"] == "warning"
    assert line["service"] == "svc"
    assert "library deprecation, password=***" in line["event"]


def run_in_fresh_interpreter(code: str, **env: str) -> subprocess.CompletedProcess[str]:
    """Run ``code`` where nothing is imported yet: what happens at import is the point here."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **env},
    )


def strict_json_lines(output: str) -> list[dict[str, Any]]:
    """Parse text as strict JSON lines; a plain-text line fails the test."""
    return [json.loads(line, parse_constant=_reject_constant) for line in output.splitlines()]


LOG_THROUGH_LIBRARY_LOGGERS = """
    import logging, warnings
    logging.getLogger("mlflow.tracking.client").info("hidden by the level")
    logging.getLogger("mlflow.tracking.client").warning("from mlflow password=hunter2")
    logging.getLogger("alembic").warning("from alembic password=hunter2")
    warnings.warn("from a warning password=hunter2")
"""

IMPORT_ORDERS = {
    "mlflow first": """
        import mlflow
        from cascade.common.logs import configure_logging
        configure_logging("trainer", level="WARNING")
    """,
    "configure first": """
        from cascade.common.logs import configure_logging
        configure_logging("trainer", level="WARNING")
        import mlflow
    """,
}


@pytest.mark.parametrize("order", IMPORT_ORDERS)
def test_real_mlflow_logs_as_masked_json_in_either_import_order(order: str) -> None:
    # A real MLflow rather than a stand-in, so a change in how it sets up logging fails here. The
    # hint variable is set up front because with MLflow imported first, nothing of ours has run yet.
    result = run_in_fresh_interpreter(
        textwrap.dedent(IMPORT_ORDERS[order]) + textwrap.dedent(LOG_THROUGH_LIBRARY_LOGGERS),
        MLFLOW_DISABLE_AGENT_HINT="1",
    )
    assert result.stderr == ""
    assert SECRET not in result.stdout
    parsed = strict_json_lines(result.stdout)
    assert [line["logger"] for line in parsed] == [
        "mlflow.tracking.client",
        "alembic",
        "py.warnings",
    ]
    assert {line["service"] for line in parsed} == {"trainer"}
    assert parsed[0]["event"] == "from mlflow password=***"
    assert all(parse_utc(line["timestamp"]).utcoffset().total_seconds() == 0 for line in parsed)


def test_real_mlflow_gets_no_handler_when_imported_after_this_module() -> None:
    result = run_in_fresh_interpreter(
        """
        import logging
        import cascade.common.logs
        import mlflow
        print(logging.getLogger("mlflow").handlers, logging.getLogger("mlflow").propagate)
        """,
    )
    assert result.stdout.strip() == "[] True"


def test_mlflow_hint_for_coding_agents_stays_out_of_the_logs() -> None:
    # AI_AGENT is one of the variables MLflow looks for, so the hint would fire without the fix.
    result = run_in_fresh_interpreter(
        """
        from cascade.common.logs import configure_logging
        configure_logging("trainer", level="INFO")
        import mlflow
        """,
        AI_AGENT="1",
    )
    assert "hint" not in result.stdout + result.stderr


def test_real_uvicorn_logs_as_json_with_log_config_none_or_after_a_second_call() -> None:
    # The webhook of T5.2 needs one of these two, as the module docstring says.
    result = run_in_fresh_interpreter(
        """
        import logging, uvicorn
        from cascade.common.logs import configure_logging
        configure_logging("webhook", level="INFO")
        uvicorn.Config("x:y", log_config=None)
        logging.getLogger("uvicorn.error").warning("with log_config=None")
        uvicorn.Config("x:y")
        configure_logging("webhook", level="INFO")
        logging.getLogger("uvicorn.error").warning("after a second call")
        """,
    )
    assert result.stderr == ""
    assert [line["event"] for line in strict_json_lines(result.stdout)] == [
        "with log_config=None",
        "after a second call",
    ]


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
