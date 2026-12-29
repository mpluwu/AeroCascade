"""Structured logging: one JSON object per line on stdout, from our code and from libraries.

Containers ship stdout to whatever collects logs, and JSON makes a line searchable by ``service``,
``sim_run_id``, ``event_id`` or ``flight_id``. Library logs and Python warnings go through the same
formatter, so one bad plain-text line never breaks a parser.

Some libraries install a handler of their own and turn propagation off: MLflow and alembic when
MLflow is imported, uvicorn when ``uvicorn.Config`` is built. Their lines would then reach stderr as
plain text, in local time and unmasked, past everything this module promises. Two steps stop that,
whichever is imported first. Importing this module sets ``MLFLOW_CONFIGURE_LOGGING=false``, so an
MLflow imported later leaves its loggers alone, and ``configure_logging`` takes back any logger that
has already done it.

What still escapes: a handler installed *after* ``configure_logging`` (so start uvicorn with
``log_config=None``, or call ``configure_logging`` again), and anything a library writes straight to
stderr instead of logging. librdkafka is one, which is why ``new_admin`` in
``cascade.events.topics`` turns its log off.

Two guarantees apply to every value of every line that reaches the formatter:

* **Valid JSON.** ``json.dumps`` writes ``NaN`` and ``Infinity`` by default, which only Python's own
  parser accepts, and this project logs NaN features and metrics such as PR-AUC on an empty window.
  Those values become the strings ``"NaN"``, ``"Infinity"`` and ``"-Infinity"``. ``null`` would be
  shorter but would hide which one happened, and it reads the same as a value that was never set.
* **Secrets are masked,** first by key name, then inside text: ``password=...``,
  ``password => ...``, ``X-Api-Key: ...``, ``Cookie: ...`` and ``Bearer ...`` in a message or a
  libpq connection string, and ``user:password@`` in a URI.

Masking is the last line of defense, not a license to log secrets. It recognizes a secret only by
what stands next to it, so ``log.info("login %s", password)`` cannot be caught. It also prefers to
hide too much: in ``password=a&x=1`` the ``&x=1`` goes too, because libpq does not quote ``&`` and
stopping there would print the end of a password.

A log call never raises into the code that made it. Standard logging contains its own formatting
failures, but structlog's processors run inside the caller, so a value that cannot be rendered here
would turn a log line into a crash in business code.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
from collections.abc import Mapping
from datetime import datetime
from typing import Any, TextIO

import structlog
from structlog.types import EventDict, Processor, WrappedLogger

from cascade.common.config import get_settings
from cascade.common.timeutils import to_iso_utc

# MLflow reads both variables while it is being imported, so they have to be set before that, and
# every module of ours that may import MLflow has imported this one first. The first keeps MLflow
# from installing its handlers. The second silences advice MLflow logs when it detects a coding
# agent, which is about writing tracing code and says nothing about this platform.
os.environ.update({"MLFLOW_CONFIGURE_LOGGING": "false", "MLFLOW_DISABLE_AGENT_HINT": "1"})

_SENSITIVE_KEY_PARTS = (
    "password",
    "passwd",
    "pwd",
    "passphrase",
    "secret",
    "token",
    "api_key",
    "apikey",
    "access_key",
    "credential",
    "authorization",
    "cookie",
)
_MASK = "***"
_CYCLE_MARKER = "<cycle>"
_TOO_DEEP_MARKER = "<too deep>"

# Built from the key list so the two cannot drift apart. The name is matched from any position, so
# POSTGRES_PASSWORD is covered, and a value ends only at whitespace (see the module docstring). A
# quoted value may hold spaces; what follows the closing quote goes too, for a password that merely
# starts with a quote. The optional scheme stops ``Authorization: Bearer x`` from masking only the
# word "Bearer". The rest of the name is bounded because ``[\w-]*`` would rescan a long word from
# every name inside it: 100 KB of repeated "token" froze a log call for 20 s before the bound.
# ``=>`` is tried first: as ``=`` followed by a value, it would mask the ">" and print the secret.
# Bare "auth" is not a name here, since it would also mask "author".
_SENSITIVE_NAME = "|".join(part.replace("_", "[_-]") for part in _SENSITIVE_KEY_PARTS)
_SEPARATOR = r"\s*(?:=>|[=:])\s*"
_NAMED_SECRET = re.compile(
    rf"""
    ((?:{_SENSITIVE_NAME})[\w-]{{0,64}}["']?{_SEPARATOR})  # the name and separator, kept
    (?:(?:Bearer|Basic|Token)\s+)?
    (?:"(?:[^"\\]|\\.)*"\S*|'(?:[^'\\]|\\.)*'\S*|\S+)
    """,
    re.IGNORECASE | re.VERBOSE,
)
# RFC 3986 ends the authority at / ? or #, so only those stop the search for the @ before the host;
# that keeps a later @ in a path or query (http://host:5000/a@b) from looking like a password.
_URI_PASSWORD = re.compile(r"(://[^\s/?#:@]*:)[^\s/?#]*(?=@)")
_BEARER_TOKEN = re.compile(r"\b(Bearer\s+)[^\s\"',;]+", re.IGNORECASE)
# A cookie header holds several values separated by "; ", so stopping at whitespace would print all
# but the first. It runs to the end of the line instead, the same preference for hiding too much.
_COOKIE_HEADER = re.compile(rf"""(cookie[\w-]{{0,64}}["']?{_SEPARATOR})[^\r\n]+""", re.IGNORECASE)


def _is_sensitive(key: object) -> bool:
    """Tell whether a key names a secret; hyphens count so ``X-Api-Key`` headers match."""
    normalized = str(key).lower().replace("-", "_")
    return any(part in normalized for part in _SENSITIVE_KEY_PARTS)


def scrub_text(text: str) -> str:
    """Mask secrets that a string carries inside itself, such as a connection string or message."""
    text = _COOKIE_HEADER.sub(rf"\g<1>{_MASK}", text)
    text = _NAMED_SECRET.sub(rf"\g<1>{_MASK}", text)
    text = _URI_PASSWORD.sub(rf"\g<1>{_MASK}", text)
    return _BEARER_TOKEN.sub(rf"\g<1>{_MASK}", text)


def _plain_value(value: Any) -> Any:
    """Turn NumPy scalars and datetimes into what JSON can hold, so a number stays a number.

    NumPy is looked up rather than imported, because an image with only the base dependencies has
    none, and a value cannot be a NumPy scalar unless something has already imported it. Only
    numbers and booleans convert: ``.item()`` on a nanosecond ``datetime64`` gives a bare integer.
    An aware datetime becomes the project's one canonical UTC text. A naive one has no instant to
    convert, so it is printed as it is rather than made to look like UTC.
    """
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, numpy.number | numpy.bool_):
        return value.item()
    if isinstance(value, datetime):
        is_aware = value.tzinfo is not None and value.utcoffset() is not None
        return to_iso_utc(value) if is_aware else value.isoformat()
    return value


def _sanitized(value: Any, max_depth: int, parents: tuple[int, ...] = ()) -> Any:
    """Make one value safe to print and valid to encode, at any depth.

    It descends into everything ``json.dumps`` would descend into, because a headers dict can sit
    under an innocent key and a NaN inside a list breaks the line just as one at the top does. Keys
    become strings since ``json.dumps`` raises on a tuple key, and the line would then be lost.

    ``parents`` holds the containers on the path down to this value, so only a real cycle gets the
    marker: one dict logged under two names is not a cycle and prints twice. ``max_depth`` stops a
    very deep value, which would otherwise end in a ``RecursionError``.
    """
    if isinstance(value, str):
        return scrub_text(value)
    value = _plain_value(value)
    if isinstance(value, float) and not math.isfinite(value):
        return json.dumps(value)  # the same spelling json.dumps would have written, now quoted
    if not isinstance(value, Mapping | list | tuple):
        return value
    if id(value) in parents:
        return _CYCLE_MARKER
    if len(parents) >= max_depth:
        return _TOO_DEEP_MARKER
    path = (*parents, id(value))
    if isinstance(value, Mapping):
        return {
            scrub_text(str(k)): _MASK if _is_sensitive(k) else _sanitized(v, max_depth, path)
            for k, v in value.items()
        }
    return [_sanitized(item, max_depth, path) for item in value]


def _event_sanitizer(max_depth: int) -> Processor:
    """Build the last step of the pipeline, which applies ``_sanitized`` to a whole line.

    If a value still cannot be rendered, for example a key whose ``__str__`` raises, the line keeps
    its plain text fields and says what went wrong. Losing fields beats raising into the caller.
    """

    def sanitize_event(_logger: WrappedLogger, _method: str, event_dict: EventDict) -> EventDict:
        try:
            sanitized: EventDict = _sanitized(event_dict, max_depth)
        except Exception as error:
            safe: EventDict = {
                key: scrub_text(value)
                for key, value in event_dict.items()
                if isinstance(key, str) and isinstance(value, str) and not _is_sensitive(key)
            }
            safe["log_error"] = f"could not render this line: {type(error).__name__}"
            return safe
        return sanitized

    return sanitize_event


_format_args = structlog.stdlib.PositionalArgumentsFormatter()


def _format_positional_args(logger: WrappedLogger, method: str, event_dict: EventDict) -> EventDict:
    """Interpolate ``log.info("rows %d", n)``, the same as a stdlib logger would.

    Without this the line keeps the literal format string, so event names stop being searchable and
    the two kinds of line disagree. A mismatch such as ``log.info("rows %d", "x")`` must not raise
    here, and it leaves the format string and its ``positional_args`` on the line to show the bug.
    """
    try:
        formatted: EventDict = _format_args(logger, method, event_dict)
    except Exception:
        return event_dict
    return formatted


def _render_other(value: object) -> str:
    """Render what JSON has no type for; its ``repr`` is text too, so an error message is scrubbed.

    This replaces structlog's fallback, which also calls a ``__structlog__`` method. Nothing in this
    project defines one, and it could return values that skip the sanitizing above.
    """
    return scrub_text(repr(value))


def _service_adder(service: str) -> Processor:
    """Build a processor that stamps ``service`` on every line.

    It closes over a constant rather than using contextvars because a new thread starts with an
    empty context, so lines from worker threads would lose the service name.
    """

    def add_service(_logger: WrappedLogger, _method: str, event_dict: EventDict) -> EventDict:
        event_dict["service"] = service
        return event_dict

    return add_service


def _take_over_library_loggers() -> None:
    """Point loggers that set up their own output back at the root handler.

    The level goes too: a library that installs a handler usually sets a level with it (MLflow sets
    INFO), which would let its lines through a root level of WARNING, so the result would depend on
    whether the library was imported before or after this call. A logger holding only a
    ``NullHandler`` writes nothing by itself and may have chosen its level to stay quiet, so it is
    left as it is.
    """
    for logger in list(logging.root.manager.loggerDict.values()):
        if not isinstance(logger, logging.Logger):
            continue  # a PlaceHolder, which stands in for a parent nobody has asked for yet
        writes = any(not isinstance(handler, logging.NullHandler) for handler in logger.handlers)
        if writes or not logger.propagate:
            logger.handlers.clear()
            logger.propagate = True
            logger.setLevel(logging.NOTSET)


# Libraries whose INFO lines describe their own internals and arrive many times a second. Feast logs
# "Registry cache expired, so refreshing" on every read once its 60 s cache lapses, which would bury
# the processor's own lines. Their warnings and errors still come through.
QUIET_LIBRARY_LOGGERS: dict[str, int] = {"feast": logging.WARNING}


def configure_logging(
    service: str, level: str | int | None = None, stream: TextIO | None = None
) -> None:
    """Send all logging and Python warnings to one JSON handler on ``stream`` (stdout by default).

    Safe to call again: the root handlers are replaced rather than added to, so no line is ever
    written twice, and a second call also takes back any logger a library set up since the first.
    ``level`` defaults to ``project.log_level``. Bind ``sim_run_id``, ``event_id`` or ``flight_id``
    with ``structlog.contextvars.bind_contextvars``.
    """
    project = get_settings().project
    # Shared by structlog's own lines and by records that arrive from the standard logging module.
    shared: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _service_adder(service),
        _format_positional_args,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        # Last, so interpolated arguments, rendered tracebacks and stack text pass through it too.
        _event_sanitizer(project.log_max_depth),
    ]
    # No logger caching: a module-level logger used once before this call would otherwise keep the
    # old pipeline for the life of the process. Logging is not on a hot path, so the cost is fine.
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            *shared,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )
    handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                # allow_nan=False backs the sanitizer with a check. A non-finite float that got
                # past it raises and shows up on stderr, rather than printing a line no strict
                # parser can read while looking normal.
                structlog.processors.JSONRenderer(default=_render_other, allow_nan=False),
            ],
        )
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level if level is not None else project.log_level)
    _take_over_library_loggers()
    for name, quiet_level in QUIET_LIBRARY_LOGGERS.items():
        logging.getLogger(name).setLevel(quiet_level)
    logging.captureWarnings(True)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a named structured logger; it picks up the configuration whenever it logs."""
    return structlog.stdlib.get_logger(name)
