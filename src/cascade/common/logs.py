"""Structured logging: one JSON object per line on stdout, from our code and from libraries.

Containers ship stdout to whatever collects logs, and JSON makes a line searchable by ``service``,
``sim_run_id``, ``event_id`` or ``flight_id``. Library logs (httpx, mlflow, ...) go through the same
formatter, so one bad plain-text line never breaks a parser.

Two guarantees apply to every value of every line, whichever logger it came from:

* **Valid JSON.** ``json.dumps`` writes ``NaN`` and ``Infinity`` by default, which only Python's own
  parser accepts, and this project logs NaN features and metrics such as PR-AUC on an empty window.
  Those values become the strings ``"NaN"``, ``"Infinity"`` and ``"-Infinity"``. ``null`` would be
  shorter but would hide which one happened, and it reads the same as a value that was never set.
* **Secrets are masked,** first by key name, then inside text: ``password=...``, ``X-Api-Key: ...``
  and ``Bearer ...`` in a message or a libpq connection string, and ``user:password@`` in a URI.

Masking is the last line of defense, not a license to log secrets. It recognizes a secret only by
what stands next to it, so ``log.info("login %s", password)`` cannot be caught. It also prefers to
hide too much: in ``password=a&x=1`` the ``&x=1`` goes too, because libpq does not quote ``&`` and
stopping there would print the end of a password.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sys
from collections.abc import Mapping
from typing import Any, TextIO

import structlog
from structlog.types import EventDict, Processor, WrappedLogger

from cascade.common.config import get_settings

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
)
_MASK = "***"

# Built from the key list so the two cannot drift apart. The name is matched from any position, so
# POSTGRES_PASSWORD is covered, and a value ends only at whitespace (see the module docstring). A
# quoted value may hold spaces; what follows the closing quote goes too, for a password that merely
# starts with a quote. The optional scheme stops ``Authorization: Bearer x`` from masking only the
# word "Bearer". The rest of the name is bounded because ``[\w-]*`` would rescan a long word from
# every name inside it: 100 KB of repeated "token" froze a log call for 20 s before the bound.
_SENSITIVE_NAME = "|".join(part.replace("_", "[_-]") for part in _SENSITIVE_KEY_PARTS)
_NAMED_SECRET = re.compile(
    rf"""
    ((?:{_SENSITIVE_NAME})[\w-]{{0,64}}["']?\s*[=:]\s*)  # the name and separator, kept
    (?:(?:Bearer|Basic|Token)\s+)?
    (?:"(?:[^"\\]|\\.)*"\S*|'(?:[^'\\]|\\.)*'\S*|\S+)
    """,
    re.IGNORECASE | re.VERBOSE,
)
# RFC 3986 ends the authority at / ? or #, so only those stop the search for the @ before the host;
# that keeps a later @ in a path or query (http://host:5000/a@b) from looking like a password.
_URI_PASSWORD = re.compile(r"(://[^\s/?#:@]*:)[^\s/?#]*(?=@)")
_BEARER_TOKEN = re.compile(r"\b(Bearer\s+)[^\s\"',;]+", re.IGNORECASE)


def _is_sensitive(key: object) -> bool:
    """Tell whether a key names a secret; hyphens count so ``X-Api-Key`` headers match."""
    normalized = str(key).lower().replace("-", "_")
    return any(part in normalized for part in _SENSITIVE_KEY_PARTS)


def scrub_text(text: str) -> str:
    """Mask secrets that a string carries inside itself, such as a connection string or message."""
    text = _NAMED_SECRET.sub(rf"\g<1>{_MASK}", text)
    text = _URI_PASSWORD.sub(rf"\g<1>{_MASK}", text)
    return _BEARER_TOKEN.sub(rf"\g<1>{_MASK}", text)


def _sanitized(value: Any) -> Any:
    """Make one value safe to print and valid to encode, at any depth.

    It descends into everything ``json.dumps`` would descend into, because a headers dict can sit
    under an innocent key and a NaN inside a list breaks the line just as one at the top does. Keys
    become strings since ``json.dumps`` raises on a tuple key, and the line would then be lost.
    """
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, float) and not math.isfinite(value):
        return json.dumps(value)  # the same spelling json.dumps would have written, now quoted
    if isinstance(value, Mapping):
        return {
            scrub_text(str(k)): _MASK if _is_sensitive(k) else _sanitized(v)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [_sanitized(item) for item in value]
    return value


def _sanitize_event(_logger: WrappedLogger, _method: str, event_dict: EventDict) -> EventDict:
    """Apply ``_sanitized`` to a whole line, as the last step before it leaves the pipeline."""
    sanitized: EventDict = _sanitized(event_dict)
    return sanitized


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


def configure_logging(
    service: str, level: str | int | None = None, stream: TextIO | None = None
) -> None:
    """Send all logging to one JSON handler on ``stream`` (stdout by default).

    Safe to call again: the root handlers are replaced rather than added to, so no line is ever
    written twice. ``level`` defaults to ``project.log_level``. Bind ``sim_run_id``, ``event_id`` or
    ``flight_id`` with ``structlog.contextvars.bind_contextvars``.
    """
    # Shared by structlog's own lines and by records that arrive from the standard logging module.
    shared: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _service_adder(service),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        # Last, so rendered tracebacks and stack text pass through it as well.
        _sanitize_event,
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
    root.setLevel(level if level is not None else get_settings().project.log_level)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a named structured logger; it picks up the configuration whenever it logs."""
    return structlog.stdlib.get_logger(name)
