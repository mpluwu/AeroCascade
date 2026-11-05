"""Structured logging: one JSON object per line on stdout, from our code and from libraries.

Containers ship stdout to whatever collects logs, and JSON makes a line searchable by ``service``,
``sim_run_id``, ``event_id`` or ``flight_id``. Library logs (httpx, mlflow, ...) go through the same
formatter, so one bad plain-text line never breaks a parser.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from typing import Any, TextIO

import structlog
from structlog.types import EventDict, Processor, WrappedLogger

from cascade.common.config import get_settings

_SENSITIVE_KEY_PARTS = ("password", "secret", "token", "api_key")
_MASK = "***"


def _is_sensitive(key: object) -> bool:
    """Tell whether a key names a secret; hyphens count so ``X-Api-Key`` headers match."""
    normalized = str(key).lower().replace("-", "_")
    return any(part in normalized for part in _SENSITIVE_KEY_PARTS)


def _masked(value: Any) -> Any:
    """Mask secrets inside nested values, because a headers dict can sit under an innocent key."""
    if isinstance(value, Mapping):
        return {k: _MASK if _is_sensitive(k) else _masked(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_masked(item) for item in value]
    return value


def _mask_secrets(_logger: WrappedLogger, _method: str, event_dict: EventDict) -> EventDict:
    """Replace the values of secret-named keys, as the last line of defense before output."""
    return {k: _MASK if _is_sensitive(k) else _masked(v) for k, v in event_dict.items()}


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
        _mask_secrets,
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
                structlog.processors.JSONRenderer(),
            ],
        )
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level if level is not None else get_settings().project.log_level)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a named structured logger; it picks up the configuration whenever it logs."""
    return structlog.stdlib.get_logger(name)
