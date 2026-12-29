"""Postgres helper on psycopg 3: one place that builds connections, so all of them are UTC.

Golden rule 3 has to hold at the driver boundary too. psycopg returns ``TIMESTAMPTZ`` values in the
session time zone, so a server or container with another default would hand local datetimes to code
that expects UTC. Every connection therefore sets the session zone itself rather than trusting
server configuration.

Passwords stay out of everything this module logs or raises. A libpq error is passed on only after
the password is scrubbed from its text, and it is raised without the original exception attached, so
a traceback cannot print the unscrubbed version.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg.rows import TupleRow

from cascade.common.config import PostgresSettings
from cascade.common.logs import get_logger

_UTC_SESSION = "-c timezone=UTC"
_REDACTED = "***"

log = get_logger(__name__)


class DatabaseConnectionError(Exception):
    """Could not connect to Postgres; the message is safe to log."""


def _password_for(postgres: PostgresSettings, readonly: bool) -> str | None:
    """Return the plain password for the chosen credentials, or ``None`` if none is configured."""
    secret = postgres.readonly_password if readonly else postgres.password
    return secret.get_secret_value() if secret is not None else None


def _redacted(text: str, password: str | None) -> str:
    """Remove the password from text produced by the driver."""
    return text.replace(password, _REDACTED) if password else text


def build_conninfo(
    postgres: PostgresSettings, *, database: str | None = None, readonly: bool = False
) -> str:
    """Build a libpq connection string, which contains the password: never log it.

    ``readonly=True`` selects the read-only credentials used by Grafana and the dashboard.
    ``database`` overrides the configured name, for databases such as ``mlflow`` on the same server.
    With no password configured the key is left out, and libpq falls back to its own sources.
    """
    return make_conninfo(
        host=postgres.host,
        port=postgres.port,
        dbname=database if database is not None else postgres.database,
        user=postgres.readonly_user if readonly else postgres.user,
        password=_password_for(postgres, readonly),
        connect_timeout=postgres.connect_timeout_s,
        options=_UTC_SESSION,
    )


def _open(
    postgres: PostgresSettings, database: str | None, readonly: bool
) -> psycopg.Connection[TupleRow]:
    """Connect, or raise ``DatabaseConnectionError`` with a scrubbed message and no chained error.

    The raise sits outside the ``except`` block on purpose: inside it Python would attach the
    original exception as ``__context__``, carrying the unscrubbed text along.
    """
    try:
        return psycopg.connect(build_conninfo(postgres, database=database, readonly=readonly))
    except psycopg.Error as error:
        message = _redacted(str(error), _password_for(postgres, readonly))
    raise DatabaseConnectionError(message)


@contextmanager
def connect(
    postgres: PostgresSettings, *, database: str | None = None, readonly: bool = False
) -> Iterator[psycopg.Connection[TupleRow]]:
    """Yield a UTC-session connection; it commits on success, rolls back on error, then closes."""
    with _open(postgres, database, readonly) as connection:
        yield connection


def ping(
    postgres: PostgresSettings, *, database: str | None = None, readonly: bool = False
) -> bool:
    """Return whether the server answers ``SELECT 1``, for health checks; failures are logged."""
    try:
        with connect(postgres, database=database, readonly=readonly) as connection:
            connection.execute("SELECT 1")
    except DatabaseConnectionError as error:
        log.warning("postgres.ping_failed", host=postgres.host, error=str(error))
        return False
    except psycopg.Error as error:
        message = _redacted(str(error), _password_for(postgres, readonly))
        log.warning("postgres.ping_failed", host=postgres.host, error=message)
        return False
    return True
