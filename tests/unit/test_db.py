"""Postgres helper: connection fields, UTC session and password hygiene, with no server needed."""

from typing import Any

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict
from structlog.testing import capture_logs

from cascade.common.config import PostgresSettings, load_settings
from cascade.common.db import DatabaseConnectionError, build_conninfo, connect, ping

PASSWORD = "s3cret-Pa55"
READONLY_PASSWORD = "r3ad-0nly-Pa55"


def postgres_settings(**overrides: Any) -> PostgresSettings:
    """Build the postgres section with recognizable credentials."""
    values: dict[str, Any] = {
        "host": "db.internal",
        "port": 6543,
        "database": "cascade",
        "user": "writer",
        "readonly_user": "reader",
        "connect_timeout_s": 5,
        "password": PASSWORD,
        "readonly_password": READONLY_PASSWORD,
    }
    return PostgresSettings(**{**values, **overrides})


def test_conninfo_fields() -> None:
    fields = conninfo_to_dict(build_conninfo(postgres_settings()))
    assert fields["host"] == "db.internal"
    assert fields["port"] == "6543"
    assert fields["dbname"] == "cascade"
    assert fields["user"] == "writer"
    assert fields["password"] == PASSWORD
    assert fields["connect_timeout"] == "5"


def test_every_connection_asks_for_a_utc_session() -> None:
    for kwargs in ({}, {"readonly": True}, {"database": "mlflow"}):
        fields = conninfo_to_dict(build_conninfo(postgres_settings(), **kwargs))
        assert fields["options"] == "-c timezone=UTC"


def test_readonly_selects_the_readonly_credentials() -> None:
    fields = conninfo_to_dict(build_conninfo(postgres_settings(), readonly=True))
    assert fields["user"] == "reader"
    assert fields["password"] == READONLY_PASSWORD


def test_database_override() -> None:
    fields = conninfo_to_dict(build_conninfo(postgres_settings(), database="mlflow"))
    assert fields["dbname"] == "mlflow"


def test_no_password_leaves_the_key_out() -> None:
    fields = conninfo_to_dict(build_conninfo(postgres_settings(password=None)))
    assert "password" not in fields


def test_password_with_special_characters_survives_quoting() -> None:
    tricky = "it's a p@ss word\\"
    fields = conninfo_to_dict(build_conninfo(postgres_settings(password=tricky)))
    assert fields["password"] == tricky


def test_builds_from_real_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_USER", "from-env")
    monkeypatch.setenv("POSTGRES_PASSWORD", PASSWORD)
    fields = conninfo_to_dict(build_conninfo(load_settings().postgres))
    assert fields["host"] == "localhost"
    assert fields["user"] == "from-env"
    assert fields["password"] == PASSWORD


def test_repr_of_settings_has_no_password() -> None:
    assert PASSWORD not in repr(postgres_settings())


@pytest.mark.parametrize("readonly", [False, True])
def test_password_is_scrubbed_from_connection_errors(
    readonly: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(conninfo: str) -> None:
        # Quote the whole connection string, the worst case a driver error could do.
        raise psycopg.OperationalError(f"connection failed: {conninfo}")

    monkeypatch.setattr(psycopg, "connect", fail)
    with (
        pytest.raises(DatabaseConnectionError) as caught,
        connect(postgres_settings(), readonly=readonly),
    ):
        pass
    message = str(caught.value)
    assert "connection failed" in message
    assert PASSWORD not in message
    assert READONLY_PASSWORD not in message
    # Nothing attached that a traceback would print with the original text.
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


def test_real_connection_refused_is_reported_cleanly() -> None:
    # Port 1 on loopback: libpq really tries and is refused, with no server and no network.
    settings = postgres_settings(host="127.0.0.1", port=1, connect_timeout_s=2)
    with pytest.raises(DatabaseConnectionError) as caught, connect(settings):
        pass
    assert PASSWORD not in str(caught.value)
    assert PASSWORD not in repr(caught.value)


def test_ping_is_false_when_the_server_is_down_and_logs_no_password() -> None:
    settings = postgres_settings(host="127.0.0.1", port=1, connect_timeout_s=2)
    with capture_logs() as logs:
        assert ping(settings) is False
    assert logs[0]["event"] == "postgres.ping_failed"
    assert PASSWORD not in str(logs)


class FakeConnection:
    """Enough of a psycopg connection to test the helpers without a server."""

    def __init__(self, execute_error: Exception | None = None) -> None:
        self.statements: list[str] = []
        self.exited_with: type[BaseException] | None = None
        self.execute_error = execute_error

    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        self.exited_with = exc_type

    def execute(self, statement: str) -> None:
        if self.execute_error is not None:
            raise self.execute_error
        self.statements.append(statement)


def test_ping_runs_select_1(monkeypatch: pytest.MonkeyPatch) -> None:
    connection = FakeConnection()
    monkeypatch.setattr(psycopg, "connect", lambda _conninfo: connection)
    assert ping(postgres_settings()) is True
    assert connection.statements == ["SELECT 1"]


def test_ping_is_false_when_the_query_fails_and_scrubs_the_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection(psycopg.OperationalError(f"lost: password={PASSWORD}"))
    monkeypatch.setattr(psycopg, "connect", lambda _conninfo: connection)
    with capture_logs() as logs:
        assert ping(postgres_settings()) is False
    assert PASSWORD not in str(logs)
    assert "lost" in str(logs)


def test_connect_passes_the_conninfo_and_hands_over_the_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection()
    seen: list[str] = []

    def fake_connect(conninfo: str) -> FakeConnection:
        seen.append(conninfo)
        return connection

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    with connect(postgres_settings(), database="mlflow", readonly=True) as opened:
        assert opened is connection
    fields = conninfo_to_dict(seen[0])
    assert (fields["dbname"], fields["user"]) == ("mlflow", "reader")
    assert fields["options"] == "-c timezone=UTC"
    assert connection.exited_with is None


def test_errors_inside_the_block_reach_the_connection_and_the_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # psycopg decides commit or rollback from what its __exit__ receives.
    connection = FakeConnection()
    monkeypatch.setattr(psycopg, "connect", lambda _conninfo: connection)
    with pytest.raises(ZeroDivisionError), connect(postgres_settings()):
        raise ZeroDivisionError
    assert connection.exited_with is ZeroDivisionError
