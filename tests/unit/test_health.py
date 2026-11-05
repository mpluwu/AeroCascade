"""Health checks: isolation, time limits, secret safety and the proofs inside the MLflow check.

The real clients are only used against closed or stub local ports, so these tests need no docker.
``tests/integration/test_core_stack.py`` runs the same checks against the real stack.
"""

import http.server
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, ClassVar

import psycopg
import pytest
from botocore.exceptions import ClientError
from typer.testing import CliRunner

from cascade.cli import app
from cascade.common import health
from cascade.common.config import Settings, load_settings
from cascade.common.health import (
    CheckResult,
    artifact_round_trip,
    check_docker,
    check_kafka,
    compose_problems,
    format_results,
    parse_compose_ps,
    run_checks,
    safe_detail,
)
from cascade.events.topics import TopicState, topic_specs

PASSWORD = "n0t-a-real-password-1"
READONLY_PASSWORD = "n0t-a-real-readonly-password-3"
SECRET_KEY = "n0t-a-real-secret-key-2"
RUN_ID = "abc123"
EXPERIMENT_ID = "7"
ARTIFACT_URI = f"mlflow-artifacts:/{EXPERIMENT_ID}/{RUN_ID}/artifacts"
PROBE_KEY = f"{EXPERIMENT_ID}/{RUN_ID}/artifacts/healthcheck/probe.txt"

HEALTHY_ROWS: list[dict[str, Any]] = [
    *[
        {"Service": name, "State": "running", "Health": "healthy", "ExitCode": 0}
        for name in health.LONG_RUNNING_SERVICES
    ],
    *[
        {"Service": name, "State": "exited", "Health": "", "ExitCode": 0}
        for name in health.INIT_JOBS
    ],
]


@pytest.fixture
def settings() -> Settings:
    """Settings holding known secrets, with short limits so a failing test stays quick."""
    return load_settings(
        postgres={"password": PASSWORD, "readonly_password": READONLY_PASSWORD},
        s3={"access_key_id": "not-secret", "secret_access_key": SECRET_KEY},
        health={"client_timeout_s": 1, "check_timeout_s": 2},
    )


def ok_check(name: str) -> health.Check:
    """Build a check that passes."""
    return lambda _settings: CheckResult(name, True, "fine")


# --- run_checks: isolation, deadline and scrubbing ------------------------------------------------


def test_raising_check_does_not_stop_the_others(settings: Settings) -> None:
    def explode(_settings: Settings) -> CheckResult:
        raise RuntimeError("boom")

    results = run_checks(
        {"first": ok_check("first"), "broken": explode, "last": ok_check("last")}, settings
    )
    assert [result.name for result in results] == ["first", "broken", "last"]
    assert [result.ok for result in results] == [True, False, True]
    assert results[1].detail == "RuntimeError: boom"


def test_missing_client_library_is_a_failed_check_rather_than_a_crash(settings: Settings) -> None:
    def needs_absent_module(_settings: Settings) -> CheckResult:
        import cascade_this_module_does_not_exist  # type: ignore[import-not-found]

        return cascade_this_module_does_not_exist.nothing

    results = run_checks({"redis": needs_absent_module}, settings)
    assert results[0].ok is False
    assert "ModuleNotFoundError" in results[0].detail


def test_hanging_check_fails_at_the_limit_and_the_next_one_still_runs(settings: Settings) -> None:
    release = threading.Event()

    def hang(_settings: Settings) -> CheckResult:
        release.wait(30)
        return CheckResult("stuck", True, "too late")

    limited = settings.model_copy(
        update={"health": settings.health.model_copy(update={"check_timeout_s": 1})}
    )
    started = time.monotonic()
    results = run_checks({"stuck": hang, "next": ok_check("next")}, limited)
    elapsed = time.monotonic() - started
    release.set()
    assert elapsed < 5
    assert results[0] == CheckResult("stuck", False, "no result within 1 s")
    assert results[1].ok is True


# --- No secret in any output ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        f"connection failed for password={PASSWORD} on host",
        f"postgresql+psycopg2://cascade:{PASSWORD}@postgres:5432/mlflow is unreachable",
        f"the password is {PASSWORD} and nothing marks it",  # bare: only exact matching helps
        f"the password is {READONLY_PASSWORD} and nothing marks it",
        f"signature for {SECRET_KEY} did not match",
    ],
)
def test_no_secret_reaches_a_detail_from_a_failure_message(settings: Settings, text: str) -> None:
    def leak(_settings: Settings) -> CheckResult:
        raise RuntimeError(text)

    def leak_in_result(_settings: Settings) -> CheckResult:
        return CheckResult("result", False, text)

    results = run_checks({"raised": leak, "result": leak_in_result}, settings)
    output = format_results(results)
    assert PASSWORD not in output
    assert READONLY_PASSWORD not in output
    assert SECRET_KEY not in output


@pytest.mark.parametrize(
    "text",
    [
        "login failed with password=value-this-config-never-held",
        "postgresql://cascade:value-this-config-never-held@elsewhere/db is unreachable",
    ],
)
def test_a_secret_the_config_does_not_hold_is_masked_by_its_shape(
    settings: Settings, text: str
) -> None:
    # Exact matching cannot help here. A client can quote a credential that is not in Settings, such
    # as the MinIO root password inside a URI, and the surrounding shape is all there is to go on.
    assert "value-this-config-never-held" not in safe_detail(text, settings)


def test_secret_is_masked_before_truncation_could_cut_it_in_half(settings: Settings) -> None:
    detail = "x" * (health._DETAIL_MAX_CHARS - 5) + PASSWORD
    safe = safe_detail(detail, settings)
    assert PASSWORD[:5] not in safe


def test_long_or_multiline_detail_stays_one_short_line(settings: Settings) -> None:
    safe = safe_detail("first line\n  second line\n" + "y" * 1000, settings)
    assert "\n" not in safe
    assert safe.startswith("first line second line")
    assert len(safe) <= health._DETAIL_MAX_CHARS + 3


def test_format_results_prints_a_table_then_a_summary() -> None:
    lines = format_results(
        [CheckResult("kafka", True, "fine"), CheckResult("postgres", False, "down")]
    ).splitlines()
    assert lines[0].split() == ["CHECK", "STATUS", "DETAIL"]
    assert lines[1].split() == ["kafka", "ok", "fine"]
    assert lines[2].split() == ["postgres", "FAIL", "down"]
    assert lines[3] == "2 checks: 1 ok, 1 failed"


# --- Exit code of the command ---------------------------------------------------------------------


def invoke_check(monkeypatch: pytest.MonkeyPatch, checks: dict[str, health.Check], *args: str):
    """Run ``cascade check core`` with the given checks in place of the real ones.

    Real logging setup would point the root handler at the runner's stream, which closes on return,
    and every later test in this process would then log into a closed file.
    """
    monkeypatch.setattr("cascade.common.logs.configure_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(health, "core_checks", lambda *, include_docker=True: checks)
    return CliRunner().invoke(app, ["check", "core", *args])


def test_command_exits_zero_when_all_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    result = invoke_check(monkeypatch, {"kafka": ok_check("kafka")})
    assert result.exit_code == 0
    assert "1 checks: 1 ok, 0 failed" in result.output


def test_command_exits_one_when_a_check_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_settings: Settings) -> CheckResult:
        return CheckResult("redis", False, "down")

    result = invoke_check(monkeypatch, {"kafka": ok_check("kafka"), "redis": fail})
    assert result.exit_code == 1
    assert "2 checks: 1 ok, 1 failed" in result.output


def test_no_docker_flag_removes_only_the_docker_check() -> None:
    assert set(health.core_checks()) - set(health.core_checks(include_docker=False)) == {"docker"}


# --- Docker: parsing and judging ------------------------------------------------------------------


def test_parse_compose_ps_reads_one_object_per_line() -> None:
    output = "\n".join(json.dumps(row) for row in HEALTHY_ROWS) + "\n"
    assert parse_compose_ps(output) == HEALTHY_ROWS


def test_parse_compose_ps_reads_a_json_array() -> None:
    assert parse_compose_ps(json.dumps(HEALTHY_ROWS)) == HEALTHY_ROWS


def test_parse_compose_ps_reads_empty_output_as_no_services() -> None:
    assert parse_compose_ps("") == []
    assert parse_compose_ps("\n") == []


def test_compose_problems_accepts_running_services_and_jobs_that_exited_zero() -> None:
    assert compose_problems(HEALTHY_ROWS) == []


def replaced(service: str, **changes: Any) -> list[dict[str, Any]]:
    """Return the healthy rows with one service changed."""
    return [{**row, **changes} if row["Service"] == service else row for row in HEALTHY_ROWS]


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (replaced("kafka", Health="starting"), "kafka: running/starting"),
        (replaced("kafka", Health="unhealthy"), "kafka: running/unhealthy"),
        (replaced("redis", State="exited", Health=""), "redis: exited/no health"),
        (replaced("kafka-init", ExitCode=1), "kafka-init: exited with exit code 1"),
        (replaced("minio-init", State="running"), "minio-init: running with exit code 0"),
    ],
)
def test_compose_problems_rejects_each_bad_state(rows: list[dict[str, Any]], expected: str) -> None:
    assert compose_problems(rows) == [expected]


def one_off(service: str, **changes: Any) -> dict[str, Any]:
    """Build a row as ``docker compose run`` leaves it, with labels the way compose joins them."""
    labels = (
        "com.docker.compose.depends_on=minio:service_healthy:false,postgres:service_healthy:false,"
        "com.docker.compose.oneoff=True,com.docker.compose.project=cascade"
    )
    return {
        "Service": service,
        "Name": f"cascade-{service}-run-1a2b3c",
        "Labels": labels,
        "State": "running",
        "Health": "healthy",
        "ExitCode": 0,
        **changes,
    }


def real_labels(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give rows the labels a real service container has, as compose prints them."""
    return [{**row, "Labels": "com.docker.compose.oneoff=False"} for row in rows]


@pytest.mark.parametrize("position", ["before", "after"])
def test_a_healthy_one_off_cannot_hide_a_dead_service(position: str) -> None:
    rows = real_labels(replaced("kafka", State="exited", Health=""))
    extra = one_off("kafka")
    listed = [extra, *rows] if position == "before" else [*rows, extra]
    assert compose_problems(listed) == ["kafka: exited/no health"]


@pytest.mark.parametrize("position", ["before", "after"])
def test_a_later_good_one_off_cannot_hide_a_failed_init_job(position: str) -> None:
    rows = real_labels(replaced("kafka-init", ExitCode=1))
    extra = one_off("kafka-init", State="exited", Health="", ExitCode=0)
    listed = [extra, *rows] if position == "before" else [*rows, extra]
    assert compose_problems(listed) == ["kafka-init: exited with exit code 1"]


@pytest.mark.parametrize("position", ["before", "after"])
def test_a_stale_failed_one_off_cannot_fail_a_healthy_stack(position: str) -> None:
    # For example "compose run kafka-init" while the broker was down.
    rows = real_labels(HEALTHY_ROWS)
    extra = one_off("kafka-init", State="exited", Health="", ExitCode=137)
    listed = [extra, *rows] if position == "before" else [*rows, extra]
    assert compose_problems(listed) == []


def test_a_one_off_is_not_counted_as_the_service() -> None:
    rows = [row for row in real_labels(HEALTHY_ROWS) if row["Service"] != "redis"]
    assert compose_problems([*rows, one_off("redis")]) == ["redis: missing"]


def test_every_real_container_of_a_service_is_judged() -> None:
    # A scaled service with one dead replica must not pass because the last row looks fine.
    down = {"Service": "redis", "State": "exited", "Health": "", "ExitCode": 1}
    assert compose_problems([down, *HEALTHY_ROWS]) == ["redis: exited/no health"]


def test_compose_problems_reports_every_missing_service() -> None:
    assert compose_problems([]) == [
        *[f"{name}: missing" for name in health.LONG_RUNNING_SERVICES],
        *[f"{name}: missing" for name in health.INIT_JOBS],
    ]


def fake_docker(
    monkeypatch: pytest.MonkeyPatch, returncode: int, out: str, err: str = ""
) -> dict[str, Any]:
    """Make ``subprocess.run`` answer as the docker CLI would; return the keywords it was given."""
    seen: dict[str, Any] = {}

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert command[:4] == ["docker", "compose", "--profile", "core"]
        assert command[4:] == ["ps", "-a", "--format", "json"]
        seen.update(kwargs)
        return subprocess.CompletedProcess(command, returncode, out, err)

    monkeypatch.setattr(subprocess, "run", run)
    return seen


def test_check_docker_passes_on_a_healthy_stack(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    fake_docker(monkeypatch, 0, "\n".join(json.dumps(row) for row in HEALTHY_ROWS))
    assert check_docker(settings).ok is True


def test_check_docker_runs_from_the_project_root_within_the_limit(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    # Without cwd, make check-core fails from any other directory, which an integration test run
    # from the repo root cannot notice. Without timeout, a hung docker CLI holds the whole check.
    seen = fake_docker(monkeypatch, 0, "\n".join(json.dumps(row) for row in HEALTHY_ROWS))
    check_docker(settings)
    assert seen["cwd"] == settings.project_root
    assert seen["timeout"] == settings.health.client_timeout_s


def test_check_docker_reports_the_error_of_the_cli(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    fake_docker(monkeypatch, 1, "", "required variable POSTGRES_USER is missing a value")
    result = check_docker(settings)
    assert result.ok is False
    assert "POSTGRES_USER" in result.detail


# --- Kafka: judged by the shared comparison -------------------------------------------------------


def _matching_states(settings: Settings) -> dict[str, TopicState]:
    return {
        spec.name: TopicState(spec.name, spec.partitions, spec.retention_ms)
        for spec in topic_specs(settings)
    }


def test_check_kafka_passes_when_the_broker_matches_the_config(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    states = _matching_states(settings)
    monkeypatch.setattr("cascade.events.topics.list_topics", lambda *_a, **_k: states)
    result = check_kafka(settings)
    assert result.ok is True
    assert str(len(states)) in result.detail


def test_check_kafka_fails_on_a_missing_topic(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    states = _matching_states(settings)
    del states["dlq.v1"]
    monkeypatch.setattr("cascade.events.topics.list_topics", lambda *_a, **_k: states)
    result = check_kafka(settings)
    assert result.ok is False
    assert "dlq.v1: missing" in result.detail


# --- Postgres, MinIO, Redis: the paths a correctly built stack can never reach --------------------


class FakeCursor:
    """The result of one statement."""

    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = rows

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        return iter(self.rows)

    def fetchone(self) -> tuple[Any, ...] | None:
        return self.rows[0] if self.rows else None


class FakeConnection:
    """Answers the catalog queries of the check, and lets a test decide what gets refused."""

    def __init__(self, world: "FakePostgres", readonly: bool) -> None:
        self.world = world
        self.readonly = readonly
        self.rolled_back = 0

    def execute(self, sql: str, *_args: Any) -> FakeCursor:
        if sql.startswith("INSERT"):
            if self.world.insert_error is not None:
                raise self.world.insert_error
            if self.world.insert_allowed:
                self.world.inserted = True
                return FakeCursor([])
            raise psycopg.errors.InsufficientPrivilege("permission denied for table sim_runs")
        if "pg_database" in sql:
            return FakeCursor([(name,) for name in self.world.databases])
        if "information_schema" in sql:
            return FakeCursor([(name,) for name in self.world.tables])
        if sql.startswith("SHOW"):
            return FakeCursor([(self.world.time_zone,)])
        return FakeCursor([(0,)])

    def rollback(self) -> None:
        self.rolled_back += 1
        self.world.inserted = False


class FakePostgres:
    """A correct server by default; each test breaks one thing."""

    def __init__(self) -> None:
        self.databases = list(health.DATABASES)
        self.tables = list(health.CASCADE_TABLES)
        self.time_zone = "UTC"
        self.insert_allowed = False
        self.insert_error: psycopg.Error | None = None
        self.inserted = False
        self.mlflow_error: str | None = 'permission denied for database "mlflow"'
        self.other_refused = {"airflow", "postgres"}

    @contextmanager
    def connect(
        self, _postgres: Any, *, database: str | None = None, readonly: bool = False
    ) -> Iterator[FakeConnection]:
        if database == "mlflow" and readonly and self.mlflow_error is not None:
            raise health.DatabaseConnectionError(self.mlflow_error)
        if database in self.other_refused and readonly:
            raise health.DatabaseConnectionError(f'permission denied for database "{database}"')
        yield FakeConnection(self, readonly)


@pytest.fixture
def postgres(monkeypatch: pytest.MonkeyPatch) -> FakePostgres:
    """Replace the connection helper with a scripted server."""
    world = FakePostgres()
    monkeypatch.setattr(health, "connect", world.connect)
    return world


def test_check_postgres_passes_on_a_correct_server(
    postgres: FakePostgres, settings: Settings
) -> None:
    result = health.check_postgres(settings)
    assert result.ok is True, result.detail
    assert "INSERT refused" in result.detail


def test_check_postgres_fails_if_the_readonly_user_can_insert_and_undoes_it(
    postgres: FakePostgres, settings: Settings
) -> None:
    postgres.insert_allowed = True
    result = health.check_postgres(settings)
    assert result.ok is False
    assert "could INSERT" in result.detail
    assert postgres.inserted is False  # the probe row must never stay behind


def test_check_postgres_fails_if_the_readonly_user_can_reach_mlflow(
    postgres: FakePostgres, settings: Settings
) -> None:
    postgres.mlflow_error = None
    result = health.check_postgres(settings)
    assert result.ok is False
    assert "could connect to mlflow" in result.detail


@pytest.mark.parametrize("database", ["airflow", "postgres"])
def test_check_postgres_fails_if_the_readonly_user_can_reach_another_database(
    postgres: FakePostgres, settings: Settings, database: str
) -> None:
    postgres.other_refused.remove(database)
    result = health.check_postgres(settings)
    assert result.ok is False
    assert f"could connect to {database}" in result.detail


@pytest.mark.parametrize(
    "error",
    [
        psycopg.errors.UndefinedTable("relation cascade.sim_runs does not exist"),
        psycopg.OperationalError("server closed the connection unexpectedly"),
    ],
)
def test_only_a_permission_error_counts_as_insert_being_refused(
    postgres: FakePostgres, settings: Settings, error: psycopg.Error
) -> None:
    # Any other error means the INSERT never reached the permission system, so it proves nothing
    # about the role. The check must not then report "INSERT refused".
    postgres.insert_error = error
    result = run_checks({"postgres": health.check_postgres}, settings)[0]
    assert result.ok is False
    assert "INSERT refused" not in result.detail
    assert type(error).__name__ in result.detail


def test_only_a_permission_error_counts_as_mlflow_being_refused(
    postgres: FakePostgres, settings: Settings
) -> None:
    # A refused connection for any other reason says nothing about the role's permissions.
    postgres.mlflow_error = "connection refused"
    with pytest.raises(health.DatabaseConnectionError):
        health.check_postgres(settings)


@pytest.mark.parametrize(
    ("change", "text"),
    [
        ({"databases": ["cascade", "airflow"]}, "database mlflow missing"),
        ({"tables": ["sim_runs"]}, "table cascade.flights missing"),
        ({"time_zone": "Europe/Istanbul"}, "session time zone is Europe/Istanbul"),
    ],
)
def test_check_postgres_names_what_is_wrong(
    postgres: FakePostgres, settings: Settings, change: dict[str, Any], text: str
) -> None:
    for name, value in change.items():
        setattr(postgres, name, value)
    result = health.check_postgres(settings)
    assert result.ok is False
    assert text in result.detail


class FakeBuckets:
    """Answers ``head_bucket`` the way S3 does."""

    def __init__(self, missing: set[str], forbidden: bool = False) -> None:
        self.missing = missing
        self.forbidden = forbidden

    def head_bucket(self, Bucket: str) -> None:
        if self.forbidden:
            raise ClientError({"Error": {"Code": "403"}}, "HeadBucket")
        if Bucket in self.missing:
            raise ClientError({"Error": {"Code": "404"}}, "HeadBucket")


def test_check_minio_names_the_missing_bucket(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    monkeypatch.setattr(health, "_s3_client", lambda _settings: FakeBuckets({"dvc"}))
    result = health.check_minio(settings)
    assert result.ok is False
    assert result.detail == "missing buckets: dvc"


def test_check_minio_does_not_call_a_refused_login_a_missing_bucket(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    # A wrong password must surface as what it is, not send someone looking for a bucket.
    monkeypatch.setattr(health, "_s3_client", lambda _settings: FakeBuckets(set(), forbidden=True))
    with pytest.raises(ClientError):
        health.check_minio(settings)


def test_s3_client_makes_one_attempt_within_the_client_limit(settings: Settings) -> None:
    # A closed port fails within the check's limit with or without these, so only the client's own
    # configuration can show them. boto3's default retries would double the time a dead S3 takes.
    config = health._s3_client(settings).meta.config
    assert config.retries["total_max_attempts"] == 1
    assert config.connect_timeout == settings.health.client_timeout_s
    assert config.read_timeout == settings.health.client_timeout_s


def test_s3_client_refuses_to_start_without_credentials() -> None:
    # Otherwise boto3 searches its own chain, up to the EC2 metadata endpoint, and seems to hang.
    with pytest.raises(ValueError, match="AWS_ACCESS_KEY_ID"):
        health._s3_client(load_settings())


class FakeRedis:
    """Stores what it is given, optionally returning something else to prove the check compares."""

    def __init__(self, corrupt: bool = False) -> None:
        self.corrupt = corrupt
        self.expiry: int | None = None
        self.closed = False

    def ping(self) -> bool:
        return True

    def set(self, key: str, value: bytes, ex: int) -> None:
        self.value = value
        self.expiry = ex

    def get(self, key: str) -> bytes:
        return b"other" if self.corrupt else self.value

    def close(self) -> None:
        self.closed = True


def test_check_redis_writes_with_a_ttl_and_closes(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    fake = FakeRedis()
    monkeypatch.setattr("redis.Redis", lambda **_kwargs: fake)
    assert health.check_redis(settings).ok is True
    assert fake.expiry == settings.health.redis_probe_ttl_s
    assert fake.closed is True


def test_check_redis_gives_its_client_limits_and_no_retries(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    # A closed port fails at once either way, so only the arguments can show this. redis-py retries
    # with backoff by default, which matters on a host that does not answer at all.
    seen: dict[str, Any] = {}

    def build(**kwargs: Any) -> FakeRedis:
        seen.update(kwargs)
        return FakeRedis()

    monkeypatch.setattr("redis.Redis", build)
    health.check_redis(settings)
    assert seen["retry"].get_retries() == 0
    assert seen["socket_timeout"] == settings.health.client_timeout_s
    assert seen["socket_connect_timeout"] == settings.health.client_timeout_s


def test_check_redis_fails_when_the_write_does_not_read_back(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    fake = FakeRedis(corrupt=True)
    monkeypatch.setattr("redis.Redis", lambda **_kwargs: fake)
    result = health.check_redis(settings)
    assert result.ok is False
    assert "different value" in result.detail
    assert fake.closed is True


# --- MLflow: what the artifact round trip proves --------------------------------------------------


class FakeS3:
    """A bucket held in a dict, so a test can see exactly what stays behind."""

    def __init__(self, objects: dict[str, bytes] | None = None) -> None:
        self.objects = dict(objects or {})
        self.fail_deletes = False

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.objects[Key])}

    def list_objects_v2(self, Bucket: str, Prefix: str) -> dict[str, Any]:
        return {"Contents": [{"Key": key} for key in self.objects if key.startswith(Prefix)]}

    def delete_object(self, Bucket: str, Key: str) -> None:
        if self.fail_deletes:
            raise ConnectionError("minio is down")
        self.objects.pop(Key, None)


class FakeMlflow:
    """A tracking client whose artifact log writes straight into the fake bucket."""

    def __init__(self, s3: FakeS3, *, corrupt: bool = False, upload_error: Exception | None = None):
        self.s3 = s3
        self.corrupt = corrupt
        self.upload_error = upload_error
        self.deleted_runs: list[str] = []
        self.fail_delete_run = False

    def get_experiment_by_name(self, name: str) -> Any:
        return SimpleNamespace(experiment_id=EXPERIMENT_ID)

    def create_run(self, experiment_id: str) -> Any:
        return SimpleNamespace(info=SimpleNamespace(run_id=RUN_ID, artifact_uri=ARTIFACT_URI))

    def log_text(self, run_id: str, text: str, artifact_file: str) -> None:
        if self.upload_error is not None:
            raise self.upload_error
        body = b"other bytes" if self.corrupt else text.encode()
        self.s3.objects[PROBE_KEY] = body

    def delete_run(self, run_id: str) -> None:
        if self.fail_delete_run:
            raise ConnectionError("tracking server is down")
        self.deleted_runs.append(run_id)


def active(_run_id: str) -> str:
    return "active"


def test_round_trip_passes_names_the_s3_key_and_cleans_up(settings: Settings) -> None:
    s3 = FakeS3()
    client = FakeMlflow(s3)
    result = artifact_round_trip(client, s3, active, settings)
    assert result.ok is True
    assert f"s3://mlflow-artifacts/{PROBE_KEY}" in result.detail
    assert s3.objects == {}
    assert client.deleted_runs == [RUN_ID]


def test_round_trip_fails_when_the_stored_bytes_differ(settings: Settings) -> None:
    s3 = FakeS3()
    client = FakeMlflow(s3, corrupt=True)
    result = artifact_round_trip(client, s3, active, settings)
    assert result.ok is False
    assert "differ" in result.detail
    assert s3.objects == {}


def test_round_trip_fails_when_the_object_never_reached_s3(settings: Settings) -> None:
    # This is what a server writing to its local disk looks like from the outside.
    s3 = FakeS3()

    class DiskServer(FakeMlflow):
        def log_text(self, run_id: str, text: str, artifact_file: str) -> None:
            pass

    result = artifact_round_trip(DiskServer(s3), s3, active, settings)
    assert result.ok is False
    assert "KeyError" in result.detail


@pytest.mark.parametrize(("stage", "text"), [(None, "no row"), ("deleted", "deleted")])
def test_round_trip_fails_when_postgres_has_no_active_run(
    settings: Settings, stage: str | None, text: str
) -> None:
    s3 = FakeS3()
    result = artifact_round_trip(FakeMlflow(s3), s3, lambda _run: stage, settings)
    assert result.ok is False
    assert text in result.detail


def test_failed_upload_still_cleans_up_the_run(settings: Settings) -> None:
    s3 = FakeS3()
    client = FakeMlflow(s3, upload_error=TimeoutError("server gone"))
    result = artifact_round_trip(client, s3, active, settings)
    assert result.ok is False
    assert "server gone" in result.detail
    assert client.deleted_runs == [RUN_ID]


def test_cleanup_failure_is_reported_even_after_a_failed_upload(settings: Settings) -> None:
    # Seen for real with MinIO stopped: both failures must reach the table, cleanup first.
    s3 = FakeS3()
    s3.fail_deletes = True
    client = FakeMlflow(s3, upload_error=TimeoutError("x" * 2000))
    client.fail_delete_run = True
    result = artifact_round_trip(client, s3, active, settings)
    detail = safe_detail(result.detail, settings)
    assert "could not delete s3://" in detail
    assert f"could not delete run {RUN_ID}" in detail


def test_failed_cleanup_alone_fails_the_check(settings: Settings) -> None:
    s3 = FakeS3()
    s3.fail_deletes = True
    result = artifact_round_trip(FakeMlflow(s3), s3, active, settings)
    assert result.ok is False
    assert "could not delete" in result.detail


def test_cleanup_removes_earlier_probes_but_nothing_else(settings: Settings) -> None:
    # A probe from an earlier outage goes; another artifact in the same experiment must survive.
    orphan = f"{EXPERIMENT_ID}/old/artifacts/healthcheck/probe.txt"
    model = f"{EXPERIMENT_ID}/real/artifacts/model.pkl"
    other_experiment = "8/run/artifacts/healthcheck/probe.txt"
    s3 = FakeS3({orphan: b"late upload", model: b"weights", other_experiment: b"not ours"})
    result = artifact_round_trip(FakeMlflow(s3), s3, active, settings)
    assert result.ok is True
    assert set(s3.objects) == {model, other_experiment}


def test_experiment_is_created_on_first_use(settings: Settings) -> None:
    s3 = FakeS3()

    class NewServer(FakeMlflow):
        created: ClassVar[list[str]] = []

        def get_experiment_by_name(self, name: str) -> Any:
            return None

        def create_experiment(self, name: str) -> str:
            self.created.append(name)
            return EXPERIMENT_ID

    client = NewServer(s3)
    assert artifact_round_trip(client, s3, active, settings).ok is True
    assert client.created == [settings.mlflow.healthcheck_experiment]


# --- Real clients against closed and misbehaving ports: nobody retries for minutes ----------------


def closed_port() -> int:
    """Return a local port with nothing listening on it."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


@pytest.fixture
def dead_stack() -> Settings:
    """Settings pointing every client at a closed port, with the shipped hard limit."""
    port = closed_port()
    return load_settings(
        kafka={"bootstrap_servers": f"127.0.0.1:{port}"},
        postgres={"host": "127.0.0.1", "port": port, "password": PASSWORD},
        redis={"host": "127.0.0.1", "port": port},
        mlflow={"tracking_uri": f"http://127.0.0.1:{port}"},
        s3={
            "endpoint_url": f"http://127.0.0.1:{port}",
            "access_key_id": "not-secret",
            "secret_access_key": SECRET_KEY,
        },
        health={"client_timeout_s": 1},
    )


@pytest.mark.parametrize("name", ["kafka", "postgres", "redis", "minio", "mlflow"])
def test_dead_service_fails_through_its_client_not_the_hard_limit(
    dead_stack: Settings, name: str
) -> None:
    checks = health.core_checks(include_docker=False)
    results = run_checks({name: checks[name]}, dead_stack)
    assert results[0].ok is False
    # The hard limit is the safety net: the client's own bounds must end the check before it.
    assert "no result within" not in results[0].detail
    assert PASSWORD not in results[0].detail
    assert SECRET_KEY not in results[0].detail


class _HealthyButBroken(http.server.BaseHTTPRequestHandler):
    """Answer /health and return 503 to the rest, the status MLflow's client retries on."""

    def do_GET(self) -> None:
        status = 200 if self.path == "/health" else 503
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *_args: Any) -> None:
        pass


@pytest.fixture
def broken_tracking_server() -> Iterator[str]:
    """Run a server that makes MLflow's client want to retry."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HealthyButBroken)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    thread.join()


def test_mlflow_client_does_not_retry_for_minutes(broken_tracking_server: str) -> None:
    # The default is 7 retries with backoff, over two minutes. Only the limits set in the check
    # prevent it, so a change in how MLflow reads them fails here.
    settings = load_settings(
        mlflow={"tracking_uri": broken_tracking_server},
        s3={"access_key_id": "not-secret", "secret_access_key": SECRET_KEY},
        health={"client_timeout_s": 2},
    )
    started = time.monotonic()
    result = run_checks({"mlflow": health.check_mlflow}, settings)[0]
    assert result.ok is False
    assert "no result within" not in result.detail
    assert time.monotonic() - started < settings.health.check_timeout_s


def test_check_core_output_is_only_the_table(broken_tracking_server: str) -> None:
    # A fresh interpreter, because MLflow's hint and handler both depend on what runs at its import.
    # AI_AGENT makes MLflow believe a coding agent is driving, so the hint would fire. The tracking
    # server answers /health, so the check does reach the point of importing MLflow. Every other
    # client points at a closed port, and --no-docker keeps it away from any real stack.
    port = closed_port()
    environment = {
        **os.environ,
        "AI_AGENT": "1",
        "CASCADE__KAFKA__BOOTSTRAP_SERVERS": f"127.0.0.1:{port}",
        "CASCADE__POSTGRES__HOST": "127.0.0.1",
        "CASCADE__POSTGRES__PORT": str(port),
        "CASCADE__REDIS__HOST": "127.0.0.1",
        "CASCADE__REDIS__PORT": str(port),
        "CASCADE__MLFLOW__TRACKING_URI": broken_tracking_server,
        "CASCADE__S3__ENDPOINT_URL": f"http://127.0.0.1:{port}",
        "CASCADE__HEALTH__CLIENT_TIMEOUT_S": "1",
        "AWS_ACCESS_KEY_ID": "not-secret",
        "AWS_SECRET_ACCESS_KEY": SECRET_KEY,
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from cascade.cli import app; app(['check', 'core', '--no-docker'])",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert result.returncode == 1
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert lines[0].split() == ["CHECK", "STATUS", "DETAIL"]
    assert [line.split()[0] for line in lines[1:-1]] == [
        "kafka",
        "postgres",
        "redis",
        "minio",
        "mlflow",
    ]
    assert lines[-1] == "5 checks: 0 ok, 5 failed"


def test_library_warnings_during_check_core_stay_out_of_the_table() -> None:
    # Without logging set up, a library's WARNING reaches stderr through logging's last resort, and
    # a Python warning prints there too, in the middle of the table.
    code = """
import logging, warnings
from cascade.common import health
def noisy(_settings):
    logging.getLogger("some.library").warning("noise from a logger")
    warnings.warn("noise from a warning")
    return health.CheckResult("noisy", True, "fine")
health.core_checks = lambda *, include_docker=True: {"noisy": noisy}
from cascade.cli import app
app(["check", "core"])
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0
    assert result.stderr == ""
    assert "noise" not in result.stdout
    assert result.stdout.splitlines()[-1] == "1 checks: 1 ok, 0 failed"


def test_mlflow_limits_do_not_outlive_the_check(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "77")
    monkeypatch.delenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", raising=False)
    with health._mlflow_client_limits(settings):
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "1"
        assert os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] == "0"
    assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "77"
    assert "MLFLOW_HTTP_REQUEST_MAX_RETRIES" not in os.environ
