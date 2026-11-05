"""The checks behind ``cascade check core``: they prove the stack works, not just that it runs.

A green ``docker compose ps`` only says the processes answer their healthchecks. The acceptance
criteria of the platform are stronger, so each check does the real thing a later component will do.
The MLflow check is the clearest case: an artifact logged through the tracking server is read back
straight from S3 with its bytes compared, which is the only way to tell that it landed in MinIO and
not on the server's local disk. A check that looked only at the server's answer would pass either
way.

Three rules shape the code, because the moment this runs is when something is already wrong:

* **One failure never hides another.** ``run_checks`` catches whatever a check raises, so one dead
  service still leaves a full table saying what else is broken.
* **A dead service fails in seconds.** Client libraries retry for minutes by default: MLflow's HTTP
  client backs off over 7 retries and redis-py also retries. So retries are switched off, and the
  Docker, Kafka, Redis, S3 and MLflow clients get ``health.client_timeout_s``. Postgres is the
  exception: it connects under ``postgres.connect_timeout_s`` and its queries have no limit of their
  own. Each check also runs under ``health.check_timeout_s`` in a daemon thread, which is what cuts
  a Postgres server that accepts the connection and then hangs, and which holds even if a library
  ignores its timeout.
* **No detail carries a secret.** Client errors can quote connection strings, so every detail passes
  through one scrubber before it reaches the caller, no matter which check wrote it.

Heavy clients (confluent_kafka, redis, boto3, mlflow) are imported inside their checks, so the CLI
stays light, and an image without one of them reports that as a failed check rather than crashing.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlparse

import httpx
import psycopg

from cascade.common.config import Settings
from cascade.common.db import DatabaseConnectionError, connect
from cascade.common.logs import scrub_text

# What the core profile must contain. tests/unit/test_compose_policy.py keeps these equal to
# docker-compose.yml and to the DDL, so neither can gain a service or a table without a check here.
LONG_RUNNING_SERVICES = ("kafka", "postgres", "redis", "minio", "mlflow")
# The read-only role stays inside the cascade database (infra/sql/002_readonly_user.sh).
_READONLY_REFUSED_DATABASES = ("mlflow", "airflow", "postgres")
INIT_JOBS = ("kafka-init", "minio-init")
DATABASES = ("cascade", "mlflow", "airflow")
CASCADE_TABLES = (
    "sim_runs",
    "flights",
    "predictions",
    "labels",
    "monitoring_metrics",
    "drift_reports",
    "alerts",
    "nas_events",
    "live_metar",
)

_DETAIL_MAX_CHARS = 400  # MLflow and boto3 errors can run for pages; the table has to stay readable
_MASK = "***"
_REDIS_PROBE_KEY = "cascade:healthcheck"
_ARTIFACT_PATH = "healthcheck/probe.txt"
_ONE_OFF_LABEL = "com.docker.compose.oneoff=true"


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one check, in the form the table prints."""

    name: str
    ok: bool
    detail: str


Check = Callable[[Settings], CheckResult]


# --- Docker -------------------------------------------------------------------------------------


def parse_compose_ps(output: str) -> list[dict[str, Any]]:
    """Parse ``docker compose ps --format json``.

    Compose has written both shapes across versions: a single JSON array, and one object per line.
    """
    text = output.strip()
    if not text:
        return []
    if text.startswith("["):
        rows: list[dict[str, Any]] = json.loads(text)
        return rows
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _is_one_off(row: Mapping[str, Any]) -> bool:
    """Tell a container from ``docker compose run`` apart from the service's real one.

    ``ps -a`` lists both under one service name, and a one-off says nothing about the stack. Compose
    joins labels with commas, and a label's own value can hold commas too (``depends_on`` does), but
    the marker is only ever a whole item, so splitting is safe.
    """
    return _ONE_OFF_LABEL in str(row.get("Labels", "")).lower().split(",")


def compose_problems(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return what is wrong with the core services; an exited init job is fine only with code 0.

    Every real container of a service is judged. Keeping one row per service would let the last one
    in the listing decide: a later one-off could hide a dead service, and a stale failed one-off
    could fail a healthy stack until someone removed it.
    """
    by_service: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if not _is_one_off(row):
            by_service.setdefault(str(row.get("Service")), []).append(row)
    problems: list[str] = []
    for service in LONG_RUNNING_SERVICES:
        if service not in by_service:
            problems.append(f"{service}: missing")
        for row in by_service.get(service, []):
            if row.get("State") != "running" or row.get("Health") != "healthy":
                state = f"{row.get('State')}/{row.get('Health') or 'no health'}"
                problems.append(f"{service}: {state}")
    for job in INIT_JOBS:
        if job not in by_service:
            problems.append(f"{job}: missing")
        for row in by_service.get(job, []):
            if row.get("State") != "exited" or row.get("ExitCode") != 0:
                problems.append(f"{job}: {row.get('State')} with exit code {row.get('ExitCode')}")
    return problems


def check_docker(settings: Settings) -> CheckResult:
    """Long-running services are running and healthy, init jobs exited 0, none is missing."""
    completed = subprocess.run(
        ["docker", "compose", "--profile", "core", "ps", "-a", "--format", "json"],
        cwd=settings.project_root,
        capture_output=True,
        text=True,
        timeout=settings.health.client_timeout_s,
        check=False,
    )
    if completed.returncode != 0:
        message = completed.stderr.strip() or f"exit code {completed.returncode}"
        return CheckResult("docker", False, f"docker compose ps failed: {message}")
    problems = compose_problems(parse_compose_ps(completed.stdout))
    if problems:
        return CheckResult("docker", False, "; ".join(problems))
    return CheckResult(
        "docker",
        True,
        f"{len(LONG_RUNNING_SERVICES)} services healthy, {len(INIT_JOBS)} init jobs exited 0",
    )


# --- Kafka --------------------------------------------------------------------------------------


def check_kafka(settings: Settings) -> CheckResult:
    """The broker answers and every config topic has its configured partitions and retention."""
    from cascade.events.topics import list_topics, topic_problems

    states = list_topics(settings, timeout_s=settings.health.client_timeout_s)
    problems = topic_problems(settings, states)
    if problems:
        return CheckResult("kafka", False, "; ".join(problems))
    count = len(settings.kafka.topics)
    return CheckResult(
        "kafka",
        True,
        f"{count} topics match the config on {settings.kafka.bootstrap_servers}",
    )


# --- Postgres -----------------------------------------------------------------------------------


def _readonly_problems(settings: Settings) -> list[str]:
    """Prove what the read-only role can and cannot do, by trying it.

    A refused INSERT has to be the permission error itself: any other error would mean the check
    never reached the permission system, so it would say nothing about the role.
    """
    problems: list[str] = []
    with connect(settings.postgres, readonly=True) as connection:
        connection.execute("SELECT count(*) FROM cascade.sim_runs")
        connection.rollback()
        try:
            connection.execute(
                "INSERT INTO cascade.sim_runs (sim_run_id, sim_start, status) "
                "VALUES ('healthcheck', now(), 'healthcheck')"
            )
        except psycopg.errors.InsufficientPrivilege:
            pass
        else:
            problems.append("read-only user could INSERT")
        connection.rollback()
    for database in _READONLY_REFUSED_DATABASES:
        try:
            with connect(settings.postgres, database=database, readonly=True):
                problems.append(f"read-only user could connect to {database}")
        except DatabaseConnectionError as error:
            if "permission denied" not in str(error):
                raise
    return problems


def check_postgres(settings: Settings) -> CheckResult:
    """Databases, schema tables, session time zone and the read-only role's limits are all right."""
    problems: list[str] = []
    with connect(settings.postgres) as connection:
        databases = {row[0] for row in connection.execute("SELECT datname FROM pg_database")}
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'cascade'"
            )
        }
        time_zone_row = connection.execute("SHOW TIME ZONE").fetchone()
    time_zone = time_zone_row[0] if time_zone_row is not None else None
    problems.extend(f"database {name} missing" for name in DATABASES if name not in databases)
    problems.extend(
        f"table cascade.{name} missing" for name in CASCADE_TABLES if name not in tables
    )
    if time_zone != "UTC":
        problems.append(f"session time zone is {time_zone}")
    problems.extend(_readonly_problems(settings))
    if problems:
        return CheckResult("postgres", False, "; ".join(problems))
    return CheckResult(
        "postgres",
        True,
        f"{len(DATABASES)} databases, {len(CASCADE_TABLES)} tables, session UTC; "
        f"{settings.postgres.readonly_user}: SELECT ok, INSERT refused, "
        f"{' and '.join(_READONLY_REFUSED_DATABASES)} refused",
    )


# --- Redis --------------------------------------------------------------------------------------


def check_redis(settings: Settings) -> CheckResult:
    """PING answers and a write reads back, so the store is not merely up but also writable.

    The key has a short TTL rather than a delete, so it goes away even if the check dies halfway.
    """
    import redis
    from redis.backoff import NoBackoff
    from redis.retry import Retry

    timeout = settings.health.client_timeout_s
    client = redis.Redis(
        host=settings.redis.host,
        port=settings.redis.port,
        db=settings.redis.db,
        socket_timeout=timeout,
        socket_connect_timeout=timeout,
        retry=Retry(NoBackoff(), 0),
    )
    try:
        client.ping()
        token = uuid.uuid4().hex.encode()
        client.set(_REDIS_PROBE_KEY, token, ex=settings.health.redis_probe_ttl_s)
        if client.get(_REDIS_PROBE_KEY) != token:
            return CheckResult("redis", False, "probe key read back a different value")
    finally:
        client.close()
    return CheckResult(
        "redis", True, f"PING ok, wrote a key with TTL {settings.health.redis_probe_ttl_s} s"
    )


# --- S3 -----------------------------------------------------------------------------------------


def _s3_client(settings: Settings) -> Any:
    """Build a boto3 client that makes one attempt and gives up quickly.

    Missing credentials raise here. boto3 would otherwise go looking in its own chain, including the
    EC2 metadata endpoint, and a dead-simple configuration error would look like a timeout.
    """
    import boto3
    from botocore.config import Config

    access_key = settings.s3.access_key_id
    secret_key = settings.s3.secret_access_key
    if access_key is None or secret_key is None:
        raise ValueError("AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are not set")
    timeout = settings.health.client_timeout_s
    return boto3.client(
        "s3",
        endpoint_url=settings.s3.endpoint_url,
        region_name=settings.s3.region,
        aws_access_key_id=access_key.get_secret_value(),
        aws_secret_access_key=secret_key.get_secret_value(),
        config=Config(
            connect_timeout=timeout,
            read_timeout=timeout,
            retries={"total_max_attempts": 1},
            s3={"addressing_style": "path"},
        ),
    )


def check_minio(settings: Settings) -> CheckResult:
    """The three buckets from the config exist."""
    from botocore.exceptions import ClientError

    client = _s3_client(settings)
    buckets = settings.s3.buckets.model_dump()
    missing: list[str] = []
    for bucket in buckets.values():
        try:
            client.head_bucket(Bucket=bucket)
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {"404", "NoSuchBucket"}:
                raise
            missing.append(bucket)
    if missing:
        return CheckResult("minio", False, f"missing buckets: {', '.join(missing)}")
    return CheckResult("minio", True, f"buckets exist: {', '.join(buckets.values())}")


# --- MLflow -------------------------------------------------------------------------------------


@contextmanager
def _mlflow_client_limits(settings: Settings) -> Iterator[None]:
    """Set MLflow's client limits for the duration of one check.

    MLflow reads these only from the environment, at each call, and its defaults retry 7 times with
    backoff over a 120 s timeout, so a dead server would take minutes. The previous values come back
    afterwards so nothing outlives the check.
    """
    limits = {
        "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
        "MLFLOW_HTTP_REQUEST_TIMEOUT": str(settings.health.client_timeout_s),
    }
    previous = {name: os.environ.get(name) for name in limits}
    os.environ.update(limits)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _s3_key(artifact_uri: str, artifact_path: str) -> str:
    """Turn a run's artifact URI into the object key; the proxy maps it onto the bucket root.

    ``mlflow-artifacts:/3/abc/artifacts`` is stored as ``3/abc/artifacts/<path>`` in the bucket that
    the server's ``--artifacts-destination`` names.
    """
    return f"{urlparse(artifact_uri).path.strip('/')}/{artifact_path}"


def _experiment_id(client: Any, name: str) -> str:
    """Return the experiment's id, creating it on first use."""
    experiment = client.get_experiment_by_name(name)
    experiment_id: str = (
        experiment.experiment_id if experiment is not None else client.create_experiment(name)
    )
    return experiment_id


def artifact_round_trip(
    client: Any, s3: Any, run_stage: Callable[[str], str | None], settings: Settings
) -> CheckResult:
    """Log an artifact through MLflow, then prove where the run and the bytes really went.

    The clients come in as arguments so the proof can be tested without a stack: the byte comparison
    and the cleanup are the point of this check, and a mistake in either would stay silent. The
    payload is random, so old data left in the bucket cannot pass for this upload.

    Failures are collected rather than raised, because cleanup has to run after a failed upload and
    what it could not clean must still reach the table. Cleanup problems come first: they are short,
    and a long MLflow error would otherwise push them past the length limit of a detail.
    """
    bucket = settings.s3.buckets.mlflow_artifacts
    experiment_id = _experiment_id(client, settings.mlflow.healthcheck_experiment)
    run = client.create_run(experiment_id)
    run_id = run.info.run_id
    key = _s3_key(run.info.artifact_uri, _ARTIFACT_PATH)
    location = f"s3://{bucket}/{key}"
    payload = f"cascade healthcheck {uuid.uuid4()}\n"

    problems: list[str] = []
    try:
        client.log_text(run_id, payload, _ARTIFACT_PATH)
        stored = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        if stored != payload.encode():
            problems.append(f"bytes at {location} differ from what was logged")
        stage = run_stage(run_id)
        if stage != "active":
            problems.append(f"run {run_id} in the Postgres mlflow database: {stage or 'no row'}")
    except Exception as error:
        problems.append(f"{type(error).__name__}: {error}")
    problems = [*_clean_up(client, s3, run_id, bucket, experiment_id, key), *problems]
    if problems:
        return CheckResult("mlflow", False, "; ".join(problems))
    return CheckResult(
        "mlflow",
        True,
        f"run {run_id} in Postgres, artifact bytes verified at {location}; removed afterwards",
    )


def _clean_up(
    client: Any, s3: Any, run_id: str, bucket: str, experiment_id: str, key: str
) -> list[str]:
    """Delete probe objects and soft-delete the run; return what could not be cleaned.

    Probes of earlier runs go too. When a client times out, the server keeps uploading, so a check
    during an S3 outage leaves an object that arrives after its own cleanup has already failed (seen
    with MinIO stopped mid-check). The match is on the probe's exact path, so a mistake in
    ``mlflow.healthcheck_experiment`` could never delete a real experiment's artifacts.
    """
    problems: list[str] = []
    try:
        listing = s3.list_objects_v2(Bucket=bucket, Prefix=f"{experiment_id}/")
        keys = {item["Key"] for item in listing.get("Contents", [])}
        probes = {name for name in keys if name.endswith(f"/{_ARTIFACT_PATH}")}
        for name in sorted(probes | {key}):
            s3.delete_object(Bucket=bucket, Key=name)
    except Exception as error:
        problems.append(f"could not delete s3://{bucket}/{key}: {error}")
    try:
        client.delete_run(run_id)
    except Exception as error:
        problems.append(f"could not delete run {run_id}: {error}")
    return problems


def _mlflow_run_stage(settings: Settings, run_id: str) -> str | None:
    """Read the run's row directly from Postgres, which proves the server uses that backend."""
    with connect(settings.postgres, database="mlflow") as connection:
        row = connection.execute(
            "SELECT lifecycle_stage FROM runs WHERE run_uuid = %s", (run_id,)
        ).fetchone()
    return row[0] if row is not None else None


def check_mlflow(settings: Settings) -> CheckResult:
    """The server is up, and a test run reaches both of its real backends (Postgres and MinIO)."""
    tracking_uri = settings.mlflow.tracking_uri
    response = httpx.get(
        f"{tracking_uri.rstrip('/')}/health", timeout=settings.health.client_timeout_s
    )
    if response.status_code != httpx.codes.OK:
        return CheckResult("mlflow", False, f"/health returned {response.status_code}")
    s3 = _s3_client(settings)
    with _mlflow_client_limits(settings):
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=tracking_uri)
        return artifact_round_trip(
            client, s3, lambda run_id: _mlflow_run_stage(settings, run_id), settings
        )


# --- Running and printing -------------------------------------------------------------------------


def core_checks(*, include_docker: bool = True) -> dict[str, Check]:
    """Return the core checks by name; ``--no-docker`` is for places with no docker CLI to ask."""
    checks: dict[str, Check] = {
        "kafka": check_kafka,
        "postgres": check_postgres,
        "redis": check_redis,
        "minio": check_minio,
        "mlflow": check_mlflow,
    }
    return {"docker": check_docker, **checks} if include_docker else checks


def _known_secrets(settings: Settings) -> list[str]:
    """Return the configured secret values, longest first so one inside another is fully hidden."""
    secrets = (
        settings.postgres.password,
        settings.postgres.readonly_password,
        settings.s3.secret_access_key,
    )
    values = {secret.get_secret_value() for secret in secrets if secret is not None}
    return sorted((value for value in values if value), key=len, reverse=True)


def safe_detail(detail: str, settings: Settings) -> str:
    """Make a detail safe and short: known secrets go first, then anything that looks like one.

    Replacing the exact values is what catches a bare password with nothing beside it to recognize
    it by. The truncation comes last, so it can never cut a secret in half before it is matched.
    """
    for secret in _known_secrets(settings):
        detail = detail.replace(secret, _MASK)
    detail = re.sub(r"\s+", " ", scrub_text(detail)).strip()
    if len(detail) > _DETAIL_MAX_CHARS:
        detail = f"{detail[:_DETAIL_MAX_CHARS]}..."
    return detail


def _run_one(name: str, check: Check, settings: Settings) -> CheckResult:
    """Run one check under the hard time limit; whatever goes wrong becomes a failed result.

    A daemon thread, because Python cannot kill a thread: a check stuck in a library call is simply
    left behind, and it cannot delay the other checks or the exit of the process.
    """
    outcome: list[CheckResult] = []

    def target() -> None:
        try:
            outcome.append(check(settings))
        except Exception as error:
            outcome.append(CheckResult(name, False, f"{type(error).__name__}: {error}"))

    thread = threading.Thread(target=target, name=f"check-{name}", daemon=True)
    thread.start()
    limit = settings.health.check_timeout_s
    thread.join(limit)
    if not outcome:
        return CheckResult(name, False, f"no result within {limit} s")
    return outcome[0]


def run_checks(checks: Mapping[str, Check], settings: Settings) -> list[CheckResult]:
    """Run every check in order, so the table is stable, and scrub each detail on its way out."""
    results: list[CheckResult] = []
    for name, check in checks.items():
        result = _run_one(name, check, settings)
        results.append(replace(result, detail=safe_detail(result.detail, settings)))
    return results


def format_results(results: Sequence[CheckResult]) -> str:
    """Render the table for a human, then one summary line."""
    width = max((len(result.name) for result in results), default=0)
    lines = [f"{'CHECK':<{width}}  STATUS  DETAIL"]
    lines.extend(
        f"{result.name:<{width}}  {'ok' if result.ok else 'FAIL':<6}  {result.detail}"
        for result in results
    )
    failed = sum(not result.ok for result in results)
    lines.append(f"{len(results)} checks: {len(results) - failed} ok, {failed} failed")
    return "\n".join(lines)
