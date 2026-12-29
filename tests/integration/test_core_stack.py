"""The real checks against the real stack: ``make up-core`` first, then ``make test-integration``.

These prove the acceptance criteria of T0.3 with no fakes. They also cover the few behaviours a fake
cannot vouch for: how the real broker answers an incremental config change, and what MLflow's Host
validation does. Nothing here depends on leftovers: every test removes what it creates.
"""

from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from cascade.cli import app
from cascade.common import health
from cascade.common.config import Settings, get_settings, load_settings
from cascade.common.db import connect
from cascade.events.topics import (
    TopicPartitionMismatchError,
    TopicResult,
    create_topics,
    list_topics,
    new_admin,
)

pytestmark = pytest.mark.integration

TEST_TOPIC = "cascade.test.core-stack"
MLFLOW_SEARCH_PATH = "/api/2.0/mlflow/experiments/search?max_results=1"


@pytest.fixture(autouse=True)
def isolate_settings_environment() -> Iterator[None]:
    """Replace the fixture of the same name in ``tests/conftest.py``.

    That one hides ``.env`` from every test, and these tests need its real credentials. Overriding
    by name applies to this module only, so unit tests stay isolated.
    """
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def settings() -> Settings:
    """Read the settings as the host-side tools do, ``.env`` included."""
    return get_settings()


@pytest.mark.parametrize("name", ["docker", "kafka", "postgres", "redis", "minio", "mlflow"])
def test_core_check_passes(settings: Settings, name: str) -> None:
    result = health.run_checks({name: health.core_checks()[name]}, settings)[0]
    assert result.ok, result.detail


def test_command_exits_zero_and_prints_the_table() -> None:
    result = CliRunner().invoke(app, ["check", "core"])
    assert result.exit_code == 0, result.output
    assert "6 checks: 6 ok, 0 failed" in result.output


def test_every_config_topic_exists_with_its_settings(settings: Settings) -> None:
    states = list_topics(settings)
    for name, topic in settings.kafka.topics.items():
        assert states[name].partitions == topic.partitions
        assert states[name].retention_ms == topic.retention_hours * 3_600_000


def test_mlflow_detail_names_an_s3_object(settings: Settings) -> None:
    detail = health.run_checks({"mlflow": health.check_mlflow}, settings)[0].detail
    assert f"s3://{settings.s3.buckets.mlflow_artifacts}/" in detail


def test_repeated_mlflow_checks_leave_nothing_behind(settings: Settings) -> None:
    for _ in range(2):
        assert health.check_mlflow(settings).ok

    with connect(settings.postgres, database="mlflow") as connection:
        row = connection.execute(
            """
            SELECT count(*) FROM runs r
            JOIN experiments e ON e.experiment_id = r.experiment_id
            WHERE e.name = %s AND r.lifecycle_stage = 'active'
            """,
            (settings.mlflow.healthcheck_experiment,),
        ).fetchone()
    assert row == (0,)

    listing = health._s3_client(settings).list_objects_v2(
        Bucket=settings.s3.buckets.mlflow_artifacts
    )
    probes = [item["Key"] for item in listing.get("Contents", []) if "healthcheck" in item["Key"]]
    assert probes == []


@pytest.mark.parametrize("host", ["mlflow:5000", "localhost:5000", "127.0.0.1:5000"])
def test_mlflow_accepts_each_host_a_client_really_uses(settings: Settings, host: str) -> None:
    # A REST path on purpose: /health is exempt from MLflow's Host validation.
    url = f"{settings.mlflow.tracking_uri}{MLFLOW_SEARCH_PATH}"
    assert httpx.get(url, headers={"Host": host}, timeout=5).status_code == 200


def test_mlflow_rejects_an_unknown_host(settings: Settings) -> None:
    # Proves the validation is really on: otherwise the test above would prove nothing.
    url = f"{settings.mlflow.tracking_uri}{MLFLOW_SEARCH_PATH}"
    assert httpx.get(url, headers={"Host": "evil.example:5000"}, timeout=5).status_code == 403


def test_readonly_user_can_read_tables_created_later(settings: Settings) -> None:
    table = "cascade.test_future_table"
    with connect(settings.postgres) as connection:
        connection.execute(f"CREATE TABLE {table} (x int)")
    try:
        with connect(settings.postgres, readonly=True) as connection:
            assert connection.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
    finally:
        with connect(settings.postgres) as connection:
            connection.execute(f"DROP TABLE {table}")


def _with_test_topic(partitions: int, retention_hours: int) -> Settings:
    """Return settings that also ask for one throwaway topic; keyword arguments rank highest."""
    topic: dict[str, Any] = {"partitions": partitions, "retention_hours": retention_hours}
    return load_settings(kafka={"topics": {TEST_TOPIC: topic}})


@pytest.fixture
def delete_test_topic(settings: Settings) -> Iterator[None]:
    """Remove the throwaway topic afterwards, so a rerun starts from the same state."""
    yield
    # The client must stay referenced until the futures finish: a garbage-collected client cancels
    # its pending requests, which then fail with _DESTROY.
    admin = new_admin(settings)
    futures = admin.delete_topics([TEST_TOPIC], operation_timeout=10)
    for future in futures.values():
        future.result(timeout=10)


@pytest.mark.usefixtures("delete_test_topic")
def test_topic_lifecycle_on_the_real_broker() -> None:
    created = _with_test_topic(partitions=2, retention_hours=1)
    assert TopicResult(TEST_TOPIC, "created") in create_topics(created)
    assert TopicResult(TEST_TOPIC, "unchanged") in create_topics(created)

    longer = _with_test_topic(partitions=2, retention_hours=2)
    assert TopicResult(TEST_TOPIC, "retention_updated") in create_topics(longer)
    assert list_topics(longer)[TEST_TOPIC].retention_ms == 7_200_000

    wider = _with_test_topic(partitions=4, retention_hours=2)
    with pytest.raises(TopicPartitionMismatchError):
        create_topics(wider)
    assert list_topics(wider)[TEST_TOPIC].partitions == 2
