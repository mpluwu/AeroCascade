"""The monitor job on the real stack and a finished replay (T5.2).

Needs ``make up-stream`` and a finished replay that covers one operating day and the labels after
it, for example::

    uv run cascade replay run --start 2026-07-15T08:00Z --end 2026-07-16T14:00Z --speed 600

The test reruns the job on that run with ``--force`` and checks what landed in Postgres and MinIO.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import timedelta

import pytest

from cascade.common.config import Settings, get_settings
from cascade.common.db import connect
from cascade.monitoring import catalog
from cascade.monitoring.runtime import production_job

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def isolate_settings_environment() -> Iterator[None]:
    """Use the real ``.env`` (credentials), like ``tests/integration/test_core_stack.py``."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def full_day_run(settings: Settings) -> str:
    """The newest finished run that replays a whole operating day plus its label time."""
    config = settings.monitoring
    with connect(settings.postgres) as connection:
        rows = connection.execute(
            """SELECT sim_run_id, sim_start, sim_end FROM cascade.sim_runs
                WHERE status = 'finished' ORDER BY created_at DESC"""
        ).fetchall()
    for sim_run_id, start, end in rows:
        day = start.replace(minute=0, second=0, microsecond=0)
        while day.hour != config.window_offset_hours or day < start:
            day += timedelta(hours=1)
        need = day + timedelta(hours=config.report_window_hours, minutes=240)
        if end is not None and end >= need:
            return str(sim_run_id)
    pytest.skip("no finished replay covers an operating day and its labels")


def test_a_forced_pass_writes_every_family_for_the_day() -> None:
    settings = get_settings()
    sim_run_id = full_day_run(settings)
    [summary] = production_job(settings).run([sim_run_id], force=True)
    assert summary.errors == []
    assert summary.drift_windows and summary.performance_windows
    assert len(summary.quality_windows) >= 4
    with connect(settings.postgres) as connection:
        metrics = {
            (row[0], row[1])
            for row in connection.execute(
                """SELECT DISTINCT metric, model_alias FROM cascade.monitoring_metrics
                    WHERE sim_run_id = %s""",
                (sim_run_id,),
            ).fetchall()
        }
        drift = connection.execute(
            """SELECT share_drifted, drifted_features, report_uri FROM cascade.drift_reports
                WHERE sim_run_id = %s ORDER BY window_start LIMIT 1""",
            (sim_run_id,),
        ).fetchone()
    for name in (catalog.PR_AUC, catalog.PR_AUC_EXPECTED, catalog.BRIER, catalog.ECE):
        assert (name, "champion") in metrics, name
    for name in (catalog.STALE_METAR_SHARE, catalog.MISSING_RATE, catalog.N_PREDICTIONS):
        assert (name, None) in metrics, name
    assert drift is not None
    share, features, uri = drift
    assert 0.0 <= share <= 1.0
    assert set(features) == set(settings.monitoring.drift_features)
    assert uri.startswith(f"s3://{settings.s3.buckets.reports}/drift/{sim_run_id}/")


def test_the_report_is_in_minio() -> None:
    import boto3

    settings = get_settings()
    sim_run_id = full_day_run(settings)
    s3 = settings.s3
    assert s3.access_key_id is not None and s3.secret_access_key is not None
    client = boto3.client(
        "s3",
        endpoint_url=s3.endpoint_url,
        region_name=s3.region,
        aws_access_key_id=s3.access_key_id.get_secret_value(),
        aws_secret_access_key=s3.secret_access_key.get_secret_value(),
    )
    listed = client.list_objects_v2(Bucket=s3.buckets.reports, Prefix=f"drift/{sim_run_id}/")
    assert listed.get("KeyCount", 0) >= 1
    head = client.head_object(Bucket=s3.buckets.reports, Key=listed["Contents"][0]["Key"])
    assert head["ContentType"] == "text/html"
    assert head["ContentLength"] > 100_000
