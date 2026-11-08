"""Batch/stream parity through the real Kafka, processor, scorer and Postgres (T4.2, P1).

Needs ``make up-stream`` and the backfilled sample month (``make features``). A two-hour window of
the sample month is replayed with ``--max-speed``; once every request is stored, the predictions'
feature vectors must equal the batch snapshots on every feature.
"""

import time
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest

from cascade.common.config import Settings, get_settings
from cascade.common.db import connect
from cascade.features.backfill import snapshots_path
from cascade.stream.parity import run_parity
from cascade.stream.replay_runner import run_replay

pytestmark = pytest.mark.integration

START = datetime(2026, 7, 15, 13, tzinfo=UTC)
END = datetime(2026, 7, 15, 15, tzinfo=UTC)
SETTLE_TIMEOUT_S = 120


@pytest.fixture(autouse=True)
def isolate_settings_environment() -> Iterator[None]:
    """Use the real ``.env`` and data, like the host-side tools (see test_core_stack.py)."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def stored(settings: Settings, sim_run_id: str) -> int:
    with connect(settings.postgres) as connection:
        row = connection.execute(
            "SELECT count(*) FROM cascade.predictions WHERE sim_run_id = %s", (sim_run_id,)
        ).fetchone()
    return int(row[0]) if row else 0


def test_a_max_speed_replay_through_kafka_equals_the_batch_backfill() -> None:
    settings = get_settings()
    if not snapshots_path(settings.data_path, "2026-07").is_file():
        pytest.skip("needs the backfilled sample month: make features")
    sim_run_id = run_replay(settings, START, END, speed=1.0, max_speed=True)
    previous, deadline = -1, time.monotonic() + SETTLE_TIMEOUT_S
    while time.monotonic() < deadline:
        count = stored(settings, sim_run_id)
        if count and count == previous:
            break
        previous = count
        time.sleep(5)
    report = run_parity(settings, sim_run_id)
    assert report.ok, report.as_dict()
    assert report.matched_rows > 500
