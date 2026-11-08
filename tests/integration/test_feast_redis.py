"""Feast against the real Redis: why the sim project sets ``skip_dedup`` (``make up-core`` first).

A sqlite online store, used by the unit tests, overwrites on every write. Redis does not by default:
it skips a write whose timestamp is older than the stored one, so a sim run replaying an earlier day
than the previous run would be ignored without a word. These tests use their own project names and
Redis database 15, and remove everything they write.
"""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from cascade.common.config import Settings, load_settings
from cascade.features.airport_state import AIRPORT_STATE_FIELDS, AirportState
from cascade.featurestore import store as fs

pytestmark = pytest.mark.integration

TEST_DB = 15


@pytest.fixture
def settings(tmp_path: Path) -> Iterator[Settings]:
    import redis

    settings = load_settings(
        project={"data_dir": str(tmp_path / "data")},
        feast={
            "projects": {"sim": "cascade_it_sim", "live": "cascade_it_live"},
            "redis_dbs": {"sim": TEST_DB, "live": TEST_DB},
        },
    )
    client = redis.Redis(host=settings.redis.host, port=settings.redis.port, db=TEST_DB)
    client.flushdb()
    yield settings
    client.flushdb()


def state(when: datetime, vis: float) -> AirportState:
    values = {name: float("nan") for name in AIRPORT_STATE_FIELDS} | {"vis_sm": vis}
    return AirportState("SFO", when, values, when)


def pushed_then_read(store: Any, settings: Settings) -> float:
    fs.apply(store, settings)
    later = datetime(2026, 7, 16, 9, tzinfo=UTC)
    fs.push_states(store, [state(later, 10.0)])  # the last run ended on the 16th
    fs.push_states(store, [state(later - timedelta(days=1), 0.5)])  # a new run replays the 15th
    return float(fs.read_airport_states(store, ["SFO"]).loc[0, "vis_sm"])


def test_sim_project_takes_a_new_run_that_replays_an_earlier_day(settings: Settings) -> None:
    assert pushed_then_read(fs.open_store(settings, "sim"), settings) == 0.5


def test_without_skip_dedup_redis_would_keep_the_old_run(settings: Settings) -> None:
    # The live project keeps Feast's default, which is right for wall-clock data and shows the
    # behaviour the sim project avoids.
    assert pushed_then_read(fs.open_store(settings, "live"), settings) == 10.0
