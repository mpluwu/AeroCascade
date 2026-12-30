"""The dashboard against the real stack: every query on the real schema, every page rendered.

Needs ``make up-stream`` and at least one sim run with predictions. The unit tests fake the
queries, so the SQL itself (joins, JSONB casts, the read-only role's grants) is only checked here.
"""

import time
from collections.abc import Iterator

import pytest
from streamlit.testing.v1 import AppTest

from cascade.common.config import get_settings
from cascade.common.db import connect
from cascade.dashboard import queries

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def isolate_settings_environment() -> Iterator[None]:
    """Use the real ``.env`` and data, like the host-side tools (see test_core_stack.py)."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_every_query_runs_as_the_read_only_role() -> None:
    settings = get_settings()
    with connect(settings.postgres, readonly=True) as connection:
        run = queries.latest_run(connection)
        if run is None:
            pytest.skip("no sim run yet: make replay START=...")
        started = time.perf_counter()
        table = queries.at_risk(connection, run, 1.0, 0.5)
        seconds = time.perf_counter() - started
        departures = queries.departures_by_airport(connection, run, 2)
        history = queries.score_history(connection, run, list(table["flight_id"][:20]))
        tails = queries.tails_in_window(connection, run)
        legs = queries.tail_legs(connection, run, tails[0]) if tails else None
        counts = queries.health_counts(connection, run, settings.features.metar_max_age_min)
        queries.monitoring_metrics(connection, run)
        queries.latest_drift(connection, run)
        alerts = queries.open_alerts(connection, run)
        day = queries.last_day(connection, run)
        settled = queries.outcomes(connection, run, settings.prediction.primary_horizon_min)
    assert set(table.columns) >= {"risk", "features", "feature_schema_version"}
    assert seconds < 1.0  # the page asks every 5 s; a fresh run once took 2 to 3
    assert (departures["departures"] > 0).all()
    assert history.empty or (history["snapshot_time"] <= run.sim_now).all()
    assert legs is None or (legs["snapshot_time"].dropna() <= run.sim_now).all()
    assert counts["predictions_last_hour"] >= 0
    assert day["from_the_future"] == 0  # the point-in-time rule, on the stored rows
    assert settled["p_del15"].between(0, 1).all()
    # Only this run's alerts and the service alerts, which belong to no run.
    assert set(alerts["sim_run_id"].dropna()) <= {run.sim_run_id}


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("views", "page_network"),
        ("views", "page_at_risk"),
        ("views", "page_rotation"),
        ("views", "page_health"),
        ("views", "page_what_if"),
        ("lifecycle", "page_lifecycle"),
    ],
)
def test_every_page_renders_on_live_data(module: str, name: str) -> None:
    script = f"from cascade.dashboard import {module}\n{module}.{name}()\n"
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
