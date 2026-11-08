"""Feast repository (04 §11): config parity, historical materialization, push and reads.

Every test uses Feast's sqlite online store in a temporary folder, so none needs Redis; the Redis
behaviour that matters (``skip_dedup``) is checked by an integration test.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from cascade.common.config import Settings, load_settings
from cascade.common.timeutils import month_start
from cascade.features.airport_state import AIRPORT_STATE_FIELDS, AirportState
from cascade.features.stats_job import load_monthly_stats, table_path
from cascade.featurestore import store as fs
from cascade.featurestore.definitions import (
    AIRPORT_STATE_VIEW,
    STATS_VIEWS,
    WHAT_IF_SERVICE,
    FeastPaths,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def sqlite(tmp_path: Path) -> dict[str, Any]:
    return {"type": "sqlite", "path": str(tmp_path / "online.db")}


def write_stats(settings: Settings, month: str, scale: float) -> None:
    """One month of the four stats tables, values scaled per month so months are told apart."""
    tables = {
        "route": pd.DataFrame(
            {
                "route_key": ["UA|*|*", "UA|SFO|*", "UA|SFO|ORD"],
                "n": [1000, 300, 100],
                "del15_rate_12m": [0.20 * scale, 0.25 * scale, 0.30 * scale],
                "dep_delay_p75_12m": [7.0 * scale, 9.0 * scale, 11.0 * scale],
            }
        ),
        "origin_hour": pd.DataFrame(
            {
                "origin_hour_key": ["*|*", "SFO|*", "SFO|07"],
                "n": [1000, 300, 40],
                "del15_rate_12m": [0.20 * scale, 0.25 * scale, 0.10 * scale],
            }
        ),
        "route_padding": pd.DataFrame(
            {"route_key": ["UA|*|*", "UA|SFO|ORD"], "n": [1000, 100], "padding_min": [7.0, 12.0]}
        ),
        "origin_min_turn": pd.DataFrame(
            {"airport": ["SFO", "ORD"], "n": [100, 100], "min_turn_min": [45.0 * scale, 50.0]}
        ),
    }
    for name, frame in tables.items():
        path = table_path(settings.data_path, name, month)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)


@pytest.fixture
def settings() -> Settings:
    settings = load_settings()
    write_stats(settings, "2026-06", 1.0)
    write_stats(settings, "2026-07", 2.0)
    return settings


@pytest.fixture
def store(settings: Settings, tmp_path: Path) -> Any:
    feature_store = fs.open_store(settings, online_store=sqlite(tmp_path))
    fs.apply(feature_store, settings)
    return feature_store


# --- Configuration -------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["sim", "live"])
def test_cli_yaml_matches_the_configuration_the_code_builds(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from feast.repo_config import load_repo_config

    monkeypatch.delenv("CASCADE__PROJECT__DATA_DIR")  # the yaml points at the real data folder
    settings = load_settings()
    repo = REPO_ROOT / "feature_repo"
    from_yaml = load_repo_config(repo, repo / f"feature_store.{mode}.yaml")
    from_code = fs.repo_config(settings, mode)  # type: ignore[arg-type]
    assert from_yaml.project == from_code.project == settings.feast.projects[mode]  # type: ignore[index]
    assert (repo / from_yaml.registry.path).resolve() == Path(from_code.registry.path)
    assert from_yaml.registry.cache_ttl_seconds == from_code.registry.cache_ttl_seconds
    assert from_yaml.online_store.type == from_code.online_store.type == "redis"
    assert from_yaml.online_store.connection_string == from_code.online_store.connection_string
    assert from_yaml.online_store.skip_dedup == from_code.online_store.skip_dedup == (mode == "sim")
    assert from_yaml.offline_store.type == from_code.offline_store.type == "file"
    assert from_yaml.entity_key_serialization_version == fs.ENTITY_KEY_SERIALIZATION_VERSION
    assert from_yaml.provider == from_code.provider == "local"


def test_redis_host_comes_from_the_settings() -> None:
    settings = load_settings(redis={"host": "redis", "port": 6380})
    assert fs.redis_online_store(settings, "sim")["connection_string"] == "redis:6380,db=0"
    assert fs.redis_online_store(settings, "live")["connection_string"] == "redis:6380,db=1"


def test_the_cli_definitions_file_registers_the_package_objects() -> None:
    import runpy

    names = runpy.run_path(str(REPO_ROOT / "feature_repo" / "definitions.py"))
    expected = {str(item.name) for item in fs.objects(load_settings())}
    assert expected <= set(names)


def test_apply_registers_entities_views_and_the_what_if_service(store: Any) -> None:
    views = {view.name for view in store.list_feature_views()}
    assert views == {AIRPORT_STATE_VIEW, *STATS_VIEWS}
    assert {e.name for e in store.list_entities()} == {"airport", "route", "origin_hour"}
    assert store.get_feature_service(WHAT_IF_SERVICE).name == WHAT_IF_SERVICE
    state = store.get_feature_view(AIRPORT_STATE_VIEW)
    assert [field.name for field in state.features] == list(AIRPORT_STATE_FIELDS)
    assert state.ttl == timedelta(hours=3)
    assert store.get_feature_view("route_stats").ttl == timedelta(days=62)


# --- Statistics ----------------------------------------------------------------------------------


def test_export_stamps_each_row_with_its_month(settings: Settings) -> None:
    result = fs.export_stats(settings)
    assert result.months == ["2026-06", "2026-07"]
    route = pd.read_parquet(FeastPaths(settings.data_path).stats_file("route_stats"))
    assert set(route["event_timestamp"]) == {month_start("2026-06"), month_start("2026-07")}
    july = route[route["event_timestamp"] == month_start("2026-07")].set_index("route_key")
    assert july.loc["UA|SFO|ORD", "route_del15_rate_12m"] == pytest.approx(0.60)
    assert july.loc["UA|SFO|ORD", "route_padding_min"] == 12.0
    assert pd.isna(july.loc["UA|SFO|*", "route_padding_min"])  # padding has no origin parent


def test_export_without_stats_says_what_to_run() -> None:
    with pytest.raises(FileNotFoundError, match="features stats"):
        fs.export_stats(load_settings())


@pytest.mark.parametrize(
    ("as_of", "month", "scale"),
    [
        (datetime(2026, 6, 20, tzinfo=UTC), "2026-06", 1.0),
        (datetime(2026, 7, 1, tzinfo=UTC), "2026-07", 2.0),  # the month start itself is included
        (datetime(2026, 7, 31, 23, 59, tzinfo=UTC), "2026-07", 2.0),
    ],
)
def test_materialize_loads_the_month_containing_a_historical_instant(
    settings: Settings, store: Any, as_of: datetime, month: str, scale: float
) -> None:
    fs.export_stats(settings)
    fs.materialize(store, settings, as_of)
    stats = fs.read_stats(
        store, settings, route_key="UA|SFO|ORD", origin="SFO", local_hour=7, as_of=as_of
    )
    assert stats.features("UA|SFO|ORD", "SFO", 7, as_of)["route_del15_rate_12m"] == pytest.approx(
        0.30 * scale
    )


@pytest.mark.parametrize(
    ("route_key", "origin", "hour"),
    [
        ("UA|SFO|ORD", "SFO", 7),  # every key present
        ("UA|SFO|DEN", "SFO", 9),  # route and hour fall back to the origin level
        ("UA|XYZ|ORD", "XYZ", 7),  # unknown origin: carrier level, all origins, default turn
    ],
)
def test_online_statistics_equal_the_engine_statistics(
    settings: Settings, store: Any, route_key: str, origin: str, hour: int
) -> None:
    """The what-if path walks the same parent chain as a snapshot (golden rule 4)."""
    as_of = datetime(2026, 7, 15, 12, tzinfo=UTC)
    fs.export_stats(settings)
    fs.materialize(store, settings, as_of)
    online = fs.read_stats(
        store, settings, route_key=route_key, origin=origin, local_hour=hour, as_of=as_of
    )
    engine = load_monthly_stats(settings, ["2026-07"])
    assert engine is not None
    assert online.features(route_key, origin, hour, as_of) == pytest.approx(
        engine.features(route_key, origin, hour, as_of), nan_ok=True
    )
    assert online.min_turn_min(origin, as_of) == engine.min_turn_min(origin, as_of)
    assert online.padding_min(route_key, as_of) == engine.padding_min(route_key, as_of)


def test_materialize_needs_the_exported_sources(settings: Settings, store: Any) -> None:
    with pytest.raises(FileNotFoundError, match="export-stats"):
        fs.materialize(store, settings, datetime(2026, 7, 15, tzinfo=UTC))


# --- Airport state -------------------------------------------------------------------------------


def state(airport: str, when: datetime, vis: float) -> AirportState:
    values = {name: float("nan") for name in AIRPORT_STATE_FIELDS}
    values |= {"vis_sm": vis, "fltcat": 3.0 if vis < 1 else 0.0, "overdue_deps_now": 4.0}
    return AirportState(airport, when, values, when)


def test_pushed_states_are_read_back_with_their_time(store: Any) -> None:
    when = datetime(2026, 7, 15, 14, 15, tzinfo=UTC)
    assert fs.push_states(store, [state("SFO", when, 0.5), state("ORD", when, 10.0)]) == 2
    frame = fs.read_airport_states(store, ["SFO", "ORD", "XYZ"]).set_index("airport")
    assert frame.loc["SFO", "vis_sm"] == 0.5
    assert frame.loc["SFO", "overdue_deps_now"] == 4.0
    assert pd.isna(frame.loc["SFO", "wind_kt"])  # NaN stays missing, never 0
    assert frame.loc["ORD", "fltcat"] == 0.0
    assert pd.isna(frame.loc["XYZ", "vis_sm"])
    assert frame.loc["SFO", "event_timestamp"] == pd.Timestamp(when)


def test_the_what_if_service_reads_origin_and_destination_in_one_call(store: Any) -> None:
    when = datetime(2026, 7, 15, 14, 15, tzinfo=UTC)
    fs.push_states(store, [state("SFO", when, 0.5), state("ORD", when, 10.0)])
    response = store.get_online_features(
        features=store.get_feature_service(WHAT_IF_SERVICE),
        entity_rows=[{"origin": "SFO", "dest": "ORD"}],
        full_feature_names=True,
    ).to_dict()
    assert response["origin_state__vis_sm"] == [0.5]
    assert response["dest_state__vis_sm"] == [10.0]


def test_backfilled_states_materialize_for_a_past_instant(settings: Settings, store: Any) -> None:
    from cascade.features.backfill import airport_state_path

    when = datetime(2026, 7, 15, 14, 15, tzinfo=UTC)
    frame = fs.state_frame(
        [state("SFO", when - timedelta(minutes=15), 9.0), state("SFO", when, 1.5)]
    )
    frame["max_source_time"] = frame["event_timestamp"]
    path = airport_state_path(settings.data_path, "2026-07")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    fs.export_stats(settings)
    assert fs.materialize(store, settings, when) == [*STATS_VIEWS, AIRPORT_STATE_VIEW]
    assert fs.read_airport_states(store, ["SFO"]).loc[0, "vis_sm"] == 1.5


def test_importing_feast_leaves_prometheus_metrics_in_memory() -> None:
    """Feast 0.67 sets the multiprocess variables on import; the package guard undoes that.

    A fresh interpreter, because in this one ``prometheus_client`` is long imported already.
    """
    import subprocess
    import sys

    code = (
        "import os, cascade.featurestore, prometheus_client.values as v; "
        "print(v.ValueClass is v.MutexValue, 'PROMETHEUS_MULTIPROC_DIR' in os.environ, "
        "'PROMETHEUS_MULTIPROCESS_DIR' in os.environ)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
    )
    assert result.stdout.split() == ["True", "False", "False"]
