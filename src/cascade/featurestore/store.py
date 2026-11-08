"""Open, apply, materialize, push and read the Feast projects (chapter 04 section 11).

**One configuration.** ``repo_config`` builds Feast's ``RepoConfig`` from ``Settings``, so a
container and the host differ only in ``CASCADE__REDIS__HOST``, like every other connection.
``feature_repo/feature_store.{sim,live}.yaml`` describe the same thing for the Feast CLI, and
``tests/unit/test_featurestore.py`` checks that the two agree.

**Two projects.** ``cascade_sim`` (Redis db 0) holds the state of the replayed past;
``cascade_live`` (db 1, P1) the live weather. The registry is a file under
``data/feast/{mode}/``, mounted read-only into the containers that read it.

**Writes in replay order.** Feast's Redis store normally skips a write whose timestamp is older than
the stored one. A new sim run that replays an earlier day than the last run would then be ignored
without a word, so the sim project sets ``skip_dedup``: the last write wins, and the processor
writes in simulated-time order.

**Statistics.** The monthly tables of ``cascade features stats`` become one Feast source per view,
each row stamped with the start of its month, the moment those numbers were knowable.
``materialize`` with an explicit ``as_of`` then loads the month containing that instant, which is
what a historical sim needs; ``materialize-incremental`` would use wall-clock time and load the
latest month instead (the "to verify" row in project notes).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.logs import get_logger
from cascade.common.timeutils import ensure_utc, month_start
from cascade.features.airport_state import AIRPORT_STATE_FIELDS, AirportState
from cascade.features.stats import (
    MonthlyStats,
    StatsMonth,
    origin_hour_parents,
    route_parents,
)
from cascade.featurestore.definitions import (
    AIRPORT_STATE_PUSH,
    AIRPORT_STATE_VIEW,
    AIRPORT_STATS_VIEW,
    ORIGIN_HOUR_STATS_VIEW,
    ROUTE_STATS_FIELDS,
    ROUTE_STATS_VIEW,
    STATS_VIEWS,
    TIMESTAMP_FIELD,
    FeastPaths,
    feast_objects,
)

if TYPE_CHECKING:
    from feast import FeatureStore
    from feast.repo_config import RepoConfig

log = get_logger(__name__)

Mode = Literal["sim", "live"]
ENTITY_KEY_SERIALIZATION_VERSION = 3
REGISTRY_CACHE_TTL_S = 60


def repo_path(settings: Settings) -> Path:
    """The Feast repository folder, ``feature_repo/``."""
    return (settings.project_root / settings.feast.repo_dir).resolve()


def registry_path(settings: Settings, mode: Mode) -> Path:
    """The project's registry file, under the data directory."""
    return settings.data_path / "feast" / mode / "registry.db"


def redis_online_store(settings: Settings, mode: Mode) -> dict[str, Any]:
    """The Redis online store of a project, from the ``redis`` and ``feast`` sections."""
    return {
        "type": "redis",
        "connection_string": (
            f"{settings.redis.host}:{settings.redis.port},db={settings.feast.redis_dbs[mode]}"
        ),
        "skip_dedup": mode == "sim",
    }


def repo_config(
    settings: Settings, mode: Mode = "sim", *, online_store: dict[str, Any] | None = None
) -> RepoConfig:
    """Return Feast's configuration for one project; ``online_store`` replaces Redis in tests."""
    from feast.repo_config import RegistryConfig, RepoConfig

    return RepoConfig(
        project=settings.feast.projects[mode],
        provider="local",
        registry=RegistryConfig(
            path=str(registry_path(settings, mode)), cache_ttl_seconds=REGISTRY_CACHE_TTL_S
        ),
        online_store=online_store or redis_online_store(settings, mode),
        offline_store={"type": "file"},
        entity_key_serialization_version=ENTITY_KEY_SERIALIZATION_VERSION,
        repo_path=repo_path(settings),
    )


def open_store(
    settings: Settings, mode: Mode = "sim", *, online_store: dict[str, Any] | None = None
) -> FeatureStore:
    """Open a project's feature store; nothing is contacted until the first call that needs it."""
    from feast import FeatureStore

    config = repo_config(settings, mode, online_store=online_store)
    return FeatureStore(repo_path=str(repo_path(settings)), config=config)


def objects(settings: Settings) -> list[Any]:
    """The project's Feast objects over this settings' data directory."""
    return feast_objects(
        settings.data_path,
        airport_state_ttl=timedelta(hours=settings.feast.airport_state_ttl_hours),
        stats_ttl=timedelta(days=settings.feast.stats_ttl_days),
    )


def apply(store: FeatureStore, settings: Settings) -> list[str]:
    """Register every entity, view and service; safe to run again. Returns the names."""
    registry = Path(store.config.registry.path)
    registry.parent.mkdir(parents=True, exist_ok=True)
    items = objects(settings)
    store.apply(items)
    names = [str(item.name) for item in items]
    log.info("feast.applied", project=store.project, objects=len(names))
    return names


# --- Statistics ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ExportResult:
    """Rows written per statistics view, and the months they cover."""

    rows: dict[str, int]
    months: list[str]


def _stats_months(settings: Settings) -> list[str]:
    folder = settings.data_path / "features" / "stats" / "origin_min_turn"
    return sorted(path.stem for path in folder.glob("*.parquet"))


def export_stats(settings: Settings) -> ExportResult:
    """Write the Feast sources of the three statistics views from every monthly table.

    Each row's ``event_timestamp`` is its month's start, the ``available_at`` the engine also uses,
    so a point-in-time read at T returns the month containing T, like ``MonthlyStats``.
    """
    from cascade.features.stats_job import table_path

    months = _stats_months(settings)
    if not months:
        raise FileNotFoundError("no statistics tables: run `cascade features stats` first")
    route, hour, airport = [], [], []
    for month in months:
        stamp = month_start(month)

        def read(table: str, month: str = month) -> pd.DataFrame:
            return pd.read_parquet(table_path(settings.data_path, table, month))

        rates = read("route").drop(columns="n")
        padding = read("route_padding").drop(columns="n")
        merged = rates.merge(padding, on="route_key", how="outer")
        merged = merged.rename(
            columns={
                "del15_rate_12m": "route_del15_rate_12m",
                "dep_delay_p75_12m": "route_dep_delay_p75_12m",
                "padding_min": "route_padding_min",
            }
        )
        route.append(merged.assign(**{TIMESTAMP_FIELD: stamp}))
        hours = read("origin_hour").drop(columns="n")
        hour.append(
            hours.rename(columns={"del15_rate_12m": "origin_hour_del15_rate_12m"}).assign(
                **{TIMESTAMP_FIELD: stamp}
            )
        )
        turns = read("origin_min_turn").drop(columns="n")
        airport.append(
            turns.rename(columns={"min_turn_min": "origin_min_turn_min"}).assign(
                **{TIMESTAMP_FIELD: stamp}
            )
        )
    paths = FeastPaths(settings.data_path)
    frames = {
        ROUTE_STATS_VIEW: (pd.concat(route, ignore_index=True), "route_key"),
        ORIGIN_HOUR_STATS_VIEW: (pd.concat(hour, ignore_index=True), "origin_hour_key"),
        AIRPORT_STATS_VIEW: (pd.concat(airport, ignore_index=True), "airport"),
    }
    rows = {}
    for view, (frame, key) in frames.items():
        frame[TIMESTAMP_FIELD] = pd.to_datetime(frame[TIMESTAMP_FIELD], utc=True)
        frame = frame.sort_values([TIMESTAMP_FIELD, key], ignore_index=True)
        with atomic_write(paths.stats_file(view)) as temp:
            frame.to_parquet(temp, compression="zstd", index=False)
        rows[view] = len(frame)
    log.info("feast.stats_exported", months=len(months), **rows)
    return ExportResult(rows, months)


def materialize(
    store: FeatureStore, settings: Settings, as_of: datetime, *, airport_state: bool = True
) -> list[str]:
    """Load the online store with the values in effect at ``as_of``; returns the views loaded.

    Explicit dates, never wall-clock time: each view takes its rows in ``[as_of - ttl, as_of]``,
    both ends included, and keeps the newest per key. ``airport_state`` is loaded too when the
    backfill has written states, so the dashboard works for a past instant with no replay running;
    a replay skips it, because its processor pushes fresh states anyway.
    """
    as_of = ensure_utc(as_of)
    paths = FeastPaths(settings.data_path)
    stats_ttl = timedelta(days=settings.feast.stats_ttl_days)
    views: list[str] = []
    missing = [view for view in STATS_VIEWS if not paths.stats_file(view).is_file()]
    if missing:
        raise FileNotFoundError(f"no Feast sources for {missing}: run `cascade feast export-stats`")
    store.materialize(start_date=as_of - stats_ttl, end_date=as_of, feature_views=list(STATS_VIEWS))
    views.extend(STATS_VIEWS)
    if airport_state and any(paths.airport_state_dir.glob("*.parquet")):
        state_ttl = timedelta(hours=settings.feast.airport_state_ttl_hours)
        store.materialize(
            start_date=as_of - state_ttl, end_date=as_of, feature_views=[AIRPORT_STATE_VIEW]
        )
        views.append(AIRPORT_STATE_VIEW)
    log.info("feast.materialized", project=store.project, as_of=as_of.isoformat(), views=views)
    return views


# --- Airport state -------------------------------------------------------------------------------


def state_frame(states: Sequence[AirportState]) -> pd.DataFrame:
    """Return states as the rows Feast's push source takes (NaN stays NaN: a missing value)."""
    return pd.DataFrame(
        {
            "airport": [state.airport for state in states],
            TIMESTAMP_FIELD: pd.to_datetime([state.as_of for state in states], utc=True),
            **{
                name: [float(state.values[name]) for state in states]
                for name in AIRPORT_STATE_FIELDS
            },
        }
    )


def push_states(store: FeatureStore, states: Sequence[AirportState]) -> int:
    """Write airport states to the online store in one batch; returns the rows pushed."""
    if not states:
        return 0
    from feast.data_source import PushMode

    store.push(AIRPORT_STATE_PUSH, state_frame(states), to=PushMode.ONLINE)
    return len(states)


def _clean(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return None if number != number else number


def read_airport_states(store: FeatureStore, airports: Sequence[str]) -> pd.DataFrame:
    """Return the latest pushed state of each airport, one row each, with its timestamp."""
    if not airports:
        return pd.DataFrame(columns=["airport", TIMESTAMP_FIELD, *AIRPORT_STATE_FIELDS])
    response = store.get_online_features(
        features=[f"{AIRPORT_STATE_VIEW}:{name}" for name in AIRPORT_STATE_FIELDS],
        entity_rows=[{"airport": code} for code in airports],
    ).to_dict(include_event_timestamps=True)
    frame = pd.DataFrame({"airport": list(airports)})
    for name in AIRPORT_STATE_FIELDS:
        frame[name] = [_clean(value) for value in response[name]]
    # Every field of a row is pushed together, so the first field's time is the row's time. Feast
    # returns epoch seconds, and 0 for a key it has never seen.
    from feast.online_response import TIMESTAMP_POSTFIX

    seconds = response[f"{AIRPORT_STATE_FIELDS[0]}{TIMESTAMP_POSTFIX}"]
    frame[TIMESTAMP_FIELD] = pd.to_datetime(
        [value if value else None for value in seconds], unit="s", utc=True
    )
    return frame


def read_stats(
    store: FeatureStore,
    settings: Settings,
    *,
    route_key: str,
    origin: str,
    local_hour: int,
    as_of: datetime,
) -> MonthlyStats:
    """Return the statistics for one route and origin hour, read online, as a ``StatsProvider``.

    The parent chain (route, origin, carrier; hour, origin, all) is not walked here: every key of
    the chain is fetched, then ``MonthlyStats`` walks it exactly as it does for the engine, so the
    what-if path cannot disagree with a snapshot about which parent applies (golden rule 4).
    """
    routes = route_parents(route_key)
    hours = origin_hour_parents(origin, local_hour)
    route_rows = store.get_online_features(
        features=[f"{ROUTE_STATS_VIEW}:{name}" for name in ROUTE_STATS_FIELDS],
        entity_rows=[{"route_key": key} for key in routes],
    ).to_dict()
    hour_rows = store.get_online_features(
        features=[f"{ORIGIN_HOUR_STATS_VIEW}:origin_hour_del15_rate_12m"],
        entity_rows=[{"origin_hour_key": key} for key in hours],
    ).to_dict()
    turn_rows = store.get_online_features(
        features=[f"{AIRPORT_STATS_VIEW}:origin_min_turn_min"],
        entity_rows=[{"airport": origin}],
    ).to_dict()

    def table(keys: Sequence[str], values: Sequence[Any]) -> dict[str, float]:
        return {
            key: number
            for key, value in zip(keys, values, strict=True)
            if (number := _clean(value)) is not None
        }

    month = StatsMonth(
        route_rate=table(routes, route_rows["route_del15_rate_12m"]),
        route_p75=table(routes, route_rows["route_dep_delay_p75_12m"]),
        origin_hour_rate=table(hours, hour_rows["origin_hour_del15_rate_12m"]),
        padding=table(routes, route_rows["route_padding_min"]),
        min_turn=table([origin], turn_rows["origin_min_turn_min"]),
        available_at=month_start(ensure_utc(as_of).strftime("%Y-%m")),
    )
    return MonthlyStats(
        {ensure_utc(as_of).strftime("%Y-%m"): month},
        float(settings.rotation.min_turn_default_min),
    )
