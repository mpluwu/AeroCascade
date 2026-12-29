"""Feast entities, feature views and the what-if feature service (chapter 04 section 11).

The definitions are built by a function of the data directory, because Feast stores a file
source's path in its registry: the host's ``cascade feast apply`` and a test with a temporary data
directory then register the same views over different files. ``feature_repo/definitions.py`` calls
the same function, so ``feast -f feature_store.sim.yaml apply`` there registers identical objects.

Feature names are the model's own (``route_del15_rate_12m``, ``origin_min_turn_min``) or, in
``airport_state``, the snapshot names without their ``o_``/``d_`` prefix. A reader therefore needs
no renaming table: the what-if service maps ``origin_state__vis_sm`` back to ``o_vis_sm``.

Why Feast holds these at all, when models read the vector inside each scoring request (ADR-003):
the dashboard and ``/what_if`` ask questions about an airport or a route at the current simulated
time, without a flight's snapshot. Feast answers them from Redis in milliseconds, and its views are
point-in-time joinable for offline checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from feast import Entity, FeatureService, FeatureView, Field, FileSource, PushSource, ValueType
from feast.types import Float64

from cascade.features.airport_state import AIRPORT_STATE_FIELDS

AIRPORT_STATE_VIEW = "airport_state"
AIRPORT_STATE_PUSH = "airport_state_push"
ROUTE_STATS_VIEW = "route_stats"
ORIGIN_HOUR_STATS_VIEW = "origin_hour_stats"
AIRPORT_STATS_VIEW = "airport_stats"
WHAT_IF_SERVICE = "what_if_airports"
STATS_VIEWS = (ROUTE_STATS_VIEW, ORIGIN_HOUR_STATS_VIEW, AIRPORT_STATS_VIEW)

ROUTE_STATS_FIELDS = ("route_del15_rate_12m", "route_dep_delay_p75_12m", "route_padding_min")
ORIGIN_HOUR_STATS_FIELDS = ("origin_hour_del15_rate_12m",)
AIRPORT_STATS_FIELDS = ("origin_min_turn_min",)

TIMESTAMP_FIELD = "event_timestamp"

AIRPORT = Entity(
    name="airport",
    join_keys=["airport"],
    value_type=ValueType.STRING,
    description="An airport by IATA code, e.g. SFO.",
)
ROUTE = Entity(
    name="route",
    join_keys=["route_key"],
    value_type=ValueType.STRING,
    description="carrier|origin|dest, e.g. UA|SFO|ORD; parents use * (UA|SFO|*, UA|*|*).",
)
ORIGIN_HOUR = Entity(
    name="origin_hour",
    join_keys=["origin_hour_key"],
    value_type=ValueType.STRING,
    description="origin|local hour, e.g. SFO|07; parents SFO|* and *|*.",
)


@dataclass(frozen=True)
class FeastPaths:
    """Where the batch sources of the views live, under one data directory."""

    data_path: Path

    @property
    def airport_state_dir(self) -> Path:
        """The backfill's monthly airport-state files, batch source of the push source."""
        return self.data_path / "features" / "airport_state"

    @property
    def stats_dir(self) -> Path:
        """The Feast-shaped statistics written by ``cascade feast export-stats``."""
        return self.data_path / "features" / "feast"

    def stats_file(self, view: str) -> Path:
        """One statistics view's source file."""
        return self.stats_dir / f"{view}.parquet"


def _fields(names: tuple[str, ...]) -> list[Field]:
    return [Field(name=name, dtype=Float64) for name in names]


def _file_source(name: str, path: Path) -> FileSource:
    return FileSource(name=name, path=str(path), timestamp_field=TIMESTAMP_FIELD)


def feast_objects(
    data_path: Path, *, airport_state_ttl: timedelta, stats_ttl: timedelta
) -> list[Any]:
    """Return every object to register: entities, sources, views and the what-if service."""
    paths = FeastPaths(data_path)
    push = PushSource(
        name=AIRPORT_STATE_PUSH,
        batch_source=_file_source("airport_state_batch", paths.airport_state_dir),
    )
    airport_state = FeatureView(
        name=AIRPORT_STATE_VIEW,
        entities=[AIRPORT],
        ttl=airport_state_ttl,
        schema=_fields(AIRPORT_STATE_FIELDS),
        source=push,
        online=True,
        description="Unprefixed weather and congestion of an airport (04 §4 groups C and D).",
    )
    route_stats = FeatureView(
        name=ROUTE_STATS_VIEW,
        entities=[ROUTE],
        ttl=stats_ttl,
        schema=_fields(ROUTE_STATS_FIELDS),
        source=_file_source("route_stats_source", paths.stats_file(ROUTE_STATS_VIEW)),
        online=True,
    )
    origin_hour_stats = FeatureView(
        name=ORIGIN_HOUR_STATS_VIEW,
        entities=[ORIGIN_HOUR],
        ttl=stats_ttl,
        schema=_fields(ORIGIN_HOUR_STATS_FIELDS),
        source=_file_source("origin_hour_stats_source", paths.stats_file(ORIGIN_HOUR_STATS_VIEW)),
        online=True,
    )
    airport_stats = FeatureView(
        name=AIRPORT_STATS_VIEW,
        entities=[AIRPORT],
        ttl=stats_ttl,
        schema=_fields(AIRPORT_STATS_FIELDS),
        source=_file_source("airport_stats_source", paths.stats_file(AIRPORT_STATS_VIEW)),
        online=True,
    )
    # One airport view read twice in one call, through join-key mapping: the origin's and the
    # destination's state for a what-if request with entity row {"origin": ..., "dest": ...}.
    what_if = FeatureService(
        name=WHAT_IF_SERVICE,
        features=[
            airport_state.with_name("origin_state").with_join_key_map({"airport": "origin"}),
            airport_state.with_name("dest_state").with_join_key_map({"airport": "dest"}),
            airport_stats.with_name("origin_stats").with_join_key_map({"airport": "origin"}),
        ],
        description="Origin and destination state for /what_if (chapter 06 §4).",
    )
    return [
        AIRPORT,
        ROUTE,
        ORIGIN_HOUR,
        push,
        airport_state,
        route_stats,
        origin_hour_stats,
        airport_stats,
        what_if,
    ]
