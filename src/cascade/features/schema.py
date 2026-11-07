"""Feature schema ``fs_v1``: names, kinds, groups and the hash a model is tied to (04 §4, §9).

The order here is the order of every feature vector, Parquet column set and model input. A model
records ``schema_hash`` when it is trained, and serving refuses a request built for another schema,
so a change to any name, kind or category list has to bump ``FEATURE_SCHEMA_VERSION``.

``STUB_FEATURES`` are the ones the v0 engine (T1.5) does not compute yet and always leaves NaN:
congestion arrives with T3.2, statistics with T3.1, the 3-hour weather windows and the holiday
window with T3.3. They are in the schema already, so the vector's shape never changes and a model
trained on v0 data simply learns nothing from them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

FEATURE_SCHEMA_VERSION = "fs_v1"

Kind = Literal["numeric", "categorical"]
Group = Literal["schedule", "rotation", "weather", "congestion", "stats"]


@dataclass(frozen=True)
class FeatureSpec:
    """One feature: its name, whether it is a number or a category, and its group."""

    name: str
    kind: Kind
    group: Group


def _numeric(group: Group, *names: str) -> list[FeatureSpec]:
    return [FeatureSpec(name, "numeric", group) for name in names]


_WEATHER_FIELDS = (
    "vis_sm",
    "ceiling_ft",
    "wind_kt",
    "gust_kt",
    "fltcat",
    "wx_ts",
    "wx_fog",
    "wx_snow",
    "wx_freezing",
    "wx_rain",
    "temp_c",
    "dewpt_spread_c",
    "vis_min_3h",
    "ceiling_min_3h",
    "fltcat_max_3h",
    "metar_age_min",
)

FEATURES: tuple[FeatureSpec, ...] = (
    *_numeric(
        "schedule",
        "horizon_min",
        "sched_dep_hour_local",
        "sched_dep_dow_local",
        "sched_dep_month",
        "is_holiday_window",
        "sched_block_min",
        "distance_mi",
    ),
    FeatureSpec("origin", "categorical", "schedule"),
    FeatureSpec("dest", "categorical", "schedule"),
    FeatureSpec("carrier", "categorical", "schedule"),
    *_numeric(
        "schedule",
        "origin_is_hub",
        "dest_is_hub",
        "leg_index_of_day",
        "is_first_leg",
        "sched_turn_min",
    ),
    *_numeric(
        "rotation",
        "inbound_status",
        "inbound_dep_delay_min",
        "inbound_arr_delay_min",
        "inbound_dep_overdue_min",
        "inbound_arr_overdue_min",
        "inbound_arr_delay_est_min",
        "slack_min",
        "prop_delay_est_min",
        "upstream_max_delay_min",
        "upstream_unresolved_legs",
    ),
    *_numeric("weather", *(f"o_{field}" for field in _WEATHER_FIELDS)),
    *_numeric("weather", *(f"d_{field}" for field in _WEATHER_FIELDS)),
    *_numeric(
        "congestion",
        "o_dep_delay_mean_60m",
        "o_dep_del15_share_120m",
        "o_departures_60m",
        "o_sched_deps_next_60m",
        "o_overdue_deps_now",
        "d_arr_delay_mean_60m",
        "d_overdue_arrs_now",
        "d_sched_arrs_next_60m",
    ),
    *_numeric(
        "stats",
        "route_del15_rate_12m",
        "route_dep_delay_p75_12m",
        "origin_hour_del15_rate_12m",
        "route_padding_min",
        "origin_min_turn_min",
    ),
)

FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in FEATURES)
CATEGORICAL_FEATURES: tuple[str, ...] = tuple(
    spec.name for spec in FEATURES if spec.kind == "categorical"
)

STUB_FEATURES: frozenset[str] = frozenset(
    {
        "is_holiday_window",
        *(f"{prefix}_{field}" for prefix in ("o", "d") for field in _WEATHER_FIELDS[12:15]),
        *(spec.name for spec in FEATURES if spec.group == "congestion"),
        "route_del15_rate_12m",
        "route_dep_delay_p75_12m",
        "origin_hour_del15_rate_12m",
        "route_padding_min",
    }
)

METADATA_COLUMNS: tuple[str, ...] = (
    "flight_id",
    "snapshot_time",
    "trigger",
    "sim_run_id",
    "tail_number",
    "sched_dep_utc",
    "max_source_time",
    "feature_schema_version",
)

# Columns that must never be model inputs: actual outcomes of the flight being predicted (golden
# rule 2), its labels, and the metadata above. The training dataset builder checks against these.
FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "DepTime",
        "DepDelay",
        "DepDelayMinutes",
        "DepDel15",
        "TaxiOut",
        "WheelsOff",
        "WheelsOn",
        "TaxiIn",
        "ArrTime",
        "ArrDelay",
        "ArrDelayMinutes",
        "ArrDel15",
        "Cancelled",
        "CancellationCode",
        "Diverted",
        "ActualElapsedTime",
        "AirTime",
        "CarrierDelay",
        "WeatherDelay",
        "NASDelay",
        "SecurityDelay",
        "LateAircraftDelay",
        "act_out_utc",
        "act_off_utc",
        "act_on_utc",
        "act_in_utc",
        "dep_delay_min",
        "dep_delay_minutes",
        "del15",
        "arr_delay_min",
        "cancelled",
        "cancellation_code",
        "diverted",
        "time_inconsistent",
        *METADATA_COLUMNS,
    }
)


def is_forbidden(column: str) -> bool:
    """Whether a column may never be a feature: listed above, a label, a cause or ``Div*``."""
    return (
        column in FORBIDDEN_FEATURE_COLUMNS
        or column.startswith(("y_", "Div", "cause_"))
        or column.startswith("ArrDelay")
    )


def schema_hash(categories: Mapping[str, Sequence[str]] | None = None) -> str:
    """Return the sha256 of the ordered names, kinds and category lists.

    Category lists are fixed from the training data and saved with the model, so they are part of
    what a request must match. Without them the hash covers the schema alone.
    """
    document = {
        "version": FEATURE_SCHEMA_VERSION,
        "features": [[spec.name, spec.kind] for spec in FEATURES],
        "categories": {name: list(values) for name, values in sorted((categories or {}).items())},
    }
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
