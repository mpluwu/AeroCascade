"""``cascade features stats``: the monthly statistics tables (chapter 04 section 8).

For each month M the tables use only flights scheduled in ``[M - stats_lookback_months, M)`` whose
source event was available before M: the gate departure for delay rates and percentiles, the gate
arrival for padding, and both ends of a turn for minimum turn times. That is the point-in-time rule
for statistics, and ``tests/unit/test_stats_job.py`` checks it by changing the future and seeing no
change.

Rates are smoothed towards a parent: ``(k + w * parent) / (n + w)`` with ``w = stats_prior_weight``,
and a key with fewer than ``stats_min_count`` observations takes its parent's value. The parent of a
route is its origin, and the parent of an origin is the carrier. Percentiles and medians are not
smoothed but fall back the same way. Parents are written into the same tables as wildcard keys
(``UA|SFO|*``, ``UA|*|*``, ``SFO|*``, ``*|*``), so a reader, and later Feast, can walk the chain.

Minimum turn at an airport is a low quantile of real turns, restricted to turns whose outbound left
at least ``prediction.delay_threshold_min`` late: a late aircraft is turned as fast as the station
can, so those turns show what is physically possible. It is clipped to
``rotation.min_turn_bounds_min``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.logs import get_logger
from cascade.common.timeutils import month_range, month_start
from cascade.features.stats import ALL, MonthlyStats, StatsMonth, origin_hour_key

log = get_logger(__name__)

TABLES = ("route", "origin_hour", "route_padding", "origin_min_turn")
_COLUMNS = [
    "flight_id",
    "carrier",
    "tail_number",
    "origin",
    "dest",
    "origin_tz",
    "sched_dep_utc",
    "sched_arr_utc",
    "sched_block_min",
    "act_out_utc",
    "act_in_utc",
    "dep_delay_minutes",
    "del15",
    "cancelled",
    "diverted",
]


@dataclass(frozen=True)
class StatsResult:
    """One month's tables on disk."""

    month: str
    rows: dict[str, int]
    content_hash: str


def _shift(month: str, offset: int) -> str:
    year, number = (int(part) for part in month.split("-"))
    index = year * 12 + number - 1 + offset
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def load_flights(settings: Settings, months: list[str]) -> pd.DataFrame:
    """Read the processed months that exist, with the local departure hour added."""
    from cascade.normalize.flights import processed_path

    frames = [
        pd.read_parquet(processed_path(settings.data_path, month), columns=_COLUMNS)
        for month in months
        if processed_path(settings.data_path, month).is_file()
    ]
    if not frames:
        raise FileNotFoundError(f"no processed flights for {months[0]}..{months[-1]}")
    flights = pd.concat(frames, ignore_index=True)
    hours = pd.Series(0, index=flights.index, dtype="int64")
    for zone, group in flights.groupby("origin_tz"):
        hours.loc[group.index] = group["sched_dep_utc"].dt.tz_convert(str(zone)).dt.hour
    flights["local_hour"] = hours
    flights["route_key"] = flights["carrier"] + "|" + flights["origin"] + "|" + flights["dest"]
    return flights


def turns(flights: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Return real turns between linked legs of one tail, with when they became known.

    Legs are linked by the chain rule of chapter 04 section 5 (same tail, the next leg leaves where
    the last one landed, a positive turn of at most ``rotation.max_turn_hours``). A turn is known
    once both the arrival and the next departure were available.
    """
    legs = flights.loc[flights["tail_number"].notna()].sort_values(
        ["tail_number", "sched_dep_utc", "flight_id"], kind="mergesort"
    )
    previous = legs.groupby("tail_number", sort=False).shift()
    scheduled_turn = legs["sched_dep_utc"] - previous["sched_arr_utc"]
    linked = (
        (legs["origin"] == previous["dest"])
        & (scheduled_turn > timedelta(0))
        & (scheduled_turn <= timedelta(hours=settings.rotation.max_turn_hours))
        & previous["act_in_utc"].notna()
        & legs["act_out_utc"].notna()
    )
    pairs = legs.loc[linked]
    arrived = previous.loc[linked, "act_in_utc"]
    return pd.DataFrame(
        {
            "airport": pairs["origin"],
            "sched_dep_utc": pairs["sched_dep_utc"],
            "turn_min": (pairs["act_out_utc"] - arrived).dt.total_seconds() / 60,
            "outbound_late": pairs["dep_delay_minutes"] >= settings.prediction.delay_threshold_min,
            "available_at": pd.concat([pairs["act_out_utc"], arrived], axis=1).max(axis=1),
        }
    )


def _smooth(
    k: pd.Series, n: pd.Series, parent: pd.Series, weight: float, min_count: int
) -> pd.Series:
    """``(k + w * parent) / (n + w)``, or the parent itself below ``min_count`` observations."""
    smoothed = (k + weight * parent) / (n + weight)
    return smoothed.where(n >= min_count, parent)


def month_tables(
    flights: pd.DataFrame, turn_table: pd.DataFrame, month: str, settings: Settings
) -> dict[str, pd.DataFrame]:
    """Build the four tables of month M from data scheduled and known before M."""
    features = settings.features
    weight, min_count = features.stats_prior_weight, features.stats_min_count
    end = month_start(month)
    begin = month_start(_shift(month, -features.stats_lookback_months))
    window = flights.loc[(flights["sched_dep_utc"] >= begin) & (flights["sched_dep_utc"] < end)]

    departed = window.loc[
        window["del15"].notna() & window["act_out_utc"].notna() & (window["act_out_utc"] < end)
    ].assign(late=lambda f: f["del15"].astype(bool).astype(int))
    carrier = departed.groupby("carrier").agg(k=("late", "sum"), n=("late", "size"))
    carrier_rate = carrier["k"] / carrier["n"]
    origin = departed.groupby(["carrier", "origin"]).agg(k=("late", "sum"), n=("late", "size"))
    origin_parent = origin.index.get_level_values("carrier").map(carrier_rate)
    origin["rate"] = _smooth(
        origin["k"], origin["n"], pd.Series(origin_parent, index=origin.index), weight, min_count
    )
    route = departed.groupby(["carrier", "origin", "dest"]).agg(
        k=("late", "sum"), n=("late", "size")
    )
    route_parent = [origin["rate"].get((c, o), np.nan) for c, o, _ in route.index]
    route["rate"] = _smooth(
        route["k"], route["n"], pd.Series(route_parent, index=route.index), weight, min_count
    )

    delays = departed["dep_delay_minutes"]
    carrier_p75 = delays.groupby(departed["carrier"]).quantile(0.75)
    origin_p75 = delays.groupby([departed["carrier"], departed["origin"]]).quantile(0.75)
    origin_p75 = origin_p75.where(
        origin["n"] >= min_count, origin_p75.index.get_level_values(0).map(carrier_p75)
    )
    route_p75 = delays.groupby(
        [departed["carrier"], departed["origin"], departed["dest"]]
    ).quantile(0.75)
    fallback = [origin_p75.get((c, o), np.nan) for c, o, _ in route_p75.index]
    route_p75 = route_p75.where(route["n"] >= min_count, pd.Series(fallback, index=route_p75.index))

    route_rows = [
        {
            "route_key": f"{c}|{o}|{d}",
            "n": int(route.at[(c, o, d), "n"]),
            "del15_rate_12m": float(route.at[(c, o, d), "rate"]),
            "dep_delay_p75_12m": float(route_p75[(c, o, d)]),
        }
        for c, o, d in route.index
    ]
    route_rows += [
        {
            "route_key": f"{c}|{o}|{ALL}",
            "n": int(origin.at[(c, o), "n"]),
            "del15_rate_12m": float(origin.at[(c, o), "rate"]),
            "dep_delay_p75_12m": float(origin_p75[(c, o)]),
        }
        for c, o in origin.index
    ]
    route_rows += [
        {
            "route_key": f"{c}|{ALL}|{ALL}",
            "n": int(carrier.at[c, "n"]),
            "del15_rate_12m": float(carrier_rate[c]),
            "dep_delay_p75_12m": float(carrier_p75[c]),
        }
        for c in carrier.index
    ]

    all_rate = float(departed["late"].mean()) if len(departed) else np.nan
    by_origin = departed.groupby("origin")["late"].agg(["sum", "size"])
    origin_all = _smooth(
        by_origin["sum"],
        by_origin["size"],
        pd.Series(all_rate, index=by_origin.index),
        weight,
        min_count,
    )
    by_hour = departed.groupby(["origin", "local_hour"])["late"].agg(["sum", "size"])
    hour_parent = pd.Series(
        [origin_all.get(o, np.nan) for o, _ in by_hour.index], index=by_hour.index
    )
    hour_rate = _smooth(by_hour["sum"], by_hour["size"], hour_parent, weight, min_count)
    hour_rows = [
        {
            "origin_hour_key": origin_hour_key(o, int(h)),
            "n": int(by_hour.at[(o, h), "size"]),
            "del15_rate_12m": float(hour_rate[(o, h)]),
        }
        for o, h in by_hour.index
    ]
    hour_rows += [
        {
            "origin_hour_key": f"{o}|{ALL}",
            "n": int(by_origin.at[o, "size"]),
            "del15_rate_12m": float(origin_all[o]),
        }
        for o in by_origin.index
    ]
    hour_rows.append(
        {"origin_hour_key": f"{ALL}|{ALL}", "n": len(departed), "del15_rate_12m": all_rate}
    )

    arrived = window.loc[
        window["act_in_utc"].notna() & window["act_out_utc"].notna() & (window["act_in_utc"] < end)
    ]
    padding = (
        arrived["sched_block_min"]
        - (arrived["act_in_utc"] - arrived["act_out_utc"]).dt.total_seconds() / 60
    )
    route_pad = padding.groupby(arrived["route_key"]).agg(["median", "size"])
    carrier_pad = padding.groupby(arrived["carrier"]).median()
    pad_rows = [
        {"route_key": key, "n": int(row["size"]), "padding_min": float(row["median"])}
        for key, row in route_pad.loc[route_pad["size"] >= min_count].iterrows()
    ]
    pad_rows += [
        {
            "route_key": f"{c}|{ALL}|{ALL}",
            "n": int((arrived["carrier"] == c).sum()),
            "padding_min": float(value),
        }
        for c, value in carrier_pad.items()
    ]

    rotation = settings.rotation
    low, high = rotation.min_turn_bounds_min
    known = turn_table.loc[
        (turn_table["sched_dep_utc"] >= begin)
        & (turn_table["sched_dep_utc"] < end)
        & (turn_table["available_at"] < end)
        & turn_table["outbound_late"]
    ]
    turn_stats = known.groupby("airport")["turn_min"].agg(
        n="size", q=lambda s: s.quantile(rotation.min_turn_quantile)
    )
    turn_stats = turn_stats.loc[turn_stats["n"] >= min_count]
    turn_rows = [
        {
            "airport": airport,
            "n": int(row["n"]),
            "min_turn_min": float(np.clip(row["q"], low, high)),
        }
        for airport, row in turn_stats.iterrows()
    ]
    return {
        "route": pd.DataFrame(
            route_rows, columns=["route_key", "n", "del15_rate_12m", "dep_delay_p75_12m"]
        ).sort_values("route_key", ignore_index=True),
        "origin_hour": pd.DataFrame(
            hour_rows, columns=["origin_hour_key", "n", "del15_rate_12m"]
        ).sort_values("origin_hour_key", ignore_index=True),
        "route_padding": pd.DataFrame(
            pad_rows, columns=["route_key", "n", "padding_min"]
        ).sort_values("route_key", ignore_index=True),
        "origin_min_turn": pd.DataFrame(
            turn_rows, columns=["airport", "n", "min_turn_min"]
        ).sort_values("airport", ignore_index=True),
    }


def table_path(data_path: Path, table: str, month: str) -> Path:
    """Return one stats table's file (chapter 01 section 5)."""
    return data_path / "features" / "stats" / table / f"{month}.parquet"


def build_stats(settings: Settings, start: str, end: str) -> list[StatsResult]:
    """Write the four tables for every month ``start..end``; safe to run again."""
    lookback = settings.features.stats_lookback_months
    flights = load_flights(settings, month_range(_shift(start, -lookback), _shift(end, -1)))
    turn_table = turns(flights, settings)
    results = []
    for month in month_range(start, end):
        tables = month_tables(flights, turn_table, month, settings)
        digest = hashlib.sha256()
        for name in TABLES:
            frame = tables[name]
            with atomic_write(table_path(settings.data_path, name, month)) as temp:
                frame.to_parquet(temp, compression="zstd", index=False)
            digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
        result = StatsResult(
            month, {name: len(tables[name]) for name in TABLES}, digest.hexdigest()
        )
        log.info("features.stats_ready", month=month, **result.rows)
        results.append(result)
    return results


def load_monthly_stats(settings: Settings, months: list[str]) -> MonthlyStats | None:
    """Load the tables of the months that have them; ``None`` if none does."""
    loaded: dict[str, StatsMonth] = {}
    for month in months:
        paths = {name: table_path(settings.data_path, name, month) for name in TABLES}
        if not all(path.is_file() for path in paths.values()):
            continue
        route = pd.read_parquet(paths["route"]).set_index("route_key")
        loaded[month] = StatsMonth(
            route_rate=route["del15_rate_12m"].to_dict(),
            route_p75=route["dep_delay_p75_12m"].to_dict(),
            origin_hour_rate=pd.read_parquet(paths["origin_hour"])
            .set_index("origin_hour_key")["del15_rate_12m"]
            .to_dict(),
            padding=pd.read_parquet(paths["route_padding"])
            .set_index("route_key")["padding_min"]
            .to_dict(),
            min_turn=pd.read_parquet(paths["origin_min_turn"])
            .set_index("airport")["min_turn_min"]
            .to_dict(),
            available_at=month_start(month),
        )
    if not loaded:
        return None
    return MonthlyStats(loaded, float(settings.rotation.min_turn_default_min))
