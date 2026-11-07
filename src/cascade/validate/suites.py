"""The validation suites ``bts_processed`` and ``metar_processed`` (chapter 02 sections 3 and 5).

Each rule has one of three levels, and the level decides what a failure does:

* ``quarantine``: the failing rows leave the processed table and go to ``data/quarantine/`` with the
  rule's name as the reason. Everything else in the partition is still usable;
* ``critical``: the partition is not written and the command exits non-zero. These rules check the
  structure every later step relies on (unique ids, the timestamps the event log needs), so going
  on would only spread the damage;
* ``warn``: reported in the summary and the log, nothing is removed.

The rules are Great Expectations expectations, built here and nowhere else; the runner turns GX's
``unexpected_index_list`` into the quarantined rows, so one definition decides both the report and
what is removed. Checks the spec states as "A equals f(B)" become a derived boolean column in the
validation view, checked with an ordinary expectation, because GX has no expectation for them.

Where the spec leaves the level open, it is chosen here: METAR range rules
quarantine rather than stop, since one bad sensor value says nothing about the rest of a
station-year.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from cascade.common.config import Settings

Level = Literal["quarantine", "critical", "warn"]

FLIGHTS_SUITE = "bts_processed"
METAR_SUITE = "metar_processed"
METAR_STATION_MONTH_SUITE = "metar_station_month"


@dataclass(frozen=True)
class Rule:
    """One expectation and what its failure means."""

    name: str
    level: Level
    build: Callable[[Any], Any]  # receives the ``great_expectations.expectations`` module
    description: str


def _not_cancelled() -> Any:
    """GX row condition "not cancelled" as a Condition object; string conditions are deprecated."""
    from great_expectations.expectations.row_conditions import Column

    return Column("cancelled") == False  # noqa: E712 - builds a GX condition, not a comparison


def _not_null_rule(column: str) -> Rule:
    """A critical not-null rule; a function, so each rule keeps its own column."""
    return Rule(
        f"{column}_not_null",
        "critical",
        lambda e: e.ExpectColumnValuesToNotBeNull(column=column),
        f"{column} not null",
    )


def flights_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns the flight rules check; the processed columns are unchanged."""
    minutes = frame["dep_delay_minutes"]
    del15 = frame["del15"]
    known = minutes.notna() & del15.notna()
    expected = (minutes >= 15).where(known)
    consistent = (~known) | (del15.astype("boolean") == expected.astype("boolean"))
    return frame.assign(del15_consistent=consistent.fillna(True).astype(bool))


def flight_rules(settings: Settings, row_count_bounds: tuple[int, int] | None) -> list[Rule]:
    """Return the ``bts_processed`` rules; the row-count rule needs bounds from earlier months."""
    limits = settings.validation
    low_block, high_block = limits.sched_block_min_range
    required = ("sched_dep_utc", "sched_arr_utc", "origin", "dest", "origin_tz", "dest_tz")
    rules = [
        Rule(
            "sched_block_min_in_range",
            "quarantine",
            lambda e: e.ExpectColumnValuesToBeBetween(
                column="sched_block_min", min_value=low_block, max_value=high_block
            ),
            f"sched_block_min between {low_block:g} and {high_block:g}",
        ),
        Rule(
            "flight_id_unique",
            "critical",
            lambda e: e.ExpectColumnValuesToBeUnique(column="flight_id"),
            "flight_id unique",
        ),
        *(_not_null_rule(column) for column in required),
        Rule(
            "dep_delay_minutes_not_negative",
            "critical",
            lambda e: e.ExpectColumnValuesToBeBetween(column="dep_delay_minutes", min_value=0),
            "dep_delay_minutes >= 0 where not null",
        ),
        Rule(
            "del15_matches_dep_delay_minutes",
            "critical",
            lambda e: e.ExpectColumnValuesToBeInSet(column="del15_consistent", value_set=[True]),
            "del15 == (dep_delay_minutes >= 15)",
        ),
        Rule(
            "act_out_present_when_flown",
            "warn",
            lambda e: e.ExpectColumnValuesToNotBeNull(
                column="act_out_utc",
                mostly=limits.min_act_out_share,
                row_condition=_not_cancelled(),
            ),
            f"non-cancelled rows: act_out_utc not null >= {limits.min_act_out_share:.1%}",
        ),
        Rule(
            "tail_present_when_flown",
            "warn",
            lambda e: e.ExpectColumnValuesToNotBeNull(
                column="tail_number",
                mostly=limits.min_tail_share,
                row_condition=_not_cancelled(),
            ),
            f"non-cancelled rows: tail_number not null >= {limits.min_tail_share:.0%}",
        ),
        Rule(
            "time_inconsistent_share",
            "warn",
            lambda e: e.ExpectColumnValuesToBeInSet(
                column="time_inconsistent", value_set=[False], mostly=limits.min_time_consistency
            ),
            f"time_inconsistent share <= {1 - limits.min_time_consistency:.1%}",
        ),
    ]
    if row_count_bounds is not None:
        low, high = row_count_bounds
        rules.append(
            Rule(
                "row_count_near_trailing_mean",
                "warn",
                lambda e: e.ExpectTableRowCountToBeBetween(min_value=low, max_value=high),
                f"row count within +-{limits.row_count_tolerance:.0%} of the trailing "
                f"{limits.row_count_trailing_months}-month mean ({low}..{high})",
            )
        )
    return rules


def row_count_bounds(
    previous_counts: Sequence[int], tolerance: float, months: int
) -> tuple[int, int] | None:
    """Return the allowed row-count range from up to ``months`` earlier months, or ``None``."""
    counts = list(previous_counts)[-months:]
    if not counts:
        return None
    mean = sum(counts) / len(counts)
    # round, not int: 700 * 0.7 is 489.999... in floating point, and truncating it moves the bound.
    return round(mean * (1 - tolerance)), round(mean * (1 + tolerance))


def metar_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns of the METAR rules: per-station order and gust versus wind."""
    previous = frame.groupby("station_iata", sort=False)["obs_time_utc"].shift()
    in_order = previous.isna() | (frame["obs_time_utc"] >= previous)
    both = frame["gust_kt"].notna() & frame["wind_kt"].notna()
    gust_ok = ~both | (frame["gust_kt"] >= frame["wind_kt"])
    return frame.assign(
        obs_in_order=in_order.astype(bool), gust_not_below_wind=gust_ok.astype(bool)
    )


def metar_rules(settings: Settings) -> list[Rule]:
    """Return the row rules of ``metar_processed``."""
    limits = settings.validation
    vis_cap = settings.features.visibility_cap_sm
    return [
        Rule(
            "obs_time_not_null",
            "critical",
            lambda e: e.ExpectColumnValuesToNotBeNull(column="obs_time_utc"),
            "obs_time_utc not null",
        ),
        Rule(
            "obs_time_in_order_per_station",
            "critical",
            lambda e: e.ExpectColumnValuesToBeInSet(column="obs_in_order", value_set=[True]),
            "obs_time_utc does not decrease within a station",
        ),
        Rule(
            "vis_sm_in_range",
            "quarantine",
            lambda e: e.ExpectColumnValuesToBeBetween(
                column="vis_sm", min_value=0, max_value=vis_cap
            ),
            f"vis_sm in [0, {vis_cap:g}]",
        ),
        Rule(
            "wind_kt_in_range",
            "quarantine",
            lambda e: e.ExpectColumnValuesToBeBetween(
                column="wind_kt", min_value=0, max_value=limits.metar_wind_kt_max
            ),
            f"wind_kt in [0, {limits.metar_wind_kt_max:g}]",
        ),
        Rule(
            "gust_not_below_wind",
            "quarantine",
            lambda e: e.ExpectColumnValuesToBeInSet(column="gust_not_below_wind", value_set=[True]),
            "gust_kt >= wind_kt when both present",
        ),
        Rule(
            "ceiling_ft_in_range",
            "quarantine",
            lambda e: e.ExpectColumnValuesToBeBetween(
                column="ceiling_ft", min_value=0, max_value=limits.metar_ceiling_ft_max
            ),
            f"ceiling_ft in [0, {limits.metar_ceiling_ft_max:g}] or null",
        ),
    ]


def station_month_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row per station and month: report count and missing-visibility share."""
    month = frame["obs_time_utc"].dt.strftime("%Y-%m")
    grouped = frame.groupby([frame["station_iata"], month])
    table = grouped.agg(
        reports=("obs_time_utc", "size"), vis_missing=("vis_sm", lambda s: s.isna().mean())
    )
    return table.reset_index().rename(columns={"obs_time_utc": "month"})


def station_month_rules(settings: Settings) -> list[Rule]:
    """Return the per station-month warnings of ``metar_processed``."""
    limits = settings.validation
    minimum = limits.metar_min_reports_per_station_month
    share = limits.metar_max_vis_missing_share
    return [
        Rule(
            "station_month_reports",
            "warn",
            lambda e: e.ExpectColumnValuesToBeBetween(column="reports", min_value=minimum),
            f"per station-month observation count >= {minimum}",
        ),
        Rule(
            "station_month_vis_missing",
            "warn",
            lambda e: e.ExpectColumnValuesToBeBetween(column="vis_missing", max_value=share),
            f"per station-month missing vis_sm share <= {share:.0%}",
        ),
    ]
