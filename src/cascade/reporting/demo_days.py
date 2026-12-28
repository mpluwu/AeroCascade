"""Which replay days show the system at work (chapter 09 section 2).

A good demo day has bad weather at a hub, which the map shows, and long delays because of it, which
the rotation page follows from leg to leg. Days are ranked by both, with equal weight.

Analysis only: BTS publishes why a flight was late months after it flew. The cause columns choose
the day to show and never reach a feature (golden rule 2).
"""

from __future__ import annotations

from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.timeutils import month_range
from cascade.normalize.flights import processed_path
from cascade.normalize.metar import processed_path as metar_path

FIRST_HOUR = 5  # hubs barely fly before 05:00 local, so night fog that clears by then delays nobody
IFR = 2  # flight category codes: 0 VFR, 1 MVFR, 2 IFR, 3 LIFR
TOP = 5
_FLIGHT_COLUMNS = ["flight_date_local", "cancelled", "del15", "cause_weather_min"]
_FLIGHT_COLUMNS += ["cause_late_aircraft_min"]


def hub_ifr_hours(
    metar: pd.DataFrame, zones: dict[str, str], hubs: tuple[str, ...]
) -> pd.DataFrame:
    """Per local day and hub: how many hours from 05:00 had a report at IFR or worse."""
    at_hubs = metar.loc[metar["station_iata"].isin(hubs) & (metar["fltcat"] >= IFR)]
    parts = []
    for hub, reports in at_hubs.groupby("station_iata"):
        local = reports["obs_time_utc"].dt.tz_convert(zones[str(hub)])
        hours = pd.DataFrame({"day": local.dt.date, "hour": local.dt.hour})
        hours = hours.loc[hours["hour"] >= FIRST_HOUR].drop_duplicates()
        parts.append(hours.groupby("day").size().rename("ifr_hours").reset_index().assign(hub=hub))
    if not parts:
        return pd.DataFrame(columns=["day", "ifr_hours", "hub"])
    return pd.concat(parts, ignore_index=True)


def rank_days(flights: pd.DataFrame, ifr: pd.DataFrame) -> pd.DataFrame:
    """One row per flown day, best demo day first: weather at the hubs and the delay it caused."""
    days = flights.groupby("flight_date_local").agg(
        flights=("cancelled", "size"),
        cancelled=("cancelled", "sum"),
        delayed_share=("del15", lambda values: float(values.astype("float").mean())),
        weather_min=("cause_weather_min", "sum"),
        late_aircraft_min=("cause_late_aircraft_min", "sum"),
    )
    by_day = ifr.sort_values(["ifr_hours", "hub"], ascending=[False, True]).groupby("day")
    days["ifr_hours"] = by_day["ifr_hours"].sum()
    days["worst_hub"] = by_day["hub"].first()
    days["hubs"] = by_day[["hub", "ifr_hours"]].apply(
        lambda rows: ", ".join(f"{r.hub} {r.ifr_hours} h" for r in rows.itertuples(index=False))
    )
    days["ifr_hours"] = days["ifr_hours"].fillna(0).astype(int)
    days[["worst_hub", "hubs"]] = days[["worst_hub", "hubs"]].fillna("")
    days["score"] = (days["ifr_hours"].rank(pct=True) + days["weather_min"].rank(pct=True)) / 2
    ranked = days.reset_index().rename(columns={"flight_date_local": "day"})
    return ranked.sort_values(["score", "day"], ascending=[False, True]).reset_index(drop=True)


def start_of(day: date, zone: str) -> datetime:
    """05:00 local on that day, as a UTC instant: where the demo's replay starts."""
    local = datetime.combine(day, time(FIRST_HOUR), ZoneInfo(zone))
    return local.astimezone(ZoneInfo("UTC"))


def describe(row: pd.Series) -> str:
    """One line on why the day is worth showing."""
    return (
        f"IFR or worse at {row['hubs'] or 'no hub'}; {row['weather_min']:,.0f} min of weather "
        f"delay, {row['late_aircraft_min']:,.0f} min from late aircraft; "
        f"{row['delayed_share']:.0%} of {row['flights']:,} flights left 15+ min late"
    )


def find_demo_days(settings: Settings) -> tuple[pd.DataFrame, Path]:
    """Rank the replay period's days; write ``demo_days.csv`` and the top five as ``.md``."""
    replay_start = settings.splits.replay[0]
    months = [
        month
        for month in month_range(replay_start.strftime("%Y-%m"), settings.scope.data_end)
        if processed_path(settings.data_path, month).is_file()
    ]
    if not months:
        raise FileNotFoundError(f"no processed flights from {replay_start} on: run make data-full")
    flights = pd.concat(
        [
            pd.read_parquet(processed_path(settings.data_path, month), columns=_FLIGHT_COLUMNS)
            for month in months
        ],
        ignore_index=True,
    )
    flights = flights.loc[flights["flight_date_local"] >= replay_start]
    metar = pd.concat(
        [
            pd.read_parquet(path, columns=["station_iata", "obs_time_utc", "fltcat"])
            for year in sorted({int(month[:4]) for month in months})
            if (path := metar_path(settings.data_path, year)).is_file()
        ],
        ignore_index=True,
    )
    reference = pd.read_parquet(settings.data_path / "reference" / "airports.parquet")
    zones = dict(zip(reference["airport"], reference["tz"], strict=True))
    hubs = settings.scope.hubs
    ranked = rank_days(flights, hub_ifr_hours(metar, zones, hubs))
    ranked["start_utc"] = [
        start_of(row.day, zones[row.worst_hub or hubs[0]]).strftime("%Y-%m-%dT%H:%MZ")
        for row in ranked.itertuples(index=False)
    ]
    out = settings.reports_path / "assets"
    out.mkdir(parents=True, exist_ok=True)
    with atomic_write(out / "demo_days.csv") as temp:
        ranked.to_csv(temp, index=False, float_format="%.4g")
    lines = [
        "# Demo days",
        "",
        f"The {min(TOP, len(ranked))} best of {len(ranked)} replay days, ranked by hours of IFR "
        "or worse at the hubs (05:00 to 24:00 local) and minutes of weather delay.",
        "",
    ]
    for position, row in ranked.head(TOP).iterrows():
        lines += [
            f"{int(str(position)) + 1}. **{row['day']:%Y-%m-%d (%a)}**: {describe(row)}.",
            f"   `make demo DAY={row['day']}`",
        ]
    with atomic_write(out / "demo_days.md") as temp:
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ranked, out / "demo_days.md"
