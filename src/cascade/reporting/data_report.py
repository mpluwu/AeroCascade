"""``make data-report``: the data over the whole window, as tables and figures (T2.5).

What it answers, for the team's reports and for anyone judging whether the data can be trusted:

* how many flights each month holds, how many were cancelled, diverted, quarantined or missing a
  tail, and the delay base rate (``monthly.csv``, ``monthly.png``);
* how the base rate differs between hubs and months (``hub_month_base_rate.csv`` and a heatmap);
* how often the hubs fly in poor weather (``fltcat_hubs_window.csv``, ``ifr_share_month.csv``);
* how complete each column is (``missingness.csv``) and how many METAR reports each station-month
  has (``metar_station_months.csv``).

Known disruptions from ``configs/anomalies.yaml`` are drawn as grey bands, so a spike can be read
against its cause. They are context for a reader only, never a model feature (chapter 02 §9).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.timeutils import month_range
from cascade.ingest.bts import SOURCE as BTS_SOURCE
from cascade.ingest.bts import zip_path
from cascade.ingest.manifest import latest_entries
from cascade.normalize.flights import processed_path
from cascade.normalize.metar import processed_path as metar_path
from cascade.normalize.metar import station_month_report
from cascade.reporting.assets import (
    GRID,
    SERIES_BLUE,
    TEXT,
    TEXT_SECONDARY,
    Asset,
    _figure,
    _save,
    _style,
    fltcat_table,
    plot_fltcat,
)
from cascade.validate.datasets import quarantine_path

# Steps 100 to 700 of the reference sequential blue: light means a low rate, dark a high one.
SEQUENTIAL_BLUES = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
ANOMALY_FILL = "#e9e8e4"
_FLIGHT_COLUMNS = [
    "flight_id",
    "origin",
    "tail_number",
    "cancelled",
    "diverted",
    "del15",
    "time_inconsistent",
    "act_out_utc",
    "act_in_utc",
    "dep_delay_minutes",
    "arr_delay_min",
]
_METAR_COLUMNS = [
    "station_iata",
    "obs_time_utc",
    "vis_sm",
    "ceiling_ft",
    "wind_kt",
    "temp_c",
    "fltcat",
    "wx_codes",
]


@dataclass(frozen=True)
class Anomaly:
    """One known disruption, as ``configs/anomalies.yaml`` lists it."""

    name: str
    start: str
    end: str
    status: str = "proposed"
    airports: tuple[str, ...] = ()  # empty means nationwide


def load_anomalies(path: Path, *, confirmed_only: bool = False) -> list[Anomaly]:
    """Read the anomaly calendar; a missing file means no bands.

    ``confirmed_only`` keeps the entries a person checked (T2.7). Report figures use it, because a
    shaded band in a paper figure states a fact, and a drafted date is not one yet.
    """
    if not path.is_file():
        return []
    loaded: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    anomalies = [
        Anomaly(
            str(item["name"]),
            str(item["start"]),
            str(item["end"]),
            str(item.get("status", "proposed")),
            tuple(str(code) for code in item.get("airports") or ()),
        )
        for item in loaded.get("anomalies") or []
    ]
    return [a for a in anomalies if a.status == "confirmed"] if confirmed_only else anomalies


def monthly_table(settings: Settings, months: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-month counts and the per-hub, per-month base rate."""
    manifest = latest_entries(settings.data_path, BTS_SOURCE)
    rows, hub_rows, missing = [], [], []
    for month in months:
        path = processed_path(settings.data_path, month)
        if not path.is_file():
            continue
        flights = pd.read_parquet(path, columns=_FLIGHT_COLUMNS)
        flown = flights.loc[~flights["cancelled"] & ~flights["diverted"] & flights["del15"].notna()]
        entry = manifest.get(
            str(zip_path(settings.data_path, month).relative_to(settings.data_path))
        )
        quarantine = quarantine_path(settings.data_path, "bts", month)
        rows.append(
            {
                "month": month,
                "raw_rows_all_carriers": entry.raw_rows if entry else None,
                "flights": len(flights),
                "cancelled": int(flights["cancelled"].sum()),
                "diverted": int(flights["diverted"].sum()),
                "quarantined": len(pd.read_parquet(quarantine)) if quarantine.is_file() else None,
                "missing_tail_share": round(float(flights["tail_number"].isna().mean()), 4),
                "time_inconsistent": int(flights["time_inconsistent"].sum()),
                "base_rate": round(float(flown["del15"].astype(float).mean()), 4),
            }
        )
        rates = flown.loc[flown["origin"].isin(settings.scope.hubs)].groupby("origin")["del15"]
        for hub, values in rates:
            hub_rows.append(
                {"month": month, "hub": hub, "base_rate": float(values.astype(float).mean())}
            )
        missing.append(flights.isna().sum().rename(month))
    hubs = pd.DataFrame(hub_rows)
    pivot = hubs.pivot(index="hub", columns="month", values="base_rate") if not hubs.empty else hubs
    return pd.DataFrame(rows), pivot


def missingness(settings: Settings, months: list[str]) -> pd.DataFrame:
    """Return the missing share of each processed flight and METAR column over the window."""
    tables = []
    flights = [
        pd.read_parquet(processed_path(settings.data_path, month))
        for month in months
        if processed_path(settings.data_path, month).is_file()
    ]
    if flights:
        frame = pd.concat(flights, ignore_index=True)
        tables.append(
            pd.DataFrame(
                {
                    "dataset": "flights",
                    "column": frame.columns,
                    "missing_share": frame.isna().mean().to_numpy(),
                }
            )
        )
    metar = _metar_window(settings, months, columns=None)
    if metar is not None:
        tables.append(
            pd.DataFrame(
                {
                    "dataset": "metar",
                    "column": metar.columns,
                    "missing_share": metar.isna().mean().to_numpy(),
                }
            )
        )
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return table.round({"missing_share": 4}) if not table.empty else table


def _metar_window(
    settings: Settings, months: list[str], columns: list[str] | None
) -> pd.DataFrame | None:
    """Read normalized METAR observed inside the months, from every year file they touch."""
    frames = []
    for year in sorted({int(month[:4]) for month in months}):
        path = metar_path(settings.data_path, year)
        if path.is_file():
            frames.append(pd.read_parquet(path, columns=columns))
    if not frames:
        return None
    metar = pd.concat(frames, ignore_index=True)
    observed = metar["obs_time_utc"].dt.strftime("%Y-%m") if "obs_time_utc" in metar else None
    return metar.loc[observed.isin(months)] if observed is not None else metar


def weather_tables(
    settings: Settings, months: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return hub flight-category shares, monthly IFR-or-worse shares and station-month counts."""
    metar = _metar_window(settings, months, columns=_METAR_COLUMNS)
    if metar is None or metar.empty:
        empty = pd.DataFrame()
        return empty, empty, empty
    shares = fltcat_table(metar, settings.scope.hubs)
    hubs = metar.loc[metar["station_iata"].isin(settings.scope.hubs) & metar["fltcat"].notna()]
    month = hubs["obs_time_utc"].dt.strftime("%Y-%m")
    ifr = (hubs["fltcat"] >= 2).groupby([hubs["station_iata"], month]).mean().unstack()
    return shares, ifr.round(4), station_month_report(settings, months)


def _bands(axis: Any, anomalies: list[Anomaly], months: list[str], *, numbered: bool) -> None:
    """Shade known disruptions on a monthly axis; on one panel, number them at the top.

    Names do not fit inside narrow bands (three EWR entries share April to June 2025), so each
    band carries its number and ``anomaly_key`` spells the numbers out under the figure. Entries
    that start in the same month share one label, such as "3,4".
    """
    positions = {month: index for index, month in enumerate(months)}
    labels: dict[int, list[str]] = {}
    for number, anomaly in enumerate(anomalies, start=1):
        inside = [positions[m] for m in months if anomaly.start[:7] <= m <= anomaly.end[:7]]
        if not inside:
            continue
        axis.axvspan(min(inside) - 0.45, max(inside) + 0.45, color=ANOMALY_FILL, zorder=0)
        labels.setdefault(min(inside), []).append(str(number))
    if numbered:
        for position, numbers in labels.items():
            axis.text(
                position,
                0.98,
                ",".join(numbers),
                transform=axis.get_xaxis_transform(),
                color=TEXT_SECONDARY,
                fontsize=7,
                ha="center",
                va="top",
            )


def anomaly_key(anomalies: list[Anomaly], width: int = 128) -> str:
    """Return the numbered list of disruptions the bands refer to, wrapped to ``width``."""
    import textwrap

    entries = [
        f"{number} {anomaly.name} ({anomaly.start}"
        + (f" to {anomaly.end})" if anomaly.end != anomaly.start else ")")
        for number, anomaly in enumerate(anomalies, start=1)
    ]
    return "\n".join(textwrap.wrap("Shaded: " + " · ".join(entries), width))


def plot_monthly(table: pd.DataFrame, anomalies: list[Anomaly], path: Path) -> None:
    """Two panels on one month axis: flights per month, then the base rate per month."""
    figure, (top, bottom) = _figure(rows=2, height=2.8)
    months = table["month"].tolist()
    positions = range(len(months))
    top.bar(positions, table["flights"], width=0.7, color=SERIES_BLUE)
    top.set_title("Flights per month (in scope)", loc="left", color=TEXT, fontsize=11)
    top.yaxis.set_major_formatter(lambda value, _: f"{value / 1000:.0f}K" if value else "0")
    bottom.plot(
        positions, table["base_rate"], color=SERIES_BLUE, linewidth=2, marker="o", markersize=4
    )
    bottom.set_title(
        "Share of flown flights departing 15+ min late", loc="left", color=TEXT, fontsize=11
    )
    bottom.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    bottom.set_ylim(0, max(0.05, float(table["base_rate"].max()) * 1.2))
    for axis in (top, bottom):
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        _style(axis)
        _bands(axis, anomalies, months, numbered=axis is bottom)
    step = max(1, len(months) // 12)
    bottom.set_xticks(list(positions)[::step], months[::step], rotation=45, ha="right")
    if anomalies:
        bottom.set_xlabel(
            anomaly_key(anomalies), color=TEXT_SECONDARY, fontsize=7, loc="left", labelpad=8
        )
    _save(figure, path)


def plot_heatmap(pivot: pd.DataFrame, path: Path) -> None:
    """Hub by month base rate in one sequential blue ramp, with a labelled colour scale."""
    from matplotlib.colors import BoundaryNorm, ListedColormap

    figure, axis = _figure(height=3.2)
    edges = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 1.0]
    colours = ListedColormap(list(SEQUENTIAL_BLUES))
    image = axis.imshow(
        pivot.to_numpy(dtype=float),
        aspect="auto",
        cmap=colours,
        norm=BoundaryNorm(edges, colours.N),
    )
    axis.set_yticks(range(len(pivot.index)), pivot.index)
    months = list(pivot.columns)
    step = max(1, len(months) // 12)
    axis.set_xticks(range(0, len(months), step), months[::step], rotation=45, ha="right")
    axis.set_title("Delay base rate by hub and month", loc="left", color=TEXT, fontsize=11)
    bar = figure.colorbar(image, ax=axis, ticks=edges[:-1], fraction=0.03, pad=0.02)
    # The last bin is open-ended, so its lower edge is labelled as "and above".
    top_edge = edges[-2]
    bar.ax.yaxis.set_major_formatter(
        lambda value, _: f"≥{value:.0%}" if value >= top_edge else f"{value:.0%}"
    )
    bar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    bar.outline.set_visible(False)
    _style(axis)
    axis.spines["bottom"].set_visible(False)
    _save(figure, path)


def build_data_report(settings: Settings) -> list[Asset]:
    """Write the full-window data report; return its manifest entries."""
    months = month_range(settings.scope.data_start, settings.scope.data_end)
    out = settings.reports_path / "assets" / "data"
    out.mkdir(parents=True, exist_ok=True)
    anomalies = load_anomalies(
        settings.project_root / "configs" / "anomalies.yaml", confirmed_only=True
    )
    monthly, hub_pivot = monthly_table(settings, months)
    shares, ifr, station_months = weather_tables(settings, months)
    tables = {
        "monthly.csv": (
            monthly,
            "per month: raw and in-scope rows, cancellations, diversions, quarantine, "
            "missing tails, base rate",
        ),
        "hub_month_base_rate.csv": (
            hub_pivot.reset_index() if not hub_pivot.empty else hub_pivot,
            "del15 base rate per hub and month",
        ),
        "fltcat_hubs_window.csv": (
            shares,
            "share of METAR reports per flight category at each hub, whole window",
        ),
        "ifr_share_month.csv": (
            ifr.reset_index() if not ifr.empty else ifr,
            "share of hub reports at IFR or worse, per hub and month",
        ),
        "missingness.csv": (
            missingness(settings, months),
            "missing share of every processed flight and METAR column",
        ),
        "metar_station_months.csv": (
            station_months,
            "METAR reports and missing-visibility share per station and month",
        ),
    }
    entries = []
    for name, (frame, shows) in tables.items():
        with atomic_write(out / name) as temp:
            frame.to_csv(temp, index=False)
        entries.append(Asset(out / name, shows))
    if not monthly.empty:
        plot_monthly(monthly, anomalies, out / "monthly.png")
        entries.append(
            Asset(out / "monthly.png", "figure of monthly.csv, known disruptions shaded grey")
        )
    if not hub_pivot.empty:
        plot_heatmap(hub_pivot, out / "hub_month_base_rate.png")
        entries.append(
            Asset(
                out / "hub_month_base_rate.png",
                "figure of hub_month_base_rate.csv, darker is a higher rate",
            )
        )
    if not shares.empty:
        plot_fltcat(shares, out / "fltcat_hubs_window.png")
        entries.append(
            Asset(
                out / "fltcat_hubs_window.png",
                "figure of fltcat_hubs_window.csv, darker blue is worse weather",
            )
        )
    return entries
