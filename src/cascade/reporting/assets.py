"""``make report-assets``: every figure, table and metric for the paper (chapter 05 section 9).

Built here: ``architecture.mmd`` (the component diagram, copied from chapter 01 section 1 so the
paper and the spec cannot drift apart) and ``data/`` (the sample month and the whole window, as CSV
tables, PNG figures and one JSON). Copied: the champion's evaluation, into ``eval/``.

Everything else needs a running stack or a long fit, so its own command writes it once and this
one only lists it: the ablation study (``make ablations``), the demo-day ranking (``make
demo-days``), latency, restart and parity runs, and the drill logs. The manifest also names those
not written yet, so an incomplete set cannot pass for a finished one.

Figures follow one visual system: a single blue for single-series charts, an ordinal blue ramp for
the ordered flight categories, recessive axes and text in text colours. They are static PNGs, so
each one has a CSV beside it with the same numbers, which is the table view a reader can check.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.normalize.flights import processed_path
from cascade.normalize.metar import processed_path as metar_path
from cascade.reporting.palette import (
    FLTCAT_COLORS,
    FLTCAT_NAMES,
    GRID,
    SERIES_BLUE,
    SURFACE,
    TEXT,
    TEXT_SECONDARY,
)


@dataclass(frozen=True)
class Asset:
    """One file in the manifest."""

    path: Path
    shows: str


def architecture_diagram(project_root: Path) -> str:
    """Return the mermaid block of chapter 01 section 1."""
    text = (project_root / "docs" / "spec" / "01_architecture.md").read_text(encoding="utf-8")
    match = re.search(r"## 1\. Component diagram\n```mermaid\n(.*?)```", text, re.DOTALL)
    if match is None:
        raise ValueError("chapter 01 section 1 has no mermaid block")
    return match.group(1)


def _style(axis: Any) -> None:
    """Recessive axes: no box, light horizontal grid, secondary-colour tick labels."""
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=TEXT_SECONDARY, length=0, labelsize=9)
    axis.set_facecolor(SURFACE)
    axis.set_axisbelow(True)


def _figure(rows: int = 1, height: float = 3.2) -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        rows, 1, figsize=(8, height * rows), facecolor=SURFACE, sharex=rows > 1
    )
    return figure, axes


def _save(figure: Any, path: Path) -> None:
    import matplotlib.pyplot as plt

    figure.tight_layout()
    with atomic_write(path) as temp:
        figure.savefig(temp, format="png", dpi=150, facecolor=SURFACE)
    plt.close(figure)


def flight_tables(
    flights: pd.DataFrame, hubs: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the daily table and the per-hub table; base rates exclude cancelled and diverted."""
    flown = flights.loc[~flights["cancelled"] & ~flights["diverted"] & flights["del15"].notna()]
    daily = (
        flights.groupby("flight_date_local")
        .agg(flights=("flight_id", "size"), cancelled=("cancelled", "sum"))
        .join(flown.groupby("flight_date_local")["del15"].mean().rename("base_rate"))
        .reset_index()
    )
    by_origin = flown.groupby("origin")["del15"].agg(base_rate="mean", departures="size")
    hub_table = by_origin.loc[by_origin.index.isin(hubs)].sort_values("base_rate", ascending=False)
    return daily, hub_table.reset_index()


def fltcat_table(metar: pd.DataFrame, hubs: tuple[str, ...]) -> pd.DataFrame:
    """Return the share of reports in each flight category per hub."""
    at_hubs = metar.loc[metar["station_iata"].isin(hubs) & metar["fltcat"].notna()]
    counts = at_hubs.groupby(["station_iata", "fltcat"]).size().unstack(fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0)
    shares.columns = [FLTCAT_NAMES[int(code)] for code in shares.columns]
    for name in FLTCAT_NAMES:
        if name not in shares.columns:
            shares[name] = 0.0
    return (
        shares[list(FLTCAT_NAMES)]
        .sort_values("VFR")
        .reset_index()
        .rename(columns={"station_iata": "hub"})
    )


def plot_daily(daily: pd.DataFrame, path: Path) -> None:
    """Two panels, one measure each: departures per day, then the delay base rate per day."""
    figure, (top, bottom) = _figure(rows=2, height=2.6)
    days = pd.to_datetime(daily["flight_date_local"])
    top.bar(days, daily["flights"], width=0.7, color=SERIES_BLUE)
    top.set_title("Scheduled flights per day", loc="left", color=TEXT, fontsize=11)
    top.grid(axis="y", color=GRID, linewidth=0.8)
    bottom.plot(days, daily["base_rate"], color=SERIES_BLUE, linewidth=2, marker="o", markersize=5)
    bottom.set_title(
        "Share of flown flights departing 15+ min late", loc="left", color=TEXT, fontsize=11
    )
    bottom.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    bottom.set_ylim(0, max(0.05, float(daily["base_rate"].max()) * 1.15))
    bottom.grid(axis="y", color=GRID, linewidth=0.8)
    peak = daily.loc[daily["base_rate"].idxmax()]
    bottom.annotate(
        f"{peak['base_rate']:.0%}",
        (pd.Timestamp(peak["flight_date_local"]), peak["base_rate"]),
        textcoords="offset points",
        xytext=(0, 7),
        ha="center",
        color=TEXT,
        fontsize=9,
    )
    for axis in (top, bottom):
        _style(axis)
    bottom.xaxis.set_major_formatter(__import__("matplotlib.dates").dates.DateFormatter("%b %d"))
    _save(figure, path)


def plot_hubs(hubs: pd.DataFrame, overall: float, path: Path) -> None:
    """Horizontal bars, highest first, each labelled, with the all-airports rate as a reference."""
    figure, axis = _figure(height=3.0)
    ordered = hubs.iloc[::-1]
    axis.barh(ordered["origin"], ordered["base_rate"], height=0.6, color=SERIES_BLUE)
    for name, value in zip(ordered["origin"], ordered["base_rate"], strict=True):
        # A label that would start on the reference line moves just past it, so neither is hidden.
        position = max(value, overall) + 0.004 if abs(value - overall) < 0.012 else value + 0.004
        axis.text(position, name, f"{value:.0%}", va="center", color=TEXT, fontsize=9)
    axis.axvline(overall, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (3, 3)))
    axis.text(
        overall,
        len(ordered) - 0.4,
        f" all airports {overall:.0%}",
        color=TEXT_SECONDARY,
        fontsize=8,
        va="bottom",
    )
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_title("Delay base rate by hub (departures)", loc="left", color=TEXT, fontsize=11)
    _style(axis)
    axis.spines["bottom"].set_visible(False)
    _save(figure, path)


def plot_fltcat(shares: pd.DataFrame, path: Path) -> None:
    """100% stacked bars per hub in the ordinal ramp, with a thin surface gap between segments."""
    figure, axis = _figure(height=3.2)
    left = pd.Series(0.0, index=shares.index)
    for name, colour in zip(FLTCAT_NAMES, FLTCAT_COLORS, strict=True):
        axis.barh(
            shares["hub"],
            shares[name],
            left=left,
            height=0.6,
            color=colour,
            edgecolor=SURFACE,
            linewidth=1.5,
            label=name,
        )
        left += shares[name]
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axis.set_xlim(0, 1)
    axis.set_title(
        "Flight category of METAR reports at the hubs", loc="left", color=TEXT, fontsize=11
    )
    legend = axis.legend(
        ncol=4, loc="upper left", bbox_to_anchor=(0, -0.1), frameon=False, fontsize=9
    )
    for text in legend.get_texts():
        text.set_color(TEXT_SECONDARY)
    _style(axis)
    _save(figure, path)


def data_overview(settings: Settings, month: str, assets: Path) -> list[Asset]:
    """Write the sample month's tables, figures and summary; return the manifest entries."""
    out = assets / "data"
    out.mkdir(parents=True, exist_ok=True)
    flights = pd.read_parquet(processed_path(settings.data_path, month))
    year, number = (int(part) for part in month.split("-"))
    metar = pd.read_parquet(metar_path(settings.data_path, year))
    metar = metar.loc[metar["obs_time_utc"].dt.month == number]
    hubs = settings.scope.hubs
    daily, hub_table = flight_tables(flights, hubs)
    shares = fltcat_table(metar, hubs)
    flown = flights.loc[~flights["cancelled"] & ~flights["diverted"] & flights["del15"].notna()]
    overall = float(flown["del15"].mean())
    station_map = pd.read_parquet(settings.data_path / "reference" / "station_map.parquet")
    per_station = metar.groupby("station_iata").size()
    summary = {
        "month": month,
        "carriers": list(settings.scope.carriers),
        "flights": len(flights),
        "airports": int(pd.concat([flights["origin"], flights["dest"]]).nunique()),
        "tails": int(flights["tail_number"].nunique()),
        "cancelled": int(flights["cancelled"].sum()),
        "diverted": int(flights["diverted"].sum()),
        "missing_tail_share": round(float(flights["tail_number"].isna().mean()), 4),
        "time_inconsistent": int(flights["time_inconsistent"].sum()),
        "base_rate_del15": round(overall, 4),
        "mapped_airports": int(station_map["iem_sid"].notna().sum()),
        "metar_reports": len(metar),
        "metar_reports_per_station_min": int(per_station.min()),
        "metar_reports_per_station_median": float(per_station.median()),
        "metar_vis_missing_share": round(float(metar["vis_sm"].isna().mean()), 4),
    }
    entries = []
    for frame, name, shows in (
        (
            daily,
            "daily.csv",
            "flights, cancellations and the del15 base rate per local flight date",
        ),
        (hub_table, "hubs.csv", "del15 base rate and departures per hub"),
        (shares, "fltcat_hubs.csv", "share of METAR reports per flight category at each hub"),
    ):
        with atomic_write(out / name) as temp:
            frame.to_csv(temp, index=False)
        entries.append(Asset(out / name, shows))
    with atomic_write(out / "overview.json") as temp:
        temp.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    entries.append(
        Asset(out / "overview.json", "data-quality and coverage numbers of the sample month")
    )
    plot_daily(daily, out / "daily.png")
    plot_hubs(hub_table, overall, out / "hubs.png")
    plot_fltcat(shares, out / "fltcat_hubs.png")
    entries += [
        Asset(
            out / "daily.png",
            "figure of daily.csv: flights per day and base rate per day, two panels",
        ),
        Asset(
            out / "hubs.png",
            "figure of hubs.csv, with the all-airports base rate as a reference line",
        ),
        Asset(out / "fltcat_hubs.png", "figure of fltcat_hubs.csv, darker blue is worse weather"),
    ]
    return entries


EVALUATION_FILES = {
    "summary.md": "tables: M1 and baselines B0-B3 on valid and test, by horizon and by slice",
    "metrics.json": "every evaluation metric of every model, named {split}_{metric}_h{h}",
    "horizons.csv": "probability and ranking metrics per model, split and horizon",
    "controller.csv": "alert-list recall per horizon and delay minutes caught at h >= 120",
    "notice_time.csv": "earliest horizon at which a delayed flight entered the daily alert list",
    "slices.csv": "metrics per slice (hub, origin flight category, leg, time band, month, anomaly)",
    "errors.csv": "the 20 most confident misses each way per model, with their features",
    "importance.csv": "M1 gain importance, split count and mean |contribution| per feature",
    "gate.json": "the initial gate decision that made this model champion",
    "pr_curves.png": "precision-recall curves at the primary horizon, test",
    "reliability.png": "reliability diagram at the primary horizon, test",
    "pr_auc_by_horizon.png": "PR-AUC per horizon, test",
    "slices.png": "PR-AUC per slice, test, primary horizon",
    "importance_gain.png": "M1 share of total gain, top features",
    "importance_contribution.png": "M1 mean |contribution| in log-odds, top features",
    "calibration_m1.png": "M1 reliability before and after calibration, test",
}


def evaluation_assets(settings: Settings, assets: Path) -> list[Asset]:
    """Copy the evaluation of the latest model that passed the initial gate into ``assets/eval``.

    The report is the one ``cascade train model`` wrote; ``gate.json`` beside it marks a model that
    passed. Nothing is recomputed here, so the assets match what MLflow holds for that run. Only
    the initial gate counts (05 section 5: the fixed test period, against the baselines): a
    retrain's holdout gate (07 section 6) grades one month, and a drill can pass it with a model
    that is rolled back afterwards (Drill C), which must not replace the paper's evaluation.
    """
    import shutil

    def initial_pass(path: Path) -> bool:
        decision = json.loads(path.read_text(encoding="utf-8"))
        return bool(decision.get("passed")) and decision.get("gate", "initial") == "initial"

    passed = [
        path.parent
        for path in (settings.reports_path / "eval").glob("*/gate.json")
        if initial_pass(path)
    ]
    if not passed:
        return []
    report = max(passed, key=lambda directory: (directory / "gate.json").stat().st_mtime)
    out = assets / "eval"
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, shows in EVALUATION_FILES.items():
        source = report / name
        if source.is_file():
            shutil.copyfile(source, out / name)
            entries.append(Asset(out / name, f"{shows} (run {report.name[:8]})"))
    return entries


# What each kind of file of a drill log shows (07 section 8, cascade.reporting.drills).
DRILL_FILES = {
    ".md": "drill log: runs, timings, decisions and the commands to reproduce them",
    ".json": "the drill log's record, machine-readable",
    ".csv": "the numbers of the drill's figure",
    ".png": "the drill's figure",
}


def drill_assets(assets: Path) -> list[Asset]:
    """List the drill logs written so far (``cascade report drill-*``); nothing is recomputed."""
    folder = assets / "drills"
    if not folder.is_dir():
        return []
    return [
        Asset(path, f"{DRILL_FILES[path.suffix]} ({path.stem.split('_')[1].upper()})")
        for path in sorted(folder.glob("drill_*"))
        if path.suffix in DRILL_FILES
    ]


# Written once by the command in brackets, then only listed here.
MEASURED = {
    "eval/ablations.csv": "test PR-AUC of M1 without each feature group, with 95% intervals "
    "(make ablations)",
    "eval/ablations.png": "figure of ablations.csv: what M1 loses without each group "
    "(make ablations)",
    "eval/ablations.json": "the study's parameters and the champion it reproduces (make ablations)",
    "skeleton_latency.json": "seconds from a trigger to its stored prediction (make demo-skeleton)",
    "latency.json": "BentoML /score latency and throughput, open-loop scenarios of 06 §5 "
    "(make load-test)",
    "latency.png": "p50, p90 and p99 latency per load scenario against the 150 ms target "
    "(make load-test)",
    "latency.csv": "the numbers of latency.png (make load-test)",
    "restart_test.json": "processor and scorer killed mid-run: stored predictions vs batch, "
    "duplicates and dead letters (make restart-test)",
    "parity_kafka.json": "batch/stream parity of one sim run through Kafka and Postgres, every "
    "feature compared (make parity)",
    "demo_days.md": "the five best demo days and why (make demo-days)",
    "demo_days.csv": "every replay day ranked by hub weather and weather delay (make demo-days)",
}


def missing_assets(assets: Path) -> list[str]:
    """The measured files that no command has written yet."""
    return [name for name in MEASURED if not (assets / name).is_file()]


def build_assets(settings: Settings) -> list[Asset]:
    """Write what is built here and the manifest of everything; see the module docstring."""
    assets = settings.reports_path / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    diagram = assets / "architecture.mmd"
    with atomic_write(diagram) as temp:
        temp.write_text(architecture_diagram(settings.project_root), encoding="utf-8")
    entries = [
        Asset(diagram, "component diagram, copied from docs/spec/01_architecture.md section 1")
    ]
    entries += data_overview(settings, settings.scope.sample_month, assets)
    from cascade.reporting.data_report import build_data_report

    entries += build_data_report(settings)
    from cascade.validate.datasets import summary_table

    summary = summary_table(settings.reports_path)
    if not summary.empty:
        path = assets / "data" / "validation_summary.csv"
        with atomic_write(path) as temp:
            summary.to_csv(temp, index=False)
        entries.append(
            Asset(path, "every validation rule per partition: level, verdict, unexpected rows")
        )
    entries += evaluation_assets(settings, assets)
    entries += [Asset(assets / n, text) for n, text in MEASURED.items() if (assets / n).is_file()]
    entries += drill_assets(assets)
    lines = [
        "# Report assets",
        "",
        "Generated by `make report-assets`. No prose: numbers, tables and figures.",
        "",
        "| File | What it shows |",
        "|---|---|",
    ]
    lines += [f"| `{entry.path.relative_to(assets)}` | {entry.shows} |" for entry in entries]
    missing = missing_assets(assets)
    if missing:
        lines += ["", "Not written yet:", ""]
        lines += [f"- `{name}`: {MEASURED[name]}" for name in missing]
    with atomic_write(assets / "MANIFEST.md") as temp:
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return entries
