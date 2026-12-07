"""Drill logs for the paper (chapter 07 section 8): a short markdown log, its numbers, a figure.

Evidence only, no prose (golden rule 10): a log lists what ran, when, how long it took and what the
platform decided, and the commands that reproduce it. Files go to ``reports/assets/drills/``;
``make report-assets`` lists them in the manifest.

Drill D (T5.7) is the real new BTS month. The monthly DAG's run and the retrain it triggered are
read back from Airflow's REST API, the month's volume from the files the run wrote, and the gate
decision is recomputed as a dry run, so the log shows what the gate decided whether or not a human
let it act (the promotion DAG is paused by a human decision, project notes 2026-12-07).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.logs import get_logger
from cascade.training.registry import GateDecision

log = get_logger(__name__)

MONTHLY_DAG = "cascade_ingest_bts_monthly"
RETRAIN_DAG = "cascade_train_challenger"
# A task shorter than this is drawn at this width, or a 3-second step would be invisible next to a
# 40-minute retrain; the CSV and the log keep the real durations.
MIN_BAR_MIN = 0.2


class RunReader(Protocol):
    """What a drill log reads from Airflow (``cascade.monitoring.airflow.AirflowClient``)."""

    def dag_run(self, dag_id: str, dag_run_id: str) -> dict[str, Any]: ...

    def task_instances(self, dag_id: str, dag_run_id: str) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class RunRecord:
    """One DAG run as Airflow reports it."""

    dag_id: str
    run: dict[str, Any]
    tasks: list[dict[str, Any]]

    @property
    def run_id(self) -> str:
        """The run's id."""
        return str(self.run["dag_run_id"])

    def minutes(self) -> float | None:
        """Wall-clock minutes from the run's start to its end; ``None`` while it runs."""
        start, end = self.run.get("start_date"), self.run.get("end_date")
        if not start or not end:
            return None
        return float((pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 60)


def drills_path(settings: Settings) -> Path:
    """``reports/assets/drills``."""
    return settings.reports_path / "assets" / "drills"


def fetch_run(client: RunReader, dag_id: str, dag_run_id: str) -> RunRecord:
    """A run and its task instances."""
    return RunRecord(
        dag_id, client.dag_run(dag_id, dag_run_id), client.task_instances(dag_id, dag_run_id)
    )


def task_table(records: Sequence[RunRecord]) -> pd.DataFrame:
    """Every task of the runs in start order, with its minutes from the chain's first start.

    Tasks that never started (skipped before running) keep empty times and sort last.
    """
    rows = []
    for record in records:
        for task in record.tasks:
            start = pd.Timestamp(task["start_date"]) if task.get("start_date") else pd.NaT
            end = pd.Timestamp(task["end_date"]) if task.get("end_date") else pd.NaT
            duration = task.get("duration")
            if duration is None and pd.notna(start) and pd.notna(end):
                duration = (end - start).total_seconds()
            rows.append(
                {
                    "dag_id": record.dag_id,
                    "run_id": record.run_id,
                    "task_id": task["task_id"],
                    "state": task.get("state"),
                    "start": start,
                    "end": end,
                    "duration_s": None if duration is None else round(float(duration), 1),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.sort_values(["start", "dag_id", "task_id"], na_position="last")
    first = frame["start"].min()
    frame["offset_min"] = ((frame["start"] - first).dt.total_seconds() / 60).round(2)
    return frame.reset_index(drop=True)


def month_volume(settings: Settings, month: str) -> dict[str, Any]:
    """What the month's run wrote: raw zip size and the rows of each stage; ``None`` if absent."""
    import pyarrow.parquet as pq

    from cascade.events.builder import partition_path
    from cascade.features.backfill import snapshots_path
    from cascade.ingest.bts import interim_path, zip_path
    from cascade.normalize.flights import processed_path

    def rows(path: Path) -> int | None:
        return int(pq.ParquetFile(path).metadata.num_rows) if path.is_file() else None

    raw = zip_path(settings.data_path, month)
    return {
        "month": month,
        "bts_zip_mb": round(raw.stat().st_size / 1e6, 1) if raw.is_file() else None,
        "bts_rows_in_scope": rows(interim_path(settings.data_path, month)),
        "flights_processed": rows(processed_path(settings.data_path, month)),
        "events": rows(partition_path(settings.data_path, month)),
        "snapshots": rows(snapshots_path(settings.data_path, month)),
    }


def plot_timeline(table: pd.DataFrame, title: str, path: Path) -> None:
    """One bar per task from its start to its end, in minutes from the chain's first task."""
    from cascade.reporting.assets import _figure, _save, _style
    from cascade.reporting.palette import GRID, SERIES_BLUE, TEXT, TEXT_SECONDARY

    shown = table.loc[table["start"].notna()].iloc[::-1]
    figure, axis = _figure(height=0.32 * len(shown) + 1.2)
    _style(axis)
    labels = [
        f"{dag.removeprefix('cascade_')} · {task}"
        for dag, task in zip(shown["dag_id"], shown["task_id"], strict=True)
    ]
    widths = (shown["duration_s"].fillna(0) / 60).clip(lower=MIN_BAR_MIN)
    axis.barh(labels, widths, left=shown["offset_min"], height=0.6, color=SERIES_BLUE)
    for label, left, width, seconds in zip(
        labels, shown["offset_min"], widths, shown["duration_s"], strict=True
    ):
        if seconds is not None and seconds >= 60:  # label the long steps only
            axis.annotate(
                f"{seconds / 60:.0f} min",
                (left + width, label),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                color=TEXT_SECONDARY,
                fontsize=8,
            )
    axis.set_title(title, loc="left", color=TEXT, fontsize=11)
    axis.set_xlabel("minutes from the first task", color=TEXT_SECONDARY, fontsize=9)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.tick_params(axis="y", labelsize=8)
    _save(figure, path)


def _markdown_table(frame: pd.DataFrame) -> list[str]:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in frame.itertuples(index=False):
        cells = ["" if pd.isna(value) else str(value) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def write_drill_d(
    settings: Settings,
    monthly: RunRecord,
    retrain: RunRecord,
    volume: dict[str, Any],
    decision: GateDecision,
    aliases_now: Mapping[str, str | None],
    note: str = "",
) -> list[Path]:
    """Write the log ``drill_d.md``, ``drill_d.json``, the task CSV and the timeline PNG."""
    out = drills_path(settings)
    out.mkdir(parents=True, exist_ok=True)
    table = task_table([monthly, retrain])
    csv_path, png_path = out / "drill_d_tasks.csv", out / "drill_d_timeline.png"
    with atomic_write(csv_path) as temp:
        table.to_csv(temp, index=False)
    plot_timeline(
        table, f"Drill D: new BTS month {volume['month']}, monthly DAG and retrain", png_path
    )
    champion = aliases_now.get(settings.registry.champion_alias)
    applied = champion == decision.model_version
    status = (
        "applied: the challenger is champion"
        if applied
        else f"not applied: champion is v{champion}"
    )
    record = {
        "drill": "D",
        "month": volume["month"],
        "monthly_run": {**_run_summary(monthly)},
        "retrain_run": {**_run_summary(retrain)},
        "volume": volume,
        "gate": {"decision": decision.decision, **asdict(decision)},
        "gate_applied": applied,
        "aliases_now": dict(aliases_now),
        "note": note,
    }
    json_path = out / "drill_d.json"
    with atomic_write(json_path) as temp:
        temp.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    md_path = out / "drill_d.md"
    with atomic_write(md_path) as temp:
        temp.write_text(
            _drill_d_markdown(monthly, retrain, volume, table, decision, aliases_now, status, note),
            encoding="utf-8",
        )
    log.info("drill.d_written", path=str(md_path), decision=decision.decision, applied=applied)
    return [md_path, json_path, csv_path, png_path]


def _run_summary(record: RunRecord) -> dict[str, Any]:
    return {
        "dag_id": record.dag_id,
        "run_id": record.run_id,
        "run_type": record.run.get("run_type"),
        "state": record.run.get("state"),
        "start": record.run.get("start_date"),
        "end": record.run.get("end_date"),
        "minutes": None if record.minutes() is None else round(record.minutes() or 0.0, 1),
        "conf": record.run.get("conf"),
    }


def _drill_d_markdown(
    monthly: RunRecord,
    retrain: RunRecord,
    volume: dict[str, Any],
    table: pd.DataFrame,
    decision: GateDecision,
    aliases_now: Mapping[str, str | None],
    status: str,
    note: str,
) -> str:
    runs = pd.DataFrame([_run_summary(monthly), _run_summary(retrain)])[
        ["dag_id", "run_id", "run_type", "state", "start", "end", "minutes"]
    ]
    tasks = table[["dag_id", "task_id", "state", "offset_min", "duration_s"]].copy()
    tasks["dag_id"] = tasks["dag_id"].str.removeprefix("cascade_")
    checks = pd.DataFrame(
        {"check": list(decision.checks), "passed": list(decision.checks.values())}
    )
    values = pd.DataFrame(
        {"value": list(decision.values), "": [f"{v:.4f}" for v in decision.values.values()]}
    )
    volume_rows = pd.DataFrame({"stage": list(volume), "": list(volume.values())})
    verdict = "passes" if decision.passed else "fails"
    lines = [
        f"# Drill D: new BTS month {volume['month']}",
        "",
        "Real run (07 §8): the monthly DAG found the month published, built it and triggered a "
        "tuned retrain cut at the month's end; the gate decision below is a dry run of "
        "`cascade registry gate` on the challenger.",
        "",
        "## Runs",
        "",
        *_markdown_table(runs),
        "",
        "## What the month added",
        "",
        *_markdown_table(volume_rows),
        "",
        "## Tasks (`drill_d_timeline.png`, `drill_d_tasks.csv`)",
        "",
        *_markdown_table(tasks),
        "",
        f"## Gate: version {decision.model_version} {verdict} ({status})",
        "",
        *_markdown_table(checks),
        "",
        *_markdown_table(values),
        "",
        "Aliases now: "
        + ", ".join(f"{alias} v{version}" for alias, version in aliases_now.items() if version),
        "",
    ]
    if note:
        lines += [f"Note: {note}", ""]
    lines += [
        "## Reproduce",
        "",
        "```bash",
        "make up-airflow   # the monthly DAG asks BTS daily at 05:17 UTC",
        f"uv run cascade registry gate --dry-run --challenger {decision.model_version}",
        f"uv run cascade report drill-d --monthly-run '{monthly.run_id}' "
        f"--retrain-run '{retrain.run_id}' --challenger {decision.model_version}",
        "```",
        "",
    ]
    return "\n".join(lines)


def drill_d(
    settings: Settings,
    client: RunReader,
    monthly_run_id: str,
    retrain_run_id: str,
    challenger: str,
    note: str = "",
) -> list[Path]:
    """Read the two runs back from Airflow, dry-run the gate and write the drill log."""
    from cascade.training.promotion import aliases, apply_holdout_gate
    from cascade.training.retrain import plan_retrain

    monthly = fetch_run(client, MONTHLY_DAG, monthly_run_id)
    retrain = fetch_run(client, RETRAIN_DAG, retrain_run_id)
    conf = retrain.run.get("conf") or {}
    if "cutoff" not in conf:
        raise ValueError(f"{RETRAIN_DAG} run {retrain_run_id} has no cutoff in its conf")
    cutoff = pd.Timestamp(conf["cutoff"]).to_pydatetime()
    month = plan_retrain(cutoff, settings).holdout_month
    decision = apply_holdout_gate(settings, challenger_version=challenger, dry_run=True)
    return write_drill_d(
        settings, monthly, retrain, month_volume(settings, month), decision, aliases(settings), note
    )


# --- Drills A, B and C: a simulation run read back from Postgres (T5.6) ---------------------------

# What 07 section 8 expects of each drill, quoted so the log sets it beside what happened.
EXPECTED = {
    "A": "FeatureDrift warning, performance stays acceptable, no retrain.",
    "B": "StaleWeather alert, missing-feature metrics jump, the model still serves.",
    "C": "PerformanceDrop -> retrain DAG -> challenger -> gate -> promotion (or a documented "
    "rejection).",
}
DRILL_METRICS = (
    "share_drifted",
    "stale_metar_share",
    "missing_rate",
    "pr_auc",
    "pr_auc_expected",
    "base_rate",
    "n_labeled",
    "n_predictions",
)


@dataclass(frozen=True)
class DrillData:
    """What a sim run left in Postgres: its row, its window metrics and its alerts."""

    run: dict[str, Any]
    metrics: pd.DataFrame
    alerts: pd.DataFrame


def read_drill_data(settings: Settings, sim_run_id: str) -> DrillData:
    """The run's row, its metrics (``DRILL_METRICS``) and its alerts, oldest first."""
    from cascade.common.db import connect

    with connect(settings.postgres, readonly=True) as connection:
        row = connection.execute(
            "SELECT sim_run_id, sim_start, sim_end, speed, status, champion_version, created_at "
            "FROM cascade.sim_runs WHERE sim_run_id = %s",
            (sim_run_id,),
        ).fetchone()
        if row is None:
            raise LookupError(f"no sim run {sim_run_id}")
        run = dict(
            zip(
                (
                    "sim_run_id",
                    "sim_start",
                    "sim_end",
                    "speed",
                    "status",
                    "champion_version",
                    "created_at",
                ),
                row,
                strict=True,
            )
        )
        metrics = pd.DataFrame(
            connection.execute(
                "SELECT window_start, window_end, metric, slice, model_version, model_alias, value "
                "FROM cascade.monitoring_metrics WHERE sim_run_id = %s AND metric = ANY(%s) "
                "ORDER BY window_start, metric",
                (sim_run_id, list(DRILL_METRICS)),
            ).fetchall(),
            columns=[
                "window_start",
                "window_end",
                "metric",
                "slice",
                "model_version",
                "model_alias",
                "value",
            ],
        )
        alerts = pd.DataFrame(
            connection.execute(
                "SELECT created_at, severity, rule, message, action, payload FROM cascade.alerts "
                "WHERE sim_run_id = %s ORDER BY created_at, id",
                (sim_run_id,),
            ).fetchall(),
            columns=["created_at", "severity", "rule", "message", "action", "payload"],
        )
    return DrillData(run, metrics, alerts)


def daily_table(metrics: pd.DataFrame, champion_alias: str) -> pd.DataFrame:
    """One row per daily window of the champion: drift share, PR-AUC, expected, base rate."""
    from cascade.monitoring.alerts import TIME_SLICE

    if metrics.empty:
        return pd.DataFrame()
    champion = metrics.loc[metrics["model_alias"] == champion_alias]
    drift = champion.loc[champion["metric"] == "share_drifted"]
    performance = champion.loc[
        champion["metric"].isin(["pr_auc", "pr_auc_expected", "base_rate", "n_labeled"])
        & (champion["slice"] == TIME_SLICE)
    ]
    frames = [
        drift.pivot_table(index=["window_start", "window_end"], columns="metric", values="value"),
        performance.pivot_table(
            index=["window_start", "window_end"], columns="metric", values="value"
        ),
    ]
    present = [frame for frame in frames if not frame.empty]
    if not present:  # a run shorter than a day: quality windows only (Drill B)
        return pd.DataFrame()
    table = pd.concat(present, axis=1)
    table = table.reset_index()
    versions = performance.groupby("window_start")["model_version"].first()
    table["model_version"] = table["window_start"].map(versions)
    return table


# The METAR fields every routine report carries, at both ends. Gusts and present-weather flags are
# left out: they are missing or zero on most reports by nature (gusts about 85% missing on an
# ordinary day), so their rate would hide the jump a silenced station causes.
CORE_WEATHER_FEATURES = tuple(
    f"{end}_{name}"
    for end in ("o", "d")
    for name in ("fltcat", "vis_sm", "ceiling_ft", "wind_kt", "temp_c")
)


def quality_table(
    metrics: pd.DataFrame, features: Sequence[str] = CORE_WEATHER_FEATURES
) -> pd.DataFrame:
    """One row per 6-hour window: stale METAR share, the highest missing rate among the core
    METAR features (``missing_rate``, slice ``feature=<name>``) and the predictions served."""
    if metrics.empty:
        return pd.DataFrame()
    stale = metrics.loc[metrics["metric"] == "stale_metar_share"]
    missing = metrics.loc[
        (metrics["metric"] == "missing_rate")
        & metrics["slice"].isin([f"feature={name}" for name in features])
    ]
    table = (
        stale.groupby(["window_start", "window_end"])["value"]
        .max()
        .rename("stale_metar_share")
        .to_frame()
    )
    if not missing.empty:
        table = table.join(
            missing.groupby(["window_start", "window_end"])["value"]
            .max()
            .rename("max_core_metar_missing_rate"),
            how="outer",
        )
    served = metrics.loc[(metrics["metric"] == "n_predictions") & (metrics["slice"] == "all")]
    if not served.empty:  # the model keeps serving while the data is bad (Drill B)
        table = table.join(
            served.groupby(["window_start", "window_end"])["value"].max().rename("n_predictions"),
            how="outer",
        )
    return table.reset_index()


def plot_drill(
    daily: pd.DataFrame, quality: pd.DataFrame, settings: Settings, title: str, path: Path
) -> None:
    """Three panels, one measure each, against their alert thresholds, on simulated time."""
    from cascade.reporting.assets import _figure, _save, _style
    from cascade.reporting.palette import GRID, SERIES_BLUE, TEXT, TEXT_SECONDARY

    alerts = settings.monitoring.alerts
    figure, axes = _figure(rows=3, height=2.4)
    for axis in axes:
        _style(axis)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")

    def threshold(axis: Any, value: float, label: str) -> None:
        axis.axhline(value, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (4, 3)))
        axis.annotate(
            label,
            (1, value),
            xycoords=("axes fraction", "data"),
            xytext=(-4, 3),
            textcoords="offset points",
            ha="right",
            color=TEXT_SECONDARY,
            fontsize=8,
        )

    top, middle, bottom = axes

    def per_window(axis: Any, frame: pd.DataFrame, column: str, **style: Any) -> None:
        # A value holds for its whole window: a segment across it, a marker at its middle.
        starts = pd.to_datetime(frame["window_start"], utc=True)
        ends = pd.to_datetime(frame["window_end"], utc=True)
        axis.hlines(frame[column], starts, ends, **style)
        if style.get("linestyles") is None:
            axis.plot(
                starts + (ends - starts) / 2,
                frame[column],
                linestyle="none",
                marker="o",
                markersize=6,
                color=style["colors"],
            )

    if "share_drifted" in daily:
        per_window(top, daily, "share_drifted", colors=SERIES_BLUE, linewidth=2)
    threshold(top, alerts.drift_share_warn, "FeatureDrift")
    top.set_ylim(0, 1)
    top.set_title(
        "Share of drift features that drifted, per day", loc="left", color=TEXT, fontsize=11
    )
    if "stale_metar_share" in quality:
        middle_x = (
            pd.to_datetime(quality["window_start"], utc=True)
            + (
                pd.to_datetime(quality["window_end"], utc=True)
                - pd.to_datetime(quality["window_start"], utc=True)
            )
            / 2
        )
        middle.plot(
            middle_x,
            quality["stale_metar_share"],
            color=SERIES_BLUE,
            linewidth=2,
            marker="o",
            markersize=6,
        )
    threshold(middle, alerts.stale_metar_share, "StaleWeather")
    middle.set_ylim(0, 1)
    middle.set_title(
        "Share of snapshots with a stale METAR, per 6 hours", loc="left", color=TEXT, fontsize=11
    )
    if {"pr_auc", "pr_auc_expected"} <= set(daily):
        floor = daily.assign(floor=daily["pr_auc_expected"] - alerts.pr_auc_drop)
        per_window(
            bottom, floor, "floor", colors=TEXT_SECONDARY, linewidth=1.5, linestyles=(0, (4, 3))
        )
        per_window(bottom, daily, "pr_auc", colors=SERIES_BLUE, linewidth=2)
        from matplotlib.lines import Line2D

        bottom.legend(
            handles=[
                Line2D([], [], color=SERIES_BLUE, linewidth=2, marker="o", label="champion PR-AUC"),
                Line2D(
                    [],
                    [],
                    color=TEXT_SECONDARY,
                    linewidth=1.5,
                    linestyle=(0, (4, 3)),
                    label=f"expected - {alerts.pr_auc_drop:.2f}: PerformanceDrop below",
                ),
            ],
            loc="lower left",
            frameon=False,
            fontsize=8,
            labelcolor=TEXT_SECONDARY,
        )
    bottom.set_ylim(0, 1)
    bottom.set_title(
        "Delayed-label PR-AUC of the champion, per day", loc="left", color=TEXT, fontsize=11
    )
    bottom.set_xlabel("simulated time (UTC)", color=TEXT_SECONDARY, fontsize=9)
    figure.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=12)
    _save(figure, path)


def alert_rows(alerts: pd.DataFrame) -> pd.DataFrame:
    """The alerts as a log table: when, rule, severity, action and message."""
    if alerts.empty:
        return pd.DataFrame(columns=["created_at", "rule", "severity", "action", "message"])
    table = alerts[["created_at", "rule", "severity", "action", "message"]].copy()
    table["created_at"] = pd.to_datetime(table["created_at"], utc=True).dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    table["message"] = table["message"].fillna("").str.replace("|", "/", regex=False).str[:160]
    return table


def retrain_run_ids(alerts: pd.DataFrame) -> list[str]:
    """The Airflow run ids of the retrains the run's alerts started.

    Once the monitor has triggered a retrain it rewrites the alert's action to
    ``airflow:<dag>:<run id>``; an alert still waiting for its trigger keeps ``trigger_retrain``,
    and its run id is the one ``dag_run_id`` derives from the dedupe key.
    """
    from cascade.monitoring.alerts import ACTION_RETRAIN, Alert, dag_run_id

    ids = []
    for row in alerts.itertuples():
        action = row.action or ""
        payload = row.payload if isinstance(row.payload, dict) else json.loads(row.payload or "{}")
        if action.startswith("airflow:"):
            ids.append(action.split(":", 2)[2])
        elif action == ACTION_RETRAIN and "dedupe_key" in payload:
            alert = Alert(
                row.rule, row.severity, row.message or "", row.action, payload["dedupe_key"]
            )
            ids.append(dag_run_id(alert))
    return list(dict.fromkeys(ids))


def write_drill(
    settings: Settings,
    drill: str,
    data: DrillData,
    aliases_now: Mapping[str, str | None],
    retrain_runs: Sequence[RunRecord] = (),
    note: str = "",
) -> list[Path]:
    """Write ``drill_<x>.md``, ``.json``, the window CSV and the three-panel figure."""
    name = f"drill_{drill.lower()}"
    out = drills_path(settings)
    out.mkdir(parents=True, exist_ok=True)
    daily = daily_table(data.metrics, settings.registry.champion_alias)
    quality = quality_table(data.metrics)
    windows = pd.concat(
        [daily.assign(window="day"), quality.assign(window="6h")], ignore_index=True
    )
    csv_path, png_path = out / f"{name}_windows.csv", out / f"{name}_windows.png"
    with atomic_write(csv_path) as temp:
        windows.to_csv(temp, index=False)
    run_id = data.run["sim_run_id"]
    plot_drill(daily, quality, settings, f"Drill {drill}: sim run {run_id}", png_path)
    alerts = alert_rows(data.alerts)
    counts = alerts["rule"].value_counts().to_dict() if not alerts.empty else {}
    record = {
        "drill": drill,
        "expected": EXPECTED[drill],
        "run": {k: str(v) if v is not None else None for k, v in data.run.items()},
        "alerts_by_rule": counts,
        "retrain_runs": [_run_summary(record) for record in retrain_runs],
        "aliases_now": dict(aliases_now),
        "note": note,
    }
    json_path = out / f"{name}.json"
    with atomic_write(json_path) as temp:
        temp.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    md_path = out / f"{name}.md"
    with atomic_write(md_path) as temp:
        temp.write_text(
            _drill_markdown(drill, data, daily, quality, alerts, retrain_runs, aliases_now, note),
            encoding="utf-8",
        )
    log.info("drill.written", drill=drill, path=str(md_path), alerts=counts)
    return [md_path, json_path, csv_path, png_path]


def _rounded(frame: pd.DataFrame) -> pd.DataFrame:
    shown = frame.copy()
    for column in shown.columns:
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].round(3)
        elif pd.api.types.is_datetime64_any_dtype(shown[column]):
            shown[column] = shown[column].dt.strftime("%Y-%m-%d %H:%M")
    return shown


def _drill_markdown(
    drill: str,
    data: DrillData,
    daily: pd.DataFrame,
    quality: pd.DataFrame,
    alerts: pd.DataFrame,
    retrain_runs: Sequence[RunRecord],
    aliases_now: Mapping[str, str | None],
    note: str,
) -> str:
    run = pd.DataFrame([dict(data.run)])
    lines = [
        f"# Drill {drill}",
        "",
        f"Expected (07 §8): {EXPECTED[drill]}",
        "",
        "## Sim run",
        "",
        *_markdown_table(_rounded(run)),
        "",
        "## Alerts",
        "",
        *(_markdown_table(alerts) if not alerts.empty else ["None."]),
        "",
        f"## Daily windows of the champion (`drill_{drill.lower()}_windows.png`, `.csv`)",
        "",
        *(_markdown_table(_rounded(daily)) if not daily.empty else ["No complete day."]),
        "",
        "## 6-hour quality windows",
        "",
        *(_markdown_table(_rounded(quality)) if not quality.empty else ["None."]),
        "",
    ]
    if retrain_runs:
        tasks = task_table(list(retrain_runs))[["dag_id", "task_id", "state", "duration_s"]]
        runs = pd.DataFrame([_run_summary(record) for record in retrain_runs])[
            ["dag_id", "run_id", "state", "start", "end", "minutes"]
        ]
        lines += [
            "## Retrains started by the alerts",
            "",
            *_markdown_table(runs),
            "",
            *_markdown_table(tasks),
            "",
        ]
    lines += [
        "Aliases now: "
        + ", ".join(f"{alias} v{version}" for alias, version in aliases_now.items() if version),
        "",
    ]
    if note:
        lines += [f"Note: {note}", ""]
    lines += [
        "## Reproduce",
        "",
        "```bash",
        f"uv run cascade report drill --drill {drill} --sim-run-id {data.run['sim_run_id']}",
        "```",
        "",
    ]
    return "\n".join(lines)


def drill_log(
    settings: Settings,
    drill: str,
    sim_run_id: str,
    client: RunReader | None = None,
    note: str = "",
) -> list[Path]:
    """Read a drill's sim run back and write its log; ``client`` adds the retrains it started."""
    from cascade.training.promotion import aliases

    if drill not in EXPECTED:
        raise ValueError(f"drill must be one of {sorted(EXPECTED)}, got {drill!r}")
    data = read_drill_data(settings, sim_run_id)
    runs: list[RunRecord] = []
    if client is not None:
        for run_id in retrain_run_ids(data.alerts):
            try:
                runs.append(fetch_run(client, settings.airflow.retrain_dag_id, run_id))
            except Exception as error:  # a retrain that never started is part of the evidence
                log.warning("drill.retrain_run_missing", run_id=run_id, error=str(error)[:200])
    return write_drill(settings, drill, data, aliases(settings), runs, note)
