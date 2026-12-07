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
