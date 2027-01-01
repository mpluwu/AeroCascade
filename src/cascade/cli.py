"""The ``cascade`` command line: one entry point for pipelines, services and operations.

Makefile targets, Airflow DAGs and container commands all call this CLI, so each job has a single
way to run wherever it runs. That means this module is imported by every image, including ones
with only the base dependencies. Heavy libraries (pandas, LightGBM, MLflow, ...) must therefore
never be imported at module level here. A command imports what it needs inside its own function,
which keeps ``cascade --help`` working everywhere and fast.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import typer

if TYPE_CHECKING:
    from datetime import datetime

# Tracebacks must not print local variables: a future command may hold credentials from Settings.
app = typer.Typer(
    name="cascade",
    help="Weather-aware flight-delay propagation risk platform.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)


def _group(name: str, help_text: str) -> typer.Typer:
    """Create a command group and register it, so each task can attach commands to one object."""
    group = typer.Typer(help=help_text, no_args_is_help=True)
    app.add_typer(group, name=name)
    return group


ref_app = _group("ref", "Build the airport reference and station mapping. Delivered by T1.1.")
ingest_app = _group(
    "ingest",
    "Download BTS flights and IEM METAR with a cache and manifest. "
    "Delivered by T1.2 and T1.3; full window by T2.1 and T2.2.",
)
normalize_app = _group(
    "normalize", "Turn raw flights and METAR into UTC tables with OOOI. Delivered by T1.2, T1.3."
)
validate_app = _group(
    "validate", "Run the Great Expectations suites and quarantine failures. Delivered by T2.3."
)
kafka_app = _group(
    "kafka", "Create and list the Kafka topics named in the config. Delivered by T0.3."
)
events_app = _group("events", "Build the time-ordered event log. Delivered by T1.4.")
features_app = _group(
    "features",
    "Backfill point-in-time feature snapshots and monthly stats. "
    "Delivered by T1.5; stats by T3.1, full backfill by T3.5.",
)
train_app = _group(
    "train",
    "Train, tune and calibrate models and write the model card. "
    "Delivered by T1.6 and T3.8; cutoff retraining by T5.5.",
)
evaluate_app = _group(
    "evaluate",
    "Evaluate a run against baselines, per horizon and per slice. Delivered by T3.7; "
    "ablations by T7.4.",
)
registry_app = _group(
    "registry", "Apply the promotion gate, promote a version or roll back. Delivered by T5.5."
)
feast_app = _group(
    "feast",
    "Register, load and inspect the Feast projects (airport state, statistics). Delivered by T4.5.",
)
replay_app = _group(
    "replay", "Stream a historical window through Kafka on an accelerated clock. Delivered by T1.8."
)
stream_app = _group(
    "stream",
    "Run the processor, scorer and label sink workers. Delivered by T1.8; hardened by T4.1, T4.3.",
)
monitor_app = _group(
    "monitor", "Run a pass of performance, drift and data-quality checks. Delivered by T5.2."
)
report_app = _group(
    "report", "Export data and evaluation figures, tables and metrics. Delivered by T2.5 and T6.1."
)
demo_app = _group("demo", "Run the skeleton demo and the scripted demo. Delivered by T1.10, T7.11.")
check_app = _group("check", "Health-check the running services. Delivered by T0.3.")


_START_OPTION = typer.Option(None, "--start", help="First month, YYYY-MM. Default: sample month.")
_END_OPTION = typer.Option(None, "--end", help="Last month, YYYY-MM. Default: the same as --start.")


def _months(start: str | None, end: str | None) -> list[str]:
    """Resolve a month range for a command; with no options it is the configured sample month."""
    from cascade.common.config import get_settings
    from cascade.common.timeutils import month_range

    first = start or get_settings().scope.sample_month
    return month_range(first, end or first)


@ref_app.command("airports")
def ref_airports(
    refresh_stations: bool = typer.Option(
        False, "--refresh-stations", help="Download the IEM station list again."
    ),
) -> None:
    """Build the airport reference and station map for the airports in the filtered BTS months."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.reference.build import build_reference

    configure_logging("ref-airports")
    summary = build_reference(get_settings(), refresh_stations=refresh_stations)
    typer.echo(f"airports: {summary.airports}, mapped: {summary.mapped}, rules: {summary.rules}")
    typer.echo(f"flights with both airports mapped: {summary.flight_coverage:.2%}")
    typer.echo(f"unmapped: {', '.join(summary.unmapped) or 'none'}")
    typer.echo(f"without time zone: {', '.join(summary.without_timezone) or 'none'}")


@ingest_app.command("bts")
def ingest_bts(
    start: str | None = _START_OPTION,
    end: str | None = _END_OPTION,
    check_revisions: bool = typer.Option(
        False,
        "--check-revisions",
        help="Ask BTS (HEAD) whether a downloaded month changed; re-ingest it if its checksum did.",
    ),
) -> None:
    """Download BTS months one at a time, keep the carriers in scope, report rows per month."""
    from cascade.common.config import get_settings
    from cascade.common.fileio import atomic_write
    from cascade.common.http_client import HttpClient
    from cascade.common.logs import configure_logging
    from cascade.ingest.bts import ingest_month, month_report

    configure_logging("ingest-bts")
    settings = get_settings()
    months = _months(start, end)
    revised = []
    with HttpClient(settings.http, cache_dir=settings.http_cache_path) as client:
        for month in months:
            result = ingest_month(settings, client, month, check_revision=check_revisions)
            if result.revised:
                revised.append(month)
            typer.echo(
                f"{month}: {result.raw_rows or '?'} rows, {result.rows} in scope, "
                f"cached zip: {result.from_cache}{', REVISED' if result.revised else ''}"
            )
    report = month_report(settings.data_path, months)
    path = settings.reports_path / "data" / "bts_months.csv"
    with atomic_write(path) as temp:
        report.to_csv(temp, index=False)
    typer.echo(f"month report: {path}")
    if revised:
        typer.echo(f"revised months, record them: {', '.join(revised)}")


# Airflow's BashOperator marks a task skipped on this exit code (its skip_on_exit_code default).
NOT_PUBLISHED_EXIT = 99


@ingest_app.command("next-month")
def ingest_next_month(
    month: str | None = typer.Option(
        None, "--month", help="Ask about this month instead of the one after the newest ingested."
    ),
) -> None:
    """Print the next BTS month if BTS has published it; exit 99 when it has not yet.

    The last line of output is the month alone, which the monthly DAG reads as its XCom.
    """
    from cascade.common.config import get_settings
    from cascade.common.http_client import HttpClient
    from cascade.common.logs import configure_logging
    from cascade.ingest.bts import following_month, is_published, latest_month

    configure_logging("ingest-bts")
    settings = get_settings()
    if month is None:
        newest = latest_month(settings.data_path)
        if newest is None:
            raise typer.BadParameter("nothing ingested yet: give --month")
        month = following_month(newest)
    with HttpClient(settings.http, cache_dir=settings.http_cache_path) as client:
        published = is_published(client, month)
    if not published:
        typer.echo(f"BTS {month} is not published yet", err=True)
        raise typer.Exit(code=NOT_PUBLISHED_EXIT)
    typer.echo(month)


@ingest_app.command("metar")
def ingest_metar(
    start: str | None = _START_OPTION,
    end: str | None = _END_OPTION,
    stations: str = typer.Option(
        "auto", "--stations", help="Comma list of IEM ids, or auto for every mapped station."
    ),
) -> None:
    """Download IEM METAR one station-year at a time, with a sleep between requests."""
    from cascade.common.config import get_settings
    from cascade.common.http_client import HttpClient
    from cascade.common.logs import configure_logging
    from cascade.ingest.iem_metar import ingest_station_years, station_years
    from cascade.normalize.metar import station_sids

    configure_logging("ingest-metar")
    settings = get_settings()
    months = _months(start, end)
    sids = station_sids(settings) if stations == "auto" else stations.split(",")
    wanted = station_years(sids, months[0], months[-1])
    with HttpClient(
        settings.http,
        cache_dir=settings.http_cache_path,
        min_interval_s=settings.http.iem_sleep_s,
    ) as client:
        fetched, cached, failed = ingest_station_years(settings, client, wanted)
    typer.echo(f"station-years: {fetched} fetched, {cached} already complete, {len(failed)} failed")
    if failed:
        typer.echo(f"failed: {', '.join(failed)}", err=True)
        raise typer.Exit(code=1)


@normalize_app.command("metar")
def normalize_metar_command(
    start: str | None = _START_OPTION,
    end: str | None = _END_OPTION,
) -> None:
    """Build the normalized METAR table for every calendar year the months touch."""
    from cascade.common.config import get_settings
    from cascade.common.fileio import atomic_write
    from cascade.common.logs import configure_logging
    from cascade.normalize.metar import normalize_year, station_month_report

    configure_logging("normalize-metar")
    settings = get_settings()
    months = _months(start, end)
    for year in sorted({int(month[:4]) for month in months}):
        rows, missing = normalize_year(settings, year)
        typer.echo(f"{year}: {rows} observations; stations with no file: {missing or 'none'}")
    report = station_month_report(settings, months)
    path = settings.reports_path / "data" / "metar_station_months.csv"
    with atomic_write(path) as temp:
        report.to_csv(temp, index=False)
    low = report.loc[report["reports"] < settings.validation.metar_min_reports_per_station_month]
    typer.echo(
        f"station-months: {len(report)}, reports per station-month min {report['reports'].min()} "
        f"median {report['reports'].median():.0f}; below threshold: {len(low)} -> {path}"
    )


@normalize_app.command("flights")
def normalize_flights_command(
    start: str | None = _START_OPTION,
    end: str | None = _END_OPTION,
) -> None:
    """Turn filtered BTS months into processed flights with UTC times and OOOI."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.normalize.flights import normalize_month

    configure_logging("normalize-flights")
    settings = get_settings()
    for month in _months(start, end):
        report = normalize_month(settings, month)
        typer.echo(
            f"{month}: {report.rows_out}/{report.rows_in} rows kept, "
            f"time consistency {report.time_consistency:.3%} "
            f"(target {settings.validation.min_time_consistency:.1%})"
        )


@events_app.command("build")
def events_build(
    start: str | None = _START_OPTION,
    end: str | None = _END_OPTION,
) -> None:
    """Build the event log for these flight months; writes the month before and after as well."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.events.builder import build_event_log

    configure_logging("events-build")
    months = _months(start, end)
    for result in build_event_log(get_settings(), months[0], months[-1]):
        typer.echo(f"{result.month}: {result.rows} events, content hash {result.content_hash}")


@features_app.command("stats")
def features_stats(
    start: str | None = _START_OPTION,
    end: str | None = _END_OPTION,
) -> None:
    """Write the monthly statistics tables; month M uses only what was known before M."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.features.stats_job import build_stats

    configure_logging("features-stats")
    months = _months(start, end)
    for result in build_stats(get_settings(), months[0], months[-1]):
        typer.echo(f"{result.month}: {result.rows}, content hash {result.content_hash[:16]}")


@features_app.command("parity")
def features_parity(
    sim_run_id: str = typer.Option(..., "--sim-run-id", help="A finished sim run to compare."),
) -> None:
    """Compare a sim run's stored predictions (via Kafka and Postgres) with the batch backfill."""
    import json

    from cascade.common.config import get_settings
    from cascade.common.fileio import atomic_write
    from cascade.common.logs import configure_logging
    from cascade.stream.parity import run_parity

    configure_logging("parity")
    settings = get_settings()
    report = run_parity(settings, sim_run_id)
    document = {"sim_run_id": sim_run_id, "path": "kafka+postgres", **report.as_dict()}
    path = settings.reports_path / "assets" / "parity_kafka.json"
    with atomic_write(path) as temp:
        temp.write_text(json.dumps(document, indent=2), encoding="utf-8")
    typer.echo(
        f"{'PASS' if report.ok else 'FAIL'}: {report.matched_rows} of {report.batch_rows} batch "
        f"snapshots found in the stream, {len(report.only_batch)} only in batch, "
        f"{len(report.only_stream)} only in stream, "
        f"{sum(report.feature_mismatches.values())} feature values differ -> {path}"
    )
    if not report.ok:
        raise typer.Exit(code=1)


@features_app.command("backfill")
def features_backfill(
    start: str | None = _START_OPTION,
    end: str | None = _END_OPTION,
    workers: int | None = typer.Option(
        None, "--workers", help="Months in parallel. Default: features.backfill_workers."
    ),
) -> None:
    """Run the feature engine over the event log and write snapshots by departure month."""
    import json
    import time

    from cascade.common.config import get_settings
    from cascade.common.fileio import atomic_write
    from cascade.common.logs import configure_logging
    from cascade.features.backfill import backfill

    configure_logging("features-backfill")
    settings = get_settings()
    months = _months(start, end)
    began = time.perf_counter()
    results = backfill(settings, months[0], months[-1], workers)
    for result in results:
        typer.echo(
            f"{result.month}: {result.rows} snapshots in {result.seconds} s, "
            f"content hash {result.content_hash}"
        )
    report = {
        "months": [
            {"month": r.month, "rows": r.rows, "content_hash": r.content_hash, "seconds": r.seconds}
            for r in results
        ],
        "rows": sum(r.rows for r in results),
        "wall_seconds": round(time.perf_counter() - began, 1),
        "workers": workers or settings.features.backfill_workers,
    }
    path = settings.reports_path / "data" / f"backfill_{months[0]}_{months[-1]}.json"
    with atomic_write(path) as temp:
        temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(f"{report['rows']} snapshots in {report['wall_seconds']} s -> {path}")


@train_app.command("dataset")
def train_dataset() -> None:
    """Build the train, valid and test splits from the snapshots, with the manifest."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.training.dataset import build_datasets

    configure_logging("train-dataset")
    manifest = build_datasets(get_settings())
    for split, info in manifest["splits"].items():
        typer.echo(
            f"{split}: {info['rows']} rows, {info['flights']} flights, "
            f"base rate {info['base_rate']:.3f}, {info['first_departure'][:10]} to "
            f"{info['last_departure'][:10]}"
        )


@train_app.command("model")
def train_model_command(
    tune: bool | None = typer.Option(
        None, "--tune/--no-tune", help="Optuna search. Default: training.tuning.enabled."
    ),
    register: bool = typer.Option(
        True, "--register/--no-register", help="Register the model as the challenger."
    ),
) -> None:
    """Train M1 on the dataset splits, evaluate it with the baselines, register a challenger."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.training.model import train_model

    configure_logging("train-model")
    settings = get_settings()
    result = train_model(settings, tune, register)
    primary = settings.prediction.primary_horizon_min
    typer.echo((result.report / "summary.md").read_text(encoding="utf-8"))
    typer.echo(
        f"run {result.run_id}, version {result.model_version or 'not registered'}, "
        f"test PR-AUC h{primary} {result.metrics[f'test_pr_auc_h{primary}']:.4f}, "
        f"report -> {result.report}"
    )


@train_app.command("model-card")
def train_model_card(
    alias: str = typer.Option("champion", "--alias", help="Registry alias to describe."),
) -> None:
    """Regenerate docs/model_card.md from the registry (version, run, evaluation report)."""
    from cascade.common.config import get_settings
    from cascade.training.model_card import write_model_card

    typer.echo(f"model card -> {write_model_card(get_settings(), alias)}")


@train_app.command("skeleton")
def train_skeleton_command(
    month: str | None = typer.Option(None, "--month", help="YYYY-MM. Default: the sample month."),
    register: bool = typer.Option(
        True, "--register/--no-register", help="Register the model and move the champion alias."
    ),
    if_missing: bool = typer.Option(
        False, "--if-missing", help="Do nothing when a champion is already registered."
    ),
) -> None:
    """Train model v0 on one month, log it to MLflow and register it as the skeleton champion."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.training.train import champion_exists, train_skeleton

    configure_logging("train-skeleton")
    settings = get_settings()
    if if_missing and champion_exists(settings):
        typer.echo("a champion is registered already; nothing to train")
        return
    result = train_skeleton(settings, month, register=register)
    primary = settings.prediction.primary_horizon_min
    typer.echo(
        f"run {result.run_id}: {result.rows_train} train rows, {result.rows_valid} valid rows, "
        f"valid PR-AUC h{primary} {result.metrics[f'valid_pr_auc_h{primary}']:.3f} "
        f"(B0 {result.metrics[f'b0_valid_pr_auc_h{primary}']:.3f}), model version "
        f"{result.model_version or 'not registered'}"
    )


@evaluate_app.command("baselines")
def evaluate_baselines_command(
    run_id: str = typer.Option("baselines", "--run-id", help="Report folder under reports/eval/."),
    mlflow_logging: bool = typer.Option(
        True,
        "--mlflow/--no-mlflow",
        help="Also log the report to the cascade-baselines experiment.",
    ),
) -> None:
    """Fit B0 to B3 on train and evaluate them on valid and test (thresholds from valid)."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.training.evaluate import evaluate_baselines

    configure_logging("evaluate")
    directory = evaluate_baselines(get_settings(), run_id, mlflow_logging)
    typer.echo((directory / "summary.md").read_text(encoding="utf-8"))
    typer.echo(f"report -> {directory}")


@evaluate_app.command("ablations")
def evaluate_ablations(
    mlflow_logging: bool = typer.Option(
        True, "--mlflow/--no-mlflow", help="Also log the study to the cascade-ablations experiment."
    ),
) -> None:
    """Refit M1 without each feature group and report what test PR-AUC loses (05 section 5)."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.training.ablation import (
        NoChampionError,
        load_champion,
        run_ablations,
        summary_lines,
    )

    configure_logging("ablations")
    settings = get_settings()
    try:
        expected = load_champion(settings).test_pr_auc
        table = run_ablations(settings, mlflow_logging)
    except NoChampionError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    primary = settings.prediction.primary_horizon_min
    typer.echo("\n".join(summary_lines(table, expected, primary)))
    typer.echo(f"figure and tables -> {settings.reports_path / 'assets' / 'eval'}/ablations.*")


@evaluate_app.command("tail-swaps")
def evaluate_tail_swaps(
    month: str = typer.Option(None, "--month", help="Test month YYYY-MM (default: the first one)."),
    fraction: float = typer.Option(0.05, "--fraction", help="Share of flights to swap."),
    seed: int = typer.Option(None, "--seed", help="Seed of the swaps (default: project.seed)."),
) -> None:
    """Swap some tail numbers and report what the champion's test PR-AUC loses (10 section 2)."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.training.ablation import NoChampionError
    from cascade.training.tail_swaps import run_tail_swaps

    configure_logging("tail-swaps")
    settings = get_settings()
    try:
        result = run_tail_swaps(settings, month, fraction, seed)
    except (NoChampionError, FileNotFoundError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    typer.echo(
        f"{result['month']}: {result['flights_swapped']} of {result['flights_with_tail']} "
        f"flights swapped\n"
        f"PR-AUC at h={result['horizon_min']}: {result['pr_auc_original']:.4f} -> "
        f"{result['pr_auc_swapped']:.4f} ({result['delta_pr_auc']:+.4f}, 95% interval "
        f"{result['delta_low']:+.4f} to {result['delta_high']:+.4f})"
    )
    typer.echo(f"tables -> {settings.reports_path / 'assets' / 'eval'}/tail_swaps.*")


@registry_app.command("initial-gate")
def registry_initial_gate(
    version: str | None = typer.Option(
        None, "--version", help="Registered version. Default: the challenger alias."
    ),
) -> None:
    """Gate the first real model against the baselines on test (05 section 6); exit 1 on failure.

    On a pass the version becomes champion and the old champion previous. On a failure no alias
    moves: stop and report with the evaluation summary.
    """
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.training.registry import apply_initial_gate, gate_report, write_gate_report

    configure_logging("registry")
    settings = get_settings()
    decision = apply_initial_gate(settings, version)
    path = write_gate_report(settings, decision)
    typer.echo(gate_report(decision))
    typer.echo(f"decision recorded in MLflow (version and run tag gate_decision) and {path}")
    if not decision.passed:
        typer.echo("Gate failed: no alias moved. A person decides what happens next.", err=True)
        raise typer.Exit(code=1)


def _instant(text: str) -> datetime:
    """Parse an ISO instant for a command option; a date alone means 00:00 UTC."""
    from datetime import UTC, datetime

    from cascade.common.timeutils import parse_utc

    if len(text) == 10:
        return datetime.fromisoformat(text).replace(tzinfo=UTC)
    return parse_utc(text.replace("Z", "+00:00"))


_CUTOFF = typer.Option(
    ..., "--cutoff", help="What the retrain may know, e.g. 2026-07-18T12:00Z (a date = 00:00 UTC)."
)


@train_app.command("retrain-dataset")
def train_retrain_dataset(cutoff: str = _CUTOFF) -> None:
    """Build a retrain's splits for a cutoff under data/retrain/<tag>/ (07 section 6)."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.training.retrain import build_retrain_dataset

    configure_logging("train")
    plan = build_retrain_dataset(get_settings(), _instant(cutoff))
    typer.echo(" ".join(f"{k}={v}" for k, v in plan.as_dict().items()))


@train_app.command("retrain")
def train_retrain(
    cutoff: str = _CUTOFF,
    reason: str = typer.Option("manual", "--reason", help="manual, new_month or alert."),
    tune: bool = typer.Option(False, "--tune", help="Tune instead of the champion's parameters."),
    sim_run_id: str | None = typer.Option(None, "--sim-run-id", help="The run that asked."),
    skip_dataset: bool = typer.Option(
        False, "--skip-dataset", help="Use the splits retrain-dataset already built."
    ),
) -> None:
    """Retrain on the window before a cutoff and register a challenger (07 section 6)."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.training.retrain import retrain

    configure_logging("train")
    result = retrain(
        get_settings(),
        _instant(cutoff),
        reason=reason,
        tune=tune,
        sim_run_id=sim_run_id,
        build_dataset=not skip_dataset,
    )
    plan = result.plan.as_dict()
    typer.echo(
        f"challenger v{result.model_version} (run {result.run_id}): train {plan['train']}, "
        f"valid {plan['valid']}, holdout {plan['holdout_month']}"
    )
    # The last line is the version alone: the retrain DAGs read it as their XCom.
    typer.echo(str(result.model_version))


@registry_app.command("gate")
def registry_gate(
    challenger: str | None = typer.Option(
        None, "--challenger", help="Registered version. Default: the challenger alias."
    ),
    sim_run_id: str | None = typer.Option(
        None, "--sim-run-id", help="Also compare the shadow predictions of this run."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Compute the decision only: no alias, tag or record changes."
    ),
    rejected_exit_code: int = typer.Option(
        1, "--rejected-exit-code", help="Exit code of a rejection; the DAG uses 99 (skipped)."
    ),
) -> None:
    """Gate a retrained challenger against the champion on its holdout; exit 1 when rejected."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.training.promotion import apply_holdout_gate, gate_markdown

    configure_logging("registry")
    decision = apply_holdout_gate(get_settings(), challenger, sim_run_id, dry_run=dry_run)
    typer.echo(gate_markdown(decision))
    if dry_run:
        typer.echo(f"dry run: would be {decision.decision}; nothing changed")
        return
    if not decision.passed:
        typer.echo("rejected: the version stays challenger and keeps scoring in shadow", err=True)
        raise typer.Exit(code=rejected_exit_code)


@registry_app.command("promote")
def registry_promote(
    version: str = typer.Argument(..., help="The version to make champion."),
    reason: str = typer.Option("manual", "--reason", help="Recorded with the promotion."),
) -> None:
    """Make a version champion by hand (drills, human decisions); the old one becomes previous."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.training.promotion import promote

    configure_logging("registry")
    old = promote(get_settings(), version, reason)
    typer.echo(f"champion is v{version}; previous is v{old}" if old else f"champion is v{version}")


@registry_app.command("rollback")
def registry_rollback(
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show both versions only: no alias, tag or record changes."
    ),
) -> None:
    """Move champion back to previous; BentoML follows within serving.alias_poll_s."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.training.promotion import rollback

    configure_logging("registry")
    withdrawn, restored = rollback(get_settings(), dry_run=dry_run)
    if dry_run:
        typer.echo(f"dry run: would withdraw v{withdrawn} and restore v{restored}; nothing changed")
        return
    typer.echo(f"champion rolled back from v{withdrawn} to v{restored}")


@registry_app.command("aliases")
def registry_aliases() -> None:
    """Show where champion, challenger and previous point."""
    from cascade.common.config import get_settings
    from cascade.training.promotion import aliases

    for alias, version in aliases(get_settings()).items():
        typer.echo(f"{alias}: {version or '-'}")


_FEAST_MODE = typer.Option("sim", "--mode", help="Feast project: sim or live.")


def _feast_mode(mode: str) -> Literal["sim", "live"]:
    """Check a ``--mode`` value; Typer has no literal choices for an option on its own."""
    if mode == "sim":
        return "sim"
    if mode == "live":
        return "live"
    raise typer.BadParameter("--mode is sim or live")


@feast_app.command("apply")
def feast_apply(mode: str = _FEAST_MODE) -> None:
    """Register the entities, views and the what-if service (same as `feast apply`)."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.featurestore import store as fs

    configure_logging("feast")
    settings = get_settings()
    store = fs.open_store(settings, _feast_mode(mode))
    names = fs.apply(store, settings)
    typer.echo(f"{store.project}: registered {', '.join(names)}")


@feast_app.command("export-stats")
def feast_export_stats() -> None:
    """Write the Feast sources of the statistics views from the monthly tables."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.featurestore import store as fs

    configure_logging("feast")
    result = fs.export_stats(get_settings())
    typer.echo(
        f"{len(result.months)} months, {result.months[0]}..{result.months[-1]}: {result.rows}"
    )


@feast_app.command("materialize")
def feast_materialize(
    as_of: str = typer.Option(
        ..., "--as-of", help="Load the values in effect at this instant, e.g. 2026-07-15T06:00Z."
    ),
    mode: str = _FEAST_MODE,
) -> None:
    """Load the online store as of a (historical) instant: explicit dates, never wall time."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.featurestore import store as fs

    configure_logging("feast")
    settings = get_settings()
    store = fs.open_store(settings, _feast_mode(mode))
    views = fs.materialize(store, settings, _instant(as_of))
    typer.echo(f"{store.project}: loaded {', '.join(views)} as of {as_of}")


@feast_app.command("show")
def feast_show(
    airports: str = typer.Option("SFO,ORD,EWR", "--airports", help="Comma-separated IATA codes."),
    mode: str = _FEAST_MODE,
) -> None:
    """Print the latest online airport state, to check that pushes and loads arrived."""
    from cascade.common.config import get_settings
    from cascade.featurestore import store as fs

    settings = get_settings()
    store = fs.open_store(settings, _feast_mode(mode))
    codes = [code.strip().upper() for code in airports.split(",") if code.strip()]
    frame = fs.read_airport_states(store, codes)
    columns = ["airport", "event_timestamp", "fltcat", "vis_sm", "ceiling_ft", "overdue_deps_now"]
    typer.echo(frame[columns].to_string(index=False))


@replay_app.command("run")
def replay_run(
    start: str = typer.Option(..., "--start", help="Simulated start, e.g. 2026-07-15T00:00Z."),
    end: str | None = typer.Option(None, "--end", help="Simulated end. Default: start + 24 h."),
    speed: float = typer.Option(300.0, "--speed", help="Simulated seconds per wall second."),
    run_id: str | None = typer.Option(None, "--run-id", help="Run id. Default: sim-<date>-<hex>."),
    max_speed: bool = typer.Option(False, "--max-speed", help="No pacing (parity tests)."),
    drop_metar: str = typer.Option("", "--drop-metar", help="Comma list of stations to silence."),
) -> None:
    """Stream a historical window through Kafka on an accelerated clock."""
    from datetime import timedelta

    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.stream.replay_runner import run_replay

    configure_logging("replay")
    first = _instant(start)
    last = _instant(end) if end else first + timedelta(hours=24)
    if last <= first:
        raise typer.BadParameter("--end must be after --start")
    stations = frozenset(code for code in drop_metar.split(",") if code)
    sim_run_id = run_replay(
        get_settings(),
        first,
        last,
        speed,
        sim_run_id=run_id,
        max_speed=max_speed,
        drop_metar=stations,
    )
    typer.echo(sim_run_id)


@replay_app.command("stop")
def replay_stop(
    run_id: str | None = typer.Option(None, "--run-id", help="Default: the active run."),
) -> None:
    """Ask a running replay to stop; it ends with RUN_END(aborted) within seconds."""
    from cascade.common.config import get_settings
    from cascade.stream.replay_runner import request_stop

    asked = request_stop(get_settings(), run_id)
    typer.echo(f"stop requested for {asked}" if asked else "no active run")


@stream_app.command("processor")
def stream_processor() -> None:
    """Run the feature engine on the active replay and publish scoring requests."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.stream.processor import run_processor

    configure_logging("processor")
    run_processor(get_settings())


@stream_app.command("scorer")
def stream_scorer() -> None:
    """Score requests in micro-batches through BentoML and store the predictions."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.stream.scorer import run_scorer

    configure_logging("scorer")
    run_scorer(get_settings())


@stream_app.command("label-sink")
def stream_label_sink() -> None:
    """Write flights and labels from the replayed events."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.stream.label_sink import run_label_sink

    configure_logging("label-sink")
    run_label_sink(get_settings())


@stream_app.command("healthcheck")
def stream_healthcheck() -> None:
    """Exit 0 if this container's worker loop touched its heartbeat recently."""
    from cascade.common.config import get_settings
    from cascade.stream.health import heartbeat_age_s

    age = heartbeat_age_s()
    if age is None or age > get_settings().stream.heartbeat_max_age_s:
        typer.echo(f"heartbeat {'missing' if age is None else f'{age:.0f} s old'}", err=True)
        raise typer.Exit(code=1)


_SIM_RUN_IDS = typer.Option(None, "--sim-run-id", help="A run to monitor; repeat for several.")


@monitor_app.command("run")
def monitor_run(
    sim_run_id: list[str] | None = _SIM_RUN_IDS,
    all_active: bool = typer.Option(
        False, "--all-active", help="Every run not ended, or ended within the grace period."
    ),
    force: bool = typer.Option(False, "--force", help="Recompute windows already written."),
) -> None:
    """One monitoring pass: quality and drift of closed windows, performance of complete ones."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.monitoring.runtime import production_job

    if bool(sim_run_id) == all_active:
        raise typer.BadParameter("give --sim-run-id or --all-active, not both or neither")
    configure_logging("monitor")
    summaries = production_job(get_settings()).run(sim_run_id or None, force=force)
    if not summaries:
        typer.echo("no run to monitor")
    for summary in summaries:
        waiting = ", ".join(
            f"{key} {share:.0%}" for key, share in summary.waiting_for_labels.items()
        )
        typer.echo(
            f"{summary.sim_run_id} at {summary.sim_now:%Y-%m-%d %H:%M}Z: "
            f"{len(summary.quality_windows)} quality, "
            f"{len(summary.performance_windows)} performance window(s) written"
            + (f"; waiting for labels: {waiting}" if waiting else "")
        )
        for error in summary.errors:
            typer.echo(f"  error {error}", err=True)
    if any(summary.errors for summary in summaries):
        raise typer.Exit(code=1)


@monitor_app.command("calibrate")
def monitor_calibrate(
    version: str = typer.Option(..., "--version", help="Registered version of the model."),
) -> None:
    """Fit a version's alert calibration on the test split and store it with its MLflow run."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.monitoring.calibration import calibrate_version

    configure_logging("monitor")
    calibration = calibrate_version(get_settings(), version)
    if calibration is None:
        typer.echo(f"version {version}: too few usable test days, nothing stored", err=True)
        raise typer.Exit(code=1)
    thresholds = ", ".join(f"{k} {v:.3f}" for k, v in calibration.drift_thresholds.items())
    typer.echo(
        f"version {version}: {calibration.windows} days; expected PR-AUC = "
        f"{calibration.pr_auc_intercept:.3f} + {calibration.pr_auc_slope:.3f} x base rate "
        f"(residual sd {calibration.pr_auc_residual_sd:.3f}); drift thresholds: {thresholds}"
    )


_ALERT_IDS = typer.Argument(None, help="Alert ids from cascade.alerts; none means every open one.")


@monitor_app.command("ack")
def monitor_ack(
    alert_id: list[int] | None = _ALERT_IDS,
    every: bool = typer.Option(False, "--all", help="Acknowledge every open alert."),
) -> None:
    """Acknowledge alerts, so they leave the dashboard's open-alert count."""
    from cascade.common.config import get_settings
    from cascade.common.db import connect
    from cascade.monitoring.store import acknowledge

    if bool(alert_id) == every:
        raise typer.BadParameter("give alert ids or --all, not both or neither")
    with connect(get_settings().postgres) as connection:
        count = acknowledge(connection, None if every else alert_id)
    typer.echo(f"{count} alert(s) acknowledged")


@monitor_app.command("serve")
def monitor_serve() -> None:
    """Run the monitor service: a pass every monitoring.run_interval_s, /healthz and /metrics."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.monitoring.service import serve

    configure_logging("monitor")
    serve(get_settings())


@demo_app.command("skeleton")
def demo_skeleton(
    start: str = typer.Option(
        "2026-07-15T10:00Z", "--start", help="Simulated start of the replay."
    ),
    hours: float = typer.Option(6.0, "--hours", help="Simulated hours to replay."),
    speed: float = typer.Option(300.0, "--speed", help="Simulated seconds per wall second."),
) -> None:
    """Replay a window through the running stack, then measure trigger-to-visible latency."""
    import json
    from datetime import timedelta

    from cascade.common.config import get_settings
    from cascade.common.fileio import atomic_write
    from cascade.common.logs import configure_logging
    from cascade.stream.latency import THRESHOLD_S, measure, wait_until_drained
    from cascade.stream.replay_runner import run_replay

    configure_logging("demo-skeleton", level="WARNING")
    settings = get_settings()
    first = _instant(start)
    sim_run_id = run_replay(settings, first, first + timedelta(hours=hours), speed)
    count = wait_until_drained(settings, sim_run_id, quiet_s=5.0, timeout_s=120.0)
    result = measure(settings, sim_run_id)
    path = settings.reports_path / "assets" / "skeleton_latency.json"
    with atomic_write(path) as temp:
        temp.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    typer.echo(f"run {sim_run_id}: {count} predictions stored")
    typer.echo(
        f"trigger to visible: p50 {result['p50_s']} s, p95 {result['p95_s']} s, "
        f"max {result['max_s']} s; {result['share_within_5s']:.1%} within {THRESHOLD_S:g} s"
    )
    typer.echo("dashboard: http://localhost:8501   predictions: cascade.predictions in Postgres")
    if result["max_s"] > THRESHOLD_S:
        raise typer.Exit(code=1)


@demo_app.command("days")
def demo_days() -> None:
    """Rank the replay days by hub weather and the delay it caused (09 section 2)."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.reporting.demo_days import find_demo_days

    configure_logging("demo-days", level="WARNING")
    ranked, path = find_demo_days(get_settings())
    typer.echo(path.read_text(encoding="utf-8"))
    typer.echo(f"all {len(ranked)} days -> {path.with_suffix('.csv')}")


@demo_app.command("run")
def demo_run(
    day: str | None = typer.Option(None, "--day", help="YYYY-MM-DD. Default: the best demo day."),
    hours: float = typer.Option(18.0, "--hours", help="Simulated hours, from 05:00 at the hub."),
    speed: float = typer.Option(300.0, "--speed", help="Simulated seconds per wall second."),
    check_only: bool = typer.Option(False, "--check-only", help="Stop after the checks."),
) -> None:
    """Check everything the demo shows, then replay the demo day; exit 1 if a check fails."""
    from datetime import timedelta

    from cascade.common.config import get_settings
    from cascade.common.health import format_results, run_checks
    from cascade.common.logs import configure_logging
    from cascade.stream.demo import DemoDayError, choose_day, demo_checks, script_lines
    from cascade.stream.latency import wait_until_drained
    from cascade.stream.replay_runner import run_replay

    configure_logging("demo", level="WARNING")
    settings = get_settings()
    try:
        chosen = choose_day(settings, day)
    except DemoDayError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    end = chosen.start + timedelta(hours=hours)
    results = run_checks(demo_checks(settings, chosen.start, end), settings)
    typer.echo(format_results(results))
    if not all(result.ok for result in results):
        typer.echo("fix the failed checks first (make up-stream starts the stack)", err=True)
        raise typer.Exit(code=1)
    typer.echo("\n".join(script_lines(settings, chosen, end, speed)))
    if check_only:
        return
    sim_run_id = run_replay(settings, chosen.start, end, speed)
    count = wait_until_drained(settings, sim_run_id, quiet_s=5.0, timeout_s=120.0)
    typer.echo(f"{sim_run_id}: {count} predictions stored")


@report_app.command("assets")
def report_assets() -> None:
    """Write the report assets and their MANIFEST.md; name the measured ones still missing."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.reporting.assets import MEASURED, build_assets, missing_assets

    configure_logging("report-assets", level="WARNING")
    settings = get_settings()
    entries = build_assets(settings)
    assets = settings.reports_path / "assets"
    typer.echo(f"{len(entries)} assets in {assets}")
    for name in missing_assets(assets):
        typer.echo(f"not written yet: {name}, {MEASURED[name]}")


def _report_verdicts(results: list, failed: list[str]) -> None:  # type: ignore[type-arg]
    """Print failed rules of one partition and remember critical ones."""
    for result in results:
        if not result.success:
            typer.echo(
                f"  {result.level:<10} {result.rule}: {result.unexpected_count} of "
                f"{result.element_count} ({result.description})"
            )
            if result.level == "critical":
                failed.append(f"{result.partition} {result.rule}")


@validate_app.command("flights")
def validate_flights_command(
    start: str | None = _START_OPTION,
    end: str | None = _END_OPTION,
) -> None:
    """Run bts_processed again on processed months, read-only; exit 1 on a critical failure."""
    import pandas as pd

    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.normalize.flights import processed_path
    from cascade.validate.datasets import validate_flights, write_results

    configure_logging("validate-flights", level="WARNING")
    settings = get_settings()
    revalidation = settings.reports_path / "data" / "revalidation"
    failed: list[str] = []
    for month in _months(start, end):
        path = processed_path(settings.data_path, month)
        if not path.is_file():
            typer.echo(f"{month}: not processed")
            failed.append(f"{month} missing")
            continue
        verdict = validate_flights(settings, pd.read_parquet(path), month)
        write_results(revalidation, verdict.results)
        typer.echo(
            f"{month}: {sum(r.success for r in verdict.results)}/{len(verdict.results)} "
            "rules passed"
        )
        _report_verdicts(verdict.results, failed)
    if failed:
        raise typer.Exit(code=1)


@validate_app.command("metar")
def validate_metar_command(
    start: str | None = _START_OPTION,
    end: str | None = _END_OPTION,
) -> None:
    """Run metar_processed again on processed years, read-only; exit 1 on a critical failure."""
    import pandas as pd

    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.normalize.metar import processed_path
    from cascade.validate.datasets import validate_metar, write_results

    configure_logging("validate-metar", level="WARNING")
    settings = get_settings()
    revalidation = settings.reports_path / "data" / "revalidation"
    failed: list[str] = []
    for year in sorted({int(month[:4]) for month in _months(start, end)}):
        verdict = validate_metar(
            settings, pd.read_parquet(processed_path(settings.data_path, year)), year
        )
        write_results(revalidation, verdict.results)
        typer.echo(
            f"{year}: {sum(r.success for r in verdict.results)}/{len(verdict.results)} rules passed"
        )
        _report_verdicts(verdict.results, failed)
    if failed:
        raise typer.Exit(code=1)


@report_app.command("data")
def report_data() -> None:
    """Write the full-window data report: rows, base rates, weather, missingness, METAR counts."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.reporting.data_report import build_data_report

    configure_logging("report-data", level="WARNING")
    settings = get_settings()
    entries = build_data_report(settings)
    typer.echo(f"{len(entries)} data report files in {settings.reports_path / 'assets' / 'data'}")


@report_app.command("drill")
def report_drill(
    drill: str = typer.Option(..., "--drill", help="A, B or C (07 §8)."),
    sim_run_id: str = typer.Option(..., "--sim-run-id", help="The drill's simulation run."),
    airflow: bool = typer.Option(
        True, "--airflow/--no-airflow", help="Add the retrains its alerts started (Airflow API)."
    ),
    note: str = typer.Option("", "--note", help="One line for the log."),
) -> None:
    """Write a drill's log from its sim run: alerts, window metrics, a figure, retrains started."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.monitoring.airflow import AirflowClient
    from cascade.reporting.drills import drill_log

    configure_logging("report-drill", level="WARNING")
    settings = get_settings()
    client = AirflowClient.from_settings(settings) if airflow else None
    try:
        paths = drill_log(settings, drill.upper(), sim_run_id, client, note)
    finally:
        if client is not None:
            client.close()
    for path in paths:
        typer.echo(str(path))


@report_app.command("drill-d")
def report_drill_d(
    monthly_run: str = typer.Option(
        ..., "--monthly-run", help="Run id of cascade_ingest_bts_monthly that built the month."
    ),
    retrain_run: str = typer.Option(
        ..., "--retrain-run", help="Run id of cascade_train_challenger it triggered."
    ),
    challenger: str = typer.Option(
        ..., "--challenger", help="The version that retrain registered."
    ),
    note: str = typer.Option("", "--note", help="One line for the log, e.g. a human decision."),
) -> None:
    """Write Drill D's log (07 §8): runs and task times from Airflow, volume, a dry-run gate."""
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.monitoring.airflow import AirflowClient
    from cascade.reporting.drills import drill_d

    configure_logging("report-drill", level="WARNING")
    settings = get_settings()
    client = AirflowClient.from_settings(settings)
    try:
        paths = drill_d(settings, client, monthly_run, retrain_run, challenger, note)
    finally:
        client.close()
    for path in paths:
        typer.echo(str(path))


@kafka_app.command("create-topics")
def kafka_create_topics() -> None:
    """Make the broker match the config: create what is missing, align retention.

    Safe to run again. A partition mismatch fails and changes nothing.
    """
    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging, get_logger
    from cascade.events.topics import TopicError, create_topics

    configure_logging("kafka-init")
    log = get_logger(__name__)
    try:
        results = create_topics(get_settings())
    except TopicError as error:
        log.error("kafka.create_topics_failed", error=str(error))
        raise typer.Exit(code=1) from error
    for result in results:
        log.info("kafka.topic_ready", topic=result.name, action=result.action)


@kafka_app.command("list-topics")
def kafka_list_topics() -> None:
    """Print the partitions and retention of every topic on the broker."""
    from cascade.common.config import get_settings
    from cascade.events.topics import TopicError, list_topics

    try:
        states = list_topics(get_settings())
    except TopicError as error:
        typer.echo(f"Cannot list topics: {error}", err=True)
        raise typer.Exit(code=1) from error
    width = max([len("TOPIC"), *(len(name) for name in states)])
    typer.echo(f"{'TOPIC':<{width}}  PARTITIONS  RETENTION_MS")
    for state in states.values():
        typer.echo(f"{state.name:<{width}}  {state.partitions:<10}  {state.retention_ms}")


@check_app.command("core")
def check_core(
    no_docker: bool = typer.Option(
        False,
        "--no-docker",
        help="Skip the check that asks docker compose, for use inside a container.",
    ),
) -> None:
    """Prove that the core services work; exits 1 if any check fails."""
    import sys

    from cascade.common.config import get_settings
    from cascade.common.health import core_checks, format_results, run_checks
    from cascade.common.logs import configure_logging

    # The table is this command's whole output. A failing check already puts its reason there, so a
    # library's own lines would only repeat it, and they would get in the way of reading the table.
    configure_logging("check-core", level="CRITICAL", stream=sys.stderr)
    results = run_checks(core_checks(include_docker=not no_docker), get_settings())
    typer.echo(format_results(results))
    if not all(result.ok for result in results):
        raise typer.Exit(code=1)
