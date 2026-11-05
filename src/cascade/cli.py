"""The ``cascade`` command line: one entry point for pipelines, services and operations.

Makefile targets, Airflow DAGs and container commands all call this CLI, so each job has a single
way to run wherever it runs. That means this module is imported by every image, including ones
with only the base dependencies. Heavy libraries (pandas, LightGBM, MLflow, ...) must therefore
never be imported at module level here. A command imports what it needs inside its own function,
which keeps ``cascade --help`` working everywhere and fast.

Each group's help text names the task in the task list that delivers its commands. Until then a
group holds no commands and prints its help.
"""

import typer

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
kafka_app = _group("kafka", "Create the Kafka topics named in the config. Delivered by T0.3.")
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
    "evaluate", "Evaluate a run against baselines, per horizon and per slice. Delivered by T3.7."
)
registry_app = _group(
    "registry", "Apply the promotion gate, promote a version or roll back. Delivered by T5.5."
)
replay_app = _group(
    "replay", "Stream a historical window through Kafka on an accelerated clock. Delivered by T1.8."
)
stream_app = _group(
    "stream",
    "Run the processor, scorer and label sink workers. Delivered by T1.8; hardened by T4.1, T4.3.",
)
live_app = _group(
    "live", "Poll current METAR and FAA NAS status; no live flight data. Delivered by T7.2."
)
monitor_app = _group(
    "monitor", "Run a pass of performance, drift and data-quality checks. Delivered by T5.2."
)
report_app = _group(
    "report", "Export data and evaluation figures, tables and metrics. Delivered by T2.5 and T6.1."
)
demo_app = _group("demo", "Run the skeleton demo and the scripted demo. Delivered by T1.10, T7.11.")
