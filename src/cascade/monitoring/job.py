"""The monitor job: ``cascade monitor run --sim-run-id ID | --all-active`` (chapter 07 §4).

One pass looks at each sim run, works out which of its windows are closed or complete on the
run's own simulated clock, and computes only what is missing. Two window lengths are used, as the
human decided on 2026-11-08 after the measurements in project notes:

* **quality** on short windows (``monitoring.window_hours``, 6 h), as soon as one closes: stale
  METAR share, missing rate per feature, dead letters. A broken weather feed shows within hours.
* **drift** on daily windows (``report_window_hours``, from 08:00 UTC), as soon as one closes:
  feature drift against the serving model's reference sample with its calibrated thresholds,
  and PSI of ``p_del15``. A day holds the whole diurnal cycle, as the reference does, so only
  days the run replays from start to end are compared; a replay from 13:00 has none on day one.
* **performance** on the same daily windows, once complete (labels due and present for enough
  flights): metrics per model and slice, the PR-AUC the champion's calibration expects for the
  day's base rate, and the base-rate shift.

Everything a pass writes is a pure function of the stored rows, the model's reference and the
config, and every write replaces the window's earlier rows, so passes can repeat freely: the
monitor service runs one every ``monitoring.run_interval_s`` wall seconds during a replay, and
Airflow runs one every hour.

The job talks to the world only through ``MonitorStore`` and ``MonitorDeps``, which keeps it
testable without Postgres, MLflow, Kafka or MinIO.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any, Protocol

import pandas as pd

from cascade.common.config import Settings
from cascade.common.logs import get_logger
from cascade.common.timeutils import to_iso_utc, utc_now
from cascade.features.schema import FEATURE_NAMES
from cascade.monitoring import catalog
from cascade.monitoring.alerts import ACTION_RETRAIN, PERFORMANCE_DROP, Alert, evaluate_rules
from cascade.monitoring.drift import DriftResult, feature_drift, psi
from cascade.monitoring.performance import MetricValue, label_counts, window_performance
from cascade.monitoring.quality import METAR_AGE_FEATURE, LetterInfo, dead_letter_values
from cascade.monitoring.reference import ModelReference
from cascade.monitoring.sampling import Reservoir, stable_seed
from cascade.monitoring.store import DRIFT, PERFORMANCE, QUALITY
from cascade.monitoring.windows import Window, label_share, windows_between
from cascade.stream.sim_runs import ABORTED, FINISHED, SimRun, run_clock

log = get_logger(__name__)

ENDED_STATUSES = (FINISHED, ABORTED)
TRIGGER_FAILED = "trigger_failed"
TIME_SLICE = catalog.slice_name("trigger", "time")


class MonitorStore(Protocol):
    """What the job reads and writes; ``cascade.monitoring.runtime.PostgresStore`` in production."""

    def runs(self, sim_run_ids: Sequence[str] | None) -> list[SimRun]:
        """The named runs, or the active ones (``None``)."""

    def done_windows(self, sim_run_id: str, family: str) -> set[datetime]:
        """Window starts that already hold the family."""

    def window_rows(self, sim_run_id: str, window: Window) -> pd.DataFrame:
        """Predictions of the window joined with flights and labels."""

    def champion_requests(
        self, sim_run_id: str, window: Window
    ) -> Iterator[tuple[dict[str, Any], float | None, str, str]]:
        """Stream the champion's requests of the window."""

    def write_family(
        self, sim_run_id: str, window: Window, family: str, values: Sequence[MetricValue]
    ) -> int:
        """Replace the family's rows for the window."""

    def write_drift_report(
        self,
        sim_run_id: str,
        window: Window,
        *,
        model_version: str,
        share_drifted: float,
        features: dict[str, dict[str, Any]],
        report_uri: str | None,
    ) -> None:
        """Replace the window's drift report row."""

    def rule_metrics(self, sim_run_id: str) -> pd.DataFrame:
        """The window numbers the alert rules read."""

    def record_alert(self, alert: Alert) -> int | None:
        """Store an alert unless its key exists; the new id, or ``None``."""

    def set_alert_action(self, alert_id: int, action: str) -> None:
        """Record what was done about an alert."""

    def alerts_with_action(
        self, sim_run_id: str, actions: Sequence[str]
    ) -> list[tuple[int, str, str, str, str, dict[str, Any]]]:
        """The run's alerts whose action is still to be done."""


def _no_airflow(alert: Alert) -> str:
    raise RuntimeError("no Airflow client configured")


@dataclass(frozen=True)
class MonitorDeps:
    """The job's other outside effects, injectable for tests."""

    reference: Callable[[str], ModelReference]
    dead_letters: Callable[[], list[LetterInfo]] = list
    save_report: Callable[[str, Window, DriftResult], str | None] = lambda run, window, drift: None
    trigger_retrain: Callable[[Alert], str] = _no_airflow
    now: Callable[[], datetime] = utc_now


@dataclass
class RunSummary:
    """What one pass did for one run."""

    sim_run_id: str
    sim_now: datetime
    quality_windows: list[str] = field(default_factory=list)
    drift_windows: list[str] = field(default_factory=list)
    performance_windows: list[str] = field(default_factory=list)
    waiting_for_labels: dict[str, float] = field(default_factory=dict)
    partial_windows: list[str] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    retrains: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def covers(run: SimRun, window: Window) -> bool:
    """Whether the run replays the whole window (a run without an end covers what follows)."""
    return window.start >= run.sim_start and (run.sim_end is None or window.end <= run.sim_end)


# --- One pass over a window's requests ----------------------------------------------------------


@dataclass
class RequestTally:
    """One pass over a window's champion requests: counts plus the seeded drift sample."""

    names: Sequence[str]
    reservoir: Reservoir[dict[str, Any]]
    max_age_min: float
    n: int = 0
    stale: int = 0
    nulls: Counter[str] = field(default_factory=Counter)
    scores: list[float] = field(default_factory=list)
    versions: Counter[str] = field(default_factory=Counter)

    def add(
        self, features: dict[str, Any], p_del15: float | None, version: str, trigger: str
    ) -> None:
        """Count one request; time-trigger requests also go to the drift sample."""
        self.n += 1
        self.versions[version] += 1
        for name in self.names:
            if features.get(name) is None:
                self.nulls[name] += 1
        age = features.get(METAR_AGE_FEATURE)
        if age is None or float(age) > self.max_age_min:
            self.stale += 1
        if trigger.startswith("time:"):
            # The reference and the calibration hold time-trigger snapshots only, so only those
            # are compared: an event re-score exists because something already went wrong.
            self.reservoir.add(features)
            if p_del15 is not None:
                self.scores.append(float(p_del15))

    def frame(self) -> pd.DataFrame:
        """The drift sample as a frame, every feature a column."""
        return pd.DataFrame(self.reservoir.items, columns=list(self.names))

    @property
    def champion_version(self) -> str | None:
        """The version that answered most of the window's requests."""
        return self.versions.most_common(1)[0][0] if self.versions else None


def tally_requests(
    rows: Iterable[tuple[dict[str, Any], float | None, str, str]],
    sample_rows: int,
    seed: int,
    max_age_min: float,
) -> RequestTally:
    """Count the window's requests and draw its drift sample in one pass."""
    tally = RequestTally(FEATURE_NAMES, Reservoir(sample_rows, seed), max_age_min)
    for features, p_del15, version, trigger in rows:
        tally.add(features, p_del15, version, trigger)
    return tally


def quality_from_tally(tally: RequestTally) -> list[MetricValue]:
    """``n_predictions``, ``stale_metar_share`` and the missing rate of every feature."""
    out = [MetricValue(catalog.N_PREDICTIONS, catalog.SLICE_ALL, float(tally.n))]
    if tally.n == 0:
        return out
    out.append(MetricValue(catalog.STALE_METAR_SHARE, catalog.SLICE_ALL, tally.stale / tally.n))
    out += [
        MetricValue(
            catalog.MISSING_RATE, catalog.slice_name("feature", name), tally.nulls[name] / tally.n
        )
        for name in tally.names
    ]
    return out


def expected_values(
    values: Sequence[MetricValue], references: Callable[[str], ModelReference | None]
) -> list[MetricValue]:
    """``pr_auc_expected`` for every calibrated model's time-trigger slice of the window."""
    out = []
    for value in values:
        if value.metric != catalog.BASE_RATE or value.slice != TIME_SLICE:
            continue
        reference = references(value.model_version) if value.model_version else None
        if reference is None or reference.calibration is None:
            continue
        out.append(
            MetricValue(
                catalog.PR_AUC_EXPECTED,
                TIME_SLICE,
                reference.calibration.expected_pr_auc(value.value),
                value.model_alias,
                value.model_version,
            )
        )
    return out


# --- The pass -----------------------------------------------------------------------------------


class MonitorJob:
    """Runs passes over sim runs with one store, one set of deps and one config."""

    def __init__(self, settings: Settings, store: MonitorStore, deps: MonitorDeps) -> None:
        self.settings = settings
        self.store = store
        self.deps = deps
        self._references: dict[str, ModelReference] = {}

    def reference(self, version: str) -> ModelReference:
        """A version's reference; kept in memory once it has its calibration.

        An uncalibrated one is asked for again on the next pass, so ``cascade monitor calibrate``
        reaches a running monitor without a restart.
        """
        cached = self._references.get(version)
        if cached is not None:
            return cached
        found = self.deps.reference(version)
        if found.calibration is not None:
            self._references[version] = found
        return found

    def _reference_or_none(self, version: str) -> ModelReference | None:
        try:
            return self.reference(version)
        except Exception as error:
            log.warning("monitor.reference_unavailable", model_version=version, error=str(error))
            return None

    def run(
        self, sim_run_ids: Sequence[str] | None = None, force: bool = False
    ) -> list[RunSummary]:
        """One pass over the named runs, or over the active ones."""
        letters: list[LetterInfo] | None = None
        summaries = []
        for run in self.store.runs(sim_run_ids):
            if letters is None:
                letters = self._letters()
            summaries.append(self.run_one(run, letters, force=force))
        return summaries

    def _letters(self) -> list[LetterInfo]:
        try:
            return self.deps.dead_letters()
        except Exception as error:
            log.warning("monitor.dlq_unreadable", error=str(error)[:300])
            return []

    def windows(self, run: SimRun, sim_now: datetime, hours: int) -> list[Window]:
        """The run's windows of one length up to its clock."""
        offset = self.settings.monitoring.window_offset_hours
        return list(windows_between(run.sim_start, sim_now, hours, offset))

    def run_one(self, run: SimRun, letters: list[LetterInfo], force: bool = False) -> RunSummary:
        """Bring one run's windows up to date."""
        config = self.settings.monitoring
        sim_now = run_clock(run, self.deps.now())
        ended = run.status in ENDED_STATUSES
        summary = RunSummary(run.sim_run_id, sim_now)
        done: dict[str, set[datetime]] = {
            family: set() if force else self.store.done_windows(run.sim_run_id, family)
            for family in (QUALITY, DRIFT, PERFORMANCE)
        }
        due = timedelta(minutes=self.settings.prediction.scoring_window_min)

        def attempt(window: Window, step: Callable[[Window], None]) -> None:
            try:
                step(window)
            except Exception as error:  # one bad window must not stop the others
                log.exception("monitor.window_failed", sim_run_id=run.sim_run_id, window=window.key)
                summary.errors.append(f"{window.key}: {type(error).__name__}: {error}"[:500])

        def quality(window: Window) -> None:
            self._quality(run, window, letters)
            summary.quality_windows.append(window.key)

        def drift(window: Window) -> None:
            self._drift(run, window)
            summary.drift_windows.append(window.key)

        def performance(window: Window) -> None:
            share = self._performance(run, window)
            if share is None:
                summary.performance_windows.append(window.key)
            else:
                summary.waiting_for_labels[window.key] = share

        for window in self.windows(run, sim_now, config.window_hours):
            if (window.is_closed(sim_now) or ended) and window.start not in done[QUALITY]:
                attempt(window, quality)
        for window in self.windows(run, sim_now, config.report_window_hours):
            if not covers(run, window):
                # A part of a day compares part of the diurnal cycle with a whole-day reference:
                # it would read as drift, and as a PR-AUC drop or gain, on every run.
                summary.partial_windows.append(window.key)
                continue
            if window.is_closed(sim_now) and window.start not in done[DRIFT]:
                attempt(window, drift)
            if sim_now >= window.end + due and window.start not in done[PERFORMANCE]:
                attempt(window, performance)
        try:
            self._alerts(run, sim_now, summary)
        except Exception as error:
            log.exception("monitor.alerts_failed", sim_run_id=run.sim_run_id)
            summary.errors.append(f"alerts: {type(error).__name__}: {error}"[:500])
        log.info(
            "monitor.run_done",
            sim_run_id=run.sim_run_id,
            sim_now=sim_now.isoformat(),
            quality=len(summary.quality_windows),
            drift=len(summary.drift_windows),
            performance=len(summary.performance_windows),
            waiting=len(summary.waiting_for_labels),
            alerts=len(summary.alerts),
            errors=len(summary.errors),
        )
        return summary

    def _alerts(self, run: SimRun, sim_now: datetime, summary: RunSummary) -> None:
        """Raise the run's new alerts, then do the retrainings still outstanding.

        A PerformanceDrop is stored first and acted on second, from the store: a trigger that
        failed (Airflow down) is tried again on every pass until it succeeds, under one DAG run
        id, so a crash between the two steps can neither lose a retraining nor start two.
        """
        metrics = self.store.rule_metrics(run.sim_run_id)
        for alert in evaluate_rules(metrics, run.sim_run_id, self.settings):
            if alert.rule == PERFORMANCE_DROP:
                alert = replace(alert, payload={**alert.payload, "cutoff": to_iso_utc(sim_now)})
            if self.store.record_alert(alert) is not None:
                summary.alerts.append(alert.rule)
                log.warning(
                    "monitor.alert",
                    sim_run_id=run.sim_run_id,
                    rule=alert.rule,
                    severity=alert.severity,
                    message=alert.message,
                )
        pending = self.store.alerts_with_action(
            run.sim_run_id, [ACTION_RETRAIN, f"{TRIGGER_FAILED}*"]
        )
        for alert_id, rule, severity, message, _, payload in pending:
            alert = Alert(
                rule=rule,
                severity=severity,
                message=message,
                action=ACTION_RETRAIN,
                dedupe_key=str(payload.get("dedupe_key")),
                sim_run_id=run.sim_run_id,
                payload=payload,
            )
            try:
                run_id = self.deps.trigger_retrain(alert)
            except Exception as error:
                log.warning("monitor.retrain_not_triggered", alert_id=alert_id, error=str(error))
                self.store.set_alert_action(alert_id, f"{TRIGGER_FAILED}: {error}"[:500])
                continue
            dag = self.settings.airflow.retrain_dag_id
            self.store.set_alert_action(alert_id, f"airflow:{dag}:{run_id}")
            summary.retrains.append(run_id)
            log.info("monitor.retrain_triggered", alert_id=alert_id, dag_run_id=run_id)

    def _tally(self, run: SimRun, window: Window) -> RequestTally:
        return tally_requests(
            self.store.champion_requests(run.sim_run_id, window),
            self.settings.monitoring.current_sample_rows,
            stable_seed(self.settings.project.seed, run.sim_run_id, window.key),
            self.settings.features.metar_max_age_min,
        )

    def _quality(self, run: SimRun, window: Window, letters: list[LetterInfo]) -> None:
        tally = self._tally(run, window)
        values = quality_from_tally(tally) + dead_letter_values(letters, run.sim_run_id, window)
        self.store.write_family(run.sim_run_id, window, QUALITY, values)

    def _drift(self, run: SimRun, window: Window) -> None:
        config = self.settings.monitoring
        tally = self._tally(run, window)
        version = tally.champion_version
        sample_size = len(tally.reservoir.items)
        if version is None or sample_size == 0:
            empty = [MetricValue(catalog.N_DRIFT_SAMPLE, catalog.SLICE_ALL, 0.0)]
            self.store.write_family(run.sim_run_id, window, DRIFT, empty)
            return
        reference = self.reference(version)
        calibration = reference.calibration
        if calibration is None:
            log.warning("monitor.drift_uncalibrated", model_version=version, window=window.key)
        drift = feature_drift(
            current=tally.frame(),
            reference=reference.sample,
            columns=list(config.drift_features),
            drift_share=config.alerts.drift_share_warn,
            methods=calibration.drift_methods if calibration else None,
            thresholds=calibration.drift_thresholds if calibration else None,
        )
        champion = self.settings.registry.champion_alias
        score_psi = psi(
            reference.sample["p_del15"].to_numpy(),
            pd.Series(tally.scores, dtype=float).to_numpy(),
            bins=config.psi_bins,
        )
        values = [
            MetricValue(catalog.N_DRIFT_SAMPLE, catalog.SLICE_ALL, float(sample_size)),
            MetricValue(
                catalog.SHARE_DRIFTED, catalog.SLICE_ALL, drift.share_drifted, champion, version
            ),
            MetricValue(catalog.PSI_P_DEL15, catalog.SLICE_ALL, score_psi, champion, version),
        ]
        uri = None
        try:
            uri = self.deps.save_report(run.sim_run_id, window, drift)
        except Exception as error:
            log.warning("monitor.report_not_saved", window=window.key, error=str(error)[:300])
        self.store.write_drift_report(
            run.sim_run_id,
            window,
            model_version=version,
            share_drifted=drift.share_drifted,
            features=drift.features,
            report_uri=uri,
        )
        self.store.write_family(run.sim_run_id, window, DRIFT, values)

    def _performance(self, run: SimRun, window: Window) -> float | None:
        """Write the window's performance; return its label share instead if labels are short."""
        config = self.settings.monitoring
        frame = self.store.window_rows(run.sim_run_id, window)
        flights, labelled = label_counts(frame)
        share = label_share(flights, labelled)
        if share < config.label_completeness or flights == 0:
            return share
        values = window_performance(
            frame,
            hubs=self.settings.scope.hubs,
            primary_horizon_min=self.settings.prediction.primary_horizon_min,
            delay_clip_min=self.settings.training.delay_clip_min,
            top_share=self.settings.dashboard.alert_budget_share,
        )
        values += expected_values(values, self._reference_or_none)
        champion = self.settings.registry.champion_alias
        champion_rows = frame.loc[frame["model_alias"] == champion, "model_version"]
        if len(champion_rows):
            version = str(champion_rows.mode().iloc[0])
            base = next(
                (
                    v.value
                    for v in values
                    if v.metric == catalog.BASE_RATE
                    and v.slice == TIME_SLICE
                    and v.model_alias == champion
                    and v.model_version == version
                ),
                math.nan,
            )
            reference = self._reference_or_none(version)
            if reference is not None:
                values.append(
                    MetricValue(
                        catalog.BASE_RATE_SHIFT,
                        TIME_SLICE,
                        abs(base - reference.base_rate),
                        champion,
                        version,
                    )
                )
        self.store.write_family(run.sim_run_id, window, PERFORMANCE, values)
        return None
