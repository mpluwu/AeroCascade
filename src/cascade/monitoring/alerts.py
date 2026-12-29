"""The alert rules of chapter 07 §5 that the monitor owns, and the Alertmanager webhook payload.

Four rules read the monitor's own windows of simulated time, which Prometheus cannot see:

* **PerformanceDrop** (crit, daily): the champion's PR-AUC on time triggers is more than
  ``pr_auc_drop`` below the PR-AUC its calibration expects for the day's base rate, on
  ``consecutive_windows`` adjacent days of one model version. Action: start the Airflow DAG
  ``cascade_retrain_on_alert``.
* **FeatureDrift** (warn, daily): share drifted >= ``drift_share_warn``. Human review only.
* **StaleWeather** (warn, 6 h): stale METAR share > ``stale_metar_share``. A data-pipeline issue.
* **BaseRateShift** (info, daily): |base rate - test base rate| > ``base_rate_shift_abs``.
  Annotates the boards.

The other four (latency, scorer errors, consumer lag, model loads) are Prometheus rules
(``infra/prometheus/rules/cascade.yml``) and arrive through Alertmanager's webhook, parsed here.

Every alert carries a ``dedupe_key`` that names what it is about, and the store writes a key
once, so a pass that runs again, or Alertmanager resending a group, never doubles a row or an
action. PerformanceDrop's key is the run and the model version: one retraining per stale model,
not one per further bad day while the retraining runs.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from cascade.common.config import Settings
from cascade.common.timeutils import to_iso_utc
from cascade.monitoring import catalog

PERFORMANCE_DROP = "PerformanceDrop"
FEATURE_DRIFT = "FeatureDrift"
STALE_WEATHER = "StaleWeather"
BASE_RATE_SHIFT = "BaseRateShift"

ACTION_RETRAIN = "trigger_retrain"
ACTION_REVIEW = "human_review"
ACTION_PIPELINE = "check_data_pipeline"
ACTION_ANNOTATE = "annotate"
ACTION_RECORD = "recorded"
TRIGGER_FAILED = "trigger_failed"  # replaces a retrain action that Airflow did not accept

TIME_SLICE = catalog.slice_name("trigger", "time")


@dataclass(frozen=True)
class Alert:
    """One row for ``cascade.alerts``."""

    rule: str
    severity: str
    message: str
    action: str
    dedupe_key: str
    sim_run_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    acknowledged: bool = False

    def payload_json(self) -> str:
        """The payload with the dedupe key, as stored."""
        return json.dumps(
            {**self.payload, "dedupe_key": self.dedupe_key}, sort_keys=True, default=str
        )


# --- Monitor rules ------------------------------------------------------------------------------


def _values(
    metrics: pd.DataFrame, metric: str, slice_: str, alias: str | None = None
) -> pd.DataFrame:
    rows = metrics.loc[(metrics["metric"] == metric) & (metrics["slice"] == slice_)]
    if alias is not None:
        rows = rows.loc[rows["model_alias"] == alias]
    return rows.sort_values("window_start")


def _window(row: Any) -> dict[str, str]:
    return {"window_start": to_iso_utc(row.window_start), "window_end": to_iso_utc(row.window_end)}


def performance_drop(metrics: pd.DataFrame, sim_run_id: str, settings: Settings) -> list[Alert]:
    """PerformanceDrop: the latest streak of low days, if it is long enough (module table)."""
    config = settings.monitoring.alerts
    champion = settings.registry.champion_alias
    actual = _values(metrics, catalog.PR_AUC, TIME_SLICE, champion)
    expected = _values(metrics, catalog.PR_AUC_EXPECTED, TIME_SLICE, champion)
    if actual.empty or expected.empty:
        return []
    days = actual.merge(
        expected[["window_start", "model_version", "value"]],
        on=["window_start", "model_version"],
        suffixes=("", "_expected"),
    ).sort_values("window_start")
    alerts = []
    streak: list[Any] = []
    for row in days.itertuples():
        low = row.value < row.value_expected - config.pr_auc_drop
        adjacent = bool(streak) and (
            streak[-1].window_end == row.window_start
            and streak[-1].model_version == row.model_version
        )
        if not low:
            streak = []
            continue
        streak = [*streak, row] if adjacent else [row]
        if len(streak) == config.consecutive_windows:
            first, last = streak[0], streak[-1]
            alerts.append(
                Alert(
                    rule=PERFORMANCE_DROP,
                    severity="crit",
                    message=(
                        f"champion v{last.model_version}: PR-AUC {last.value:.3f} against "
                        f"{last.value_expected:.3f} expected, more than {config.pr_auc_drop:.2f} "
                        f"below on {len(streak)} consecutive days"
                    ),
                    action=ACTION_RETRAIN,
                    dedupe_key=f"{PERFORMANCE_DROP}|{sim_run_id}|v{last.model_version}",
                    sim_run_id=sim_run_id,
                    payload={
                        "model_version": str(last.model_version),
                        "window_start": to_iso_utc(first.window_start),
                        "window_end": to_iso_utc(last.window_end),
                        "days": [
                            {
                                **_window(day),
                                "pr_auc": float(day.value),
                                "expected": float(day.value_expected),
                            }
                            for day in streak
                        ],
                    },
                )
            )
    return alerts


def threshold_alerts(metrics: pd.DataFrame, sim_run_id: str, settings: Settings) -> list[Alert]:
    """FeatureDrift, StaleWeather and BaseRateShift: one alert per window over its threshold."""
    config = settings.monitoring.alerts
    rules = [
        (
            FEATURE_DRIFT,
            "warn",
            ACTION_REVIEW,
            _values(metrics, catalog.SHARE_DRIFTED, catalog.SLICE_ALL),
            lambda v: v >= config.drift_share_warn,
            "share of drift features drifted {value:.0%} (warn at {limit:.0%}); review the "
            "Evidently report, drift alone never retrains",
            config.drift_share_warn,
        ),
        (
            STALE_WEATHER,
            "warn",
            ACTION_PIPELINE,
            _values(metrics, catalog.STALE_METAR_SHARE, catalog.SLICE_ALL),
            lambda v: v > config.stale_metar_share,
            "stale or missing origin METAR on {value:.0%} of requests (limit {limit:.0%}): a "
            "data-pipeline problem, not a model one",
            config.stale_metar_share,
        ),
        (
            BASE_RATE_SHIFT,
            "info",
            ACTION_ANNOTATE,
            _values(metrics, catalog.BASE_RATE_SHIFT, TIME_SLICE, settings.registry.champion_alias),
            lambda v: v > config.base_rate_shift_abs,
            "base rate differs from the champion's test period by {value:.2f} (note above "
            "{limit:.2f})",
            config.base_rate_shift_abs,
        ),
    ]
    alerts = []
    for rule, severity, action, rows, fires, text, limit in rules:
        for row in rows.itertuples():
            if fires(row.value):
                alerts.append(
                    Alert(
                        rule=rule,
                        severity=severity,
                        message=text.format(value=row.value, limit=limit),
                        action=action,
                        dedupe_key=f"{rule}|{sim_run_id}|{to_iso_utc(row.window_start)}",
                        sim_run_id=sim_run_id,
                        payload={**_window(row), "value": float(row.value), "limit": limit},
                        # An annotation is information, not something to act on.
                        acknowledged=severity == "info",
                    )
                )
    return alerts


def evaluate_rules(metrics: pd.DataFrame, sim_run_id: str, settings: Settings) -> list[Alert]:
    """Every monitor alert the run's windows call for; the store keeps each key once."""
    if metrics.empty:
        return []
    return performance_drop(metrics, sim_run_id, settings) + threshold_alerts(
        metrics, sim_run_id, settings
    )


def retrain_conf(alert: Alert) -> dict[str, Any]:
    """The ``conf`` of ``cascade_retrain_on_alert`` (07 §6).

    The cutoff is the run's sim clock when the alert was raised, stored in its payload, so a
    trigger retried on a later pass still trains on exactly what was known at the alert.
    """
    return {
        "cutoff": alert.payload["cutoff"],
        "reason": "alert",
        "sim_run_id": alert.sim_run_id,
        "rule": alert.rule,
        "model_version": alert.payload.get("model_version"),
    }


def dag_run_id(alert: Alert) -> str:
    """A run id derived from the alert, so a retried trigger cannot start a second run."""
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in alert.dedupe_key)
    return f"alert__{safe}"


# --- Alertmanager webhook -----------------------------------------------------------------------


def alertmanager_alerts(body: Mapping[str, Any], active_run: str | None) -> list[Alert]:
    """Turn an Alertmanager v4 webhook body into alert rows.

    A firing and its resolution are two rows; the resolution says so in its message and is
    stored acknowledged. ``active_run`` is the sim run going on when the alert arrived, since
    service alerts know nothing about runs.
    """
    out = []
    for alert in body.get("alerts", []) or []:
        labels: Mapping[str, Any] = alert.get("labels", {}) or {}
        annotations: Mapping[str, Any] = alert.get("annotations", {}) or {}
        status = str(alert.get("status", body.get("status", "firing")))
        name = str(labels.get("alertname", "unknown"))
        summary = str(annotations.get("summary", name))
        resolved = status == "resolved"
        out.append(
            Alert(
                rule=name,
                severity=str(labels.get("severity", "warn")),
                message=f"resolved: {summary}" if resolved else summary,
                action=ACTION_RECORD,
                dedupe_key=(
                    f"alertmanager|{alert.get('fingerprint', '')}|{alert.get('startsAt', '')}"
                    f"|{status}"
                ),
                sim_run_id=active_run,
                payload={
                    "source": "alertmanager",
                    "status": status,
                    "labels": dict(labels),
                    "annotations": dict(annotations),
                    "starts_at": alert.get("startsAt"),
                    "ends_at": alert.get("endsAt"),
                    "fingerprint": alert.get("fingerprint"),
                },
                acknowledged=resolved,
            )
        )
    return out


def fingerprints_resolved(alerts: Iterable[Alert]) -> Sequence[tuple[str, str]]:
    """``(fingerprint, starts_at)`` of the resolutions, whose firing rows get acknowledged."""
    return [
        (str(a.payload.get("fingerprint")), str(a.payload.get("starts_at")))
        for a in alerts
        if a.payload.get("status") == "resolved"
    ]
