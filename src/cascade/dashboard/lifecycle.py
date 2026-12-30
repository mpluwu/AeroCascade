"""The ML lifecycle page: the whole loop on one screen, each stage with its own live evidence.

The other pages serve the controller. This one serves whoever runs the system: from the data that
arrived to the model that will replace the current one, and what the forecasts mean for people.
Every number is read when the page refreshes: from Postgres for the run, from BentoML for what is
served, and from the MLflow registry for how each version was trained, tested and judged.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd
import streamlit as st

from cascade.common.config import Settings, get_settings
from cascade.dashboard import figures, queries, views
from cascade.dashboard.style import card, facts, stage
from cascade.dashboard.wording import (
    baseline_text,
    decision_text,
    metric_value,
    reason_text,
    share_text,
)
from cascade.features.schema import FEATURE_NAMES
from cascade.monitoring import catalog

NOT_THERE = "n/a"


@st.cache_data(ttl=30, show_spinner=False)
def registry() -> dict[str, Any] | None:
    """The registry's versions; MLflow is asked every 30 s, not on every refresh."""
    return views.services().registry()


@st.cache_data(ttl=300, max_entries=50, show_spinner=False)
def training_run(run_id: str) -> dict[str, dict[str, Any]] | None:
    """One training run's record; it does not change once the run is over."""
    return views.services().training_run(run_id)


def number(record: dict[str, dict[str, Any]] | None, name: str) -> float:
    """Return one logged metric, or NaN."""
    value = None if record is None else record["metrics"].get(name)
    return math.nan if value is None else float(value)


def three(value: float) -> str:
    """Format a score with three decimals."""
    return NOT_THERE if math.isnan(value) else f"{value:.3f}"


def tested_on(record: dict[str, dict[str, Any]] | None) -> str:
    """The months the version was tested on, e.g. ``Jan 2026 to Jun 2026``."""
    try:
        first, last = json.loads((record or {})["tags"]["splits"])["test"]
    except (KeyError, ValueError, TypeError):
        return NOT_THERE
    start, end = f"{pd.Timestamp(first):%b %Y}", f"{pd.Timestamp(last):%b %Y}"
    return start if start == end else f"{start} to {end}"


def gate(tags: dict[str, Any]) -> dict[str, Any]:
    """The gate's record on a version, empty if it was never judged."""
    try:
        return dict(json.loads(tags.get("gate_decision") or "{}"))
    except ValueError:
        return {}


def gate_gain(record: dict[str, Any]) -> float:
    """PR-AUC gained over what the version had to beat: the champion, or the best baseline."""
    values = record.get("values") or {}
    value = values.get("holdout_gain", values.get("gain_vs_best_baseline"))
    return math.nan if value is None else float(value)


def version_table(found: dict[str, Any]) -> pd.DataFrame:
    """One row per version: why it was trained, what the gate said, and the role it has now."""
    roles: dict[str, list[str]] = {}
    for alias, version in found["aliases"].items():
        roles.setdefault(version, []).append(alias)
    rows = []
    for item in found["versions"]:
        record = gate(item["tags"])
        gain = gate_gain(record)
        rows.append(
            {
                "Version": f"v{item['version']}",
                "Role now": ", ".join(sorted(roles.get(item["version"], []))),
                "Registered": f"{item['created']:%d %b %Y}",
                "Why it was trained": reason_text(item["tags"]),
                "Gate": decision_text(item["tags"], record),
                "PR-AUC gain": None if math.isnan(gain) else gain,
            }
        )
    return pd.DataFrame(rows)


def _data(day: dict[str, Any], counts: dict[str, Any], metrics: pd.DataFrame) -> None:
    st.html(stage(1, "Data engineering"))
    st.metric("Flights handled, last 24 h", f"{day['flights']:,}")

    def latest(metric: str) -> str:
        row = views.latest_value(metrics, metric)
        return NOT_THERE if row is None else metric_value(metric, row.value)

    st.html(
        facts(
            [
                ("Outcomes received", f"{day['outcomes']:,}"),
                ("Scores on stale weather", share_text(counts["stale_metar_share"])),
                ("Records rejected by the schema", latest(catalog.SCHEMA_VIOLATIONS)),
                ("Records set aside (dead letters)", latest(catalog.DLQ_COUNT)),
            ]
        )
    )


def _features(day: dict[str, Any], served: dict[str, Any] | None) -> None:
    st.html(stage(2, "Feature engineering"))
    made = day["scores"] + day["shadow_scores"]
    st.metric("Scores that used future data", f"{day['from_the_future']} of {made:,}")
    st.html(
        facts(
            [
                ("Features per score", str(len(FEATURE_NAMES))),
                ("Schema", (served or {}).get("feature_schema_version", NOT_THERE)),
                ("Schema fingerprint", (served or {}).get("schema_hash", NOT_THERE)[:8]),
                ("Training and live stream", "same code"),
            ]
        )
    )


def _training(record: dict[str, dict[str, Any]] | None, horizon: int) -> None:
    st.html(stage(3, "Training and evaluation"))
    score = number(record, f"test_pr_auc_h{horizon}")
    baseline = number(record, f"best_baseline_test_pr_auc_h{horizon}")
    gain = score - baseline
    st.metric(
        f"Test PR-AUC, {horizon} min before departure",
        three(score),
        delta=None if math.isnan(gain) else f"{gain:+.3f} vs best baseline",
    )
    rows = number(record, f"test_n_h{horizon}")
    tags = {} if record is None else record["tags"]
    st.html(
        facts(
            [
                ("Tested on", tested_on(record)),
                ("Test flights", NOT_THERE if math.isnan(rows) else f"{rows:,.0f}"),
                ("Calibration error", three(number(record, f"test_ece_h{horizon}"))),
                ("Data version (DVC)", str(tags.get("dvc_lock_sha", NOT_THERE))[:8]),
            ]
        )
    )


def _deployment(info: dict[str, Any] | None, counts: dict[str, Any]) -> None:
    st.html(stage(4, "Deployment"))
    models = {model["alias"]: model for model in (info or {}).get("models", [])}
    champion, challenger = models.get("champion"), models.get("challenger")
    st.metric("Serving", f"Champion v{champion['version']}" if champion else NOT_THERE)
    shadow = f"v{challenger['version']}, never shown to controllers" if challenger else "none"
    loaded = (champion or {}).get("loaded_at")
    st.html(
        facts(
            [
                ("Challenger in shadow", shadow),
                ("Scores in the last hour", f"{counts['predictions_last_hour']:,}"),
                ("Loaded", f"{pd.Timestamp(loaded):%d %b, %H:%M} UTC" if loaded else NOT_THERE),
                ("Failed model loads", str((info or {}).get("load_failures", NOT_THERE))),
            ]
        )
    )


def _monitoring(
    settled: pd.DataFrame, metrics: pd.DataFrame, drift: dict[str, Any] | None, alerts: int
) -> None:
    st.html(stage(5, "Monitoring"))
    live = views.latest_value(metrics, catalog.PR_AUC, "champion")
    expected = views.latest_value(metrics, catalog.PR_AUC_EXPECTED, "champion")
    if settled.empty:
        st.metric("Late departures: predicted / actual", NOT_THERE)
    else:
        st.metric(
            "Late departures: predicted / actual",
            f"{settled['p_del15'].mean():.0%} / {settled['late'].mean():.0%}",
        )
    st.html(
        facts(
            [
                (
                    "PR-AUC, last closed day",
                    "day not closed yet" if live is None else three(live.value),
                ),
                (
                    "PR-AUC expected for that day",
                    NOT_THERE if expected is None else three(expected.value),
                ),
                (
                    "Features drifted",
                    NOT_THERE if drift is None else share_text(float(drift["share_drifted"])),
                ),
                ("Open alerts", str(alerts)),
            ]
        )
    )


def _continual(found: dict[str, Any] | None, settings: Settings) -> None:
    st.html(stage(6, "Continual learning"))
    newest = found["versions"][0] if found and found["versions"] else None
    promotion = settings.promotion
    if newest is None:
        st.metric("Newest version", NOT_THERE)
    else:
        st.metric("Newest version", f"v{newest['version']}")
    previous = (found or {}).get("aliases", {}).get("previous")
    judged = NOT_THERE if newest is None else decision_text(newest["tags"], gate(newest["tags"]))
    st.html(
        facts(
            [
                ("Gate decision", judged),
                ("Must gain in PR-AUC", f"at least {promotion.min_gain:g}"),
                ("May lose in any group", f"at most {promotion.max_slice_regression:g}"),
                ("Ready for rollback", f"v{previous}" if previous else "none"),
            ]
        )
    )


def groups(settled: pd.DataFrame, hubs: tuple[str, ...], share: float) -> pd.DataFrame:
    """The same service for everyone? Predicted, actual and caught, at hubs and elsewhere.

    The alert list is one list for the whole network, so "caught" shows how it treats each group.
    """
    listed = settled.nlargest(max(1, round(len(settled) * share)), "p_del15").index
    at_hub = settled["origin"].isin(hubs)
    rows = []
    for name, mask in (("Hub airports", at_hub), ("Other airports", ~at_hub)):
        part = settled[mask]
        late = part[part["late"]]
        rows.append(
            {
                "Departures from": name,
                "Flights": len(part),
                "Predicted late": part["p_del15"].mean() * 100 if len(part) else None,
                "Actually late": part["late"].mean() * 100 if len(part) else None,
                "Late flights caught": late.index.isin(listed).mean() * 100 if len(late) else None,
            }
        )
    return pd.DataFrame(rows)


def _evidence(record: dict[str, dict[str, Any]] | None, horizon: int) -> None:
    st.subheader("Is the model better than simple rules?", anchor=False)
    names = {
        "No model (late share)": number(record, f"test_base_rate_h{horizon}"),
        f"Best baseline ({baseline_text((record or {}).get('params', {}).get('best_baseline'))})": (
            number(record, f"best_baseline_test_pr_auc_h{horizon}")
        ),
        "Champion": number(record, f"test_pr_auc_h{horizon}"),
    }
    if any(math.isnan(value) for value in names.values()):
        st.info("This version's training record has no test results, or MLflow is not answering.")
        return
    st.plotly_chart(figures.score_bars(names), width="stretch", config={"displayModeBar": False})
    st.caption(f"PR-AUC on months the model never saw ({tested_on(record)}). Higher is better.")


def _versions(found: dict[str, Any] | None) -> None:
    st.subheader("Model versions and what the quality gate decided", anchor=False)
    if not found or not found["versions"]:
        st.info("The model registry (MLflow) is not answering.")
        return
    table = version_table(found)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=min(38 + 35 * len(table), 230),
        placeholder="",
        column_config={"PR-AUC gain": st.column_config.NumberColumn(format="%+.3f")},
    )


def _people(settled: pd.DataFrame, settings: Settings) -> None:
    share = settings.dashboard.alert_budget_share
    st.subheader("People: is the list useful, and fair to small airports?", anchor=False)
    found = queries.caught(settled, share)
    if found is None:
        st.info("No late departure yet in this run.")
        return
    left, right = st.columns([1, 2.4], vertical_alignment="center")
    left.metric(f"Late flights caught by checking {share:.0%}", f"{found:.0%}")
    percent = st.column_config.NumberColumn(format="%.0f%%")
    right.dataframe(
        groups(settled, settings.scope.hubs, share),
        hide_index=True,
        width="stretch",
        column_config={
            "Predicted late": percent,
            "Actually late": percent,
            "Late flights caught": percent,
        },
    )
    st.caption(
        "Departures of the last 24 simulated hours, scored "
        f"{settings.prediction.primary_horizon_min} min ahead. The system advises; a controller "
        "decides. It uses public flight and weather records and no personal data."
    )


def page_lifecycle() -> None:
    """The six stages of the lifecycle, then the evidence, the versions and the human side."""
    settings = get_settings()
    horizon = settings.prediction.primary_horizon_min

    @st.fragment(run_every=settings.dashboard.refresh_seconds)
    def view() -> None:
        with views._connection() as connection:
            run = views.header(connection)
            if run is None:
                return
            day = queries.last_day(connection, run)
            settled = queries.outcomes(connection, run, horizon)
            counts = queries.health_counts(connection, run, settings.features.metar_max_age_min)
            metrics = queries.monitoring_metrics(connection, run)
            drift = queries.latest_drift(connection, run)
            alerts = len(queries.open_alerts(connection, run))
        info = views.services().model_info()
        found = registry()
        served = next((m for m in (info or {}).get("models", []) if m["alias"] == "champion"), None)
        run_id = (served or {}).get("run_id")
        record = training_run(run_id) if run_id else None
        st.subheader("ML lifecycle: from the data to the next model", anchor=False)
        top, bottom = st.columns(3), st.columns(3)
        with top[0], card("data", height="stretch"):
            _data(day, counts, metrics)
        with top[1], card("features", height="stretch"):
            _features(day, served)
        with top[2], card("training", height="stretch"):
            _training(record, horizon)
        with bottom[0], card("deployment", height="stretch"):
            _deployment(info, counts)
        with bottom[1], card("monitoring", height="stretch"):
            _monitoring(settled, metrics, drift, alerts)
        with bottom[2], card("continual", height="stretch"):
            _continual(found, settings)
        left, right = st.columns([1, 1.35])
        with left, card("evidence", height="stretch"):
            _evidence(record, horizon)
        with right, card("versions", height="stretch"):
            _versions(found)
        with card("people"):
            _people(settled, settings)

    view()
