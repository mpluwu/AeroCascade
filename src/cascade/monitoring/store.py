"""The monitor's reads and writes in Postgres (chapter 06 §6 tables, chapter 07 §4).

Writes are idempotent per window and *family* of numbers: a pass deletes what an earlier pass
wrote for the same run, window and family, then inserts, in one transaction. A rerun, or two
monitors racing, therefore leaves exactly one set of rows and never a mix (golden rule 5).

The families are:

* ``quality``: data quality on the short windows (``monitoring.window_hours``), once closed;
* ``drift``: feature drift and PSI on the daily windows (``report_window_hours``), once closed;
* ``performance``: everything that needs labels, on the daily windows, once complete.

Which family a window already has is read back from its marker metric (``n_predictions``,
``n_drift_sample``, ``n_labeled``), so the monitor needs no state of its own and survives
restarts. The window start alone cannot tell the families apart: a daily window and its first
short window start at the same instant.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from datetime import datetime
from typing import Any

import pandas as pd
import psycopg

from cascade.monitoring import catalog
from cascade.monitoring.performance import MetricValue
from cascade.monitoring.windows import Window

QUALITY = "quality"
DRIFT = "drift"
PERFORMANCE = "performance"
FAMILY_METRICS: dict[str, tuple[str, ...]] = {
    QUALITY: (
        catalog.N_PREDICTIONS,
        catalog.STALE_METAR_SHARE,
        catalog.MISSING_RATE,
        catalog.DLQ_COUNT,
        catalog.SCHEMA_VIOLATIONS,
    ),
    DRIFT: (catalog.N_DRIFT_SAMPLE, catalog.SHARE_DRIFTED, catalog.PSI_P_DEL15),
    PERFORMANCE: (*catalog.PERFORMANCE_METRICS, catalog.BASE_RATE_SHIFT),
}
FAMILY_MARKER = {
    QUALITY: catalog.N_PREDICTIONS,
    DRIFT: catalog.N_DRIFT_SAMPLE,
    PERFORMANCE: catalog.N_LABELED,
}

# One row per scored snapshot and model, with what performance and completeness need.
_WINDOW_ROWS = """
SELECT p.flight_id, p.snapshot_time, p.horizon_min, p.trigger, p.model_alias, p.model_version,
       p.is_shadow, p.p_del15, p.delay_q90_min, f.origin,
       (p.features->>'o_fltcat')::double precision AS o_fltcat,
       l.del15, coalesce(l.cancelled, false) AS cancelled, coalesce(l.diverted, false) AS diverted,
       l.act_out_utc, l.dep_delay_minutes
  FROM cascade.predictions p
  JOIN cascade.flights f ON f.sim_run_id = p.sim_run_id AND f.flight_id = p.flight_id
  LEFT JOIN cascade.labels l ON l.sim_run_id = p.sim_run_id AND l.flight_id = p.flight_id
 WHERE p.sim_run_id = %(run)s AND p.snapshot_time >= %(start)s AND p.snapshot_time < %(end)s
"""
_WINDOW_COLUMNS = [
    "flight_id",
    "snapshot_time",
    "horizon_min",
    "trigger",
    "model_alias",
    "model_version",
    "is_shadow",
    "p_del15",
    "delay_q90_min",
    "origin",
    "o_fltcat",
    "del15",
    "cancelled",
    "diverted",
    "act_out_utc",
    "dep_delay_minutes",
]

# The champion's requests, for drift and data quality: what the model was actually asked.
_CHAMPION_REQUESTS = """
SELECT p.features, p.p_del15, p.model_version, p.trigger
  FROM cascade.predictions p
 WHERE p.sim_run_id = %(run)s AND p.snapshot_time >= %(start)s AND p.snapshot_time < %(end)s
   AND NOT p.is_shadow
 ORDER BY p.snapshot_time, p.flight_id, p.trigger
"""


def window_rows(
    connection: psycopg.Connection[Any], sim_run_id: str, window: Window
) -> pd.DataFrame:
    """Every prediction of the window joined with its flight and label."""
    rows = connection.execute(
        _WINDOW_ROWS, {"run": sim_run_id, "start": window.start, "end": window.end}
    ).fetchall()
    return pd.DataFrame(rows, columns=_WINDOW_COLUMNS)


def champion_requests(
    connection: psycopg.Connection[Any], sim_run_id: str, window: Window, batch: int = 2000
) -> Iterator[tuple[dict[str, Any], float | None, str, str]]:
    """Stream ``(features, p_del15, model_version, trigger)`` of the champion's requests.

    A named (server-side) cursor keeps memory flat however large the window is; the order is
    fixed so a seeded reservoir draws the same sample on every rerun.
    """
    with connection.cursor(name="monitor_requests") as cursor:
        cursor.itersize = batch
        cursor.execute(
            _CHAMPION_REQUESTS, {"run": sim_run_id, "start": window.start, "end": window.end}
        )
        for features, p_del15, version, trigger in cursor:
            yield features, p_del15, str(version), str(trigger)


def done_windows(
    connection: psycopg.Connection[Any], sim_run_id: str, family: str
) -> set[datetime]:
    """Window starts that already hold the family's marker metric."""
    rows = connection.execute(
        """SELECT DISTINCT window_start FROM cascade.monitoring_metrics
            WHERE sim_run_id = %s AND metric = %s AND slice = %s""",
        (sim_run_id, FAMILY_MARKER[family], catalog.SLICE_ALL),
    ).fetchall()
    return {row[0] for row in rows}


def write_family(
    connection: psycopg.Connection[Any],
    sim_run_id: str,
    window: Window,
    family: str,
    values: Sequence[MetricValue],
) -> int:
    """Replace the family's rows for one window; non-finite values are skipped."""
    names = FAMILY_METRICS[family]
    unknown = sorted({value.metric for value in values} - set(names))
    if unknown:
        raise ValueError(f"metrics {unknown} do not belong to family {family!r}")
    if FAMILY_MARKER[family] not in {value.metric for value in values}:
        raise ValueError(f"family {family!r} must include its marker {FAMILY_MARKER[family]!r}")
    rows = [
        (
            sim_run_id,
            window.start,
            window.end,
            value.metric,
            value.slice,
            value.model_version,
            value.model_alias,
            float(value.value),
        )
        for value in values
        if math.isfinite(value.value)
    ]
    with connection.transaction():
        connection.execute(
            """DELETE FROM cascade.monitoring_metrics
                WHERE sim_run_id = %s AND window_start = %s AND metric = ANY(%s)""",
            (sim_run_id, window.start, list(names)),
        )
        with connection.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO cascade.monitoring_metrics (sim_run_id, window_start, window_end,
                       metric, slice, model_version, model_alias, value)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                rows,
            )
    return len(rows)


def write_drift_report(
    connection: psycopg.Connection[Any],
    sim_run_id: str,
    window: Window,
    *,
    model_version: str,
    share_drifted: float,
    features: dict[str, dict[str, Any]],
    report_uri: str | None,
) -> None:
    """Replace the window's row in ``cascade.drift_reports``."""
    clean = {
        name: {
            key: (None if isinstance(val, float) and not math.isfinite(val) else val)
            for key, val in result.items()
        }
        for name, result in features.items()
    }
    with connection.transaction():
        connection.execute(
            "DELETE FROM cascade.drift_reports WHERE sim_run_id = %s AND window_start = %s",
            (sim_run_id, window.start),
        )
        connection.execute(
            """INSERT INTO cascade.drift_reports (sim_run_id, window_start, window_end,
                   model_version, share_drifted, drifted_features, report_uri)
               VALUES (%s, %s, %s, %s, %s, %s, %s)""",
            (
                sim_run_id,
                window.start,
                window.end,
                model_version,
                share_drifted,
                json.dumps(clean, sort_keys=True),
                report_uri,
            ),
        )


# --- Alerts -------------------------------------------------------------------------------------

# What the monitor rules read back: the run's window numbers, whole window or time triggers.
_RULE_METRICS = (
    catalog.PR_AUC,
    catalog.PR_AUC_EXPECTED,
    catalog.SHARE_DRIFTED,
    catalog.STALE_METAR_SHARE,
    catalog.BASE_RATE_SHIFT,
)


def rule_metrics(connection: psycopg.Connection[Any], sim_run_id: str) -> pd.DataFrame:
    """The numbers the monitor's alert rules read, for every window of the run."""
    rows = connection.execute(
        """SELECT window_start, window_end, metric, slice, model_alias, model_version, value
             FROM cascade.monitoring_metrics
            WHERE sim_run_id = %s AND metric = ANY(%s) AND slice IN ('all', 'trigger=time')""",
        (sim_run_id, list(_RULE_METRICS)),
    ).fetchall()
    return pd.DataFrame(
        rows,
        columns=[
            "window_start",
            "window_end",
            "metric",
            "slice",
            "model_alias",
            "model_version",
            "value",
        ],
    )


def insert_alert(connection: psycopg.Connection[Any], alert: Any) -> int | None:
    """Write an alert unless its ``dedupe_key`` is already stored; return the new row's id."""
    row = connection.execute(
        """INSERT INTO cascade.alerts (severity, rule, sim_run_id, message, payload, action,
               acknowledged)
           SELECT %s, %s, %s, %s, %s::jsonb, %s, %s
            WHERE NOT EXISTS (SELECT 1 FROM cascade.alerts WHERE payload->>'dedupe_key' = %s)
           RETURNING id""",
        (
            alert.severity,
            alert.rule,
            alert.sim_run_id,
            alert.message,
            alert.payload_json(),
            alert.action,
            alert.acknowledged,
            alert.dedupe_key,
        ),
    ).fetchone()
    return None if row is None else int(row[0])


def set_alert_action(connection: psycopg.Connection[Any], alert_id: int, action: str) -> None:
    """Record what was done about an alert."""
    connection.execute("UPDATE cascade.alerts SET action = %s WHERE id = %s", (action, alert_id))


def alerts_with_action(
    connection: psycopg.Connection[Any], sim_run_id: str, actions: Sequence[str]
) -> list[tuple[int, str, str, str, str, dict[str, Any]]]:
    """``(id, rule, severity, message, action, payload)`` of the run's alerts still to act on.

    ``actions`` are exact values, or prefixes ending in ``*``.
    """
    exact = [a for a in actions if not a.endswith("*")]
    prefixes = [a[:-1] + "%" for a in actions if a.endswith("*")]
    rows = connection.execute(
        """SELECT id, rule, severity, message, action, payload FROM cascade.alerts
            WHERE sim_run_id = %s AND (action = ANY(%s) OR action LIKE ANY(%s))
            ORDER BY id""",
        (sim_run_id, exact, prefixes),
    ).fetchall()
    return [
        (
            int(r[0]),
            str(r[1]),
            str(r[2]),
            str(r[3]),
            str(r[4]),
            r[5] if isinstance(r[5], dict) else json.loads(r[5]),
        )
        for r in rows
    ]


def acknowledge_resolved(
    connection: psycopg.Connection[Any], resolved: Sequence[tuple[str, str]]
) -> int:
    """Acknowledge the firing rows whose Alertmanager resolution just arrived."""
    count = 0
    for fingerprint, starts_at in resolved:
        result = connection.execute(
            """UPDATE cascade.alerts SET acknowledged = true
                WHERE payload->>'fingerprint' = %s AND payload->>'starts_at' = %s
                  AND payload->>'status' = 'firing' AND NOT acknowledged""",
            (fingerprint, starts_at),
        )
        count += result.rowcount or 0
    return count


def acknowledge(connection: psycopg.Connection[Any], alert_ids: Sequence[int] | None) -> int:
    """Acknowledge alerts by id, or every open one (``None``)."""
    if alert_ids is None:
        result = connection.execute(
            "UPDATE cascade.alerts SET acknowledged = true WHERE NOT acknowledged"
        )
    else:
        result = connection.execute(
            "UPDATE cascade.alerts SET acknowledged = true WHERE id = ANY(%s)", (list(alert_ids),)
        )
    return result.rowcount or 0
