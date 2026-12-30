"""What the dashboard reads, as plain functions over a read-only connection (chapter 09 §1).

The dashboard logs in as the read-only role, so a bug or an injected query here cannot change data.
Ranking happens in Python on the latest prediction per flight, with the weights of chapter 09:
``risk = alpha * p_del15 + beta * min(q90 / 120, 1)``. Probability and delay size are different
questions, and a controller may care about either, which is why both weights are adjustable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from cascade.stream.sim_runs import sim_clock

Q90_SCALE_MIN = 120.0
LOOKAHEAD = timedelta(hours=4)


@dataclass(frozen=True)
class RunView:
    """The header's facts about one sim run."""

    sim_run_id: str
    status: str
    speed: float
    sim_start: datetime
    sim_end: datetime | None
    champion_version: str | None
    sim_now: datetime


def latest_run(connection: Any) -> RunView | None:
    """Return the newest sim run with its simulated clock."""
    row = connection.execute(
        """SELECT sim_run_id, status, speed, sim_start, sim_end, champion_version, notes
           FROM cascade.sim_runs ORDER BY created_at DESC LIMIT 1"""
    ).fetchone()
    if row is None:
        return None
    notes = json.loads(row[6]) if row[6] else {}
    speed = float(row[2] or 0.0)
    return RunView(
        sim_run_id=row[0],
        status=row[1],
        speed=speed,
        sim_start=row[3],
        sim_end=row[4],
        champion_version=row[5],
        sim_now=sim_clock(row[3], row[4], speed, notes, row[1]),
    )


# Flights first, then each one's latest score by index. Joining the two tables whole reads the same
# rows, but for a run that has just started Postgres has no statistics yet, expects one row and
# compares every score with every flight: 2 s and growing on a page that refreshes every 5.
_LATEST_PREDICTIONS = """
SELECT f.flight_id, f.origin, f.dest, f.tail_number, f.sched_dep_utc, p.snapshot_time,
       p.horizon_min, p.trigger, p.p_del15, p.delay_q50_min, p.delay_q90_min, p.model_version,
       p.feature_schema_version, p.features
FROM cascade.flights f
CROSS JOIN LATERAL (
      SELECT * FROM cascade.predictions
       WHERE sim_run_id = f.sim_run_id AND flight_id = f.flight_id AND NOT is_shadow
         AND snapshot_time <= %(now)s
       ORDER BY snapshot_time DESC, created_at DESC LIMIT 1) p
WHERE f.sim_run_id = %(run)s
  AND f.sched_dep_utc > %(now)s AND f.sched_dep_utc <= %(until)s
  AND NOT EXISTS (
      SELECT 1 FROM cascade.labels l
       WHERE l.sim_run_id = f.sim_run_id AND l.flight_id = f.flight_id
         AND l.label_available_at <= %(now)s)
"""


def at_risk(connection: Any, run: RunView, alpha: float, beta: float) -> pd.DataFrame:
    """Return flights departing in the next 4 simulated hours, highest risk first.

    Only what the sim clock has reached is shown: a prediction made after ``sim_now`` or a flight
    whose gate departure is already known would show the future to the controller.
    """
    rows = connection.execute(
        _LATEST_PREDICTIONS,
        {"run": run.sim_run_id, "now": run.sim_now, "until": run.sim_now + LOOKAHEAD},
    ).fetchall()
    columns = [
        "flight_id",
        "origin",
        "dest",
        "tail_number",
        "sched_dep_utc",
        "snapshot_time",
        "horizon_min",
        "trigger",
        "p_del15",
        "delay_q50_min",
        "delay_q90_min",
        "model_version",
        "feature_schema_version",
        "features",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    return rank(frame, alpha, beta)


def rank(frame: pd.DataFrame, alpha: float, beta: float) -> pd.DataFrame:
    """Add ``risk`` and sort by it, highest first; ties by departure time, then flight."""
    if frame.empty:
        return frame.assign(risk=pd.Series(dtype=float))
    size = (frame["delay_q90_min"].astype(float) / Q90_SCALE_MIN).clip(upper=1.0)
    ranked = frame.assign(risk=alpha * frame["p_del15"].astype(float) + beta * size)
    return ranked.sort_values(
        ["risk", "sched_dep_utc", "flight_id"], ascending=[False, True, True], kind="mergesort"
    ).reset_index(drop=True)


# --- Network, rotation and health pages (T4.7) ---------------------------------------------------


def departures_by_airport(connection: Any, run: RunView, hours: int) -> pd.DataFrame:
    """Scheduled departures per origin in the next ``hours`` simulated hours, known by now.

    Only flights whose schedule the run has delivered count (``cascade.flights`` is filled by the
    label sink as ``FLIGHT_SCHEDULED`` events arrive); known cancellations are left out.
    """
    rows = connection.execute(
        """SELECT f.origin, count(*)
             FROM cascade.flights f
             LEFT JOIN cascade.labels l ON l.sim_run_id = f.sim_run_id AND l.flight_id = f.flight_id
            WHERE f.sim_run_id = %(run)s AND f.sched_dep_utc > %(now)s
              AND f.sched_dep_utc <= %(until)s
              AND NOT (coalesce(l.cancelled, false) AND l.label_available_at <= %(now)s)
            GROUP BY f.origin""",
        {"run": run.sim_run_id, "now": run.sim_now, "until": run.sim_now + timedelta(hours=hours)},
    ).fetchall()
    return pd.DataFrame(rows, columns=["airport", "departures"])


def score_history(connection: Any, run: RunView, flight_ids: list[str]) -> pd.DataFrame:
    """Every champion score of the flights up to the sim clock, oldest first."""
    if not flight_ids:
        return pd.DataFrame(columns=["flight_id", "snapshot_time", "p_del15", "trigger"])
    rows = connection.execute(
        """SELECT flight_id, snapshot_time, p_del15, trigger
             FROM cascade.predictions
            WHERE sim_run_id = %(run)s AND NOT is_shadow AND flight_id = ANY(%(ids)s)
              AND snapshot_time <= %(now)s
            ORDER BY flight_id, snapshot_time, created_at""",
        {"run": run.sim_run_id, "ids": flight_ids, "now": run.sim_now},
    ).fetchall()
    return pd.DataFrame(rows, columns=["flight_id", "snapshot_time", "p_del15", "trigger"])


def tails_in_window(connection: Any, run: RunView) -> list[str]:
    """Tails with a departure in the next 4 simulated hours, for the rotation page's picker."""
    rows = connection.execute(
        """SELECT DISTINCT tail_number FROM cascade.flights
            WHERE sim_run_id = %(run)s AND tail_number IS NOT NULL AND tail_number <> ''
              AND sched_dep_utc > %(now)s AND sched_dep_utc <= %(until)s
            ORDER BY tail_number""",
        {"run": run.sim_run_id, "now": run.sim_now, "until": run.sim_now + LOOKAHEAD},
    ).fetchall()
    return [str(row[0]) for row in rows]


ROTATION_WINDOW = timedelta(hours=12)


def tail_legs(connection: Any, run: RunView, tail: str) -> pd.DataFrame:
    """The tail's legs within 12 simulated hours of now, with what is known about each at now.

    Actual times come from labels only once their ``label_available_at`` is reached, and the
    latest score is the latest one made by now, so the page never shows the future.
    """
    rows = connection.execute(
        """SELECT f.flight_id, f.origin, f.dest, f.sched_dep_utc, f.sched_arr_utc,
                  CASE WHEN l.label_available_at <= %(now)s THEN l.act_out_utc END,
                  CASE WHEN l.label_available_at <= %(now)s THEN l.dep_delay_minutes END,
                  CASE WHEN l.label_available_at <= %(now)s THEN l.cancelled END,
                  p.p_del15, p.delay_q50_min, p.delay_q90_min, p.trigger, p.snapshot_time,
                  p.features
             FROM cascade.flights f
             LEFT JOIN cascade.labels l ON l.sim_run_id = f.sim_run_id AND l.flight_id = f.flight_id
             LEFT JOIN LATERAL (
                   SELECT p_del15, delay_q50_min, delay_q90_min, trigger, snapshot_time, features
                     FROM cascade.predictions
                    WHERE sim_run_id = f.sim_run_id AND flight_id = f.flight_id AND NOT is_shadow
                      AND snapshot_time <= %(now)s
                    ORDER BY snapshot_time DESC, created_at DESC LIMIT 1) p ON true
            WHERE f.sim_run_id = %(run)s AND f.tail_number = %(tail)s
              AND f.sched_dep_utc >= %(from)s AND f.sched_dep_utc <= %(until)s
            ORDER BY f.sched_dep_utc""",
        {
            "run": run.sim_run_id,
            "tail": tail,
            "now": run.sim_now,
            "from": run.sim_now - ROTATION_WINDOW,
            "until": run.sim_now + ROTATION_WINDOW,
        },
    ).fetchall()
    columns = [
        "flight_id", "origin", "dest", "sched_dep_utc", "sched_arr_utc", "act_out_utc",
        "dep_delay_minutes", "cancelled", "p_del15", "delay_q50_min", "delay_q90_min", "trigger",
        "snapshot_time", "features",
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=columns)


HEALTH_WINDOW = timedelta(hours=1)


def health_counts(connection: Any, run: RunView, metar_max_age_min: float) -> dict[str, Any]:
    """Stream and data-quality counts of the last simulated hour, from the stored predictions.

    Stale METAR is ``o_metar_age_min`` missing or above ``features.metar_max_age_min``, the
    definition of 07 §4; the monitor job (T5.2) computes it per window, this is the live view.
    """
    row = connection.execute(
        """SELECT count(*) FILTER (WHERE NOT is_shadow),
                  count(*) FILTER (WHERE is_shadow),
                  count(DISTINCT flight_id),
                  count(*) FILTER (WHERE NOT is_shadow AND (features->>'o_metar_age_min' IS NULL
                         OR (features->>'o_metar_age_min')::float > %(age)s)),
                  avg(p_del15) FILTER (WHERE NOT is_shadow),
                  max(created_at)
             FROM cascade.predictions
            WHERE sim_run_id = %(run)s AND snapshot_time > %(from)s AND snapshot_time <= %(now)s""",
        {
            "run": run.sim_run_id,
            "from": run.sim_now - HEALTH_WINDOW,
            "now": run.sim_now,
            "age": metar_max_age_min,
        },
    ).fetchone()
    labels = connection.execute(
        """SELECT count(*) FILTER (WHERE label_available_at <= %(now)s),
                  avg(CASE WHEN del15 THEN 1.0 ELSE 0.0 END)
                      FILTER (WHERE label_available_at <= %(now)s AND NOT cancelled)
             FROM cascade.labels WHERE sim_run_id = %(run)s""",
        {"run": run.sim_run_id, "now": run.sim_now},
    ).fetchone()
    champion, shadow, flights, stale, mean_p, last_write = row or (0, 0, 0, 0, None, None)
    return {
        "predictions_last_hour": int(champion or 0),
        "shadow_last_hour": int(shadow or 0),
        "flights_last_hour": int(flights or 0),
        "stale_metar_share": (stale or 0) / champion if champion else None,
        "mean_p_del15": None if mean_p is None else float(mean_p),
        "last_prediction_written": last_write,
        "labels_known": int((labels or (0, None))[0] or 0),
        "label_base_rate": None if not labels or labels[1] is None else float(labels[1]),
    }


def monitoring_metrics(connection: Any, run: RunView) -> pd.DataFrame:
    """Each headline metric's latest value from the monitor job (T5.2); empty until it runs.

    Data quality has 6-hour windows and performance and drift daily ones, so "the latest window"
    would show only data quality; each metric's own latest window is taken instead. Per-feature
    missing rates and slices other than the whole window and its time triggers stay on Grafana.
    """
    rows = connection.execute(
        """SELECT DISTINCT ON (metric, slice, model_alias)
                  window_start, window_end, metric, slice, model_version, model_alias, value
             FROM cascade.monitoring_metrics
            WHERE sim_run_id = %(run)s AND slice IN ('all', 'trigger=time')
            ORDER BY metric, slice, model_alias, window_end DESC, computed_at DESC""",
        {"run": run.sim_run_id},
    ).fetchall()
    columns = [
        "window_start",
        "window_end",
        "metric",
        "slice",
        "model_version",
        "model_alias",
        "value",
    ]
    return pd.DataFrame(rows, columns=columns)


def latest_drift(connection: Any, run: RunView) -> dict[str, Any] | None:
    """The latest drift report of the run, if the monitor job has written one."""
    row = connection.execute(
        """SELECT window_end, model_version, share_drifted, drifted_features
             FROM cascade.drift_reports WHERE sim_run_id = %(run)s
            ORDER BY window_end DESC, computed_at DESC LIMIT 1""",
        {"run": run.sim_run_id},
    ).fetchone()
    if row is None:
        return None
    return {
        "window_end": row[0],
        "model_version": row[1],
        "share_drifted": row[2],
        "features": row[3],
    }


def open_alerts(connection: Any, run: RunView, limit: int = 20) -> pd.DataFrame:
    """Alerts nobody has acknowledged, newest first: this run's, and service alerts without a run.

    Alerts of earlier runs are left out, because a drill from last week says nothing about what
    the controller is looking at; the Grafana board lists the newest of every run.
    """
    rows = connection.execute(
        """SELECT created_at, severity, rule, sim_run_id, message, action
             FROM cascade.alerts
            WHERE NOT acknowledged AND (sim_run_id = %(run)s OR sim_run_id IS NULL)
            ORDER BY created_at DESC LIMIT %(limit)s""",
        {"run": run.sim_run_id, "limit": limit},
    ).fetchall()
    return pd.DataFrame(
        rows, columns=["created_at", "severity", "rule", "sim_run_id", "message", "action"]
    )


# --- ML lifecycle page and the outcomes chart ----------------------------------------------------

DAY = timedelta(hours=24)
LATE = timedelta(minutes=15)  # del15, the project's definition of a late departure


def last_day(connection: Any, run: RunView) -> dict[str, Any]:
    """What the pipeline handled in the last 24 simulated hours, one number per stage.

    ``from_the_future`` counts scores whose newest input was observed after the score was made. It
    is zero by design; counting it on the stored rows is the proof (golden rule 1).
    """
    window = {"run": run.sim_run_id, "from": run.sim_now - DAY, "now": run.sim_now}
    scores = connection.execute(
        """SELECT count(*) FILTER (WHERE NOT is_shadow), count(*) FILTER (WHERE is_shadow),
                  count(*) FILTER (WHERE max_source_time > snapshot_time),
                  count(*) FILTER (WHERE NOT is_shadow AND trigger LIKE 'event:%%')
             FROM cascade.predictions
            WHERE sim_run_id = %(run)s AND snapshot_time > %(from)s AND snapshot_time <= %(now)s""",
        window,
    ).fetchone()
    flights = connection.execute(
        """SELECT count(*), count(*) FILTER (WHERE l.label_available_at <= %(now)s)
             FROM cascade.flights f
             LEFT JOIN cascade.labels l ON l.sim_run_id = f.sim_run_id AND l.flight_id = f.flight_id
            WHERE f.sim_run_id = %(run)s AND f.sched_dep_utc > %(from)s
              AND f.sched_dep_utc <= %(now)s""",
        window,
    ).fetchone()
    scores, flights = scores or (0, 0, 0, 0), flights or (0, 0)
    return {
        "scores": int(scores[0]),
        "shadow_scores": int(scores[1]),
        "from_the_future": int(scores[2]),
        "event_scores": int(scores[3]),
        "flights": int(flights[0]),
        "outcomes": int(flights[1]),
    }


def outcomes(connection: Any, run: RunView, horizon_min: int) -> pd.DataFrame:
    """Flights of the last 24 h whose lateness is settled, with the champion's score for each.

    The score is the one made ``horizon_min`` before departure. A flight counts once its schedule
    is 15 minutes past: by then it left on time, was cancelled (left out) or is late, whether it
    has gone or not. Waiting for the gate-out instead would drop the flights that are late now.
    """
    rows = connection.execute(
        """SELECT f.origin, f.sched_dep_utc, p.p_del15,
                  NOT (coalesce(l.label_available_at <= %(now)s, false) AND NOT l.del15)
             FROM cascade.flights f
             JOIN LATERAL (
                  SELECT p_del15 FROM cascade.predictions
                   WHERE sim_run_id = f.sim_run_id AND flight_id = f.flight_id AND NOT is_shadow
                     AND trigger = %(trigger)s
                   ORDER BY created_at DESC LIMIT 1) p ON true
             LEFT JOIN cascade.labels l ON l.sim_run_id = f.sim_run_id AND l.flight_id = f.flight_id
            WHERE f.sim_run_id = %(run)s AND f.sched_dep_utc > %(from)s
              AND f.sched_dep_utc <= %(settled)s
              AND NOT (coalesce(l.cancelled, false) AND l.label_available_at <= %(now)s)""",
        {
            "run": run.sim_run_id,
            "from": run.sim_now - DAY,
            "settled": run.sim_now - LATE,
            "now": run.sim_now,
            "trigger": f"time:h{horizon_min}",
        },
    ).fetchall()
    frame = pd.DataFrame(rows, columns=["origin", "sched_dep_utc", "p_del15", "late"])
    return frame.astype({"p_del15": float, "late": bool})


def caught(frame: pd.DataFrame, share: float) -> float | None:
    """Share of the late flights among the ``share`` of flights with the highest probability."""
    late = int(frame["late"].sum()) if not frame.empty else 0
    if not late:
        return None
    listed = frame.nlargest(max(1, round(len(frame) * share)), "p_del15")
    return float(listed["late"].sum() / late)
