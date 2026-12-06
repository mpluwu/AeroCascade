"""``cascade_retrain_on_alert``: the same retrain, started by the monitor's PerformanceDrop.

The monitor posts ``conf = {"cutoff": ..., "reason": "alert", "sim_run_id": ...}`` through the
REST API (``cascade.monitoring.airflow``); the cutoff is the sim clock when the alert was raised,
so the challenger only sees what was known then (07 §6).
"""

from cascade_common import retrain_dag

dag = retrain_dag(
    "cascade_retrain_on_alert",
    "Retrain at the cutoff of a PerformanceDrop alert and gate the challenger",
    reason="alert",
)
