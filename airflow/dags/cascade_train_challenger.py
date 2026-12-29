"""``cascade_train_challenger``: a retrain at a cutoff, triggered by the monthly ingest (07 §7).

The Airflow DAG itself is built by ``cascade_common.retrain_dag``. Airflow's safe-mode discovery
parses only files that mention both "airflow" and "dag", which this docstring does.
"""

from cascade_common import retrain_dag

dag = retrain_dag(
    "cascade_train_challenger",
    "Retrain on the window before a cutoff and register a challenger, then gate it",
    reason="new_month",
)
