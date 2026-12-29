"""``cascade_monitoring``: one monitor pass over the active sim runs, every hour (07 §4, §7).

The monitor service runs the same pass every 30 s during a replay; this hourly run is the one
that survives a monitor container that is down, and the place a pass is visible in Airflow.
"""

from datetime import timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG
from cascade_common import DEFAULT_ARGS, START, TAGS, cli

with DAG(
    "cascade_monitoring",
    description="Monitor pass: data quality, drift, delayed-label performance, alerts",
    schedule="7 * * * *",
    start_date=START,
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=TAGS,
) as dag:
    BashOperator(
        task_id="monitor_pass",
        bash_command=cli("monitor run --all-active"),
        execution_timeout=timedelta(minutes=30),
    )
