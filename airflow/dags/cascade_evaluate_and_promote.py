"""``cascade_evaluate_and_promote``: gate a challenger, promote or keep it, report (07 §6-7).

``cascade registry gate`` promotes on a pass and records the decision (MLflow tags, report files,
an info row in ``cascade.alerts``). A rejection is a normal outcome, not a failure: the version
stays challenger and keeps scoring in shadow, so the gate task ends *skipped*, and ``report``
prints where the aliases point either way.
"""

from datetime import timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param
from cascade_common import DEFAULT_ARGS, SKIP, START, TAGS, cli

with DAG(
    "cascade_evaluate_and_promote",
    description="Holdout gate: challenger against champion; promote on a pass",
    schedule=None,
    start_date=START,
    catchup=False,
    max_active_runs=1,
    default_args={**DEFAULT_ARGS, "retries": 0},
    tags=TAGS,
    params={
        "challenger": Param(None, type=["null", "string"], description="Default: the alias"),
        "sim_run_id": Param(None, type=["null", "string"]),
    },
) as dag:
    gate = BashOperator(
        task_id="gate",
        bash_command=cli(
            f"registry gate --rejected-exit-code {SKIP}"
            "{% if params.challenger %} --challenger '{{ params.challenger }}'{% endif %}"
            "{% if params.sim_run_id %} --sim-run-id '{{ params.sim_run_id }}'{% endif %}"
        ),
        skip_on_exit_code=SKIP,
        execution_timeout=timedelta(minutes=30),
    )
    report = BashOperator(
        task_id="report",
        bash_command=cli("registry aliases"),
        trigger_rule="all_done",
    )
    gate >> report
