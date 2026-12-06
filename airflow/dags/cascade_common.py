"""Shared pieces of the Cascade DAGs: the CLI path, default arguments and the retrain DAG.

The DAG files hold no business logic (07 §7, ADR-008): every task is one call of the ``cascade``
CLI in the isolated venv of the Airflow image, so a task does exactly what the same command does
on a laptop, and its tests are the CLI's tests.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import DAG, Param

CLI = "/opt/cascade-venv/bin/cascade"
START = datetime(2026, 11, 1, tzinfo=UTC)
DEFAULT_ARGS = {
    "owner": "cascade",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}
# A rejected gate or an unpublished month exits with this code, which BashOperator marks skipped.
SKIP = 99
TAGS = ["cascade"]


def cli(arguments: str) -> str:
    """The bash command for one ``cascade`` call."""
    return f"{CLI} {arguments}"


def retrain_dag(dag_id: str, description: str, reason: str) -> DAG:
    """``build_dataset -> train_evaluate_register -> trigger cascade_evaluate_and_promote``.

    ``conf``: ``cutoff`` (ISO instant, required), ``reason``, ``tune`` and ``sim_run_id``. One task
    trains, evaluates and registers, because one MLflow run holds the fit, its evaluation report
    and the registered version; splitting it would mean passing a model between processes.
    """
    with DAG(
        dag_id,
        description=description,
        schedule=None,
        start_date=START,
        catchup=False,
        max_active_runs=1,
        default_args=DEFAULT_ARGS,
        tags=TAGS,
        params={
            "cutoff": Param(type="string", description="What the retrain may know (ISO UTC)"),
            "reason": Param(reason, enum=["manual", "new_month", "alert"]),
            "tune": Param(False, type="boolean"),
            "sim_run_id": Param(None, type=["null", "string"]),
        },
        render_template_as_native_obj=False,
    ) as dag:
        build = BashOperator(
            task_id="build_dataset",
            bash_command=cli("train retrain-dataset --cutoff '{{ params.cutoff }}'"),
            execution_timeout=timedelta(minutes=60),
        )
        train = BashOperator(
            task_id="train_evaluate_register",
            bash_command=cli(
                "train retrain --skip-dataset --cutoff '{{ params.cutoff }}' "
                "--reason '{{ params.reason }}'"
                "{% if params.tune %} --tune{% endif %}"
                "{% if params.sim_run_id %} --sim-run-id '{{ params.sim_run_id }}'{% endif %}"
            ),
            execution_timeout=timedelta(minutes=90),
        )
        gate = TriggerDagRunOperator(
            task_id="trigger_evaluate_and_promote",
            trigger_dag_id="cascade_evaluate_and_promote",
            conf={
                "challenger": "{{ ti.xcom_pull(task_ids='train_evaluate_register') }}",
                "sim_run_id": "{{ params.sim_run_id or '' }}",
            },
        )
        build >> train >> gate
    return dag
