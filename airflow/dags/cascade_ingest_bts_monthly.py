"""``cascade_ingest_bts_monthly``: notice a new BTS month, build it, retrain on it (07 §7).

Daily at 05:17 UTC ``check_new_month`` asks BTS whether the month after the newest ingested one is
published; until it is, the task exits 99 and every later task is skipped. Once it is, the month
goes through the same commands as ``make data-full``/``make features`` for that month alone, with
``scope.data_end`` raised to it, and a retrain is started with the cutoff at the end of the month,
so the new month is the holdout of the gate and tuning runs (the scheduled monthly retrain).

Order, as the code needs it: validation re-runs the suites on the normalized month (T2.3), so it
comes after normalize; a month's snapshots join the statistics of that month, so its statistics
are computed before the backfill, and the next month's afterwards (07 §7 names that step
``refresh_stats``). ``params.month`` forces a month, for a rerun or a test.
"""

from datetime import timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import DAG, Param
from cascade_common import DEFAULT_ARGS, SKIP, START, TAGS, cli

MONTH = "{{ ti.xcom_pull(task_ids='check_new_month') }}"
# The first day after the month, 00:00 UTC: the retrain's cutoff, and the month for its stats.
NEXT = (
    "{{ (macros.datetime.strptime(ti.xcom_pull(task_ids='check_new_month') + '-01', '%Y-%m-%d')"
    " + macros.timedelta(days=32)).strftime('%Y-%m') }}"
)
SCOPE = {"CASCADE__SCOPE__DATA_END": MONTH}

with DAG(
    "cascade_ingest_bts_monthly",
    description="New BTS month: ingest, validate, events, features, statistics, retrain",
    schedule="17 5 * * *",
    start_date=START,
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=TAGS,
    params={"month": Param(None, type=["null", "string"], description="YYYY-MM to force")},
) as dag:
    check = BashOperator(
        task_id="check_new_month",
        bash_command=cli(
            "ingest next-month{% if params.month %} --month '{{ params.month }}'{% endif %}"
        ),
        skip_on_exit_code=SKIP,
    )

    def step(task_id: str, commands: list[str], minutes: int = 60) -> BashOperator:
        return BashOperator(
            task_id=task_id,
            bash_command=" && ".join(cli(command) for command in commands),
            env=SCOPE,
            append_env=True,
            execution_timeout=timedelta(minutes=minutes),
        )

    download = step(
        "download",
        [
            f"ingest bts --start {MONTH} --end {MONTH}",
            "ref airports",
            f"ingest metar --start {MONTH} --end {MONTH}",
        ],
    )
    normalize = step(
        "normalize",
        [
            f"normalize flights --start {MONTH} --end {MONTH}",
            f"normalize metar --start {MONTH} --end {MONTH}",
        ],
    )
    validate = step(
        "validate",
        [
            f"validate flights --start {MONTH} --end {MONTH}",
            f"validate metar --start {MONTH} --end {MONTH}",
        ],
    )
    events = step("build_events", [f"events build --start {MONTH} --end {MONTH}"])
    month_stats = step("month_stats", [f"features stats --start {MONTH} --end {MONTH}"])
    backfill = step("backfill_features", [f"features backfill --start {MONTH} --end {MONTH}"], 120)
    refresh = step("refresh_stats", [f"features stats --start {NEXT} --end {NEXT}"])
    retrain = TriggerDagRunOperator(
        task_id="trigger_train_challenger",
        trigger_dag_id="cascade_train_challenger",
        conf={"cutoff": NEXT + "-01T00:00:00Z", "reason": "new_month", "tune": True},
    )
    check >> download >> normalize >> validate >> events >> month_stats
    month_stats >> backfill >> refresh >> retrain
