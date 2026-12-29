"""The Airflow DAGs (T5.4): their shape and every task's command, without Airflow installed.

Airflow lives only in its image (ADR-008), so these tests load the DAG files against a small
stand-in for the four names they import, render each task's Jinja template as Airflow would, and
parse the resulting command line with the real ``cascade`` CLI. A misspelt subcommand or option
fails here instead of in the scheduler. ``airflow dags test`` in the image runs them for real
(``tests/integration/test_airflow.py``).
"""

from __future__ import annotations

import ast
import importlib
import shlex
import sys
import types
from collections.abc import Iterator
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any, ClassVar

import jinja2
import pytest
from typer.main import get_command

from cascade.cli import NOT_PUBLISHED_EXIT, app
from cascade.common.config import load_settings
from cascade.monitoring.alerts import Alert, retrain_conf

DAG_DIR = Path(__file__).resolve().parents[2] / "airflow" / "dags"
CLI = "/opt/cascade-venv/bin/cascade"
EXPECTED = {
    "cascade_ingest_bts_monthly": "17 5 * * *",
    "cascade_train_challenger": None,
    "cascade_evaluate_and_promote": None,
    "cascade_retrain_on_alert": None,
    "cascade_monitoring": "7 * * * *",
}
ALLOWED_IMPORTS = ("__future__", "datetime", "airflow", "cascade_common")


# --- A stand-in for the Airflow names the DAG files use ------------------------------------------


class FakeDAG:
    """Records its keyword arguments and the tasks created inside its ``with`` block."""

    open: ClassVar[list[FakeDAG]] = []
    loaded: ClassVar[dict[str, FakeDAG]] = {}

    def __init__(self, dag_id: str, **kwargs: Any) -> None:
        self.dag_id = dag_id
        self.kwargs = kwargs
        self.tasks: dict[str, FakeOperator] = {}

    def __enter__(self) -> FakeDAG:
        FakeDAG.open.append(self)
        return self

    def __exit__(self, *exc: object) -> None:
        FakeDAG.open.pop()
        FakeDAG.loaded[self.dag_id] = self


class FakeOperator:
    """An operator: its keyword arguments and the ids of the tasks downstream of it."""

    kind = "operator"

    def __init__(self, task_id: str, **kwargs: Any) -> None:
        self.task_id = task_id
        self.kwargs = kwargs
        self.downstream: set[str] = set()
        FakeDAG.open[-1].tasks[task_id] = self

    def __rshift__(self, other: FakeOperator) -> FakeOperator:
        self.downstream.add(other.task_id)
        return other


class FakeBash(FakeOperator):
    kind = "bash"


class FakeTrigger(FakeOperator):
    kind = "trigger"


class FakeParam:
    def __init__(self, default: Any = None, **schema: Any) -> None:
        self.default = default
        self.schema = schema


def fake_modules() -> dict[str, types.ModuleType]:
    """``airflow.sdk`` and the two operator modules, holding the fakes."""
    modules = {}
    for name in (
        "airflow",
        "airflow.sdk",
        "airflow.providers",
        "airflow.providers.standard",
        "airflow.providers.standard.operators",
        "airflow.providers.standard.operators.bash",
        "airflow.providers.standard.operators.trigger_dagrun",
    ):
        modules[name] = types.ModuleType(name)
    modules["airflow.sdk"].DAG = FakeDAG  # type: ignore[attr-defined]
    modules["airflow.sdk"].Param = FakeParam  # type: ignore[attr-defined]
    modules["airflow.providers.standard.operators.bash"].BashOperator = FakeBash  # type: ignore[attr-defined]
    modules[  # type: ignore[attr-defined]
        "airflow.providers.standard.operators.trigger_dagrun"
    ].TriggerDagRunOperator = FakeTrigger
    return modules


@pytest.fixture(scope="module")
def dags() -> Iterator[dict[str, FakeDAG]]:
    """Every DAG file in ``airflow/dags``, loaded against the fakes."""
    FakeDAG.loaded.clear()
    names = sorted(path.stem for path in DAG_DIR.glob("*.py"))
    with pytest.MonkeyPatch.context() as patch:
        for name, module in fake_modules().items():
            patch.setitem(sys.modules, name, module)
        patch.syspath_prepend(str(DAG_DIR))
        try:
            for name in names:
                importlib.import_module(name)
            yield dict(FakeDAG.loaded)
        finally:
            for name in names:
                sys.modules.pop(name, None)


# --- Rendering and parsing -----------------------------------------------------------------------


class FakeTaskInstance:
    def __init__(self, xcom: dict[str, str]) -> None:
        self.xcom = xcom

    def xcom_pull(self, task_ids: str) -> str:
        return self.xcom[task_ids]


def render(template: str, params: dict[str, Any], xcom: dict[str, str] | None = None) -> str:
    """A template rendered with what Airflow puts in the context for it."""
    environment = jinja2.Environment(undefined=jinja2.StrictUndefined)
    macros = types.SimpleNamespace(datetime=datetime, timedelta=timedelta)
    return environment.from_string(template).render(
        params=params, ti=FakeTaskInstance(xcom or {}), macros=macros
    )


def parameters(dag: FakeDAG, conf: dict[str, Any]) -> dict[str, Any]:
    """The DAG's params with a trigger's ``conf`` on top, as a run sees them."""
    defaults = {name: param.default for name, param in dag.kwargs.get("params", {}).items()}
    return {**defaults, **conf}


def parse(command: str) -> list[list[str]]:
    """Each ``cascade`` call of a bash command, parsed by the real CLI; raises on a bad call."""
    calls = []
    for part in command.split(" && "):
        words = shlex.split(part)
        assert words[0] == CLI, part
        # Typer carries its own copy of Click, so a group is told apart by having subcommands.
        current: Any = get_command(app)
        rest = words[1:]
        path = []
        while hasattr(current, "commands"):
            name, *rest = rest
            assert name in current.commands, f"no command {' '.join([*path, name])}"
            current = current.commands[name]
            path.append(name)
        current.make_context(" ".join(path), list(rest))
        calls.append([*path, *rest])
    return calls


def bash_calls(dag: FakeDAG, conf: dict[str, Any], xcom: dict[str, str]) -> dict[str, Any]:
    """Every bash task's rendered command, parsed."""
    params = parameters(dag, conf)
    return {
        task_id: parse(render(task.kwargs["bash_command"], params, xcom))
        for task_id, task in dag.tasks.items()
        if task.kind == "bash"
    }


# --- Tests ---------------------------------------------------------------------------------------


def test_the_dags_are_the_ones_of_the_spec(dags: dict[str, FakeDAG]) -> None:
    assert {dag_id: dag.kwargs["schedule"] for dag_id, dag in dags.items()} == EXPECTED
    for dag in dags.values():
        assert dag.kwargs["catchup"] is False
        assert dag.kwargs["start_date"].tzinfo is not None
        assert dag.kwargs["max_active_runs"] == 1


def test_dag_files_hold_no_business_logic() -> None:
    # Only Airflow and the shared helpers: the work is in the cascade CLI (07 §7, ADR-008).
    for path in DAG_DIR.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            for module in modules:
                assert module.split(".")[0] in ALLOWED_IMPORTS, f"{path.name} imports {module}"


def test_airflow_discovers_every_dag_file() -> None:
    # DAG_DISCOVERY_SAFE_MODE: Airflow skips a file that does not mention both words. A file that
    # only calls a helper (cascade_train_challenger.py) was silently missing from the scheduler.
    for path in DAG_DIR.glob("cascade_*.py"):
        if path.name == "cascade_common.py":
            continue
        text = path.read_text(encoding="utf-8").lower()
        assert "airflow" in text and "dag" in text, path.name


def test_every_bash_task_calls_the_isolated_cli(dags: dict[str, FakeDAG]) -> None:
    for dag in dags.values():
        for task in dag.tasks.values():
            if task.kind == "bash":
                assert task.kwargs["bash_command"].startswith(CLI), task.task_id


def test_the_monthly_dag_builds_the_published_month(dags: dict[str, FakeDAG]) -> None:
    dag = dags["cascade_ingest_bts_monthly"]
    calls = bash_calls(dag, {}, {"check_new_month": "2026-09"})
    assert calls["check_new_month"] == [["ingest", "next-month"]]
    assert ["ingest", "bts", "--start", "2026-09", "--end", "2026-09"] in calls["download"]
    assert ["features", "backfill", "--start", "2026-09", "--end", "2026-09"] in calls[
        "backfill_features"
    ]
    # The month's statistics before its snapshots, the next month's afterwards.
    assert calls["month_stats"] == [["features", "stats", "--start", "2026-09", "--end", "2026-09"]]
    assert calls["refresh_stats"] == [
        ["features", "stats", "--start", "2026-10", "--end", "2026-10"]
    ]
    # Unpublished means skipped, not failed.
    assert dag.tasks["check_new_month"].kwargs["skip_on_exit_code"] == NOT_PUBLISHED_EXIT
    order = ["check_new_month", "download", "normalize", "validate", "build_events"]
    order += ["month_stats", "backfill_features", "refresh_stats", "trigger_train_challenger"]
    for upstream, downstream in pairwise(order):
        assert dag.tasks[upstream].downstream == {downstream}
    env = dag.tasks["download"].kwargs["env"]
    assert render(env["CASCADE__SCOPE__DATA_END"], {}, {"check_new_month": "2026-09"}) == "2026-09"
    assert dag.tasks["download"].kwargs["append_env"] is True


@pytest.mark.parametrize(("month", "following"), [("2026-09", "2026-10"), ("2026-12", "2027-01")])
def test_the_monthly_retrain_is_cut_at_the_end_of_the_month(
    dags: dict[str, FakeDAG], month: str, following: str
) -> None:
    dag = dags["cascade_ingest_bts_monthly"]
    trigger = dag.tasks["trigger_train_challenger"]
    assert trigger.kwargs["trigger_dag_id"] == "cascade_train_challenger"
    conf = {
        key: render(value, {}, {"check_new_month": month}) if isinstance(value, str) else value
        for key, value in trigger.kwargs["conf"].items()
    }
    assert conf == {"cutoff": f"{following}-01T00:00:00Z", "reason": "new_month", "tune": True}
    params = parameters(dags["cascade_train_challenger"], conf)
    calls = bash_calls(dags["cascade_train_challenger"], params, {})
    assert "--tune" in calls["train_evaluate_register"][0]


@pytest.mark.parametrize("dag_id", ["cascade_train_challenger", "cascade_retrain_on_alert"])
def test_a_retrain_builds_trains_and_hands_its_version_to_the_gate(
    dags: dict[str, FakeDAG], dag_id: str
) -> None:
    dag = dags[dag_id]
    conf = {"cutoff": "2026-07-15T13:00:00Z", "sim_run_id": "sim-1"}
    calls = bash_calls(dag, conf, {})
    assert calls["build_dataset"] == [["train", "retrain-dataset", "--cutoff", conf["cutoff"]]]
    train = calls["train_evaluate_register"][0]
    assert train[:3] == ["train", "retrain", "--skip-dataset"]
    assert "--tune" not in train and train[train.index("--sim-run-id") + 1] == "sim-1"
    trigger = dag.tasks["trigger_evaluate_and_promote"]
    assert trigger.kwargs["trigger_dag_id"] == "cascade_evaluate_and_promote"
    params = parameters(dag, conf)
    handed = {
        key: render(value, params, {"train_evaluate_register": "6"})
        for key, value in trigger.kwargs["conf"].items()
    }
    assert handed == {"challenger": "6", "sim_run_id": "sim-1"}
    gate = bash_calls(dags["cascade_evaluate_and_promote"], handed, {})["gate"][0]
    assert gate == [
        "registry",
        "gate",
        "--rejected-exit-code",
        str(NOT_PUBLISHED_EXIT),
        "--challenger",
        "6",
        "--sim-run-id",
        "sim-1",
    ]


def test_without_a_sim_run_the_gate_uses_the_holdout_only(dags: dict[str, FakeDAG]) -> None:
    dag = dags["cascade_train_challenger"]
    params = parameters(dag, {"cutoff": "2026-10-01T00:00:00Z"})
    handed = {
        key: render(value, params, {"train_evaluate_register": "7"})
        for key, value in dag.tasks["trigger_evaluate_and_promote"].kwargs["conf"].items()
    }
    gate = bash_calls(dags["cascade_evaluate_and_promote"], handed, {})["gate"][0]
    assert "--sim-run-id" not in gate


def test_a_rejection_is_skipped_and_the_report_still_runs(dags: dict[str, FakeDAG]) -> None:
    dag = dags["cascade_evaluate_and_promote"]
    assert dag.tasks["gate"].kwargs["skip_on_exit_code"] == NOT_PUBLISHED_EXIT
    assert dag.tasks["gate"].downstream == {"report"}
    assert dag.tasks["report"].kwargs["trigger_rule"] == "all_done"
    assert bash_calls(dag, {}, {})["report"] == [["registry", "aliases"]]


def test_the_monitor_triggers_a_dag_that_takes_its_conf(dags: dict[str, FakeDAG]) -> None:
    settings = load_settings()
    dag = dags[settings.airflow.retrain_dag_id]
    alert = Alert(
        rule="PerformanceDrop",
        severity="critical",
        sim_run_id="sim-1",
        message="m",
        action="retrain",
        dedupe_key="k",
        payload={"cutoff": "2026-07-15T13:00:00Z", "model_version": "4"},
    )
    conf = retrain_conf(alert)
    assert {"cutoff", "reason", "sim_run_id"} <= set(dag.kwargs["params"])
    assert conf["reason"] in dag.kwargs["params"]["reason"].schema["enum"]
    calls = bash_calls(dag, conf, {})
    assert "--reason" in calls["train_evaluate_register"][0]
    assert calls["train_evaluate_register"][0][-2:] == ["--sim-run-id", "sim-1"]


def test_the_monitoring_dag_runs_one_pass_over_active_runs(dags: dict[str, FakeDAG]) -> None:
    assert bash_calls(dags["cascade_monitoring"], {}, {}) == {
        "monitor_pass": [["monitor", "run", "--all-active"]]
    }
