"""Rules for the CI workflow, checked without GitHub.

T0.4's promise is that the commands CI runs are the commands a laptop runs. Nothing would notice if
the two drifted apart: a check removed from the workflow still gives a green run, and a project with
no remote never runs the workflow at all. So the promise is checked here, in a suite that does run.
"""

import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_FILE = REPO_ROOT / ".github" / "workflows" / "ci.yml"
APP_DOCKERFILE = REPO_ROOT / "infra" / "docker" / "app.Dockerfile"


def workflow() -> dict[Any, Any]:
    """Parse the workflow file."""
    loaded: dict[Any, Any] = yaml.safe_load(WORKFLOW_FILE.read_text(encoding="utf-8"))
    return loaded


def steps() -> list[dict[str, Any]]:
    """Return the steps of the only job."""
    jobs = workflow()["jobs"]
    assert len(jobs) == 1, "these rules assume one job; extend them when a second one appears"
    found: list[dict[str, Any]] = next(iter(jobs.values()))["steps"]
    return found


def blocking_make_steps() -> list[str]:
    """Return the ``make`` commands that can turn a commit red, in order."""
    return [
        step["run"]
        for step in steps()
        if step.get("run", "").startswith("make ") and not step.get("continue-on-error")
    ]


def dry_run(*targets: str) -> str:
    """Return the recipe lines make would run, without running them."""
    result = subprocess.run(
        ["make", "--dry-run", "--no-print-directory", *targets],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def test_workflow_runs_lint_typecheck_and_test_in_order() -> None:
    # T1.10 adds "make smoke" to this list on purpose, together with the Makefile.
    assert blocking_make_steps() == ["make lint", "make typecheck", "make test"]


def test_make_ci_runs_exactly_what_the_workflow_runs() -> None:
    # Compares what would really execute, not target names: a recipe added under `ci:` fails, and so
    # does a different order.
    targets = [command.removeprefix("make ") for command in blocking_make_steps()]
    assert dry_run("ci") == dry_run(*targets)


def test_no_condition_can_switch_a_check_off() -> None:
    # A step or job with `if: false` still shows a green run, and the command text is unchanged.
    job = next(iter(workflow()["jobs"].values()))
    assert "if" not in job
    assert "continue-on-error" not in job
    for step in steps():
        if step.get("run", "").startswith("make "):
            assert "if" not in step, step["run"]


def test_ci_recipes_cannot_hide_a_failure() -> None:
    # A leading "-" or "|| true" makes make ignore the failure, so `make ci` would exit 0 on red.
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    targets = [command.removeprefix("make ") for command in blocking_make_steps()]
    found = 0
    for target in targets:
        block = re.search(rf"^{target}:.*\n((?:\t.*\n)+)", makefile, re.MULTILINE)
        assert block is not None, target
        for line in block.group(1).splitlines():
            found += 1
            recipe = line.strip().lstrip("@")
            assert not recipe.startswith("-"), line
            assert "|| true" not in recipe and "|| :" not in recipe, line
            assert not re.search(r";\s*(true|:)\s*$", recipe), line
    assert found >= len(targets)


def test_no_workflow_step_needs_docker() -> None:
    # 08 section 7: unit tests must never need docker. The integration tests have their own workflow
    # later, so a step here that starts services would hide a unit test that depends on them.
    for step in steps():
        command = step.get("run", "")
        assert not re.search(r"\bdocker\b|\bup-core\b|\btest-integration\b", command), command


def test_workflow_runs_on_push_and_pull_request() -> None:
    # YAML 1.1 reads a bare `on` as the boolean true, so that is the key PyYAML returns.
    assert set(workflow()[True]) == {"push", "pull_request"}


def test_workflow_token_can_only_read() -> None:
    assert workflow()["permissions"] == {"contents": "read"}


def test_main_keeps_a_result_for_every_commit() -> None:
    # Unconditional cancelling would let the next push on main hide a red commit.
    assert workflow()["concurrency"]["cancel-in-progress"] == (
        "${{ github.event_name == 'pull_request' }}"
    )


def test_job_has_a_pinned_runner_and_a_time_limit() -> None:
    job = next(iter(workflow()["jobs"].values()))
    assert job["runs-on"] == "ubuntu-24.04"
    assert job["timeout-minutes"] > 0


def test_ci_uses_the_uv_version_the_images_use() -> None:
    setup_uv = next(s for s in steps() if s.get("uses", "").startswith("astral-sh/setup-uv@"))
    image_pin = re.search(r'"uv==([\d.]+)"', APP_DOCKERFILE.read_text(encoding="utf-8"))
    assert image_pin is not None
    assert setup_uv["with"]["version"] == image_pin.group(1)
    assert setup_uv["with"]["enable-cache"] is True


def test_libgomp_is_installed_before_the_first_check() -> None:
    # Importing LightGBM on a stock Ubuntu 24.04 fails without it (project notes).
    commands = [step.get("run", "") for step in steps()]
    install = next(i for i, command in enumerate(commands) if "libgomp1" in command)
    assert install < commands.index(blocking_make_steps()[0])


def test_audit_informs_but_cannot_fail_the_build() -> None:
    audits = [step for step in steps() if "audit" in step.get("run", "")]
    assert len(audits) == 1
    assert audits[0]["continue-on-error"] is True
