"""CLI contract: every command group exists and documents the task that delivers it."""

import re

import pytest
from typer.testing import CliRunner

from cascade.cli import app

GROUPS = (
    "ref",
    "ingest",
    "normalize",
    "validate",
    "kafka",
    "events",
    "features",
    "train",
    "evaluate",
    "registry",
    "replay",
    "stream",
    "live",
    "monitor",
    "report",
    "demo",
    "check",
)

# Typer forces colors when GITHUB_ACTIONS or FORCE_COLOR is set, which would split words in CI.
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")

runner = CliRunner()


def _help_text(*args: str) -> str:
    """Return the plain text of ``cascade <args> --help``, failing if it does not exit 0."""
    result = runner.invoke(app, [*args, "--help"])
    assert result.exit_code == 0, result.output
    return ANSI_ESCAPE.sub("", result.output)


@pytest.mark.parametrize("group", GROUPS)
def test_group_is_listed_in_top_level_help(group: str) -> None:
    # Match the start of a table row. A bare substring test is too weak: "ref" also appears inside
    # "reference" in the help text, so it would pass with the group missing.
    assert re.search(rf"^[\s│|]*{group}\s", _help_text(), flags=re.MULTILINE)


def test_cli_registers_exactly_the_expected_groups() -> None:
    assert sorted(group.name for group in app.registered_groups) == sorted(GROUPS)


@pytest.mark.parametrize("group", GROUPS)
def test_group_help_exits_zero_and_names_its_task(group: str) -> None:
    assert re.search(r"\bT\d+\.\d+\b", _help_text(group))


@pytest.mark.parametrize("group", GROUPS)
def test_bare_group_prints_help(group: str) -> None:
    # Click may exit 0 or 2 here depending on its version, so only the behavior is asserted. The
    # usage line must name the group: an unknown command also prints "Usage", for the parent only.
    output = ANSI_ESCAPE.sub("", runner.invoke(app, [group]).output)
    assert re.search(rf"Usage: \S+ {group} ", output)


@pytest.mark.parametrize(
    ("group", "command"),
    [("kafka", "create-topics"), ("kafka", "list-topics"), ("check", "core")],
)
def test_delivered_commands_exist(group: str, command: str) -> None:
    assert re.search(rf"^[\s│|]*{command}\s", _help_text(group), flags=re.MULTILINE)


def test_check_core_documents_the_no_docker_flag() -> None:
    assert "--no-docker" in _help_text("check", "core")


def test_kafka_commands_exit_non_zero_when_the_broker_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The real call replaces the root log handler for the whole process, and this runner's stream
    # closes when it returns, so other tests would then log into a closed file.
    monkeypatch.setattr("cascade.common.logs.configure_logging", lambda *_a, **_k: None)
    # A closed local port, with a short timeout through the same env override compose uses.
    environment = {
        "CASCADE__KAFKA__BOOTSTRAP_SERVERS": "127.0.0.1:1",
        "CASCADE__KAFKA__ADMIN_TIMEOUT_S": "1",
    }
    for command in ("create-topics", "list-topics"):
        result = runner.invoke(app, ["kafka", command], env=environment)
        assert result.exit_code == 1, result.output
