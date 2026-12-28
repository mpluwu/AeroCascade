"""The Makefile: every target does something, is documented and calls a command that exists."""

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cascade.cli import app
from cascade.reporting.assets import MEASURED

REPO_ROOT = Path(__file__).resolve().parents[2]
MAKEFILE = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
TARGETS = re.findall(r"^([a-z][a-z-]*):.*## ", MAKEFILE, re.MULTILINE)
COMMANDS = sorted(set(re.findall(r"\$\(UV_RUN\) cascade ([a-z-]+) ([a-z-]+)", MAKEFILE)))


def test_every_documented_target_is_phony_and_the_other_way_round() -> None:
    phony = re.search(r"^\.PHONY: ((?:.*\\\n)*.*)$", MAKEFILE, re.MULTILINE)
    assert phony is not None
    names = phony.group(1).replace("\\\n", " ").split()
    assert sorted(names) == sorted(TARGETS)
    assert len(set(names)) == len(names)


def test_the_specification_lists_exactly_these_targets() -> None:
    chapter = (REPO_ROOT / "docs/spec/08_infrastructure_ci_testing.md").read_text("utf-8")
    section = chapter.split("## 4. Makefile targets")[1].split("`")[3]
    listed = {part.split()[0] for part in section.replace("\n", " ").split(",")}
    assert listed == set(TARGETS)


def test_every_make_command_the_docs_and_the_manifest_name_exists() -> None:
    texts = {path: path.read_text("utf-8") for path in (REPO_ROOT / "docs").rglob("*.md")}
    texts[REPO_ROOT / "README.md"] = (REPO_ROOT / "README.md").read_text("utf-8")
    named = {
        (str(path.relative_to(REPO_ROOT)), target)
        for path, text in texts.items()
        for target in re.findall(r"(?:`|^)make ([a-z][a-z-]*)", text, re.MULTILINE)
    }
    named |= {
        ("the manifest", target)
        for text in MEASURED.values()
        for target in re.findall(r"\(make ([a-z-]+)\)", text)
    }
    assert len(named) > 30  # the pattern still finds them
    assert not {pair for pair in named if pair[1] not in TARGETS}


def test_no_target_is_a_placeholder() -> None:
    assert "not implemented" not in MAKEFILE
    recipes = re.findall(r"^([a-z][a-z-]*):(.*)\n((?:\t.*\n)*)", MAKEFILE, re.MULTILINE)
    for name, line, recipe in recipes:
        prerequisites = line.split("##")[0].strip()
        assert recipe or prerequisites, f"{name} does nothing"


@pytest.mark.parametrize(("group", "command"), COMMANDS)
def test_every_cascade_command_in_the_makefile_exists(group: str, command: str) -> None:
    result = CliRunner().invoke(app, [group, command, "--help"])
    assert result.exit_code == 0, f"cascade {group} {command}: {result.output}"
