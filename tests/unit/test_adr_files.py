"""The ADR files and the list in 00 section 8 must agree.

project conventions names that table as the ADR list, and code comments cite ADRs by number, so a number with
no file, or a file the list does not know, leaves a reader at a dead end. The check on quoted
wording keeps a proposed ADR honest: until someone implements it, it may only repeat what the spec
plans.
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ADR_DIR = REPO_ROOT / "docs" / "adr"
OVERVIEW = REPO_ROOT / "docs" / "spec" / "00_overview.md"
SECTIONS = ["## Context", "## Decision", "## Alternatives", "## Consequences"]
PLANNED_MARKER = "Planned, to be confirmed when implemented:"


def listed_adrs() -> dict[str, str]:
    """Return the decision text of each row of the table in 00 section 8, by ADR number."""
    overview = OVERVIEW.read_text(encoding="utf-8")
    section = overview.split("## 8. Design decisions", 1)[1].split("\n## ", 1)[0]
    return dict(re.findall(r"^\| (\d{3}) \| (.+) \|$", section, flags=re.MULTILINE))


def adr_files() -> dict[str, Path]:
    """Return the ADR files by number, leaving out the template."""
    found = {path.name[:3]: path for path in ADR_DIR.glob("[0-9][0-9][0-9]-*.md")}
    found.pop("000")
    return found


def section_body(text: str, heading: str) -> str:
    """Return one section's text with whitespace flattened, so line wrapping does not matter."""
    body = text.split(f"{heading}\n", 1)[1].split("\n## ", 1)[0]
    return " ".join(body.split())


def proposed_numbers() -> list[str]:
    """Return the numbers of the ADRs still marked proposed."""
    return [
        number
        for number, path in sorted(adr_files().items())
        if "\nStatus: proposed\n" in path.read_text(encoding="utf-8")
    ]


def test_list_and_files_hold_the_same_numbers() -> None:
    assert sorted(listed_adrs()) == sorted(adr_files())


def test_numbers_have_no_gaps() -> None:
    numbers = sorted(int(number) for number in adr_files())
    assert numbers == list(range(1, len(numbers) + 1))


@pytest.mark.parametrize("number", sorted(adr_files()))
def test_file_follows_the_template(number: str) -> None:
    text = adr_files()[number].read_text(encoding="utf-8")
    assert re.match(rf"# ADR-{number}: \S", text)
    assert re.search(r"^Status: (proposed|accepted|superseded by ADR-\d{3})$", text, re.MULTILINE)
    positions = [text.index(f"{heading}\n") for heading in SECTIONS]
    assert positions == sorted(positions)
    for heading in SECTIONS:
        assert section_body(text, heading)


def test_every_proposed_adr_quotes_its_decision_from_the_list() -> None:
    numbers = proposed_numbers()
    assert numbers, "this test only means something while proposed ADRs exist"
    for number in numbers:
        decision = section_body(adr_files()[number].read_text(encoding="utf-8"), "## Decision")
        assert decision == f"{PLANNED_MARKER} {listed_adrs()[number]}"


def test_an_accepted_adr_is_not_still_a_plan() -> None:
    for number, path in adr_files().items():
        text = path.read_text(encoding="utf-8")
        if "\nStatus: accepted\n" in text:
            assert PLANNED_MARKER not in text, number
            assert "to be filled in when implemented" not in text.lower(), number
