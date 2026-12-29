"""``docs/runbook.md`` (T5.8): every alert has a section, and every link to one resolves."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from cascade.monitoring.alerts import (
    BASE_RATE_SHIFT,
    FEATURE_DRIFT,
    PERFORMANCE_DROP,
    STALE_WEATHER,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNBOOK = REPO_ROOT / "docs" / "runbook.md"
RULES = REPO_ROOT / "infra" / "prometheus" / "rules" / "cascade.yml"


def anchors() -> set[str]:
    """GitHub's anchors for the runbook's headings: lower case, punctuation dropped, '-' for ' '."""
    headings = re.findall(r"^#+ (.+)$", RUNBOOK.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return {
        re.sub(r"[^\w\- ]", "", heading).strip().lower().replace(" ", "-") for heading in headings
    }


def test_every_prometheus_rule_links_to_a_runbook_section() -> None:
    rules = [
        rule for group in yaml.safe_load(RULES.read_text())["groups"] for rule in group["rules"]
    ]
    assert rules
    for rule in rules:
        link = rule["annotations"]["runbook"]
        path, anchor = link.split("#")
        assert path == "docs/runbook.md", rule["alert"]
        assert anchor == rule["alert"].lower(), rule["alert"]
        assert anchor in anchors(), f"{rule['alert']}: no section #{anchor}"


def test_every_monitor_rule_has_a_section() -> None:
    for rule in (PERFORMANCE_DROP, FEATURE_DRIFT, STALE_WEATHER, BASE_RATE_SHIFT):
        assert rule.lower() in anchors(), rule
