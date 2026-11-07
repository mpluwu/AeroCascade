"""Run a suite with Great Expectations and turn its result into quarantine, a stop or a report.

Order matters for a fair verdict. Quarantine rules run first and their failing rows leave the
frame; critical and warning rules then judge only what will be written. Otherwise one row with an
impossible block time could also fail a critical rule and stop a month that is fine without it.

GX runs on an ephemeral context, so nothing is written to a ``gx/`` folder, and its analytics are
switched off before it is imported: validating our data must not send events anywhere.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from cascade.validate.suites import Rule

# Read by GX when a context is created, so it has to be set before the first import.
os.environ.setdefault("GX_ANALYTICS_ENABLED", "false")
# GX logs every context setup at INFO; the verdicts are what matters, and they are logged by us.
logging.getLogger("great_expectations").setLevel(logging.WARNING)


class CriticalValidationError(RuntimeError):
    """A critical rule failed; the partition must not be written. The message lists the rules."""


@dataclass(frozen=True)
class RuleResult:
    """One rule's verdict on one partition."""

    suite: str
    partition: str
    rule: str
    level: str
    success: bool
    element_count: int
    unexpected_count: int
    unexpected_percent: float
    description: str

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-ready copy."""
        return asdict(self)


@dataclass
class SuiteOutcome:
    """Verdicts plus the positions of the rows each quarantine rule rejected."""

    results: list[RuleResult] = field(default_factory=list)
    rejected: dict[int, list[str]] = field(default_factory=dict)

    @property
    def critical_failures(self) -> list[RuleResult]:
        """Critical rules that failed."""
        return [r for r in self.results if r.level == "critical" and not r.success]


def run_suite(suite: str, partition: str, frame: pd.DataFrame, rules: list[Rule]) -> SuiteOutcome:
    """Validate ``frame`` (with a 0..n-1 index) against ``rules``; nothing is removed here."""
    if not rules:
        return SuiteOutcome()
    import great_expectations as gx
    from great_expectations.data_context.types.base import ProgressBarsConfig

    context = gx.get_context(mode="ephemeral")
    context.variables.progress_bars = ProgressBarsConfig(globally=False)
    batch = (
        context.data_sources.add_pandas("cascade")
        .add_dataframe_asset(suite)
        .add_batch_definition_whole_dataframe("partition")
    )
    gx_suite = context.suites.add(gx.ExpectationSuite(name=suite))
    by_name = {rule.name: rule for rule in rules}
    for rule in rules:
        expectation = rule.build(gx.expectations)
        expectation.meta = {"rule": rule.name}
        gx_suite.add_expectation(expectation)
    definition = context.validation_definitions.add(
        gx.ValidationDefinition(name=f"{suite}-{partition}", data=batch, suite=gx_suite)
    )
    result = definition.run(
        batch_parameters={"dataframe": frame}, result_format={"result_format": "COMPLETE"}
    )
    outcome = SuiteOutcome()
    for item in result.results:
        config = item.expectation_config
        assert config is not None and config.meta is not None, "GX returned a result with no config"
        rule = by_name[config.meta["rule"]]
        details = item.result or {}
        outcome.results.append(
            RuleResult(
                suite=suite,
                partition=partition,
                rule=rule.name,
                level=rule.level,
                success=bool(item.success),
                element_count=int(
                    details.get("element_count") or details.get("observed_value") or 0
                ),
                unexpected_count=int(details.get("unexpected_count") or 0),
                unexpected_percent=float(details.get("unexpected_percent") or 0.0),
                description=rule.description,
            )
        )
        if rule.level == "quarantine":
            for position in details.get("unexpected_index_list") or []:
                outcome.rejected.setdefault(int(position), []).append(rule.name)
    return outcome


@dataclass
class Verdict:
    """What validating one partition decided."""

    clean: pd.DataFrame
    quarantined: pd.DataFrame
    results: list[RuleResult]

    @property
    def critical_failures(self) -> list[RuleResult]:
        """Critical rules that failed."""
        return [r for r in self.results if r.level == "critical" and not r.success]


def validate_partition(
    suite: str,
    partition: str,
    frame: pd.DataFrame,
    rules: list[Rule],
    view: Any,
) -> Verdict:
    """Quarantine, then judge the rest; ``view`` adds derived columns for the rules.

    The returned ``clean`` frame has the input's columns only; ``quarantined`` adds ``reason``.
    """
    original = frame.reset_index(drop=True)
    quarantine_rules = [rule for rule in rules if rule.level == "quarantine"]
    other_rules = [rule for rule in rules if rule.level != "quarantine"]
    first = run_suite(suite, partition, view(original), quarantine_rules)
    positions = sorted(first.rejected)
    quarantined = original.iloc[positions].assign(
        reason=[";".join(first.rejected[p]) for p in positions]
    )
    clean = original.drop(index=positions).reset_index(drop=True)
    second = run_suite(suite, partition, view(clean), other_rules)
    return Verdict(clean, quarantined.reset_index(drop=True), first.results + second.results)


def raise_if_critical(verdict: Verdict, suite: str, partition: str) -> None:
    """Stop with every failed critical rule named, so one run shows all of them."""
    failures = verdict.critical_failures
    if failures:
        detail = "; ".join(
            f"{r.rule} ({r.unexpected_count} of {r.element_count} rows)" for r in failures
        )
        raise CriticalValidationError(f"{suite} {partition}: {detail}")
