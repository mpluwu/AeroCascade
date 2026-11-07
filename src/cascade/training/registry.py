"""The initial champion gate (chapter 05 section 6) and the alias moves it makes.

The first real model must earn the ``champion`` alias against the baselines on the test split:

* its test PR-AUC at the primary horizon beats the best baseline's by at least
  ``promotion.initial_min_gain_vs_baseline``. Otherwise a lookup table or a logistic regression
  would serve just as well, and the complexity of M1 would not be worth running;
* its test ECE at the primary horizon is at most ``promotion.max_ece``: the dashboard and the alert
  budget read the probability as a probability.

Both numbers come from the training run (``cascade train model`` logs them), so the gate reads
MLflow and nothing is recomputed. Thresholds were fixed before the test split was looked at;
nothing is tuned on test. The decision is recorded as JSON in the version's ``gate_decision`` tag,
on the run and in ``reports/eval/{run_id}/gate.json``. A failed gate moves no alias: the version
stays ``challenger`` and a person decides what happens next (project conventions, ask first).

Later promotions (champion against challenger on a holdout month, chapter 07 section 6) are T5.5.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.logs import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class GateDecision:
    """One gate decision: what was checked, against which thresholds, and the verdict."""

    gate: str
    model_version: str
    run_id: str
    passed: bool
    checks: dict[str, bool]
    values: dict[str, float]
    thresholds: dict[str, float]
    decided_at: str

    @property
    def decision(self) -> str:
        """``promoted`` or ``rejected``."""
        return "promoted" if self.passed else "rejected"

    def as_json(self) -> str:
        """Return the decision as compact JSON, for tags and files."""
        return json.dumps({"decision": self.decision, **asdict(self)}, sort_keys=True)


def initial_gate(
    metrics: Mapping[str, float], settings: Settings, model_version: str, run_id: str
) -> GateDecision:
    """Apply the initial gate to a run's logged metrics; pure, so it is easy to test."""
    primary = settings.prediction.primary_horizon_min
    promotion = settings.promotion
    pr_auc = float(metrics[f"test_pr_auc_h{primary}"])
    baseline = float(metrics[f"best_baseline_test_pr_auc_h{primary}"])
    ece = float(metrics[f"test_ece_h{primary}"])
    values = {
        f"test_pr_auc_h{primary}": pr_auc,
        f"best_baseline_test_pr_auc_h{primary}": baseline,
        "gain_vs_best_baseline": pr_auc - baseline,
        f"test_ece_h{primary}": ece,
    }
    thresholds = {
        "initial_min_gain_vs_baseline": promotion.initial_min_gain_vs_baseline,
        "max_ece": promotion.max_ece,
    }
    checks = {
        "beats_best_baseline": values["gain_vs_best_baseline"]
        >= promotion.initial_min_gain_vs_baseline,
        "calibrated": ece <= promotion.max_ece,
    }
    return GateDecision(
        gate="initial",
        model_version=model_version,
        run_id=run_id,
        passed=all(checks.values()),
        checks=checks,
        values=values,
        thresholds=thresholds,
        decided_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def _alias_version(client: Any, name: str, alias: str) -> str | None:
    """Return the version an alias points at, or ``None`` if the alias is not set."""
    from mlflow.exceptions import MlflowException

    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def apply_initial_gate(settings: Settings, model_version: str | None = None) -> GateDecision:
    """Gate a registered version (default: the challenger) and move the aliases if it passes.

    On a pass, the current champion (the skeleton, at first) becomes ``previous``, the version
    becomes ``champion`` and the ``challenger`` alias is removed, because no challenger is left.
    """
    from mlflow.tracking import MlflowClient

    from cascade.training.evaluate import evaluation_dir

    registry = settings.registry
    client = MlflowClient(tracking_uri=settings.mlflow.tracking_uri)
    name = registry.model_name
    version = model_version or _alias_version(client, name, registry.challenger_alias)
    if version is None:
        raise LookupError(f"no version given and no {registry.challenger_alias!r} alias on {name}")
    run_id = str(client.get_model_version(name, version).run_id)
    metrics = client.get_run(run_id).data.metrics
    decision = initial_gate(metrics, settings, version, run_id)
    payload = decision.as_json()
    client.set_model_version_tag(name, version, "gate_decision", payload)
    client.set_tag(run_id, "gate_decision", payload)
    if decision.passed:
        champion = _alias_version(client, name, registry.champion_alias)
        if champion is not None and champion != version:
            client.set_registered_model_alias(name, registry.previous_alias, champion)
        client.set_registered_model_alias(name, registry.champion_alias, version)
        if _alias_version(client, name, registry.challenger_alias) == version:
            client.delete_registered_model_alias(name, registry.challenger_alias)
    path = evaluation_dir(settings, run_id) / "gate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(path) as temp:
        temp.write_text(json.dumps(json.loads(payload), indent=2), encoding="utf-8")
    log.info(
        "registry.initial_gate", version=version, decision=decision.decision, **decision.checks
    )
    return decision


def gate_report(decision: GateDecision) -> str:
    """Return the decision as a small Markdown table (tables only, golden rule 10)."""
    lines = [
        f"# Initial gate: version {decision.model_version} {decision.decision}",
        "",
        "| check | passed | value | threshold |",
        "|---|---|---|---|",
    ]
    rows = (
        ("beats_best_baseline", "gain_vs_best_baseline", "initial_min_gain_vs_baseline"),
        ("calibrated", next(k for k in decision.values if k.startswith("test_ece")), "max_ece"),
    )
    for check, value, threshold in rows:
        lines.append(
            f"| {check} | {decision.checks[check]} | {decision.values[value]:.4f} "
            f"| {decision.thresholds[threshold]:.4f} |"
        )
    return "\n".join(lines) + "\n"


def write_gate_report(settings: Settings, decision: GateDecision) -> Path:
    """Write ``gate.md`` next to the run's evaluation report."""
    from cascade.training.evaluate import evaluation_dir

    path = evaluation_dir(settings, decision.run_id) / "gate.md"
    with atomic_write(path) as temp:
        temp.write_text(gate_report(decision), encoding="utf-8")
    return path
