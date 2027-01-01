"""Later promotions: the holdout gate, manual promotion and rollback (chapter 07 §6).

``cascade registry gate --challenger N`` compares challenger and champion on the challenger's
holdout month, the last complete month before its cutoff, which neither model trained on. Both
are scored here by the same code on the same rows, so the comparison never depends on which run
logged what. All of these must hold:

* ``holdout_gain``: challenger PR-AUC at h=120 minus the champion's is at least
  ``promotion.min_gain``;
* ``shadow_gain``: the same on the shadow predictions of a sim run, when that run holds at least
  ``promotion.min_shadow_labels`` labelled h=120 snapshots scored by both; with fewer, the check
  is recorded as not applicable and does not block;
* ``no_slice_regression``: no slice (hub / non-hub, origin flight category) of at least
  ``promotion.min_slice_rows`` holdout rows loses more than ``max_slice_regression`` PR-AUC;
* ``calibrated``: the challenger's ECE at h=120 on the holdout is at most ``max_ece``;
* ``schema_compatible``: the challenger was trained on the feature schema serving builds.

A pass moves ``champion`` to the challenger and the old champion to ``previous``; a failure moves
nothing, so the version stays ``challenger`` and keeps scoring in shadow. The decision JSON goes
to the version's ``gate_decision`` tag, the run, ``reports/eval/{run_id}/gate.{json,md}`` and an
info row in ``cascade.alerts``.

``rollback`` moves ``champion`` back to ``previous`` and removes ``previous``, so a second
rollback fails instead of re-promoting the version just withdrawn. BentoML follows the aliases
within ``serving.alias_poll_s`` (60 s), with no restart (ADR-011).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.logs import get_logger
from cascade.monitoring.performance import FLTCAT_NAMES
from cascade.training.metrics import probability_metrics
from cascade.training.registry import GateDecision

log = get_logger(__name__)

GATE = "holdout"


@dataclass(frozen=True)
class GateInputs:
    """The holdout rows and both models' scores on them, plus the shadow comparison."""

    holdout: pd.DataFrame
    champion: np.ndarray
    challenger: np.ndarray
    shadow: pd.DataFrame | None = None  # columns y_del15, p_champion, p_challenger


def _pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(probability_metrics(y, p)["pr_auc"])


def slice_masks(holdout: pd.DataFrame, hubs: list[str]) -> dict[str, np.ndarray]:
    """The gate's slices of chapter 07 §6 over the holdout rows."""
    is_hub = holdout["origin"].astype(str).isin(set(hubs)).to_numpy()
    codes = pd.to_numeric(holdout["o_fltcat"], errors="coerce").to_numpy()
    masks = {"hub=hub": is_hub, "hub=non_hub": ~is_hub}
    for code, name in FLTCAT_NAMES.items():
        masks[f"o_fltcat={name}"] = codes == code
    return masks


def holdout_gate(
    inputs: GateInputs,
    settings: Settings,
    *,
    challenger_version: str,
    champion_version: str,
    run_id: str,
    schema_ok: bool,
) -> GateDecision:
    """Apply the gate of the module docstring; pure, so every branch is unit-tested."""
    promotion = settings.promotion
    primary = settings.prediction.primary_horizon_min
    at_primary = inputs.holdout["horizon_min"].to_numpy() == primary
    y = inputs.holdout["y_del15"].to_numpy(dtype=float)
    champion = _pr_auc(y[at_primary], inputs.champion[at_primary])
    challenger = _pr_auc(y[at_primary], inputs.challenger[at_primary])
    ece = float(probability_metrics(y[at_primary], inputs.challenger[at_primary])["ece"])
    values: dict[str, float] = {
        "holdout_rows_h120": float(at_primary.sum()),
        "champion_pr_auc_h120": champion,
        "challenger_pr_auc_h120": challenger,
        "holdout_gain": challenger - champion,
        "challenger_ece_h120": ece,
    }
    checks = {
        "holdout_gain": values["holdout_gain"] >= promotion.min_gain,
        "calibrated": ece <= promotion.max_ece,
        "schema_compatible": schema_ok,
    }
    worst = -math.inf
    for name, mask in slice_masks(inputs.holdout, list(settings.scope.hubs)).items():
        rows = mask & at_primary
        values[f"slice_rows:{name}"] = float(rows.sum())
        if rows.sum() < promotion.min_slice_rows or len(np.unique(y[rows])) < 2:
            continue
        drop = _pr_auc(y[rows], inputs.champion[rows]) - _pr_auc(y[rows], inputs.challenger[rows])
        values[f"slice_drop:{name}"] = drop
        worst = max(worst, drop)
    values["worst_slice_drop"] = worst if math.isfinite(worst) else math.nan
    checks["no_slice_regression"] = not (worst > promotion.max_slice_regression)
    shadow = inputs.shadow
    shadow_n = 0 if shadow is None else len(shadow)
    values["shadow_labelled_h120"] = float(shadow_n)
    if shadow is not None and shadow_n >= promotion.min_shadow_labels:
        ys = shadow["y_del15"].to_numpy(dtype=float)
        gain = _pr_auc(ys, shadow["p_challenger"].to_numpy()) - _pr_auc(
            ys, shadow["p_champion"].to_numpy()
        )
        values["shadow_gain"] = gain
        checks["shadow_gain"] = gain >= promotion.min_gain
    return GateDecision(
        gate=GATE,
        model_version=challenger_version,
        run_id=run_id,
        passed=all(checks.values()),
        checks=checks,
        values={k: (v if math.isfinite(v) else float("nan")) for k, v in values.items()},
        thresholds={
            "min_gain": promotion.min_gain,
            "max_slice_regression": promotion.max_slice_regression,
            "max_ece": promotion.max_ece,
            "min_shadow_labels": float(promotion.min_shadow_labels),
            "min_slice_rows": float(promotion.min_slice_rows),
        },
        decided_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def gate_markdown(decision: GateDecision) -> str:
    """The decision as a small table (evidence, not prose; golden rule 10)."""
    lines = [
        f"# Holdout gate: version {decision.model_version} {decision.decision}",
        "",
        "| check | passed |",
        "|---|---|",
        *(f"| {name} | {ok} |" for name, ok in decision.checks.items()),
        "",
        "| value | |",
        "|---|---|",
        *(f"| {name} | {value:.4f} |" for name, value in decision.values.items()),
    ]
    return "\n".join(lines) + "\n"


# --- MLflow and Postgres ------------------------------------------------------------------------


def _client(settings: Settings) -> Any:
    from mlflow.tracking import MlflowClient

    return MlflowClient(tracking_uri=settings.mlflow.tracking_uri)


def alias_version(client: Any, name: str, alias: str) -> str | None:
    """The version an alias points at, or ``None``."""
    from mlflow.exceptions import MlflowException

    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def _scores(settings: Settings, version: str, rows: pd.DataFrame) -> np.ndarray:
    import mlflow

    from cascade.features.schema import FEATURE_NAMES

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    model = mlflow.pyfunc.load_model(f"models:/{settings.registry.model_name}/{version}")
    return np.asarray(model.predict(rows[list(FEATURE_NAMES)])["p_del15"], dtype=float)


def shadow_pairs(
    settings: Settings, sim_run_id: str, champion: str, challenger: str
) -> pd.DataFrame:
    """Labelled h=120 snapshots of a run scored by both versions (champion and shadow)."""
    from cascade.common.db import connect
    from cascade.monitoring.performance import labelled

    primary = settings.prediction.primary_horizon_min
    with connect(settings.postgres) as connection:
        rows = connection.execute(
            """SELECT p.flight_id, p.snapshot_time, p.horizon_min, p.trigger, p.model_alias,
                      p.model_version, p.p_del15, p.delay_q90_min, f.origin,
                      (p.features->>'o_fltcat')::double precision, l.del15,
                      coalesce(l.cancelled, false), coalesce(l.diverted, false), l.act_out_utc,
                      l.dep_delay_minutes
                 FROM cascade.predictions p
                 JOIN cascade.flights f ON f.sim_run_id = p.sim_run_id AND f.flight_id = p.flight_id
                 JOIN cascade.labels l ON l.sim_run_id = p.sim_run_id AND l.flight_id = p.flight_id
                WHERE p.sim_run_id = %s AND p.trigger = %s AND p.model_version = ANY(%s)""",
            (sim_run_id, f"time:h{primary}", [champion, challenger]),
        ).fetchall()
    columns = [
        "flight_id",
        "snapshot_time",
        "horizon_min",
        "trigger",
        "model_alias",
        "model_version",
        "p_del15",
        "delay_q90_min",
        "origin",
        "o_fltcat",
        "del15",
        "cancelled",
        "diverted",
        "act_out_utc",
        "dep_delay_minutes",
    ]
    frame = labelled(pd.DataFrame(rows, columns=columns), settings.training.delay_clip_min)
    if frame.empty:
        return pd.DataFrame(columns=["y_del15", "p_champion", "p_challenger"])
    wide = frame.pivot_table(
        index=["flight_id", "snapshot_time"],
        columns="model_version",
        values="p_del15",
        aggfunc="first",
    )
    labels = frame.groupby(["flight_id", "snapshot_time"])["y_del15"].first()
    if champion not in wide or challenger not in wide:
        return pd.DataFrame(columns=["y_del15", "p_champion", "p_challenger"])
    both = wide[[champion, challenger]].dropna()
    return pd.DataFrame(
        {
            "y_del15": labels.loc[both.index].to_numpy(),
            "p_champion": both[champion].to_numpy(),
            "p_challenger": both[challenger].to_numpy(),
        }
    )


def _record_alert(settings: Settings, rule: str, message: str, payload: dict[str, Any]) -> None:
    """An info row in ``cascade.alerts``; a database outage never undoes a registry change."""
    from cascade.common.db import connect
    from cascade.monitoring.alerts import ACTION_RECORD, Alert
    from cascade.monitoring.store import insert_alert

    alert = Alert(
        rule=rule,
        severity="info",
        message=message,
        action=ACTION_RECORD,
        dedupe_key=f"{rule}|{payload.get('model_version')}|{payload.get('decided_at')}",
        sim_run_id=payload.get("sim_run_id"),
        payload=payload,
        acknowledged=True,
    )
    try:
        with connect(settings.postgres) as connection:
            insert_alert(connection, alert)
    except Exception as error:
        log.warning("registry.alert_not_recorded", rule=rule, error=str(error)[:300])


def _move_to_champion(client: Any, settings: Settings, version: str) -> str | None:
    """Champion becomes ``version``, the old champion ``previous``; returns the old one."""
    registry = settings.registry
    name = registry.model_name
    old = alias_version(client, name, registry.champion_alias)
    if old is not None and old != version:
        client.set_registered_model_alias(name, registry.previous_alias, old)
    client.set_registered_model_alias(name, registry.champion_alias, version)
    if alias_version(client, name, registry.challenger_alias) == version:
        client.delete_registered_model_alias(name, registry.challenger_alias)
    return old


def apply_holdout_gate(
    settings: Settings,
    challenger_version: str | None = None,
    sim_run_id: str | None = None,
    scores: Callable[[Settings, str, pd.DataFrame], np.ndarray] = _scores,
    dry_run: bool = False,
) -> GateDecision:
    """Gate a retrained version (default: the challenger) on its holdout and act on the result.

    ``dry_run`` computes and returns the decision and changes nothing: no alias, tag, file or
    alert row, for a look before a promotion a human wants to decide.
    """
    from cascade.features.schema import FEATURE_SCHEMA_VERSION
    from cascade.training.dataset import dataset_path
    from cascade.training.evaluate import evaluation_dir
    from cascade.training.model import EVAL_COLUMNS

    registry = settings.registry
    name = registry.model_name
    client = _client(settings)
    version = challenger_version or alias_version(client, name, registry.challenger_alias)
    if version is None:
        raise LookupError(f"no version given and no {registry.challenger_alias!r} alias on {name}")
    champion = alias_version(client, name, registry.champion_alias)
    if champion is None:
        raise LookupError(f"{name} has no {registry.champion_alias!r}: use initial-gate first")
    if champion == version:
        raise ValueError(f"version {version} is already the champion")
    record = client.get_model_version(name, version)
    directory = record.tags.get("retrain_dataset")
    if not directory:
        raise LookupError(f"version {version} has no retrain_dataset tag: not a retrained model")
    run_id = str(record.run_id)
    holdout = pd.read_parquet(
        dataset_path(settings.data_path, "test", directory),
        columns=list(dict.fromkeys([*EVAL_COLUMNS, "horizon_min"])),
    )
    schema = client.get_run(run_id).data.tags.get("feature_schema_version")
    shadow = shadow_pairs(settings, sim_run_id, champion, version) if sim_run_id else None
    inputs = GateInputs(
        holdout,
        scores(settings, champion, holdout),
        scores(settings, version, holdout),
        shadow,
    )
    decision = holdout_gate(
        inputs,
        settings,
        challenger_version=version,
        champion_version=champion,
        run_id=run_id,
        schema_ok=schema == FEATURE_SCHEMA_VERSION,
    )
    payload = json.loads(decision.as_json())
    payload.update(
        {
            "champion_version": champion,
            "holdout_month": record.tags.get("holdout_month"),
            "sim_run_id": sim_run_id,
        }
    )
    if dry_run:
        log.info("registry.gate_dry_run", version=version, decision=decision.decision)
        return decision
    text = json.dumps(payload, sort_keys=True)
    client.set_model_version_tag(name, version, "gate_decision", text)
    client.set_tag(run_id, "gate_decision", text)
    if decision.passed:
        _move_to_champion(client, settings, version)
    out = evaluation_dir(settings, run_id)
    out.mkdir(parents=True, exist_ok=True)
    with atomic_write(out / "gate.json") as temp:
        temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with atomic_write(out / "gate.md") as temp:
        temp.write_text(gate_markdown(decision), encoding="utf-8")
    _record_alert(
        settings,
        "PromotionGate",
        f"challenger v{version} {decision.decision} against champion v{champion} on "
        f"{payload['holdout_month']}: gain {decision.values['holdout_gain']:+.4f}",
        payload,
    )
    log.info("registry.gate", version=version, champion=champion, decision=decision.decision)
    return decision


def promote(settings: Settings, version: str, reason: str = "manual") -> str | None:
    """Make ``version`` champion by hand (a drill, a human decision); returns the old champion."""
    client = _client(settings)
    name = settings.registry.model_name
    client.get_model_version(name, version)  # raises for an unknown version
    old = _move_to_champion(client, settings, version)
    decided = datetime.now(UTC).isoformat(timespec="seconds")
    client.set_model_version_tag(
        name, version, "manual_promotion", json.dumps({"at": decided, "reason": reason})
    )
    _record_alert(
        settings,
        "ManualPromotion",
        f"v{version} made champion by hand ({reason}); previous v{old}",
        {"model_version": version, "previous": old, "reason": reason, "decided_at": decided},
    )
    log.info("registry.promoted", version=version, previous=old, reason=reason)
    return old


def rollback(settings: Settings, dry_run: bool = False) -> tuple[str, str]:
    """Move ``champion`` back to ``previous``; returns ``(withdrawn, restored)``.

    ``dry_run`` returns the same two versions and changes nothing: no alias, tag or alert row.
    """
    registry = settings.registry
    name = registry.model_name
    client = _client(settings)
    restored = alias_version(client, name, registry.previous_alias)
    withdrawn = alias_version(client, name, registry.champion_alias)
    if restored is None or withdrawn is None:
        raise LookupError(f"{name} has no {registry.previous_alias!r} version to roll back to")
    if dry_run:
        log.info("registry.rollback_dry_run", withdrawn=withdrawn, restored=restored)
        return withdrawn, restored
    client.set_registered_model_alias(name, registry.champion_alias, restored)
    client.delete_registered_model_alias(name, registry.previous_alias)
    decided = datetime.now(UTC).isoformat(timespec="seconds")
    client.set_model_version_tag(name, withdrawn, "rolled_back_at", decided)
    _record_alert(
        settings,
        "Rollback",
        f"champion rolled back from v{withdrawn} to v{restored}",
        {"model_version": withdrawn, "restored": restored, "decided_at": decided},
    )
    log.info("registry.rolled_back", withdrawn=withdrawn, restored=restored)
    return withdrawn, restored


def aliases(settings: Settings) -> Mapping[str, str | None]:
    """Where each alias points now."""
    client = _client(settings)
    registry = settings.registry
    return {
        alias: alias_version(client, registry.model_name, alias)
        for alias in (registry.champion_alias, registry.challenger_alias, registry.previous_alias)
    }


def gate_path(settings: Settings, run_id: str) -> Path:
    """Where a run's gate decision is written."""
    from cascade.training.evaluate import evaluation_dir

    return evaluation_dir(settings, run_id) / "gate.json"
