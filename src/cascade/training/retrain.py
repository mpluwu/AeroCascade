"""Cutoff-based retraining: ``cascade train retrain --cutoff ...`` (chapter 07 §6, ADR-007).

A retrain is stateless: it rebuilds its training data from the snapshots, with nothing carried
over from the champion except its hyperparameters. Everything follows from one instant, the
*cutoff*, which is what the platform knows at that moment:

* the **holdout** is the last complete month before the cutoff, kept out of training; the gate
  compares challenger and champion on it;
* the **window** is the ``training.retrain_window_months`` months that end with the holdout
  (clamped at ``scope.data_start``). Its last ``retrain_valid_months`` are validation (early
  stopping, calibration), the rest training;
* only labels **known by the cutoff** are used (``label_snapshots(cutoff=...)``): a flight's
  departure label is known at its actual gate-out.

Days after the holdout and before the cutoff (the current, incomplete month) are not used: the
holdout must be later than every training row, or the gate would grade the challenger on a month
it saw the end of (golden rule 6). A retrain at 2026-07-18 thus trains on 2024-07 to 2026-02,
validates on 2026-03 to 2026-05 and is gated on 2026-06.

Hyperparameters are the champion's (its run's ``lgbm_*`` parameters), and tuning runs only when
asked for, on the scheduled monthly retrain (``--tune``). The datasets of each retrain go to
``data/retrain/<tag>/`` through ``training.dataset_dir``, so the main splits of Phase 3 are never
touched, and the run lands in the ``cascade-retrain`` experiment (05 §7).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from cascade.common.config import Settings
from cascade.common.logs import get_logger
from cascade.common.timeutils import to_iso_utc

log = get_logger(__name__)

EXPERIMENT = "cascade-retrain"
REASONS = ("manual", "new_month", "alert")
# The champion's run parameters that fit_m1 takes as a trial (model.configured_trial's keys).
TRIAL_KEYS = (
    "num_leaves",
    "min_data_in_leaf",
    "learning_rate",
    "feature_fraction",
    "lambda_l2",
    "scale_pos_weight",
)
_INTEGER_KEYS = {"num_leaves", "min_data_in_leaf"}


def _month_start(moment: date) -> date:
    return date(moment.year, moment.month, 1)


def _add_months(moment: date, months: int) -> date:
    index = moment.year * 12 + moment.month - 1 + months
    return date(index // 12, index % 12 + 1, 1)


@dataclass(frozen=True)
class RetrainPlan:
    """The dates one cutoff implies; inclusive day bounds, as ``settings.splits`` holds them."""

    cutoff: datetime
    train: tuple[date, date]
    valid: tuple[date, date]
    holdout: tuple[date, date]

    @property
    def holdout_month(self) -> str:
        """``YYYY-MM`` of the holdout."""
        return self.holdout[0].strftime("%Y-%m")

    @property
    def tag(self) -> str:
        """A directory-safe name of the cutoff, e.g. ``cutoff-20260718T1200Z``."""
        return f"cutoff-{self.cutoff.astimezone(UTC):%Y%m%dT%H%MZ}"

    def as_dict(self) -> dict[str, str]:
        """The plan as text, for tags and logs."""
        return {
            "cutoff": to_iso_utc(self.cutoff),
            "train": f"{self.train[0]}..{self.train[1]}",
            "valid": f"{self.valid[0]}..{self.valid[1]}",
            "holdout_month": self.holdout_month,
        }


def plan_retrain(cutoff: datetime, settings: Settings) -> RetrainPlan:
    """The holdout, validation and training dates of a retrain at ``cutoff``."""
    if cutoff.tzinfo is None:
        raise ValueError("cutoff must be timezone-aware")
    training = settings.training
    utc = cutoff.astimezone(UTC)
    holdout_end = _month_start(utc.date())  # the first month not yet complete at the cutoff
    holdout_start = _add_months(holdout_end, -1)
    valid_start = _add_months(holdout_start, -training.retrain_valid_months)
    data_start = date.fromisoformat(f"{settings.scope.data_start}-01")
    window_start = max(_add_months(holdout_end, -training.retrain_window_months), data_start)
    if window_start >= valid_start:
        raise ValueError(
            f"cutoff {to_iso_utc(cutoff)} leaves no training months after {data_start} "
            f"(window {training.retrain_window_months}, valid {training.retrain_valid_months})"
        )
    day = timedelta(days=1)
    return RetrainPlan(
        cutoff=utc,
        train=(window_start, valid_start - day),
        valid=(valid_start, holdout_start - day),
        holdout=(holdout_start, holdout_end - day),
    )


def retrain_settings(settings: Settings, plan: RetrainPlan, tune: bool) -> Settings:
    """``settings`` with the plan's splits, its own dataset directory and tuning on or off.

    Only the two sections are replaced, each validated on its own; credentials and the project
    root are kept, because ``model_copy`` copies the instance rather than reloading it.
    """
    training = settings.training.model_dump(mode="json")
    training["dataset_dir"] = f"retrain/{plan.tag}"
    training["tuning"] = {**training["tuning"], "enabled": tune}
    splits = {
        **settings.splits.model_dump(mode="json"),
        "train": [str(plan.train[0]), str(plan.train[1])],
        "valid": [str(plan.valid[0]), str(plan.valid[1])],
        "test": [str(plan.holdout[0]), str(plan.holdout[1])],
    }
    return settings.model_copy(
        update={
            "training": type(settings.training).model_validate(training),
            "splits": type(settings.splits).model_validate(splits),
        }
    )


def champion_params(settings: Settings) -> dict[str, Any] | None:
    """The champion run's classifier parameters as a fixed trial, or ``None`` with no champion."""
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=settings.mlflow.tracking_uri)
    try:
        version = client.get_model_version_by_alias(
            settings.registry.model_name, settings.registry.champion_alias
        )
    except MlflowException:
        return None
    if version.run_id is None:
        return None
    params = client.get_run(version.run_id).data.params
    found: dict[str, Any] = {}
    for key in TRIAL_KEYS:
        text = params.get(f"lgbm_{key}")
        if text is None:
            continue
        found[key] = int(float(text)) if key in _INTEGER_KEYS else float(text)
    return found or None


@dataclass(frozen=True)
class RetrainResult:
    """What a retrain registered."""

    plan: RetrainPlan
    model_version: str | None
    run_id: str
    reason: str
    metrics: dict[str, float]


def build_retrain_dataset(settings: Settings, cutoff: datetime, tune: bool = False) -> RetrainPlan:
    """Write the plan's train, valid and holdout splits; the DAG's ``build_dataset`` step."""
    from cascade.training.dataset import build_datasets

    plan = plan_retrain(cutoff, settings)
    local = retrain_settings(settings, plan, tune)
    manifest = build_datasets(local, cutoff=plan.cutoff)
    log.info(
        "retrain.dataset_built",
        **plan.as_dict(),
        rows={split: entry["rows"] for split, entry in manifest["splits"].items()},
    )
    return plan


def retrain(
    settings: Settings,
    cutoff: datetime,
    *,
    reason: str,
    tune: bool = False,
    sim_run_id: str | None = None,
    build_dataset: bool = True,
) -> RetrainResult:
    """Build the data (unless already built), train with the champion's parameters, register.

    The new version gets the ``challenger`` alias, so BentoML scores it in shadow at once; the
    gate (``cascade registry gate``) decides whether it becomes champion.
    """
    from cascade.training.model import train_model

    if reason not in REASONS:
        raise ValueError(f"reason must be one of {REASONS}, got {reason!r}")
    plan = (
        build_retrain_dataset(settings, cutoff, tune)
        if build_dataset
        else plan_retrain(cutoff, settings)
    )
    local = retrain_settings(settings, plan, tune)
    fixed = None if tune else champion_params(settings)
    tags = {
        "trigger_reason": reason,
        "cutoff": to_iso_utc(plan.cutoff),
        "holdout_month": plan.holdout_month,
        "retrain_dataset": local.training.dataset_dir,
        "fixed_params_from": "champion" if fixed else ("tuned" if tune else "config"),
        **({"sim_run_id": sim_run_id} if sim_run_id else {}),
    }
    result = train_model(
        local,
        tune_params=tune,
        register=True,
        fixed_params=fixed,
        experiment=EXPERIMENT,
        run_tags_extra=tags,
        version_tags={
            "holdout_month": plan.holdout_month,
            "cutoff": tags["cutoff"],
            "trigger_reason": reason,
            "retrain_dataset": local.training.dataset_dir,
        },
    )
    log.info(
        "retrain.registered",
        model_version=result.model_version,
        run_id=result.run_id,
        reason=reason,
        **plan.as_dict(),
    )
    return RetrainResult(plan, result.model_version, result.run_id, reason, result.metrics)
