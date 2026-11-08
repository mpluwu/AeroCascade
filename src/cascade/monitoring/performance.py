"""Performance of one window on its delayed labels, per model and slice (chapter 07 §4).

The numbers use the very definitions training reports (``cascade.training.metrics``), and the
same label rules as the training set (``cascade.training.dataset.label_snapshots``): cancelled and
diverted flights carry no label, and a snapshot taken at or after the flight's actual gate-out is
dropped, since the outcome was already known when it was taken. Otherwise a window's PR-AUC could
not be compared with the model's test PR-AUC at all.

Champion and challenger (shadow) rows are scored separately, by ``(model_alias, model_version)``,
so a promotion in the middle of a window gives two honest groups instead of one mixed one.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cascade.monitoring import catalog
from cascade.training.metrics import probability_metrics

# Flight category codes of cascade.normalize.metar (VFR 0 to LIFR 3).
FLTCAT_NAMES = {0: "VFR", 1: "MVFR", 2: "IFR", 3: "LIFR"}

# Columns a window frame needs; the store builds it from predictions, flights and labels.
REQUIRED_COLUMNS = (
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
)


@dataclass(frozen=True)
class MetricValue:
    """One number for ``cascade.monitoring_metrics`` (window and run are added by the caller)."""

    metric: str
    slice: str
    value: float
    model_alias: str | None = None
    model_version: str | None = None


def labelled(frame: pd.DataFrame, delay_clip_min: float) -> pd.DataFrame:
    """Keep rows with a usable label and add ``y_del15`` and ``y_dep_delay_min``."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise KeyError(f"window frame lacks {missing}")
    act_out = pd.to_datetime(frame["act_out_utc"], utc=True)
    keep = (
        ~frame["cancelled"].fillna(False).astype(bool)
        & ~frame["diverted"].fillna(False).astype(bool)
        & frame["del15"].notna()
        & act_out.notna()
        & (pd.to_datetime(frame["snapshot_time"], utc=True) < act_out)
    )
    out = frame.loc[keep].copy()
    out["y_del15"] = out["del15"].astype(bool).astype("int8")
    out["y_dep_delay_min"] = out["dep_delay_minutes"].astype(float).clip(0, delay_clip_min)
    return out


def slice_masks(frame: pd.DataFrame, hubs: Iterable[str]) -> list[tuple[str, np.ndarray]]:
    """Every slice of chapter 07 §4 as ``(slice text, row mask)``, ``all`` first."""
    hub_set = set(hubs)
    trigger = frame["trigger"].astype(str)
    is_hub = frame["origin"].isin(hub_set).to_numpy()
    codes = pd.to_numeric(frame["o_fltcat"], errors="coerce")
    masks: list[tuple[str, np.ndarray]] = [
        (catalog.SLICE_ALL, np.ones(len(frame), dtype=bool)),
        (catalog.slice_name("trigger", "time"), trigger.str.startswith("time:").to_numpy()),
        (catalog.slice_name("trigger", "event"), trigger.str.startswith("event:").to_numpy()),
        (catalog.slice_name("hub", "hub"), is_hub),
        (catalog.slice_name("hub", "non_hub"), ~is_hub),
    ]
    for code, name in FLTCAT_NAMES.items():
        masks.append((catalog.slice_name("o_fltcat", name), (codes == code).to_numpy()))
    masks.append((catalog.slice_name("o_fltcat", "missing"), codes.isna().to_numpy()))
    return masks


def recall_in_top(y: np.ndarray, p: np.ndarray, share: float) -> float:
    """Recall of the top ``share`` of rows by score; ties keep their input order (stable)."""
    positives = int(y.sum())
    if positives == 0 or len(y) == 0:
        return math.nan
    top = max(1, math.ceil(share * len(y)))
    order = np.argsort(-p, kind="stable")[:top]
    return float(y[order].sum()) / positives


def _group_metrics(
    group: pd.DataFrame,
    *,
    primary_horizon_min: int,
    top_share: float,
) -> dict[str, float]:
    y = group["y_del15"].to_numpy(dtype=float)
    p = group["p_del15"].to_numpy(dtype=float)
    base = probability_metrics(y, p)
    primary = (group["trigger"].astype(str) == f"time:h{primary_horizon_min}").to_numpy()
    q90 = group["delay_q90_min"].to_numpy(dtype=float)
    delay = group["y_dep_delay_min"].to_numpy(dtype=float)
    with_q90 = ~np.isnan(q90)
    return {
        catalog.N_LABELED: float(len(group)),
        catalog.BASE_RATE: base["base_rate"],
        catalog.MEAN_P: base["mean_p"],
        catalog.PR_AUC: base["pr_auc"],
        catalog.PR_AUC_H120: probability_metrics(y[primary], p[primary])["pr_auc"],
        catalog.BRIER: base["brier"],
        catalog.ECE: base["ece"],
        catalog.RECALL_TOP10: recall_in_top(y, p, top_share),
        catalog.Q90_COVERAGE: (
            float(np.mean(delay[with_q90] <= q90[with_q90])) if with_q90.any() else math.nan
        ),
    }


def window_performance(
    frame: pd.DataFrame,
    *,
    hubs: Sequence[str],
    primary_horizon_min: int,
    delay_clip_min: float,
    top_share: float,
) -> list[MetricValue]:
    """Every performance number of one window, per model and slice; NaN numbers are left out.

    ``n_labeled`` is always written, even when it is 0, so a reader can tell "no labels in this
    slice" from "not computed".
    """
    rows = labelled(frame, delay_clip_min)
    out: list[MetricValue] = []
    for (alias, version), group in rows.groupby(["model_alias", "model_version"], sort=True):
        group = group.reset_index(drop=True)
        for slice_text, mask in slice_masks(group, hubs):
            values = _group_metrics(
                group.loc[mask],
                primary_horizon_min=primary_horizon_min,
                top_share=top_share,
            )
            for metric, value in values.items():
                if metric == catalog.N_LABELED or math.isfinite(value):
                    out.append(MetricValue(metric, slice_text, value, str(alias), str(version)))
    return out


def label_counts(frame: pd.DataFrame) -> tuple[int, int]:
    """``(non-cancelled flights, flights with a label)`` of a window, for its completeness."""
    flights = frame.drop_duplicates("flight_id")
    live = flights.loc[~flights["cancelled"].fillna(False).astype(bool)]
    return len(live), int(live["del15"].notna().sum())
