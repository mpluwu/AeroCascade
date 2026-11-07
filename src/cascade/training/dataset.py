"""Training data: labelled time-trigger snapshots, splits and the model's input frame (05 §1).

The rules that keep evaluation honest live here:

* only time-trigger rows train, which keeps a clean sampling design (chapter 04 section 3);
* cancelled and diverted flights, and snapshots taken at or after the actual gate departure, are
  excluded (chapter 04 section 2 and the early-departure guard of section 10);
* splits are by scheduled departure date, so every snapshot of one flight lands in one split, and
  ``assert_disjoint`` fails if that is ever violated (golden rule 6);
* ``check_feature_columns`` refuses any outcome, label or metadata column as a feature (golden
  rule 2);
* categories are fixed from the training split and stored with the model; an unseen code becomes
  NaN rather than a new category.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date

import numpy as np
import pandas as pd

from cascade.common.config import Settings
from cascade.features.backfill import snapshots_path
from cascade.features.schema import CATEGORICAL_FEATURES, FEATURE_NAMES, is_forbidden
from cascade.normalize.flights import processed_path

LABEL_COLUMNS = ("y_del15", "y_dep_delay_min")
_FLIGHT_COLUMNS = [
    "flight_id",
    "del15",
    "dep_delay_minutes",
    "cancelled",
    "diverted",
    "act_out_utc",
]


class LeakageError(ValueError):
    """A forbidden column was offered as a feature, or one flight sits in two splits."""


def check_feature_columns(columns: Iterable[str]) -> None:
    """Raise ``LeakageError`` if any column may never be a feature (column guard, 04 section 10)."""
    bad = sorted(column for column in columns if is_forbidden(column))
    if bad:
        raise LeakageError(f"forbidden feature columns: {bad}")


def label_snapshots(
    snapshots: pd.DataFrame, flights: pd.DataFrame, delay_clip_min: float
) -> pd.DataFrame:
    """Join labels and apply the exclusions; return time-trigger rows with ``y_*`` columns."""
    rows = snapshots.loc[snapshots["trigger"].str.startswith("time:")]
    joined = rows.merge(
        flights[_FLIGHT_COLUMNS], on="flight_id", how="inner", validate="many_to_one"
    )
    keep = (
        ~joined["cancelled"].astype(bool)
        & ~joined["diverted"].astype(bool)
        & joined["del15"].notna()
        & joined["act_out_utc"].notna()
        & (joined["snapshot_time"] < joined["act_out_utc"])
    )
    labelled = joined.loc[keep].copy()
    labelled["y_del15"] = labelled["del15"].astype(bool).astype("int8")
    labelled["y_dep_delay_min"] = labelled["dep_delay_minutes"].clip(0, delay_clip_min)
    return labelled.drop(columns=_FLIGHT_COLUMNS[1:]).reset_index(drop=True)


def load_labelled(settings: Settings, months: Sequence[str]) -> pd.DataFrame:
    """Read snapshots and processed flights for the months and label them."""
    frames = []
    for month in months:
        snapshots = pd.read_parquet(snapshots_path(settings.data_path, month))
        flights = pd.read_parquet(
            processed_path(settings.data_path, month), columns=_FLIGHT_COLUMNS
        )
        frames.append(label_snapshots(snapshots, flights, settings.training.delay_clip_min))
    return pd.concat(frames, ignore_index=True)


def sample_horizons(frame: pd.DataFrame, sampling: Mapping[str, float], seed: int) -> pd.DataFrame:
    """Keep each row with its horizon's share (``training.horizon_sampling``), seeded.

    The primary horizon is usually kept whole; the others are thinned because neighbouring horizons
    of one flight are near-copies, and keeping all of them would only weight flights twice.
    """
    shares = frame["horizon_min"].map(
        lambda h: sampling.get(str(int(h)), sampling.get("default", 1.0))
    )
    draws = np.random.default_rng(seed).random(len(frame))
    return frame.loc[draws < shares.to_numpy()].reset_index(drop=True)


def split_by_day(frame: pd.DataFrame, train_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one month by scheduled departure day: days 1..train_days train, the rest validate."""
    day = frame["sched_dep_utc"].dt.day
    train, valid = frame.loc[day <= train_days], frame.loc[day > train_days]
    assert_disjoint(train, valid)
    return train.reset_index(drop=True), valid.reset_index(drop=True)


def split_by_dates(
    frame: pd.DataFrame, bounds: Mapping[str, tuple[date, date | None]]
) -> dict[str, pd.DataFrame]:
    """Split by scheduled departure date with inclusive bounds; ``None`` means open-ended."""
    days = frame["sched_dep_utc"].dt.date
    parts: dict[str, pd.DataFrame] = {}
    for name, (first, last) in bounds.items():
        mask = days >= first
        if last is not None:
            mask &= days <= last
        parts[name] = frame.loc[mask].reset_index(drop=True)
    names = list(parts)
    for index, name in enumerate(names):
        for other in names[index + 1 :]:
            assert_disjoint(parts[name], parts[other])
    return parts


def assert_disjoint(first: pd.DataFrame, second: pd.DataFrame) -> None:
    """Raise ``LeakageError`` if one flight has snapshots in both frames (split guard)."""
    shared = set(first["flight_id"]) & set(second["flight_id"])
    if shared:
        raise LeakageError(f"{len(shared)} flights in two splits, e.g. {sorted(shared)[:3]}")


def fit_categories(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Return the sorted category list of each categorical feature, from the training split."""
    return {
        name: sorted(frame[name].dropna().astype(str).unique()) for name in CATEGORICAL_FEATURES
    }


def model_frame(
    frame: pd.DataFrame, categories: Mapping[str, Sequence[str]], float_dtype: str = "float32"
) -> pd.DataFrame:
    """Return the model input: schema order, numbers as floats, codes as fixed categoricals.

    An unknown code becomes NaN, so a new airport is scored as "unknown airport" rather than
    breaking the request or silently mapping onto another airport's category.
    """
    check_feature_columns(FEATURE_NAMES)
    out = pd.DataFrame(index=frame.index)
    for name in FEATURE_NAMES:
        if name in CATEGORICAL_FEATURES:
            values = frame[name].astype("object").where(frame[name].notna(), None)
            out[name] = pd.Categorical(values, categories=list(categories[name]))
        else:
            out[name] = pd.to_numeric(frame[name], errors="coerce").astype(float_dtype)
    return out
