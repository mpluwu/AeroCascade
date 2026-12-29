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

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.timeutils import month_range
from cascade.features.backfill import snapshots_path
from cascade.features.schema import (
    CATEGORICAL_FEATURES,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    is_forbidden,
)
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
    snapshots: pd.DataFrame,
    flights: pd.DataFrame,
    delay_clip_min: float,
    cutoff: datetime | None = None,
) -> pd.DataFrame:
    """Join labels and apply the exclusions; return time-trigger rows with ``y_*`` columns.

    With a ``cutoff`` only labels known by then are kept: a departure label is known at the
    flight's actual gate-out. A retrain at a cutoff thus sees exactly what an OCC would have
    known at that moment (point-in-time applies to training too, chapter 07 section 6).
    """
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
    if cutoff is not None:
        keep &= joined["act_out_utc"] <= pd.Timestamp(cutoff)
    labelled = joined.loc[keep].copy()
    labelled["y_del15"] = labelled["del15"].astype(bool).astype("int8")
    labelled["y_dep_delay_min"] = labelled["dep_delay_minutes"].clip(0, delay_clip_min)
    return labelled.drop(columns=_FLIGHT_COLUMNS[1:]).reset_index(drop=True)


def load_labelled(
    settings: Settings, months: Sequence[str], cutoff: datetime | None = None
) -> pd.DataFrame:
    """Read snapshots and processed flights for the months and label them."""
    frames = []
    for month in months:
        snapshots = pd.read_parquet(snapshots_path(settings.data_path, month))
        flights = pd.read_parquet(
            processed_path(settings.data_path, month), columns=_FLIGHT_COLUMNS
        )
        frames.append(label_snapshots(snapshots, flights, settings.training.delay_clip_min, cutoff))
    return pd.concat(frames, ignore_index=True)


def sample_horizons(
    frame: pd.DataFrame, sampling: Mapping[str, float], seed: int | Sequence[int]
) -> pd.DataFrame:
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
    # Columns are collected first and the frame built once: inserting 70 columns one by one took
    # about 10 ms per call whatever the row count, half of a single /score request (T4.6).
    columns: dict[str, Any] = {}
    for name in FEATURE_NAMES:
        if name in CATEGORICAL_FEATURES:
            values = frame[name].astype("object").where(frame[name].notna(), None)
            columns[name] = pd.Categorical(values, categories=list(categories[name]))
        else:
            numbers = pd.to_numeric(frame[name], errors="coerce").astype(float_dtype)
            columns[name] = numbers.to_numpy()
    return pd.DataFrame(columns, index=frame.index)


SPLITS = ("train", "valid", "test")
_METADATA = [
    "flight_id",
    "snapshot_time",
    "trigger",
    "tail_number",
    "sched_dep_utc",
    "max_source_time",
]


def dataset_path(data_path: Path, split: str, directory: str = "training") -> Path:
    """Return one split's file; ``directory`` is ``training.dataset_dir`` under the data dir."""
    return data_path / directory / f"{split}.parquet"


def month_seed(seed: int, month: str) -> list[int]:
    """Return the sampling seed of one month, so a month's sample never depends on the others."""
    year, number = (int(part) for part in month.split("-"))
    return [seed, year, number]


def downcast(frame: pd.DataFrame, float_dtype: str) -> pd.DataFrame:
    """Store numeric features and the delay label as ``training.float_dtype`` to halve memory."""
    numeric = [name for name in FEATURE_NAMES if name not in CATEGORICAL_FEATURES]
    out = frame.copy()
    out[numeric] = out[numeric].astype(float_dtype)
    out["y_dep_delay_min"] = out["y_dep_delay_min"].astype(float_dtype)
    return out


def split_frame(
    settings: Settings,
    split: str,
    first: date,
    last: date | None,
    cutoff: datetime | None = None,
) -> pd.DataFrame:
    """Build one split from the snapshot months it spans; only ``train`` is horizon-sampled.

    Evaluation splits keep every time-trigger row: resampling them would change the population the
    metrics describe (chapter 05 section 1, W4).
    """
    training = settings.training
    end = last or date.fromisoformat(f"{settings.scope.data_end}-28")
    months = month_range(first.strftime("%Y-%m"), end.strftime("%Y-%m"))
    parts = []
    for month in months:
        if not snapshots_path(settings.data_path, month).is_file():
            raise FileNotFoundError(f"no snapshots for {month}: run `make features` first")
        labelled = load_labelled(settings, [month], cutoff)
        days = labelled["sched_dep_utc"].dt.date
        labelled = labelled.loc[(days >= first) & (days <= end)]
        if split == "train":
            labelled = sample_horizons(
                labelled, training.horizon_sampling, month_seed(settings.project.seed, month)
            )
        columns = [*_METADATA, *FEATURE_NAMES, *LABEL_COLUMNS]
        parts.append(downcast(labelled[columns], training.float_dtype))
    frame = pd.concat(parts, ignore_index=True)
    if split == "train" and len(frame) > training.max_rows:
        keep = np.random.default_rng(settings.project.seed).choice(
            len(frame), training.max_rows, replace=False
        )
        frame = frame.iloc[np.sort(keep)].reset_index(drop=True)
    return frame


def build_datasets(settings: Settings, cutoff: datetime | None = None) -> dict[str, Any]:
    """Write the train, valid and test splits and a manifest; returns the manifest.

    Checks run on the result, not only on the code: no flight in two splits, no forbidden column
    among the features, and every row point-in-time correct. One split is in memory at a time
    (the three together would need about 8 GB); only flight ids are kept for the split guard, and
    if that guard fails every written split is removed, so a leaky dataset never stays on disk.
    """
    from cascade.features.guards import assert_point_in_time

    bounds = {
        "train": settings.splits.train,
        "valid": settings.splits.valid,
        "test": settings.splits.test,
    }
    check_feature_columns(FEATURE_NAMES)
    manifest: dict[str, Any] = {"splits": {}, "feature_schema_version": FEATURE_SCHEMA_VERSION}
    flights: dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        frame = split_frame(settings, split, *bounds[split], cutoff=cutoff)
        assert_point_in_time(frame, settings.prediction.scoring_window_min)
        path = dataset_path(settings.data_path, split, settings.training.dataset_dir)
        with atomic_write(path) as temp:
            frame.to_parquet(temp, compression="zstd", index=False)
        manifest["splits"][split] = split_summary(frame)
        flights[split] = frame[["flight_id"]].drop_duplicates()
        del frame
    try:
        for index, split in enumerate(SPLITS):
            for other in SPLITS[index + 1 :]:
                assert_disjoint(flights[split], flights[other])
    except LeakageError:
        for split in SPLITS:
            dataset_path(settings.data_path, split, settings.training.dataset_dir).unlink(
                missing_ok=True
            )
        raise
    if cutoff is not None:
        manifest["cutoff"] = cutoff.isoformat()
    manifest_path = settings.data_path / settings.training.dataset_dir / "manifest.json"
    with atomic_write(manifest_path) as temp:
        temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def split_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Return one split's manifest entry: sizes, date range, base rate and a content hash."""
    digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return {
        "rows": len(frame),
        "flights": int(frame["flight_id"].nunique()),
        "first_departure": str(frame["sched_dep_utc"].min()),
        "last_departure": str(frame["sched_dep_utc"].max()),
        "base_rate": round(float(frame["y_del15"].mean()), 4),
        "rows_per_horizon": {
            str(int(h)): int(n) for h, n in frame["horizon_min"].value_counts().sort_index().items()
        },
        "content_hash": digest.hexdigest(),
    }
