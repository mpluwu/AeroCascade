"""Tail-swap sensitivity: what the champion loses when some rotations are wrong (10 section 2).

BTS names the aircraft that actually flew, not the one that was planned, so the rotation features
may look better than they would in real time. Here a share of one test month's flights exchange
their tail numbers, the unchanged feature engine replays the month, and the champion scores the
same flights before and after. Nothing is retrained and nothing under ``data/`` is written.

A swap pairs two flights of the same origin and local flight date, as when an airline exchanges two
aircraft on the ground. A flight with no partner of another tail that day cannot be swapped.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.logs import get_logger
from cascade.common.timeutils import month_range, month_start, next_month_start
from cascade.events.builder import iter_envelopes, order_events, read_events
from cascade.events.schemas import EventType
from cascade.features.backfill import SnapshotTable
from cascade.features.engine import FeatureEngine
from cascade.features.guards import assert_point_in_time
from cascade.features.schema import FEATURE_NAMES
from cascade.features.stats_job import load_monthly_stats
from cascade.normalize.flights import processed_path
from cascade.training.ablation import BOOTSTRAP_DRAWS, FULL, NoChampionError, day_bootstrap
from cascade.training.dataset import downcast, label_snapshots

log = get_logger(__name__)

SWAP_FRACTION = 0.05
SWAPPED = "tail_swaps"
Scorer = Callable[[pd.DataFrame], np.ndarray]


def month_flights(events: pd.DataFrame, month: str) -> pd.DataFrame:
    """The month's scheduled flights that have a tail number, in a stable order."""
    scheduled = events.loc[events["event_type"] == EventType.FLIGHT_SCHEDULED.value]
    flights = pd.DataFrame([json.loads(text) for text in scheduled["payload_json"]])
    departs = pd.to_datetime(flights["sched_dep_utc"], utc=True)
    keep = (
        (departs >= month_start(month))
        & (departs < next_month_start(month))
        & flights["tail_number"].notna()
    )
    columns = ["flight_id", "tail_number", "origin", "flight_date_local"]
    return flights.loc[keep, columns].sort_values("flight_id").reset_index(drop=True)


def choose_swaps(flights: pd.DataFrame, fraction: float, seed: int) -> dict[str, str]:
    """Return ``{flight_id: new tail}`` for about ``fraction`` of the flights, swapped in pairs."""
    if not 0 <= fraction <= 1:
        raise ValueError(f"fraction must be between 0 and 1, not {fraction}")
    rng = np.random.default_rng(seed)
    ids = flights["flight_id"].to_numpy()
    tails = flights["tail_number"].to_numpy()
    pairs: list[tuple[int, int]] = []
    for _, group in flights.groupby(["flight_date_local", "origin"], sort=True):
        order = rng.permutation(group.index.to_numpy())
        pairs.extend(
            (first, second)
            for first, second in zip(order[::2], order[1::2], strict=False)
            if tails[first] != tails[second]
        )
    wanted = round(fraction * len(flights) / 2)
    if wanted > len(pairs):
        raise ValueError(f"only {2 * len(pairs)} flights can be swapped, {2 * wanted} asked")
    swaps: dict[str, str] = {}
    for index in rng.permutation(len(pairs))[:wanted]:
        first, second = pairs[index]
        swaps[str(ids[first])] = str(tails[second])
        swaps[str(ids[second])] = str(tails[first])
    return swaps


def swap_events(events: pd.DataFrame, swaps: dict[str, str]) -> pd.DataFrame:
    """Return a copy of the event log in which the chosen flights carry their new tail."""
    changed = events.copy()
    if not swaps:
        return changed
    tails = changed["flight_id"].map(swaps)
    changed.loc[tails.notna(), "entity_key"] = tails[tails.notna()]
    scheduled = tails.notna() & (changed["event_type"] == EventType.FLIGHT_SCHEDULED.value)
    changed.loc[scheduled, "payload_json"] = [
        json.dumps({**json.loads(text), "tail_number": tail}, sort_keys=True)
        for text, tail in zip(changed.loc[scheduled, "payload_json"], tails[scheduled], strict=True)
    ]
    # The tail is the entity key, which is part of the log's total order.
    return order_events(changed)


def replay(settings: Settings, events: pd.DataFrame, month: str, stats: Any) -> pd.DataFrame:
    """Run the engine over ``events`` and return the month's snapshots, like the backfill."""
    engine = FeatureEngine.from_settings(settings, stats=stats)
    table = SnapshotTable()
    first, upper = month_start(month), next_month_start(month)
    for snapshot in engine.run(iter_envelopes(events)):
        if first <= snapshot.sched_dep_utc < upper:
            table.add(snapshot)
    frame = table.frame()
    assert_point_in_time(frame, settings.prediction.scoring_window_min)
    return frame


def labelled_rows(settings: Settings, snapshots: pd.DataFrame, month: str) -> pd.DataFrame:
    """Label the snapshots and keep the primary horizon, typed like the test split."""
    flights = pd.read_parquet(processed_path(settings.data_path, month))
    rows = label_snapshots(snapshots, flights, settings.training.delay_clip_min)
    rows = rows.loc[rows["horizon_min"] == settings.prediction.primary_horizon_min]
    return downcast(rows, settings.training.float_dtype).sort_values("flight_id", ignore_index=True)


def champion_scorer(settings: Settings) -> tuple[str, Scorer]:
    """Return the champion's version and a function that scores feature rows with it."""
    import mlflow
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    name = settings.registry.model_name
    try:
        version = str(
            MlflowClient()
            .get_model_version_by_alias(name, settings.registry.champion_alias)
            .version
        )
    except MlflowException as error:
        raise NoChampionError(
            "no champion in the registry: run make train and make initial-gate"
        ) from error
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version}")

    def score(rows: pd.DataFrame) -> np.ndarray:
        return np.asarray(model.predict(rows[list(FEATURE_NAMES)])["p_del15"], dtype=float)

    return version, score


def check_month(settings: Settings, month: str) -> None:
    """Refuse a month outside the test split: the champion may have learnt from it."""
    first, last = settings.splits.test
    end = last.strftime("%Y-%m") if last else settings.scope.data_end
    allowed = month_range(first.strftime("%Y-%m"), end)
    if month not in allowed:
        raise ValueError(f"{month} is not a test month ({allowed[0]} to {allowed[-1]})")


def run_tail_swaps(
    settings: Settings,
    month: str | None = None,
    fraction: float = SWAP_FRACTION,
    seed: int | None = None,
) -> dict[str, Any]:
    """Score one test month with and without swaps; write ``tail_swaps.{csv,json}``."""
    month = month or settings.splits.test[0].strftime("%Y-%m")
    check_month(settings, month)
    seed = settings.project.seed if seed is None else seed
    version, score = champion_scorer(settings)

    lower = month_start(month) - timedelta(hours=settings.replay.warmup_hours)
    events = read_events(settings.data_path, lower, next_month_start(month))
    if events.empty:
        raise FileNotFoundError(f"no events for {month}: run `cascade events build` first")
    stats = load_monthly_stats(settings, month_range(lower.strftime("%Y-%m"), month))
    if stats is None:
        log.warning("tail_swaps.without_stats", month=month)

    flights = month_flights(events, month)
    swaps = choose_swaps(flights, fraction, seed)
    before = labelled_rows(settings, replay(settings, events, month, stats), month)
    changed = swap_events(events, swaps)
    after = labelled_rows(settings, replay(settings, changed, month, stats), month)
    if not before["flight_id"].equals(after["flight_id"]):
        raise RuntimeError("the two replays did not score the same flights")

    y = before["y_del15"].to_numpy()
    scores = {FULL: score(before), SWAPPED: score(after)}
    low, high = day_bootstrap(y, scores, before["sched_dep_utc"].dt.date.to_numpy(), seed)[SWAPPED]
    original, swapped = (float(average_precision_score(y, s)) for s in scores.values())
    features = list(FEATURE_NAMES)
    differs = before[features].ne(after[features]) & ~(
        before[features].isna() & after[features].isna()
    )
    primary = settings.prediction.primary_horizon_min
    record = {
        "month": month,
        "champion_version": version,
        "seed": seed,
        "fraction_asked": fraction,
        "flights_with_tail": len(flights),
        "flights_swapped": len(swaps),
        "rows_scored": len(before),
        "rows_with_changed_features": int(differs.any(axis=1).sum()),
        "horizon_min": primary,
        "pr_auc_original": original,
        "pr_auc_swapped": swapped,
        "delta_pr_auc": swapped - original,
        "delta_low": low,
        "delta_high": high,
        "bootstrap": {"unit": "departure day (UTC)", "draws": BOOTSTRAP_DRAWS, "interval": 0.95},
    }
    table = pd.DataFrame(
        [
            {"variant": "original", f"pr_auc_h{primary}": original, "delta_pr_auc": 0.0},
            {
                "variant": SWAPPED,
                f"pr_auc_h{primary}": swapped,
                "delta_pr_auc": swapped - original,
                "delta_low": low,
                "delta_high": high,
            },
        ]
    ).fillna(0.0)
    out = settings.reports_path / "assets" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    with atomic_write(out / "tail_swaps.csv") as temp:
        table.to_csv(temp, index=False, float_format="%.6g")
    with atomic_write(out / "tail_swaps.json") as temp:
        temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
