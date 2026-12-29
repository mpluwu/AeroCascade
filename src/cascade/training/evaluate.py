"""The evaluation harness: one procedure for the model and every baseline (chapter 05 section 5).

Every scorer is judged on the same rows with the same rules, so a difference in a table is a
difference between scorers, never between procedures:

* probability and ranking metrics per horizon and over all rows (``{split}_{metric}_h{h}`` and
  ``{split}_{metric}_all``, chapter 05 section 7);
* precision, recall and F1 at the threshold that maximises F1 on validation. The threshold is then
  frozen and applied to test, so no test number was tuned on test;
* the controller's view. The dashboard shows the top ``dashboard.alert_budget_share`` of each day's
  flights, so the question is how many delayed flights that list holds (alert-budget recall), how
  many delay minutes it covers two hours or more ahead, and how early a delayed flight first
  appears in it ("notice time");
* slices at the primary horizon: hub or not, origin flight category, leg of the day, local time
  band, month, and confirmed anomaly periods. An aggregate can hide a slice that got worse, which
  is why the promotion gate (chapter 07) looks at slices too.

A ranking score (B2, minutes of propagated delay) has no probability, so Brier, log loss, ECE and
the mean prediction are not reported for it. Its ranking metrics use a strictly increasing map to
(0, 1), which leaves PR-AUC and ROC-AUC unchanged (they depend on the order only).

Nothing here resamples the evaluation rows (W4): imbalance is handled by the choice of metrics.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.features.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from cascade.reporting.data_report import Anomaly
from cascade.training.baselines import Baseline
from cascade.training.metrics import probability_metrics

log = structlog.get_logger(__name__)

EXPERIMENT = "cascade-baselines"
EVAL_SPLITS = ("valid", "test")
PROBABILITY_ONLY = ("brier", "log_loss", "ece", "mean_p")
FLTCAT_NAMES = {0.0: "VFR", 1.0: "MVFR", 2.0: "IFR", 3.0: "LIFR"}
TIME_BANDS = ((0, 6, "00-06"), (6, 12, "06-12"), (12, 18, "12-18"), (18, 24, "18-24"))
# Categorical slots 1 to 8 of the reference palette, assigned in order, never cycled (dataviz).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
ERROR_ROWS = 20
_RANKING_SCALE_MIN = 60.0


@dataclass
class Scored:
    """One scorer's scores on the evaluation splits.

    ``kind`` is ``"probability"`` or ``"ranking"``. ``rule_threshold`` is a scorer's own decision
    rule (B2: delayed if the propagated delay is at least 15 minutes); without one, the threshold
    is fitted on validation.
    """

    name: str
    kind: str
    scores: dict[str, np.ndarray]
    rule_threshold: float | None = None
    description: str = ""


@dataclass
class Evaluation:
    """What one evaluation produced: named metrics per scorer, tables and frozen thresholds."""

    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Return the score threshold with the highest F1; call it on validation only."""
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y, score)
    if not len(thresholds):
        return 0.5
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0
    )
    return float(thresholds[int(np.argmax(f1[:-1]))])


def at_threshold(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    """Return precision, recall and F1 when every score at or above ``threshold`` is flagged."""
    flagged = score >= threshold
    positives = int((y == 1).sum())
    hits = int((flagged & (y == 1)).sum())
    precision = hits / int(flagged.sum()) if flagged.any() else math.nan
    recall = hits / positives if positives else math.nan
    if math.isnan(precision) or math.isnan(recall):
        f1 = math.nan
    else:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def daily_top(frame: pd.DataFrame, score: np.ndarray, share: float) -> np.ndarray:
    """Flag the top ``share`` of each day's flights at each horizon: the dashboard's alert list.

    A day is the UTC date of the scheduled departure. The list holds ``ceil(share * n)`` flights,
    and ties are broken by flight id, so the list is the same on every run.
    """
    work = pd.DataFrame(
        {
            "day": frame["sched_dep_utc"].dt.floor("D").to_numpy(),
            "horizon": frame["horizon_min"].to_numpy(),
            "score": np.asarray(score, dtype=float),
            "flight": frame["flight_id"].to_numpy(),
        }
    )
    work = work.sort_values(
        ["day", "horizon", "score", "flight"], ascending=[True, True, False, True]
    )
    groups = work.groupby(["day", "horizon"], sort=False)
    rank = groups.cumcount().to_numpy()
    size = groups["score"].transform("size").to_numpy()
    flags = np.zeros(len(work), dtype=bool)
    flags[work.index.to_numpy()] = rank < np.ceil(share * size)
    return flags


def controller_metrics(
    frame: pd.DataFrame, score: np.ndarray, share: float, primary_horizon: int
) -> tuple[dict[str, float], pd.DataFrame]:
    """Return alert-budget recall per horizon, delay minutes caught, and the notice-time table.

    ``delay_minutes_caught_h{h}`` (h at or above the primary horizon) is the share of the delay
    minutes of delayed flights whose row is in the list; minutes are the clipped label
    (``training.delay_clip_min``), so one extreme delay cannot dominate.
    """
    flags = daily_top(frame, score, share)
    y = frame["y_del15"].to_numpy()
    minutes = frame["y_dep_delay_min"].to_numpy(dtype=float)
    horizons = frame["horizon_min"].to_numpy()
    result: dict[str, float] = {}
    for horizon in sorted(np.unique(horizons), reverse=True):
        delayed = (horizons == horizon) & (y == 1)
        suffix = f"h{int(horizon)}"
        result[f"top_share_recall_{suffix}"] = (
            float(flags[delayed].mean()) if delayed.any() else math.nan
        )
        if horizon >= primary_horizon and delayed.any():
            total = minutes[delayed].sum()
            caught = minutes[delayed & flags].sum()
            result[f"delay_minutes_caught_{suffix}"] = float(caught / total) if total else math.nan
    delayed_rows = frame.loc[y == 1, ["flight_id", "horizon_min"]].assign(flagged=flags[y == 1])
    first = delayed_rows.loc[delayed_rows["flagged"]].groupby("flight_id")["horizon_min"].max()
    flights = int(delayed_rows["flight_id"].nunique())
    counts = first.value_counts().sort_index(ascending=False)
    table = pd.DataFrame(
        {
            "first_alert_horizon_min": [*(str(int(h)) for h in counts.index), "never"],
            "delayed_flights": [*(int(n) for n in counts.to_numpy()), flights - len(first)],
        }
    )
    table["share"] = (table["delayed_flights"] / max(flights, 1)).round(4)
    return result, table


def slice_labels(frame: pd.DataFrame, anomalies: Sequence[Anomaly]) -> pd.DataFrame:
    """Return, for every row, its slice in each family of chapter 05 section 5.

    The anomaly family uses the scheduled departure's UTC date and, for an airport-specific
    disruption, only flights from or to that airport.
    """
    category = frame["o_fltcat"].map(FLTCAT_NAMES).fillna("unknown")
    leg = frame["leg_index_of_day"].clip(upper=4).map({1.0: "1", 2.0: "2", 3.0: "3", 4.0: "4+"})
    hour = frame["sched_dep_hour_local"].to_numpy()
    band = np.full(len(frame), "unknown", dtype=object)
    for low, high, name in TIME_BANDS:
        band[(hour >= low) & (hour < high)] = name
    day = frame["sched_dep_utc"].dt.strftime("%Y-%m-%d")
    in_anomaly = pd.Series(False, index=frame.index)
    for anomaly in anomalies:
        during = (day >= anomaly.start) & (day <= anomaly.end)
        if anomaly.airports:
            during &= frame["origin"].isin(anomaly.airports) | frame["dest"].isin(anomaly.airports)
        in_anomaly |= during
    return pd.DataFrame(
        {
            "hub": np.where(frame["origin_is_hub"] == 1, "hub", "non-hub"),
            "origin_fltcat": category.astype(str),
            "leg_of_day": leg.fillna("unknown").astype(str),
            "time_band": band,
            "month": frame["sched_dep_utc"].dt.strftime("%Y-%m"),
            "anomaly": np.where(in_anomaly, "anomaly", "normal"),
        },
        index=frame.index,
    )


def _as_unit(score: np.ndarray) -> np.ndarray:
    """Map a ranking score into (0, 1) without changing its order (for PR-AUC and ROC-AUC)."""
    return np.asarray(
        0.5 + np.arctan(np.asarray(score, dtype=float) / _RANKING_SCALE_MIN) / math.pi
    )


def _metrics(
    scorer: Scored, y: np.ndarray, score: np.ndarray, threshold: float
) -> dict[str, float]:
    """Probability or ranking metrics of one set of rows, plus the thresholded counts."""
    ranking = scorer.kind == "ranking"
    values = probability_metrics(y, _as_unit(score) if ranking else score)
    if ranking:
        values.update(dict.fromkeys(PROBABILITY_ONLY, math.nan))
    values.update(at_threshold(y, score, threshold))
    return values


def _horizon_groups(frame: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    horizons = frame["horizon_min"].to_numpy()
    groups = [("all", np.ones(len(frame), dtype=bool))]
    groups += [(f"h{int(h)}", horizons == h) for h in sorted(np.unique(horizons), reverse=True)]
    return groups


def evaluate(
    splits: Mapping[str, pd.DataFrame],
    scorers: Sequence[Scored],
    settings: Settings,
    anomalies: Sequence[Anomaly] = (),
) -> Evaluation:
    """Evaluate every scorer on ``valid`` and ``test``; thresholds come from ``valid`` only."""
    out = Evaluation()
    primary = settings.prediction.primary_horizon_min
    share = settings.dashboard.alert_budget_share
    horizon_rows: list[dict[str, Any]] = []
    controller_rows: list[dict[str, Any]] = []
    notice_tables: list[pd.DataFrame] = []
    slice_rows: list[dict[str, Any]] = []
    error_tables: list[pd.DataFrame] = []
    test = splits["test"]
    at_primary = test["horizon_min"].to_numpy() == primary
    labels = slice_labels(test.loc[at_primary], anomalies)
    for scorer in scorers:
        if scorer.rule_threshold is not None:
            threshold = scorer.rule_threshold
        else:
            valid = splits["valid"]
            threshold = best_f1_threshold(valid["y_del15"].to_numpy(), scorer.scores["valid"])
        out.thresholds[scorer.name] = threshold
        named: dict[str, float] = {"threshold": threshold}
        for split in EVAL_SPLITS:
            frame, score = splits[split], scorer.scores[split]
            y_all = frame["y_del15"].to_numpy()
            for suffix, mask in _horizon_groups(frame):
                values = _metrics(scorer, y_all[mask], score[mask], threshold)
                named.update({f"{split}_{metric}_{suffix}": v for metric, v in values.items()})
                horizon_rows.append(
                    {"model": scorer.name, "split": split, "horizon": suffix, **values}
                )
            controller, notice = controller_metrics(frame, score, share, primary)
            named.update({f"{split}_{key}": value for key, value in controller.items()})
            controller_rows.append({"model": scorer.name, "split": split, **controller})
            notice_tables.append(notice.assign(model=scorer.name, split=split))
        slice_rows += _slice_rows(scorer, labels, test, at_primary, threshold)
        error_tables.append(_errors(scorer, test, at_primary, threshold))
        out.metrics[scorer.name] = named
    out.tables["horizons"] = pd.DataFrame(horizon_rows)
    out.tables["controller"] = pd.DataFrame(controller_rows)
    out.tables["notice_time"] = pd.concat(notice_tables, ignore_index=True)[
        ["model", "split", "first_alert_horizon_min", "delayed_flights", "share"]
    ]
    out.tables["slices"] = pd.DataFrame(slice_rows)
    out.tables["errors"] = pd.concat(error_tables, ignore_index=True)
    return out


def _slice_rows(
    scorer: Scored,
    labels: pd.DataFrame,
    test: pd.DataFrame,
    at_primary: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    """Metrics of one scorer per slice, on test at the primary horizon."""
    y = test["y_del15"].to_numpy()[at_primary]
    score = scorer.scores["test"][at_primary]
    rows = []
    for family in labels.columns:
        codes = labels[family].to_numpy()
        for value in sorted(set(codes)):
            mask = codes == value
            values = _metrics(scorer, y[mask], score[mask], threshold)
            rows.append(
                {
                    "model": scorer.name,
                    "family": family,
                    "slice": str(value),
                    "n": int(values["n"]),
                    "base_rate": values["base_rate"],
                    "pr_auc": values["pr_auc"],
                    "roc_auc": values["roc_auc"],
                    "ece": values["ece"],
                    "recall": values["recall"],
                }
            )
    return rows


def _errors(
    scorer: Scored, test: pd.DataFrame, at_primary: np.ndarray, threshold: float
) -> pd.DataFrame:
    """The 20 most confident misses each way at the primary horizon on test, with features.

    False negatives are delayed flights with the lowest scores; false positives are on-time flights
    with the highest scores. They show a reviewer what the scorer cannot see. Ties are broken by
    flight id so the table is the same on every run.
    """
    frame = test.loc[at_primary]
    score = scorer.scores["test"][at_primary]
    y = frame["y_del15"].to_numpy()
    columns = ["flight_id", "snapshot_time", "sched_dep_utc", "y_del15", "y_dep_delay_min"]
    columns += [name for name in FEATURE_NAMES if name in frame.columns and name not in columns]
    scored = frame[columns].assign(score=score)
    misses = scored.loc[(y == 1) & (score < threshold)].sort_values(["score", "flight_id"])
    alarms = scored.loc[(y == 0) & (score >= threshold)].sort_values(
        ["score", "flight_id"], ascending=[False, True]
    )
    return pd.concat(
        [
            misses.head(ERROR_ROWS).assign(error="false_negative"),
            alarms.head(ERROR_ROWS).assign(error="false_positive"),
        ]
    ).assign(model=scorer.name)


def write_report(
    evaluation: Evaluation,
    scorers: Sequence[Scored],
    splits: Mapping[str, pd.DataFrame],
    directory: Path,
    settings: Settings,
) -> list[Path]:
    """Write ``metrics.json``, the CSV tables, the figures and a tables-only ``summary.md``."""
    directory.mkdir(parents=True, exist_ok=True)
    written = [_write_text(directory / "metrics.json", metrics_json(evaluation))]
    for name, table in evaluation.tables.items():
        path = directory / f"{name}.csv"
        with atomic_write(path) as temp:
            table.to_csv(temp, index=False, float_format="%.6g")
        written.append(path)
    written += _figures(evaluation, scorers, splits, directory, settings)
    written.append(_write_text(directory / "summary.md", summary_markdown(evaluation, settings)))
    return written


def _write_text(path: Path, text: str) -> Path:
    with atomic_write(path) as temp:
        temp.write_text(text, encoding="utf-8")
    return path


def metrics_json(evaluation: Evaluation) -> str:
    """Return the metrics as JSON; NaN becomes ``null``, because JSON has no NaN."""
    clean = {
        model: {key: (None if math.isnan(value) else value) for key, value in named.items()}
        for model, named in evaluation.metrics.items()
    }
    return json.dumps(clean, indent=2, sort_keys=True)


def _cell(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{float(value):.3f}"


def summary_markdown(evaluation: Evaluation, settings: Settings) -> str:
    """Return tables only, no prose: the team writes the interpretation (golden rule 10)."""
    primary = settings.prediction.primary_horizon_min
    share = settings.dashboard.alert_budget_share
    lines = [
        f"# Evaluation summary (primary horizon {primary} min, alert list top {share:.0%} daily)",
        "",
        f"| model | split | PR-AUC h{primary} | ROC-AUC h{primary} | Brier h{primary} "
        f"| ECE h{primary} | F1 h{primary} | PR-AUC all | list recall h{primary} "
        f"| delay min caught h{primary} | threshold |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model, named in evaluation.metrics.items():
        for split in EVAL_SPLITS:
            keys = [f"{split}_{metric}_h{primary}" for metric in ("pr_auc", "roc_auc", "brier")]
            keys += [f"{split}_ece_h{primary}", f"{split}_f1_h{primary}", f"{split}_pr_auc_all"]
            keys += [f"{split}_top_share_recall_h{primary}"]
            keys += [f"{split}_delay_minutes_caught_h{primary}", "threshold"]
            cells = " | ".join(_cell(named.get(key)) for key in keys)
            lines.append(f"| {model} | {split} | {cells} |")
    horizons = evaluation.tables["horizons"]
    test = horizons[horizons["split"] == "test"]
    order = list(dict.fromkeys(test["horizon"]))
    lines += ["", "## Test PR-AUC by horizon", "", "| model | " + " | ".join(order) + " |"]
    lines.append("|---|" + "---|" * len(order))
    for model, rows in test.groupby("model", sort=False):
        values = rows.set_index("horizon")["pr_auc"]
        lines.append(f"| {model} | " + " | ".join(_cell(values.get(h)) for h in order) + " |")
    slices = evaluation.tables["slices"]
    models = list(dict.fromkeys(slices["model"]))
    lines += ["", f"## Test PR-AUC by slice at h{primary}", ""]
    lines.append("| family | slice | n | base rate | " + " | ".join(models) + " |")
    lines.append("|---|---|---|---|" + "---|" * len(models))
    for (family, value), rows in slices.groupby(["family", "slice"], sort=False):
        by_model = rows.set_index("model")["pr_auc"]
        first = rows.iloc[0]
        cells = " | ".join(_cell(by_model.get(model)) for model in models)
        lines.append(
            f"| {family} | {value} | {int(first['n'])} | {_cell(first['base_rate'])} | {cells} |"
        )
    return "\n".join(lines) + "\n"


def _figures(
    evaluation: Evaluation,
    scorers: Sequence[Scored],
    splits: Mapping[str, pd.DataFrame],
    directory: Path,
    settings: Settings,
) -> list[Path]:
    """PR curves, reliability and slice bars at the primary horizon; PR-AUC by horizon."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import precision_recall_curve

    from cascade.reporting.assets import GRID, SURFACE, TEXT, TEXT_SECONDARY, _style

    primary = settings.prediction.primary_horizon_min
    test = splits["test"]
    mask = test["horizon_min"].to_numpy() == primary
    y = test["y_del15"].to_numpy()[mask]
    colours = {scorer.name: SERIES[index % len(SERIES)] for index, scorer in enumerate(scorers)}
    written = []

    def finish(figure: Any, axis: Any, title: str, name: str) -> None:
        axis.set_title(title, loc="left", color=TEXT, fontsize=11)
        legend = axis.legend(frameon=False, fontsize=8, loc="best")
        for text in legend.get_texts():
            text.set_color(TEXT_SECONDARY)
        _style(axis)
        written.append(_save(figure, directory / name))

    figure, axis = plt.subplots(figsize=(6.5, 4.5), facecolor=SURFACE)
    for scorer in scorers:
        precision, recall, _ = precision_recall_curve(y, scorer.scores["test"][mask])
        auc = evaluation.metrics[scorer.name][f"test_pr_auc_h{primary}"]
        axis.plot(
            recall,
            precision,
            color=colours[scorer.name],
            linewidth=2,
            label=f"{scorer.name}  PR-AUC {auc:.3f}",
        )
    base = float(y.mean())
    axis.axhline(base, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (3, 3)))
    axis.annotate(
        f"base rate {base:.3f}",
        (0.99, base),
        xytext=(0, -3),
        textcoords="offset points",
        color=TEXT_SECONDARY,
        fontsize=8,
        ha="right",
        va="top",
    )
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_xlabel("Recall", color=TEXT_SECONDARY)
    axis.set_ylabel("Precision", color=TEXT_SECONDARY)
    axis.grid(color=GRID, linewidth=0.8)
    finish(figure, axis, f"Precision-recall, test, h={primary} min", "pr_curves.png")

    figure, axis = plt.subplots(figsize=(6.5, 4.5), facecolor=SURFACE)
    axis.plot(
        [0, 1],
        [0, 1],
        color=TEXT_SECONDARY,
        linewidth=1,
        linestyle=(0, (3, 3)),
        label="perfect calibration",
    )
    for scorer in scorers:
        if scorer.kind != "probability":
            continue
        observed, predicted = calibration_curve(
            y, np.clip(scorer.scores["test"][mask], 0, 1), n_bins=15, strategy="quantile"
        )
        axis.plot(
            predicted,
            observed,
            color=colours[scorer.name],
            linewidth=2,
            marker="o",
            markersize=4,
            label=scorer.name,
        )
    axis.set_xlabel("Mean predicted probability (15 equal-count bins)", color=TEXT_SECONDARY)
    axis.set_ylabel("Observed delay rate", color=TEXT_SECONDARY)
    axis.grid(color=GRID, linewidth=0.8)
    finish(figure, axis, f"Reliability, test, h={primary} min", "reliability.png")

    table = evaluation.tables["horizons"]
    table = table[(table["split"] == "test") & (table["horizon"] != "all")].copy()
    table["minutes"] = table["horizon"].str[1:].astype(int)
    figure, axis = plt.subplots(figsize=(6.5, 4.0), facecolor=SURFACE)
    for scorer in scorers:
        rows = table[table["model"] == scorer.name].sort_values("minutes", ascending=False)
        axis.plot(
            rows["minutes"],
            rows["pr_auc"],
            color=colours[scorer.name],
            linewidth=2,
            marker="o",
            markersize=5,
            label=scorer.name,
        )
    axis.set_xticks(sorted(table["minutes"].unique()))
    axis.invert_xaxis()
    axis.set_xlabel("Minutes before scheduled departure", color=TEXT_SECONDARY)
    axis.set_ylabel("PR-AUC", color=TEXT_SECONDARY)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    finish(figure, axis, "PR-AUC by horizon, test", "pr_auc_by_horizon.png")

    written.append(_slice_figure(evaluation, scorers, colours, directory, primary))
    return written


def _slice_figure(
    evaluation: Evaluation,
    scorers: Sequence[Scored],
    colours: Mapping[str, str],
    directory: Path,
    primary: int,
) -> Path:
    """One panel per slice family: grouped horizontal bars of PR-AUC, one bar per scorer."""
    import matplotlib.pyplot as plt

    from cascade.reporting.assets import GRID, SURFACE, TEXT, TEXT_SECONDARY, _style

    slices = evaluation.tables["slices"]
    families = list(dict.fromkeys(slices["family"]))
    names = [scorer.name for scorer in scorers]
    counts = [slices.loc[slices["family"] == family, "slice"].nunique() for family in families]
    figure, axes = plt.subplots(
        len(families),
        1,
        figsize=(7.5, 1.2 + 0.18 * len(names) * sum(counts) + 0.45 * len(families)),
        facecolor=SURFACE,
        gridspec_kw={"height_ratios": counts},
        sharex=True,
    )
    panels = list(np.atleast_1d(axes))
    height = 0.8 / len(names)
    for axis, family in zip(panels, families, strict=True):
        rows = slices[slices["family"] == family]
        values = list(dict.fromkeys(rows["slice"]))
        sizes = rows.drop_duplicates("slice").set_index("slice")["n"]
        for index, name in enumerate(names):
            data = rows[rows["model"] == name].set_index("slice").reindex(values)
            positions = np.arange(len(values)) + (index - (len(names) - 1) / 2) * height
            axis.barh(
                positions,
                data["pr_auc"].fillna(0.0),
                height=height * 0.9,
                color=colours[name],
                label=name,
            )
        axis.set_yticks(np.arange(len(values)), [f"{v}  (n={int(sizes[v])})" for v in values])
        axis.invert_yaxis()
        axis.set_xlim(0, 1)
        axis.set_title(family.replace("_", " "), loc="left", color=TEXT, fontsize=9)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        _style(axis)
    legend = panels[0].legend(
        frameon=False, fontsize=8, ncols=len(names), loc="lower right", bbox_to_anchor=(1.0, 1.2)
    )
    for text in legend.get_texts():
        text.set_color(TEXT_SECONDARY)
    panels[-1].set_xlabel("PR-AUC", color=TEXT_SECONDARY)
    figure.suptitle(
        f"PR-AUC by slice, test, h={primary} min", x=0.01, ha="left", color=TEXT, fontsize=11
    )
    return _save(figure, directory / "slices.png")


def _save(figure: Any, path: Path) -> Path:
    from cascade.reporting.assets import _save as save

    save(figure, path)
    return path


EVAL_COLUMNS = (
    "flight_id",
    "snapshot_time",
    "sched_dep_utc",
    *FEATURE_NAMES,
    "y_del15",
    "y_dep_delay_min",
)


def load_eval_splits(settings: Settings) -> dict[str, pd.DataFrame]:
    """Read the validation and test splits written by ``cascade train dataset`` (T3.6).

    Only the columns the harness reads are loaded, and airport and carrier codes become pandas
    categories: two splits of two million rows each then fit in about 2.5 GB.
    """
    from cascade.features.schema import CATEGORICAL_FEATURES
    from cascade.training.dataset import dataset_path

    splits = {}
    for split in EVAL_SPLITS:
        frame = pd.read_parquet(
            dataset_path(settings.data_path, split, settings.training.dataset_dir),
            columns=list(EVAL_COLUMNS),
        )
        for name in CATEGORICAL_FEATURES:
            frame[name] = frame[name].astype("category")
        splits[split] = frame
    return splits


def fit_baselines_from_dataset(settings: Settings) -> list[Baseline]:
    """Fit B0 to B3 on the training split written by ``cascade train dataset``.

    The training split is the largest table, and the baselines need little of it: two columns for
    B0 and the prior, and B3's seeded sample. Both are taken from the Arrow table, so the whole
    split is never converted to pandas.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from cascade.training.baselines import fit_baselines, logistic_sample_rows
    from cascade.training.dataset import dataset_path

    table = pq.read_table(
        dataset_path(settings.data_path, "train", settings.training.dataset_dir),
        columns=[*FEATURE_NAMES, "y_del15"],
    )
    narrow = table.select(["sched_dep_hour_local", "y_del15"]).to_pandas()
    positions = logistic_sample_rows(
        table.num_rows, settings.training.baseline_max_rows, settings.project.seed
    )
    sample = table.take(pa.array(positions)).to_pandas()
    del table
    return fit_baselines(narrow, settings, sample)


def score_baselines(
    baselines: Sequence[Baseline], splits: Mapping[str, pd.DataFrame]
) -> list[Scored]:
    """Score every evaluation split with every baseline."""
    return [
        Scored(
            baseline.name,
            baseline.kind,
            {split: baseline.score(frame) for split, frame in splits.items()},
            baseline.rule_threshold,
            baseline.description,
        )
        for baseline in baselines
    ]


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"


def run_tags(settings: Settings) -> dict[str, str]:
    """Return the run tags of chapter 05 section 7 that apply to an evaluation."""
    from cascade.training.dataset import dataset_path
    from cascade.training.train import git_state

    sha, dirty = git_state(settings.project_root)
    manifest = (
        dataset_path(settings.data_path, "train", settings.training.dataset_dir).parent
        / "manifest.json"
    )
    bounds = {
        name: [str(day) for day in getattr(settings.splits, name)]
        for name in ("train", "valid", "test")
    }
    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "dvc_lock_sha": _file_sha(settings.project_root / "dvc.lock"),
        "dataset_manifest_sha": _file_sha(manifest),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "config_hash": settings.config_hash(),
        "data_start": str(settings.scope.data_start),
        "data_end": str(settings.scope.data_end),
        "splits": json.dumps(bounds),
        "carriers": ",".join(settings.scope.carriers),
        "horizons": ",".join(str(h) for h in settings.prediction.horizons_min),
        "trigger_reason": "manual",
    }


def log_to_mlflow(
    settings: Settings,
    run_id: str,
    evaluation: Evaluation,
    scorers: Sequence[Scored],
    directory: Path,
) -> str:
    """Log one parent run holding the report and one nested run per scorer with its metrics.

    Each nested run uses the standard metric names, so a baseline and a model line up column by
    column in the MLflow UI.
    """
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    tags = run_tags(settings)
    with mlflow.start_run(run_name=f"baselines-{run_id}") as parent:
        mlflow.set_tags({**tags, "eval_run_id": run_id})
        mlflow.log_artifacts(str(directory), artifact_path="eval")
        for scorer in scorers:
            with mlflow.start_run(run_name=scorer.name, nested=True):
                mlflow.set_tags({**tags, "model_kind": scorer.kind})
                mlflow.log_params(
                    {
                        "description": scorer.description,
                        "threshold": evaluation.thresholds[scorer.name],
                    }
                )
                mlflow.log_metrics(
                    {
                        key: value
                        for key, value in evaluation.metrics[scorer.name].items()
                        if math.isfinite(value)
                    }
                )
    return str(parent.info.run_id)


def evaluation_dir(settings: Settings, run_id: str) -> Path:
    """Return ``reports/eval/{run_id}``."""
    return settings.reports_path / "eval" / run_id


def evaluate_baselines(settings: Settings, run_id: str, mlflow_logging: bool = True) -> Path:
    """Fit and evaluate B0 to B3, write ``reports/eval/{run_id}/`` and log it to MLflow.

    Only confirmed anomaly periods tag the anomaly slice: a drafted date is not a fact yet (T2.7).
    """
    from cascade.reporting.data_report import load_anomalies

    # Fit before loading the evaluation splits, so the two never share memory (peak about 4 GB).
    baselines = fit_baselines_from_dataset(settings)
    splits = load_eval_splits(settings)
    scorers = score_baselines(baselines, splits)
    anomalies = load_anomalies(
        settings.project_root / "configs" / "anomalies.yaml", confirmed_only=True
    )
    evaluation = evaluate(splits, scorers, settings, anomalies)
    directory = evaluation_dir(settings, run_id)
    write_report(evaluation, scorers, splits, directory, settings)
    log.info(
        "evaluate.report_written", run_id=run_id, path=str(directory), anomalies=len(anomalies)
    )
    if mlflow_logging:
        mlflow_run = log_to_mlflow(settings, run_id, evaluation, scorers, directory)
        log.info("evaluate.mlflow_logged", run_id=run_id, mlflow_run_id=mlflow_run)
    return directory
