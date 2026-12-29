"""Validate processed flights and METAR partitions; write quarantine files and results.

Normalization calls these as its last step, so a partition reaches ``data/processed/`` only after
its critical rules passed (chapter 02 sections 3 and 5). ``cascade validate`` runs them again on
what is already processed, read-only, to report.

Quarantine files are named by partition (``data/quarantine/bts/2026-07.parquet``) rather than by run
time: a rerun replaces its own file instead of piling up copies, and the file is a fixed output a
DVC stage can track. A partition with nothing to quarantine still gets a file, with the columns and
no rows: it records that the partition was validated, and DVC refuses an output that is missing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.logs import get_logger
from cascade.common.timeutils import month_range
from cascade.validate.runner import RuleResult, Verdict, run_suite, validate_partition
from cascade.validate.suites import (
    FLIGHTS_SUITE,
    METAR_STATION_MONTH_SUITE,
    METAR_SUITE,
    flight_rules,
    flights_view,
    metar_rules,
    metar_view,
    row_count_bounds,
    station_month_rules,
    station_month_view,
)

log = get_logger(__name__)


def _shift(month: str, offset: int) -> str:
    year, number = (int(part) for part in month.split("-"))
    index = year * 12 + number - 1 + offset
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def previous_month_counts(settings: Settings, month: str) -> list[int]:
    """Row counts of the processed months before ``month`` that exist, oldest first."""
    import pyarrow.parquet as pq

    from cascade.normalize.flights import processed_path

    trailing = settings.validation.row_count_trailing_months
    counts = []
    for earlier in month_range(_shift(month, -trailing), _shift(month, -1)):
        path = processed_path(settings.data_path, earlier)
        if path.is_file():
            counts.append(pq.ParquetFile(path).metadata.num_rows)
    return counts


def validate_flights(settings: Settings, frame: pd.DataFrame, month: str) -> Verdict:
    """Run ``bts_processed`` on one normalized month."""
    limits = settings.validation
    bounds = row_count_bounds(
        previous_month_counts(settings, month),
        limits.row_count_tolerance,
        limits.row_count_trailing_months,
    )
    return validate_partition(
        FLIGHTS_SUITE, month, frame, flight_rules(settings, bounds), flights_view
    )


def validate_metar(settings: Settings, frame: pd.DataFrame, year: int) -> Verdict:
    """Run ``metar_processed`` on one normalized year, including the station-month warnings."""
    verdict = validate_partition(METAR_SUITE, str(year), frame, metar_rules(settings), metar_view)
    per_month = station_month_view(verdict.clean)
    # Months outside the data window are often partial (the year file runs to today), and a
    # half month always has fewer than 500 reports: judging it would only raise false warnings.
    scope = settings.scope
    in_window = (per_month["month"] >= scope.data_start) & (per_month["month"] <= scope.data_end)
    per_month = per_month.loc[in_window].reset_index(drop=True)
    extra = run_suite(
        METAR_STATION_MONTH_SUITE, str(year), per_month, station_month_rules(settings)
    )
    verdict.results.extend(extra.results)
    return verdict


def quarantine_path(data_path: Path, dataset: str, partition: str) -> Path:
    """Return the quarantine file of one partition."""
    return data_path / "quarantine" / dataset / f"{partition}.parquet"


def write_quarantine(data_path: Path, dataset: str, partition: str, rows: pd.DataFrame) -> None:
    """Write the quarantined rows with their reasons; an empty partition gets an empty file."""
    path = quarantine_path(data_path, dataset, partition)
    with atomic_write(path) as temp:
        rows.to_parquet(temp, compression="zstd", index=False)
    if not rows.empty:
        log.warning("validate.quarantined", dataset=dataset, partition=partition, rows=len(rows))


def results_path(reports_path: Path, suite: str, partition: str) -> Path:
    """Return where one partition's rule results are kept for the summary asset."""
    return reports_path / "data" / "validation" / suite / f"{partition}.json"


def write_results(reports_path: Path, results: list[RuleResult]) -> None:
    """Store results per suite and partition, and log every failed warning."""
    by_file: dict[Path, list[RuleResult]] = {}
    for result in results:
        by_file.setdefault(results_path(reports_path, result.suite, result.partition), []).append(
            result
        )
        if not result.success and result.level == "warn":
            log.warning(
                "validate.warning",
                suite=result.suite,
                partition=result.partition,
                rule=result.rule,
                unexpected=result.unexpected_count,
            )
    for path, items in by_file.items():
        with atomic_write(path) as temp:
            temp.write_text(json.dumps([r.as_dict() for r in items], indent=2), encoding="utf-8")


def summary_table(reports_path: Path) -> pd.DataFrame:
    """Gather every stored result into one table, the validation summary asset."""
    rows = []
    for path in sorted((reports_path / "data" / "validation").glob("*/*.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    return pd.DataFrame(rows)
