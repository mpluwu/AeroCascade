"""Turn filtered BTS rows into processed flights: UTC times and OOOI (chapter 03 section 2).

Every actual time is a minute offset from the scheduled departure in UTC, rather than a parse of
``DepTime`` or ``ArrTime``. Those local clock times roll over midnight and change time zone between
origin and destination, so they cannot place a red-eye correctly without guessing. The offsets carry
no such ambiguity, and ``ArrDelay`` gives an independent check of it (``time_inconsistent``).

The checks come first in the sense that every row removed is counted. A row that vanishes silently
would look like a flight that never happened, so ``NormalizeReport`` accounts for each one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.ids import flight_id
from cascade.common.logs import get_logger
from cascade.ingest.bts import interim_path

log = get_logger(__name__)

_NUMERIC_COLUMNS = {
    "CRSElapsedTime": "sched_block_min",
    "Distance": "distance_mi",
    "DepDelay": "dep_delay_min",
    "DepDelayMinutes": "dep_delay_minutes",
    "ArrDelay": "arr_delay_min",
    "CarrierDelay": "cause_carrier_min",
    "WeatherDelay": "cause_weather_min",
    "NASDelay": "cause_nas_min",
    "SecurityDelay": "cause_security_min",
    "LateAircraftDelay": "cause_late_aircraft_min",
}

PROCESSED_COLUMNS = [
    "flight_id",
    "flight_date_local",
    "carrier",
    "flight_number",
    "tail_number",
    "origin",
    "dest",
    "origin_tz",
    "dest_tz",
    "sched_dep_utc",
    "sched_arr_utc",
    "sched_block_min",
    "distance_mi",
    "act_out_utc",
    "act_off_utc",
    "act_on_utc",
    "act_in_utc",
    "dep_delay_min",
    "dep_delay_minutes",
    "del15",
    "arr_delay_min",
    "cancelled",
    "cancellation_code",
    "diverted",
    "cause_carrier_min",
    "cause_weather_min",
    "cause_nas_min",
    "cause_security_min",
    "cause_late_aircraft_min",
    "time_inconsistent",
    "source_file",
    "source_row",
]


@dataclass(frozen=True)
class NormalizeReport:
    """Where every input row went, and how well the OOOI offsets agree with ``ArrDelay``."""

    rows_in: int
    rows_out: int
    dropped_excluded_airport: int
    dropped_unknown_airport: int
    dropped_bad_schedule: int
    dropped_ambiguous_local_time: int
    dropped_duplicate_flight_id: int
    tail_conflicts_cleared: int
    cancelled: int
    diverted: int
    missing_tail: int
    arrived_checked: int
    time_inconsistent: int
    time_consistency: float
    quarantined: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-ready copy for the report file and the log line."""
        return asdict(self)


def _hhmm_parts(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return canonical 4-digit HHMM text and minutes since local midnight.

    Decimals are stripped and short values zero-padded, as BTS may write ``905`` or ``905.00``.
    ``2400`` stays valid and gives 1440 minutes, which lands on 00:00 of the next day when added to
    the date. Anything out of range becomes missing, so the row is counted as a bad schedule.
    """
    text = values.astype("string").str.split(".").str[0].str.strip().str.zfill(4)
    valid = text.str.fullmatch(r"[0-9]{4}", na=False).astype(bool)
    hours = pd.to_numeric(text.str[:2].where(valid), errors="coerce")
    minutes = pd.to_numeric(text.str[2:].where(valid), errors="coerce")
    in_range = ((hours < 24) & (minutes < 60)) | ((hours == 24) & (minutes == 0))
    total = (hours * 60 + minutes).where(in_range)
    return text, total


def _localize_to_utc(local: pd.Series, zones: pd.Series) -> pd.Series:
    """Attach each row's IANA zone and convert to UTC, per chapter 03 section 2 step 2.

    A local time skipped by spring-forward moves forward, which is what an airline clock would show.
    A time repeated in the fall-back hour is ambiguous and becomes NaT: one guess in two would put a
    flight an hour off, so those rows are dropped and counted instead.
    """
    result = pd.Series(pd.NaT, index=local.index, dtype="datetime64[ns, UTC]")
    for zone, group in local.groupby(zones, sort=True):
        localized = group.dt.tz_localize(str(zone), nonexistent="shift_forward", ambiguous="NaT")
        result.loc[group.index] = localized.dt.tz_convert("UTC")
    return result


def _minutes(values: pd.Series) -> pd.Series:
    """Turn minutes into a timedelta column; a missing number stays missing."""
    return pd.to_timedelta(values, unit="min")


def _flag(values: pd.Series) -> pd.Series:
    """Read a BTS ``0.00``/``1.00`` flag column; a missing flag reads as false."""
    return pd.to_numeric(values, errors="coerce").fillna(0).astype(float) >= 1


def normalize_flights(
    raw: pd.DataFrame, airports: pd.DataFrame, settings: Settings
) -> tuple[pd.DataFrame, NormalizeReport]:
    """Build the processed flights table from filtered BTS text columns.

    ``airports`` needs ``airport`` and ``tz``. Pure: no file is read or written here, so every rule
    is testable with a single hand-made row.
    """
    rows_in = len(raw)
    frame = raw.copy()

    excluded = frame["Origin"].isin(settings.scope.exclude_airports) | frame["Dest"].isin(
        settings.scope.exclude_airports
    )
    dropped_excluded = int(excluded.sum())
    frame = frame.loc[~excluded]

    zones = airports.dropna(subset=["tz"]).set_index("airport")["tz"]
    frame = frame.assign(origin_tz=frame["Origin"].map(zones), dest_tz=frame["Dest"].map(zones))
    known = frame["origin_tz"].notna() & frame["dest_tz"].notna()
    dropped_unknown = int((~known).sum())
    if dropped_unknown:
        seen = set(frame.loc[~known, "Origin"]) | set(frame.loc[~known, "Dest"])
        missing = sorted(seen - set(zones.index))
        log.warning("normalize.flights.unknown_airports", rows=dropped_unknown, airports=missing)
    frame = frame.loc[known]

    hhmm, local_minutes = _hhmm_parts(frame["CRSDepTime"])
    flight_date = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d", errors="coerce")
    local = flight_date + _minutes(local_minutes)
    elapsed = pd.to_numeric(frame["CRSElapsedTime"], errors="coerce")
    numbers = frame["Flight_Number_Reporting_Airline"].astype("string")
    numeric_text = numbers.str.fullmatch(r"[0-9]+(\.0*)?", na=False).astype(bool)
    usable = local.notna() & elapsed.notna() & numeric_text
    dropped_bad = int((~usable).sum())
    frame, hhmm, local = frame.loc[usable], hhmm.loc[usable], local.loc[usable]

    sched_dep = _localize_to_utc(local, frame["origin_tz"])
    resolved = sched_dep.notna()
    dropped_ambiguous = int((~resolved).sum())
    frame, hhmm, sched_dep = frame.loc[resolved], hhmm.loc[resolved], sched_dep.loc[resolved]

    out = _build_columns(frame, hhmm, sched_dep)
    out = _apply_oooi(out, frame, settings.validation.time_consistency_tolerance_min)

    duplicate = out["flight_id"].duplicated(keep="first")
    dropped_duplicate = int(duplicate.sum())
    if dropped_duplicate:
        log.warning("normalize.flights.duplicate_ids", rows=dropped_duplicate)
    out = out.loc[~duplicate]

    # One aircraft cannot leave on two legs at the same instant, so when BTS gives one tail two
    # legs with the same scheduled departure, at least one tail is wrong and nothing says which.
    # Both lose the tail: a missing tail means "no chain", which is better than a false chain, and
    # their events would otherwise share an id (event_id hashes type, tail and time).
    conflict = out["tail_number"].notna() & out.duplicated(
        ["tail_number", "sched_dep_utc"], keep=False
    )
    tail_conflicts = int(conflict.sum())
    if tail_conflicts:
        log.warning("normalize.flights.tail_conflicts_cleared", rows=tail_conflicts)
    out["tail_number"] = out["tail_number"].where(~conflict, other=None)
    out = out.sort_values(["sched_dep_utc", "flight_id"], ignore_index=True, kind="mergesort")
    out = out[PROCESSED_COLUMNS]

    arrived = out["act_in_utc"].notna() & out["arr_delay_min"].notna()
    checked = int(arrived.sum())
    inconsistent = int(out["time_inconsistent"].sum())
    report = NormalizeReport(
        rows_in=rows_in,
        rows_out=len(out),
        dropped_excluded_airport=dropped_excluded,
        dropped_unknown_airport=dropped_unknown,
        dropped_bad_schedule=dropped_bad,
        dropped_ambiguous_local_time=dropped_ambiguous,
        dropped_duplicate_flight_id=dropped_duplicate,
        tail_conflicts_cleared=tail_conflicts,
        cancelled=int(out["cancelled"].sum()),
        diverted=int(out["diverted"].sum()),
        missing_tail=int(out["tail_number"].isna().sum()),
        arrived_checked=checked,
        time_inconsistent=inconsistent,
        time_consistency=1.0 - inconsistent / checked if checked else 1.0,
    )
    return out, report


def _build_columns(frame: pd.DataFrame, hhmm: pd.Series, sched_dep: pd.Series) -> pd.DataFrame:
    """Rename and type everything except the OOOI times, which need the flags first."""
    numbers = frame["Flight_Number_Reporting_Airline"].astype("string").str.split(".").str[0]
    out = pd.DataFrame(index=frame.index)
    out["flight_id"] = [
        flight_id(day, carrier, number, origin, dest, departure)
        for day, carrier, number, origin, dest, departure in zip(
            frame["FlightDate"],
            frame["Reporting_Airline"],
            numbers,
            frame["Origin"],
            frame["Dest"],
            hhmm,
            strict=True,
        )
    ]
    out["flight_date_local"] = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d").dt.date
    out["carrier"] = frame["Reporting_Airline"]
    out["flight_number"] = numbers.astype("Int64").astype("string")
    out["tail_number"] = frame["Tail_Number"]
    out["origin"] = frame["Origin"]
    out["dest"] = frame["Dest"]
    out["origin_tz"] = frame["origin_tz"]
    out["dest_tz"] = frame["dest_tz"]
    out["sched_dep_utc"] = sched_dep
    for source, target in _NUMERIC_COLUMNS.items():
        out[target] = pd.to_numeric(frame[source], errors="coerce").astype("float64")
    out["sched_arr_utc"] = out["sched_dep_utc"] + _minutes(out["sched_block_min"])
    # BTS leaves DepDel15 empty on cancelled flights, so the column is nullable, not a plain bool.
    del15 = pd.to_numeric(frame["DepDel15"], errors="coerce")
    out["del15"] = (del15 >= 1).astype("boolean").where(del15.notna(), other=pd.NA)
    out["cancelled"] = _flag(frame["Cancelled"])
    out["cancellation_code"] = frame["CancellationCode"]
    out["diverted"] = _flag(frame["Diverted"])
    out["source_file"] = frame["source_file"]
    out["source_row"] = pd.to_numeric(frame["source_row"]).astype("int64")
    return out


def _apply_oooi(out: pd.DataFrame, frame: pd.DataFrame, tolerance_min: float) -> pd.DataFrame:
    """Add the four actual times from minute offsets; flag rows that disagree with ``ArrDelay``."""
    taxi_out = _minutes(pd.to_numeric(frame["TaxiOut"], errors="coerce"))
    air_time = _minutes(pd.to_numeric(frame["AirTime"], errors="coerce"))
    taxi_in = _minutes(pd.to_numeric(frame["TaxiIn"], errors="coerce"))
    flown = ~out["cancelled"]
    landed_here = flown & ~out["diverted"]
    out["act_out_utc"] = (out["sched_dep_utc"] + _minutes(out["dep_delay_min"])).where(flown)
    out["act_off_utc"] = (out["act_out_utc"] + taxi_out).where(flown)
    out["act_on_utc"] = (out["act_off_utc"] + air_time).where(landed_here)
    out["act_in_utc"] = (out["act_on_utc"] + taxi_in).where(landed_here)
    expected_in = out["sched_arr_utc"] + _minutes(out["arr_delay_min"])
    gap = (out["act_in_utc"] - expected_in).abs()
    # A comparison with a missing time is false, so a row that cannot be checked is not flagged.
    out["time_inconsistent"] = gap > pd.Timedelta(minutes=tolerance_min)
    return out


def processed_path(data_path: Path, month: str) -> Path:
    """Return one month's processed path (chapter 01 section 5)."""
    year, number = month.split("-")
    partition = data_path / "processed" / "flights" / f"year={year}" / f"month={number}"
    return partition / "part-0.parquet"


def normalize_month(settings: Settings, month: str) -> NormalizeReport:
    """Normalize and validate one filtered month, then write it; safe to run again.

    ``bts_processed`` is the last gate: quarantined rows go to ``data/quarantine/bts/``, and a
    failed critical rule raises ``CriticalValidationError`` before anything is written, so a
    broken month can never reach the event log.
    """
    from cascade.validate.datasets import validate_flights, write_quarantine, write_results
    from cascade.validate.runner import raise_if_critical
    from cascade.validate.suites import FLIGHTS_SUITE

    data_path = settings.data_path
    raw = pd.read_parquet(interim_path(data_path, month))
    airports = pd.read_parquet(data_path / "reference" / "airports.parquet")
    frame, report = normalize_flights(raw, airports, settings)
    verdict = validate_flights(settings, frame, month)
    write_results(settings.reports_path, verdict.results)
    raise_if_critical(verdict, FLIGHTS_SUITE, month)
    write_quarantine(data_path, "bts", month, verdict.quarantined)
    report = replace(report, rows_out=len(verdict.clean), quarantined=len(verdict.quarantined))
    with atomic_write(processed_path(data_path, month)) as temp:
        verdict.clean.to_parquet(temp, compression="zstd", index=False)
    log.info("normalize.flights.month_ready", month=month, **report.as_dict())
    if report.time_consistency < settings.validation.min_time_consistency:
        log.warning(
            "normalize.flights.low_time_consistency",
            month=month,
            consistency=report.time_consistency,
            target=settings.validation.min_time_consistency,
        )
    return report
