"""Download BTS On-Time monthly zips and cut them down to the carriers in scope.

Etiquette (chapter 02 section 2): one file at a time, an existing good zip is never fetched again,
and every zip is checked before it replaces anything. All columns are read as text, as chapter 02
section 3 asks, because numbers arrive as ``1.00`` and HHMM fields lose their leading zero when a
parser guesses a numeric type. Typing happens in ``cascade.normalize.flights``, in one place.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.http_client import HttpClient
from cascade.common.logs import get_logger
from cascade.common.timeutils import utc_now
from cascade.ingest.manifest import ManifestEntry, append_entry, latest_entries

log = get_logger(__name__)

SOURCE = "bts"
_URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)
_CSV_CHUNK_ROWS = 200_000

COLUMNS_USED = [
    "Year",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "FlightDate",
    "Reporting_Airline",
    "Tail_Number",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "OriginState",
    "Dest",
    "DestState",
    "CRSDepTime",
    "DepTime",
    "DepDelay",
    "DepDelayMinutes",
    "DepDel15",
    "TaxiOut",
    "WheelsOff",
    "WheelsOn",
    "TaxiIn",
    "CRSArrTime",
    "ArrTime",
    "ArrDelay",
    "ArrDelayMinutes",
    "ArrDel15",
    "Cancelled",
    "CancellationCode",
    "Diverted",
    "CRSElapsedTime",
    "ActualElapsedTime",
    "AirTime",
    "Distance",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
]


@dataclass(frozen=True)
class BtsMonth:
    """Where one month ended up and how many rows survived the carrier filter.

    ``revised`` is true when a re-download found different bytes than the manifest recorded.
    """

    month: str
    zip_path: Path
    interim_path: Path
    rows: int
    from_cache: bool
    raw_rows: int | None = None
    revised: bool = False


def bts_url(month: str) -> str:
    """Return the zip URL; BTS does not zero-pad the month."""
    year, number = month.split("-")
    return _URL.format(year=int(year), month=int(number))


def zip_path(data_path: Path, month: str) -> Path:
    """Return the raw zip's path (chapter 01 section 5)."""
    return data_path / "raw" / "bts" / month[:4] / bts_url(month).rsplit("/", 1)[1]


def interim_path(data_path: Path, month: str) -> Path:
    """Return the filtered month's path (chapter 01 section 5)."""
    return data_path / "interim" / "bts_filtered" / f"{month}.parquet"


def is_valid_zip(path: Path) -> bool:
    """Accept a zip only if it opens, passes its CRCs and holds a CSV."""
    try:
        with zipfile.ZipFile(path) as archive:
            has_csv = any(name.lower().endswith(".csv") for name in archive.namelist())
            return has_csv and archive.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def filter_zip(path: Path, carriers: tuple[str, ...]) -> pd.DataFrame:
    """Read the zip's CSV as text and keep the carriers in scope, with row lineage.

    It reads in chunks and filters each one, because a month holds over 600,000 rows across all
    carriers and only about a tenth of them are in scope. ``source_row`` is the 0-based data row in
    the CSV, counted before the filter, and ``attrs["raw_rows"]`` the CSV's total row count.
    """
    with zipfile.ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.lower().endswith(".csv"))
        with archive.open(member) as handle:
            chunks = pd.read_csv(
                handle,
                dtype=str,
                usecols=lambda column: column in COLUMNS_USED,
                keep_default_na=False,
                na_values=[""],
                chunksize=_CSV_CHUNK_ROWS,
            )
            kept = []
            total = 0
            for chunk in chunks:
                total += len(chunk)
                kept.append(chunk[chunk["Reporting_Airline"].isin(carriers)])
    filtered = pd.concat(kept)
    filtered["source_row"] = filtered.index.astype("int64")
    filtered["source_file"] = path.name
    result = filtered.reset_index(drop=True)
    result.attrs["raw_rows"] = total
    return result


def remote_changed(client: HttpClient, url: str, known: ManifestEntry) -> bool:
    """Ask BTS with a HEAD request whether the file differs from the one the manifest recorded.

    A different ``ETag``, ``Last-Modified`` or size means a republished month. A line written
    before these fields existed has nothing to compare, so it counts as changed: one re-download
    then settles it by checksum.
    """
    headers = client.head(url).headers
    if known.etag is None and known.last_modified is None:
        return True
    size = headers.get("Content-Length")
    return (
        headers.get("ETag") != known.etag
        or headers.get("Last-Modified") != known.last_modified
        or (size is not None and int(size) != known.bytes)
    )


def ingest_month(
    settings: Settings, client: HttpClient, month: str, *, check_revision: bool = False
) -> BtsMonth:
    """Make sure one month's zip and its filtered Parquet exist; safe to run again.

    The Parquet is rebuilt whenever the zip was fetched anew or the file is absent. A manifest line
    is written for a real download, or for an existing zip the manifest has never seen.

    With ``check_revision`` an existing month is checked against BTS (``remote_changed``); if the
    server's file looks different it is downloaded again, and only a different sha256 counts as a
    revision (chapter 02 section 3), which re-ingests the month and is logged as a warning.
    """
    data_path = settings.data_path
    url = bts_url(month)
    raw = zip_path(data_path, month)
    relative = str(raw.relative_to(data_path))
    known = latest_entries(data_path, SOURCE).get(relative)
    force = check_revision and raw.is_file() and known is not None
    force = force and remote_changed(client, url, known)  # type: ignore[arg-type]
    result = client.download(url, raw, validate_file=is_valid_zip, force=force)
    interim = interim_path(data_path, month)
    revised = known is not None and known.sha256 != result.sha256
    if revised:
        log.warning("bts.month_revised", month=month, previous=known.sha256, current=result.sha256)  # type: ignore[union-attr]
    if not result.from_cache or known is None or known.sha256 != result.sha256:
        head = client.head(url).headers if not result.from_cache else {}
        frame = filter_zip(raw, settings.scope.carriers)
        _write_interim(frame, interim)
        append_entry(
            data_path,
            ManifestEntry(
                source=SOURCE,
                url=url,
                path=relative,
                bytes=result.size_bytes,
                sha256=result.sha256,
                http_status=200,
                downloaded_at=utc_now(),
                rows=len(frame),
                notes=f"revised; previous sha256 {known.sha256}" if revised and known else "",
                raw_rows=frame.attrs.get("raw_rows"),
                last_modified=head.get("Last-Modified"),
                etag=head.get("ETag"),
            ),
        )
        rows = len(frame)
    elif not interim.is_file():
        frame = filter_zip(raw, settings.scope.carriers)
        _write_interim(frame, interim)
        rows = len(frame)
    else:
        rows = known.rows if known.rows is not None else len(pd.read_parquet(interim, columns=[]))
    log.info("bts.month_ready", month=month, rows=rows, from_cache=result.from_cache)
    latest = latest_entries(data_path, SOURCE).get(relative)
    return BtsMonth(
        month,
        raw,
        interim,
        rows,
        result.from_cache,
        raw_rows=latest.raw_rows if latest else None,
        revised=revised,
    )


def month_report(data_path: Path, months: list[str]) -> pd.DataFrame:
    """Return one row per month from the manifest: rows before and after the filter, and lineage."""
    entries = latest_entries(data_path, SOURCE)
    rows = []
    for month in months:
        entry = entries.get(str(zip_path(data_path, month).relative_to(data_path)))
        rows.append(
            {
                "month": month,
                "raw_rows": entry.raw_rows if entry else None,
                "in_scope_rows": entry.rows if entry else None,
                "bytes": entry.bytes if entry else None,
                "sha256": entry.sha256 if entry else None,
                "last_modified": entry.last_modified if entry else None,
                "downloaded_at": entry.downloaded_at.isoformat() if entry else None,
                "notes": entry.notes if entry else "missing",
            }
        )
    return pd.DataFrame(rows)


def _write_interim(frame: pd.DataFrame, path: Path) -> None:
    """Write the filtered month in one atomic step."""
    with atomic_write(path) as temp:
        frame.to_parquet(temp, compression="zstd", index=False)


# --- New-month probe (chapter 02 section 3, 07 section 7) ----------------------------------------


def latest_month(data_path: Path) -> str | None:
    """The newest month whose filtered Parquet exists, ``YYYY-MM``; ``None`` before any ingest.

    The files on disk, not ``scope.data_end``, say how far ingestion got, so the monthly DAG moves
    on by itself after a month is in and needs no config edit to look for the next one.
    """
    months = sorted(
        path.stem for path in (data_path / "interim" / "bts_filtered").glob("*.parquet")
    )
    return months[-1] if months else None


def following_month(month: str) -> str:
    """``YYYY-MM`` of the month after ``month``."""
    year, number = (int(part) for part in month.split("-"))
    return f"{year + number // 12}-{number % 12 + 1:02d}"


def is_published(client: HttpClient, month: str) -> bool:
    """Whether BTS serves the month's zip (HEAD 200); a 404 means not published yet."""
    from cascade.common.http_client import HttpStatusError

    try:
        client.head(bts_url(month))
    except HttpStatusError as error:
        if getattr(error, "status_code", None) == 404:
            return False
        raise
    return True
