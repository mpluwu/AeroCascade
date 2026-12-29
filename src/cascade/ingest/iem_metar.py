"""Download IEM ASOS/METAR archives, one request per station and calendar year.

Etiquette (chapter 02 section 2): requests run one after another with a sleep between them, a
station-year on disk is not fetched again while it can still answer the request, and a body that
starts with ``ERROR`` counts as a failure. ``report_type`` is always sent, because the default also
returns five-minute HFMETAR rows, which mostly lack temperature and often wind.

**When a cached file is stale.** A plain "last observation before the requested end" test would
refetch every run, since a month's last report (23:53) is always before the first instant of the
next month. What actually matters is when the file was downloaded: a file fetched after the
requested end already holds everything IEM had for that period. So a station-year is fetched again
only if the manifest has no line for it, or its line is older than the requested end.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from cascade.common.config import Settings
from cascade.common.http_client import HttpClient, RetriesExhaustedError
from cascade.common.logs import get_logger
from cascade.common.timeutils import month_range, next_month_start, utc_now
from cascade.ingest.manifest import ManifestEntry, append_entry, latest_entries

log = get_logger(__name__)

SOURCE = "iem_metar"
IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
_ROUTINE_AND_SPECIAL = (3, 4)
_HEADER_FIELDS = {"station", "valid"}


@dataclass(frozen=True)
class StationYear:
    """One station's archive for one calendar year; ``requested_end`` is what the caller needs."""

    sid: str
    year: int
    requested_end: datetime


def request_params(sid: str, year: int) -> list[tuple[str, str | int]]:
    """Return the documented parameters of one request; the end date is Jan 1 of the next year."""
    return [
        ("station", sid),
        ("data", "all"),
        ("tz", "Etc/UTC"),
        ("format", "onlycomma"),
        ("latlon", "yes"),
        *(("report_type", code) for code in _ROUTINE_AND_SPECIAL),
        ("year1", year),
        ("month1", 1),
        ("day1", 1),
        ("year2", year + 1),
        ("month2", 1),
        ("day2", 1),
    ]


def raw_path(data_path: Path, sid: str, year: int) -> Path:
    """Return a station-year's path (chapter 01 section 5)."""
    return data_path / "raw" / "iem_metar" / sid / f"{year}.csv"


def is_valid_body(path: Path) -> bool:
    """Accept a body whose first real line is a CSV header naming ``station`` and ``valid``.

    IEM reports errors as a 200 whose body starts with ``ERROR``, and an empty body means nothing
    was produced. Both are retried (chapter 02 section 2). A header with no rows is valid: a station
    can have no reports in a year, and retrying would only ask a public service the same question.
    """
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            return {field.strip() for field in stripped.split(",")} >= _HEADER_FIELDS
    return False


def stale_or_missing(path: Path, entry: ManifestEntry | None, requested_end: datetime) -> bool:
    """Decide whether a station-year must be fetched; see the module docstring for why."""
    if not path.is_file() or entry is None:
        return True
    return entry.downloaded_at < requested_end


def station_years(sids: Iterable[str], start: str, end: str) -> list[StationYear]:
    """List the station-years a month range touches, each with the end its data must reach."""
    months = month_range(start, end)
    ends: dict[int, datetime] = {}
    for month in months:
        ends[int(month[:4])] = next_month_start(month)
    return [
        StationYear(sid, year, ends[year]) for sid in sorted(set(sids)) for year in sorted(ends)
    ]


def count_rows(path: Path) -> int:
    """Count data rows, for the manifest: lines other than comments, blanks and the header."""
    with path.open(encoding="utf-8", errors="replace") as handle:
        lines = sum(1 for line in handle if line.strip() and not line.startswith("#"))
    return max(lines - 1, 0)


def ingest_station_years(
    settings: Settings, client: HttpClient, wanted: Sequence[StationYear]
) -> tuple[int, int, list[str]]:
    """Fetch what is stale or missing, in order; return (fetched, cached, failed).

    A station that keeps failing is recorded and skipped, because one bad station must not cost the
    other hundreds. Its features become NaN, and the failure stays visible in the returned list.
    """
    data_path = settings.data_path
    entries = latest_entries(data_path, SOURCE)
    fetched, cached = 0, 0
    failed: list[str] = []
    for item in wanted:
        path = raw_path(data_path, item.sid, item.year)
        relative = str(path.relative_to(data_path))
        if not stale_or_missing(path, entries.get(relative), item.requested_end):
            cached += 1
            continue
        params: list[tuple[str, str | int | float | bool | None]] = list(
            request_params(item.sid, item.year)
        )
        try:
            result = client.download(
                IEM_ASOS_URL, path, params=params, validate_file=is_valid_body, force=True
            )
        except RetriesExhaustedError as error:
            log.error("iem.station_year_failed", sid=item.sid, year=item.year, error=str(error))
            failed.append(f"{item.sid}/{item.year}")
            continue
        rows = count_rows(path)
        if rows == 0:
            log.warning("iem.station_year_empty", sid=item.sid, year=item.year)
        append_entry(
            data_path,
            ManifestEntry(
                source=SOURCE,
                url=IEM_ASOS_URL,
                path=relative,
                bytes=result.size_bytes,
                sha256=result.sha256,
                http_status=200,
                downloaded_at=utc_now(),
                rows=rows,
                notes=f"station={item.sid} year={item.year}",
            ),
        )
        fetched += 1
    return fetched, cached, failed
