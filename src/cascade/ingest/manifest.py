"""The download ledger: one JSON line per file a source gave us (chapter 02 section 10).

A file on disk says what we have, but not when we got it or what it looked like then. The manifest
answers both: its checksum detects a BTS month that was republished, and ``downloaded_at`` tells
whether a METAR file of the current year can still hold everything a later request needs.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from cascade.common.timeutils import ensure_utc, parse_utc, to_iso_utc


@dataclass(frozen=True)
class ManifestEntry:
    """One downloaded file. ``path`` is relative to the data directory, so clones can move.

    The first nine fields are the line of chapter 02 section 10. ``raw_rows`` (every carrier, before
    the filter), ``last_modified`` and ``etag`` are additions: the last two let a cheap HEAD request
    notice a republished file. Older lines without them still load.
    """

    source: str
    url: str
    path: str
    bytes: int
    sha256: str
    http_status: int
    downloaded_at: datetime
    rows: int | None = None
    notes: str = ""
    raw_rows: int | None = None
    last_modified: str | None = None
    etag: str | None = None


def manifest_path(data_path: Path, source: str) -> Path:
    """Return where one source's manifest lives."""
    return data_path / "manifests" / f"{source}.jsonl"


def append_entry(data_path: Path, entry: ManifestEntry) -> None:
    """Append one line. ``latest_entries`` skips a line a crash cut short, so that is harmless."""
    path = manifest_path(data_path, entry.source)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {**asdict(entry), "downloaded_at": to_iso_utc(ensure_utc(entry.downloaded_at))}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def latest_entries(data_path: Path, source: str) -> dict[str, ManifestEntry]:
    """Return the newest entry per file path; a line that cannot be read is skipped, not fatal.

    Skipping is safe because a file with no entry is simply fetched again.
    """
    path = manifest_path(data_path, source)
    if not path.is_file():
        return {}
    entries: dict[str, ManifestEntry] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            record["downloaded_at"] = parse_utc(record["downloaded_at"])
            entry = ManifestEntry(**record)
        except (ValueError, TypeError, KeyError):
            continue
        entries[entry.path] = entry
    return entries
