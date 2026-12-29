"""The download ledger (chapter 02 section 10)."""

import json
from datetime import UTC, datetime
from pathlib import Path

from cascade.ingest.manifest import ManifestEntry, append_entry, latest_entries, manifest_path


def entry(path: str = "raw/a.csv", sha: str = "abc", hour: int = 1) -> ManifestEntry:
    return ManifestEntry(
        source="bts",
        url="https://example.test/a",
        path=path,
        bytes=10,
        sha256=sha,
        http_status=200,
        downloaded_at=datetime(2026, 11, 5, hour, tzinfo=UTC),
        rows=5,
    )


def test_a_line_has_every_field_the_spec_lists(tmp_path: Path) -> None:
    append_entry(tmp_path, entry())
    record = json.loads(manifest_path(tmp_path, "bts").read_text(encoding="utf-8"))
    assert set(record) == {
        "source",
        "url",
        "path",
        "bytes",
        "sha256",
        "http_status",
        "downloaded_at",
        "rows",
        "notes",
        # Additions beyond chapter 02 section 10, so a HEAD request can spot a republished file.
        "raw_rows",
        "last_modified",
        "etag",
    }
    assert record["downloaded_at"] == "2026-11-05T01:00:00.000000Z"


def test_latest_entry_per_path_wins(tmp_path: Path) -> None:
    append_entry(tmp_path, entry(sha="old", hour=1))
    append_entry(tmp_path, entry(sha="new", hour=2))
    append_entry(tmp_path, entry(path="raw/b.csv", sha="other"))
    latest = latest_entries(tmp_path, "bts")
    assert latest["raw/a.csv"].sha256 == "new"
    assert latest["raw/a.csv"].downloaded_at == datetime(2026, 11, 5, 2, tzinfo=UTC)
    assert latest["raw/b.csv"].sha256 == "other"


def test_no_manifest_means_no_entries(tmp_path: Path) -> None:
    assert latest_entries(tmp_path, "bts") == {}


def test_a_damaged_line_is_skipped(tmp_path: Path) -> None:
    append_entry(tmp_path, entry())
    with manifest_path(tmp_path, "bts").open("a", encoding="utf-8") as handle:
        handle.write('{"source": "bts", "path":\n')
    assert set(latest_entries(tmp_path, "bts")) == {"raw/a.csv"}
