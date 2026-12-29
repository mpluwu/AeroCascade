"""IEM METAR download rules: parameters, body checks and when a station-year is fetched again."""

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from cascade.common.config import Settings, load_settings
from cascade.common.http_client import HttpClient
from cascade.ingest.iem_metar import (
    IEM_ASOS_URL,
    StationYear,
    count_rows,
    ingest_station_years,
    is_valid_body,
    raw_path,
    request_params,
    stale_or_missing,
    station_years,
)
from cascade.ingest.manifest import ManifestEntry, latest_entries

REPO_ROOT = Path(__file__).resolve().parents[2]
BODY = (
    "station,valid,tmpf,vsby,skyc1,skyl1,wxcodes,metar\n"
    "SFO,2026-07-15 00:56,70.00,10.00,FEW,20000.00,M,KSFO 150056Z\n"
)


def project(tmp_path: Path, retries: int = 0) -> Settings:
    config = tmp_path / "configs" / "default.yaml"
    config.parent.mkdir()
    config.write_text(
        (REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    return load_settings(config_file=config, http={"max_retries": retries})


def entry(downloaded_at: datetime) -> ManifestEntry:
    return ManifestEntry(
        source="iem_metar",
        url=IEM_ASOS_URL,
        path="raw/iem_metar/SFO/2026.csv",
        bytes=1,
        sha256="x",
        http_status=200,
        downloaded_at=downloaded_at,
    )


def test_params_send_both_report_types_and_the_documented_format() -> None:
    params = request_params("SFO", 2026)
    assert ("report_type", 3) in params
    assert ("report_type", 4) in params
    assert ("format", "onlycomma") in params
    assert ("tz", "Etc/UTC") in params
    assert ("data", "all") in params


def test_params_cover_one_calendar_year_ending_on_jan_1() -> None:
    params = dict(request_params("SFO", 2026))
    assert (params["year1"], params["month1"], params["day1"]) == (2026, 1, 1)
    assert (params["year2"], params["month2"], params["day2"]) == (2027, 1, 1)


def test_raw_path_follows_the_storage_layout(tmp_path: Path) -> None:
    assert raw_path(tmp_path, "SFO", 2026) == tmp_path / "raw" / "iem_metar" / "SFO" / "2026.csv"


@pytest.mark.parametrize(
    ("body", "valid"),
    [
        (BODY, True),
        ("#DEBUG: comment\n" + BODY, True),
        ("station,valid,tmpf\n", True),  # a station with no reports that year is still an answer
        ("ERROR: Malformed station\n", False),
        ("", False),
        ("\n\n", False),
        ("<html>gateway timeout</html>\n", False),
    ],
)
def test_body_check(body: str, valid: bool, tmp_path: Path) -> None:
    path = tmp_path / "body.csv"
    path.write_text(body, encoding="utf-8")
    assert is_valid_body(path) is valid


def test_count_rows_ignores_header_comments_and_blanks(tmp_path: Path) -> None:
    path = tmp_path / "body.csv"
    path.write_text("#c\n" + BODY + "\n", encoding="utf-8")
    assert count_rows(path) == 1


def test_station_years_carry_the_end_their_data_must_reach() -> None:
    wanted = station_years(["SFO", "EWR", "SFO"], "2025-11", "2026-07")
    assert [(item.sid, item.year) for item in wanted] == [
        ("EWR", 2025),
        ("EWR", 2026),
        ("SFO", 2025),
        ("SFO", 2026),
    ]
    assert wanted[0].requested_end == datetime(2026, 1, 1, tzinfo=UTC)
    assert wanted[1].requested_end == datetime(2026, 8, 1, tzinfo=UTC)


def test_a_file_without_a_manifest_line_is_fetched(tmp_path: Path) -> None:
    path = tmp_path / "f.csv"
    path.write_text(BODY, encoding="utf-8")
    assert stale_or_missing(path, None, datetime(2026, 8, 1, tzinfo=UTC))


def test_a_file_downloaded_after_the_requested_end_is_complete(tmp_path: Path) -> None:
    # Its last report is 23:53 on July 31, before Aug 1, yet nothing newer can exist for July.
    path = tmp_path / "f.csv"
    path.write_text(BODY, encoding="utf-8")
    later = entry(datetime(2026, 11, 5, tzinfo=UTC))
    assert not stale_or_missing(path, later, datetime(2026, 8, 1, tzinfo=UTC))


def test_a_file_downloaded_before_the_requested_end_is_stale(tmp_path: Path) -> None:
    path = tmp_path / "f.csv"
    path.write_text(BODY, encoding="utf-8")
    earlier = entry(datetime(2026, 7, 20, tzinfo=UTC))
    assert stale_or_missing(path, earlier, datetime(2026, 8, 1, tzinfo=UTC))


def test_a_missing_file_is_fetched_whatever_the_manifest_says(tmp_path: Path) -> None:
    later = entry(datetime(2026, 11, 5, tzinfo=UTC))
    assert stale_or_missing(tmp_path / "absent.csv", later, datetime(2026, 8, 1, tzinfo=UTC))


def test_ingest_fetches_once_and_records_the_manifest(tmp_path: Path) -> None:
    settings = project(tmp_path)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=BODY.encode())

    wanted = [StationYear("SFO", 2026, datetime(2026, 8, 1, tzinfo=UTC))]
    with HttpClient(
        settings.http, cache_dir=tmp_path / "cache", transport=httpx.MockTransport(handler)
    ) as client:
        assert ingest_station_years(settings, client, wanted) == (1, 0, [])
        assert ingest_station_years(settings, client, wanted) == (0, 1, [])
    assert len(requests) == 1
    assert requests[0].url.params.get_list("report_type") == ["3", "4"]
    line = latest_entries(settings.data_path, "iem_metar")["raw/iem_metar/SFO/2026.csv"]
    assert line.rows == 1


def test_a_failing_station_is_reported_and_the_others_still_run(tmp_path: Path) -> None:
    settings = project(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params["station"] == "BAD":
            return httpx.Response(200, content=b"ERROR: no such station\n")
        return httpx.Response(200, content=BODY.encode())

    end = datetime(2026, 8, 1, tzinfo=UTC)
    wanted = [StationYear("BAD", 2026, end), StationYear("SFO", 2026, end)]
    with HttpClient(
        settings.http,
        cache_dir=tmp_path / "cache",
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    ) as client:
        fetched, cached, failed = ingest_station_years(settings, client, wanted)
    assert (fetched, cached, failed) == (1, 0, ["BAD/2026"])
    assert not raw_path(settings.data_path, "BAD", 2026).exists()
