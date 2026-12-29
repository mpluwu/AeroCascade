"""BTS download and carrier filter: text columns, lineage, idempotent reruns."""

import zipfile
from pathlib import Path

import httpx
import pandas as pd
import pytest
from typer.testing import CliRunner

from cascade import cli
from cascade.common.config import Settings, load_settings
from cascade.common.http_client import HttpClient
from cascade.ingest.bts import (
    bts_url,
    filter_zip,
    following_month,
    ingest_month,
    interim_path,
    is_published,
    is_valid_zip,
    latest_month,
    month_report,
    zip_path,
)
from cascade.ingest.manifest import latest_entries

REPO_ROOT = Path(__file__).resolve().parents[2]
CSV_NAME = "On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2026_7.csv"
CSV = (
    "FlightDate,Reporting_Airline,Tail_Number,Flight_Number_Reporting_Airline,Origin,Dest,"
    "CRSDepTime,DepDelay,Cancelled,CancellationCode,Unused,\n"
    "2026-07-01,DL,N1,0100,ATL,JFK,0900,-3.00,0.00,,x,\n"
    "2026-07-01,UA,N2,0123,SFO,ORD,0905,1.00,0.00,,x,\n"
    "2026-07-01,UA,,0124,SFO,ORD,2400,,1.00,A,x,\n"
)


def make_zip(path: Path, body: str = CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(CSV_NAME, body)
        archive.writestr("readme.html", "docs")
    return path


def zip_bytes(tmp_path: Path, body: str = CSV) -> bytes:
    return make_zip(tmp_path / "source.zip", body).read_bytes()


def project(tmp_path: Path) -> Settings:
    config = tmp_path / "configs" / "default.yaml"
    config.parent.mkdir()
    config.write_text(
        (REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    return load_settings(config_file=config)


def client_for(settings: Settings, handler: httpx.MockTransport) -> HttpClient:
    return HttpClient(settings.http, cache_dir=settings.http_cache_path, transport=handler)


def test_url_does_not_zero_pad_the_month() -> None:
    assert bts_url("2026-07").endswith("_1987_present_2026_7.zip")
    assert bts_url("2026-12").endswith("_1987_present_2026_12.zip")


def test_raw_path_follows_the_storage_layout(tmp_path: Path) -> None:
    assert zip_path(tmp_path, "2026-07") == (
        tmp_path
        / "raw"
        / "bts"
        / "2026"
        / "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2026_7.zip"
    )


def test_filter_keeps_scope_carriers_and_everything_as_text(tmp_path: Path) -> None:
    frame = filter_zip(make_zip(tmp_path / "m.zip"), ("UA",))
    assert list(frame["Reporting_Airline"]) == ["UA", "UA"]
    # Text is what keeps the leading zero of a flight number and a departure time.
    assert list(frame["CRSDepTime"]) == ["0905", "2400"]
    assert list(frame["Flight_Number_Reporting_Airline"]) == ["0123", "0124"]


def test_filter_records_lineage_counted_before_the_filter(tmp_path: Path) -> None:
    frame = filter_zip(make_zip(tmp_path / "m.zip"), ("UA",))
    assert list(frame["source_row"]) == [1, 2]
    assert set(frame["source_file"]) == {"m.zip"}
    assert frame.attrs["raw_rows"] == 3


def test_filter_drops_unused_and_unnamed_columns(tmp_path: Path) -> None:
    frame = filter_zip(make_zip(tmp_path / "m.zip"), ("UA",))
    assert "Unused" not in frame.columns
    assert not [column for column in frame.columns if column.startswith("Unnamed")]


def test_empty_fields_are_missing_but_na_text_stays_text(tmp_path: Path) -> None:
    body = CSV.replace(",SFO,ORD,0905,", ",NA,ORD,0905,")
    frame = filter_zip(make_zip(tmp_path / "m.zip", body), ("UA",))
    assert frame.loc[0, "Origin"] == "NA"
    assert pd.isna(frame.loc[1, "Tail_Number"])


def test_zip_validation(tmp_path: Path) -> None:
    good = make_zip(tmp_path / "good.zip")
    assert is_valid_zip(good)
    truncated = tmp_path / "truncated.zip"
    truncated.write_bytes(good.read_bytes()[:30])
    assert not is_valid_zip(truncated)
    no_csv = tmp_path / "no_csv.zip"
    with zipfile.ZipFile(no_csv, "w") as archive:
        archive.writestr("readme.html", "docs")
    assert not is_valid_zip(no_csv)
    assert not is_valid_zip(tmp_path / "absent.zip")


def test_ingest_writes_zip_parquet_and_manifest_then_reruns_without_a_request(
    tmp_path: Path,
) -> None:
    settings = project(tmp_path)
    payload = zip_bytes(tmp_path)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=payload)

    with client_for(settings, httpx.MockTransport(handler)) as client:
        first = ingest_month(settings, client, "2026-07")
        second = ingest_month(settings, client, "2026-07")

    # One GET for the zip and one HEAD for its validators; the rerun sends nothing.
    assert [r.method for r in requests] == ["GET", "HEAD"]
    assert (first.rows, first.from_cache) == (2, False)
    assert (second.rows, second.from_cache) == (2, True)
    assert len(pd.read_parquet(interim_path(settings.data_path, "2026-07"))) == 2
    entries = latest_entries(settings.data_path, "bts")
    assert len(entries) == 1
    entry = next(iter(entries.values()))
    assert entry.rows == 2
    assert entry.http_status == 200
    assert entry.path.startswith("raw/bts/2026/")
    assert not Path(entry.path).is_absolute()


def test_ingest_rebuilds_a_missing_parquet_without_downloading(tmp_path: Path) -> None:
    settings = project(tmp_path)
    payload = zip_bytes(tmp_path)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=payload)

    with client_for(settings, httpx.MockTransport(handler)) as client:
        ingest_month(settings, client, "2026-07")
        interim_path(settings.data_path, "2026-07").unlink()
        ingest_month(settings, client, "2026-07")
    assert [r.method for r in requests] == ["GET", "HEAD"]
    assert interim_path(settings.data_path, "2026-07").is_file()


def test_a_bad_zip_is_retried_and_never_kept(tmp_path: Path) -> None:
    settings = project(tmp_path)
    settings = settings.model_copy(
        update={"http": settings.http.model_copy(update={"max_retries": 0})}
    )
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=b"not a zip"))
    with client_for(settings, transport) as client, pytest.raises(Exception, match="gave up"):
        ingest_month(settings, client, "2026-07")
    assert not zip_path(settings.data_path, "2026-07").exists()


class Server:
    """A fake BTS: serves one body per GET and the given validators on GET and HEAD."""

    def __init__(self, body: bytes, etag: str = '"v1"') -> None:
        self.body = body
        self.etag = etag
        self.methods: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.methods.append(request.method)
        headers = {
            "ETag": self.etag,
            "Last-Modified": "Mon, 21 Sep 2026 17:58:11 GMT",
            "Content-Length": str(len(self.body)),
        }
        if request.method == "HEAD":
            return httpx.Response(200, headers=headers)
        return httpx.Response(200, headers=headers, content=self.body)


def test_first_download_records_validators_and_raw_rows(tmp_path: Path) -> None:
    settings = project(tmp_path)
    server = Server(zip_bytes(tmp_path))
    with client_for(settings, httpx.MockTransport(server)) as client:
        result = ingest_month(settings, client, "2026-07")
    entry = next(iter(latest_entries(settings.data_path, "bts").values()))
    assert (entry.etag, entry.raw_rows, result.raw_rows) == ('"v1"', 3, 3)
    assert entry.last_modified == "Mon, 21 Sep 2026 17:58:11 GMT"


def test_revision_check_of_an_unchanged_month_sends_only_a_head(tmp_path: Path) -> None:
    settings = project(tmp_path)
    server = Server(zip_bytes(tmp_path))
    with client_for(settings, httpx.MockTransport(server)) as client:
        ingest_month(settings, client, "2026-07")
        server.methods.clear()
        result = ingest_month(settings, client, "2026-07", check_revision=True)
    assert server.methods == ["HEAD"]
    assert result.from_cache and not result.revised


def test_a_republished_month_with_new_bytes_is_reingested_and_flagged(tmp_path: Path) -> None:
    settings = project(tmp_path)
    server = Server(zip_bytes(tmp_path))
    with client_for(settings, httpx.MockTransport(server)) as client:
        first = ingest_month(settings, client, "2026-07")
        old_sha = next(iter(latest_entries(settings.data_path, "bts").values())).sha256
        revised_body = CSV + "2026-07-02,UA,N3,0125,SFO,ORD,1000,5.00,0.00,,x,\n"
        server.body, server.etag = zip_bytes(tmp_path, revised_body), '"v2"'
        second = ingest_month(settings, client, "2026-07", check_revision=True)
    assert (first.rows, second.rows) == (2, 3)
    assert second.revised
    entry = next(iter(latest_entries(settings.data_path, "bts").values()))
    assert entry.notes == f"revised; previous sha256 {old_sha}"
    assert entry.etag == '"v2"'
    assert len(pd.read_parquet(interim_path(settings.data_path, "2026-07"))) == 3


def test_new_validators_with_the_same_bytes_are_not_a_revision(tmp_path: Path) -> None:
    settings = project(tmp_path)
    server = Server(zip_bytes(tmp_path))
    with client_for(settings, httpx.MockTransport(server)) as client:
        ingest_month(settings, client, "2026-07")
        server.etag = '"v2"'
        result = ingest_month(settings, client, "2026-07", check_revision=True)
    assert not result.revised
    assert server.methods.count("GET") == 2


def test_month_report_lists_every_month_and_marks_missing_ones(tmp_path: Path) -> None:
    settings = project(tmp_path)
    with client_for(settings, httpx.MockTransport(Server(zip_bytes(tmp_path)))) as client:
        ingest_month(settings, client, "2026-07")
    report = month_report(settings.data_path, ["2026-06", "2026-07"])
    assert report["month"].tolist() == ["2026-06", "2026-07"]
    assert report.loc[0, "notes"] == "missing"
    assert (report.loc[1, "raw_rows"], report.loc[1, "in_scope_rows"]) == (3, 2)


# --- New-month probe (monthly DAG, T5.4) ---------------------------------------------------------


def test_latest_month_reads_the_filtered_files_not_the_config(tmp_path: Path) -> None:
    assert latest_month(tmp_path) is None
    folder = tmp_path / "interim" / "bts_filtered"
    folder.mkdir(parents=True)
    for month in ("2026-08", "2025-12", "2026-07"):
        (folder / f"{month}.parquet").write_bytes(b"")
    assert latest_month(tmp_path) == "2026-08"


@pytest.mark.parametrize(
    ("month", "following"), [("2026-08", "2026-09"), ("2026-12", "2027-01"), ("2023-01", "2023-02")]
)
def test_following_month(month: str, following: str) -> None:
    assert following_month(month) == following


@pytest.mark.parametrize(("status", "published"), [(200, True), (404, False)])
def test_is_published_asks_with_one_head(tmp_path: Path, status: int, published: bool) -> None:
    settings = project(tmp_path)
    seen: list[tuple[str, str]] = []

    def server(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        return httpx.Response(status)

    with client_for(settings, httpx.MockTransport(server)) as client:
        assert is_published(client, "2026-09") is published
    assert seen == [("HEAD", bts_url("2026-09"))]


def test_is_published_does_not_hide_other_refusals(tmp_path: Path) -> None:
    settings = project(tmp_path)
    transport = httpx.MockTransport(lambda _: httpx.Response(403))
    with client_for(settings, transport) as client, pytest.raises(Exception, match="403"):
        is_published(client, "2026-09")


@pytest.mark.parametrize(("published", "exit_code"), [(True, 0), (False, cli.NOT_PUBLISHED_EXIT)])
def test_next_month_prints_the_month_last_or_exits_99(
    monkeypatch: pytest.MonkeyPatch, published: bool, exit_code: int
) -> None:
    asked: list[str] = []

    def probe(_client: HttpClient, month: str) -> bool:
        asked.append(month)
        return published

    # Real logging would point the root handler at the runner's stream, which closes on return and
    # breaks every later test that logs (as in test_cli.py).
    monkeypatch.setattr("cascade.common.logs.configure_logging", lambda *_a, **_k: None)
    monkeypatch.setattr("cascade.ingest.bts.latest_month", lambda _path: "2026-08")
    monkeypatch.setattr("cascade.ingest.bts.is_published", probe)
    result = CliRunner().invoke(cli.app, ["ingest", "next-month"])
    assert result.exit_code == exit_code, result.output
    assert asked == ["2026-09"]
    if published:
        # The monthly DAG reads the last line of output as its XCom.
        assert result.stdout.strip().splitlines()[-1] == "2026-09"
