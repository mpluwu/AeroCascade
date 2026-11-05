"""BTS download and carrier filter: text columns, lineage, idempotent reruns."""

import zipfile
from pathlib import Path

import httpx
import pandas as pd
import pytest

from cascade.common.config import Settings, load_settings
from cascade.common.http_client import HttpClient
from cascade.ingest.bts import (
    bts_url,
    filter_zip,
    ingest_month,
    interim_path,
    is_valid_zip,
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

    assert len(requests) == 1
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
    assert len(requests) == 1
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
