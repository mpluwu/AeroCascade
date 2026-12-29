"""Airport reference and station mapping rules (chapter 02 section 4)."""

from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
import yaml

from cascade.common.config import load_settings
from cascade.common.http_client import HttpClient
from cascade.reference.airports import resolve_airports
from cascade.reference.build import build_reference, load_overrides
from cascade.reference.stations import (
    RULE_CODE,
    RULE_NEAREST,
    RULE_OVERRIDE,
    RULE_UNMAPPED,
    STATES,
    fetch_stations,
    flight_coverage,
    haversine_km,
    map_stations,
    network_names,
    parse_network,
    unmapped_report,
    usable_stations,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

IATA = {
    "SFO": {
        "icao": "KSFO",
        "iata": "SFO",
        "lid": "SFO",
        "name": "San Francisco",
        "city": "San Francisco",
        "subd": "California",
        "country": "US",
        "lat": 37.6188,
        "lon": -122.3754,
        "tz": "America/Los_Angeles",
    },
    "SJU": {
        "icao": "TJSJ",
        "iata": "SJU",
        "lid": "SJU",
        "name": "San Juan",
        "city": "San Juan",
        "subd": "Puerto Rico",
        "country": "US",
        "lat": 18.4394,
        "lon": -66.0021,
        "tz": "America/Puerto_Rico",
    },
}
LID = {
    "GSN": {
        "icao": "PGSN",
        "iata": "SPN",
        "lid": "GSN",
        "name": "Saipan",
        "city": "Saipan",
        "subd": "",
        "country": "MP",
        "lat": 15.12,
        "lon": 145.73,
        "tz": "Pacific/Saipan",
    }
}


def airport(code: str, lat: float, lon: float, **codes: str | None) -> dict[str, Any]:
    return {
        "airport": code,
        "iata": codes.get("iata", code),
        "icao": codes.get("icao"),
        "lid": codes.get("lid", code),
        "lat": lat,
        "lon": lon,
    }


def stations(*rows: tuple[str, float, float]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["sid", "lat", "lon"])


def one(airports: list[dict[str, Any]], table: pd.DataFrame, **kwargs: Any) -> dict[str, Any]:
    mapped = map_stations(
        pd.DataFrame(airports), table, kwargs.get("overrides", {}), kwargs.get("max_km", 15.0)
    )
    assert len(mapped) == 1
    row: dict[str, Any] = mapped.iloc[0].to_dict()
    return row


def test_iata_match_wins_over_lid() -> None:
    table = resolve_airports(["SFO"], IATA, {"SFO": {**LID["GSN"], "tz": "Wrong/Zone"}})
    assert table.iloc[0]["tz"] == "America/Los_Angeles"
    assert table.iloc[0]["matched_on"] == "iata"


def test_lid_is_the_fallback_when_iata_does_not_know_the_code() -> None:
    table = resolve_airports(["GSN"], IATA, LID)
    assert table.iloc[0]["matched_on"] == "lid"
    assert table.iloc[0]["tz"] == "Pacific/Saipan"


def test_unknown_code_keeps_a_row_with_no_time_zone() -> None:
    # A code that vanished here would silently drop its flights from every later table.
    row = resolve_airports(["ZZZ"], IATA, LID).iloc[0]
    assert row["matched_on"] == "none"
    assert row["tz"] is None or pd.isna(row["tz"])


def test_airports_are_sorted_and_unique_whatever_the_input_order() -> None:
    first = resolve_airports(["SJU", "SFO", "SJU"], IATA, LID)
    second = resolve_airports(["SFO", "SJU"], IATA, LID)
    assert list(first["airport"]) == ["SFO", "SJU"]
    pd.testing.assert_frame_equal(first, second)


def test_networks_are_all_states_plus_territories() -> None:
    names = network_names(["PR_ASOS", "VI_ASOS"])
    assert len(STATES) == 50
    assert len(set(names)) == 52
    assert {"CA_ASOS", "AK_ASOS", "HI_ASOS", "PR_ASOS", "VI_ASOS"} <= set(names)


def test_parse_network_reads_id_and_geojson_order_of_coordinates() -> None:
    payload = {
        "features": [
            {
                "id": "X",
                "properties": {"sid": "SFO", "sname": "San Francisco", "archive_end": None},
                "geometry": {"coordinates": [-122.3, 37.6]},
            },
            {"properties": {"sid": "NOLOC"}, "geometry": {"coordinates": []}},
            {"properties": {}, "geometry": {"coordinates": [1.0, 2.0]}},
        ]
    }
    rows = parse_network(payload, "CA_ASOS")
    assert [row["sid"] for row in rows] == ["SFO"]
    assert rows[0]["lat"] == 37.6
    assert rows[0]["lon"] == -122.3
    assert rows[0]["network"] == "CA_ASOS"


def test_fetch_stations_identifies_itself_and_paces_requests(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        network = request.url.path.rsplit("/", 1)[1].split(".")[0]
        sid = "AAA" if network == "XX_ASOS" else "BBB"
        return httpx.Response(
            200,
            json={
                "features": [
                    {"properties": {"sid": sid}, "geometry": {"coordinates": [1.0, 2.0]}},
                    {"properties": {"sid": "AAA"}, "geometry": {"coordinates": [1.0, 2.0]}},
                ]
            },
        )

    sleeps: list[float] = []
    settings = load_settings()
    with HttpClient(
        settings.http,
        cache_dir=tmp_path,
        min_interval_s=1.5,
        sleep=sleeps.append,
        clock=lambda: 0.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        table = fetch_stations(client, ["XX_ASOS", "YY_ASOS"])
    assert list(table["sid"]) == ["AAA", "BBB"]
    assert sleeps == [1.5]
    assert all(r.headers["User-Agent"] == settings.http.user_agent for r in seen)


def test_closed_stations_are_not_candidates() -> None:
    table = pd.DataFrame(
        {
            "sid": ["OLD", "OPEN", "LATE"],
            "archive_end": ["2010-01-01", None, "2024-06-01"],
        }
    )
    assert list(usable_stations(table, "2023-01")["sid"]) == ["OPEN", "LATE"]


def test_haversine_matches_a_known_distance() -> None:
    # One degree of latitude is about 111.2 km.
    assert haversine_km(0.0, 0.0, [1.0], [0.0])[0] == pytest.approx(111.19, abs=0.1)


def test_rule_matching_on_lid() -> None:
    row = one([airport("SFO", 37.6, -122.3, icao="KSFO")], stations(("SFO", 37.61, -122.31)))
    assert row["iem_sid"] == "SFO"
    assert row["rule"] == RULE_CODE


def test_rule_matching_on_icao_for_territories() -> None:
    # The AK, HI, PR, VI and GU networks use ICAO ids, so LID and IATA find nothing.
    row = one([airport("SJU", 18.4, -66.0, icao="TJSJ")], stations(("TJSJ", 18.41, -66.01)))
    assert row["iem_sid"] == "TJSJ"
    assert row["rule"] == RULE_CODE


def test_a_code_match_too_far_away_is_not_the_same_airport() -> None:
    # Station "ABC" elsewhere must lose to the station actually at this airport.
    row = one(
        [airport("ABC", 40.0, -100.0)],
        stations(("ABC", 30.0, -90.0), ("NEAR", 40.01, -100.01)),
    )
    assert row["iem_sid"] == "NEAR"
    assert row["rule"] == RULE_NEAREST


def test_rule_nearest_within_limit_and_unmapped_beyond_it() -> None:
    near = one([airport("XXX", 40.0, -100.0)], stations(("N1", 40.1, -100.0), ("N2", 40.5, -100.0)))
    assert (near["iem_sid"], near["rule"]) == ("N1", RULE_NEAREST)
    assert near["distance_km"] == pytest.approx(11.12, abs=0.1)

    far = one([airport("XXX", 40.0, -100.0)], stations(("N1", 41.0, -100.0)))
    assert far["iem_sid"] is None
    assert far["rule"] == RULE_UNMAPPED
    assert far["nearest_sid"] == "N1"  # what a person reviewing the list needs


def test_override_wins_even_for_a_station_in_no_network_file() -> None:
    row = one(
        [airport("SPN", 15.1, 145.7, icao="PGSN")],
        stations(("PGWT", 15.0, 145.6)),
        overrides={"SPN": "PGSN"},
    )
    assert (row["iem_sid"], row["rule"]) == ("PGSN", RULE_OVERRIDE)


def test_null_override_forces_unmapped() -> None:
    row = one(
        [airport("SFO", 37.6, -122.3)], stations(("SFO", 37.6, -122.3)), overrides={"SFO": None}
    )
    assert row["iem_sid"] is None
    assert row["rule"] == RULE_UNMAPPED


def test_an_airport_with_no_location_is_unmapped_not_a_crash() -> None:
    row = one([airport("ZZZ", float("nan"), float("nan"))], stations(("ZZZ", 1.0, 1.0)))
    assert row["iem_sid"] is None


ROUTES = pd.DataFrame(
    {"origin": ["AAA", "AAA", "BBB"], "dest": ["BBB", "CCC", "AAA"], "flights": [70, 20, 10]}
)
STATION_MAP = pd.DataFrame(
    {
        "airport": ["AAA", "BBB", "CCC"],
        "icao": [None, None, None],
        "iem_sid": ["A", "B", None],
        "nearest_sid": ["A", "B", "Z"],
        "nearest_km": [0.0, 0.0, 40.0],
    }
)


def test_coverage_is_weighted_by_flights_and_needs_both_ends() -> None:
    assert flight_coverage(ROUTES, STATION_MAP) == pytest.approx(0.80)


def test_coverage_with_no_flights_is_zero_not_an_error() -> None:
    assert flight_coverage(ROUTES.iloc[0:0], STATION_MAP) == 0.0


def test_unmapped_report_counts_flights_at_either_end() -> None:
    report = unmapped_report(STATION_MAP, ROUTES)
    assert list(report["airport"]) == ["CCC"]
    assert report.iloc[0]["flights"] == 20
    assert report.iloc[0]["nearest_sid"] == "Z"


def test_overrides_file_in_the_repo_is_well_formed() -> None:
    overrides = load_overrides(REPO_ROOT / "configs" / "station_overrides.yaml")
    assert overrides["SPN"] == "PGSN"


def test_missing_overrides_file_means_none(tmp_path: Path) -> None:
    assert load_overrides(tmp_path / "absent.yaml") == {}


def _project(tmp_path: Path) -> Path:
    """Copy the config into a scratch project, so no test can touch the real data directory."""
    (tmp_path / "configs").mkdir()
    text = (REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
    (tmp_path / "configs" / "default.yaml").write_text(text, encoding="utf-8")
    (tmp_path / "configs" / "station_overrides.yaml").write_text(
        yaml.safe_dump({"overrides": {"CCC": None}}), encoding="utf-8"
    )
    return tmp_path


def test_build_reference_needs_the_filtered_flights_and_says_so(tmp_path: Path) -> None:
    settings = load_settings(config_file=_project(tmp_path) / "configs" / "default.yaml")
    with pytest.raises(FileNotFoundError, match="cascade ingest bts"):
        build_reference(settings)


def test_build_reference_writes_every_table_and_reports_coverage(tmp_path: Path) -> None:
    settings = load_settings(config_file=_project(tmp_path) / "configs" / "default.yaml")
    interim = settings.data_path / "interim" / "bts_filtered"
    interim.mkdir(parents=True)
    pd.DataFrame({"Origin": ["SFO", "SFO"], "Dest": ["SJU", "CCC"]}).to_parquet(
        interim / "2026-07.parquet"
    )
    reference = settings.data_path / "reference"
    reference.mkdir(parents=True)
    pd.DataFrame(
        {
            "sid": ["SFO", "TJSJ"],
            "name": ["a", "b"],
            "network": ["CA_ASOS", "PR_ASOS"],
            "lat": [37.6188, 18.4394],
            "lon": [-122.3754, -66.0021],
            "archive_begin": [None, None],
            "archive_end": [None, None],
        }
    ).to_parquet(reference / "iem_stations.parquet")

    summary = build_reference(settings)

    assert summary.airports == 3
    assert summary.mapped == 2
    assert summary.unmapped == ("CCC",)
    assert summary.flight_coverage == pytest.approx(0.5)
    assert (reference / "airports.parquet").is_file()
    assert (reference / "station_map.parquet").is_file()
    assert pd.read_csv(reference / "unmapped_stations.csv")["airport"].tolist() == ["CCC"]
