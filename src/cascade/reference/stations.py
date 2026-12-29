"""IEM weather-station list and the airport-to-station mapping (chapter 02 section 4).

A wrong station is worse than none: features would describe the weather somewhere else and nothing
would fail. So a match on a code must also lie within ``reference.station_max_km``. Some US location
ids equal an unrelated IEM station's id, and without the distance check that station would win. A
missing station stays visible instead, as a row in ``unmapped_stations.csv`` and NaN weather.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from cascade.common.http_client import HttpClient

IEM_NETWORK_URL = "https://mesonet.agron.iastate.edu/geojson/network/{network}.geojson"

STATES = [
    "AL",
    "AK",
    "AZ",
    "AR",
    "CA",
    "CO",
    "CT",
    "DE",
    "FL",
    "GA",
    "HI",
    "ID",
    "IL",
    "IN",
    "IA",
    "KS",
    "KY",
    "LA",
    "ME",
    "MD",
    "MA",
    "MI",
    "MN",
    "MS",
    "MO",
    "MT",
    "NE",
    "NV",
    "NH",
    "NJ",
    "NM",
    "NY",
    "NC",
    "ND",
    "OH",
    "OK",
    "OR",
    "PA",
    "RI",
    "SC",
    "SD",
    "TN",
    "TX",
    "UT",
    "VT",
    "VA",
    "WA",
    "WV",
    "WI",
    "WY",
]

_EARTH_RADIUS_KM = 6371.0088

RULE_OVERRIDE = "override"
RULE_CODE = "code"
RULE_NEAREST = "nearest"
RULE_UNMAPPED = "unmapped"


def network_names(territory_networks: Iterable[str]) -> list[str]:
    """Return the IEM networks to read: the 50 state ASOS networks plus the listed territories."""
    return [f"{state}_ASOS" for state in STATES] + list(territory_networks)


def parse_network(payload: Mapping[str, Any], network: str) -> list[dict[str, Any]]:
    """Read one network's GeoJSON; a feature with no id or no location is skipped."""
    rows: list[dict[str, Any]] = []
    for feature in payload.get("features", []):
        properties = feature.get("properties") or {}
        coordinates = (feature.get("geometry") or {}).get("coordinates") or []
        sid = properties.get("sid") or feature.get("id")
        if not sid or len(coordinates) < 2:
            continue
        rows.append(
            {
                "sid": sid,
                "name": properties.get("sname"),
                "network": network,
                "lat": float(coordinates[1]),
                "lon": float(coordinates[0]),
                "archive_begin": properties.get("archive_begin"),
                "archive_end": properties.get("archive_end"),
            }
        )
    return rows


def fetch_stations(client: HttpClient, networks: Iterable[str]) -> pd.DataFrame:
    """Download every network file through the client, which paces and caches the requests."""
    rows: list[dict[str, Any]] = []
    for network in networks:
        response = client.get(IEM_NETWORK_URL.format(network=network), use_cache=True)
        rows.extend(parse_network(response.json(), network))
    frame = pd.DataFrame(
        rows, columns=["sid", "name", "network", "lat", "lon", "archive_begin", "archive_end"]
    )
    return frame.drop_duplicates("sid").sort_values("sid", ignore_index=True)


def usable_stations(stations: pd.DataFrame, data_start: str) -> pd.DataFrame:
    """Drop stations whose archive ended before the data window: they cannot supply weather."""
    end = pd.to_datetime(stations["archive_end"], errors="coerce")
    keep = end.isna() | (end >= pd.Timestamp(f"{data_start}-01"))
    return stations.loc[keep].reset_index(drop=True)


def haversine_km(lat: float, lon: float, lats: Any, lons: Any) -> np.ndarray[Any, Any]:
    """Return great-circle distances in km from one point to arrays of points."""
    lat1, lon1 = np.radians(lat), np.radians(lon)
    lat2, lon2 = np.radians(lats), np.radians(lons)
    term = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    distances: np.ndarray[Any, Any] = 2 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(term))
    return distances


def map_stations(
    airports: pd.DataFrame,
    stations: pd.DataFrame,
    overrides: Mapping[str, str | None],
    max_km: float,
) -> pd.DataFrame:
    """Choose a station per airport: override, then code within range, then nearest, else none.

    Returns one row per airport with ``iem_sid``, ``rule``, ``distance_km`` and the nearest station
    seen, which is what a person needs to review an unmapped airport.
    """
    positions = {sid: index for index, sid in enumerate(stations["sid"])}
    lats = stations["lat"].to_numpy(dtype=float)
    lons = stations["lon"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for airport in airports.itertuples(index=False):
        distances: np.ndarray[Any, Any] | None = None
        if pd.notna(airport.lat) and pd.notna(airport.lon) and len(lats) > 0:
            distances = haversine_km(float(airport.lat), float(airport.lon), lats, lons)
        sid, rule, distance = _choose(airport, positions, stations, distances, overrides, max_km)
        nearest = int(np.argmin(distances)) if distances is not None else None
        rows.append(
            {
                "airport": airport.airport,
                "icao": airport.icao,
                "iem_sid": sid,
                "rule": rule,
                "distance_km": distance,
                "nearest_sid": stations["sid"].iloc[nearest] if nearest is not None else None,
                "nearest_km": float(distances[nearest])  # type: ignore[index]
                if nearest is not None
                else None,
            }
        )
    return pd.DataFrame(rows)


def _choose(
    airport: Any,
    positions: Mapping[str, int],
    stations: pd.DataFrame,
    distances: np.ndarray[Any, Any] | None,
    overrides: Mapping[str, str | None],
    max_km: float,
) -> tuple[str | None, str, float | None]:
    """Apply the rules in order to one airport and return (station, rule, distance)."""
    if airport.airport in overrides:
        sid = overrides[airport.airport]
        if sid is None:
            return None, RULE_UNMAPPED, None
        position = positions.get(sid)
        known = position is not None and distances is not None
        return sid, RULE_OVERRIDE, float(distances[position]) if known else None  # type: ignore[arg-type,index]
    if distances is None:
        return None, RULE_UNMAPPED, None
    for code in (airport.lid, airport.airport, airport.iata, airport.icao):
        position = positions.get(code) if isinstance(code, str) else None
        if position is not None and distances[position] <= max_km:
            return code, RULE_CODE, float(distances[position])
    if len(distances) > 0:
        nearest = int(np.argmin(distances))
        if distances[nearest] <= max_km:
            return stations["sid"].iloc[nearest], RULE_NEAREST, float(distances[nearest])
    return None, RULE_UNMAPPED, None


def flight_coverage(routes: pd.DataFrame, station_map: pd.DataFrame) -> float:
    """Return the share of flights whose origin and destination both have a station.

    ``routes`` holds ``origin``, ``dest`` and ``flights``. Weighting by flights is what matters: a
    tiny unmapped airport barely touches the features, while an unmapped hub would ruin them.
    """
    total = routes["flights"].sum()
    if total == 0:
        return 0.0
    mapped = set(station_map.loc[station_map["iem_sid"].notna(), "airport"])
    both = routes["origin"].isin(mapped) & routes["dest"].isin(mapped)
    return float(routes.loc[both, "flights"].sum() / total)


def unmapped_report(station_map: pd.DataFrame, routes: pd.DataFrame) -> pd.DataFrame:
    """List unmapped airports with their flights, busiest first, for human review (T2.4)."""
    flights = (
        pd.concat(
            [
                routes[["origin", "flights"]].rename(columns={"origin": "airport"}),
                routes[["dest", "flights"]].rename(columns={"dest": "airport"}),
            ]
        )
        .groupby("airport")["flights"]
        .sum()
    )
    report = station_map.loc[station_map["iem_sid"].isna()].copy()
    report["flights"] = report["airport"].map(flights).fillna(0).astype(int)
    columns = ["airport", "icao", "flights", "nearest_sid", "nearest_km"]
    return report.sort_values(["flights", "airport"], ascending=[False, True])[columns]
