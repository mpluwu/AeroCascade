"""``cascade ref airports``: write the reference tables and report how much of the data they cover.

It needs the airport codes of the in-scope flights, so it runs after ``cascade ingest bts``. This
differs from the stage order listed in chapter 08 section 9, because the reference is built only for
airports the carrier really flies.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.http_client import HttpClient
from cascade.common.logs import get_logger
from cascade.reference.airports import load_airports_tables, resolve_airports
from cascade.reference.stations import (
    fetch_stations,
    flight_coverage,
    map_stations,
    network_names,
    unmapped_report,
    usable_stations,
)

log = get_logger(__name__)

STATION_OVERRIDES_FILE = "station_overrides.yaml"


@dataclass(frozen=True)
class ReferenceSummary:
    """What a build produced; the CLI prints it and a person reads it."""

    airports: int
    mapped: int
    unmapped: tuple[str, ...]
    without_timezone: tuple[str, ...]
    rules: dict[str, int]
    flight_coverage: float


def load_overrides(path: Path) -> dict[str, str | None]:
    """Read the manual station choices; a missing file means none."""
    if not path.is_file():
        return {}
    loaded: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    overrides: dict[str, str | None] = loaded.get("overrides") or {}
    return overrides


def read_routes(data_path: Path) -> pd.DataFrame:
    """Count flights per origin and destination over every filtered BTS month on disk."""
    files = sorted((data_path / "interim" / "bts_filtered").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"no filtered BTS months in {data_path / 'interim' / 'bts_filtered'}: "
            "run `cascade ingest bts` first"
        )
    frames = [pd.read_parquet(file, columns=["Origin", "Dest"]) for file in files]
    routes = pd.concat(frames, ignore_index=True).rename(
        columns={"Origin": "origin", "Dest": "dest"}
    )
    grouped = routes.groupby(["origin", "dest"], as_index=False).size()
    return grouped.rename(columns={"size": "flights"})


def build_reference(
    settings: Settings, *, refresh_stations: bool = False, client: HttpClient | None = None
) -> ReferenceSummary:
    """Write ``airports``, ``iem_stations`` and ``station_map`` plus the unmapped list."""
    data_path = settings.data_path
    reference = data_path / "reference"
    routes = read_routes(data_path)
    codes = set(routes["origin"]) | set(routes["dest"])
    airports = resolve_airports(codes, *load_airports_tables())
    stations = _stations(settings, reference, refresh_stations, client)
    overrides = load_overrides(settings.project_root / "configs" / STATION_OVERRIDES_FILE)
    station_map = map_stations(
        airports,
        usable_stations(stations, settings.scope.data_start),
        overrides,
        settings.reference.station_max_km,
    )
    unmapped = unmapped_report(station_map, routes)

    _write_parquet(airports, reference / "airports.parquet")
    _write_parquet(station_map, reference / "station_map.parquet")
    with atomic_write(reference / "unmapped_stations.csv") as temp:
        unmapped.to_csv(temp, index=False)

    coverage = flight_coverage(routes, station_map)
    if coverage < settings.reference.min_flight_coverage:
        log.warning(
            "reference.coverage_below_target",
            coverage=coverage,
            target=settings.reference.min_flight_coverage,
        )
    return ReferenceSummary(
        airports=len(airports),
        mapped=int(station_map["iem_sid"].notna().sum()),
        unmapped=tuple(unmapped["airport"]),
        without_timezone=tuple(airports.loc[airports["tz"].isna(), "airport"]),
        rules={str(k): int(v) for k, v in station_map["rule"].value_counts().items()},
        flight_coverage=coverage,
    )


def _stations(
    settings: Settings, reference: Path, refresh: bool, client: HttpClient | None
) -> pd.DataFrame:
    """Read the cached station list, downloading it first when absent or asked to."""
    path = reference / "iem_stations.parquet"
    if path.is_file() and not refresh:
        return pd.read_parquet(path)
    networks = network_names(settings.reference.territory_networks)
    if client is not None:
        stations = fetch_stations(client, networks)
    else:
        with HttpClient(
            settings.http,
            cache_dir=settings.http_cache_path,
            min_interval_s=settings.http.iem_sleep_s,
        ) as owned:
            stations = fetch_stations(owned, networks)
    _write_parquet(stations, path)
    return stations


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write one reference table in the project's Parquet format, in one atomic step."""
    with atomic_write(path) as temp:
        frame.to_parquet(temp, compression="zstd", index=False)
