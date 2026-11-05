"""Airport reference: BTS airport codes resolved to a time zone and a location.

Every UTC timestamp in the project starts from an airport's IANA time zone (chapter 03 section 2),
so an airport without one cannot be used at all. BTS writes IATA codes, with some FAA location ids
among them, hence the two lookups in chapter 02 section 4.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

AIRPORT_COLUMNS = [
    "airport",
    "iata",
    "icao",
    "lid",
    "name",
    "city",
    "subd",
    "country",
    "lat",
    "lon",
]


def resolve_airports(
    codes: Iterable[str],
    iata_table: Mapping[str, Mapping[str, Any]],
    lid_table: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    """Build one row per code, matching IATA first and then LID.

    An unknown code still gets a row, with ``matched_on="none"`` and no time zone, because a code
    that silently vanished here would drop its flights from every later table with no explanation.
    Rows are sorted by code so the output does not depend on the input's order.
    """
    rows: list[dict[str, Any]] = []
    for code in sorted(set(codes)):
        if code in iata_table:
            match, matched_on = iata_table[code], "iata"
        elif code in lid_table:
            match, matched_on = lid_table[code], "lid"
        else:
            match, matched_on = {}, "none"
        row = {column: match.get(column) for column in AIRPORT_COLUMNS[1:]}
        rows.append(
            {
                "airport": code,
                **row,
                "tz": match.get("tz") or None,
                "matched_on": matched_on,
            }
        )
    return pd.DataFrame(rows, columns=[*AIRPORT_COLUMNS, "tz", "matched_on"])


def load_airports_tables() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load the packaged IATA and LID tables; imported here so the module is cheap to import."""
    import airportsdata

    iata: dict[str, Any] = dict(airportsdata.load("IATA"))
    lid: dict[str, Any] = dict(airportsdata.load("LID"))
    return iata, lid
