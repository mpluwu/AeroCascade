"""Generate the synthetic fixtures of chapter 08 section 8, seeded: every run writes the same bytes.

Run ``python tests/fixtures/make_fixtures.py [OUTPUT_DIR]``; with no argument it rewrites the files
next to this script. ``make smoke`` and the unit tests use them, so the whole pipeline can run with
no network and no docker.

What the data holds, and why:

* three airports in three time zones: ``AAA`` (America/New_York, the hub), ``BBB``
  (America/Chicago) and ``CCC`` (America/Los_Angeles);
* four tails flying two days of rotations, about 30 legs, with seeded delays that propagate: a
  late leg pushes the next one, so the propagation features have something to find;
* one cancellation, one diversion, one red-eye that leaves CCC late in the evening and lands at AAA
  the next morning in another time zone, and one leg with no tail number;
* hourly METAR for the three stations, with a fog episode (IFR, then LIFR) at AAA on the second
  morning, so the flight category re-score trigger fires.

BTS columns follow chapter 02 section 3, IEM columns the ``data=all`` header seen on 2026-11-05.
"""

from __future__ import annotations

import csv
import random
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from zoneinfo import ZoneInfo

SEED = 20260715
DAYS = (date(2026, 7, 14), date(2026, 7, 15))
AIRPORTS = {
    "AAA": ("America/New_York", 40.0, -74.0),
    "BBB": ("America/Chicago", 41.0, -87.0),
    "CCC": ("America/Los_Angeles", 37.0, -122.0),
}
BLOCK_MIN = {
    frozenset({"AAA", "BBB"}): 150,
    frozenset({"BBB", "CCC"}): 240,
    frozenset({"AAA", "CCC"}): 330,
}
DISTANCE_MI = {
    frozenset({"AAA", "BBB"}): 720,
    frozenset({"BBB", "CCC"}): 1850,
    frozenset({"AAA", "CCC"}): 2560,
}
ROTATIONS = {
    "N101UA": ["AAA", "BBB", "AAA", "BBB", "AAA"],
    "N102UA": ["AAA", "CCC", "AAA"],
    "N103UA": ["BBB", "AAA", "BBB", "CCC", "BBB"],
    "N104UA": ["CCC", "BBB", "CCC", "AAA"],
}
FIRST_DEPARTURE_LOCAL = {"N101UA": "06:00", "N102UA": "07:30", "N103UA": "06:45", "N104UA": "08:15"}
BTS_COLUMNS = [
    "Year",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "FlightDate",
    "Reporting_Airline",
    "Tail_Number",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "OriginState",
    "Dest",
    "DestState",
    "CRSDepTime",
    "DepTime",
    "DepDelay",
    "DepDelayMinutes",
    "DepDel15",
    "TaxiOut",
    "WheelsOff",
    "WheelsOn",
    "TaxiIn",
    "CRSArrTime",
    "ArrTime",
    "ArrDelay",
    "ArrDelayMinutes",
    "ArrDel15",
    "Cancelled",
    "CancellationCode",
    "Diverted",
    "CRSElapsedTime",
    "ActualElapsedTime",
    "AirTime",
    "Distance",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
]
IEM_COLUMNS = [
    "station",
    "valid",
    "lon",
    "lat",
    "tmpf",
    "dwpf",
    "relh",
    "drct",
    "sknt",
    "p01i",
    "alti",
    "mslp",
    "vsby",
    "gust",
    "skyc1",
    "skyc2",
    "skyc3",
    "skyc4",
    "skyl1",
    "skyl2",
    "skyl3",
    "skyl4",
    "wxcodes",
    "ice_accretion_1hr",
    "ice_accretion_3hr",
    "ice_accretion_6hr",
    "peak_wind_gust",
    "peak_wind_drct",
    "peak_wind_time",
    "feel",
    "metar",
    "snowdepth",
]
BTS_FILE = "bts_synthetic.csv"
METAR_FILE = "metar_{station}.csv"


@dataclass
class Leg:
    """One generated leg before it is written as a BTS row."""

    tail: str | None
    number: int
    origin: str
    dest: str
    day: date
    dep_local: datetime
    block_min: int
    dep_delay: int
    cancelled: bool = False
    diverted: bool = False


def _hhmm(moment: datetime) -> str:
    return moment.strftime("%H%M")


def _f(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}"


def generate_legs(rng: random.Random) -> list[Leg]:
    """Build the rotations, carrying delay down each tail's chain."""
    legs: list[Leg] = []
    number = 100
    for day in DAYS:
        for tail, stations in ROTATIONS.items():
            hour, minute = (int(part) for part in FIRST_DEPARTURE_LOCAL[tail].split(":"))
            zone = ZoneInfo(AIRPORTS[stations[0]][0])
            departure = datetime(day.year, day.month, day.day, hour, minute, tzinfo=zone)
            carried = 0
            for origin, dest in pairwise(stations):
                number += 1
                block = BLOCK_MIN[frozenset({origin, dest})]
                own = rng.choice([-5, -2, 0, 3, 8, 12, 25, 40])
                delay = max(own, carried - 20) if carried else own
                legs.append(
                    Leg(
                        tail,
                        number,
                        origin,
                        dest,
                        day,
                        departure.astimezone(ZoneInfo(AIRPORTS[origin][0])),
                        block,
                        delay,
                    )
                )
                arrival = departure + timedelta(minutes=block)
                turn = rng.choice([45, 55, 70, 90])
                carried = max(0, delay - 5)
                departure = arrival + timedelta(minutes=turn)
    # The special cases of chapter 08 section 8.
    legs[3].cancelled = True
    legs[9].diverted = True
    legs[6].tail = None
    red_eye_departure = datetime(
        DAYS[0].year, DAYS[0].month, DAYS[0].day, 23, 30, tzinfo=ZoneInfo("America/Los_Angeles")
    )
    legs.append(
        Leg(
            "N105UA",
            999,
            "CCC",
            "AAA",
            DAYS[0],
            red_eye_departure,
            BLOCK_MIN[frozenset({"AAA", "CCC"})],
            20,
        )
    )
    return legs


def bts_row(leg: Leg, rng: random.Random) -> dict[str, str]:
    """Write one leg in BTS text form, with OOOI offsets that agree with ArrDelay."""
    dep_local = leg.dep_local
    arr_local = (dep_local + timedelta(minutes=leg.block_min)).astimezone(
        ZoneInfo(AIRPORTS[leg.dest][0])
    )
    row = dict.fromkeys(BTS_COLUMNS, "")
    row.update(
        {
            "Year": str(leg.day.year),
            "Month": str(leg.day.month),
            "DayofMonth": str(leg.day.day),
            "DayOfWeek": str(leg.day.isoweekday()),
            "FlightDate": dep_local.date().isoformat(),
            "Reporting_Airline": "UA",
            "Tail_Number": leg.tail or "",
            "Flight_Number_Reporting_Airline": str(leg.number),
            "Origin": leg.origin,
            "OriginState": "XX",
            "Dest": leg.dest,
            "DestState": "XX",
            "CRSDepTime": _hhmm(dep_local),
            "CRSArrTime": _hhmm(arr_local),
            "CRSElapsedTime": _f(leg.block_min),
            "Distance": _f(DISTANCE_MI[frozenset({leg.origin, leg.dest})]),
            "Cancelled": _f(1 if leg.cancelled else 0),
            "Diverted": _f(1 if leg.diverted else 0),
        }
    )
    if leg.cancelled:
        row["CancellationCode"] = "B"
        return row
    taxi_out, taxi_in = rng.choice([12, 15, 20]), rng.choice([5, 8, 10])
    air_time = leg.block_min - 25 + rng.choice([-10, -5, 0, 5])
    actual_out = dep_local + timedelta(minutes=leg.dep_delay)
    row.update(
        {
            "DepTime": _hhmm(actual_out),
            "DepDelay": _f(leg.dep_delay),
            "DepDelayMinutes": _f(max(leg.dep_delay, 0)),
            "DepDel15": _f(1 if leg.dep_delay >= 15 else 0),
            "TaxiOut": _f(taxi_out),
            "WheelsOff": _hhmm(actual_out + timedelta(minutes=taxi_out)),
        }
    )
    if leg.diverted:
        return row
    elapsed = taxi_out + air_time + taxi_in
    arr_delay = leg.dep_delay + elapsed - leg.block_min
    actual_in = (actual_out + timedelta(minutes=elapsed)).astimezone(
        ZoneInfo(AIRPORTS[leg.dest][0])
    )
    row.update(
        {
            "WheelsOn": _hhmm(actual_in - timedelta(minutes=taxi_in)),
            "TaxiIn": _f(taxi_in),
            "ArrTime": _hhmm(actual_in),
            "ArrDelay": _f(arr_delay),
            "ArrDelayMinutes": _f(max(arr_delay, 0)),
            "ArrDel15": _f(1 if arr_delay >= 15 else 0),
            "ActualElapsedTime": _f(elapsed),
            "AirTime": _f(air_time),
        }
    )
    if leg.dep_delay >= 15:
        row["LateAircraftDelay"] = _f(leg.dep_delay)
    return row


def metar_rows(station: str, rng: random.Random) -> list[dict[str, str]]:
    """Hourly reports from Jul 12 to Jul 17; fog at AAA on the second morning."""
    _, lat, lon = AIRPORTS[station]
    rows = []
    start = datetime(2026, 7, 12, 0, 51)
    for hour in range(6 * 24):
        moment = start + timedelta(hours=hour)
        foggy = station == "AAA" and moment.date() == DAYS[1] and 8 <= moment.hour <= 12
        dense = foggy and 9 <= moment.hour <= 10
        visibility = 0.5 if dense else 2.0 if foggy else 10.0
        cover, base = ("OVC", 200) if dense else ("BKN", 800) if foggy else ("FEW", 5000)
        row = dict.fromkeys(IEM_COLUMNS, "M")
        temperature = 68 + rng.randint(-4, 6)
        row.update(
            {
                "station": station,
                "valid": moment.strftime("%Y-%m-%d %H:%M"),
                "lon": f"{lon:.4f}",
                "lat": f"{lat:.4f}",
                "tmpf": f"{temperature:.2f}",
                "dwpf": f"{temperature - (1 if foggy else 12):.2f}",
                "drct": f"{rng.choice([180, 200, 270, 300]):.2f}",
                "sknt": f"{rng.randint(3, 15):.2f}",
                "p01i": "0.00",
                "vsby": f"{visibility:.2f}",
                "skyc1": cover,
                "skyl1": f"{base:.2f}",
                "wxcodes": "FG" if dense else "BR" if foggy else "M",
                "metar": f"K{station} {moment:%d%H%M}Z SYNTHETIC",
            }
        )
        rows.append(row)
    return rows


def write_all(directory: Path) -> list[Path]:
    """Write every fixture into ``directory`` and return the paths."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    written = []
    path = directory / BTS_FILE
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=BTS_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for leg in generate_legs(rng):
            writer.writerow(bts_row(leg, rng))
    written.append(path)
    for station in sorted(AIRPORTS):
        path = directory / METAR_FILE.format(station=station)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=IEM_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(metar_rows(station, rng))
        written.append(path)
    return written


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    for written_path in write_all(target):
        print(written_path)
