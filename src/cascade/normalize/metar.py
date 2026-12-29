"""Turn raw METAR rows into the normalized schema shared by the IEM and AWC adapters.

The derivation rules (chapter 04 section 6) live here, in one place, so a station's flight category
means the same thing in training and in the live layer. Everything is computed on whole columns,
because a year holds millions of rows, and the tests pin each rule with a single row.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cascade.common.config import Settings
from cascade.common.fileio import atomic_write
from cascade.common.logs import get_logger
from cascade.ingest.iem_metar import raw_path

log = get_logger(__name__)

SOURCE_IEM = "iem"
_LAYERS = (1, 2, 3, 4)
_CEILING_COVERS = ("BKN", "OVC", "VV")
_MISSING_TEXT = "M"
_WX_PREFIXES = ("-", "+", "VC")
_SNOW_CODES = ("SN", "SG", "PL", "GS")
_RAIN_CODES = ("RA", "DZ", "SH")

FLTCAT_VFR = 0
FLTCAT_MVFR = 1
FLTCAT_IFR = 2
FLTCAT_LIFR = 3

METAR_COLUMNS = [
    "station_iata",
    "station_icao",
    "iem_sid",
    "obs_time_utc",
    "available_at",
    "temp_c",
    "dewpoint_c",
    "wind_dir_deg",
    "wind_kt",
    "gust_kt",
    "vis_sm",
    *[f"sky_cover_{layer}" for layer in _LAYERS],
    *[f"sky_base_ft_{layer}" for layer in _LAYERS],
    "ceiling_ft",
    "wx_codes",
    "wx_ts",
    "wx_fog",
    "wx_snow",
    "wx_freezing",
    "wx_rain",
    "fltcat",
    "precip_1h_in",
    "raw_metar",
    "source",
]


def ceiling_ft(covers: pd.DataFrame, bases: pd.DataFrame, cap_ft: float) -> pd.Series:
    """Return the ceiling per row: the lowest BKN, OVC or VV base, capped at ``cap_ft``.

    ``covers`` and ``bases`` hold one column per sky layer, in the same order. In the other
    cases, sky reported with no such layer gives the cap, since
    it means "no ceiling" and that must not rank below a high broken layer. All sky fields missing
    gives NaN, because "not reported" is not "clear". A BKN layer with no base also gives NaN: a
    ceiling exists at an unknown height, so calling it the cap would claim the opposite.
    """
    cover_values = covers.to_numpy(dtype=object)
    base_values = bases.to_numpy(dtype=float)
    forms_ceiling = np.isin(cover_values, _CEILING_COVERS)
    reported = pd.notna(cover_values)
    usable_bases = np.where(forms_ceiling, base_values, np.nan)
    has_base = ~np.isnan(usable_bases).all(axis=1)
    lowest = np.full(len(covers), np.nan)
    lowest[has_base] = np.nanmin(usable_bases[has_base], axis=1)
    result = np.minimum(lowest, cap_ft)
    no_ceiling_layer = reported.any(axis=1) & ~forms_ceiling.any(axis=1)
    result[no_ceiling_layer] = cap_ft
    return pd.Series(result, index=covers.index, dtype="float64")


def flight_category(ceiling: pd.Series, visibility: pd.Series) -> pd.Series:
    """Return the ordinal flight category: VFR 0, MVFR 1, IFR 2, LIFR 3 (AWC/FAA definitions).

    The worse of the two inputs decides. One missing input leaves the other to decide, because a
    reported 1/4 mile is LIFR whatever the ceiling is, and only both missing gives NaN.
    """
    ceiling_values = ceiling.to_numpy(dtype=float)
    visibility_values = visibility.to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        lifr = (ceiling_values < 500) | (visibility_values < 1)
        ifr = (ceiling_values < 1000) | (visibility_values < 3)
        mvfr = (ceiling_values <= 3000) | (visibility_values <= 5)
    result = np.select([lifr, ifr, mvfr], [FLTCAT_LIFR, FLTCAT_IFR, FLTCAT_MVFR], FLTCAT_VFR)
    categories = result.astype("float64")
    categories[np.isnan(ceiling_values) & np.isnan(visibility_values)] = np.nan
    return pd.Series(categories, index=ceiling.index, dtype="float64")


def _strip_wx_token(token: str) -> str:
    """Remove intensity and proximity prefixes: ``-RA``, ``+TSRA``, ``VCSH``."""
    while token:
        for prefix in _WX_PREFIXES:
            if token.startswith(prefix):
                token = token[len(prefix) :]
                break
        else:
            break
    return token


@cache
def wx_flags(wx_codes: str | None) -> tuple[int, int, int, int, int]:
    """Return ``(ts, fog, snow, freezing, rain)`` for one ``wx_codes`` text.

    Missing text means no significant weather, so flags are 0 and not NaN: 93% of routine reports
    have none. Rain is judged per token, because ``SHSN`` holds ``SH`` but is
    snow, while ``RA BR SN`` in separate tokens is both. The cache matters: millions of rows share a
    few thousand distinct texts.
    """
    if not isinstance(wx_codes, str):
        return (0, 0, 0, 0, 0)
    ts = fog = snow = freezing = rain = 0
    for raw_token in wx_codes.split():
        token = _strip_wx_token(raw_token)
        is_snow = any(code in token for code in _SNOW_CODES)
        ts |= "TS" in token
        fog |= "FG" in token
        snow |= is_snow
        freezing |= token.startswith("FZ") or "PL" in token
        rain |= not is_snow and any(code in token for code in _RAIN_CODES)
    return (int(ts), int(fog), int(snow), int(freezing), int(rain))


def _clean_text(values: pd.Series) -> pd.Series:
    """Turn IEM's ``M`` and blanks into ``None``.

    ``None`` rather than ``pd.NA``: NumPy's comparisons raise on ``pd.NA`` inside an object array,
    and the ceiling rule compares covers with NumPy.
    """
    text = values.astype("object").map(
        lambda value: value.strip() if isinstance(value, str) else None
    )
    return text.where(~text.isin([_MISSING_TEXT, ""]) & text.notna(), other=None)


def _number(frame: pd.DataFrame, column: str) -> pd.Series:
    """Read a numeric column by name; a column IEM stops sending becomes all missing, not a
    crash."""
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce").astype("float64")


def _text(frame: pd.DataFrame, column: str) -> pd.Series:
    """Read a text column by name, with missing markers cleaned."""
    if column not in frame.columns:
        return pd.Series(None, index=frame.index, dtype="object")
    return _clean_text(frame[column])


def _fahrenheit_to_celsius(values: pd.Series) -> pd.Series:
    """Convert temperatures, rounded so a float's tail cannot change a hash between platforms."""
    return ((values - 32.0) * 5.0 / 9.0).round(3)


def normalize_metar(
    raw: pd.DataFrame,
    *,
    station_iata: str,
    station_icao: str | None,
    iem_sid: str,
    settings: Settings,
    source: str = SOURCE_IEM,
) -> pd.DataFrame:
    """Build the normalized table for one airport from raw IEM columns.

    The parser goes by header names, so a column IEM adds or reorders changes nothing. Only exact
    duplicates are dropped: a routine report and a special in the same minute can both be real.
    """
    frame = raw
    valid = pd.to_datetime(frame["valid"], format="%Y-%m-%d %H:%M", errors="coerce", utc=True)
    out = pd.DataFrame(index=frame.index)
    out["station_iata"] = station_iata
    out["station_icao"] = station_icao
    out["iem_sid"] = iem_sid
    out["obs_time_utc"] = valid
    out["available_at"] = valid + pd.Timedelta(minutes=settings.events.metar_latency_min)
    out["temp_c"] = _fahrenheit_to_celsius(_number(frame, "tmpf"))
    out["dewpoint_c"] = _fahrenheit_to_celsius(_number(frame, "dwpf"))
    out["wind_dir_deg"] = _number(frame, "drct")
    out["wind_kt"] = _number(frame, "sknt")
    out["gust_kt"] = _number(frame, "gust")
    out["vis_sm"] = _number(frame, "vsby").clip(upper=settings.features.visibility_cap_sm)
    for layer in _LAYERS:
        out[f"sky_cover_{layer}"] = _text(frame, f"skyc{layer}")
        out[f"sky_base_ft_{layer}"] = _number(frame, f"skyl{layer}")
    covers = out[[f"sky_cover_{layer}" for layer in _LAYERS]]
    bases = out[[f"sky_base_ft_{layer}" for layer in _LAYERS]]
    out["ceiling_ft"] = ceiling_ft(covers, bases, settings.features.ceiling_cap_ft)
    out["wx_codes"] = _text(frame, "wxcodes")
    flags = [wx_flags(value) for value in out["wx_codes"]]
    for index, name in enumerate(("wx_ts", "wx_fog", "wx_snow", "wx_freezing", "wx_rain")):
        out[name] = np.fromiter((flag[index] for flag in flags), dtype="int8", count=len(flags))
    out["fltcat"] = flight_category(out["ceiling_ft"], out["vis_sm"])
    out["precip_1h_in"] = _number(frame, "p01i")
    out["raw_metar"] = _text(frame, "metar")
    out["source"] = source
    out = out.loc[out["obs_time_utc"].notna(), METAR_COLUMNS]
    return out.drop_duplicates(ignore_index=True)


def processed_path(data_path: Path, year: int) -> Path:
    """Return one year's normalized path (chapter 01 section 5)."""
    return data_path / "processed" / "metar" / f"year={year}" / "part-0.parquet"


def read_raw(path: Path) -> pd.DataFrame:
    """Read an IEM CSV as text, skipping comment lines, so parsing stays explicit."""
    return pd.read_csv(path, dtype=str, comment="#", keep_default_na=False, na_values=[""])


def normalize_year(
    settings: Settings, year: int, station_map: pd.DataFrame | None = None
) -> tuple[int, list[str]]:
    """Write one year's normalized table for every mapped airport; return (rows, missing stations).

    One station can serve two airports, so its file is read once per airport, and each airport gets
    rows under its own code. Rows are sorted so reruns write identical content (golden rule 5).
    ``metar_processed`` runs before the write: rows out of range go to ``data/quarantine/metar/``,
    and a failed critical rule raises before anything is written.
    """
    data_path = settings.data_path
    table = (
        station_map
        if station_map is not None
        else pd.read_parquet(data_path / "reference" / "station_map.parquet")
    )
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for row in table.loc[table["iem_sid"].notna()].itertuples(index=False):
        path = raw_path(data_path, row.iem_sid, year)
        if not path.is_file():
            missing.append(str(row.iem_sid))
            continue
        raw = read_raw(path)
        if raw.empty:
            continue
        frames.append(
            normalize_metar(
                raw,
                station_iata=row.airport,
                station_icao=row.icao if isinstance(row.icao, str) else None,
                iem_sid=row.iem_sid,
                settings=settings,
            )
        )
    if not frames:
        raise FileNotFoundError(f"no raw METAR files for {year}: run `cascade ingest metar` first")
    combined = pd.concat(frames, ignore_index=True).sort_values(
        ["station_iata", "obs_time_utc", "raw_metar"], ignore_index=True, kind="mergesort"
    )
    from cascade.validate.datasets import validate_metar, write_quarantine, write_results
    from cascade.validate.runner import raise_if_critical
    from cascade.validate.suites import METAR_SUITE

    verdict = validate_metar(settings, combined, year)
    write_results(settings.reports_path, verdict.results)
    raise_if_critical(verdict, METAR_SUITE, str(year))
    write_quarantine(data_path, "metar", str(year), verdict.quarantined)
    combined = verdict.clean
    with atomic_write(processed_path(data_path, year)) as temp:
        combined.to_parquet(temp, compression="zstd", index=False)
    log.info("normalize.metar.year_ready", year=year, rows=len(combined), missing=len(missing))
    return len(combined), missing


def station_month_report(settings: Settings, months: Sequence[str]) -> pd.DataFrame:
    """Return reports and missing-visibility share per station and month, for the given months.

    This is T2.2's per station-month count report; the validation warnings judge the same table.
    """
    from cascade.validate.suites import station_month_view

    frames = []
    for year in sorted({int(month[:4]) for month in months}):
        path = processed_path(settings.data_path, year)
        if path.is_file():
            frames.append(pd.read_parquet(path, columns=["station_iata", "obs_time_utc", "vis_sm"]))
    if not frames:
        return pd.DataFrame(columns=["station_iata", "month", "reports", "vis_missing"])
    table = station_month_view(pd.concat(frames, ignore_index=True))
    table = table.loc[table["month"].isin(set(months))]
    return table.sort_values(["station_iata", "month"], ignore_index=True)


def station_sids(settings: Settings) -> Sequence[str]:
    """Return the mapped station ids, for ``--stations auto``."""
    path = settings.data_path / "reference" / "station_map.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `cascade ref airports` first")
    table: Any = pd.read_parquet(path, columns=["iem_sid"])
    return sorted(table["iem_sid"].dropna().unique().tolist())
