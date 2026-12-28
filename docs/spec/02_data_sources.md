# 02 — Data sources and ingestion

## 1. Summary
| Source | Used for | Access | History (as of 2026-11-05) | Publication lag | License / terms | P |
|---|---|---|---|---|---|---|
| BTS Reporting Carrier On-Time Performance | schedule, OOOI times, tail numbers, labels | monthly prezipped CSV | 1987 → 8/2026 | ~7 weeks (7/2026 added 2026-09-21; 8/2026 added 2026-10-19) | US government work (public) | P0 |
| IEM ASOS/METAR archive | weather observations | `cgi-bin/request/asos.py` | decades; synced every 10 min | minutes | no explicit license on page; cite IEM; "as-is", little QC | P0 |
| airportsdata (PyPI) | IATA/ICAO/FAA LID, lat/lon, IANA tz | `airportsdata.load('IATA')` | static | — | MIT | P0 |
| IEM network GeoJSON | IEM station ids (`sid`) and locations | `geojson/network/{NETWORK}.geojson` | static | — | as above | P0 |
| IEM TAF archive | terminal forecasts (US NWS TAFs) | `request/taf.php` UI, backend `cgi-bin/request/taf.py`, JSON API `/api/1/` | since 1996-01-01 | minutes | as above | P1 |
| AviationWeather.gov Data API + cache files | live METAR/TAF | `https://aviationweather.gov/api/data/...`, `/data/cache/*.gz` | API: previous 30 days | 1 min (METAR cache), 10 min (TAF cache) | US government | P1 |
| FAA NAS Status | live ground delays/stops, delays, closures, airspace flow programs | `https://nasstatus.faa.gov/api/airport-status-information` (XML) | none (advisories DB keeps ~14–15 days) | minutes | US government | P1 |

## 2. Etiquette and limits (implement exactly)
- **All sources:** descriptive User-Agent from `http.user_agent`; never send personal email or
  credentials; cache everything on disk; skip files that already exist with a matching checksum;
  retries with exponential backoff (5 s, 10 s, 20 s, ...; max `http.max_retries`).
- **BTS:** sequential downloads, one file at a time; verify the zip opens; record a manifest line.
- **IEM:** one request per (station, calendar year); never exceed the documented 1,000
  station-years per request; sleep `http.iem_sleep_s` between requests; timeout 300 s; a response
  starting with `ERROR` or empty counts as a failure (retry).
- **AviationWeather.gov:** documented limit 100 requests/min; poll any endpoint at most once per
  minute per thread; set a custom User-Agent (they block automated defaults); HTTP 429 = back
  off; HTTP 204 = valid request with no data; undocumented query parameters return errors; most
  endpoints return at most 400 entries. Prefer the cache files for bulk live polling.
- **FAA NAS:** poll every `http.nas_poll_s` (120 s); store every raw response (gzip) plus parsed rows.

## 3. BTS On-Time Performance (P0)
**URL pattern** (month not zero-padded):
`https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{YYYY}_{M}.zip`
The zip contains `On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_{YYYY}_{M}.csv`
and a readme. Release status page: `https://www.transtats.bts.gov/releaseinfo.asp`.
**New-month check:** HTTP HEAD/GET (range 0–0) on the next expected month's URL; 200 = published.

**Columns used** (exact header names):
`Year, Month, DayofMonth, DayOfWeek, FlightDate, Reporting_Airline, Tail_Number,
Flight_Number_Reporting_Airline, Origin, OriginState, Dest, DestState, CRSDepTime, DepDelay,
DepDelayMinutes, DepDel15, TaxiOut, TaxiIn, CRSArrTime, ArrDelay, ArrDelayMinutes, ArrDel15,
Cancelled, CancellationCode, Diverted, CRSElapsedTime, ActualElapsedTime, AirTime, Distance,
CarrierDelay, WeatherDelay, NASDelay, SecurityDelay, LateAircraftDelay`
(`DepTime, WheelsOff, WheelsOn, ArrTime` are read only for consistency checks.)

**Parsing rules**
- Read every column as string (`dtype=str`), then parse explicitly. Numbers may appear as `1.00`
  / `-3.00`; flags as `0.00/1.00`. HHMM fields: strip decimals, zero-pad to 4; `2400` means
  00:00 of the next day.
- The CSV may end with an empty trailing column: drop unnamed columns.
- Filter `Reporting_Airline in scope.carriers` immediately after reading (memory).
- Keep cancelled and diverted rows in the processed table (needed for events and congestion);
  they are excluded from labels later.
- Delay-cause columns (`CarrierDelay ... LateAircraftDelay`) are **analysis-only** (demo-day
  selection, error analysis). They must never become features (column guard, chapter 04 §10).

**Processed flights schema** (`data/processed/flights/...`)
| Column | Type | Notes |
|---|---|---|
| flight_id | str | `{flight_date}_{carrier}_{flight_number}_{origin}_{dest}_{crs_dep_hhmm}` |
| flight_date_local | date | FlightDate (origin local date) |
| carrier, flight_number, tail_number | str | tail nullable |
| origin, dest, origin_tz, dest_tz | str | IANA tz from reference |
| sched_dep_utc, sched_arr_utc | timestamp[UTC] | chapter 03 §2 |
| sched_block_min, distance_mi | float | CRSElapsedTime, Distance |
| act_out_utc, act_off_utc, act_on_utc, act_in_utc | timestamp[UTC] | null when not applicable |
| dep_delay_min | float | DepDelay (signed) |
| dep_delay_minutes, del15 | float, bool | DepDelayMinutes (≥0), DepDel15 |
| arr_delay_min | float | ArrDelay (signed) |
| cancelled, cancellation_code, diverted | bool, str, bool | |
| cause_carrier/weather/nas/security/late_aircraft_min | float | analysis-only |
| time_inconsistent | bool | chapter 03 §2 step 6 |
| source_file, source_row | str, int | lineage (W4) |

**Validation (GX suite `bts_processed`)** — critical ones fail the run; others warn:
| Expectation | Level |
|---|---|
| `flight_id` unique | critical |
| `sched_dep_utc`, `sched_arr_utc`, `origin`, `dest`, `origin_tz`, `dest_tz` not null | critical |
| `sched_block_min` between 15 and 1000 | critical (row → quarantine) |
| `dep_delay_minutes ≥ 0` where not null; `del15 == (dep_delay_minutes ≥ 15)` | critical |
| non-cancelled rows: `act_out_utc` not null ≥ 99.5% | warn |
| non-cancelled rows: `tail_number` not null ≥ 98% | warn |
| `time_inconsistent` share ≤ 0.5% | warn |
| row count per month within ±30% of trailing 6-month mean | warn |
Rows failing row-level critical checks go to `data/quarantine/bts/...` with a reason column.

**Revisions:** BTS sometimes republishes months. The manifest stores sha256; when a re-download
differs, re-ingest that month, bump the data version (DVC) and record the revision.

## 4. Airports reference and weather-station mapping (P0)
1. `airportsdata.load('IATA')` gives `icao, iata, lid, name, city, subd, country, lat, lon, tz`
   (IANA tz). Match BTS codes on IATA first, then on LID (`airportsdata.load('LID')`).
2. IEM station list: for each US state network `{ST}_ASOS` (50 states) and the territory
   networks used by the carrier (e.g. `PR_ASOS`, `VI_ASOS`, `GU_ASOS`, verify names), GET
   `https://mesonet.agron.iastate.edu/geojson/network/{NETWORK}.geojson`; read
   `features[].properties.sid` and the geometry. Cache as `data/reference/iem_stations.parquet`.
3. Mapping rule: `sid` equals the airport's LID, IATA or ICAO code (the AK, HI, PR, VI and GU
   networks use ICAO ids such as `TJSJ`), else the nearest IEM station within 15 km (haversine),
   else unmapped → `data/reference/unmapped_stations.csv`, weather features NaN, warning.
   Manual overrides: `configs/station_overrides.yaml`.
4. Acceptance: ≥ 98% of in-scope flights have both origin and destination mapped; every airport
   has a non-empty tz (otherwise the airport fails validation).

## 5. IEM ASOS / METAR (P0)
Endpoint: `https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py`.
Parameters: `station`, `data=all`, `tz=Etc/UTC`, `format=onlycomma`, `latlon=yes`,
`report_type=3&report_type=4`, `year1, month1, day1, year2, month2, day2`.
`report_type` is mandatory here: the default also returns 5-minute HFMETAR rows, which mostly lack
temperature and often wind (SFO 2025: 114,610 rows vs 10,152). Read `asos.py?help` before using
any other parameter. Never pass undocumented parameters.
- Unit of download: one station × one calendar year (end date = Jan 1 of the next year). A cached
  file whose last observation is earlier than the requested end (current year) is re-fetched.
- Expected columns with `data=all` (verify against the first real response; the parser must be
  header-driven): `station, valid, lon, lat, tmpf, dwpf, relh, drct, sknt, p01i, alti, mslp,
  vsby, gust, skyc1..skyc4, skyl1..skyl4, wxcodes, ice_accretion_1hr, ice_accretion_3hr,
  ice_accretion_6hr, peak_wind_gust, peak_wind_drct, peak_wind_time, feel, metar, snowdepth`.
  Missing values default to `M`. Skip comment lines starting with `#`.
- Keep all routine and special observations (specials capture rapid changes); drop exact
  duplicates only.

**Normalized METAR schema** (shared by IEM and AWC adapters)
`station_iata, station_icao, iem_sid, obs_time_utc, available_at, temp_c, dewpoint_c,
wind_dir_deg, wind_kt, gust_kt, vis_sm, sky_cover_1..4, sky_base_ft_1..4, ceiling_ft, wx_codes,
wx_ts, wx_fog, wx_snow, wx_freezing, wx_rain, fltcat, precip_1h_in, raw_metar, source`
- Unit conversions: °F → °C; `vsby` statute miles (cap `features.visibility_cap_sm`); `sknt`,
  `gust` knots.
- `available_at = obs_time_utc + events.metar_latency_min`.
- Derivations (ceiling, flight category, weather flags) are defined in chapter 04 §6. Unit tests
  cover each rule.

**Validation (GX suite `metar_processed`):** `obs_time_utc` not null and increasing per station;
`vis_sm` in [0, 10]; `wind_kt` in [0, 150]; `gust_kt ≥ wind_kt` when both present;
`ceiling_ft` in [0, 30000] or null; per station-month observation count ≥ 500 (warn) and missing
`vis_sm` share ≤ 20% (warn).

## 6. IEM TAF (P1)
- Processed download page `https://mesonet.agron.iastate.edu/request/taf.php`; scripted backend
  `cgi-bin/request/taf.py` (read `?help`); JSON API under `https://mesonet.agron.iastate.edu/api/1/`
  (e.g. `nws/taf_overview` lists TAFs for a station/period; see `/api/1/docs`).
- Archive starts 1996-01-01. IEM back-filled a 2010–2015 gap in 2024 and added an amendment
  attribute in Feb 2026. Parsed rows carry a forecast-type field (`ftype`) that separates the
  observation/forecast/TEMPO/PROB parts (verify exact names). Station ids are ICAO (`KSFO`).
- Normalized TAF schema: `station_icao, issue_time_utc, available_at, is_amendment, group_type
  (BASE|FM|TEMPO|PROB30|PROB40|BECMG), valid_from_utc, valid_to_utc, wind_dir_deg, wind_kt,
  gust_kt, vis_sm, ceiling_ft, wx_codes, wx_* flags, fltcat, raw`.
- `available_at = issue_time_utc + events.taf_latency_min`. Feature extraction: chapter 04 §6.

## 7. AviationWeather.gov (live, P1)
- REST base `https://aviationweather.gov/api/data`; METAR `.../metar?ids=KSFO,KORD&format=json`;
  TAF endpoint and every parameter must be taken from the OpenAPI document
  `https://aviationweather.gov/data/schema/openapi.yaml`.
- Bulk live polling (preferred): `https://aviationweather.gov/data/cache/metars.cache.csv.gz`
  (updated every minute) and `tafs.cache.xml.gz` (every 10 minutes). One download per poll
  interval (`live.metar_poll_s`) covers every station.
- The CSV cache starts with preamble lines before the header row, and some column names repeat
  (sky cover / cloud base groups). Parse the header positionally and suffix duplicates
  (`sky_cover_1..4`, `cloud_base_ft_agl_1..4`). Save one raw sample under `tests/fixtures/`.
- Map ICAO → IATA with the airports reference.
- **Source-skew check (P1):** for station-hours present in both IEM and AWC (last 30 days),
  normalized `vis_sm`, `ceiling_ft` and `fltcat` agree on ≥ 99% of rows. This guards the
  historical-vs-live training/serving skew; it runs as a test and as a monitoring metric.

## 8. FAA NAS Status (live, P1)
`https://nasstatus.faa.gov/api/airport-status-information` returns XML. Observed on 2026-11-04:
root `AIRPORT_STATUS_INFORMATION`, `Update_Time` (e.g. `Wed Nov 4 21:41:28 2026 GMT`),
`Dtd_File`, then repeated `Delay_type` elements, each with `Name` and one list element:
- `Airspace_Flow_List/Airspace_Flow`: `CTL_Element, Reason, AFP_StartTime, AFP_EndTime,
  FCA_StartDateTime, FCA_EndDateTime, Avg, Floor, Ceiling, Polygon/PointsList/Point@Lat,@Long`
- `Arrival_Departure_Delay_List/Delay`: `ARPT, Reason, Arrival_Departure@Type` with `Min, Max, Trend`
- `Airport_Closure_List/Airport`: `ARPT, Reason, Start, Reopen`

Ground Delay Programs and Ground Stops were not active in that sample, so their element names are
not confirmed. Capture a live sample (or read the DTD) before writing strict parsing for them.
Implement a **generic parser**: for every `Delay_type`, flatten each record (tag → snake_case
key, attributes as `tag_attr`), map `Name` to `event_type ∈ {GROUND_DELAY, GROUND_STOP,
ARR_DEP_DELAY, CLOSURE, AIRSPACE_FLOW, DEICING, OTHER}`, parse durations such as
`3 hours and 33 minutes` / `16 minutes` into minutes, and keep the raw XML. Unknown structures
become `OTHER` with the raw record.
**History:** none available (the FAA advisories database keeps only about the last two weeks),
and BTS labels for the months we could record (Nov–Dec 2026) are published after the project
ends. NAS is therefore a live overlay and a recorded dataset for future work, not a training
feature (ADR-009).

## 9. Known anomaly calendar — `configs/anomalies.yaml`
Used only to tag evaluation slices and demo narratives, never as model features. Verify each
entry before relying on it:
- 2023-01-11 — FAA NOTAM system outage (nationwide ground stop).
- 2024-07-19 → 2024-07-22 — global IT outage (CrowdStrike) airline disruptions.
- 2025-04 → 2025-06 — Newark (EWR) runway 4L/22R reconstruction and ATC/radar outages.
- 2025-10-01 → 2025-11-12 — US federal government shutdown; FAA-ordered flight reductions at
  high-traffic airports in November 2025.
- Holiday peaks come from the `holidays` package (US federal), not this file.

## 10. Ingestion CLI and manifest
```
cascade ref airports
cascade ingest bts   --start 2023-01 --end 2026-08
cascade ingest metar --start 2023-01 --end 2026-08 [--stations auto]
cascade ingest taf   --start ... --end ...        (P1)
cascade normalize flights|metar|taf --start ... --end ...
cascade validate  flights|metar|taf --start ... --end ...
```
Manifest line (`data/manifests/{source}.jsonl`): `source, url, path, bytes, sha256,
http_status, downloaded_at, rows, notes`. Re-running any command is idempotent.
