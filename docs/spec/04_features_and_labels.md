# 04 — Prediction unit, labels and features

## 1. Unit of prediction
One row = *(flight_id, snapshot_time, trigger)*. `horizon_min = minutes(sched_dep_utc −
snapshot_time)` and must satisfy `0 ≤ horizon_min ≤ prediction.scoring_window_min`.

## 2. Labels
| Name | Definition |
|---|---|
| `y_del15` | `DepDel15` (1 if `DepDelayMinutes ≥ 15`) |
| `y_dep_delay_min` | `DepDelayMinutes` clipped to `training.delay_clip_min` (300) |
- Natural label, available at `act_out_utc` (W4). Feedback loop length = horizon + delay
  (≈ 30 min to several hours).
- Excluded from training and evaluation: cancelled, diverted, rows where
  `snapshot_time ≥ act_out_utc` (early departures), quarantined rows. Cancelled/diverted legs
  still drive cascades and congestion.
- Report the base rate per month and per hub (expected roughly 15–25%; measure it).

## 3. Snapshot design
- **Training rows:** time-trigger snapshots only (`time:h240 ... time:h30`). This keeps a clean
  sampling design. Rows are sampled by horizon (`training.horizon_sampling`).
- **Event-trigger snapshots** (cascade and METAR re-scores) are produced in batch and in
  streaming (parity), scored in simulation, and evaluated separately in monitoring.
- Primary reporting horizon: 120 min. Always report metrics per horizon.

## 4. Feature catalog — schema `fs_v1` (P0)
Missing values are `NaN`/`None` (LightGBM handles them natively; baselines impute with missing
indicators). Categoricals use a fixed category list saved with the model; unknown → NaN.

**A. Schedule and calendar** (from `FLIGHT_SCHEDULED`; known at schedule time)
| Feature | Definition |
|---|---|
| `horizon_min` | minutes from snapshot to scheduled departure |
| `sched_dep_hour_local` | origin-local hour of scheduled departure (0–23) |
| `sched_dep_dow_local` | origin-local weekday (0 = Monday) |
| `sched_dep_month` | 1–12 |
| `is_holiday_window` | 1 if origin-local date within ±`holiday_window_days` of a US federal holiday |
| `sched_block_min` | CRSElapsedTime |
| `distance_mi` | Distance |
| `origin`, `dest`, `carrier` | categorical |
| `origin_is_hub`, `dest_is_hub` | membership in `scope.hubs` |
| `leg_index_of_day` | 1-based position of the leg in its tail's chain for the origin-local day |
| `is_first_leg` | 1 if no linked inbound leg |
| `sched_turn_min` | sched_dep − inbound sched_arr (NaN if first leg) |

**B. Rotation and propagation** (as of snapshot; §5)
| Feature | Definition |
|---|---|
| `inbound_status` | 0 none, 1 scheduled (not departed), 2 departed (not arrived), 3 arrived |
| `inbound_dep_delay_min` | inbound actual departure delay if status ≥ 2, else NaN |
| `inbound_arr_delay_min` | inbound actual arrival delay if status = 3, else NaN |
| `inbound_dep_overdue_min` | if status = 1: max(0, T − inbound sched_dep), else 0 (NaN if none) |
| `inbound_arr_overdue_min` | if status ∈ {1, 2}: max(0, T − inbound sched_arr), else 0 (NaN if none) |
| `inbound_arr_delay_est_min` | projected inbound arrival delay `A_{k−1}` (§5) |
| `slack_min` | `sched_turn_min − origin_min_turn_min` (NaN if first leg) |
| `prop_delay_est_min` | `max(0, A_{k−1} − slack_min)`; 0 if first leg |
| `upstream_max_delay_min` | max known actual departure delay among earlier legs of the chain available by T (0 if none) |
| `upstream_unresolved_legs` | number of earlier chain legs not yet arrived at T |

**C. Weather at origin (`o_`) and destination (`d_`)** (latest METAR with `available_at ≤ T`; §6)
For each prefix `o_` and `d_`: `vis_sm, ceiling_ft, wind_kt, gust_kt, fltcat, wx_ts, wx_fog,
wx_snow, wx_freezing, wx_rain, temp_c, dewpt_spread_c, vis_min_3h, ceiling_min_3h,
fltcat_max_3h, metar_age_min` (16 × 2 = 32 features).

**D. Airport congestion** (in-scope flights only; as of T; §7)
`o_dep_delay_mean_60m, o_dep_del15_share_120m, o_departures_60m, o_sched_deps_next_60m,
o_overdue_deps_now, d_arr_delay_mean_60m, d_overdue_arrs_now, d_sched_arrs_next_60m`

**E. Historical statistics** (monthly, computed only from months before the snapshot's month; §8)
`route_del15_rate_12m, route_dep_delay_p75_12m, origin_hour_del15_rate_12m,
route_padding_min, origin_min_turn_min`

Total P0 features: 15 + 10 + 32 + 8 + 5 = **70**.

**F. TAF (P1 → schema `fs_v2`)**
`o_taf_fltcat_at_dep, o_taf_ts_at_dep, o_taf_tempo_ifr_at_dep, d_taf_fltcat_at_arr,
d_taf_ts_at_arr, d_taf_tempo_ifr_at_arr, d_taf_wind_kt_at_arr, d_taf_gust_kt_at_arr,
o_taf_age_min, d_taf_age_min`

**Metadata columns (never features):** `flight_id, snapshot_time, trigger, sim_run_id,
tail_number, sched_dep_utc, max_source_time, feature_schema_version`.

## 5. Rotation and propagation
**Chains.** Legs of one tail ordered by `sched_dep_utc`. Legs j and j+1 are linked when
`dest_j == origin_{j+1}` and `0 < sched_dep_{j+1} − sched_arr_j ≤ rotation.max_turn_hours`;
otherwise leg j+1 starts a new chain. A cancelled or diverted leg breaks the chain for the
legs after it. A missing tail number means no chain (first leg). Chains may cross midnight.

**Lookback.** Only earlier legs with `sched_dep >= sched_dep_k - rotation.chain_lookback_hours`
count for leg k (projection and `upstream_*` features). Chains otherwise run for days (in 2026-07,
28% of legs had a chain older than 48 h), which would make these features depend on how much
history the engine holds and break batch/stream parity.

**Helpers (monthly statistics, §8).** `min_turn(o)` = clip(q`min_turn_quantile` of actual turns
at airport o over the previous 12 months, restricted to consecutive legs whose outbound left
≥ 15 min late, to `min_turn_bounds_min`); fallback `min_turn_default_min`.
`pad(route)` = median(sched_block − actual block) over the previous 12 months for the route
(fallback: carrier median). `slack_k = sched_turn_k − min_turn(origin_k)` (may be negative).

**Projection as of T** (legs 1..k−1 = the chain before leg k, after the last break):
```python
A_prev = None
for leg in chain_before_k:                       # in order
    if leg.in_available_at is not None and leg.in_available_at <= T:      # arrived
        A = leg.arr_delay_min
    elif leg.out_available_at is not None and leg.out_available_at <= T:  # departed
        A = max(leg.dep_delay_min - pad(leg.route), minutes(T - leg.sched_arr))
    else:                                                                 # not departed
        P = 0 if A_prev is None else max(0, A_prev - leg.slack)
        D = max(P, minutes(T - leg.sched_dep))                            # overdue counts
        A = D - pad(leg.route)
    A_prev = A
inbound_arr_delay_est_min = A_prev                 # None if leg k has no inbound
prop_delay_est_min = 0 if A_prev is None else max(0, A_prev - slack_k)
```
**Worked example 1** (unit test). T = 10:00. Leg 1: sched 07:00–08:30, OUT 07:40, IN 09:05
(arrival delay 35, available 09:05 ≤ T) → A₁ = 35. Leg 2 = k: sched dep 09:15, turn 45,
min_turn 35 → slack 10 → `prop_delay_est_min = 25`, `inbound_status = 3`,
`inbound_arr_overdue_min = 0`. T is after leg 2's scheduled departure, so this example tests the
pure projection function only; the engine-level test uses T = 09:10 (same results).

**Worked example 2** (unit test). T = 08:00. Leg 1: sched 06:00–07:30, OUT 06:50 (dep delay 50),
pad 8, not arrived → A₁ = max(50 − 8, 30) = 42. Leg 2: sched 08:10–09:40, not departed, turn 40,
min_turn 35 → slack 5 → P₂ = 37; overdue = −10 → D₂ = 37; pad 5 → A₂ = 32. Leg 3 = k: sched dep
10:30, turn 50 → slack 15 → `prop_delay_est_min = 17`, `upstream_unresolved_legs = 2`,
`upstream_max_delay_min = 50`.

Known limitation: realized tail assignments include swaps that airlines make in response to
delays (ADR-010, chapter 10).

## 6. Weather derivations
- **Latest observation:** the most recent METAR at the station with `available_at ≤ T`. If its
  age exceeds `metar_max_age_min`, all weather features except `*_metar_age_min` are NaN.
- **Ceiling:** lowest base among layers with cover in {BKN, OVC, VV}, capped at `ceiling_cap_ft`;
  sky reported but no such layer → `ceiling_cap_ft`; all sky fields missing → NaN.
- **Flight category** (AWC/FAA definitions), ordinal VFR 0, MVFR 1, IFR 2, LIFR 3:
  LIFR if ceiling < 500 ft or vis < 1 SM; IFR if 500 ≤ ceiling < 1000 ft or 1 ≤ vis < 3 SM;
  MVFR if 1000 ≤ ceiling ≤ 3000 ft or 3 ≤ vis ≤ 5 SM; otherwise VFR.
- **Weather flags** from space-separated `wx_codes` tokens (intensity/proximity prefixes `-`, `+`,
  `VC` stripped first): `wx_ts` token contains `TS`; `wx_fog` contains `FG`; `wx_snow` contains
  any of `SN, SG, PL, GS`; `wx_freezing` starts with `FZ` or contains `PL`; `wx_rain` contains
  `RA`, `DZ` or `SH` and is not snow. Missing `wx_codes` on a routine or special report means no
  significant weather (flags 0, not NaN). Each rule has unit tests.
- `dewpt_spread_c = temp_c − dewpoint_c` (fog precursor).
- 3-hour features over observations with `available_at ∈ (T − 3h, T]`: min visibility, min
  ceiling, max flight category.
- **TAF (P1).** Target time τ = sched_dep (origin) or sched_arr (destination). Use the latest TAF
  with `available_at ≤ T`. Prevailing conditions = the BASE/FM group whose validity covers τ;
  `*_tempo_ifr_*` = 1 if any TEMPO/PROB group covering τ has fltcat ≥ IFR or thunderstorms.

## 7. Congestion (in-scope flights; per-airport deques and schedule indices)
| Feature | Definition (as of T) |
|---|---|
| `o_dep_delay_mean_60m` | mean `dep_delay_minutes` of OUT events at origin in (T−60, T]; NaN if none |
| `o_dep_del15_share_120m` | share of those OUT events in (T−120, T] with del15 |
| `o_departures_60m` | count of OUT events at origin in (T−60, T] |
| `o_sched_deps_next_60m` | scheduled, not cancelled departures from origin with sched_dep in (T, T+60] |
| `o_overdue_deps_now` | flights from origin with sched_dep in (T−120, T] without OUT or CANCELLED by T |
| `d_arr_delay_mean_60m` | mean `arr_delay_min` of IN events at destination in (T−60, T] |
| `d_overdue_arrs_now` | flights to destination with sched_arr in (T−120, T] not yet IN and not known cancelled or diverted by T |
| `d_sched_arrs_next_60m` | scheduled arrivals at destination in (T, T+60] |
P1: compute congestion from all reporting carriers (larger event log) and compare by ablation.

## 8. Historical statistics (batch job `cascade features stats`)
For each month M, use only flights with sched_dep in [M − 12 months, M) whose source event
(`FLIGHT_OUT` for delay rates, `FLIGHT_IN` for padding and turn times) has `available_at` before M.
BTS months from `scope.stats_start` up to `scope.data_start` are ingested for these statistics only:
- `route_del15_rate_12m` (route = carrier|origin|dest), `route_dep_delay_p75_12m`,
  `origin_hour_del15_rate_12m` (origin × local departure hour), `route_padding_min`,
  `origin_min_turn_min`.
- Smoothing: `rate = (k + w·p_parent) / (n + w)` with `w = stats_prior_weight`; parent =
  origin-level rate (then carrier-level). Below `stats_min_count` observations, fall back to parent.
- Snapshots join the stats table of the month containing `snapshot_time`. In a real airline OCC
  actual times are known immediately, so using all prior months is realistic; BTS's publication
  lag only affects *our* data refresh (chapter 07).

## 9. Assembly and schema versioning
- `cascade.features.assemble.assemble_feature_vector(ctx) -> dict[str, float | int | str | None]`
  is the **only** place a feature vector is built (batch, streaming, what-if).
- `cascade.features.schema`: ordered `FEATURES` list with dtype and group,
  `FEATURE_SCHEMA_VERSION = "fs_v1"`, `schema_hash()` = sha256 of names + dtypes + category lists.
- Any feature change bumps the schema version. Models record the version they were trained on;
  serving rejects mismatched requests (HTTP 422).

## 10. Leakage guards (all P0)
1. **Instrumentation:** every state update carries its `available_at`; feature functions receive
   `as_of`; each snapshot stores `max_source_time` (max `available_at` of every record read).
2. **Property test (hypothesis):** random event streams → for every snapshot,
   `max_source_time ≤ snapshot_time`.
3. **Metamorphic "future perturbation" test:** change or delete any event with
   `available_at > snapshot_time` → that snapshot's features are byte-identical.
4. **Column guard:** the training dataset builder fails if a forbidden column (project conventions rule 2)
   or any `y_*` column appears among feature columns.
5. **Split guard:** no `flight_id` in two splits; statistics only from months before M.
6. **Early-departure guard:** drop snapshots with `snapshot_time ≥ act_out_utc`.

## 11. Feast (P0 for the sim project; P1 for live)
- Entities: `airport` (join key `airport`), `route` (`route_key` = `UA|SFO|ORD`),
  `origin_hour` (`origin_hour_key` = `SFO|07`).
- Feature views:
  - `airport_state` (entity airport): the C and D feature groups without prefix (e.g. `vis_sm`,
    `fltcat`, `dep_delay_mean_60m`). PushSource `airport_state_push` with a FileSource batch
    source `data/features/airport_state/*.parquet`; ttl 3 h.
  - `route_stats`, `origin_hour_stats`, `airport_stats` (entity airport: `origin_min_turn_min`):
    FileSource over `data/features/stats/...`; ttl 62 days;
    loaded with `cascade feast materialize --as-of T` (explicit dates, not wall time) after
    `make stats` and `cascade feast export-stats` (project notes, Feast rows).
- Two configs with the same definitions: `feature_store.sim.yaml` (project `cascade_sim`, Redis
  db 0) and `feature_store.live.yaml` (project `cascade_live`, Redis db 1).
  The sim project sets `skip_dedup: true`, so a run replaying an earlier day overwrites the last run.
- Writers: the processor pushes `airport_state` every 15 simulated minutes per airport (batched);
  the live updater (P1) pushes to the live project.
- Readers: dashboard (airport panels), BentoML `/what_if` (origin and destination through join-key
  mapping on feature view projections; check the exact API of the installed Feast version).
- P1 parity check: for 1,000 sampled snapshots, Feast `get_historical_features` on
  `airport_state` equals the engine's values.
