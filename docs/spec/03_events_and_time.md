# 03 — Time, events and replay

## 1. Principles
- `event_time`: when something happened (or when a forecast was issued).
- `available_at`: when the system is allowed to know it. **Every consumer orders and filters by
  `available_at`.**
- Internal timestamps are tz-aware UTC. Local times exist only for display and calendar features.

## 2. BTS time normalization (algorithm)
Per row, with `origin_tz`/`dest_tz` from the airports reference:
1. `sched_dep_local = FlightDate + CRSDepTime` (`2400` → next day 00:00).
2. `sched_dep_utc = localize(sched_dep_local, origin_tz)` with pandas
   `tz_localize(..., nonexistent="shift_forward", ambiguous="NaT")`. Rows that become NaT
   (DST fall-back hour) are dropped and counted in the validation report.
3. `sched_arr_utc = sched_dep_utc + CRSElapsedTime` minutes.
4. If not cancelled: `act_out_utc = sched_dep_utc + DepDelay` minutes (DepDelay is signed).
5. `act_off_utc = act_out_utc + TaxiOut`; `act_on_utc = act_off_utc + AirTime`;
   `act_in_utc = act_on_utc + TaxiIn` (ON/IN null when diverted).
6. Consistency: `|act_in_utc − (sched_arr_utc + ArrDelay)| ≤ 5 min` should hold for ≥ 99.5% of
   arrived rows. Violations get `time_inconsistent = true` (kept, counted, reported).
7. Keep `flight_date_local`; the local scheduled departure hour and weekday come from
   `sched_dep_local`.

Why offsets instead of parsing `DepTime/ArrTime`: local clock times roll over midnight and change
time zone between origin and destination. Minute offsets from the UTC scheduled anchor are
unambiguous. Unit tests must cover: `2400`, a red-eye crossing midnight and time zones,
spring-forward and fall-back days, negative `DepDelay`, cancelled and diverted rows.

## 3. Event envelope
```python
class EventEnvelope(BaseModel):
    schema_version: Literal["1"] = "1"
    event_id: str                 # uuid5, deterministic
    event_type: EventType
    entity_key: str               # tail_number | station | airport | flight_id
    event_time: AwareDatetime     # UTC
    available_at: AwareDatetime   # UTC
    sim_run_id: str | None = None # set by the replay producer
    warmup: bool = False
    payload: dict[str, Any]       # validated against the payload model for event_type
```
| event_type | entity_key | payload (main fields) | event_time | available_at |
|---|---|---|---|---|
| `FLIGHT_SCHEDULED` | tail (or flight_id if tail missing) | flight_id, carrier, flight_number, tail_number, origin, dest, sched_dep_utc, sched_arr_utc, sched_block_min, distance_mi, flight_date_local | sched_dep − lead | sched_dep − `schedule_lead_hours` |
| `FLIGHT_OUT` | tail | flight_id, origin, dest, act_out_utc, dep_delay_min, dep_delay_minutes, del15 | act_out | act_out |
| `FLIGHT_OFF` | tail | flight_id, act_off_utc | act_off | act_off |
| `FLIGHT_ON` | tail | flight_id, act_on_utc | act_on | act_on |
| `FLIGHT_IN` | tail | flight_id, origin, dest, act_in_utc, arr_delay_min | act_in | act_in |
| `FLIGHT_CANCELLED` | tail / flight_id | flight_id, cancellation_code | sched_dep | sched_dep (`cancel_known_at`) |
| `FLIGHT_DIVERTED` | tail | flight_id | sched_arr | sched_arr (`divert_known_at`) |
| `METAR_OBSERVED` | station (IATA) | normalized METAR fields | obs_time | obs_time + `metar_latency_min` |
| `TAF_ISSUED` (P1) | station (IATA) | station, issue_time, is_amendment, groups[] | issue_time | issue_time + `taf_latency_min` |
| `CLOCK_TICK` | `clock` | sim_time | sim_time | sim_time (replay only, not stored) |
| `RUN_START` / `RUN_END` | sim_run_id | window, speed, config_hash, status | — | first / last of run |

Diverted flights emit OUT and OFF (they happened) and then `FLIGHT_DIVERTED`; no ON/IN.

## 4. Unified event log
- Built per month from processed flights and METAR (TAF in P1). The partition is the
  **available_at month**, so schedule events of flights early in month M can live in M−1.
- Total order (sort key): `(available_at, type_priority, entity_key, event_id)` with priority
  `RUN_START 0, METAR_OBSERVED 1, TAF_ISSUED 2, FLIGHT_SCHEDULED 3, FLIGHT_CANCELLED 4,
  FLIGHT_OUT 5, FLIGHT_OFF 6, FLIGHT_ON 7, FLIGHT_IN 8, FLIGHT_DIVERTED 9, CLOCK_TICK 10,
  RUN_END 11`.
- File: `data/events/{YYYY-MM}.parquet` with typed common columns (`event_id, event_type,
  entity_key, event_time, available_at, flight_id, station`) plus `payload_json`.
- Determinism test: building the same month twice yields identical content hashes.

## 5. Processing semantics (shared by batch backfill and streaming)
The engine consumes events grouped by distinct `available_at` value `t`, in increasing order:
1. Fire pending triggers with `trigger_time < t` (their state already contains everything
   available at or before `trigger_time`).
2. Apply all events of group `t` in sort-key order.
3. Fire triggers with `trigger_time == t`, plus the event-triggers created in step 2
   (their `snapshot_time = t`).
`CLOCK_TICK` events are empty groups that advance time so triggers fire even when no data arrives.
Triggers fire in order `(snapshot_time, flight_id, trigger)`.

**Time triggers.** On `FLIGHT_SCHEDULED`, register `sched_dep − h` for every
`h ∈ prediction.horizons_min` (`trigger = "time:h{h}"`). In replay, triggers before the run's
`sim_start` are suppressed (warm-up only builds state).

**Event triggers (cascade re-scoring).**
- After `FLIGHT_OUT`, `FLIGHT_IN` or `FLIGHT_CANCELLED` of leg j on tail X: re-score every later
  leg of X with `sched_dep ∈ (t, t + cascade_lookahead_hours]` and
  `0 ≤ minutes_to_sched_dep ≤ scoring_window_min`. Triggers: `event:inbound_out`,
  `event:inbound_in`, `event:inbound_cancelled`.
- If `prediction.metar_retrigger = fltcat_change` and a station's flight category changes:
  re-score flights departing that station inside the scoring window (`event:metar_fltcat`).

**Lifecycle.** A flight's pending triggers are dropped when its `FLIGHT_OUT` or
`FLIGHT_CANCELLED` is applied. Flights are never scored after scheduled departure.

## 6. Bus abstraction
```python
class EventBus(Protocol):
    def publish(self, topic: str, key: str, value: bytes, headers: dict[str, str]) -> None: ...
    def consume(self, topics: list[str], group: str) -> Iterator[Message]: ...
```
Implementations: `InMemoryBus` (tests, batch, parity) and `KafkaBus` (confluent-kafka). The
engine never imports Kafka directly.

## 7. Replay producer
`cascade replay run --start 2026-07-15T00:00Z --end 2026-07-17T00:00Z --speed 300
[--run-id ID] [--max-speed] [--drop-metar SFO,EWR]`
1. Insert a `sim_runs` row (`status=starting`, start offset, champion version, config hash).
2. Publish `RUN_START`.
3. Publish warm-up events (`available_at ∈ [start − warmup_hours, start)`) as fast as possible,
   with `warmup=true`.
4. Pace the rest: publish an event when `available_at ≤ sim_now`, where
   `sim_now = start + (wall_now − wall_start) × speed`. Interleave `CLOCK_TICK` every
   `clock_tick_min` simulated minutes.
5. Publish `RUN_END`; set `status=finished`. On SIGINT publish `RUN_END(status=aborted)`.
- Kafka: key = `entity_key`; headers `sim_run_id, event_type, available_at_ms`; producer config
  `enable.idempotence=true, acks=all, linger.ms=20, compression.type=zstd`.
- `--max-speed` disables pacing (used for batch-through-Kafka parity tests).
- `--drop-metar` removes METAR events of the listed stations (drill B, chapter 07 §8).
- P0 supports one active run at a time; services ignore events of other `sim_run_id`s.

## 8. Kafka topics
| Topic | Partitions | Key | Value | Producer → consumers |
|---|---|---|---|---|
| `replay.events.v1` | 1 (total order, ADR-004) | entity_key | EventEnvelope JSON | replay → processor, label-sink |
| `scoring.requests.v1` | 6 | flight_id | ScoringRequest JSON | processor → scorer |
| `predictions.v1` | 6 | flight_id | Prediction JSON | scorer → (dashboard/analytics) |
| `dlq.v1` | 1 | original key | DeadLetter JSON (topic, offset, error, payload) | any → humans |
| `live.metar.v1` (P1) | 3 | station | normalized METAR JSON | live poller → live updater |
| `live.nas.v1` (P1) | 1 | airport | NasEvent JSON | NAS poller → live updater |
Topics are created by `cascade kafka create-topics` from config (auto-create disabled).
Consumer groups: `cascade-processor`, `cascade-scorer`, `cascade-label-sink`.

## 9. Sim runs
`cascade.sim_runs(sim_run_id, sim_start, sim_end, speed, status, start_offset, champion_version,
config_hash, created_at, notes)`. IDs look like `sim-20261205-a1b2c3`. The processor rebuilds
its state after a restart by re-reading the run from `start_offset`. Downstream writes are
idempotent (deterministic `prediction_id`), so re-emitted snapshots create no duplicates.
