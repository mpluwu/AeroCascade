# 06 — Streaming services and model serving

## 1. Processor — `cascade stream processor`
- Consumes `replay.events.v1` (group `cascade-processor`) from the active run's `start_offset`.
- Runs the shared engine (chapter 03 §5) through `KafkaBus`; publishes `ScoringRequest` messages
  to `scoring.requests.v1` (key `flight_id`); pushes `airport_state` to Feast `cascade_sim` every
  15 simulated minutes per airport (batched).
- Commits offsets after publishing (at-least-once). Restart = rebuild state from `start_offset`
  and re-emit; downstream sinks are idempotent. While rebuilding up to the group's committed
  offset nothing is published, pushed or committed (that output was delivered before the commit).
- Processes the newest run: while it is active, and after it ended if the committed offset is short
  of the run's `end_offset` (written by the replay after `RUN_END`), so a processor that was down
  catches up. A newer run supersedes one that never got its `RUN_END`.
- A failed Feast push is counted (`cascade_feast_push_failures_total`) and logged; scoring goes on.
- Exposes `/healthz` and Prometheus metrics on :8001 (chapter 07 §2).

```python
class ScoringRequest(BaseModel):
    request_id: str                 # uuid5 base (without model fields)
    sim_run_id: str
    flight_id: str
    snapshot_time: AwareDatetime
    trigger: str                    # "time:h120", "event:inbound_out", ...
    horizon_min: int
    feature_schema_version: str
    features: dict[str, float | int | str | None]
    meta: dict[str, str]            # origin, dest, tail_number, sched_dep_utc
    max_source_time: AwareDatetime
```

## 2. Scorer worker — `cascade stream scorer`
- Consumer group `cascade-scorer`; can run N replicas (N ≤ partitions of `scoring.requests.v1`).
- Micro-batches up to `scorer.max_batch` requests or `scorer.max_wait_ms`, then calls BentoML
  `/score` with httpx (keep-alive, timeout, `scorer.max_retries` with backoff).
- Writes `predictions.v1` and `cascade.predictions` (batched insert, `ON CONFLICT DO NOTHING`).
  Shadow results become extra rows with `is_shadow = true`.
- Persistent failures go to `dlq.v1` with the error and payload. Metrics and `/healthz` on :8002.
- After `scorer.pause_after_failed_batches` (default 1) batches in a row fail every retry, the
  scorer pauses consumption and holds the batch, retrying every `scorer.pause_probe_s`; a held batch
  that still fails while BentoML's `/readyz` answers is dead-lettered and consumption resumes.
- When Postgres is unreachable, scored batches wait in memory (up to `scorer.max_buffered_batches`),
  then consumption pauses; offsets are committed only once the buffer is empty.

## 3. Label sink — `cascade stream label-sink`
Consumes `replay.events.v1` (group `cascade-label-sink`):
`FLIGHT_SCHEDULED` → upsert `cascade.flights`; `FLIGHT_OUT` → upsert `cascade.labels`
(`label_available_at = available_at`); `FLIGHT_CANCELLED`/`FLIGHT_DIVERTED` → flags.
Labels therefore arrive with their natural delay.

## 4. BentoML service — `cascade.serving.service:CascadeScorer`
Illustrative shape (verify decorators/signatures against the installed BentoML 1.4.x):
```python
@bentoml.service(resources={"cpu": "2"}, traffic={"timeout": 10})
class CascadeScorer:
    def __init__(self) -> None:
        self.models = ModelManager.from_settings()   # loads @champion (+ @challenger)

    @bentoml.api
    def score(self, requests: list[ScoreRequest]) -> list[ScoreResponse]: ...

    @bentoml.api
    def explain(self, request: ScoreRequest, top_k: int = 5) -> Explanation: ...

    @bentoml.api
    def what_if(self, request: WhatIfRequest) -> WhatIfResponse: ...

    @bentoml.api
    def airport_state(self, airports: list[str], mode: str = "sim") -> list[AirportStateOut]: ...

    @bentoml.api
    def model_info(self) -> ModelInfo: ...
```
BentoML provides `/healthz`, `/livez`, `/readyz` and `/metrics`.

**Schemas (`cascade.serving.schemas`)**
- `ScoreRequest`: `request_id, flight_id, feature_schema_version, features, horizon_min,
  sim_run_id?`.
- `ScoreResponse`: `request_id, flight_id, p_del15, delay_q50_min, delay_q90_min, model_name,
  model_version, model_alias, feature_schema_version, served_at, shadow?: {model_version,
  p_del15, delay_q50_min, delay_q90_min}`.
- `Explanation`: `flight_id, base_value, contributions: [{feature, value, contribution}]`.
- `WhatIfRequest`: `mode (sim|live), carrier, origin, dest, sched_dep_local, sched_block_min,
  inbound: {status, dep_delay_min?, arr_delay_min?, sched_arr_utc?, sched_dep_utc?}?, as_of?`.
  In sim mode `as_of` defaults to the latest pushed airport state (the sim clock rounded down to
  `feast.push_interval_min`); the horizon must lie in `[0, scoring_window_min]`, else 422.
- `WhatIfResponse`: score fields + `as_of`, `state_as_of` (per airport), `horizon_min`,
  `features_used` + `partial_features` (names that were NaN, e.g. congestion in live mode).
- `Explanation` also carries a plain-language `label` per contribution
  (`cascade.features.labels`), the `model_version` and `space: log_odds`.

**Rules**
- Schema version mismatch → HTTP 422. Unknown category → NaN. Missing features → NaN and
  `cascade_missing_features_total{feature}` increments.
- `what_if` builds features with the same `assemble_feature_vector` and propagation functions
  (synthetic one-leg chain from the request), reading airport state and stats from Feast.
- **ModelManager:** polls the MLflow aliases every 60 s, loads a new version in the background,
  then swaps the reference atomically. A failed load keeps the old model and increments
  `cascade_model_load_failures_total`. `/model_info` shows loaded versions and the schema hash.
- **Shadow:** when the `challenger` alias exists and `scorer.shadow` is true, score both models;
  return champion results plus `shadow`.
- **Batching:** P0 uses client-side micro-batching in the scorer. P1 benchmarks server-side
  adaptive batching (`@bentoml.api(batchable=True)`) against it and records the result as an ADR
  and a report asset.
- **Packaging:** `bentoml.images.Image(python_version="3.11")` with the `[serve]` extra;
  `bentoml build` + `bentoml containerize` (needs docker buildx). Fallback
  the app image built with `EXTRAS=serve` (`cascade-app:serve`, T1.8) running
  `bentoml serve cascade.serving.service:CascadeScorer --port 3000`. In use since T1.8: it installs
  from `uv.lock`; the BentoML image route is a decision for the team (project notes).
- Models load from the registry at runtime (ADR-011), so the container needs MLflow and MinIO
  connection settings via env.

## 5. Latency budget and load test — `scripts/load_test.py`
Async httpx scenarios: (a) single requests at 50 rps, (b) batches of 64 at 10 rps, (c) batches of
256 at 2 rps; 60 s each after a 10 s warm-up. Report p50/p90/p99 latency, throughput and error
rate to `reports/assets/latency.json` plus a chart. Target: p99 ≤ 150 ms for batches ≤ 64 on a
laptop. Measure honestly and report what you get.

## 6. Postgres DDL (`infra/sql/`)
`000_databases.sql` (runs against the default DB): `CREATE DATABASE mlflow; CREATE DATABASE airflow;`
`001_cascade.sql` (runs in DB `cascade`):
```sql
CREATE SCHEMA IF NOT EXISTS cascade;

CREATE TABLE IF NOT EXISTS cascade.sim_runs (
  sim_run_id TEXT PRIMARY KEY, sim_start TIMESTAMPTZ NOT NULL, sim_end TIMESTAMPTZ,
  speed DOUBLE PRECISION, status TEXT NOT NULL, start_offset BIGINT,
  champion_version TEXT, config_hash TEXT, notes TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());

CREATE TABLE IF NOT EXISTS cascade.flights (
  sim_run_id TEXT NOT NULL, flight_id TEXT NOT NULL, carrier TEXT, flight_number TEXT,
  tail_number TEXT, origin TEXT, dest TEXT, sched_dep_utc TIMESTAMPTZ, sched_arr_utc TIMESTAMPTZ,
  PRIMARY KEY (sim_run_id, flight_id));

CREATE TABLE IF NOT EXISTS cascade.predictions (
  prediction_id UUID PRIMARY KEY, sim_run_id TEXT NOT NULL, flight_id TEXT NOT NULL,
  snapshot_time TIMESTAMPTZ NOT NULL, horizon_min INT NOT NULL, trigger TEXT NOT NULL,
  model_name TEXT NOT NULL, model_version TEXT NOT NULL, model_alias TEXT NOT NULL,
  is_shadow BOOLEAN NOT NULL DEFAULT false,
  p_del15 REAL, delay_q50_min REAL, delay_q90_min REAL,
  feature_schema_version TEXT NOT NULL, features JSONB, max_source_time TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE INDEX IF NOT EXISTS ix_pred_run_time ON cascade.predictions (sim_run_id, snapshot_time);
CREATE INDEX IF NOT EXISTS ix_pred_run_flight ON cascade.predictions (sim_run_id, flight_id);

CREATE TABLE IF NOT EXISTS cascade.labels (
  sim_run_id TEXT NOT NULL, flight_id TEXT NOT NULL, act_out_utc TIMESTAMPTZ,
  dep_delay_minutes REAL, del15 BOOLEAN, cancelled BOOLEAN NOT NULL DEFAULT false,
  diverted BOOLEAN NOT NULL DEFAULT false, label_available_at TIMESTAMPTZ,
  PRIMARY KEY (sim_run_id, flight_id));

CREATE TABLE IF NOT EXISTS cascade.monitoring_metrics (
  id BIGSERIAL PRIMARY KEY, sim_run_id TEXT, window_start TIMESTAMPTZ, window_end TIMESTAMPTZ,
  metric TEXT NOT NULL, slice TEXT NOT NULL DEFAULT 'all', model_version TEXT, model_alias TEXT,
  value DOUBLE PRECISION, computed_at TIMESTAMPTZ NOT NULL DEFAULT now());

CREATE TABLE IF NOT EXISTS cascade.drift_reports (
  id BIGSERIAL PRIMARY KEY, sim_run_id TEXT, window_start TIMESTAMPTZ, window_end TIMESTAMPTZ,
  model_version TEXT, share_drifted DOUBLE PRECISION, drifted_features JSONB,
  report_uri TEXT, computed_at TIMESTAMPTZ NOT NULL DEFAULT now());

CREATE TABLE IF NOT EXISTS cascade.alerts (
  id BIGSERIAL PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  severity TEXT NOT NULL, rule TEXT NOT NULL, sim_run_id TEXT, message TEXT,
  payload JSONB, action TEXT, acknowledged BOOLEAN NOT NULL DEFAULT false);

-- P1
CREATE TABLE IF NOT EXISTS cascade.nas_events (
  id BIGSERIAL PRIMARY KEY, observed_at TIMESTAMPTZ NOT NULL, feed_update_time TEXT,
  airport TEXT, event_type TEXT NOT NULL, reason TEXT, avg_delay_min REAL, max_delay_min REAL,
  details JSONB, raw_ref TEXT);
CREATE TABLE IF NOT EXISTS cascade.live_metar (
  station_iata TEXT NOT NULL, obs_time_utc TIMESTAMPTZ NOT NULL, fltcat SMALLINT,
  vis_sm REAL, ceiling_ft REAL, wind_kt REAL, gust_kt REAL, wx_codes TEXT, raw_metar TEXT,
  PRIMARY KEY (station_iata, obs_time_utc));
```

## 7. Failure handling
| Failure | Behaviour |
|---|---|
| Kafka unavailable | services retry with backoff; `/readyz` false; no data loss (offsets not committed) |
| BentoML down or slow | scorer retries, then holds the batch and pauses consumption until it scores (earlier failed batches, if `pause_after_failed_batches` > 1, go to the DLQ); a batch that fails while the service is ready goes to the DLQ |
| Postgres down | scorer buffers up to `max_buffered_batches` (10) scored batches, then pauses consumption; nothing is committed until they are written |
| Malformed event / failed schema validation | DLQ with reason; processing continues |
| Model load failure | keep previous model; alert metric |
| Stale or missing METAR | weather features NaN; data-quality metric and alert (chapter 07) |
| Processor crash | restart rebuilds state from `start_offset`; idempotent sinks prevent duplicates |

## 8. Live pollers (P1)
- `cascade live metar`: every `live.metar_poll_s`, download the AWC METAR cache → normalize →
  `live.metar.v1` → live updater → Feast `cascade_live` + `cascade.live_metar`.
- `cascade live nas`: every `http.nas_poll_s`, fetch NAS status → raw gzip archive + parsed
  `cascade.nas_events` + `live.nas.v1`.
- The dashboard live panel shows hub weather, flight categories and active NAS programs. NAS is
  displayed as context; it does not change model scores (ADR-009).

## 9. Security basics
Optional `X-API-Key` header for `what_if` and admin endpoints (P1, key from env). CORS off. Ports
bound to localhost. No personal data anywhere in payloads or logs.
