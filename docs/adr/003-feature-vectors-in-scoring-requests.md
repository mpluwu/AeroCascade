# ADR-003: Feature vectors travel inside scoring requests; Feast serves entity lookups

Status: accepted

## Context
A scored flight needs a feature vector, and two places could supply it. The processor has just
assembled one as of `snapshot_time`, with its `max_source_time` (01 §8, 06 §1). The online store,
Feast on Redis, holds airport state and statistics that the dashboard's airport panels and BentoML
`/what_if` read anyway (04 §11, 06 §4). The choice decides which component the point-in-time
guarantee of golden rule 1 rests on for the predictions that monitoring later judges.

## Decision
Feature vectors travel inside scoring requests; Feast serves entity lookups for UI and what-if.
The processor's `ScoringRequest` carries the whole vector and its `max_source_time` (T1.8); Feast
holds `airport_state` and the statistics views, read by `/what_if` and the dashboard (T4.5, T4.4).

## Alternatives
- The scorer or BentoML reads features from Feast by entity key: the online store holds only the
  latest value per key, so a request scored a few seconds late, or replayed after a crash, would
  read newer state than its snapshot time and break the point-in-time rule silently.
- Feast as the processor's source of statistics: rejected for the same reason; the processor reads
  the monthly Parquet tables, the same files as the backfill (ADR-002).
- No Feast at all, with the dashboard reading the latest stored features: it would show airports only
  through the flights scored there, and what-if would have no airport state for a flight that
  does not exist.

## Consequences
What the spec already states:
- `ScoringRequest` carries `features`, `feature_schema_version` and `max_source_time` (06 §1), and
  `cascade.predictions` stores the features as JSONB (06 §6).
- A schema version mismatch returns HTTP 422. An unknown category or a missing feature becomes NaN,
  and missing features increment a counter (06 §4).
- `/what_if` builds its features with the same functions, on a synthetic one-leg chain, and names
  the ones that came out NaN in `partial_features` (06 §4).
- The processor pushes `airport_state` to Feast every 15 simulated minutes per airport (04 §11).

From the implementation (T4.1 to T4.4, 2026-11-08):
- The vector stored with each prediction is exactly what the engine built: through Kafka and
  Postgres JSONB, 3,029 of 3,029 stored vectors equal the batch snapshots (T4.2).
- `/what_if` fills weather and congestion from `airport_state` (at most one push interval old) and
  builds the rest with the engine's functions; what Feast could not supply is listed in
  `partial_features`.
- The `serve` extra gained `redis` (already locked, 7.4.1) for Feast's online store.
- The price: requests are larger (70 values each) and Feast is one more store to keep loaded; a
  Feast outage costs the dashboard and what-if, never a score.
