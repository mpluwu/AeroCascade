# ADR-002: One feature engine for batch and streaming

Status: accepted

## Context
The same features are needed in three places: batch backfill for training, the streaming processor
for scoring, and the what-if API (project conventions golden rule 4, 04 §9). A feature computed differently in
any of them means a model is served inputs it was not trained on. 00 §4 therefore targets exact
batch vs streaming parity on fixture days, and 03 §5 defines one processing semantics for both
modes. The engine is pure Python with in-memory state (01 §3) and reaches events through a bus
protocol, so it never imports Kafka (03 §6).

## Decision
One feature engine for batch and streaming; parity beats convenience. `cascade.features.engine`
is fed from Parquet by the backfill (T1.5, T3.5) and from Kafka by the processor (T1.8, T4.1); the
what-if API calls the same `assemble_feature_vector`, chain rule and statistics class (T4.4).

## Alternatives
- A SQL or DuckDB batch pipeline with a separate streaming implementation: faster to backfill, but
  two implementations of every window and of the point-in-time rule, which is exactly the drift
  this project is about avoiding.
- A stream-processing framework (Flink, Faust) for both: one engine, but a JVM or an extra service
  for a single-node project, and a batch backfill through it would be slower than reading Parquet.
- Feast on-demand transformations as the shared code: they cover per-row transforms, not the
  stateful rotation and queue logic.

## Consequences
What the spec already states:
- `assemble_feature_vector` is the only place a feature vector is built (04 §9).
- A parity test runs batch backfill against the streaming engine over `InMemoryBus` with replay
  ordering, and expects identical features and triggers (08 §7).
- A feature must not depend on how much history the engine holds, which is why
  `rotation.chain_lookback_hours` bounds the upstream features and `replay.warmup_hours` is 48
  (04 §5, project notes "Features: chains and warm-up").

From the implementation (T4.2, 2026-11-08):
- Parity is checked on every feature, exactly: `cascade.stream.parity` compares keys, all 70
  features and `max_source_time`. On the fixture world (unit tests, and `make smoke` in CI) and on a
  real 6-hour replay through Kafka and Postgres (3,029 of 3,029 snapshots, 0 differences).
- Airport state for Feast is computed by the same weather and congestion functions as a snapshot,
  so the value the dashboard shows for SFO at T is the `o_*` value a flight leaving SFO at T reads.
- The price: the backfill runs at the engine's speed (18.5 M snapshots in 14 minutes with 4
  workers), and every engine change reruns the DVC stage. Restart rebuilds state from the run's
  start offset, since the state lives only in memory.
