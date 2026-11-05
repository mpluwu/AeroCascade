# ADR-002: One feature engine for batch and streaming

Status: proposed

## Context
The same features are needed in three places: batch backfill for training, the streaming processor
for scoring, and the what-if API (project conventions golden rule 4, 04 §9). A feature computed differently in
any of them means a model is served inputs it was not trained on. 00 §4 therefore targets exact
batch vs streaming parity on fixture days, and 03 §5 defines one processing semantics for both
modes. The engine is pure Python with in-memory state (01 §3) and reaches events through a bus
protocol, so it never imports Kafka (03 §6).

## Decision
Planned, to be confirmed when implemented: One feature engine for batch and streaming; parity beats
convenience.

## Alternatives
To be filled in when implemented.

## Consequences
What the spec already states:
- `assemble_feature_vector` is the only place a feature vector is built (04 §9).
- A parity test runs batch backfill against the streaming engine over `InMemoryBus` with replay
  ordering, and expects identical features and triggers (08 §7).
- A feature must not depend on how much history the engine holds, which is why
  `rotation.chain_lookback_hours` bounds the upstream features and `replay.warmup_hours` is 48
  (04 §5, project notes "Features: chains and warm-up").

The rest: to be filled in when implemented.
