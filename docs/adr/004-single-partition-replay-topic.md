# ADR-004: Single-partition ordered replay topic; partitioned downstream topics

Status: proposed

## Context
The engine applies events in one total order, `(available_at, type_priority, entity_key, event_id)`
(03 §4, 03 §5), and golden rule 5 requires the same inputs to give identical features. Kafka keeps
order only within a partition, so the replay topic's partition count decides whether that order
survives transport. Scoring does not carry that constraint: scorer workers and BentoML workers are
stateless and are where the system scales (00 §7). So the topics need not all make the same choice.

## Decision
Planned, to be confirmed when implemented: Single-partition ordered replay topic (total order,
determinism); partitioned downstream topics.

## Alternatives
- Watermark-based multi-partition streaming: listed as P2 (00 §5), so only with spare time. The
  comparison with this decision: to be filled in when implemented.
- Others: to be filled in when implemented.

## Consequences
What the spec already states:
- `replay.events.v1` has 1 partition. `scoring.requests.v1` and `predictions.v1` have 6, keyed by
  `flight_id` (03 §8).
- One ordered replay partition and one stateful processor are a documented scalability limit (00 §7,
  01 §3).
- Scorer replicas cannot exceed the partitions of `scoring.requests.v1` (06 §2).
- After a restart the processor rebuilds its state by re-reading the run from `start_offset`, and
  deterministic `prediction_id`s keep re-emitted snapshots from creating duplicates (03 §9, 06 §1).

The rest: to be filled in when implemented.
