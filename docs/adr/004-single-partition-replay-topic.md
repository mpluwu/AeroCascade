# ADR-004: Single-partition ordered replay topic; partitioned downstream topics

Status: accepted

## Context
The engine applies events in one total order, `(available_at, type_priority, entity_key, event_id)`
(03 §4, 03 §5), and golden rule 5 requires the same inputs to give identical features. Kafka keeps
order only within a partition, so the replay topic's partition count decides whether that order
survives transport. Scoring does not carry that constraint: scorer workers and BentoML workers are
stateless and are where the system scales (00 §7). So the topics need not all make the same choice.

## Decision
Single-partition ordered replay topic (total order, determinism); partitioned downstream topics.

## Alternatives
- Watermark-based multi-partition streaming (P2 in 00 §5): it would scale out, but the processor would
  have to wait for late partitions and merge them, and results would depend on that waiting time. Not
  worth it for one airline.
- Partitions by tail number: keeps each aircraft's chain in order, but airport congestion needs the
  flights of all aircraft at an airport.
- Partitions by airport: the opposite problem, since an aircraft's chain crosses airports.

## Consequences
What the spec already states:
- `replay.events.v1` has 1 partition. `scoring.requests.v1` and `predictions.v1` have 6, keyed by
  `flight_id` (03 §8).
- One ordered replay partition and one stateful processor are a documented scalability limit (00 §7,
  01 §3).
- Scorer replicas cannot exceed the partitions of `scoring.requests.v1` (06 §2).
- After a restart the processor rebuilds its state by re-reading the run from `start_offset`, and
  deterministic `prediction_id`s keep re-emitted snapshots from creating duplicates (03 §9, 06 §1).

From the implementation:
- One processor replays a full day of the airline at 600 times real speed, in 2 min 24 s, so the single
  partition is far from being the bottleneck here.
- Killing the processor and the scorer during a run lost and doubled nothing: 5,546 of 5,546 predictions
  were correct.
- More airlines could each get their own topic and processor, because airlines do not share aircraft.
  Congestion at shared airports would then need a separate step that combines them.
