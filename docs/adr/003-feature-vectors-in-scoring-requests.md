# ADR-003: Feature vectors travel inside scoring requests; Feast serves entity lookups

Status: proposed

## Context
A scored flight needs a feature vector, and two places could supply it. The processor has just
assembled one as of `snapshot_time`, with its `max_source_time` (01 §8, 06 §1). The online store,
Feast on Redis, holds airport state and statistics that the dashboard's airport panels and BentoML
`/what_if` read anyway (04 §11, 06 §4). The choice decides which component the point-in-time
guarantee of golden rule 1 rests on for the predictions that monitoring later judges.

## Decision
Planned, to be confirmed when implemented: Feature vectors travel inside scoring requests; Feast
serves entity lookups for UI and what-if.

## Alternatives
To be filled in when implemented.

## Consequences
What the spec already states:
- `ScoringRequest` carries `features`, `feature_schema_version` and `max_source_time` (06 §1), and
  `cascade.predictions` stores the features as JSONB (06 §6).
- A schema version mismatch returns HTTP 422. An unknown category or a missing feature becomes NaN,
  and missing features increment a counter (06 §4).
- `/what_if` builds its features with the same functions, on a synthetic one-leg chain, and names
  the ones that came out NaN in `partial_features` (06 §4).
- The processor pushes `airport_state` to Feast every 15 simulated minutes per airport (04 §11).
- Still open: the `serve` extra has no `redis` package, to be decided at T4.4 and T4.5 with a real
  Feast read (project notes "Deps: Feast and Redis").

The rest: to be filled in when implemented.
