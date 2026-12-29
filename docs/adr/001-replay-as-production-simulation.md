# ADR-001: Replay historical events as the production simulation

Status: proposed

## Context
Streaming, monitoring and retraining need something that behaves like production, but no free public
source of current-day flight data exists (00 §5), and BTS publishes about 7 weeks after month end
(10 §2). The history does record when each thing happened, so every event can carry the moment it
became `available_at`, and all consumers order and filter by that (03 §1). The results depend on it:
golden rule 1 lets a feature as of T use only records with `available_at <= T`.

## Decision
Planned, to be confirmed when implemented: Replay historical events as the production simulation (no
free real-time flight data; availability times preserved).

## Alternatives
- Scoring real flights live: no free public source exists (00 §5), so the live mode (P1) covers
  weather and FAA NAS status and never claims live flight predictions (01 §2).
- Others: to be filled in when implemented.

## Consequences
What the spec already states:
- The replay reproduces information timing, not the operational feedback of a real OCC: decisions
  taken because of predictions would change outcomes (10 §2, item 5).
- Availability times are approximations: gate-out is taken as known when it happens, METAR uses a
  fixed 10-minute latency, and cancellation and diversion times are set conservatively (10 §2,
  item 2).
- P0 supports one active run at a time (03 §7).

The rest: to be filled in when implemented.
