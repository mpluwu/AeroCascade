# ADR-001: Replay historical events as the production simulation

Status: accepted

## Context
Streaming, monitoring and retraining need something that behaves like production, but no free public
source of current-day flight data exists (00 §5), and BTS publishes about 7 weeks after month end
(10 §2). The history does record when each thing happened, so every event can carry the moment it
became `available_at`, and all consumers order and filter by that (03 §1). The results depend on it:
golden rule 1 lets a feature as of T use only records with `available_at <= T`.

## Decision
Replay historical events as the production simulation (no free real-time flight data; availability
times preserved). A producer publishes the event log to Kafka in the order of `available_at`, paced by
a simulated clock; everything behind Kafka is the real service.

## Alternatives
- Scoring real flights live: no free public source exists (00 §5), so the live mode (P1) covers
  weather and FAA NAS status and never claims live flight predictions (01 §2).
- Batch evaluation only: cheaper, but it would leave streaming, serving, monitoring and retraining
  untested, and these are the point of the project.
- Synthetic events: free of gaps, but results on made-up delays would say nothing about real ones. They
  are used in software tests only.

## Consequences
What the spec already states:
- The replay reproduces information timing, not the operational feedback of a real OCC: decisions
  taken because of predictions would change outcomes (10 §2, item 5).
- Availability times are approximations: gate-out is taken as known when it happens, METAR uses a
  fixed 10-minute latency, and cancellation and diversion times are set conservatively (10 §2,
  item 2).
- P0 supports one active run at a time (03 §7).

From the implementation:
- The same day can be replayed as often as needed, which made the parity check (14,857 of 14,857
  predictions), the restart test and the four drills possible.
- A run first publishes the 48 hours before its start, so the engine does not begin empty. No score is
  made in this warm-up.
- The live mode of the specification (live weather and FAA status) was not built. The system has never
  scored a real live flight.
