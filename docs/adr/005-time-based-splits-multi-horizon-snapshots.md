# ADR-005: Time-based splits; multi-horizon snapshots with horizon as a feature

Status: proposed

## Context
Delay patterns change with seasons, schedules and ATC events (00 §3), and the test window and the
replay both come after the training data (05 §1). Golden rule 6 allows time-based evaluation only,
with all snapshots of one flight in one split. A flight also needs a score at several moments before
departure, horizons 240/180/120/60/30 min (00 §5), which gives up to five time-trigger rows per
flight (04 §3), and the model has to know how far ahead it is predicting (`horizon_min`, 04 §4).

## Decision
Planned, to be confirmed when implemented: Time-based splits; multi-horizon snapshots with horizon
as a feature.

## Alternatives
- Random splits: forbidden by golden rule 6.
- Others: to be filled in when implemented.

## Consequences
What the spec already states:
- Splits go by scheduled departure date: train 2023-01 to 2025-06, valid 2025-07 to 2025-12, test
  2026-01 to 2026-06, with the replay from 2026-07 (05 §1).
- A split guard fails if a `flight_id` appears in two splits (04 §10).
- Training rows are time-trigger snapshots only, with every h=120 row kept and a seeded share of the
  other horizons (04 §3, 05 §1).
- Metrics are always reported per horizon, with 120 min as the primary horizon (04 §3).
- Event-trigger snapshots are scored in simulation and evaluated separately in monitoring (04 §3).

The rest: to be filled in when implemented.
