# ADR-005: Time-based splits; multi-horizon snapshots with horizon as a feature

Status: accepted

## Context
Delay patterns change with seasons, schedules and ATC events (00 §3), and the test window and the
replay both come after the training data (05 §1). Golden rule 6 allows time-based evaluation only,
with all snapshots of one flight in one split. A flight also needs a score at several moments before
departure, horizons 240/180/120/60/30 min (00 §5), which gives up to five time-trigger rows per
flight (04 §3), and the model has to know how far ahead it is predicting (`horizon_min`, 04 §4).

## Decision
Time-based splits; multi-horizon snapshots with horizon as a feature. Implemented in T3.6
(`src/cascade/training/dataset.py`).

## Alternatives
- Random splits: forbidden by golden rule 6.
- One model per horizon: rejected for now; one model with `horizon_min` as a feature shares what
  the horizons have in common, and the evaluation reports every horizon separately anyway.
- One sampling seed for the whole split: rejected; a seed per month (`[seed, year, month]`) keeps a
  month's sample unchanged when other months are added or rebuilt.

## Consequences
What the spec already states:
- Splits go by scheduled departure date: train 2023-01 to 2025-06, valid 2025-07 to 2025-12, test
  2026-01 to 2026-06, with the replay from 2026-07 (05 §1).
- A split guard fails if a `flight_id` appears in two splits (04 §10).
- Training rows are time-trigger snapshots only, with every h=120 row kept and a seeded share of the
  other horizons (04 §3, 05 §1).
- Metrics are always reported per horizon, with 120 min as the primary horizon (04 §3).
- Event-trigger snapshots are scored in simulation and evaluated separately in monitoring (04 §3).

From the first full build (2026-11-07):
- Train 4.40 M rows (1.84 M flights), valid 2.01 M rows (403 k flights), test 2.01 M rows (403 k
  flights); base rates 0.192, 0.194 and 0.178.
- The split, column and point-in-time guards run on the written result; if the split guard fails,
  every written split is removed.
- Test PR-AUC rises as departure approaches for every model that reads live state (M1: 0.526 at
  h=240 to 0.688 at h=30), which is why metrics are never pooled across horizons alone.
