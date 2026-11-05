# ADR-011: BentoML loads models from the MLflow alias at runtime

Status: proposed

## Context
Serving has to follow model changes made elsewhere: a promotion moves the `champion` alias in
MLflow, a rollback has to reach BentoML within 60 s (07 §6), and shadow scoring needs the
`challenger` alias loaded beside it (06 §4). An image with one model baked in would never change
after it is built, and a model read from the registry can change without a rebuild. The spec names
this trade-off as immutability vs fast promotion (00 §8).

## Decision
Planned, to be confirmed when implemented: BentoML loads models from the MLflow alias at runtime
(hot swap) instead of baking one model into the image; trade-off: immutability vs fast promotion.

## Alternatives
- Baking one model into the image: the immutable side of the trade-off named above (00 §8). The
  detailed comparison: to be filled in when implemented.

## Consequences
What the spec already states:
- `ModelManager` polls the aliases every 60 s, loads a new version in the background and swaps the
  reference atomically. A failed load keeps the old model and increments
  `cascade_model_load_failures_total` (06 §4).
- The container needs MLflow and MinIO connection settings through the environment (06 §4).
- `/model_info` shows the loaded versions and the schema hash (06 §4).
- To re-check: registry aliases have not been exercised with MLflow's job runner off, which T1.6 and
  T5.5 must do (project notes "Infra: MLflow memory").

The rest: to be filled in when implemented.
