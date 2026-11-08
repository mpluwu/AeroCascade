# ADR-011: BentoML loads models from the MLflow alias at runtime

Status: accepted

## Context
Serving has to follow model changes made elsewhere: a promotion moves the `champion` alias in
MLflow, a rollback has to reach BentoML within 60 s (07 §6), and shadow scoring needs the
`challenger` alias loaded beside it (06 §4). An image with one model baked in would never change
after it is built, and a model read from the registry can change without a rebuild. The spec names
this trade-off as immutability vs fast promotion (00 §8).

## Decision
BentoML loads models from the MLflow alias at runtime (hot swap) instead of baking one model into
the image; trade-off: immutability vs fast promotion. `cascade.serving.model_manager.ModelManager`
resolves each alias to a version, loads that version by number and swaps it in under a lock; a
daemon thread repeats this every `serving.alias_poll_s` (60 s).

## Alternatives
- Baking one model into the image (`bentoml build` with the model as a Bento model): every
  prediction is reproducible from the image tag alone, but a promotion or a rollback means a
  build and a redeploy, minutes instead of seconds, and shadow scoring needs a second image.
- A webhook from the registry to the service on alias change: faster than polling, but MLflow
  3.18's open-source server has no such hook, and a missed call would leave serving stale.

## Consequences
What the spec already states:
- `ModelManager` polls the aliases every 60 s, loads a new version in the background and swaps the
  reference atomically. A failed load keeps the old model and increments
  `cascade_model_load_failures_total` (06 §4).
- The container needs MLflow and MinIO connection settings through the environment (06 §4).
- `/model_info` shows the loaded versions and the schema hash (06 §4).

From the implementation (T1.7, T4.4):
- Registry aliases work with MLflow's job runner off (checked at T1.6).
- A missing alias is not a failure: `challenger` exists only between a retraining and its gate, so
  its model is unloaded when the alias goes. On the stack, setting `challenger` loaded it within
  about 25 s and shadow scores appeared; removing it unloaded it within about 50 s.
- Immutability is kept by the record instead of the image: every prediction stores the model
  version and alias that produced it (06 §6), and `prediction_id` includes both.
- Shadow scoring cannot change the champion's answer: a challenger failure costs only the shadow,
  counted in `cascade_shadow_failures_total`.
- Version 3 showed the risk of the trade-off: a registered version that cannot serve requests is
  only found once it is loaded (T3.9). Since then a unit test trains on float32 splits and scores a
  request-shaped frame through the logged model (`tests/unit/test_m1.py`); the gate itself does not
  call the service.
