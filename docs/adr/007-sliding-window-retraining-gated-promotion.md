# ADR-007: Stateless sliding-window retraining with gated promotion

Status: proposed

## Context
Delay patterns change (00 §3), so the model has to be refreshed, and the question is on what signal
and with what safeguard. Two automatic signals exist: a new BTS month, published about 7 weeks after
month end (10 §2), and a PerformanceDrop alert from delayed labels during a simulation (07 §5,
07 §6). A retrain during a simulation may only see data available at its cutoff, since point-in-time
applies to training too (07 §6). The platform team needs retraining without surprises (00 §2), so a
new model goes live only through an explicit gate (07 §6).

## Decision
Planned, to be confirmed when implemented: Stateless sliding-window retraining (monthly +
alert-triggered) with gated promotion.

## Alternatives
- Retraining automatically on feature drift: rejected. Weather drifts every day by nature, and
  retraining on every stormy afternoon would churn models without improving them. Feature drift is
  an early warning; a performance drop measured with labels is the retraining signal (07 §5).
- Others: to be filled in when implemented.

## Consequences
What the spec already states:
- Each retrain uses a window of `retrain_window_months` ending at the cutoff, with the champion's
  hyperparameters. Tuning happens only on scheduled monthly runs (07 §6).
- The holdout is the last complete month before the cutoff, excluded from training (07 §6).
- The gate requires all of: a PR-AUC gain of at least `promotion.min_gain`, no slice dropping by
  more than `max_slice_regression`, ECE at most `max_ece`, and a schema compatible with serving
  (07 §6).
- A pass moves `champion` to the new version. A failure leaves it as `challenger`, still scoring in
  shadow (07 §6).
- Rollback moves `champion` back to `previous`, and BentoML picks it up within 60 s (07 §6).
- "New month" retraining reflects data publication, not operational latency (10 §2, item 6).

The rest: to be filled in when implemented.
