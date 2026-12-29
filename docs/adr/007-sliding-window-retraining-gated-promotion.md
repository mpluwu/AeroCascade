# ADR-007: Stateless sliding-window retraining with gated promotion

Status: accepted

## Context
Delay patterns change (00 §3), so the model has to be refreshed, and the question is on what signal
and with what safeguard. Two automatic signals exist: a new BTS month, published about 7 weeks after
month end (10 §2), and a PerformanceDrop alert from delayed labels during a simulation (07 §5,
07 §6). A retrain during a simulation may only see data available at its cutoff, since point-in-time
applies to training too (07 §6). The platform team needs retraining without surprises (00 §2), so a
new model goes live only through an explicit gate (07 §6).

## Decision
Stateless sliding-window retraining (monthly + alert-triggered) with gated promotion. Everything a
retrain does follows from one instant, its cutoff (`cascade.training.retrain`):

- the holdout is the last complete month before the cutoff;
- the window is the `training.retrain_window_months` (24) months that end with the holdout, clamped
  at `scope.data_start`; its last `retrain_valid_months` (3) validate (early stopping, isotonic
  calibration) and the rest train;
- only labels known by the cutoff are used: a departure label is known at the actual gate-out;
- the incomplete month between the holdout and the cutoff is not used, so the holdout is later
  than every training row;
- hyperparameters are the champion's (its run's `lgbm_*` parameters); tuning runs only when asked
  (`--tune`, the scheduled monthly retrain);
- the datasets go to `data/retrain/<tag>/` through `training.dataset_dir`, the run to the
  `cascade-retrain` experiment, and the new version gets the `challenger` alias, so BentoML scores
  it in shadow at once.

The gate (`cascade.training.promotion`, `cascade registry gate`) scores champion and challenger with
the same code on the challenger's holdout and requires all of: PR-AUC gain at h=120 of at least
`promotion.min_gain`; the same gain on a sim run's shadow predictions when at least
`min_shadow_labels` labelled h=120 pairs exist; no slice (hub/non-hub, origin flight category) of at
least `min_slice_rows` rows losing more than `max_slice_regression`; ECE at most `max_ece`; and the
feature schema serving builds. A pass moves `champion` to the challenger and the old champion to
`previous`.

## Alternatives
- Retraining automatically on feature drift: rejected. Weather drifts every day by nature, and
  retraining on every stormy afternoon would churn models without improving them. Feature drift is
  an early warning; a performance drop measured with labels is the retraining signal (07 §5).
- Training on the days after the holdout as well (the window ending exactly at the cutoff): one more
  partial month of data, but the gate would then grade the challenger on a month older than some of
  its training rows, which golden rule 6 forbids.
- Incremental training from the champion (LightGBM `init_model`): cheaper, but the model would
  depend on its history, and a bad month would be carried forward with no clean way to drop it.
- Gating on the challenger's logged test metrics and the champion's logged ones: no rescoring, but
  the two would come from different months and different code paths.
- Tuning on every retrain: up to 30 minutes more per run, and an alert-triggered retrain would
  select hyperparameters on a holdout it is then gated on.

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

From the implementation (T5.5):
- A retrain at 2026-07-18 trains on 2024-07 to 2026-02, validates on 2026-03 to 2026-05 and is
  gated on 2026-06; a cutoff at midnight of the 1st gates on the month just ended. A cutoff of
  2024-01-01 gives a model of 2023 only, which drill C uses as the stale champion.
- Rollback also removes `previous`, so a second rollback fails instead of re-promoting the
  version just withdrawn; the withdrawn version is tagged `rolled_back_at`.
- Every decision is a JSON tag on the version and its run, a file in `reports/eval/{run_id}/`, and
  an info row in `cascade.alerts`. `--dry-run` computes a decision and changes nothing.
- A slice smaller than `min_slice_rows` (LIFR on a quiet month) is reported but not gated, since
  its PR-AUC moves by more than the threshold from sampling alone.
- The challenger's alert calibration (T5.2) is fitted on its one holdout month, about 30 daily
  windows instead of the 181 of the first champion, so its expected-PR-AUC line is noisier.
