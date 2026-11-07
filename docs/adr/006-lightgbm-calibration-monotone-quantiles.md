# ADR-006: LightGBM + isotonic calibration + monotone constraints; quantile models for minutes

Status: accepted

## Context
The OCC needs a small, trustworthy alert set (00 §2), so `p_del15` has to be a real probability: the
ECE target is ≤ 0.05 (00 §4), and class imbalance is handled by metric choice and calibration, never
by resampling evaluation data (05 §1). More propagated delay must not lower the risk, which the spec
states as monotone constraints on the propagation features (05 §3, 08 §7). The dashboard also needs
minutes, because it ranks by `risk = α·p_del15 + β·min(q90/120, 1)` (00 §3). Features contain
missing values, which LightGBM handles natively (04 §4).

## Decision
LightGBM + isotonic calibration + monotone constraints; quantile models for minutes. Implemented in
T3.8 (`src/cascade/training/model.py`):
- one binary classifier with native categoricals and +1 constraints on the five propagation and
  overdue features (`training.monotone_increasing`), early stopping on validation log loss;
- a seeded Optuna TPE search (05 §3 space, `scale_pos_weight` included because calibration follows),
  objective PR-AUC at h=120 on validation; the configured parameters run as the first trial, so
  tuning can only keep or improve them;
- isotonic calibration on validation; Platt is compared by cross-fitted log loss only when a horizon
  has fewer than 1,000 positives (never on the full data: about 78,000 per horizon);
- the trained bundle is swept along each constrained feature and training fails on any decrease.

## Alternatives
- Simpler models are mandatory baselines rather than rejected options: hourly prior, historical
  lookup, propagation heuristic and logistic regression (05 §2). The initial champion must beat the
  best of them on test PR-AUC at h=120 by ≥ 0.01 (05 §6).
- Platt scaling: compared with isotonic when a horizon has fewer than 1,000 positives, and the
  better one on validation is kept (05 §3).
- Monotone quantile models through a custom pinball objective: a P2 option (project notes
  "Model: quantiles").
- Refit after tuning: the best trial's own booster is kept instead, which saves a full fit
  (3 to 9 minutes) and is identical because training is deterministic.
- Separate binned datasets for the quantile models: rejected, the classifier's are reused with the
  delay as label (bins do not depend on the label), which avoids a float64 copy of 4.4 M rows.
- More LightGBM threads: 8 instead of 4 gave the identical model and was 11% faster; 4 stays, so a
  laptop keeps cores for the services.

## Consequences
What the spec already states:
- LightGBM rejects monotone constraints on the quantile objective, so the quantile models are
  unconstrained. Predict time enforces `q50 >= 0` and `q90 = max(q50, q90)`, the crossing rate is
  reported, and the monotonicity check covers `p_del15` only (05 §3, project notes).
- The model bundle holds a classifier, a calibrator and two quantile models (05 §4).
- The objectives are decoupled: α and β can change without retraining (00 §3).

From the first full run (MLflow run `b3cc37ef`, registry version 3, 2026-11-07; version 4 is the same model, see the last point):
- Test PR-AUC at h=120 is 0.613 against 0.580 for the best baseline (B3, logistic regression), and
  M1 is ahead in every slice; test ECE at h=120 is 0.022. The initial gate passed (T3.9).
- The raw LightGBM probabilities were already close to calibrated (log-loss objective); isotonic
  changes them little. Both curves lie slightly above observed rates on test, whose base rate (0.178)
  is lower than validation's (0.194).
- q90 coverage on test is 0.904 (target 0.9); the raw crossing rate is 0.005 before enforcement.
- Tuning: 8 trials fit the 30-minute budget; the best improved validation PR-AUC by 0.0005 over the
  configured parameters. Because a timeout makes the trial count depend on machine speed, the run
  logs `tuning_trials`; setting `n_trials` to it with a long timeout reproduces the model.
- Cost: 51 minutes and 7.5 GB peak for training plus evaluation on 4.4 M training rows.
- The bundle's input signature has to describe requests, not the training split: version 3 declared
  float32 numbers (the split's dtype), MLflow refused the float64 numbers of every request, and the
  version was withdrawn. With the fix, a retrain with `n_trials=8` produced version 4 with
  byte-identical model files and metrics, which also confirms that tuned training is reproducible.
