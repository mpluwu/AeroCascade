# ADR-006: LightGBM + isotonic calibration + monotone constraints; quantile models for minutes

Status: proposed

## Context
The OCC needs a small, trustworthy alert set (00 §2), so `p_del15` has to be a real probability: the
ECE target is ≤ 0.05 (00 §4), and class imbalance is handled by metric choice and calibration, never
by resampling evaluation data (05 §1). More propagated delay must not lower the risk, which the spec
states as monotone constraints on the propagation features (05 §3, 08 §7). The dashboard also needs
minutes, because it ranks by `risk = α·p_del15 + β·min(q90/120, 1)` (00 §3). Features contain
missing values, which LightGBM handles natively (04 §4).

## Decision
Planned, to be confirmed when implemented: LightGBM + isotonic calibration + monotone constraints;
quantile models for minutes.

## Alternatives
- Simpler models are mandatory baselines rather than rejected options: hourly prior, historical
  lookup, propagation heuristic and logistic regression (05 §2). The initial champion must beat the
  best of them on test PR-AUC at h=120 by ≥ 0.01 (05 §6).
- Platt scaling: compared with isotonic when a horizon has fewer than 1,000 positives, and the
  better one on validation is kept (05 §3).
- Monotone quantile models through a custom pinball objective: a P2 option (project notes
  "Model: quantiles").
- Others: to be filled in when implemented.

## Consequences
What the spec already states:
- LightGBM rejects monotone constraints on the quantile objective, so the quantile models are
  unconstrained. Predict time enforces `q50 >= 0` and `q90 = max(q50, q90)`, the crossing rate is
  reported, and the monotonicity check covers `p_del15` only (05 §3, project notes).
- The model bundle holds a classifier, a calibrator and two quantile models (05 §4).
- The objectives are decoupled: α and β can change without retraining (00 §3).

The rest: to be filled in when implemented.
