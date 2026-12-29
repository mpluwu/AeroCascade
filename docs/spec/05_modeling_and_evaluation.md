# 05 — Modeling and evaluation

## 1. Datasets
- Source: `data/features/snapshots/*.parquet` joined with labels; time-trigger rows only.
- Split by the flight's scheduled departure date (`splits` in config): train 2023-01 → 2025-06,
  valid 2025-07 → 2025-12, test 2026-01 → 2026-06. Replay (simulation) starts 2026-07.
- Horizon sampling: keep every h=120 row and a seeded random share (`horizon_sampling.default`)
  of other horizons; cap at `training.max_rows`; downcast numerics to float32.
- Category lists (origin, dest, carrier) are fixed from train and stored with the model.
- Never resample (over/under-sample) evaluation data (W4). Class imbalance is handled by metric
  choice and calibration.

## 2. Baselines (mandatory, evaluated with the same harness)
| ID | Baseline | Score |
|---|---|---|
| B0 | Hourly prior | train-set del15 rate by `sched_dep_hour_local` |
| B1 | Historical lookup | `origin_hour_del15_rate_12m` |
| B2 | Propagation heuristic | `prop_delay_est_min` used as ranking score (rule: delayed if ≥ 15) |
| B3 | Logistic regression | L2, standardized numerics, median imputation + missing indicators, one-hot hubs |

## 3. Main model (M1)
- LightGBM binary classifier with `training.lgbm` parameters, native categoricals, early stopping
  on validation log loss, `monotone_constraints = +1` for `training.monotone_increasing`
  (0 elsewhere).
- **Calibration:** isotonic regression fitted on validation predictions (all horizons). If a
  horizon has fewer than 1,000 positives, compare against Platt scaling and keep the better one
  on validation. Report reliability diagrams before and after.
- **Quantile models:** LightGBM `objective=quantile`, `alpha ∈ {0.5, 0.9}`, target
  `y_dep_delay_min`, no monotone constraints (LightGBM rejects them for this objective). At predict
  time enforce `q50 >= 0` and `q90 = max(q50, q90)`. Report pinball loss, q90 coverage (target ≈ 0.9)
  and the crossing rate.
- **Tuning (Optuna TPE):** ≤ `n_trials` trials or `timeout_min`; objective PR-AUC at h=120 on
  validation; space `num_leaves [31, 255]`, `min_data_in_leaf [50, 1000]`, `learning_rate
  [0.02, 0.1]`, `feature_fraction [0.6, 1.0]`, `lambda_l2 [0, 10]`, optional `scale_pos_weight
  [1, 4]` (always followed by calibration). Each trial is a nested MLflow run.

## 4. Model bundle (MLflow pyfunc `CascadeModel`)
Artifacts: `classifier.txt`, `calibrator.pkl`, `q50.txt`, `q90.txt`, `feature_schema.json`
(ordered names, dtypes, categories, schema hash), `reference_sample.parquet` (50,000 validation
rows: features + scores, used for drift), `metrics.json`, `model_card.md`.
- `predict(df) -> DataFrame[p_del15, delay_q50_min, delay_q90_min]`.
- `explain(df, top_k)` (method on the unwrapped python model): LightGBM `pred_contrib=True` on the
  classifier → top-k contributions in log-odds space (SHAP-style values for trees).
- Log signature and an input example. The bundle refuses inputs whose schema hash differs.

## 5. Evaluation suite (`cascade evaluate --run-id ...`)
Computed for M1 and every baseline, per horizon and overall:
- Ranking / probability: PR-AUC (primary), ROC-AUC, Brier score, log loss, ECE (15 bins),
  precision/recall/F1 at the threshold that maximizes F1 on validation (threshold frozen).
- **Alert budget:** recall in the daily top-10% list (`dashboard.alert_budget_share`).
- **Business proxy:** share of delay minutes of delayed flights captured in the top-10% list at
  h ≥ 120; distribution of "notice time" (earliest horizon at which a delayed flight entered the
  top-10% list).
- Quantiles: MAE of q50, pinball loss, q90 coverage.
- **Slices:** hub vs non-hub origin; origin flight category at snapshot (VFR/MVFR/IFR/LIFR); leg
  index (1, 2, 3, 4+); departure time band (00–06, 06–12, 12–18, 18–24 local); month; anomaly
  periods vs normal (`configs/anomalies.yaml`).
- Plots: PR curves, reliability diagram, per-horizon PR-AUC line, slice bars, gain importance,
  mean |contribution|, top-20 false negatives/positives table (with features).
- **Ablations** (`cascade evaluate ablations`): refit M1 with the champion's parameters without
  {rotation}, {weather}, {congestion}, {stats} → Δ PR-AUC at h=120, with a 95% interval from a
  paired bootstrap over departure days. This quantifies the value of propagation. A first fit that
  removes nothing must reproduce the champion's PR-AUC, or the study says it cannot be compared.
- Output: `reports/eval/{run_id}/` (`metrics.json`, CSV tables, PNG/SVG figures, `summary.md`
  with tables only) and the same artifacts in MLflow.

## 6. Gates
- **Initial champion:** M1 beats the best baseline on test PR-AUC at h=120 by ≥
  `promotion.initial_min_gain_vs_baseline` and ECE ≤ `promotion.max_ece`. If not, stop and
  report with the evaluation summary. Do not tune on test.
- **Later promotions:** chapter 07 §6.

## 7. MLflow conventions
- Tracking URI `http://mlflow:5000` (host `http://localhost:5000`); artifacts in MinIO.
- Experiments: `cascade-baselines`, `cascade-del15`, `cascade-ablations`, `cascade-retrain`.
- Run tags: `git_sha, dvc_lock_sha, feature_schema_version, schema_hash, data_start, data_end,
  splits, carriers, horizons, trigger_reason` (manual | new_month | alert).
- Metric names: `{split}_{metric}_h{h}` (e.g. `test_pr_auc_h120`) plus `{split}_{metric}_all`.
- Registered model `cascade-del15`; aliases `champion`, `challenger`, `previous`; version tags
  `gate_decision` (JSON), `trained_on_end_month`, `holdout_month`.
- Load in serving with `mlflow.pyfunc.load_model("models:/cascade-del15@champion")`.

## 8. Model card (`docs/model_card.md`, generated)
Template sections: intended use (OCC decision support), out-of-scope uses (safety of flight,
automated cancellations, passenger-facing promises), training data and windows, features,
metrics and slices, calibration, known limitations, ethical considerations, version history.
`cascade train model-card --alias champion` regenerates it.

## 9. Report assets (`make report-assets`, no prose)
`reports/assets/` with a `MANIFEST.md` listing each file and what it shows:
data overview (rows per month, base rate per month and hub, weather category distribution,
missingness), architecture diagram (`.mmd`), evaluation tables (model vs baselines per horizon),
PR and reliability plots, slice table, ablation table and figure, latency results (chapter 06),
drift and retraining episode plots (chapter 07), demo-day list. The manifest also names what no
command has written yet.
