# 07 — Monitoring and continual learning

## 1. Monitoring layers
1. **Service health** (Prometheus): latency, throughput, errors, consumer lag, model loads.
2. **Data quality** (ingest validation + stream checks): stale weather, missing features, DLQ,
   schema violations. These catch *silent* failures (W2 reliability).
3. **Model quality and drift** (monitor job + Evidently): delayed-label performance, feature drift,
   prediction drift, base-rate shift.
4. **Business view** (dashboard): at-risk flights, alert-budget usage, notice time.

## 2. Prometheus metrics (custom; BentoML's built-in metrics are scraped too — check names on `/metrics`)
| Metric | Type | Labels | Emitted by |
|---|---|---|---|
| `cascade_events_consumed_total` | counter | event_type | processor |
| `cascade_sim_time_seconds` | gauge | sim_run_id | processor |
| `cascade_event_wall_lag_seconds` | gauge | — | processor (wall now − expected wall time of sim event) |
| `cascade_snapshots_emitted_total` | counter | trigger | processor |
| `cascade_engine_tails` / `cascade_engine_pending_triggers` | gauge | — | processor |
| `cascade_processing_seconds` | histogram | — | processor (per event group) |
| `cascade_feast_push_rows_total` / `cascade_feast_push_failures_total` | counter | — | processor (airport_state to Feast) |
| `cascade_processor_rebuilt_requests_total` | counter | — | processor (recomputed while rebuilding, not republished) |
| `cascade_score_batch_size` | histogram | — | scorer |
| `cascade_score_request_seconds` | histogram | — | scorer (round trip to BentoML) |
| `cascade_predictions_total` | counter | alias, is_shadow | scorer |
| `cascade_score_errors_total` / `cascade_dlq_total` | counter | reason | scorer, all |
| `cascade_scorer_paused` / `cascade_scorer_buffered_batches` | gauge | — | scorer (outage handling) |
| `cascade_model_load_failures_total` | counter | alias | bento |
| `cascade_model_version` | gauge | alias | bento (registry version in memory, 0 = none; T5.1) |
| `cascade_missing_features_total` | counter | feature | bento |
| `kafka_consumergroup_lag` | gauge | consumergroup, topic | kafka-exporter |

## 3. Grafana (provisioned from `infra/grafana/`)
Datasources: Prometheus and Postgres (`cascade` DB, read-only user).
- **Cascade — Service health:** request rate, p50/p90/p99 latency (BentoML and scorer), error
  rate, consumer lag per group, processor wall lag, model versions loaded.
- **Cascade — Stream:** sim clock vs wall clock, events/s by type, snapshots/s by trigger,
  pending triggers, DLQ count.
- **Cascade — Model quality & drift:** PR-AUC / Brier / ECE per window (champion vs shadow), base
  rate vs mean predicted probability, recall in top-10%, drift share and top drifted features,
  stale-METAR share, alerts table.

## 4. Monitor job — `cascade monitor run --sim-run-id ID | --all-active`
Runs every few wall-clock minutes in the `monitor` service during simulations, and hourly in
Airflow.
- **Windows** (decided 2026-11-08 from measurements, project notes): tumbling windows on
  `snapshot_time`, aligned to `monitoring.window_offset_hours` (08:00 UTC, the overnight lull of
  the US operating day). Data quality uses `window_hours` (6 h) so a broken feed shows within
  hours; drift and performance use `report_window_hours` (24 h), because 6-hour windows swing with
  the time of day (PR-AUC sd 0.21, base rate 0.10 at night against 0.37 in the evening). Drift and
  performance are computed only for days the run replays in full. A window is *complete* when sim
  time ≥ window_end + `scoring_window_min` and labels exist for ≥ `label_completeness` of its
  non-cancelled flights.
- **Calibration** (`cascade.monitoring.calibration`, `cascade monitor calibrate --version N`):
  each model is calibrated on daily windows of its test split and the result is stored with its
  MLflow run (`monitoring/calibration.json`): the line `expected PR-AUC = a + b × base rate` with
  its residual sd, and per drift feature a threshold equal to the `drift_threshold_quantile`
  (0.95) quantile of its daily distance to the reference. New models get it at training time.
- **Performance per window** (champion and shadow separately; time triggers and event triggers
  separately): PR-AUC (all and h=120), Brier, ECE, base rate, mean predicted probability, recall
  in top-10%, q90 coverage, n_labeled; slices hub/non-hub and origin flight category.
- **Feature drift:** Evidently `Report([DataDriftPreset(columns=drift_features)])` with the
  current window sample vs the serving model's `reference_sample.parquet` (from its MLflow
  artifacts), on time-trigger snapshots (the reference holds no others), with the method and the
  threshold per feature from the model's calibration. In 0.7.x `run(current_data,
  reference_data)` takes the current data first. Save HTML to MinIO `reports/drift/{sim_run_id}/...`;
  write share drifted and per-feature results to `cascade.drift_reports` and
  `cascade.monitoring_metrics`.
- **Current-window sample:** reservoir sampling (Algorithm R, seeded) capped at
  `current_sample_rows` (W4).
- **Prediction drift:** PSI of `p_del15` vs the reference scores.
- **Data quality:** stale METAR share (`o_metar_age_min` NaN or > `metar_max_age_min`), missing
  rate per feature, DLQ count, schema-violation count.
- **Base-rate shift:** |window base rate − reference base rate|.
- Evaluates alert rules (§5), writes `cascade.alerts`, and executes the alert actions.

## 5. Alert rules
| Rule | Source | Condition | Severity | Action |
|---|---|---|---|---|
| ServiceLatencyHigh | Prometheus | BentoML p99 > 0.5 s for 5 m | warn | Alertmanager → webhook → alerts table |
| ScorerErrors | Prometheus | `rate(cascade_score_errors_total[5m]) > 0` | crit | webhook |
| ConsumerLagHigh | Prometheus | scorer lag > 5,000 for 5 m | warn | webhook |
| ModelLoadFailed | Prometheus | `increase(cascade_model_load_failures_total[10m]) > 0` | crit | webhook |
| PerformanceDrop | monitor | daily PR-AUC (time triggers) < expected for its base rate − `pr_auc_drop` (0.10) for `consecutive_windows` days | crit | trigger Airflow `cascade_retrain_on_alert` |
| FeatureDrift | monitor | share drifted ≥ `drift_share_warn`, per-feature thresholds from the calibration | warn | human review only (no auto-retrain) |
| StaleWeather | monitor | stale METAR share > `stale_metar_share` | warn | data-pipeline issue, not a model issue |
| BaseRateShift | monitor | |Δ base rate| > `base_rate_shift_abs` | info | annotate dashboards |
Measured before the change (champion v4, Jan–Aug 2026): the first wording (pooled test PR-AUC
− 0.05, Evidently's default 0.1 thresholds) fired PerformanceDrop on half the healthy test days
and FeatureDrift on 57% of them; the calibrated rules fire on 0 and 3 of 181 test days and on 0
of 62 replay days, while a model whose scores are half noise trips PerformanceDrop on 61 of 62.
Why no automatic retrain on feature drift: weather drifts every day by nature, and retraining on
every stormy afternoon would churn models without improving them. Performance drop with labels is
the retraining signal; feature drift is an early warning.
The webhook receiver is a small FastAPI app inside the `monitor` service (`POST /alertmanager`).
Every alert row carries a `dedupe_key`, written once: a rerun pass or a resent Alertmanager group
never doubles a row or an action. PerformanceDrop is keyed by run and model version (one
retraining per stale model); its trigger is retried on every pass under one DAG run id until
Airflow accepts it (HTTP 409 for an existing run counts as accepted), with `conf.cutoff` fixed at
the sim clock of the alert. A resolved Prometheus alert acknowledges its firing row; BaseRateShift
rows are stored acknowledged, as annotations.

## 6. Continual learning policy
**Triggers**
1. *New BTS month* (real): the `cascade_ingest_bts_monthly` DAG checks daily whether the next
   month is published (expected around 2026-11-16 → 23 for 9/2026 and around 2026-12-21 for
   10/2026, based on the last two release dates; estimates).
2. *PerformanceDrop alert* (simulation): retrain with a cutoff equal to the simulation's current
   time, so the challenger only sees data available by then (point-in-time applies to training
   too). The DAG receives `conf = {"cutoff": ISO, "reason": "alert", "sim_run_id": ...}`.
3. *Manual*: `cascade train retrain --cutoff ...`.

**Strategy:** stateless retraining on a sliding window of `retrain_window_months` ending at the
cutoff, with the champion's hyperparameters (tuning only on scheduled monthly runs). Holdout = the
last complete month before the cutoff, excluded from the challenger's training.

**Gate** (`cascade registry gate --challenger VERSION`), all must hold:
- `challenger.pr_auc_h120 − champion.pr_auc_h120 ≥ promotion.min_gain` on the holdout month
  (and on shadow predictions when ≥ `min_shadow_labels` labels exist);
- no slice (hub/non-hub, origin flight category) drops by more than `max_slice_regression`;
- challenger ECE ≤ `max_ece`; feature schema compatible with serving.
Pass → alias `champion` moves to the challenger and the old champion becomes `previous`.
Fail → the version stays `challenger` (keeps shadow scoring). The decision JSON goes to MLflow
version tags and `cascade.alerts` (info).

**Rollback:** `cascade registry rollback` moves `champion` back to `previous`; BentoML picks it up
within 60 s. Documented in `docs/runbook.md`.

## 7. Airflow
- Image: `apache/airflow:3.3.x-python3.11` (pin the patch tag that exists) plus an isolated venv
  `/opt/cascade-venv` with `cascade[ingest,train,monitor]` (ADR-008). Run `airflow standalone`
  with Postgres metadata DB and LocalExecutor. Dev-only login simplification must be documented
  as such.
- Operators come from `apache-airflow-providers-standard` in Airflow 3 (BashOperator,
  ShortCircuitOperator, TriggerDagRunOperator); verify import paths for 3.3.
- Tasks call `/opt/cascade-venv/bin/cascade ...`; DAG files contain no business logic.

| DAG | Schedule | Tasks |
|---|---|---|
| `cascade_ingest_bts_monthly` | daily 05:17 UTC | check_new_month (short-circuit) → download (BTS + METAR refresh) → validate → normalize → build_events → backfill_features → refresh_stats → trigger `cascade_train_challenger` |
| `cascade_train_challenger` | triggered | build_dataset(cutoff) → train → evaluate → register as challenger → trigger `cascade_evaluate_and_promote` |
| `cascade_evaluate_and_promote` | triggered | gate → promote or keep → notify (alerts table) |
| `cascade_retrain_on_alert` | triggered via REST | same as train_challenger with `conf.cutoff` |
| `cascade_monitoring` | hourly | `cascade monitor run --all-active` |
| `cascade_nas_archive` (P1) | daily | move raw NAS files to MinIO, compact parquet |
The monitor triggers DAGs through the Airflow 3 REST API (`/api/v2/dags/{dag_id}/dagRuns`,
token-based auth). Verify the auth flow in the 3.3 docs; credentials come from env.

## 8. Drift and retraining drills (demo and paper evidence)
- **A — Weather day:** replay a severe-weather day at the hubs. Expected: FeatureDrift warning,
  performance stays acceptable, no retrain. Shows why drift alone is not a retrain trigger.
- **B — Broken pipeline:** replay with METAR events removed for the hubs (`--drop-metar SFO,EWR`).
  Expected: StaleWeather alert, missing-feature metrics jump, the model still serves.
- **C — Stale model:** serve an older model (e.g. trained only on 2023; make it champion with
  `cascade registry promote` for the drill and restore afterwards) during a 2026 replay.
  Expected: PerformanceDrop → retrain DAG → challenger → gate → promotion (or a documented
  rejection). If decay does not appear, report that honestly and use drill B plus a synthetic
  perturbation to exercise the path.
- **D — New month (real):** when BTS publishes 9/2026, run the monthly DAG end to end and record
  timings and the gate decision.
Each drill writes a short markdown log and plots to `reports/assets/drills/`.

## 9. Runbook (`docs/runbook.md`)
Start/stop profiles; running a simulation; new-month procedure; promotion and rollback; responses
to each alert rule; where logs, reports and dashboards live; common failures and fixes.
