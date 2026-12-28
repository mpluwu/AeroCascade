# 01 — Architecture

## 1. Component diagram
```mermaid
flowchart LR
  subgraph SRC[Public sources]
    BTS[BTS On-Time monthly zips]
    IEM[IEM ASOS METAR archive]
    IEMT[IEM TAF archive - P1]
    AWC[AviationWeather.gov live - P1]
    NAS[FAA NAS status live - P1]
  end
  subgraph OFF[Offline batch]
    ING[ingest + validate + normalize]
    LOG[(event log - Parquet)]
    BF[feature engine - batch backfill]
    STATS[monthly stats]
    TR[train + evaluate]
  end
  subgraph SIM[Simulation streaming]
    RP[replay producer]
    K1[(Kafka replay.events.v1)]
    PR[processor = feature engine]
    K2[(scoring.requests.v1)]
    SC[scorer workers]
    BM[BentoML CascadeScorer]
    K3[(predictions.v1)]
    LS[label sink]
  end
  subgraph PLAT[Platform]
    MLF[MLflow + MinIO]
    PG[(Postgres cascade)]
    FE[Feast + Redis]
    AF[Airflow]
    MON[monitor job + Evidently]
    PROM[Prometheus + Grafana]
    UI[Streamlit OCC dashboard]
  end
  BTS --> ING
  IEM --> ING
  IEMT --> ING
  ING --> LOG --> BF --> TR --> MLF
  ING --> STATS --> FE
  LOG --> RP --> K1 --> PR --> K2 --> SC --> BM
  SC --> K3
  SC --> PG
  K1 --> LS --> PG
  PR --> FE
  BM --> MLF
  PG --> MON --> PG
  MON --> AF
  AF --> ING
  AF --> TR
  PG --> UI
  FE --> UI
  BM --> UI
  AWC --> FE
  NAS --> PG
  PROM -. scrape .-> BM
  PROM -. scrape .-> PR
  PROM -. scrape .-> SC
```

## 2. Operating modes
1. **Offline batch.** Ingest → validate → normalize → event log → batch feature backfill (same
   engine as streaming) → training/evaluation → MLflow registry.
2. **Simulation (this project's "production").** The replay producer streams a historical window
   (default: 2026-07 onward, after the test window) through Kafka at speed S. The processor emits
   snapshots, scorers call BentoML, predictions land in Postgres, labels arrive when the replayed
   gate-out events arrive, and monitoring and dashboard work on that data.
3. **Live (P1).** Current METAR/TAF (AviationWeather.gov) and FAA NAS status feed a live airport
   state (Feast project `cascade_live`), a live dashboard panel and what-if scoring. There is no
   live flight data, so the live mode never claims live flight predictions.

## 3. Components
| Component | Tech | Responsibility | State | Scaling | P |
|---|---|---|---|---|---|
| Ingestors | Python CLI | download with cache + manifest | files | sequential (etiquette) | P0 |
| Validators | GX Core 1.x | expectations, quarantine | — | — | P0 |
| Normalizers | pandas/duckdb | UTC, OOOI, METAR derivations | Parquet | per month | P0 |
| Event-log builder | pandas | unified ordered log | Parquet | per month | P0 |
| Feature engine | pure Python | rotation/weather/congestion state → snapshots | in-memory | per month (batch), single instance (stream) | P0 |
| Trainer / evaluator | LightGBM, sklearn, Optuna | models, metrics, assets | MLflow | — | P0 |
| Replay producer | confluent-kafka | paced event stream, clock ticks | sim_runs row | one per run | P0 |
| Processor | engine + Kafka bus | snapshots to `scoring.requests.v1`, airport state to Feast | in-memory, rebuildable | 1 (ADR-004) | P0 |
| Scorer worker | confluent-kafka, httpx | micro-batch → BentoML → Kafka + Postgres | none | N ≤ partitions | P0 |
| BentoML service | BentoML 1.4.x | `/score`, `/explain`, `/what_if`, `/model_info` | loaded models | workers / replicas | P0 |
| Label sink | confluent-kafka | flights + labels tables | none | 1 | P0 |
| Monitor | Python + Evidently + FastAPI webhook | windows, metrics, drift, alerts | Postgres | 1 | P0 |
| Orchestrator | Airflow 3.3 standalone | ingestion, retraining, promotion, monitoring DAGs | Postgres | LocalExecutor | P0 |
| Dashboard | Streamlit | OCC views | — | 1 | P0 |
| Live pollers | Python | AWC cache, FAA NAS | Postgres, Feast live | 1 each | P1 |

## 4. Technology stack (checked 2026-11-05; pin exact versions in `uv.lock` and image tags)
| Area | Choice | Notes |
|---|---|---|
| Language | Python 3.11 | supported by every component below |
| Env / packaging | uv, pyproject extras: `ingest, stream, serve, train, monitor, dashboard, dev` | one package, several images |
| Messaging | `apache/kafka:4.3.1` (KRaft, single node) + `confluent-kafka` client | Kafka 4.x has no ZooKeeper |
| OLTP store | Postgres 16 | DBs `cascade`, `mlflow`, `airflow` |
| Online features | Redis 7 + Feast (≈0.65 in Aug 2026) | PushSource + file batch sources |
| Object store | MinIO, frozen image `bitnamilegacy/minio:2025.7.23-debian-12-r5` (upstream images were withdrawn; see ADR-012) | MLflow artifacts, DVC remote, reports |
| Tracking / registry | MLflow 3.x | aliases `champion`, `challenger`, `previous` |
| Serving | BentoML 1.4.x (1.4.40 released 2026-10-23) | `@bentoml.service`, `@bentoml.api`, `bentoml build/containerize` |
| Model | LightGBM 4.x, scikit-learn, Optuna | |
| Drift | Evidently 0.7.x **new API** (`from evidently import Report`, `from evidently.presets import DataDriftPreset`) | never import legacy `evidently.report` / `evidently.metric_preset` |
| Validation | Great Expectations GX Core 1.x | ephemeral context, suites in code |
| Orchestration | Airflow 3.3.x (3.3.2 released 2026-09-17) | `airflow standalone`, LocalExecutor; BashOperator lives in `apache-airflow-providers-standard` |
| Observability | Prometheus, Grafana, Alertmanager, `danielqsj/kafka-exporter` | Grafana also reads Postgres |
| Data versioning | DVC with S3 remote (MinIO) | |
| UI | Streamlit + plotly + pydeck | |
| Quality | ruff, mypy, pytest, hypothesis, pre-commit | |
| Optional | `kafbat/kafka-ui` (tools profile) | topic browser for the demo |

## 5. Storage layout
```
data/
  raw/bts/{YYYY}/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{YYYY}_{M}.zip
  raw/iem_metar/{iem_sid}/{YYYY}.csv
  raw/iem_taf/{icao}/{YYYY}.csv                     (P1)
  raw/live/{awc|nas}/{YYYY-MM-DD}/...               (P1)
  reference/airports.parquet  iem_stations.parquet  station_map.parquet  unmapped_stations.csv
  interim/bts_filtered/{YYYY-MM}.parquet
  processed/flights/year={YYYY}/month={MM}/part-0.parquet
  processed/metar/year={YYYY}/part-0.parquet
  processed/taf/year={YYYY}/part-0.parquet          (P1)
  quarantine/{dataset}/{partition}.parquet           (one file per month or year; empty if none)
  events/{YYYY-MM}.parquet                           (partitioned by available_at month)
  features/snapshots/{YYYY-MM}.parquet               (by scheduled-departure month)
  features/airport_state/{YYYY-MM}.parquet
  features/stats/{route|origin_hour|route_padding|origin_min_turn}/{YYYY-MM}.parquet
  manifests/{source}.jsonl
reports/  data/  eval/{run_id}/  drift/{sim_run_id}/  assets/
```
Postgres `cascade` schema (DDL in chapter 06) holds online artifacts (OLTP): sim runs, flights,
predictions, labels, monitoring metrics, alerts. Analytical work runs on Parquet with DuckDB (OLAP).

## 6. Configuration — `configs/default.yaml` (authoritative key names)
```yaml
project:
  name: cascade
  seed: 42
  data_dir: data
  reports_dir: reports
  log_level: INFO
  log_max_depth: 32            # log values nested deeper print a marker; a log call must never crash

scope:
  carriers: [UA]
  hubs: [SFO, ORD, DEN, EWR, IAH, IAD, LAX]
  data_start: "2023-01"
  data_end: "2026-08"          # extend when BTS publishes new months
  stats_start: "2022-01"       # BTS only, for statistics: no METAR or training rows (Dec 2022 events warm up Jan 2023)
  sample_month: "2026-07"      # used by `make data-sample` and the walking skeleton
  exclude_airports: []

splits:                        # assigned by scheduled departure date (UTC)
  train:  ["2023-01-01", "2025-06-30"]
  valid:  ["2025-07-01", "2025-12-31"]
  test:   ["2026-01-01", "2026-06-30"]
  replay: ["2026-07-01", null] # null = latest available

reference:                     # airports and weather-station mapping (chapter 02 section 4)
  territory_networks: [PR_ASOS, VI_ASOS, GU_ASOS]   # on top of the 50 {ST}_ASOS state networks
  station_max_km: 15           # a code match or the nearest station must lie within this distance
  min_flight_coverage: 0.98    # in-scope flights with both airports mapped

validation:                    # thresholds shared by normalizers and the GX suites (T2.3)
  time_consistency_tolerance_min: 5
  min_time_consistency: 0.995  # also the warn limit on the time_inconsistent share
  sched_block_min_range: [15, 1000]
  min_act_out_share: 0.995     # non-cancelled flights with a gate-out time
  min_tail_share: 0.98         # non-cancelled flights with a tail number
  row_count_tolerance: 0.30    # a month within +-30% of the trailing mean
  row_count_trailing_months: 6
  metar_min_reports_per_station_month: 500
  metar_max_vis_missing_share: 0.20
  metar_wind_kt_max: 150
  metar_ceiling_ft_max: 30000

prediction:
  delay_threshold_min: 15
  horizons_min: [240, 180, 120, 60, 30]
  primary_horizon_min: 120
  scoring_window_min: 240      # score only while 0 <= minutes to scheduled departure <= 240
  cascade_lookahead_hours: 6   # downstream legs re-scored after inbound events
  metar_retrigger: fltcat_change   # none | fltcat_change

events:
  schedule_lead_hours: 24      # FLIGHT_SCHEDULED available_at = sched_dep - 24 h
  metar_latency_min: 10        # METAR available_at = obs_time + 10 min (conservative)
  taf_latency_min: 10
  clock_tick_min: 5
  cancel_known_at: sched_dep   # BTS has no cancellation timestamp
  divert_known_at: sched_arr

rotation:
  max_turn_hours: 12
  chain_lookback_hours: 24     # earlier legs older than this are ignored (chapter 04 §5)
  min_turn_default_min: 35
  min_turn_bounds_min: [25, 60]
  min_turn_quantile: 0.10

features:
  schema_version: fs_v1
  weather_lookback_hours: 3
  metar_max_age_min: 120
  overdue_lookback_min: 120
  stats_lookback_months: 12
  stats_min_count: 30
  stats_prior_weight: 50
  ceiling_cap_ft: 12000
  visibility_cap_sm: 10
  holiday_window_days: 2
  backfill_workers: 4           # months backfilled in parallel; about 2.2 GB each (T3.5)

training:
  horizon_sampling: {"120": 1.0, default: 0.35}
  max_rows: 6000000
  float_dtype: float32
  categorical: [origin, dest, carrier]
  monotone_increasing: [prop_delay_est_min, inbound_dep_overdue_min, inbound_arr_overdue_min,
                        upstream_max_delay_min, o_overdue_deps_now]
  lgbm:
    objective: binary
    learning_rate: 0.05
    num_leaves: 63
    min_data_in_leaf: 200
    feature_fraction: 0.8
    bagging_fraction: 0.8
    bagging_freq: 1
    lambda_l2: 1.0
    n_estimators: 3000
    early_stopping_rounds: 100
  calibration: isotonic
  quantiles: [0.5, 0.9]
  delay_clip_min: 300
  tuning: {enabled: true, n_trials: 25, timeout_min: 30}
  retrain_window_months: 24
  retrain_valid_months: 3      # of the window, before the holdout: early stopping and calibration
  dataset_dir: training        # where the splits live, under data_dir; a retrain uses retrain/<tag>
  skeleton_train_days: 21      # model v0 (T1.6): days of scope.sample_month to train on, the rest validates
  baseline_max_rows: 1000000   # B3 logistic regression trains on a seeded sample of this size (T3.7)

registry:
  model_name: cascade-del15
  champion_alias: champion
  challenger_alias: challenger
  previous_alias: previous

promotion:
  primary_metric: pr_auc_h120
  min_gain: 0.005
  max_slice_regression: 0.02
  max_ece: 0.05
  min_shadow_labels: 5000
  min_slice_rows: 500          # a slice with fewer holdout rows at h=120 is reported, not gated
  initial_min_gain_vs_baseline: 0.01

monitoring:                    # windows and rules decided from measurements, 2026-11-08
  window_hours: 6              # data-quality windows: stale METAR, missing features, dead letters
  report_window_hours: 24      # drift and performance windows: one operating day
  window_offset_hours: 8       # windows start at 08:00 UTC (01:00 PT, 04:00 ET), the overnight lull
  label_completeness: 0.95
  reference_rows: 50000
  current_sample_rows: 20000   # reservoir sample per window
  drift_features: [o_vis_sm, o_ceiling_ft, o_wind_kt, o_fltcat, d_fltcat, prop_delay_est_min,
                   o_dep_delay_mean_60m, o_overdue_deps_now, horizon_min]
  drift_threshold_quantile: 0.95   # a feature drifts above this quantile of its daily test distances
  calibration_min_rows: 3000   # daily test windows with fewer labelled snapshots are not used
  psi_bins: 10                 # quantile bins of the reference p_del15 for prediction PSI
  run_interval_s: 30           # monitor service: wall seconds between passes
  active_grace_hours: 2        # --all-active keeps watching a run this long after it ended
  service_port: 8003           # monitor service: /healthz, /metrics, Alertmanager webhook
  alerts:
    drift_share_warn: 0.5
    pr_auc_drop: 0.10          # below the PR-AUC expected for the window's base rate
    consecutive_windows: 2
    stale_metar_share: 0.2
    base_rate_shift_abs: 0.10

replay:
  topic: replay.events.v1
  default_speed: 300
  warmup_hours: 48             # events.schedule_lead_hours + rotation.chain_lookback_hours

kafka:
  bootstrap_servers: localhost:9092   # containers override with kafka:19092
  replication_factor: 1
  admin_timeout_s: 30
  topics:
    replay.events.v1:    {partitions: 1, retention_hours: 168}
    scoring.requests.v1: {partitions: 6, retention_hours: 24}
    predictions.v1:      {partitions: 6, retention_hours: 168}
    dlq.v1:              {partitions: 1, retention_hours: 336}
    live.metar.v1:       {partitions: 3, retention_hours: 72}
    live.nas.v1:         {partitions: 1, retention_hours: 720}

scorer:
  bento_url: http://localhost:3000
  max_batch: 256
  max_wait_ms: 100
  shadow: true
  max_retries: 3
  retry_backoff_s: 0.5         # wait before retry n is retry_backoff_s * 2^n
  request_timeout_s: 10
  pause_after_failed_batches: 1   # BentoML failing: batches dead-lettered before pausing and holding, minus one
  max_buffered_batches: 10     # Postgres down: keep this many scored batches in memory, then pause
  pause_probe_s: 5             # while paused, try the held batch or the buffer again this often

serving:                       # BentoML service (chapter 06 §4); operational only, so not in the config hash
  alias_poll_s: 60             # how often the model manager asks MLflow where the aliases point

stream:                        # worker loops (chapter 06); operational only, so not in the config hash
  processor_metrics_port: 8001
  scorer_metrics_port: 8002
  poll_timeout_s: 1.0          # longest a worker blocks on Kafka before it checks its other duties
  commit_every_messages: 500   # processor and label sink commit offsets at least this often
  run_poll_s: 2                # how often an idle processor looks for a new sim run
  heartbeat_max_age_s: 60      # a worker whose heartbeat is older is reported unhealthy
  replay_status_poll_s: 2      # how often the replay producer checks for a stop request
  processor_ready_timeout_s: 120  # replay waits this long for the processor to finish the warm-up

dashboard:
  refresh_seconds: 5
  ranking_alpha: 1.0
  ranking_beta: 0.5
  alert_budget_share: 0.10
  explain_max_rows: 10         # /explain calls per view: the alert-budget rows, at most this many
  network_window_hours: 2      # map: marker size is scheduled departures in this many sim hours
  processor_url: http://localhost:8001   # health probes from the dashboard's side (containers override)
  scorer_url: http://localhost:8002
  links:                       # opened by the browser, so always the host's addresses
    grafana: http://localhost:3001
    mlflow: http://localhost:5000
    airflow: http://localhost:8080
    kafka_ui: http://localhost:8085

http:
  user_agent: "cascade-mlops-course-project/0.1"   # add the repo URL once a public repo exists
  timeout_s: 300
  max_retries: 5
  backoff_base_s: 5             # retry delay = backoff_base_s * 2^n: 5, 10, 20, ...
  retry_after_max_s: 300        # longest wait a server's Retry-After can ask for; a capped wait is logged
  cache_dir: data/cache/http    # relative paths are anchored at the project root
  iem_sleep_s: 1.5
  awc_min_interval_s: 60
  nas_poll_s: 120

live:                          # P1
  metar_poll_s: 300
  taf_poll_s: 900
  stations: hubs               # hubs | network

# Connection sections. Credentials are never here: they come from the environment (chapter 08 §3).
postgres:                      # user comes from POSTGRES_USER, default cascade
  host: localhost
  port: 5432
  database: cascade
  readonly_user: cascade_ro
  connect_timeout_s: 5

redis:
  host: localhost
  port: 6379
  db: 0

feast:                         # online features for the UI and what-if (chapter 04 §11); never a model input
  repo_dir: feature_repo       # feature_store.{sim,live}.yaml; the registry lives in data/feast/{mode}/
  projects: {sim: cascade_sim, live: cascade_live}
  redis_dbs: {sim: 0, live: 1}
  push_interval_min: 15        # airport_state every 15 simulated minutes per airport (processor, backfill)
  airport_state_ttl_hours: 3
  stats_ttl_days: 62

airflow:                       # the monitor triggers DAGs through Airflow 3's REST API (07 §7)
  base_url: http://localhost:8080   # containers override with http://airflow:8080
  retrain_dag_id: cascade_retrain_on_alert
  timeout_s: 10

mlflow:
  tracking_uri: http://localhost:5000
  healthcheck_experiment: cascade-healthcheck

s3:
  endpoint_url: http://localhost:9000
  region: us-east-1
  buckets:
    mlflow_artifacts: mlflow-artifacts
    dvc: dvc
    reports: reports

# `cascade check core`: a dead service must fail in seconds.
health:
  client_timeout_s: 5          # connect and read limit of one client call, with client retries off;
                               # Postgres instead connects under postgres.connect_timeout_s
  check_timeout_s: 30          # hard limit of one whole check, lazy imports of heavy clients included;
                               # the only limit on a Postgres query that hangs
  redis_probe_ttl_s: 10        # the probe key expires by itself if a check dies halfway
```

## 7. Services and ports (host side binds to 127.0.0.1)
| Service | Compose profile | Image / build | Host port | Depends on |
|---|---|---|---|---|
| kafka | core | apache/kafka:4.3.1 | 9092 | — |
| kafka-init | core | app image (`cascade kafka create-topics`) | — | kafka |
| postgres | core | postgres:16.15 (+ `infra/sql`) | 5432 (`CASCADE__POSTGRES__PORT`) | — |
| redis | core | redis:7.4.12 | 6379 | — |
| minio, minio-init | core | bitnamilegacy/minio (pinned, frozen; chapter 01 §4) | 9000, 9001 | — |
| mlflow | core | `infra/docker/mlflow.Dockerfile` | 5000 | postgres, minio |
| bento | stream | app image `[serve]` running `bentoml serve` | 3000 | mlflow (redis from T4.4) |
| processor | stream | app image `[stream]` | 8001 (metrics) | kafka, redis |
| scorer | stream | app image `[stream]` | 8002 (metrics) | kafka, bento, postgres |
| label-sink | stream | app image `[stream]` | — | kafka, postgres |
| monitor | stream | app image `[monitor]` | 8003 (webhook, metrics) | postgres, mlflow, minio |
| dashboard | stream | app image `[dashboard]` | 8501 | postgres, bento, redis |
| prometheus | observe | prom/prometheus:v3.15.1 | 9090 | — |
| grafana | observe | grafana/grafana:13.2.5 (not `-slim`: it lacks the Prometheus and PostgreSQL datasources) | 3001 | prometheus, postgres |
| alertmanager | observe | prom/alertmanager:v0.34.2 | 9094 (9093 inside) | monitor (webhook; no start order) |
| kafka-exporter | observe | danielqsj/kafka-exporter:v1.11.0 | 9308 | kafka |
| airflow | airflow | `infra/docker/airflow.Dockerfile` | 8080 | postgres |
| kafka-ui | tools | kafbat/kafka-ui | 8085 | kafka |
| live-metar, live-nas | live (P1) | app image `[ingest,stream]` | — | kafka, redis, postgres |

## 8. Life of one prediction (simulation)
1. The replay producer publishes `FLIGHT_SCHEDULED` for UA123 (available 24 h before departure).
2. The processor registers time triggers at sched_dep − {240,180,120,60,30} min.
3. METAR, gate-out and gate-in events of other flights update airport and rotation state.
4. When the sim clock passes sched_dep − 120 min, the processor assembles the snapshot (only
   `available_at <= snapshot_time` data), stores `max_source_time`, and publishes a
   `ScoringRequest` to `scoring.requests.v1`.
5. A scorer worker batches requests and calls BentoML `/score`. Champion (and challenger in
   shadow) return `p_del15`, q50, q90.
6. The scorer writes `predictions.v1` and `cascade.predictions` (idempotent by `prediction_id`).
7. The inbound aircraft's gate-out arrives 35 min late → the processor re-scores UA123 and the
   aircraft's later legs (`trigger=event:inbound_out`).
8. UA123's own gate-out event arrives → the label sink writes the label. Monitoring joins
   predictions with labels once the window is complete.
9. The dashboard shows UA123 in the at-risk list, its factors, and its rotation chain.
