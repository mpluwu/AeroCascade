# 08 — Infrastructure, CI and testing

## 1. Docker Compose
One `docker-compose.yml` with profiles `core, stream, observe, airflow, tools, live`. Every
service has a healthcheck, a pinned image tag, `restart: unless-stopped` (except one-shot init
jobs), named volumes, and ports published on `127.0.0.1` only. One network `cascade`.

Kafka starting point (KRaft, single node; check the `apache/kafka` image docs for the version
you pin, and set a fixed `CLUSTER_ID`):
```yaml
  kafka:
    image: apache/kafka:4.3.1
    profiles: [core]
    ports: ["127.0.0.1:9092:9092"]
    environment:
      KAFKA_NODE_ID: 1
      KAFKA_PROCESS_ROLES: broker,controller
      KAFKA_LISTENERS: INTERNAL://:19092,EXTERNAL://:9092,CONTROLLER://:9093
      KAFKA_ADVERTISED_LISTENERS: INTERNAL://kafka:19092,EXTERNAL://localhost:9092
      KAFKA_LISTENER_SECURITY_PROTOCOL_MAP: INTERNAL:PLAINTEXT,EXTERNAL:PLAINTEXT,CONTROLLER:PLAINTEXT
      KAFKA_INTER_BROKER_LISTENER_NAME: INTERNAL
      KAFKA_CONTROLLER_LISTENER_NAMES: CONTROLLER
      KAFKA_CONTROLLER_QUORUM_VOTERS: 1@kafka:9093
      KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR: 1
      KAFKA_TRANSACTION_STATE_LOG_REPLICATION_FACTOR: 1
      KAFKA_TRANSACTION_STATE_LOG_MIN_ISR: 1
      KAFKA_GROUP_INITIAL_REBALANCE_DELAY_MS: 0
      KAFKA_AUTO_CREATE_TOPICS_ENABLE: "false"
      CLUSTER_ID: ${KAFKA_CLUSTER_ID}
    volumes: [kafka-data:/var/lib/kafka/data]
    healthcheck:
      test: ["CMD-SHELL", "/opt/kafka/bin/kafka-broker-api-versions.sh --bootstrap-server localhost:9092 >/dev/null 2>&1"]
      interval: 10s
      retries: 12
```
- `postgres`: mounts `infra/sql/` into `/docker-entrypoint-initdb.d/` (creates `mlflow`,
  `airflow`, `cascade` DBs and the cascade schema) plus a read-only Grafana user.
- `minio-init`: creates buckets `mlflow-artifacts`, `dvc`, `reports`.
- `mlflow`: `mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri
  postgresql+psycopg2://...@postgres:5432/mlflow --artifacts-destination s3://mlflow-artifacts`
  with `MLFLOW_S3_ENDPOINT_URL=http://minio:9000`. MLflow 3.x may need extra server security
  options (e.g. allowed hosts) for container hostnames: check the installed version's
  `mlflow server --help`.

## 2. Images
| Dockerfile | Base | Contents | Used by |
|---|---|---|---|
| `infra/docker/app.Dockerfile` | `python:3.11-slim` | multi-stage uv install; build arg `EXTRAS` | processor, scorer, label-sink, monitor, dashboard, kafka-init, live pollers |
| `infra/docker/mlflow.Dockerfile` | `python:3.11-slim` | mlflow, psycopg2-binary, boto3 | mlflow |
| `infra/docker/bento.Dockerfile` | `python:3.11-slim` | `[serve]` extra; fallback if `bentoml containerize` is unavailable | bento |
| `infra/docker/airflow.Dockerfile` | `apache/airflow:3.3.x-python3.11` | isolated `/opt/cascade-venv` with `cascade[ingest,train,monitor]` | airflow |
Non-root users where the base image allows it. No secrets baked into images. Images that run
LightGBM install the `libgomp1` system package.

## 3. Environment variables (`.env.example`, all placeholders)
```
POSTGRES_USER=cascade
POSTGRES_PASSWORD=change-me
POSTGRES_READONLY_USER=cascade_ro
POSTGRES_READONLY_PASSWORD=change-me-readonly
MINIO_ROOT_USER=cascade
MINIO_ROOT_PASSWORD=change-me-too
AWS_ACCESS_KEY_ID=cascade
AWS_SECRET_ACCESS_KEY=change-me-too
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
KAFKA_CLUSTER_ID=generate-once-and-keep
CASCADE__KAFKA__BOOTSTRAP_SERVERS=localhost:9092
CASCADE__SCORER__BENTO_URL=http://localhost:3000
CASCADE__HTTP__USER_AGENT=cascade-mlops-course-project/0.1
CASCADE_API_KEY=change-me
AIRFLOW_ADMIN_USER=admin
AIRFLOW_ADMIN_PASSWORD=change-me
GRAFANA_ADMIN_PASSWORD=change-me
```
Inside compose, services override hostnames (`kafka:19092`, `http://bento:3000`,
`http://minio:9000`, `http://mlflow:5000`).

`cascade.common.config.Settings` resolves each key from these sources, highest first:
1. keyword arguments (tests);
2. `CASCADE__SECTION__KEY` in the process environment;
3. `CASCADE__SECTION__KEY` in `.env`;
4. standard tool variables, process environment before `.env`, so nothing compose already shares is
   repeated: `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_READONLY_USER`,
   `POSTGRES_READONLY_PASSWORD`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` (section `s3`),
   `MLFLOW_TRACKING_URI`, `MLFLOW_S3_ENDPOINT_URL` (`s3.endpoint_url`);
5. `configs/default.yaml`.

Complex values are JSON (`CASCADE__SCOPE__CARRIERS='["UA","DL"]'`). A misspelled `CASCADE__` name
raises. Other variables in `.env` are ignored, and `os.environ` is never changed.

Two variables locate the files and are read from the process environment only:
`CASCADE_CONFIG_FILE` (otherwise the nearest `configs/default.yaml` searching upward from the
current directory, otherwise the one in the source tree) and `CASCADE_ENV_FILE` (otherwise `.env` in
the project root, the parent of `configs/`). Unit tests set `CASCADE_ENV_FILE` to `/dev/null` so they
never read a developer's `.env`.

## 4. Makefile targets (wrap `cascade` CLI and compose)
`setup, lint, fmt, typecheck, test, test-integration, smoke, up-core, up-stream, up-observe,
up-airflow, up-tools, up-all, down, ps, logs SERVICE=, check-core, kafka-topics, data-sample,
data-full, data-report, events, features, stats, train, tune, evaluate, ablations, promote
VERSION=, rollback, replay START= END= SPEED=, replay-stop, monitor, load-test, demo-days,
demo-skeleton, demo, report-assets, dvc-repro, dvc-push, clean-reports`.

CLI groups behind them (Typer): `cascade ref | ingest | normalize | validate | kafka | events |
features | train | evaluate | registry | replay | stream | live | monitor | report | demo`
(e.g. `cascade train retrain --cutoff ...`, `cascade registry gate --challenger 7`).

## 5. Resource sizing (approximate; measure and update)
| Profile set | Containers | RAM |
|---|---|---|
| core | kafka, postgres, redis, minio, mlflow | ~2.5 GB |
| + stream | bento, processor, scorer, label-sink, monitor, dashboard | +1.5–2 GB |
| + observe | prometheus, grafana, alertmanager, kafka-exporter | +0.6 GB |
| + airflow | airflow standalone | +1.5–2 GB (Airflow asks for ≥ 4 GB on its own docs; keep it optional) |
Training on the full window runs on the host/WSL venv, not in a container. Expected peak ≈ 6–8 GB
with float32 and horizon sampling; reduce `training.max_rows` if needed.

## 6. CI (GitHub Actions)
- `ci.yml` on push and PR: checkout → setup uv (cache) → `make lint` → `make typecheck` →
  `make test` (coverage report; ≥ 70% on `common/ events/ features/ rotation/`) → `make smoke`.
- `integration.yml` (manual dispatch and nightly, optional): `docker compose --profile core up -d`
  → `make test-integration` → logs on failure.
- `images.yml` (P2): build images on `main`; push to GHCR with `GITHUB_TOKEN`.
- Pre-commit: ruff, ruff-format, end-of-file-fixer, check-yaml, check-added-large-files (500 KB).

## 7. Testing strategy
| Kind | Location | Examples | Runs |
|---|---|---|---|
| Unit | `tests/unit/` | time normalization (2400, red-eye, DST both ways, negative delay); METAR ceiling/fltcat/wx flags; rotation linking and breaks; propagation worked examples (chapter 04 §5); congestion windows; stats smoothing; NAS duration parsing; config loading | CI |
| Property | `tests/unit/` (hypothesis) | `max_source_time ≤ snapshot_time`; event-log ordering invariants | CI |
| Metamorphic | `tests/unit/test_future_invariance.py` | perturb future events → identical snapshot | CI |
| Determinism | `tests/unit/` | event log and backfill rebuilt twice → identical hashes | CI |
| Parity | `tests/unit/test_parity.py` | batch backfill vs streaming engine over `InMemoryBus` with replay ordering → identical features and triggers; P1 also via Kafka in integration | CI (+ integration) |
| Data | GX suites | `bts_processed`, `metar_processed`, snapshot table checks | pipeline |
| Model | `tests/unit/test_model_contract.py` | bundle loads; output columns/ranges; monotonicity (raising `prop_delay_est_min` never lowers `p_del15`); schema-hash rejection; tiny model beats B0 on fixtures | CI |
| Service | `tests/unit/test_service.py` | BentoML service class called directly: score/explain/what_if contracts, 422 on schema mismatch | CI |
| Integration | `tests/integration/` | Kafka round trip; 1-day mini replay through compose; restart → no duplicate predictions | local / nightly |
| Load | `scripts/load_test.py` | latency report (chapter 06 §5) | manual |

## 8. Fixtures (`tests/fixtures/`, generated by `tests/fixtures/make_fixtures.py`, seeded)
- Synthetic BTS-format CSV: 3 airports (`AAA` America/New_York hub, `BBB` America/Chicago,
  `CCC` America/Los_Angeles), 4 tails, 2 days, about 30 legs including one cancellation, one
  diversion, one red-eye across midnight and time zones, one missing tail number.
- Synthetic IEM-format METAR CSV for the three airports with an IFR fog episode at `AAA`.
- One real AWC cache CSV sample and one NAS XML sample (structure as in chapter 02 §8), small.
- Expected-output files for the worked propagation examples.

## 9. DVC
- `dvc.yaml` stages: `ref_airports → ingest_bts → ingest_metar → normalize → validate →
  build_events → backfill_features → stats → train → evaluate`, with `deps`, `outs` and `params`
  read from `configs/default.yaml` sections.
- Remote: MinIO `s3://dvc` (`endpointurl http://localhost:9000`, credentials from env).
- Raw downloads are re-creatable from manifests; track processed outputs, events and features.

## 10. Reproducibility checklist (README section)
Pinned `uv.lock` and image tags; config hash logged in MLflow and `sim_runs`; DVC lock hash in
MLflow; fixed seeds; deterministic IDs; `make smoke` reproduces the fixture pipeline from scratch;
`dvc repro` rebuilds data artifacts.

## 11. Security basics
`.env` git-ignored; secrets only via env; ports on localhost; read-only DB user for Grafana and
the dashboard; validate and size-limit all external inputs (XML parser with entity expansion
disabled, e.g. `defusedxml`); no personal data; dependency audit (`uv pip audit` or `pip-audit`)
in CI as non-blocking info.

## 12. Kubernetes (P2)
`infra/k8s/` with kind: Deployments for bento (2 replicas) and scorer (HPA on CPU), ConfigMap from
`configs/default.yaml`, Secrets from `.env`. Only after everything else is solid.
