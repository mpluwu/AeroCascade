# 08 — Infrastructure, CI and testing

## 1. Docker Compose
One `docker-compose.yml` with profiles `core, stream, observe, airflow` (P1: `live`). Every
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
      KAFKA_LOG_DIRS: /var/lib/kafka/data   # the image's default is /tmp/kraft-combined-logs
      CLUSTER_ID: ${KAFKA_CLUSTER_ID:?run make env to create .env}
    volumes: [kafka-data:/var/lib/kafka/data]
    healthcheck:
      test: ["CMD-SHELL", "/opt/kafka/bin/kafka-broker-api-versions.sh --bootstrap-server localhost:9092 >/dev/null 2>&1"]
      interval: 10s
      retries: 12
```
- `postgres`: mounts `infra/sql/` into `/docker-entrypoint-initdb.d/` (creates `mlflow`,
  `airflow`, `cascade` DBs and the cascade schema) plus a read-only Grafana user. The healthcheck asks
  over TCP for a marker that `999_init_complete.sql` writes last. A failed init script would otherwise
  go unnoticed: the restart policy starts the server again, the entrypoint skips init for good because
  the data directory exists, and `pg_isready` reports a database with no schema as ready. TCP matters
  too, since init scripts run on a temporary server on the unix socket only.
- `minio-init`: creates buckets `mlflow-artifacts`, `dvc`, `reports` with
  `mc --config-dir /tmp/.mc mb --ignore-existing ...`. Credentials come from `MC_HOST_local`, because
  `mc alias set` would show the password on a command line.
- `mlflow`: `mlflow server --host 0.0.0.0 --port 5000 --workers 2 --artifacts-destination
  s3://mlflow-artifacts --allowed-hosts mlflow:5000,localhost:5000,127.0.0.1:5000` with
  `MLFLOW_S3_ENDPOINT_URL=http://minio:9000`. The backend URI holds a password, so it goes through
  `MLFLOW_BACKEND_STORE_URI` and never an argument. `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` drops
  a job runner Cascade does not use (see §5).
- `make up-core` does not hand everything to `up --wait`, which misjudges a one-shot job with no
  dependents in both directions. `--wait` gets the long-running services, and
  `docker compose wait` reports each init job's real exit code.

## 2. Images
| Dockerfile | Base | Contents | Used by |
|---|---|---|---|
| `infra/docker/app.Dockerfile` | `python:3.11-slim` | multi-stage uv install; build arg `EXTRAS` | processor, scorer, label-sink, monitor, dashboard, kafka-init, live pollers |
| `infra/docker/mlflow.Dockerfile` | `python:3.11-slim` | mlflow, psycopg2-binary, boto3 | mlflow |
| `infra/docker/app.Dockerfile` with `EXTRAS=serve` | `python:3.11-slim` | `[serve]` extra, runs `bentoml serve`; replaces the planned `bento.Dockerfile` (T1.8) | bento |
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
CASCADE__POSTGRES__PORT=5432
CASCADE__SCORER__BENTO_URL=http://localhost:3000
CASCADE_API_KEY=change-me
AIRFLOW_ADMIN_USER=admin
AIRFLOW_ADMIN_PASSWORD=change-me
GRAFANA_ADMIN_PASSWORD=change-me
```
Inside compose, services override hostnames (`kafka:19092`, `http://bento:3000`,
`http://minio:9000`, `http://mlflow:5000`).

`make env` runs `scripts/init_env.py`, which creates `.env` from this template with a random value
for every placeholder and ties `AWS_*` to `MINIO_ROOT_*`. It never changes an existing value: on an
existing file it only appends variables that are new in the template. It refuses to create a new file
while the project's data volumes exist, since they stay tied to the secrets of the earlier one.
`CASCADE__POSTGRES__PORT` is also what compose publishes on the host, so a machine with another
Postgres on 5432 changes one line. Containers always use `postgres:5432`.

`cascade.common.config.Settings` resolves each key from these sources, highest first:
1. keyword arguments (tests);
2. `CASCADE__SECTION__KEY` in the process environment;
3. `CASCADE__SECTION__KEY` in `.env`;
4. standard tool variables, process environment before `.env`, so nothing compose already shares is
   repeated: `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_READONLY_USER`,
   `POSTGRES_READONLY_PASSWORD`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` (section `s3`),
   `MLFLOW_TRACKING_URI`, `MLFLOW_S3_ENDPOINT_URL` (`s3.endpoint_url`), `AIRFLOW_ADMIN_USER` and
   `AIRFLOW_ADMIN_PASSWORD` (section `airflow`, for the monitor's DAG trigger);
5. `configs/default.yaml`.

Complex values are JSON (`CASCADE__SCOPE__CARRIERS='["UA","DL"]'`). A misspelled `CASCADE__` section
or key raises, including a `training.horizon_sampling` key that is neither minutes nor `default`. An
empty value counts as unset, so a misspelled name with an empty value is skipped, and a complete new
entry in `kafka.topics` is a new topic rather than a typo. Other variables in `.env` are ignored, and
loading settings never changes `os.environ`.

Two variables locate the files and are read from the process environment only:
`CASCADE_CONFIG_FILE` (otherwise the nearest `configs/default.yaml` searching upward from the
current directory, otherwise the one in the source tree) and `CASCADE_ENV_FILE` (otherwise `.env` in
the project root, the parent of `configs/`). Unit tests set `CASCADE_ENV_FILE` to `/dev/null` so they
never read a developer's `.env`.

## 4. Makefile targets (wrap `cascade` CLI and compose)
`help, setup, env, lint, fmt, typecheck, test, ci, test-integration, smoke, up-core, up-stream,
up-observe, up-airflow, up-all, down, ps, logs SERVICE=, check-core, kafka-topics, data-sample,
data-full, data-report, events, features, features-full, dataset, stats, feast-apply,
feast-materialize AS_OF=, train, tune, evaluate, ablations, initial-gate, model-card, promote
VERSION=, rollback, replay START= END= SPEED=, replay-stop, parity SIM_RUN_ID=, restart-test,
monitor, load-test, demo-days, demo-skeleton, demo DAY= SPEED=, report-assets, dvc-repro, dvc-push`.

CLI groups behind them (Typer): `cascade ref | ingest | normalize | validate | kafka | events |
features | train | evaluate | registry | feast | replay | stream | monitor | report | demo | check`
(e.g. `cascade train retrain --cutoff ...`, `cascade registry gate --challenger 7`,
`cascade check core [--no-docker]`).

## 5. Resource sizing (core measured, the others approximate; measure and update)
| Profile set | Containers | RAM |
|---|---|---|
| core | kafka, postgres, redis, minio, mlflow | about 1.6 GiB at idle (measured below) |
| + stream | bento, processor, scorer, label-sink, monitor, dashboard | +1.5–2 GB |
| + observe | prometheus, grafana, alertmanager, kafka-exporter | about 0.4 GiB (measured 2026-11-08: grafana 309 MiB, prometheus 52 MiB, alertmanager 25 MiB, kafka-exporter 10 MiB) |
| + airflow | airflow standalone | +1.5–2 GB (Airflow asks for ≥ 4 GB on its own docs; keep it optional) |
Core, measured 2026-11-05 with `docker stats --no-stream` on a stack idle for 7 hours with no data
loaded: kafka 922 MiB, mlflow 629 MiB, minio 89 MiB, postgres 31 MiB, redis 4 MiB; about 1.6 GiB in
total. Just after startup the same stack used about 1.1 GiB (kafka 403 MiB): Kafka's JVM runs with a
1 GiB heap and grows towards it with no data at all, so plan for that figure. Postgres and MinIO will
also grow with replay data. MLflow
runs 2 uvicorn workers with its job runner off. With the job runner on it used 2.13 GiB, since
`--workers` does not limit that part. Kafka uses about 30% of one core at idle (mean of the samples,
peaks over 100%), mostly because its healthcheck starts a JVM every 10 s. Images: `cascade-mlflow`
1.41 GB, `cascade-app:stream` 1.01 GB, `apache/kafka` 686 MB, `postgres` 642 MB, `minio` 399 MB,
`redis` 170 MB.

Training on the full window runs on the host/WSL venv, not in a container. Expected peak ≈ 6–8 GB
with float32 and horizon sampling; reduce `training.max_rows` if needed.

## 6. CI (GitHub Actions)
- `ci.yml` on push and PR: checkout → setup uv (cache) → `make lint` → `make typecheck` →
  `make test` (coverage report; ≥ 70% on `common/ events/ features/ rotation/`) → `make smoke`
  (`scripts/smoke.py`, added by T1.10). `make ci` runs the same make commands locally,
  and `tests/unit/test_ci_workflow.py` fails if the two differ.
- `integration.yml` (manual dispatch and nightly, optional): `make up-core`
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
- `dvc.yaml` stages: `ingest_bts → ref_airports → ingest_metar → normalize_flights,
  normalize_metar → build_events` (T2.6), later `→ backfill_features → stats → train → evaluate`,
  with `deps`, `outs` and `params` read from `configs/default.yaml` sections. Validation runs inside
  the normalize stages, so a partition is written only after its critical rules pass.
- Remote: MinIO `s3://dvc` (`endpointurl http://localhost:9000`, credentials from env).
- Raw downloads are re-creatable from manifests; track processed outputs, events and features.

## 10. Reproducibility checklist (README section)
Pinned `uv.lock` and image tags; config hash logged in MLflow and `sim_runs`; DVC lock hash in
MLflow; fixed seeds; deterministic IDs; `make smoke` reproduces the fixture pipeline from scratch;
`dvc repro` rebuilds data artifacts.

## 11. Security basics
`.env` git-ignored; secrets only via env; ports on localhost; read-only DB user for Grafana and
the dashboard; validate and size-limit all external inputs (XML parser with entity expansion
disabled, e.g. `defusedxml`); no personal data; dependency audit (`uv audit`, experimental in uv
0.13.7, which has no `uv pip audit`) in CI as non-blocking info.

## 12. Kubernetes (P2)
`infra/k8s/` with kind: Deployments for bento (2 replicas) and scorer (HPA on CPU), ConfigMap from
`configs/default.yaml`, Secrets from `.env`. Only after everything else is solid.
