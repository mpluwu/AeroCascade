# Cascade

Cascade is a weather-aware flight-delay propagation risk platform for an airline Operations Control
Center, built only on public US data: BTS On-Time Performance and airport weather (METAR). It
replays history through Kafka as if it were live, keeps per-aircraft rotation state, scores each
flight with a calibrated LightGBM model and monitors the result.

This is the İTÜ YZV448E MLOps final project. The design is documented chapter by chapter in
[`docs/spec/`](docs/spec/README.md).

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) and `make`. On Ubuntu, LightGBM also needs the `libgomp1`
system package.

```bash
make setup   # uv venv with all extras, pre-commit hooks
make lint    # ruff check and ruff format --check
make test    # unit tests with coverage; never needs docker
make ci      # lint, typecheck, test and smoke: exactly the blocking steps of the CI workflow
make smoke   # the whole pipeline on synthetic fixtures in a temporary directory, about 5 s
make         # lists every target
```

`make ci` works in a fresh clone with no `.env`, no data and no docker. The workflow is in
[`.github/workflows/ci.yml`](.github/workflows/ci.yml). It also prints a dependency audit, which never
fails the build; run it locally with `uv audit --preview-features audit-command --locked`.

The CLI is installed into the venv: `uv run --locked --all-extras cascade --help`.

### Running the core services

Needs Docker with Compose v2.

```bash
make up-core      # creates .env if absent, builds, starts, waits; exits 0 only if the stack is really up
make check-core   # proves each service works, including an MLflow artifact round trip through MinIO
make ps           # shows the services, including the finished init jobs
make logs SERVICE=kafka
make down         # stops and removes the containers; volumes stay, so data is kept
```

`make up-core` generates `.env` on first use (`make env` does only that step). It holds a random
value for every secret, is git-ignored and has mode 600. `make env` never changes a value in it; after
a pull it only adds variables that are new in `.env.example`. No command prints a value.

Volumes stay tied to the credentials they were created with, and every clone on a machine shares them
because the compose project name is fixed. So keep `.env`:

- If it is gone and volumes exist, `make env` and `make up-core` refuse to generate a new one. Restore
  the old file, or erase all local Postgres, Kafka, Redis and MinIO data on purpose with `make down`
  and `docker volume rm cascade_postgres-data cascade_kafka-data cascade_minio-data cascade_redis-data`.
- To change a password, change it in the service first (for Postgres, `ALTER ROLE`), then in `.env`.
  Editing `.env` alone locks the stack out. `AWS_*` must keep matching `MINIO_ROOT_*`, and
  `KAFKA_CLUSTER_ID` must never change.
- If Postgres stays unhealthy on `make up-core`, one of its init scripts failed on first boot, and it
  will not run them again. Fix the cause (`make logs SERVICE=postgres`), then recreate that volume.

| Service | Address (localhost only) | Notes |
|---|---|---|
| Kafka | `localhost:9092` | containers use `kafka:19092`; `make kafka-topics` applies the config's topics |
| Postgres | `localhost:5432` | databases `cascade`, `mlflow`, `airflow`; read-only user for dashboards |
| Redis | `localhost:6379` | Feast online store |
| MinIO | `localhost:9000`, console `localhost:9001` | buckets `mlflow-artifacts`, `dvc`, `reports` |
| MLflow | `http://localhost:5000` | Postgres backend, artifacts on MinIO |

If something on your machine already holds port 5432, such as a native Postgres on Windows (Docker
Desktop publishes through the Windows host), set `CASCADE__POSTGRES__PORT` in `.env`. Compose and the
host-side tools both read that one variable. The other host ports are fixed in `docker-compose.yml`:
a `CASCADE__` override for them (`CASCADE__REDIS__PORT`, say) moves only the client, not the service.

Compose lets a variable exported in your shell beat `.env`. An exported `POSTGRES_*` therefore changes
what the containers get, and on a first boot it ties the volume to that value.

`make test-integration` runs the real checks against the running stack. `make test` never needs
docker.

### Data, model and a replay

`make demo-skeleton` does all of the following in one command and then measures how many seconds a
prediction takes to appear after its trigger (`reports/assets/skeleton_latency.json`). Step by step:

```bash
make data-sample   # BTS + METAR for scope.sample_month: download, reference, normalize (~15 min first time)
make events        # time-ordered event log
make features      # batch backfill of feature snapshots and airport states (sample month)
uv run cascade train skeleton   # model v0, registered as cascade-del15@champion (needs make up-core)
make feast-apply   # airport state for the network map and what-if (needs make up-core)
make up-stream     # bento, processor, scorer and label sink on top of core
make replay START=2026-07-15T00:00Z SPEED=600   # one simulated day in about 2.5 minutes
make replay-stop   # ends the active run with RUN_END(aborted)
make load-test     # BentoML /score under load, about 3.5 minutes -> reports/assets/latency.*
make restart-test  # kill processor and scorer mid-run; nothing lost or doubled -> reports/assets/restart_test.json
make ablations     # M1 without each feature group -> reports/assets/eval/ablations.* (needs a champion from make train)
make demo-days     # replay days ranked by hub weather and its delays -> reports/assets/demo_days.md
make demo          # checks the stack, then replays the best demo day; make demo DAY=2026-07-22 picks another
make report-assets # every figure, table and metric for the paper, listed in reports/assets/MANIFEST.md
```

The replay producer runs on the host and reads `data/events/`. Predictions land in
`cascade.predictions`, labels in `cascade.labels`, and each run has a row in `cascade.sim_runs`.
Before pacing starts, the replay loads Feast's statistics as of the run's start; during the run the
processor pushes airport state to Feast. A processor restarted mid-run, or started after a run
ended, rebuilds from the run's start offset and publishes only what it had not committed.

| Service | Address (localhost only) | Notes |
|---|---|---|
| BentoML | `http://localhost:3000` | `POST /score`, `/explain`, `/what_if`, `/model_info`; `/readyz`, `/metrics`; follows the MLflow aliases every 60 s |
| Processor | `http://localhost:8001/metrics`, `/healthz` | Prometheus format; healthz from the loop's heartbeat |
| Scorer | `http://localhost:8002/metrics`, `/healthz` | Prometheus format; pauses instead of dropping when BentoML or Postgres is away |
| OCC dashboard | `http://localhost:8501` | network map, at-risk flights with factors, rotation chain, model and data health, what-if; reads Postgres as the read-only user and Feast through BentoML |

### Monitoring (monitor service)

The `monitor` service (stream profile, `http://localhost:8003`) runs a pass every
`monitoring.run_interval_s` (30 s): data quality on 6-hour windows, drift and delayed-label
performance on operating days from 08:00 UTC that the run replays in full. Results go to
`cascade.monitoring_metrics` and `cascade.drift_reports`, Evidently's HTML to
`s3://reports/drift/{sim_run_id}/`. `/status` shows what the last pass did per run.

```bash
make monitor                                        # one pass over active runs, from the host
uv run cascade monitor run --sim-run-id sim-...     # one run; --force recomputes written windows
uv run cascade monitor calibrate --version 4        # a model's alert calibration (new models get it when trained)
```

Alerts (`docs/spec/07` §5) land in `cascade.alerts`: the Prometheus rules
([`infra/prometheus/rules/cascade.yml`](infra/prometheus/rules/cascade.yml)) through Alertmanager and
the monitor's webhook, the monitor's own rules after each pass. A PerformanceDrop starts the
Airflow DAG `cascade_retrain_on_alert`; `uv run cascade monitor ack ID` (or `--all`) takes an alert
off the open count.

A performance day needs its labels, which come with each flight's gate-out: replay at least to
12:00 UTC of the next day (`window end + 240 min`, plus late departures) to see one. The alert
rules compare a day with the champion's own test days (`docs/spec/07` §4-5).

### Retraining and promotion

A retrain follows from one instant, its cutoff ([ADR-007](docs/adr/007-sliding-window-retraining-gated-promotion.md)):
the last complete month before it is the holdout, the 24 months ending with the holdout train and
validate, and only labels known by the cutoff are used. The new version becomes `challenger`, so
BentoML scores it in shadow at once; only the gate makes it `champion`.

```bash
uv run cascade train retrain --cutoff 2026-07-01T00:00Z --reason manual   # ~13 min, 6.5 GB
uv run cascade registry gate --dry-run      # the decision, nothing changed
uv run cascade registry gate                # a pass moves champion; the old one becomes previous
uv run cascade registry aliases
make promote VERSION=5                      # by hand, with the reason recorded (drills)
make rollback                               # champion back to previous; BentoML follows within 60 s
```

### Metrics, boards and alerts (observe profile)

```bash
make up-observe    # prometheus, grafana, alertmanager, kafka-exporter on top of core (images only)
```

| Service | Address (localhost only) | Notes |
|---|---|---|
| Grafana | `http://localhost:3001` | user `admin`, password `GRAFANA_ADMIN_PASSWORD` in `.env`; folder *Cascade*: Service health, Stream, Model quality & drift |
| Prometheus | `http://localhost:9090` | scrapes bento, processor, scorer, kafka-exporter and alertmanager every 5 s; 7 days kept |
| Alertmanager | `http://localhost:9094` | every alert goes to the monitor service's webhook (`monitor:8003/alertmanager`) |
| kafka-exporter | `http://localhost:9308/metrics` | consumer lag of the `cascade-*` groups |

The boards are files in [`infra/grafana/dashboards/`](infra/grafana/dashboards/) and the UI cannot
save over them: to change one, edit it in Grafana, export its JSON (Share, Export) and replace the
file. Grafana reads Postgres as the read-only role. The model-quality board shows windows of
*simulated* time, so it is keyed on the `Sim run` selector, not on Grafana's wall-clock time picker.
Grafana keeps its admin password in `grafana-data` from the first start on; changing
`GRAFANA_ADMIN_PASSWORD` later does not change it (`grafana cli admin reset-admin-password` does).

### Orchestration (airflow profile)

```bash
make up-airflow    # builds cascade-airflow:3.3.2 (Cascade in /opt/cascade-venv) and starts it on top of core
```

Airflow runs at `http://localhost:8080` (`airflow standalone`, LocalExecutor, metadata in the
Postgres database `airflow`). **Dev-only login:** one admin user, `AIRFLOW_ADMIN_USER` with
`AIRFLOW_ADMIN_PASSWORD` from `.env`; fine on localhost, not for anything reachable from outside.

| DAG | Schedule | What it does |
|---|---|---|
| `cascade_ingest_bts_monthly` | daily 05:17 UTC | asks BTS for the month after the newest ingested one; once published: download, normalize, validate, events, statistics, features, then a tuned retrain cut at the month's end |
| `cascade_train_challenger` | triggered | `cascade train retrain-dataset` then `train retrain` at `conf.cutoff`, then the gate |
| `cascade_retrain_on_alert` | triggered by the monitor (REST) | the same, with the cutoff of a PerformanceDrop |
| `cascade_evaluate_and_promote` | triggered | `cascade registry gate`; a rejection ends *skipped*, not failed |
| `cascade_monitoring` | hourly | `cascade monitor run --all-active` |

Every task is one `cascade` command ([ADR-008](docs/adr/008-airflow-calls-cli-in-isolated-venv.md)),
so a task can be rerun by hand with the same command. The image installs the code non-editable:
after a change under `src/`, `make up-airflow` rebuilds it. In a new setup every DAG starts paused
and must be unpaused in the Airflow UI before it runs; a triggered run of a paused DAG waits as
*queued*. Once unpaused, `cascade_ingest_bts_monthly` ingests a newly published BTS month and
retrains on its own. `cascade_evaluate_and_promote` stays paused by a human decision (2026-12-07):
new-month models now see the replay months, so a gate pass waits for a person.

Drill logs (`docs/spec/07` §8) go to `reports/assets/drills/`: `uv run cascade report drill
--drill A --sim-run-id SIM` reads a drill's sim run back from Postgres (alerts, window metrics) and
the retrains its alerts started from Airflow; Drill D's comes from Airflow's REST API:
`uv run cascade report drill-d --monthly-run RUN --retrain-run RUN --challenger N`.

### Full window (Phase 2 and later)

The full window (`scope.data_start` to `scope.data_end`) is a DVC pipeline (`dvc.yaml`); each step
reruns only when its inputs or parameters changed.

```bash
make data-full       # BTS + METAR for the whole window: download (~3 GB raw), validate, normalize
make stats           # monthly statistics from data known before each month
make features-full   # feature snapshots, months in parallel (features.backfill_workers; ~11 min with 4)
make dataset         # train / valid / test splits by departure date, with a manifest (~15 min, 6 GB)
make evaluate        # baselines B0-B3 on valid and test -> reports/eval/baselines and MLflow (~75 s, 6 GB)
make dvc-push        # store the outputs in MinIO (needs make up-core)
```

Batch/stream parity through the real stack: replay a window at full speed, then compare the stored
predictions' feature vectors with the backfill on every feature.

```bash
uv run cascade replay run --start 2026-07-15T06:00Z --end 2026-07-15T12:00Z --max-speed
make parity SIM_RUN_ID=sim-...   # -> reports/assets/parity_kafka.json; exits 1 on any difference
```

### Online features (Feast)

Feast serves airport state and statistics to the dashboard and the what-if API; models never read
it (ADR-003). The definitions live in `cascade.featurestore` and are exposed to the Feast CLI by
[`feature_repo/`](feature_repo/) (`feature_store.sim.yaml`, project `cascade_sim`, Redis db 0;
`feature_store.live.yaml`, project `cascade_live`, db 1). The registry is a file under
`data/feast/{sim,live}/`.

```bash
make feast-apply                              # register entities, views and the what-if service (needs up-core)
make feast-materialize AS_OF=2026-07-15T14:00Z   # statistics, and backfilled airport state, as of that instant
uv run cascade feast show --airports SFO,ORD     # the latest online airport state
```

A what-if score against the sim clock (the latest pushed airport state):

```bash
curl -s -X POST localhost:3000/what_if -H 'content-type: application/json' -d '{"request": {"carrier": "UA",
  "origin": "SFO", "dest": "ORD", "sched_dep_local": "2026-07-20T07:00:00", "sched_block_min": 255,
  "inbound": {"status": "departed", "sched_arr_utc": "2026-07-20T13:05:00Z", "dep_delay_min": 55}}}'
```

`materialize` always takes an explicit instant, never wall-clock time, so a sim of July 2026 sees
July's statistics. During a replay the processor pushes `airport_state` every
`feast.push_interval_min` simulated minutes. The same Feast CLI also works:
`uv run feast -c feature_repo -f feature_repo/feature_store.sim.yaml feature-views list`.

## Configuration

Every setting lives in [`configs/default.yaml`](configs/default.yaml). Override one key with
`CASCADE__SECTION__KEY=value`, for example `CASCADE__KAFKA__BOOTSTRAP_SERVERS=kafka:19092` or, as
JSON, `CASCADE__SCOPE__CARRIERS='["UA","DL"]'`. A misspelled `CASCADE__` section or key raises an
error, unless its value is empty: an empty value counts as unset.
Credentials never go in the YAML: they live in `.env`, which `make env` generates.
The full precedence order is in [`docs/spec/08_infrastructure_ci_testing.md`](docs/spec/08_infrastructure_ci_testing.md) §3.

## Documentation

Start with the specification at [`docs/spec/README.md`](docs/spec/README.md). Design decisions with their
trade-offs are in [`docs/adr/`](docs/adr/); most are still `proposed` and get completed as they are
implemented. Operating the platform (start and stop, simulations, a new month, promotion and
rollback, what to do about each alert, common failures) is in [`docs/runbook.md`](docs/runbook.md).
