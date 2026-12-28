SHELL := bash
.DEFAULT_GOAL := help

# --locked fails on a stale lock instead of quietly re-resolving it; --all-extras is needed because
# plain `uv run` would install only the base dependencies and so would miss ruff, mypy and pytest.
UV_RUN := uv run --locked --all-extras

COMPOSE_CORE := docker compose --profile core
# ps, logs and down start nothing, so they must work without .env and must never create it: a new .env
# holds new secrets, and existing volumes stay tied to the old ones. The template only satisfies
# compose's required-variable checks here; its placeholders reach no container.
COMPOSE_ENV_FILE := $(if $(wildcard .env),,--env-file .env.example)
COMPOSE_ALL := docker compose $(COMPOSE_ENV_FILE) --profile "*"
CORE_LONG_RUNNING := kafka postgres redis minio mlflow
CORE_INIT_JOBS := kafka-init minio-init
COMPOSE_STREAM := docker compose --profile core --profile stream
STREAM_LONG_RUNNING := bento processor scorer label-sink monitor dashboard
COMPOSE_OBSERVE := docker compose --profile core --profile observe
COMPOSE_AIRFLOW := docker compose --profile core --profile airflow
OBSERVE_LONG_RUNNING := prometheus alertmanager grafana kafka-exporter
# Long enough for a first start, which also runs MLflow's database migrations.
UP_TIMEOUT_S ?= 300

SERVICE ?=
VERSION ?=
START ?=
END ?=
SPEED ?= 300
AS_OF ?=
SIM_RUN_ID ?=

# A stub prints the task that delivers it and fails, so no script can mistake it for finished work.
not_implemented = @echo "make $@: not implemented yet (planned as $(1))" >&2; exit 1

.PHONY: help setup env lint fmt typecheck test ci test-integration smoke \
	up-core up-stream up-observe up-airflow up-tools up-all down ps logs check-core kafka-topics \
	data-sample data-full data-report events features features-full dataset stats feast-apply feast-materialize \
	train tune evaluate ablations \
	initial-gate model-card promote rollback replay replay-stop parity restart-test monitor load-test demo-days demo-skeleton demo \
	report-assets dvc-repro dvc-push clean-reports

help: ## List the targets
	@grep -hE '^[a-z][a-z-]*:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  %-18s %s\n", $$1, $$2}'

setup: ## Create the uv venv with all extras and install the pre-commit hooks
	uv sync --locked --all-extras
	$(UV_RUN) pre-commit install

env: ## Create .env with random secrets, or add new template variables to an existing one; values are kept
	python3 scripts/init_env.py

# A real file target: compose cannot start without it. The script generates it only when it is absent,
# and refuses if data volumes tied to an earlier .env still exist.
.env:
	python3 scripts/init_env.py

lint: ## Check lint and formatting without changing files
	$(UV_RUN) ruff check .
	$(UV_RUN) ruff format --check .

fmt: ## Apply safe lint fixes, then format
	$(UV_RUN) ruff check --fix --exit-zero .
	$(UV_RUN) ruff format .

typecheck: ## Run mypy on the package, then --strict on the packages that must be strict
	$(UV_RUN) mypy src/cascade
	$(UV_RUN) mypy --strict src/cascade/common src/cascade/events src/cascade/features src/cascade/rotation

test: ## Run unit tests with coverage; never needs docker
	$(UV_RUN) pytest tests/unit --cov --cov-report=term-missing

# Prerequisites and no recipe of its own: these are the blocking steps of .github/workflows/ci.yml, and
# tests/unit/test_ci_workflow.py fails if the two lists ever differ.
ci: lint typecheck test smoke ## Run the same checks as CI, in the same order; needs no docker and no .env

test-integration: ## Run tests that need docker services; start them first with make up-core
	$(UV_RUN) pytest tests/integration -m integration

smoke: ## Run the whole pipeline on synthetic fixtures, no docker and no network
	$(UV_RUN) python scripts/smoke.py

# `up --wait` cannot judge a one-shot job with no dependents, and is wrong both ways (measured on
# Compose 5.6.1): it fails with "exited (0)" if the job already finished, and calls it healthy if it
# is still running, so a job that fails later still gives exit 0. So --wait gets only the long-running
# services, which also covers minio-init because mlflow depends on it. kafka-init then starts on its
# own, and `compose wait` reports each job's real exit code, whenever the job finishes.
up-core: .env ## Build and start the core services; exits 0 only when all are healthy and init jobs succeeded
	$(COMPOSE_CORE) build
	@$(COMPOSE_CORE) up --detach --wait --wait-timeout $(UP_TIMEOUT_S) $(CORE_LONG_RUNNING) || { \
		echo "make up-core: services did not become healthy, see: make ps, make logs SERVICE=<name>" >&2; \
		echo "A Postgres that stays unhealthy did not finish its init scripts: see README." >&2; exit 1; }
	$(COMPOSE_CORE) up --detach kafka-init
	@for job in $(CORE_INIT_JOBS); do \
		timeout $(UP_TIMEOUT_S) $(COMPOSE_CORE) wait $$job >/dev/null 2>&1 || { \
			echo "make up-core: init job $$job failed, see: make logs SERVICE=$$job" >&2; exit 1; }; \
	done

# Same pattern as up-core: build, then --wait on long-running services only. bento becomes healthy
# only once it has loaded the champion: the skeleton (`cascade train skeleton`) or a promoted M1.
# The mounted folders are created first: docker creates a missing one as root, and then neither
# `cascade feast apply` nor `make stats` can write there.
up-stream: up-core ## Start core plus bento and the stream workers; exits 0 only when all are healthy
	@mkdir -p data/feast data/reference data/features/stats
	$(COMPOSE_STREAM) build $(STREAM_LONG_RUNNING)
	@$(COMPOSE_STREAM) up --detach --wait --wait-timeout $(UP_TIMEOUT_S) $(STREAM_LONG_RUNNING) || { \
		echo "make up-stream: services did not become healthy, see: make ps, make logs SERVICE=<name>" >&2; \
		echo "bento needs a champion in MLflow: run uv run cascade train skeleton first." >&2; exit 1; }

# Images only, nothing to build. The stream profile is what these watch but is not required: a target
# that is down shows as DOWN on the service-health board, and the other targets carry on.
up-observe: up-core ## Start prometheus, grafana (:3001), alertmanager, kafka-exporter; exits 0 only when all are healthy
	@$(COMPOSE_OBSERVE) up --detach --wait --wait-timeout $(UP_TIMEOUT_S) $(OBSERVE_LONG_RUNNING) || { \
		echo "make up-observe: services did not become healthy, see: make ps, make logs SERVICE=<name>" >&2; exit 1; }

# Builds the Airflow image (Cascade in /opt/cascade-venv, ADR-008) and waits for the API server.
# Its tasks write data/ and reports/ as the host user, so both must exist before docker mounts them.
up-airflow: up-core ## Start Airflow (:8080, admin password in .env) with the Cascade DAGs; exits 0 when healthy
	@mkdir -p data reports
	$(COMPOSE_AIRFLOW) build airflow
	@$(COMPOSE_AIRFLOW) up --detach --wait --wait-timeout $(UP_TIMEOUT_S) airflow || { \
		echo "make up-airflow: airflow did not become healthy, see: make logs SERVICE=airflow" >&2; exit 1; }

up-tools: ## Start kafka-ui (T7.11)
	$(call not_implemented,T7.11)

up-all: up-stream up-observe up-airflow ## Start core, stream, observe and airflow (6 GB at rest, about 13 GB in a retrain)

down: ## Stop and remove all compose services; volumes stay, so data is kept
	$(COMPOSE_ALL) down

ps: ## Show compose services, including finished init jobs
	$(COMPOSE_ALL) ps --all

logs: ## Follow one service's logs: make logs SERVICE=kafka
	$(COMPOSE_ALL) logs --follow $(SERVICE)

check-core: ## Prove the running core services work; exits 1 if any check fails
	$(UV_RUN) cascade check core

kafka-topics: ## Create the Kafka topics from config, from the host
	$(UV_RUN) cascade kafka create-topics

# Order matters: the airport reference is built from the filtered BTS month, and the METAR stations
# come from the reference. Every step skips work whose output is already complete.
data-sample: ## Ingest and normalize the sample month (scope.sample_month)
	$(UV_RUN) cascade ingest bts
	$(UV_RUN) cascade ref airports
	$(UV_RUN) cascade ingest metar
	$(UV_RUN) cascade normalize flights
	$(UV_RUN) cascade normalize metar

# The DVC pipeline is the one place that knows the window (dvc.yaml reads it from the config), so
# the full data build is its stages up to normalization, validation included.
data-full: ## Ingest, validate and normalize the whole window from scope.stats_start to scope.data_end
	$(UV_RUN) dvc repro normalize_flights normalize_metar

data-report: ## Export the full-window data report to reports/assets/data/
	$(UV_RUN) cascade report data

events: ## Build the event log for the sample month and its neighbouring partitions
	$(UV_RUN) cascade events build

features: ## Backfill feature snapshots for the sample month
	$(UV_RUN) cascade features backfill

features-full: ## Backfill feature snapshots for the whole window, months in parallel (dvc stage)
	$(UV_RUN) dvc repro backfill_features

dataset: ## Build the train, valid and test splits from the snapshots (dvc stage dataset)
	$(UV_RUN) dvc repro dataset

stats: ## Compute the monthly statistics for the whole window (dvc stage stats)
	$(UV_RUN) dvc repro stats

# The registry is a file under data/feast/, read by the containers through a read-only mount; Redis
# must be up (make up-core). Safe to repeat.
feast-apply: ## Register the Feast sim project (entities, views, what-if service); needs up-core
	$(UV_RUN) cascade feast apply

feast-materialize: feast-apply ## Load Feast online stats (and backfilled airport state) as of AS_OF=2026-07-15T06:00Z
	@test -n "$(AS_OF)" || { echo "make feast-materialize: set AS_OF, e.g. AS_OF=2026-07-15T06:00Z" >&2; exit 1; }
	$(UV_RUN) cascade feast export-stats
	$(UV_RUN) cascade feast materialize --as-of "$(AS_OF)"

train: ## Train M1 (tuning per training.tuning.enabled), evaluate it, register a challenger (needs up-core)
	$(UV_RUN) cascade train model

tune: ## Train M1 with the Optuna search whatever the config says (needs up-core)
	$(UV_RUN) cascade train model --tune

evaluate: ## Fit and evaluate baselines B0-B3 into reports/eval/baselines (needs up-core for MLflow)
	$(UV_RUN) cascade evaluate baselines

# Five fits with the champion's parameters: nothing removed (it must reproduce the champion), then
# without rotation, weather, congestion and statistics. Needs `make dataset` and a champion.
ablations: ## Refit M1 without each feature group (five fits; needs up-core) -> reports/assets/eval/ablations.*
	$(UV_RUN) cascade evaluate ablations

initial-gate: ## Gate the challenger against the baselines on test; champion if it passes (needs up-core)
	$(UV_RUN) cascade registry initial-gate

model-card: ## Regenerate docs/model_card.md from the champion in MLflow (needs up-core)
	$(UV_RUN) cascade train model-card --alias champion

promote: ## Make a version champion by hand: make promote VERSION=n (the old champion becomes previous)
	@test -n "$(VERSION)" || { echo "make promote: set VERSION, e.g. VERSION=5" >&2; exit 1; }
	$(UV_RUN) cascade registry promote "$(VERSION)"

rollback: ## Move champion back to the previous version; BentoML follows within a minute
	$(UV_RUN) cascade registry rollback

replay: ## Start a simulation run: make replay START=2026-07-15T00:00Z [END=...] SPEED=300
	@test -n "$(START)" || { echo "make replay: set START, e.g. START=2026-07-15T00:00Z" >&2; exit 1; }
	$(UV_RUN) cascade replay run --start "$(START)" $(if $(END),--end "$(END)",) --speed $(SPEED)

parity: ## Compare a finished sim run's predictions with the batch backfill: make parity SIM_RUN_ID=sim-...
	@test -n "$(SIM_RUN_ID)" || { echo "make parity: set SIM_RUN_ID, e.g. from a --max-speed replay" >&2; exit 1; }
	$(UV_RUN) cascade features parity --sim-run-id "$(SIM_RUN_ID)"

replay-stop: ## Stop the running simulation; it ends with RUN_END(aborted)
	$(UV_RUN) cascade replay stop

# The monitor service (make up-stream) runs the same pass every monitoring.run_interval_s seconds.
monitor: ## Run one monitoring pass over active sim runs: drift, data quality, delayed-label performance
	$(UV_RUN) cascade monitor run --all-active

# About 3.5 minutes: three scenarios of 10 s warm-up plus 60 s measured, open loop, against the running
# bento. Results are written whatever they show; the target is p99 <= 150 ms for batches up to 64.
# About 5 minutes: a 6-hour window at 120x with three SIGKILLs (processor, scorer, both) on schedule.
restart-test: ## Kill processor and scorer mid-run; check nothing lost or duplicated (needs up-stream)
	$(UV_RUN) python scripts/restart_test.py

load-test: ## Load-test BentoML /score (needs make up-stream) -> reports/assets/latency.{json,png,csv}
	$(UV_RUN) python scripts/load_test.py

demo-days: ## Find good demo days (T7.11)
	$(call not_implemented,T7.11)

# Every step is safe to repeat: downloads and a registered champion are kept, the rest is rebuilt.
demo-skeleton: ## One command end to end: data, model, stack, a 6-hour replay at 300x, latency, assets
	$(MAKE) data-sample events features up-core feast-apply
	$(UV_RUN) cascade train skeleton --if-missing
	$(MAKE) up-stream
	$(UV_RUN) cascade demo skeleton
	$(MAKE) report-assets

demo: ## Run the scripted full demo (T7.11)
	$(call not_implemented,T7.11)

report-assets: ## Export the figures, tables and metrics that exist so far (completed by T6.1)
	$(UV_RUN) cascade report assets

dvc-repro: ## Rebuild the data pipeline (dvc.yaml) where its inputs changed
	$(UV_RUN) dvc repro

# DVC reads the S3 credentials from the environment, and .env is where they live; the recipe is
# silent so no value is echoed, and nothing is written to .dvc/config.
dvc-push: .env ## Push DVC-tracked data to MinIO (s3://dvc); needs make up-core
	@set -a && . ./.env && set +a && $(UV_RUN) dvc push

clean-reports: ## Remove generated reports (T6.1)
	$(call not_implemented,T6.1)
