SHELL := bash
.DEFAULT_GOAL := help

# --locked fails on a stale lock instead of quietly re-resolving it; --all-extras is needed because
# plain `uv run` would install only the base dependencies and so would miss ruff, mypy and pytest.
UV_RUN := uv run --locked --all-extras

SERVICE ?=
VERSION ?=
START ?=
END ?=
SPEED ?= 300

# A stub prints the task that delivers it and fails, so no script can mistake it for finished work.
not_implemented = @echo "make $@: not implemented yet, delivered by $(1) (see the task list)" >&2; exit 1

.PHONY: help setup lint fmt typecheck test test-integration smoke \
	up-core up-stream up-observe up-airflow up-tools up-all down ps logs check-core kafka-topics \
	data-sample data-full data-report events features stats train tune evaluate ablations \
	promote rollback replay replay-stop monitor load-test demo-days demo-skeleton demo \
	report-assets dvc-repro dvc-push clean-reports

help: ## List the targets
	@grep -hE '^[a-z][a-z-]*:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  %-18s %s\n", $$1, $$2}'

setup: ## Create the uv venv with all extras and install the pre-commit hooks
	uv sync --locked --all-extras
	$(UV_RUN) pre-commit install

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

test-integration: ## Run tests that need docker services (T1.8)
	$(call not_implemented,T1.8)

smoke: ## Run the whole pipeline on synthetic fixtures, no docker (T1.10)
	$(call not_implemented,T1.10)

up-core: ## Start kafka, postgres, redis, minio, mlflow (T0.3)
	$(call not_implemented,T0.3)

up-stream: ## Start bento and the streaming workers (T1.8)
	$(call not_implemented,T1.8)

up-observe: ## Start prometheus, grafana, alertmanager, kafka-exporter (T5.1)
	$(call not_implemented,T5.1)

up-airflow: ## Start airflow (T5.4)
	$(call not_implemented,T5.4)

up-tools: ## Start kafka-ui (T7.11)
	$(call not_implemented,T7.11)

up-all: ## Start every profile (T5.4)
	$(call not_implemented,T5.4)

down: ## Stop all compose services (T0.3)
	$(call not_implemented,T0.3)

ps: ## Show compose services (T0.3)
	$(call not_implemented,T0.3)

logs: ## Follow one service's logs: make logs SERVICE=kafka (T0.3)
	$(call not_implemented,T0.3)

check-core: ## Health-check the running core services (T0.3)
	$(call not_implemented,T0.3)

kafka-topics: ## Create the Kafka topics from config (T0.3)
	$(call not_implemented,T0.3)

data-sample: ## Ingest and normalize the sample month (T1.2 and T1.3)
	$(call not_implemented,T1.2 and T1.3)

data-full: ## Ingest, validate and normalize the full window (T2.1 to T2.3)
	$(call not_implemented,T2.1 to T2.3)

data-report: ## Export the data report (T2.5)
	$(call not_implemented,T2.5)

events: ## Build the event log (T1.4)
	$(call not_implemented,T1.4)

features: ## Backfill feature snapshots (T1.5)
	$(call not_implemented,T1.5)

stats: ## Compute the monthly stats (T3.1)
	$(call not_implemented,T3.1)

train: ## Train a model (T1.6)
	$(call not_implemented,T1.6)

tune: ## Tune hyperparameters with Optuna (T3.8)
	$(call not_implemented,T3.8)

evaluate: ## Evaluate against baselines (T3.7)
	$(call not_implemented,T3.7)

ablations: ## Run the ablation study (T7.4)
	$(call not_implemented,T7.4)

promote: ## Promote a model: make promote VERSION=n (T5.5)
	$(call not_implemented,T5.5)

rollback: ## Move champion back to the previous version (T5.5)
	$(call not_implemented,T5.5)

replay: ## Start a simulation run: make replay START=... END=... SPEED=300 (T1.8)
	$(call not_implemented,T1.8)

replay-stop: ## Stop the running simulation (T1.8)
	$(call not_implemented,T1.8)

monitor: ## Run one monitoring pass over active sim runs (T5.2)
	$(call not_implemented,T5.2)

load-test: ## Run the serving load test (T4.6)
	$(call not_implemented,T4.6)

demo-days: ## Find good demo days (T7.11)
	$(call not_implemented,T7.11)

demo-skeleton: ## Run the Phase 1 thin demo (T1.10)
	$(call not_implemented,T1.10)

demo: ## Run the scripted full demo (T7.11)
	$(call not_implemented,T7.11)

report-assets: ## Export figures, tables and metrics for the reports (T6.1)
	$(call not_implemented,T6.1)

dvc-repro: ## Rebuild data artifacts with DVC (T2.6)
	$(call not_implemented,T2.6)

dvc-push: ## Push DVC-tracked data to the MinIO remote (T2.6)
	$(call not_implemented,T2.6)

clean-reports: ## Remove generated reports (T6.1)
	$(call not_implemented,T6.1)
