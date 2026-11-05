# Cascade

Cascade is a weather-aware flight-delay propagation risk platform for an airline Operations Control
Center, built only on public US data: BTS On-Time Performance and airport weather (METAR). It
replays history through Kafka as if it were live, keeps per-aircraft rotation state, scores each
flight with a calibrated LightGBM model and monitors the result.

This is the İTÜ YZV448E MLOps final project. The system is being built phase by phase; the backlog
is in the project's task list.

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) and `make`. On Ubuntu, LightGBM also needs the `libgomp1`
system package.

```bash
make setup   # uv venv with all extras, pre-commit hooks
make lint    # ruff check and ruff format --check
make test    # unit tests with coverage; never needs docker
make ci      # lint, typecheck and test: exactly the blocking steps of the CI workflow
make         # lists every target and which task delivers the ones that are still stubs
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
value for every secret, is git-ignored, has mode 600, and is never overwritten. Volumes stay tied to
the credentials they were created with, so keep the file: if you delete it, also delete the volumes
with `docker compose --profile core down -v`, which erases all local Postgres, Kafka, Redis and MinIO
data. To see or change a value, open the file; no command prints it.

| Service | Address (localhost only) | Notes |
|---|---|---|
| Kafka | `localhost:9092` | containers use `kafka:19092`; `make kafka-topics` applies the config's topics |
| Postgres | `localhost:5432` | databases `cascade`, `mlflow`, `airflow`; read-only user for dashboards |
| Redis | `localhost:6379` | Feast online store |
| MinIO | `localhost:9000`, console `localhost:9001` | buckets `mlflow-artifacts`, `dvc`, `reports` |
| MLflow | `http://localhost:5000` | Postgres backend, artifacts on MinIO |

If something on your machine already holds port 5432, such as a native Postgres on Windows (Docker
Desktop publishes through the Windows host), set `CASCADE__POSTGRES__PORT` in `.env`. Compose and the
host-side tools both read that one variable.

`make test-integration` runs the real checks against the running stack. `make test` never needs
docker.

## Configuration

Every setting lives in [`configs/default.yaml`](configs/default.yaml). Override one key with
`CASCADE__SECTION__KEY=value`, for example `CASCADE__KAFKA__BOOTSTRAP_SERVERS=kafka:19092` or, as
JSON, `CASCADE__SCOPE__CARRIERS='["UA","DL"]'`. A misspelled `CASCADE__` section or key raises an
error, unless its value is empty: an empty value counts as unset.
Credentials never go in the YAML: copy `.env.example` to `.env` (git-ignored) and replace the values.
The full precedence order is in [`docs/spec/08_infrastructure_ci_testing.md`](docs/spec/08_infrastructure_ci_testing.md) §3.

## Documentation

Start with the specification at [`docs/spec/README.md`](docs/spec/README.md). Recorded decisions and
deviations from it are in the project notes. Design decisions with their
trade-offs are in [`docs/adr/`](docs/adr/); most are still `proposed` and get completed as they are
implemented.
