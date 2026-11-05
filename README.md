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
make         # lists every target and which task delivers the ones that are still stubs
```

The CLI is installed into the venv: `uv run --locked --all-extras cascade --help`.

## Configuration

Every setting lives in [`configs/default.yaml`](configs/default.yaml). Override one key with
`CASCADE__SECTION__KEY=value`, for example `CASCADE__KAFKA__BOOTSTRAP_SERVERS=kafka:19092` or, as
JSON, `CASCADE__SCOPE__CARRIERS='["UA","DL"]'`. A misspelled `CASCADE__` name raises an error.
Credentials never go in the YAML: copy `.env.example` to `.env` (git-ignored) and replace the values.
The full precedence order is in [`docs/spec/08_infrastructure_ci_testing.md`](docs/spec/08_infrastructure_ci_testing.md) §3.

## Documentation

Start with the specification at [`docs/spec/README.md`](docs/spec/README.md). Recorded decisions and
deviations from it are in the project notes.
