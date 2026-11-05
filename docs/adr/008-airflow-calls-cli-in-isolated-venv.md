# ADR-008: Airflow tasks call the `cascade` CLI in an isolated venv

Status: proposed

## Context
Airflow 3.3 runs the ingestion, retraining, promotion and monitoring DAGs (01 §3, 07 §7), and those
tasks need Cascade's own code with its `ingest`, `train` and `monitor` extras. Airflow is
deliberately not a dependency of this package and not in its `uv.lock` (`pyproject.toml`). So the
question is how a task reaches Cascade's code when the two do not share one environment. The stated
reason for keeping them apart is dependency isolation (00 §8).

## Decision
Planned, to be confirmed when implemented: Airflow tasks call the `cascade` CLI in an isolated venv
(dependency isolation).

## Alternatives
To be filled in when implemented.

## Consequences
What the spec already states:
- `infra/docker/airflow.Dockerfile` adds a separate `/opt/cascade-venv` with
  `cascade[ingest,train,monitor]` to the Airflow image (07 §7, 08 §2).
- Tasks call `/opt/cascade-venv/bin/cascade ...`, and DAG files contain no business logic (07 §7).
- Operators come from `apache-airflow-providers-standard` in Airflow 3 (07 §7).
- DAGs also use `ShortCircuitOperator` and `TriggerDagRunOperator` (07 §7), so branching and triggering
  stay in Airflow; only the work that needs Cascade's code goes through the CLI.

The rest: to be filled in when implemented.
