# ADR-008: Airflow tasks call the `cascade` CLI in an isolated venv

Status: accepted

## Context
Airflow 3.3 runs the ingestion, retraining, promotion and monitoring DAGs (01 §3, 07 §7), and those
tasks need Cascade's own code with its `ingest`, `train` and `monitor` extras. Airflow is
deliberately not a dependency of this package and not in its `uv.lock` (`pyproject.toml`). So the
question is how a task reaches Cascade's code when the two do not share one environment. The stated
reason for keeping them apart is dependency isolation (00 §8): Airflow pins its own versions of
SQLAlchemy, Pydantic, FastAPI and many more through its constraint files, and Cascade locks its own
for MLflow, Feast, BentoML and LightGBM.

## Decision
The Airflow image (`infra/docker/airflow.Dockerfile`, from `apache/airflow:3.3.2-python3.11`) gets a
second environment, `/opt/cascade-venv`, built by `uv sync --locked` from this repository's
`uv.lock` with the `ingest`, `train` and `monitor` extras, installed non-editable so the source is
not needed at run time. Airflow keeps its own environment untouched.

Every task that does work is a `BashOperator` calling `/opt/cascade-venv/bin/cascade ...`; the DAG
files import only Airflow and a small shared module (`airflow/dags/cascade_common.py`), and a unit
test enforces that. A task therefore does exactly what the same command does on a laptop, and the
CLI's tests are the task's tests.

What stays in Airflow is control flow:
- a "nothing to do" outcome (BTS has not published the month, the gate rejected the challenger) is
  exit code 99, which `BashOperator(skip_on_exit_code=99)` turns into *skipped*, so downstream tasks
  are skipped and the run is green;
- DAGs chain with `TriggerDagRunOperator`; the new model version reaches the gate DAG through XCom,
  since `cascade train retrain` prints it as its last line of output.

## Alternatives
- Installing Cascade into Airflow's own environment: one interpreter, no second venv, but one side's
  pins would have to give way, and every Airflow or MLflow upgrade could break the other.
- `ExternalPythonOperator` pointing at the same venv: isolation is kept, but the task bodies become
  Python callables in the DAG files, which is the business logic 07 §7 keeps out of them, and
  Airflow has to serialize them across interpreters.
- `PythonVirtualenvOperator`: builds a venv per task run, minutes per task and not reproducible
  against `uv.lock`.
- `DockerOperator` running the `cascade-app` images: the cleanest isolation, but Airflow would need
  the Docker socket, which is root on the host, and the app images do not carry the `train` extra.
- `ShortCircuitOperator` for `check_new_month` (07 §7's wording): needs a Python callable in the DAG
  file or a second process to ask BTS. The exit code skips the same tasks with the CLI as the only
  place that decides.

## Consequences
What the spec already states:
- `infra/docker/airflow.Dockerfile` adds a separate `/opt/cascade-venv` with
  `cascade[ingest,train,monitor]` to the Airflow image (07 §7, 08 §2).
- Tasks call `/opt/cascade-venv/bin/cascade ...`, and DAG files contain no business logic (07 §7).
- Operators come from `apache-airflow-providers-standard` in Airflow 3 (07 §7).

From the implementation (T5.4):
- The venv is non-editable, so a change under `src/` needs an image rebuild; `make up-airflow`
  builds before it starts, and the layers make that quick when only the source changed.
- The image is 6.7 GB: Airflow's own image is 3.2 GB and the Cascade dependency layer 2.7 GB with
  its bytecode compiled (1.5 GB of venv on disk). Without bytecode it would be about 1 GB
  smaller, but the tasks cannot write to the venv, so every task would recompile every import.
- Tasks run as the host user (`AIRFLOW_UID`, filled by `make env`) on the host's `data/` and
  `reports/`, with `configs/` read-only and `CASCADE_ENV_FILE=/dev/null`, so credentials come only
  from the compose environment.
- Login is a dev-only simplification: Airflow's Simple Auth Manager with one admin user whose
  password comes from `.env`; the start script writes it to the passwords file so it never appears
  on a command line. Not for anything reachable from outside localhost.
- DAGs are paused at creation, so a new setup downloads and trains nothing until someone unpauses a
  DAG. Once unpaused, the monthly DAG asks BTS daily at 05:17 UTC and builds a new month on its own;
  with `catchup=False` the scheduler also starts the latest daily interval at once.
- The image's entrypoint hands any first word other than `bash` or `python` to `airflow`, so the
  start script runs as `bash /opt/cascade-airflow-start.sh`.
- Airflow's safe-mode discovery parses only files that mention both "airflow" and "dag"; a DAG
  file that only calls a helper must still say so, and a unit test checks it.
- Since Airflow is not installed outside its image, `tests/unit/test_dags.py` loads the DAG files
  against a stand-in for the Airflow names they use and parses every rendered command with the real
  CLI; `airflow dags test` in the image is the integration check.
