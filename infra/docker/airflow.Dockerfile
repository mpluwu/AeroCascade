# Airflow 3.3 with Cascade in its own venv (ADR-008). Airflow keeps its own environment in
# /home/airflow/.local; Cascade and its locked dependencies live in /opt/cascade-venv, and DAG tasks
# call /opt/cascade-venv/bin/cascade. Neither can break the other's dependency pins.
FROM apache/airflow:3.3.2-python3.11

USER root

# LightGBM needs libgomp at import time (project notes), as in the app image.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# The uv that wrote uv.lock, not the one bundled with Airflow (0.12.x), installed beside it.
RUN /usr/python/bin/python3.11 -m pip install --no-cache-dir --root-user-action=ignore \
        --target /opt/uv "uv==0.13.7"

ENV UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/python/bin/python3.11 \
    UV_PROJECT_ENVIRONMENT=/opt/cascade-venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /opt/cascade-src

# Dependencies first, in their own layer, as in app.Dockerfile.
COPY pyproject.toml uv.lock ./
RUN /opt/uv/bin/uv sync --locked --no-dev --no-editable --no-install-project \
        --extra ingest --extra train --extra monitor

COPY README.md ./
COPY src ./src
RUN /opt/uv/bin/uv sync --locked --no-dev --no-editable --extra ingest --extra train --extra monitor \
    && rm -rf /opt/cascade-src/src

COPY --chmod=0755 infra/docker/airflow-entrypoint.sh /opt/cascade-airflow-start.sh

# The settings find configs/ here (mounted read-only) and anchor data/ and reports/ beside it.
ENV CASCADE_CONFIG_FILE=/opt/cascade/configs/default.yaml \
    CASCADE_ENV_FILE=/dev/null

# Where the start script writes the admin password from the environment (Simple Auth Manager).
ENV AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE=/opt/airflow/simple_auth_manager_passwords.json

WORKDIR /opt/airflow
USER airflow
