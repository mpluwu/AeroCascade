# The MLflow tracking server: Postgres backend through psycopg2, artifacts on MinIO through boto3.
# It is separate from the app image because the server needs none of the project's code.
#
# mlflow and boto3 match uv.lock, so server and clients speak the same version; the transitive
# packages float because this image has no lock of its own. tests/unit/test_compose_policy.py fails
# if a pin here drifts from uv.lock. psycopg2 is only here: the project itself uses psycopg 3.
FROM python:3.11-slim

RUN pip install --no-cache-dir --root-user-action=ignore \
    "mlflow==3.18.0" \
    "boto3==1.43.117" \
    "psycopg2-binary==2.9.13"

RUN useradd --create-home --uid 1000 mlflow

WORKDIR /home/mlflow
USER mlflow

EXPOSE 5000
