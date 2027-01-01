#!/usr/bin/env bash
# Start Airflow standalone with the admin user and password from .env (dev only, see docs/operations.md).
#
# Airflow 3's Simple Auth Manager reads passwords from a JSON file and would otherwise generate a
# random one at every start. The file is written from the environment here, so the password never
# appears on a command line, and only this user can read it.
set -euo pipefail

: "${AIRFLOW_ADMIN_USER:?}" "${AIRFLOW_ADMIN_PASSWORD:?}"
passwords="${AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE:?}"
# The strict umask only in this subshell: Airflow and its tasks inherit the shell's umask, and
# files the tasks write under data/ must stay readable by the other containers.
(
    umask 077
    python - "$passwords" <<'PY'
import json
import os
import sys

with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump({os.environ["AIRFLOW_ADMIN_USER"]: os.environ["AIRFLOW_ADMIN_PASSWORD"]}, handle)
PY
)

exec airflow standalone
