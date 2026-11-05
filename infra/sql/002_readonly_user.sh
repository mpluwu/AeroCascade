#!/usr/bin/env bash
# Creates the read-only role that Grafana and the dashboard log in with, so a bug or an injected
# query in a read path cannot change data. The postgres entrypoint runs this once, on an empty data
# volume, after the two .sql files (it runs in name order).
#
# The role name and password reach psql through \getenv, not `psql -v name=value`, so the password
# never appears on a command line where `ps` could show it. :"x" and :'x' then make psql quote them
# as an identifier and a literal, so an unusual value cannot break out of the statement.
set -Eeuo pipefail

: "${POSTGRES_READONLY_USER:?POSTGRES_READONLY_USER is required}"
: "${POSTGRES_READONLY_PASSWORD:?POSTGRES_READONLY_PASSWORD is required}"

psql --no-psqlrc -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<'SQL'
\getenv readonly_user POSTGRES_READONLY_USER
\getenv readonly_password POSTGRES_READONLY_PASSWORD
\getenv owner POSTGRES_USER

CREATE ROLE :"readonly_user" LOGIN PASSWORD :'readonly_password';

GRANT CONNECT ON DATABASE cascade TO :"readonly_user";
GRANT USAGE ON SCHEMA cascade TO :"readonly_user";
GRANT SELECT ON ALL TABLES IN SCHEMA cascade TO :"readonly_user";
-- Tables created later by the owner (new monitoring tables, say) stay readable without a new grant.
ALTER DEFAULT PRIVILEGES FOR ROLE :"owner" IN SCHEMA cascade
  GRANT SELECT ON TABLES TO :"readonly_user";

-- Every role may connect to every database by default. Revoking from PUBLIC keeps the read-only role
-- out of the MLflow, Airflow and maintenance databases; the owner is a superuser and is not affected.
REVOKE CONNECT ON DATABASE mlflow FROM PUBLIC;
REVOKE CONNECT ON DATABASE airflow FROM PUBLIC;
REVOKE CONNECT ON DATABASE postgres FROM PUBLIC;
SQL
