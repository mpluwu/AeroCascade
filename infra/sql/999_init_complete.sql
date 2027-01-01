-- Runs last, because the entrypoint runs init scripts in name order, so this marker exists only if
-- every earlier script succeeded. The Postgres healthcheck in docker-compose.yml looks for it.
--
-- A failed init is otherwise invisible: the restart policy starts the server again, the entrypoint sees
-- a data directory and skips init for good, and pg_isready reports a database with no schema as ready.
-- A comment rather than a table, so the schema stays exactly the DDL in docs/spec/06.
--
-- New init scripts must sort before this file. A volume without the marker never turns healthy and has
-- to be recreated (docs/operations.md).
COMMENT ON DATABASE cascade IS 'cascade-init-complete';
