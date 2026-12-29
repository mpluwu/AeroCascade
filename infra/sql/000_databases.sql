-- POSTGRES_DB=cascade already exists when this runs; MLflow and Airflow keep their own databases so
-- their migrations can never touch the cascade schema. Runs once, on an empty data volume.
CREATE DATABASE mlflow;
CREATE DATABASE airflow;
