"""Rules for the compose file, images and SQL, checked without docker.

Each rule here failed silently in some earlier design: a wrong volume path loses all topics only
when a container is recreated, and a port without 127.0.0.1 exposes a database with no error at all.
These tests exist so that such a mistake fails at once rather than on Demo Day.
"""

import re
import stat
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from cascade.common import health
from cascade.common.config import load_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"
SQL_DIR = REPO_ROOT / "infra" / "sql"
DOCKER_DIR = REPO_ROOT / "infra" / "docker"
INIT_JOBS = {"kafka-init", "minio-init"}
NAMED_VOLUMES = {
    "kafka-data",
    "postgres-data",
    "redis-data",
    "minio-data",
    "prometheus-data",
    "alertmanager-data",
    "grafana-data",
    "airflow-logs",
}
# A value is a reference, never a literal, wherever a key holds one of these words.
SECRET_KEY_PARTS = ("PASSWORD", "SECRET", "TOKEN", "API_KEY", "ACCESS_KEY")
VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)")


def compose() -> dict[str, Any]:
    """Parse the compose file."""
    loaded: dict[str, Any] = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))
    return loaded


def services() -> dict[str, dict[str, Any]]:
    """Return the services by name."""
    found: dict[str, dict[str, Any]] = compose()["services"]
    return found


def long_running() -> dict[str, dict[str, Any]]:
    """Return every service except the one-shot init jobs."""
    return {name: spec for name, spec in services().items() if name not in INIT_JOBS}


def compose_strings(node: Any) -> Iterator[str]:
    """Yield every string value of the parsed file, so that comments never count as content."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from compose_strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from compose_strings(value)


def env_example_names() -> set[str]:
    """Return the variable names of ``.env.example``."""
    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    return {
        line.split("=", 1)[0]
        for line in text.splitlines()
        if line.strip() and not line.startswith("#") and "=" in line
    }


def env_example_placeholders() -> set[str]:
    """Return the placeholder values of ``.env.example``, which must never reach a real file."""
    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    values = {
        line.split("=", 1)[1]
        for line in text.splitlines()
        if line.strip() and not line.startswith("#") and "=" in line
    }
    return {value for value in values if value.startswith(("change-me", "generate-once"))}


def locked_version(package: str) -> str:
    """Read one package's version from ``uv.lock``."""
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = {item["version"] for item in lock["package"] if item["name"] == package}
    assert len(versions) == 1, f"{package}: {versions}"
    return versions.pop()


# --- The set of services ------------------------------------------------------------------------


def test_stream_profile_matches_the_makefile_and_the_config_ports() -> None:
    stream = {name for name, spec in services().items() if "stream" in spec["profiles"]}
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    line = re.search(r"^STREAM_LONG_RUNNING := (.*)$", makefile, re.MULTILINE)
    assert line is not None
    assert set(line.group(1).split()) == stream
    settings = load_settings()
    assert services()["processor"]["ports"] == [
        f"127.0.0.1:{settings.stream.processor_metrics_port}:{settings.stream.processor_metrics_port}"
    ]
    assert services()["scorer"]["ports"] == [
        f"127.0.0.1:{settings.stream.scorer_metrics_port}:{settings.stream.scorer_metrics_port}"
    ]


def test_workers_reach_services_by_their_container_names() -> None:
    for name in ("processor", "scorer", "label-sink", "monitor"):
        environment = services()[name]["environment"]
        assert environment["CASCADE__KAFKA__BOOTSTRAP_SERVERS"] == "kafka:19092", name
        assert environment["CASCADE__POSTGRES__HOST"] == "postgres", name
        assert environment["CASCADE__POSTGRES__PORT"] == "5432", name
    assert services()["scorer"]["environment"]["CASCADE__SCORER__BENTO_URL"] == "http://bento:3000"
    assert (
        services()["bento"]["environment"]["CASCADE__MLFLOW__TRACKING_URI"] == "http://mlflow:5000"
    )


def test_dashboard_logs_in_as_the_read_only_role() -> None:
    environment = services()["dashboard"]["environment"]
    assert "POSTGRES_PASSWORD" not in environment
    assert environment["POSTGRES_READONLY_PASSWORD"].startswith("${POSTGRES_READONLY_PASSWORD:?")


def test_dashboard_reads_the_registry_inside_the_network() -> None:
    environment = services()["dashboard"]["environment"]
    assert environment["CASCADE__MLFLOW__TRACKING_URI"] == "http://mlflow:5000"


def test_project_and_network_names_are_fixed() -> None:
    assert compose()["name"] == "cascade"
    assert compose()["networks"]["cascade"]["name"] == "cascade"
    assert all(spec["networks"] == ["cascade"] for spec in services().values())


def test_core_profile_matches_what_the_health_check_expects() -> None:
    core = {name for name, spec in services().items() if "core" in spec["profiles"]}
    assert core == set(health.LONG_RUNNING_SERVICES) | set(health.INIT_JOBS)


def test_makefile_waits_for_exactly_the_core_services_and_jobs() -> None:
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    long_running_line = re.search(r"^CORE_LONG_RUNNING := (.*)$", makefile, re.MULTILINE)
    jobs_line = re.search(r"^CORE_INIT_JOBS := (.*)$", makefile, re.MULTILINE)
    assert long_running_line is not None
    assert jobs_line is not None
    assert set(long_running_line.group(1).split()) == set(health.LONG_RUNNING_SERVICES)
    assert set(jobs_line.group(1).split()) == set(health.INIT_JOBS)


def test_makefile_down_keeps_the_data() -> None:
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    recipe = re.search(r"^down:.*\n\t(.*)$", makefile, re.MULTILINE)
    assert recipe is not None
    assert recipe.group(1).endswith(" down")
    assert "data is kept" in re.search(r"^down:(.*)$", makefile, re.MULTILINE).group(1)


# --- Network exposure ---------------------------------------------------------------------------


def test_every_published_port_is_bound_to_loopback() -> None:
    for name, spec in services().items():
        for port in spec.get("ports", []):
            assert isinstance(port, str), f"{name}: write ports as strings to fix the binding"
            assert port.startswith("127.0.0.1:"), f"{name} publishes {port} beyond localhost"


def host_port(mapping: str) -> str:
    """The host side of ``127.0.0.1:HOST:CONTAINER``; a ``${VAR:-N}`` host port counts as N."""
    match = re.fullmatch(r"127\.0\.0\.1:(?:\$\{\w+:-(\d+)\}|(\d+)):\d+", mapping)
    assert match is not None, mapping
    return match.group(1) or match.group(2)


def test_published_ports_match_the_spec_table() -> None:
    # Chapter 01 section 7 lists host ports; Grafana (3000) and Alertmanager (9093) differ inside.
    published = {
        name: sorted(host_port(port) for port in spec.get("ports", []))
        for name, spec in services().items()
    }
    assert published == {
        "kafka": ["9092"],
        "kafka-init": [],
        "postgres": ["5432"],
        "redis": ["6379"],
        "minio": ["9000", "9001"],
        "minio-init": [],
        "mlflow": ["5000"],
        "bento": ["3000"],
        "processor": ["8001"],
        "scorer": ["8002"],
        "label-sink": [],
        "monitor": ["8003"],
        "dashboard": ["8501"],
        "prometheus": ["9090"],
        "alertmanager": ["9094"],
        "grafana": ["3001"],
        "kafka-exporter": ["9308"],
        "airflow": ["8080"],
    }


def test_postgres_host_port_is_one_variable_defaulting_to_the_config() -> None:
    # Compose and host-side clients must agree, so compose reads the variable Settings also reads.
    assert services()["postgres"]["ports"] == ["127.0.0.1:${CASCADE__POSTGRES__PORT:-5432}:5432"]
    assert load_settings().postgres.port == 5432


# --- Images --------------------------------------------------------------------------------------


def test_no_image_is_untagged_or_latest() -> None:
    for name, spec in services().items():
        image = spec["image"]
        assert ":" in image, f"{name} has no tag: {image}"
        tag = image.rsplit(":", 1)[1]
        assert tag != "latest", f"{name} uses latest"


def test_public_images_are_pinned_more_tightly_than_a_major_version() -> None:
    assert re.fullmatch(r"postgres:16\.\d+", services()["postgres"]["image"])
    assert re.fullmatch(r"redis:7\.\d+\.\d+", services()["redis"]["image"])


def test_minio_image_is_the_frozen_one_recorded_in_adr_012() -> None:
    frozen = "bitnamilegacy/minio:2025.7.23-debian-12-r5"
    assert services()["minio"]["image"] == frozen
    assert services()["minio-init"]["image"] == frozen


def test_mlflow_image_tag_matches_the_lock() -> None:
    assert services()["mlflow"]["image"] == f"cascade-mlflow:{locked_version('mlflow')}"


def test_kafka_init_builds_the_stream_image_and_runs_create_topics() -> None:
    spec = services()["kafka-init"]
    assert spec["image"] == "cascade-app:stream"
    assert spec["build"]["args"]["EXTRAS"] == "stream"
    assert spec["build"]["dockerfile"] == "infra/docker/app.Dockerfile"
    assert spec["command"] == ["cascade", "kafka", "create-topics"]
    assert spec["environment"]["CASCADE__KAFKA__BOOTSTRAP_SERVERS"] == "kafka:19092"


def test_mlflow_dockerfile_pins_match_the_lock() -> None:
    text = (DOCKER_DIR / "mlflow.Dockerfile").read_text(encoding="utf-8")
    assert f'"mlflow=={locked_version("mlflow")}"' in text
    assert f'"boto3=={locked_version("boto3")}"' in text
    assert re.search(r'"psycopg2-binary==\d+\.\d+\.\d+"', text)


@pytest.mark.parametrize("dockerfile", ["app.Dockerfile", "mlflow.Dockerfile"])
def test_images_use_the_agreed_base_and_a_non_root_user(dockerfile: str) -> None:
    text = (DOCKER_DIR / dockerfile).read_text(encoding="utf-8")
    assert all(
        line.split()[1] == "python:3.11-slim"
        for line in text.splitlines()
        if line.startswith("FROM ")
    )
    users = [line.split()[1] for line in text.splitlines() if line.startswith("USER ")]
    assert users, f"{dockerfile} runs as root"
    assert users[-1] != "root"


def test_app_dockerfile_keeps_its_build_guarantees() -> None:
    text = (DOCKER_DIR / "app.Dockerfile").read_text(encoding="utf-8")
    assert '"uv==0.13.7"' in text
    assert "UV_PYTHON_DOWNLOADS=never" in text
    assert "CASCADE_CONFIG_FILE=/app/configs/default.yaml" in text
    assert "libgomp1" in text
    syncs = re.findall(r"uv sync [^\n]*", text)
    assert len(syncs) == 2
    assert all(
        all(flag in sync for flag in ("--locked", "--no-dev", "--no-editable")) for sync in syncs
    )
    # The dependency layer must come before the code is copied, or every code change reinstalls all.
    assert "--no-install-project" in syncs[0]
    assert text.index(syncs[0]) < text.index("COPY src")


def test_dockerignore_keeps_secrets_and_data_out_of_the_build_context() -> None:
    lines = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    required = {".env", ".env.*", "data", "mlruns", "reports", ".venv", ".git", "docs", "tests"}
    assert required <= set(lines)


# --- Reliability ---------------------------------------------------------------------------------


def test_every_long_running_service_has_a_healthcheck() -> None:
    for name, spec in long_running().items():
        assert spec.get("healthcheck", {}).get("test"), f"{name} has no healthcheck"


def test_restart_policy() -> None:
    for name, spec in long_running().items():
        assert spec["restart"] == "unless-stopped", name
    for name in INIT_JOBS:
        # Quoted in the file: an unquoted no is the boolean false in YAML.
        assert services()[name]["restart"] == "no", name


def test_postgres_health_means_the_real_tcp_server() -> None:
    # Without -h, a client reaches the temporary socket-only server used during the init scripts.
    assert "psql -h 127.0.0.1" in " ".join(services()["postgres"]["healthcheck"]["test"])
    assert services()["postgres"]["environment"]["POSTGRES_DB"] == "cascade"


def test_postgres_health_needs_the_marker_of_a_finished_init() -> None:
    # After a failed init the restart policy starts a server that skips init for good, so a check
    # that only asks "does it answer" would call a database with no schema healthy.
    marker = re.search(
        r"COMMENT ON DATABASE cascade IS '([\w-]+)';",
        (SQL_DIR / "999_init_complete.sql").read_text(encoding="utf-8"),
    )
    assert marker is not None
    health_test = " ".join(services()["postgres"]["healthcheck"]["test"])
    assert f"grep -qx {marker.group(1)}" in health_test


def test_redis_health_treats_an_error_reply_as_a_failure() -> None:
    # Plain `redis-cli ping` exits 0 on LOADING and MISCONF.
    assert services()["redis"]["healthcheck"]["test"] == ["CMD", "redis-cli", "-e", "ping"]


# Every VOLUME declared by each image, read with `docker image inspect` on the pinned tags. An
# unmapped one gets a new anonymous volume per container, and `make down` keeps them.
IMAGE_VOLUME_PATHS = {
    "kafka": {"/var/lib/kafka/data", "/etc/kafka/secrets", "/mnt/shared/config"},
    "postgres": {"/var/lib/postgresql/data"},
    "redis": {"/data"},
    "minio": {"/bitnami/minio/data", "/certs"},
    "minio-init": {"/bitnami/minio/data", "/certs"},
    "prometheus": {"/prometheus"},
    "alertmanager": {"/alertmanager"},
}


@pytest.mark.parametrize("service", sorted(IMAGE_VOLUME_PATHS))
def test_no_image_volume_is_left_to_become_anonymous(service: str) -> None:
    spec = services()[service]
    mapped = {mount.split(":")[1] for mount in spec.get("volumes", [])}
    mapped |= set(spec.get("tmpfs", []))
    assert IMAGE_VOLUME_PATHS[service] <= mapped


def test_app_image_lets_its_user_write_data_and_reports() -> None:
    # Settings anchors both at /app, which root owns, so a worker would get PermissionError.
    text = (DOCKER_DIR / "app.Dockerfile").read_text(encoding="utf-8")
    assert "mkdir -p /app/data /app/reports && chown cascade /app/data /app/reports" in text
    assert text.index("chown cascade") < text.index("USER cascade")


def test_kafka_writes_to_the_mounted_volume() -> None:
    # The image defaults to /tmp/kraft-combined-logs, which would lose all topics on recreate.
    spec = services()["kafka"]
    mounts = {mount.split(":")[0]: mount.split(":")[1] for mount in spec["volumes"]}
    assert spec["environment"]["KAFKA_LOG_DIRS"] == mounts["kafka-data"]


def test_kafka_reads_the_cluster_id_under_the_name_the_image_uses() -> None:
    environment = services()["kafka"]["environment"]
    assert "${KAFKA_CLUSTER_ID:?" in environment["CLUSTER_ID"]
    assert "KAFKA_CLUSTER_ID" not in environment


def test_kafka_auto_create_is_off() -> None:
    assert services()["kafka"]["environment"]["KAFKA_AUTO_CREATE_TOPICS_ENABLE"] == "false"


def test_every_stateful_service_uses_its_named_volume() -> None:
    assert set(compose()["volumes"]) == NAMED_VOLUMES
    mounts = {
        name: {mount.split(":")[0] for mount in spec.get("volumes", [])}
        for name, spec in services().items()
    }
    assert "kafka-data" in mounts["kafka"]
    assert "postgres-data" in mounts["postgres"]
    assert "redis-data" in mounts["redis"]
    assert "minio-data" in mounts["minio"]
    assert "prometheus-data" in mounts["prometheus"]
    assert "alertmanager-data" in mounts["alertmanager"]
    assert "grafana-data" in mounts["grafana"]


def test_mlflow_starts_after_its_backends() -> None:
    depends_on = services()["mlflow"]["depends_on"]
    assert depends_on["postgres"]["condition"] == "service_healthy"
    assert depends_on["minio-init"]["condition"] == "service_completed_successfully"


def test_mlflow_healthcheck_needs_no_curl() -> None:
    # python:3.11-slim has no curl, so a curl healthcheck would report unhealthy forever.
    test = " ".join(services()["mlflow"]["healthcheck"]["test"])
    assert "urllib" in test
    assert "curl" not in test


def test_mlflow_runs_two_workers_and_no_job_runner() -> None:
    # --workers bounds only uvicorn: the job runner adds about nine processes, each importing all
    # of MLflow, so leaving it on took the service from 601 MiB to 2.1 GiB at idle.
    spec = services()["mlflow"]
    assert "--workers=2" in spec["command"]
    assert spec["environment"]["MLFLOW_SERVER_ENABLE_JOB_EXECUTION"] == "false"


def test_mlflow_accepts_both_the_container_and_the_host_address() -> None:
    command = services()["mlflow"]["command"]
    hosts = next(arg for arg in command if arg.startswith("--allowed-hosts="))
    allowed = hosts.split("=", 1)[1].split(",")
    assert {"mlflow:5000", "localhost:5000"} <= set(allowed)
    assert "*" not in allowed


def test_airflow_dags_start_paused() -> None:
    # Unpaused, a first start could download a new BTS month and retrain with nobody asking for it.
    environment = services()["airflow"]["environment"]
    assert environment["AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION"] == "true"


# --- Agreement with the config --------------------------------------------------------------------


def test_minio_init_creates_exactly_the_config_buckets() -> None:
    buckets = load_settings().s3.buckets.model_dump()
    entrypoint = services()["minio-init"]["entrypoint"]
    created = {arg.split("/", 1)[1] for arg in entrypoint if arg.startswith("local/")}
    assert created == set(buckets.values())


def test_minio_init_uses_a_writable_config_dir() -> None:
    # HOME=/ is not writable for uid 1001 in this image.
    entrypoint = services()["minio-init"]["entrypoint"]
    assert entrypoint[:3] == ["mc", "--config-dir", "/tmp/.mc"]


def test_mlflow_artifacts_go_to_the_config_bucket() -> None:
    command = services()["mlflow"]["command"]
    bucket = load_settings().s3.buckets.mlflow_artifacts
    assert f"--artifacts-destination=s3://{bucket}" in command


# --- Secrets -------------------------------------------------------------------------------------


def test_every_compose_variable_is_in_the_env_example() -> None:
    used = {name for text in compose_strings(compose()) for name in VARIABLE.findall(text)}
    assert used, "the pattern found nothing, so this test would pass on anything"
    assert used <= env_example_names(), used - env_example_names()


def test_compose_requires_its_secrets_with_a_clear_message() -> None:
    # ${VAR} alone gives an empty password; ${VAR:?hint} stops with an error that says what to do.
    text = COMPOSE_FILE.read_text(encoding="utf-8")
    for name in ("POSTGRES_PASSWORD", "POSTGRES_READONLY_PASSWORD", "MINIO_ROOT_PASSWORD"):
        assert f"${{{name}:?" in text
    assert not re.search(r"\$\{[A-Z_]*(PASSWORD|SECRET)[A-Z_]*\}", text)


def test_mlflow_s3_credentials_come_from_minio_not_from_the_shell() -> None:
    # Compose lets a shell variable beat .env, so an AWS key exported in a terminal must not be able
    # to reach this container: it would be visible in docker inspect, and MinIO would refuse it.
    environment = services()["mlflow"]["environment"]
    assert environment["AWS_ACCESS_KEY_ID"].startswith("${MINIO_ROOT_USER:?")
    assert environment["AWS_SECRET_ACCESS_KEY"].startswith("${MINIO_ROOT_PASSWORD:?")
    used = {name for text in compose_strings(compose()) for name in VARIABLE.findall(text)}
    assert not any(name.startswith("AWS_") for name in used)


def test_the_compose_hint_names_a_command_that_fixes_it() -> None:
    # `make env` adds a missing variable to an existing .env, so the hint is true in both cases.
    hints = [
        hint
        for text in compose_strings(compose())
        for hint in re.findall(r"\$\{[A-Z_]+:\?([^}]*)\}", text)
    ]
    assert hints
    assert set(hints) == {"run make env"}


def test_no_literal_secret_in_compose() -> None:
    for name, spec in services().items():
        for key, value in spec.get("environment", {}).items():
            if any(part in key for part in SECRET_KEY_PARTS):
                assert str(value).startswith("${"), f"{name}.{key} holds a literal value"
    text = COMPOSE_FILE.read_text(encoding="utf-8")
    assert not any(placeholder in text for placeholder in env_example_placeholders())


def test_credentials_in_a_uri_come_from_variables() -> None:
    # Any user:password@ must be two references, so this also catches a hand-written password.
    credentials = [
        match.group(1)
        for text in compose_strings(compose())
        if (match := re.search(r"://(.+)@", text))
    ]
    assert credentials, "the pattern found nothing, so this test would pass on anything"
    for pair in credentials:
        assert re.fullmatch(r"\$\{[A-Z_]+:\?[^}]*\}:\$\{[A-Z_]+:\?[^}]*\}", pair)


def test_no_password_on_any_command_line() -> None:
    # Environment values stay out of `ps`; arguments do not, so nothing secret may be an argument.
    for name, spec in services().items():
        for key in ("command", "entrypoint"):
            value = spec.get(key, [])
            text = " ".join(value) if isinstance(value, list) else value
            assert "PASSWORD" not in text, f"{name}.{key}"
            assert "@postgres" not in text, f"{name}.{key}"
            assert "alias set" not in text, f"{name}.{key}"


def test_mlflow_backend_uri_goes_through_the_environment() -> None:
    spec = services()["mlflow"]
    assert "postgresql+psycopg2://" in spec["environment"]["MLFLOW_BACKEND_STORE_URI"]
    assert not any("backend-store-uri" in arg for arg in spec["command"])


# --- SQL -----------------------------------------------------------------------------------------


def test_ddl_creates_every_table_the_health_check_expects() -> None:
    ddl = (SQL_DIR / "001_cascade.sql").read_text(encoding="utf-8")
    created = re.findall(r"CREATE TABLE IF NOT EXISTS cascade\.(\w+)", ddl)
    assert sorted(created) == sorted(health.CASCADE_TABLES)


def test_ddl_is_the_spec_block_verbatim() -> None:
    spec = (REPO_ROOT / "docs" / "spec" / "06_streaming_and_serving.md").read_text(encoding="utf-8")
    block = re.search(
        r"`001_cascade\.sql` \(runs in DB `cascade`\):\n```sql\n(.*?)```", spec, re.DOTALL
    )
    assert block is not None
    assert (SQL_DIR / "001_cascade.sql").read_text(encoding="utf-8") == block.group(1)


def test_extra_databases_are_created() -> None:
    sql = (SQL_DIR / "000_databases.sql").read_text(encoding="utf-8")
    created = set(re.findall(r"^CREATE DATABASE (\w+);", sql, re.MULTILINE))
    assert created | {"cascade"} == set(health.DATABASES)


def test_init_scripts_run_in_the_right_order() -> None:
    # The entrypoint runs them in name order, and the grants need the tables to exist.
    names = sorted(path.name for path in SQL_DIR.iterdir())
    assert names[:3] == ["000_databases.sql", "001_cascade.sql", "002_readonly_user.sh"]
    # The healthcheck's marker means "everything ran" only if its script is the last one.
    assert names[-1] == "999_init_complete.sql"


def test_readonly_script_is_executable_and_keeps_the_password_off_the_command_line() -> None:
    script = SQL_DIR / "002_readonly_user.sh"
    assert script.stat().st_mode & stat.S_IXUSR
    text = script.read_text(encoding="utf-8")
    assert "\\getenv readonly_password POSTGRES_READONLY_PASSWORD" in text
    assert not re.search(r"-v\s+\S*=\"?\$", text), "psql -v would show the value in ps"


def test_readonly_script_quotes_and_grants_what_it_should() -> None:
    text = (SQL_DIR / "002_readonly_user.sh").read_text(encoding="utf-8")
    assert """CREATE ROLE :"readonly_user" LOGIN PASSWORD :'readonly_password';""" in text
    assert """GRANT CONNECT ON DATABASE cascade TO :"readonly_user";""" in text
    assert """GRANT USAGE ON SCHEMA cascade TO :"readonly_user";""" in text
    assert """GRANT SELECT ON ALL TABLES IN SCHEMA cascade TO :"readonly_user";""" in text
    assert """ALTER DEFAULT PRIVILEGES FOR ROLE :"owner" IN SCHEMA cascade""" in text
    assert "REVOKE CONNECT ON DATABASE mlflow FROM PUBLIC;" in text
    assert "REVOKE CONNECT ON DATABASE airflow FROM PUBLIC;" in text
    assert "REVOKE CONNECT ON DATABASE postgres FROM PUBLIC;" in text


def test_read_only_targets_do_not_create_the_env_file() -> None:
    # A new .env holds new secrets while volumes keep the old ones, so only the targets that start
    # services may ever generate it.
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("down", "ps", "logs"):
        header = re.search(rf"^{target}:(.*)$", makefile, re.MULTILINE)
        assert header is not None
        assert ".env" not in header.group(1).split("##")[0], target
    assert "--env-file .env.example" in makefile
