"""The observe profile's files agree with the code, the config and each other; no docker needed.

Every check here guards a mistake that would fail silently. A board that names a metric nobody
emits shows "No data", which looks the same as a quiet system. A scrape target on the wrong port is
just "down". A monitor metric renamed in Python leaves its bar chart empty. These tests turn each
of those into a red test instead (``tests/integration/test_observe_stack.py`` runs the queries).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from cascade.common.config import load_settings
from cascade.monitoring import catalog

REPO_ROOT = Path(__file__).resolve().parents[2]
INFRA = REPO_ROOT / "infra"
DASHBOARD_DIR = INFRA / "grafana" / "dashboards"
DATASOURCES = INFRA / "grafana" / "provisioning" / "datasources" / "cascade.yml"
PROVIDERS = INFRA / "grafana" / "provisioning" / "dashboards" / "cascade.yml"
PROMETHEUS = INFRA / "prometheus" / "prometheus.yml"
ALERTMANAGER = INFRA / "alertmanager" / "alertmanager.yml"
OBSERVE = {"prometheus", "alertmanager", "grafana", "kafka-exporter"}
BOARDS = {"service_health.json", "stream.json", "model_quality.json"}
HISTOGRAM_SUFFIXES = ("_bucket", "_sum", "_count")


def load_yaml(path: Path) -> dict[str, Any]:
    """Parse one YAML file."""
    loaded: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded


def services() -> dict[str, dict[str, Any]]:
    """Return the compose services by name."""
    found: dict[str, dict[str, Any]] = load_yaml(REPO_ROOT / "docker-compose.yml")["services"]
    return found


def boards() -> dict[str, dict[str, Any]]:
    """Return the committed boards by file name."""
    return {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(DASHBOARD_DIR.glob("*.json"))
    }


def targets() -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Yield (board name, panel, target) for every query on every board."""
    for name, board in boards().items():
        for panel in board["panels"]:
            for target in panel.get("targets", []):
                yield name, panel, target


def emitted_cascade_metrics() -> set[str]:
    """The ``cascade_*`` metric names created in the package (Counter, Gauge, Histogram)."""
    pattern = re.compile(r"\b(?:Counter|Gauge|Histogram)\(\s*\"(cascade_[a-z0-9_]+)\"", re.DOTALL)
    names: set[str] = set()
    for path in (REPO_ROOT / "src" / "cascade").rglob("*.py"):
        names.update(pattern.findall(path.read_text(encoding="utf-8")))
    return names


def scrape_jobs() -> dict[str, list[str]]:
    """Prometheus job name to its static targets."""
    return {
        job["job_name"]: [t for config in job["static_configs"] for t in config["targets"]]
        for job in load_yaml(PROMETHEUS)["scrape_configs"]
    }


# --- Compose and Makefile -----------------------------------------------------------------------


def test_observe_profile_matches_the_makefile() -> None:
    observe = {name for name, spec in services().items() if "observe" in spec["profiles"]}
    assert observe == OBSERVE
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    line = re.search(r"^OBSERVE_LONG_RUNNING := (.*)$", makefile, re.MULTILINE)
    assert line is not None
    assert set(line.group(1).split()) == OBSERVE


def test_observe_images_are_pinned_to_a_full_version() -> None:
    patterns = {
        "prometheus": r"prom/prometheus:v\d+\.\d+\.\d+",
        "alertmanager": r"prom/alertmanager:v\d+\.\d+\.\d+",
        # Not -slim: Grafana 13's slim image has no Prometheus or PostgreSQL datasource.
        "grafana": r"grafana/grafana:\d+\.\d+\.\d+",
        "kafka-exporter": r"danielqsj/kafka-exporter:v\d+\.\d+\.\d+",
    }
    for name, pattern in patterns.items():
        assert re.fullmatch(pattern, services()[name]["image"]), services()[name]["image"]


def test_configuration_is_mounted_read_only() -> None:
    mounts = {
        "prometheus": "./infra/prometheus:/etc/prometheus:ro",
        "alertmanager": "./infra/alertmanager:/etc/alertmanager:ro",
        "grafana": "./infra/grafana/provisioning:/etc/grafana/provisioning:ro",
    }
    for name, mount in mounts.items():
        assert mount in services()[name]["volumes"], name
    assert (
        "./infra/grafana/dashboards:/etc/grafana/dashboards:ro" in services()["grafana"]["volumes"]
    )


def test_grafana_logs_in_with_secrets_from_the_environment_only() -> None:
    environment = services()["grafana"]["environment"]
    assert environment["GF_SECURITY_ADMIN_PASSWORD"] == "${GRAFANA_ADMIN_PASSWORD:?run make env}"
    assert environment["POSTGRES_READONLY_PASSWORD"].startswith("${POSTGRES_READONLY_PASSWORD:?")
    assert "POSTGRES_PASSWORD" not in environment
    assert environment["GF_USERS_ALLOW_SIGN_UP"] == "false"
    # The home board is one of the committed files.
    home = environment["GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH"]
    assert home.startswith("/etc/grafana/dashboards/")
    assert Path(home).name in BOARDS


def test_kafka_exporter_watches_only_cascade_groups_on_the_internal_listener() -> None:
    command = services()["kafka-exporter"]["command"]
    assert "--kafka.server=kafka:19092" in command
    assert "--group.filter=^cascade-.*" in command


# --- Prometheus ---------------------------------------------------------------------------------


def test_scrape_targets_are_the_compose_services_on_their_configured_ports() -> None:
    settings = load_settings()
    assert scrape_jobs() == {
        "prometheus": ["localhost:9090"],
        "bento": ["bento:3000"],
        "processor": [f"processor:{settings.stream.processor_metrics_port}"],
        "scorer": [f"scorer:{settings.stream.scorer_metrics_port}"],
        "monitor": [f"monitor:{settings.monitoring.service_port}"],
        "kafka-exporter": ["kafka-exporter:9308"],
        "alertmanager": ["alertmanager:9093"],
    }
    bento_command = services()["bento"]["command"]
    assert bento_command[bento_command.index("--port") + 1] == "3000"
    for job, job_targets in scrape_jobs().items():
        host = job_targets[0].split(":")[0]
        assert host == "localhost" or host in services(), job


def test_prometheus_loads_the_rules_directory_and_sends_to_alertmanager() -> None:
    config = load_yaml(PROMETHEUS)
    assert config["rule_files"] == ["/etc/prometheus/rules/cascade.yml"]
    [manager] = config["alerting"]["alertmanagers"]
    assert manager["static_configs"][0]["targets"] == ["alertmanager:9093"]
    assert (INFRA / "prometheus" / "rules").is_dir()


# --- Alertmanager -------------------------------------------------------------------------------


def test_every_alert_goes_to_the_monitor_webhook() -> None:
    config = load_yaml(ALERTMANAGER)
    assert config["route"]["receiver"] == "cascade-monitor"
    assert "routes" not in config["route"]
    [receiver] = config["receivers"]
    [webhook] = receiver["webhook_configs"]
    # The monitor service in the stream profile (chapter 01 section 7, 07 section 5).
    port = load_settings().monitoring.service_port
    assert webhook["url"] == f"http://monitor:{port}/alertmanager"
    assert services()["monitor"]["ports"] == [f"127.0.0.1:{port}:{port}"]
    assert webhook["send_resolved"] is True


def test_severities_in_alertmanager_are_the_ones_of_chapter_07() -> None:
    text = ALERTMANAGER.read_text(encoding="utf-8")
    assert set(re.findall(r'severity="(\w+)"', text)) <= {"crit", "warn", "info"}


# --- Grafana provisioning -----------------------------------------------------------------------


def test_two_datasources_with_fixed_uids_and_the_read_only_role() -> None:
    sources = {source["uid"]: source for source in load_yaml(DATASOURCES)["datasources"]}
    assert set(sources) == {"cascade-prometheus", "cascade-postgres"}
    assert sources["cascade-prometheus"]["url"] == "http://prometheus:9090"
    postgres = sources["cascade-postgres"]
    assert postgres["type"] == "grafana-postgresql-datasource"
    assert postgres["user"] == "${POSTGRES_READONLY_USER}"
    assert postgres["secureJsonData"]["password"] == "${POSTGRES_READONLY_PASSWORD}"
    assert postgres["jsonData"]["database"] == load_settings().postgres.database


def test_the_provider_loads_the_mounted_dashboard_directory_and_forbids_ui_edits() -> None:
    [provider] = load_yaml(PROVIDERS)["providers"]
    assert provider["options"]["path"] == "/etc/grafana/dashboards"
    assert provider["allowUiUpdates"] is False
    assert provider["disableDeletion"] is True


# --- Boards -------------------------------------------------------------------------------------


def test_the_three_boards_of_chapter_07_exist_with_unique_uids() -> None:
    found = boards()
    assert set(found) == BOARDS
    assert {board["title"] for board in found.values()} == {
        "Cascade — Service health",
        "Cascade — Stream",
        "Cascade — Model quality & drift",
    }
    uids = [board["uid"] for board in found.values()]
    assert len(set(uids)) == len(uids)
    assert all(
        "cascade" in board["tags"] and board["editable"] is False for board in found.values()
    )


def test_panel_ids_are_unique_and_every_panel_fits_the_grid() -> None:
    for name, board in boards().items():
        ids = [panel["id"] for panel in board["panels"]]
        assert len(set(ids)) == len(ids), name
        for panel in board["panels"]:
            grid = panel["gridPos"]
            assert grid["x"] >= 0 and grid["x"] + grid["w"] <= 24, (name, panel["title"])


def test_every_query_uses_a_provisioned_datasource() -> None:
    uids = {source["uid"] for source in load_yaml(DATASOURCES)["datasources"]}
    for name, panel, target in targets():
        assert target["datasource"]["uid"] in uids, (name, panel["title"])
        assert panel["datasource"]["uid"] in uids, (name, panel["title"])


def test_every_cascade_metric_on_a_board_is_emitted_by_the_code() -> None:
    emitted = emitted_cascade_metrics()
    assert "cascade_model_version" in emitted
    for name, panel, target in targets():
        for metric in re.findall(r"\b(cascade_[a-z0-9_]+)", target.get("expr", "")):
            base = metric
            for suffix in HISTOGRAM_SUFFIXES:
                if metric.endswith(suffix) and metric.removesuffix(suffix) in emitted:
                    base = metric.removesuffix(suffix)
            assert base in emitted, (name, panel["title"], metric)


def test_the_stream_and_service_boards_cover_the_chapter_07_metrics() -> None:
    # Every custom metric of chapter 07 section 2 is on a board, so nothing is emitted unseen.
    used = {
        metric
        for _, _, target in targets()
        for metric in re.findall(r"\b(cascade_[a-z0-9_]+)", target.get("expr", ""))
    }
    used |= {metric.removesuffix(suffix) for metric in used for suffix in HISTOGRAM_SUFFIXES}
    assert emitted_cascade_metrics() <= used


def test_model_quality_sql_names_only_catalog_metrics_and_slices() -> None:
    sql = [target["rawSql"] for _, _, target in targets() if "rawSql" in target]
    assert sql
    for text in sql:
        for match in re.finditer(r"metric\s*=\s*'([^']+)'", text):
            assert match.group(1) in catalog.METRICS, match.group(1)
        for match in re.finditer(r"metric IN \(([^)]*)\)", text):
            for name in re.findall(r"'([^']+)'", match.group(1)):
                assert name in catalog.METRICS, name
        for match in re.finditer(r"slice\s*=\s*'([^']+)'", text):
            assert catalog.is_known_slice(match.group(1)), match.group(1)
        for match in re.finditer(r"slice IN \(([^)]*)\)", text):
            for name in re.findall(r"'([^']+)'", match.group(1)):
                assert catalog.is_known_slice(name), name


def test_model_quality_sql_reads_only_tables_of_the_ddl() -> None:
    ddl = (INFRA / "sql" / "001_cascade.sql").read_text(encoding="utf-8")
    tables = set(re.findall(r"CREATE TABLE IF NOT EXISTS cascade\.(\w+)", ddl))
    for _, panel, target in targets():
        for table in re.findall(r"cascade\.(\w+)", target.get("rawSql", "")):
            assert table in tables, (panel["title"], table)


def test_model_quality_board_is_per_sim_run_and_ignores_the_wall_clock() -> None:
    board = boards()["model_quality.json"]
    [variable] = board["templating"]["list"]
    assert variable["name"] == "sim_run_id"
    assert "cascade.sim_runs" in variable["query"]
    assert board["timepicker"]["hidden"] is True
    for _, panel, target in targets():
        if "rawSql" in target:
            assert "$__timeFilter" not in target["rawSql"], panel["title"]


# --- Catalog ------------------------------------------------------------------------------------


def test_catalog_names_are_unique_snake_case() -> None:
    assert len(set(catalog.METRICS)) == len(catalog.METRICS)
    assert all(re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in catalog.METRICS)


@pytest.mark.parametrize(
    ("text", "known"),
    [
        ("all", True),
        ("hub=hub", True),
        ("trigger=event", True),
        ("o_fltcat=IFR", True),
        ("feature=o_vis_sm", True),
        ("hub=", False),
        ("weather=IFR", False),
        ("ALL", False),
    ],
)
def test_slice_texts(text: str, known: bool) -> None:
    assert catalog.is_known_slice(text) is known


def test_slice_name_rejects_unknown_dimensions() -> None:
    assert catalog.slice_name("hub", "non_hub") == "hub=non_hub"
    with pytest.raises(ValueError, match="unknown slice dimension"):
        catalog.slice_name("weather", "IFR")
