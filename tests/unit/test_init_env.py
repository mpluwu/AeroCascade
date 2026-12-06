"""``scripts/init_env.py``: run as the real script, because what it prints matters as much."""

import ast
import base64
import importlib.util
import os
import re
import secrets
import stat
import subprocess
import sys
import uuid
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "init_env.py"
EXAMPLE = REPO_ROOT / ".env.example"
PLACEHOLDER = re.compile(r"^(change-me|generate-once)")


def run_script(source: Path, destination: Path) -> subprocess.CompletedProcess[str]:
    """Run the script as ``make env`` would, with explicit paths."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(source), str(destination)],
        capture_output=True,
        text=True,
        check=False,
    )


def read_env(path: Path) -> dict[str, str]:
    """Parse a dotenv file into a dict."""
    pairs = (
        line.split("=", 1)
        for line in path.read_text().splitlines()
        if line and not line.startswith("#")
    )
    return dict(pairs)


@pytest.fixture
def created(tmp_path: Path) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Create one env file from the real template."""
    destination = tmp_path / ".env"
    return run_script(EXAMPLE, destination), destination


def test_exits_zero_and_creates_the_file(created: tuple[subprocess.CompletedProcess[str], Path]):
    result, destination = created
    assert result.returncode == 0, result.stderr
    assert destination.is_file()


def test_every_variable_of_the_template_is_present(
    created: tuple[subprocess.CompletedProcess[str], Path],
) -> None:
    assert set(read_env(created[1])) == set(read_env(EXAMPLE))


def test_no_placeholder_is_left(created: tuple[subprocess.CompletedProcess[str], Path]) -> None:
    leftovers = [name for name, value in read_env(created[1]).items() if PLACEHOLDER.match(value)]
    assert leftovers == []


def test_generated_values_are_url_safe_and_unique(
    created: tuple[subprocess.CompletedProcess[str], Path],
) -> None:
    values = read_env(created[1])
    names = [
        "POSTGRES_PASSWORD",
        "POSTGRES_READONLY_PASSWORD",
        "MINIO_ROOT_PASSWORD",
        "CASCADE_API_KEY",
        "AIRFLOW_ADMIN_PASSWORD",
        "GRAFANA_ADMIN_PASSWORD",
    ]
    generated = [values[name] for name in names]
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{32,}", value) for value in generated)
    assert not any(value.startswith("-") for value in generated)
    assert len(set(generated)) == len(generated)


def test_two_files_get_different_secrets(tmp_path: Path) -> None:
    run_script(EXAMPLE, tmp_path / "one")
    run_script(EXAMPLE, tmp_path / "two")
    one = read_env(tmp_path / "one")
    two = read_env(tmp_path / "two")
    assert one["POSTGRES_PASSWORD"] != two["POSTGRES_PASSWORD"]
    assert one["KAFKA_CLUSTER_ID"] != two["KAFKA_CLUSTER_ID"]


def test_aws_values_are_tied_to_minio(
    created: tuple[subprocess.CompletedProcess[str], Path],
) -> None:
    values = read_env(created[1])
    assert values["AWS_ACCESS_KEY_ID"] == values["MINIO_ROOT_USER"]
    assert values["AWS_SECRET_ACCESS_KEY"] == values["MINIO_ROOT_PASSWORD"]


def test_ties_hold_whatever_the_order_in_the_template(tmp_path: Path) -> None:
    source = tmp_path / "reordered"
    source.write_text(
        "AWS_SECRET_ACCESS_KEY=change-me\nAWS_ACCESS_KEY_ID=x\n"
        "MINIO_ROOT_PASSWORD=change-me\nMINIO_ROOT_USER=boss\n"
    )
    run_script(source, tmp_path / "out")
    values = read_env(tmp_path / "out")
    assert values["AWS_ACCESS_KEY_ID"] == "boss"
    assert values["AWS_SECRET_ACCESS_KEY"] == values["MINIO_ROOT_PASSWORD"]


@pytest.fixture
def init_env() -> ModuleType:
    """Load the script as a module, to reach its generators; nothing here writes a file."""
    spec = importlib.util.spec_from_file_location("init_env_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_token_with_a_leading_dash_is_drawn_again(
    init_env: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Random output would hit this only about 1 run in 10, so the draw is scripted.
    draws = iter(["-reads-as-an-option", "--also-an-option", "good-token"])
    monkeypatch.setattr(secrets, "token_urlsafe", lambda _bytes: next(draws))
    assert init_env._token() == "good-token"


def test_a_cluster_id_with_a_leading_dash_is_drawn_again(
    init_env: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 0xF8 is 111110xx in binary, and 62 is "-" in base64url. Random output would hit it about 1 run
    # in 64, so the draw is scripted.
    dash_first = uuid.UUID(bytes=b"\xf8" + b"\x00" * 15)
    good = uuid.UUID(bytes=b"\x00" * 15 + b"\x01")
    draws = iter([dash_first, good])
    monkeypatch.setattr(uuid, "uuid4", lambda: next(draws))
    assert base64.urlsafe_b64encode(dash_first.bytes).startswith(b"-")
    cluster_id = init_env._cluster_id()
    assert cluster_id == base64.urlsafe_b64encode(good.bytes).decode().rstrip("=")
    assert not cluster_id.startswith("-")


def test_cluster_id_is_a_22_character_base64url_uuid(
    created: tuple[subprocess.CompletedProcess[str], Path],
) -> None:
    cluster_id = read_env(created[1])["KAFKA_CLUSTER_ID"]
    assert re.fullmatch(r"[A-Za-z0-9_-]{22}", cluster_id)
    assert not cluster_id.startswith("-")
    assert len(base64.urlsafe_b64decode(cluster_id + "==")) == 16


def test_non_secret_settings_keep_the_template_value(
    created: tuple[subprocess.CompletedProcess[str], Path],
) -> None:
    values = read_env(created[1])
    template = read_env(EXAMPLE)
    for name in (
        "POSTGRES_USER",
        "POSTGRES_READONLY_USER",
        "MINIO_ROOT_USER",
        "MLFLOW_TRACKING_URI",
        "MLFLOW_S3_ENDPOINT_URL",
        "CASCADE__KAFKA__BOOTSTRAP_SERVERS",
        "CASCADE__POSTGRES__PORT",
        "AIRFLOW_ADMIN_USER",
    ):
        assert values[name] == template[name]


def test_airflow_uid_is_the_user_running_it(
    created: tuple[subprocess.CompletedProcess[str], Path],
) -> None:
    # The Airflow container writes data/ as this uid, so the files stay the host user's.
    assert read_env(created[1])["AIRFLOW_UID"] == str(os.getuid())


def test_comments_are_kept(created: tuple[subprocess.CompletedProcess[str], Path]) -> None:
    template_comments = [line for line in EXAMPLE.read_text().splitlines() if line.startswith("#")]
    written = created[1].read_text().splitlines()
    assert all(comment in written for comment in template_comments)


def test_mode_is_0600_whatever_the_umask(tmp_path: Path) -> None:
    destination = tmp_path / "loose"
    subprocess.run(
        ["sh", "-c", f'umask 000; "{sys.executable}" "{SCRIPT}" "{EXAMPLE}" "{destination}"'],
        check=True,
        capture_output=True,
    )
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600


def test_existing_values_and_mode_are_kept_and_it_is_not_an_error(tmp_path: Path) -> None:
    destination = tmp_path / ".env"
    destination.write_text("POSTGRES_PASSWORD=keep-me\n")
    destination.chmod(0o640)
    result = run_script(EXAMPLE, destination)
    assert result.returncode == 0
    assert "already exists" in result.stdout
    assert destination.read_text().startswith("POSTGRES_PASSWORD=keep-me\n")
    assert read_env(destination)["POSTGRES_PASSWORD"] == "keep-me"
    assert stat.S_IMODE(destination.stat().st_mode) == 0o640


def test_a_complete_file_is_left_byte_for_byte(tmp_path: Path) -> None:
    destination = tmp_path / ".env"
    run_script(EXAMPLE, destination)
    before = destination.read_bytes()
    result = run_script(EXAMPLE, destination)
    assert result.returncode == 0
    assert destination.read_bytes() == before
    assert "Added" not in result.stdout


def test_variables_new_in_the_template_are_appended(tmp_path: Path) -> None:
    # A later task adds a compose variable. Compose checks every variable, so without this all make
    # targets would fail, and regenerating is not an option because volumes keep the old secrets.
    source = tmp_path / "template"
    source.write_text("OLD_SECRET=change-me\nNEW_SECRET=change-me\nNEW_PLAIN=plain\n")
    destination = tmp_path / ".env"
    destination.write_text("OLD_SECRET=keep-me")  # no newline at the end, as an editor may leave it
    result = run_script(source, destination)
    assert result.returncode == 0
    values = read_env(destination)
    assert values["OLD_SECRET"] == "keep-me"
    assert values["NEW_PLAIN"] == "plain"
    assert re.fullmatch(r"[A-Za-z0-9_-]{32,}", values["NEW_SECRET"])
    assert "NEW_SECRET" in result.stdout
    assert values["NEW_SECRET"] not in result.stdout


def test_a_tied_variable_added_later_takes_the_existing_partner_value(tmp_path: Path) -> None:
    destination = tmp_path / ".env"
    destination.write_text("MINIO_ROOT_USER=boss\nMINIO_ROOT_PASSWORD=existing\n")
    run_script(EXAMPLE, destination)
    values = read_env(destination)
    assert values["AWS_ACCESS_KEY_ID"] == "boss"
    assert values["AWS_SECRET_ACCESS_KEY"] == "existing"


def test_an_exported_variable_is_not_added_twice(tmp_path: Path) -> None:
    source = tmp_path / "template"
    source.write_text("ONE=change-me\n")
    destination = tmp_path / ".env"
    destination.write_text("export ONE=keep-me\n")
    run_script(source, destination)
    assert destination.read_text() == "export ONE=keep-me\n"


@pytest.fixture
def fresh_repo(tmp_path: Path, init_env: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the script at a repo root with a template and no ``.env``, never the real one."""
    (tmp_path / ".env.example").write_text(EXAMPLE.read_text())
    monkeypatch.setattr(init_env, "_REPO_ROOT", tmp_path)
    return tmp_path


def test_refuses_to_create_while_data_volumes_exist(
    init_env: ModuleType,
    fresh_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A re-clone shares these volumes because the project name is fixed. New secrets would replace
    # the only remaining copy of the old ones when compose recreates the containers.
    monkeypatch.setattr(init_env, "existing_data_volumes", lambda: ["cascade_postgres-data"])
    assert init_env.main([str(fresh_repo / ".env.example")]) == 1
    assert not (fresh_repo / ".env").exists()
    message = capsys.readouterr().err
    assert "cascade_postgres-data" in message
    assert "restore the old .env" in message
    assert "docker volume rm cascade_postgres-data" in message


def test_creates_the_real_file_when_no_data_volume_exists(
    init_env: ModuleType, fresh_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(init_env, "existing_data_volumes", lambda: [])
    assert init_env.main([str(fresh_repo / ".env.example")]) == 0
    assert (fresh_repo / ".env").is_file()


def test_an_existing_file_is_kept_whatever_volumes_exist(
    init_env: ModuleType, fresh_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_run() -> list[str]:
        raise AssertionError("volumes matter only when a new file would be created")

    monkeypatch.setattr(init_env, "existing_data_volumes", must_not_run)
    (fresh_repo / ".env").write_text("POSTGRES_PASSWORD=keep-me\n")
    assert init_env.main([str(fresh_repo / ".env.example")]) == 0
    assert read_env(fresh_repo / ".env")["POSTGRES_PASSWORD"] == "keep-me"


def test_an_explicit_destination_skips_the_volume_check(
    init_env: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(init_env, "existing_data_volumes", lambda: ["cascade_postgres-data"])
    assert init_env.main([str(EXAMPLE), str(tmp_path / "elsewhere")]) == 0


def test_no_docker_counts_as_no_volumes(
    init_env: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_docker(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("docker")

    monkeypatch.setattr(subprocess, "run", no_docker)
    assert init_env.existing_data_volumes() == []


def test_volume_inspection_reports_only_what_exists(
    init_env: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def inspect(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        code = 0 if command[-1] == "cascade_kafka-data" else 1
        return subprocess.CompletedProcess(command, code)

    monkeypatch.setattr(subprocess, "run", inspect)
    assert init_env.existing_data_volumes() == ["cascade_kafka-data"]


def test_data_volume_names_match_the_compose_file(init_env: ModuleType) -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())
    expected = {f"{compose['name']}_{volume}" for volume in compose["volumes"]}
    assert set(init_env.DATA_VOLUMES) | set(init_env.UNTIED_VOLUMES) == expected
    assert not set(init_env.DATA_VOLUMES) & set(init_env.UNTIED_VOLUMES)


def test_script_runs_on_an_old_system_python() -> None:
    # It runs before any venv exists, so on an older WSL distro this is python3.8. The test suite
    # runs on 3.11 and would not otherwise notice newer syntax or zip(strict=...).
    source = SCRIPT.read_text()
    ast.parse(source, feature_version=(3, 8))
    assert "strict=" not in source
    assert "removeprefix" not in source


def test_no_value_is_printed(created: tuple[subprocess.CompletedProcess[str], Path]) -> None:
    result, destination = created
    output = result.stdout + result.stderr
    template = read_env(EXAMPLE)
    for name, value in read_env(destination).items():
        if value != template[name]:
            assert value not in output, f"value of {name} was printed"
    assert "POSTGRES_PASSWORD" in output  # names are printed, so a human knows what happened
