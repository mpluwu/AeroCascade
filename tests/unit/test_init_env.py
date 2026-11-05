"""``scripts/init_env.py``: run as the real script, because what it prints matters as much."""

import base64
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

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


def test_existing_file_is_not_overwritten_and_it_is_not_an_error(tmp_path: Path) -> None:
    destination = tmp_path / ".env"
    destination.write_text("POSTGRES_PASSWORD=keep-me\n")
    destination.chmod(0o640)
    result = run_script(EXAMPLE, destination)
    assert result.returncode == 0
    assert "already exists" in result.stdout
    assert destination.read_text() == "POSTGRES_PASSWORD=keep-me\n"
    assert stat.S_IMODE(destination.stat().st_mode) == 0o640


def test_no_value_is_printed(created: tuple[subprocess.CompletedProcess[str], Path]) -> None:
    result, destination = created
    output = result.stdout + result.stderr
    template = read_env(EXAMPLE)
    for name, value in read_env(destination).items():
        if value != template[name]:
            assert value not in output, f"value of {name} was printed"
    assert "POSTGRES_PASSWORD" in output  # names are printed, so a human knows what happened
