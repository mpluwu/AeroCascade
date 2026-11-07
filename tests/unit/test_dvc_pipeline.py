"""The DVC pipeline (08 §9): real commands, the spec's stage order, no secrets, no analytics."""

import configparser
import re
import shlex
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from cascade.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]


def stages() -> dict[str, dict[str, Any]]:
    loaded: dict[str, Any] = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    found: dict[str, dict[str, Any]] = loaded["stages"]
    return found


def test_stages_follow_the_spec_order() -> None:
    assert list(stages()) == [
        "ingest_bts",
        "ref_airports",
        "ingest_metar",
        "normalize_flights",
        "normalize_metar",
        "build_events",
        "stats",
        "backfill_features",
        "dataset",
    ]


@pytest.mark.parametrize("name", list(stages()))
def test_every_stage_runs_a_cascade_command_that_exists(name: str) -> None:
    command = re.sub(r"\$\{[^}]+\}", "2026-07", stages()[name]["cmd"])
    words = shlex.split(command)
    assert words[0] == "cascade"
    group, sub = words[1], words[2]
    result = CliRunner().invoke(app, [group, sub, "--help"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("name", list(stages()))
def test_outputs_live_under_data(name: str) -> None:
    for out in stages()[name].get("outs", []):
        path = next(iter(out)) if isinstance(out, dict) else out
        assert path.startswith("data/"), path


def test_manifests_are_ledgers_that_are_kept_and_not_cached() -> None:
    ledgers = {}
    for stage in stages().values():
        for out in stage.get("outs", []):
            if isinstance(out, dict):
                ledgers.update(out)
    assert set(ledgers) == {"data/manifests/bts.jsonl", "data/manifests/iem_metar.jsonl"}
    assert all(spec == {"cache": False, "persist": True} for spec in ledgers.values())


def test_raw_downloads_are_not_tracked() -> None:
    text = (REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8")
    assert "data/raw" not in text


def test_dvc_config_has_the_minio_remote_no_credentials_and_no_analytics() -> None:
    config = configparser.ConfigParser()
    config.read(REPO_ROOT / ".dvc" / "config")
    assert config["core"]["analytics"] == "false"
    assert config["core"]["remote"] == "minio"
    # DVC writes the section name with its own quotes: ['remote "minio"'].
    remote = config["'remote \"minio\"'"]
    assert remote["url"] == "s3://dvc"
    assert remote["endpointurl"] == "http://localhost:9000"
    assert not {"access_key_id", "secret_access_key", "credentialpath"} & set(remote)
