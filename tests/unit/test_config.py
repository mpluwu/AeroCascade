"""Settings: precedence, typo rejection, secrets and agreement with the spec's config block."""

import copy
import hashlib
import json
import os
import pickle
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from cascade.common.config import Settings, get_settings, load_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YAML = REPO_ROOT / "configs" / "default.yaml"
SECRET = "hunter2-not-a-real-password"


def write_env(path: Path, **variables: str) -> Path:
    """Write a dotenv file; the name of each keyword is the variable name."""
    path.write_text("".join(f"{name}={value}\n" for name, value in variables.items()))
    return path


@pytest.fixture
def env_file(tmp_path: Path) -> Path:
    """Return a path for a dotenv file that belongs to this test only."""
    return tmp_path / "test.env"


@pytest.fixture(autouse=True)
def real_default_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo the data isolation of ``tests/conftest.py``: these tests check the config's own paths.

    Nothing here reads or writes data, so the repo's ``data/`` stays untouched.
    """
    monkeypatch.delenv("CASCADE__PROJECT__DATA_DIR", raising=False)
    monkeypatch.delenv("CASCADE__PROJECT__REPORTS_DIR", raising=False)


def default_block() -> dict[str, Any]:
    """Parse the repo's config file."""
    loaded: dict[str, Any] = yaml.safe_load(DEFAULT_YAML.read_text(encoding="utf-8"))
    return loaded


def spec_block() -> dict[str, Any]:
    """Parse the YAML block in chapter 01 section 6, the authoritative key names."""
    text = (REPO_ROOT / "docs" / "spec" / "01_architecture.md").read_text(encoding="utf-8")
    match = re.search(r"## 6\. Configuration.*?```yaml\n(.*?)```", text, re.DOTALL)
    assert match is not None
    loaded: dict[str, Any] = yaml.safe_load(match.group(1))
    return loaded


def assert_contains(expected: Any, actual: Any, path: str = "") -> None:
    """Check that every key and value in ``expected`` also exists in ``actual``."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            assert key in actual, f"missing {path}.{key}"
            assert_contains(value, actual[key], f"{path}.{key}")
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


# --- The YAML and the spec ------------------------------------------------------------------------


def test_default_yaml_matches_the_spec_block() -> None:
    assert default_block() == spec_block()


def test_every_key_of_the_spec_block_loads_with_its_value() -> None:
    assert_contains(spec_block(), load_settings().model_dump(mode="json"))


def test_every_kafka_topic_from_the_spec_is_present() -> None:
    topics = load_settings().kafka.topics
    assert set(topics) == {
        "replay.events.v1",
        "scoring.requests.v1",
        "predictions.v1",
        "dlq.v1",
        "live.metar.v1",
        "live.nas.v1",
    }
    assert topics["replay.events.v1"].partitions == 1
    assert topics["scoring.requests.v1"].partitions == 6


def test_no_secret_key_is_in_the_yaml() -> None:
    def keys(node: Any) -> list[str]:
        if not isinstance(node, dict):
            return []
        return [*node, *(key for value in node.values() for key in keys(value))]

    sensitive = ("password", "secret", "access_key", "token", "api_key")
    assert [key for key in keys(default_block()) if any(s in key for s in sensitive)] == []


# --- Precedence, one assertion per level ----------------------------------------------------------


def test_yaml_is_the_lowest_level() -> None:
    assert load_settings().postgres.user == "cascade"
    assert load_settings().mlflow.tracking_uri == "http://localhost:5000"


def test_tool_variable_in_dotenv_overrides_yaml(env_file: Path) -> None:
    write_env(env_file, MLFLOW_TRACKING_URI="http://from-dotenv:5000")
    assert load_settings(env_file=env_file).mlflow.tracking_uri == "http://from-dotenv:5000"


def test_tool_variable_in_process_env_overrides_tool_variable_in_dotenv(
    env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_env(env_file, POSTGRES_USER="from-dotenv")
    monkeypatch.setenv("POSTGRES_USER", "from-process")
    assert load_settings(env_file=env_file).postgres.user == "from-process"


def test_cascade_name_in_dotenv_overrides_tool_variable_in_process_env(
    env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_env(env_file, CASCADE__POSTGRES__USER="cascade-dotenv")
    monkeypatch.setenv("POSTGRES_USER", "tool-process")
    assert load_settings(env_file=env_file).postgres.user == "cascade-dotenv"


def test_cascade_name_in_process_env_overrides_cascade_name_in_dotenv(
    env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_env(env_file, CASCADE__POSTGRES__USER="cascade-dotenv")
    monkeypatch.setenv("CASCADE__POSTGRES__USER", "cascade-process")
    assert load_settings(env_file=env_file).postgres.user == "cascade-process"


def test_init_kwargs_override_everything(env_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_env(env_file, CASCADE__POSTGRES__USER="cascade-dotenv")
    monkeypatch.setenv("CASCADE__POSTGRES__USER", "cascade-process")
    settings = load_settings(env_file=env_file, postgres={"user": "from-kwargs"})
    assert settings.postgres.user == "from-kwargs"
    assert settings.postgres.host == "localhost"  # only the given key changed


def test_every_tool_variable_reaches_its_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "POSTGRES_USER": "u",
        "POSTGRES_PASSWORD": "p",
        "POSTGRES_READONLY_USER": "ru",
        "POSTGRES_READONLY_PASSWORD": "rp",
        "AWS_ACCESS_KEY_ID": "key",
        "AWS_SECRET_ACCESS_KEY": "sk",
        "MLFLOW_TRACKING_URI": "http://mlflow:5000",
        "MLFLOW_S3_ENDPOINT_URL": "http://minio:9000",
    }.items():
        monkeypatch.setenv(name, value)
    settings = load_settings()
    postgres, s3 = settings.postgres, settings.s3
    assert (postgres.user, postgres.readonly_user) == ("u", "ru")
    assert postgres.password is not None and postgres.password.get_secret_value() == "p"
    assert postgres.readonly_password is not None
    assert postgres.readonly_password.get_secret_value() == "rp"
    assert s3.access_key_id is not None and s3.access_key_id.get_secret_value() == "key"
    assert s3.secret_access_key is not None and s3.secret_access_key.get_secret_value() == "sk"
    assert settings.mlflow.tracking_uri == "http://mlflow:5000"
    assert s3.endpoint_url == "http://minio:9000"


def test_empty_values_count_as_unset(env_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Compose often passes ${VAR:-} as an empty string; that must not blank out a real value.
    write_env(env_file, POSTGRES_USER="from-dotenv")
    monkeypatch.setenv("POSTGRES_USER", "")
    monkeypatch.setenv("CASCADE__KAFKA__BOOTSTRAP_SERVERS", "")
    settings = load_settings(env_file=env_file)
    assert settings.postgres.user == "from-dotenv"
    assert settings.kafka.bootstrap_servers == "localhost:9092"


def test_loading_does_not_change_os_environ(
    env_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_env(env_file, POSTGRES_USER="from-dotenv", CASCADE__KAFKA__BOOTSTRAP_SERVERS="dotenv:9")
    before = dict(os.environ)
    load_settings(env_file=env_file)
    assert dict(os.environ) == before


# --- Overrides and type coercion ------------------------------------------------------------------


def test_nested_override_coerces_types(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASCADE__KAFKA__BOOTSTRAP_SERVERS", "kafka:19092")
    monkeypatch.setenv("CASCADE__TRAINING__LGBM__NUM_LEAVES", "31")
    monkeypatch.setenv("CASCADE__TRAINING__LGBM__LEARNING_RATE", "0.1")
    monkeypatch.setenv("CASCADE__SCORER__SHADOW", "false")
    settings = load_settings()
    assert settings.kafka.bootstrap_servers == "kafka:19092"
    assert settings.training.lgbm.num_leaves == 31
    assert settings.training.lgbm.learning_rate == 0.1
    assert settings.scorer.shadow is False
    assert settings.training.lgbm.objective == "binary"  # siblings still come from YAML


def test_json_list_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASCADE__SCOPE__CARRIERS", '["UA", "DL"]')
    assert load_settings().scope.carriers == ("UA", "DL")


def test_json_list_override_from_dotenv(env_file: Path) -> None:
    write_env(env_file, CASCADE__SCOPE__HUBS='["SFO"]')
    assert load_settings(env_file=env_file).scope.hubs == ("SFO",)


def test_invalid_value_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASCADE__POSTGRES__PORT", "not-a-port")
    with pytest.raises(ValidationError):
        load_settings()


def test_log_depth_limit_must_leave_room_for_the_line_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CASCADE__PROJECT__LOG_MAX_DEPTH", "0")
    with pytest.raises(ValidationError):
        load_settings()


# --- Typos fail loudly, unrelated variables do not ------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "CASCADE__KAFKA__BOOTSTRAP_SERVER",  # misspelled key
        "CASCADE__SCOPE__CAROTTERS",  # misspelled key
        "CASCADE__KAFAK__BOOTSTRAP_SERVERS",  # misspelled section
        "CASCADE__TRAINING__LGBM__NUM_LEAF",  # misspelled key in a nested section
    ],
)
def test_typo_in_process_env_raises(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError):
        load_settings()


@pytest.mark.parametrize(
    "name", ["CASCADE__KAFKA__BOOTSTRAP_SERVER", "CASCADE__KAFAK__BOOTSTRAP_SERVERS"]
)
def test_typo_in_dotenv_raises(name: str, env_file: Path) -> None:
    write_env(env_file, **{name: "1"})
    with pytest.raises(ValueError):
        load_settings(env_file=env_file)


def test_empty_value_of_a_misspelled_name_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    # The documented limit of the typo check: compose passes ${VAR:-} as an empty string, and an
    # empty value overrides nothing, so the setting keeps the value it would have had anyway.
    monkeypatch.setenv("CASCADE__POSTGRES__PROT", "")
    assert load_settings().postgres.port == 5432


@pytest.mark.parametrize("key", ["DEFUALT", "default_rate", "12O", "1.5", "-5", "٣", "120 "])
def test_misspelled_horizon_sampling_key_from_env_raises(
    key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(f"CASCADE__TRAINING__HORIZON_SAMPLING__{key}", "0.9")
    with pytest.raises(ValidationError, match="minutes or 'default'"):
        load_settings()


@pytest.mark.parametrize("key", ["defualt", "Default", "12O", "", "1.5"])
def test_misspelled_horizon_sampling_key_from_json_or_yaml_raises(
    key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CASCADE__TRAINING__HORIZON_SAMPLING", json.dumps({key: 0.5}))
    with pytest.raises(ValidationError, match="minutes or 'default'"):
        load_settings()
    monkeypatch.delenv("CASCADE__TRAINING__HORIZON_SAMPLING")
    config = default_block()
    config["training"]["horizon_sampling"][key] = 0.5
    path = tmp_path / "typo.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValidationError, match="minutes or 'default'"):
        load_settings(config_file=path)


def test_typo_in_yaml_raises(tmp_path: Path) -> None:
    config = default_block()
    config["kafka"]["bootstrap_server"] = config["kafka"].pop("bootstrap_servers")
    path = tmp_path / "typo.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValidationError):
        load_settings(config_file=path)


def test_unknown_yaml_section_raises(tmp_path: Path) -> None:
    config = default_block()
    config["kafak"] = {}
    path = tmp_path / "typo.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValidationError):
        load_settings(config_file=path)


def test_missing_yaml_key_raises(tmp_path: Path) -> None:
    config = default_block()
    del config["prediction"]["horizons_min"]
    path = tmp_path / "short.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValidationError):
        load_settings(config_file=path)


def test_real_env_example_loads_because_unrelated_variables_are_ignored() -> None:
    # .env.example holds MINIO_ROOT_USER, KAFKA_CLUSTER_ID, CASCADE_API_KEY and more, none of which
    # are settings. This is the file a real .env is copied from, so it is the realistic test.
    settings = load_settings(env_file=REPO_ROOT / ".env.example")
    assert settings.kafka.bootstrap_servers == "localhost:9092"
    assert settings.postgres.readonly_user == "cascade_ro"
    assert settings.postgres.password is not None
    assert settings.postgres.password.get_secret_value() == "change-me"


def test_unrelated_process_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASCADE_API_KEY", "x")
    monkeypatch.setenv("KAFKA_CLUSTER_ID", "x")
    assert load_settings().project.name == "cascade"


# --- Secrets --------------------------------------------------------------------------------------


@pytest.fixture
def settings_with_secrets(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Settings where every credential holds the same recognizable value."""
    for name in (
        "POSTGRES_PASSWORD",
        "POSTGRES_READONLY_PASSWORD",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
    ):
        monkeypatch.setenv(name, SECRET)
    return load_settings()


def test_secrets_default_to_none() -> None:
    settings = load_settings()
    assert settings.postgres.password is None
    assert settings.postgres.readonly_password is None
    assert settings.s3.access_key_id is None
    assert settings.s3.secret_access_key is None


def test_secrets_are_absent_from_repr_and_dumps(settings_with_secrets: Settings) -> None:
    settings = settings_with_secrets
    for text in (
        repr(settings),
        str(settings),
        repr(settings.postgres),
        settings.model_dump_json(),
        str(settings.model_dump()),
    ):
        assert SECRET not in text
        for field in ("password", "secret_access_key", "access_key_id"):
            assert field not in text


def test_secrets_are_readable_on_purpose(settings_with_secrets: Settings) -> None:
    password = settings_with_secrets.postgres.password
    assert password is not None
    assert password.get_secret_value() == SECRET


@pytest.mark.parametrize(
    "name",
    [
        "CASCADE__POSTGRES__PASSWORDD",
        "CASCADE__POSTGRES__PORT",
        "CASCADE__POSTGRE__PASSWORD",
        "CASCADE__TRAINING__HORIZON_SAMPLING__PASSWORD",
    ],
)
def test_validation_errors_never_echo_the_value(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name, SECRET)
    with pytest.raises(ValueError) as caught:
        load_settings()
    assert SECRET not in str(caught.value)


def test_hashable_dump_has_no_secret_host_or_path(settings_with_secrets: Settings) -> None:
    text = str(settings_with_secrets.hashable_dump())
    assert SECRET not in text
    assert "localhost" not in text
    assert "http://" not in text
    assert str(REPO_ROOT) not in text


def test_hashable_dump_survives_a_move_between_laptop_and_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    laptop = load_settings().hashable_dump()
    monkeypatch.setenv("CASCADE__KAFKA__BOOTSTRAP_SERVERS", "kafka:19092")
    monkeypatch.setenv("CASCADE__SCORER__BENTO_URL", "http://bento:3000")
    monkeypatch.setenv("CASCADE__POSTGRES__HOST", "postgres")
    monkeypatch.setenv("CASCADE__PROJECT__DATA_DIR", "/data")
    monkeypatch.setenv("CASCADE__PROJECT__LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("CASCADE__HTTP__USER_AGENT", "only-the-laptop-has-this-in-its-dotenv/0.1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    assert load_settings().hashable_dump() == laptop


def test_hashable_dump_changes_with_an_experiment_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    before = load_settings().hashable_dump()
    monkeypatch.setenv("CASCADE__PREDICTION__HORIZONS_MIN", "[60]")
    assert load_settings().hashable_dump() != before


def config_hash() -> str:
    """Hash the settings the way T1.8 will: SHA-256 of the sorted JSON dump."""
    dump = load_settings().hashable_dump()
    return hashlib.sha256(json.dumps(dump, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CASCADE__PROJECT__NAME", "other"),
        ("CASCADE__PROJECT__LOG_MAX_DEPTH", "5"),
        ("CASCADE__HTTP__USER_AGENT", "cascade/0.1 (+https://example.test/repo)"),
        ("CASCADE__HTTP__TIMEOUT_S", "1"),
        ("CASCADE__HTTP__MAX_RETRIES", "1"),
        ("CASCADE__HTTP__BACKOFF_BASE_S", "1"),
        ("CASCADE__HTTP__RETRY_AFTER_MAX_S", "1"),
        ("CASCADE__HTTP__CACHE_DIR", "/elsewhere"),
        ("CASCADE__HTTP__IEM_SLEEP_S", "9"),
        ("CASCADE__HTTP__AWC_MIN_INTERVAL_S", "9"),
        ("CASCADE__HTTP__NAS_POLL_S", "9"),
        ("CASCADE__KAFKA__ADMIN_TIMEOUT_S", "99"),
        ("CASCADE__KAFKA__REPLICATION_FACTOR", "3"),
        ("CASCADE__DASHBOARD__REFRESH_SECONDS", "60"),
        ("CASCADE__LIVE__METAR_POLL_S", "60"),
        ("CASCADE__LIVE__TAF_POLL_S", "60"),
        ("CASCADE__LIVE__STATIONS", "network"),
        ("CASCADE__HEALTH__CLIENT_TIMEOUT_S", "99"),
        ("CASCADE__HEALTH__CHECK_TIMEOUT_S", "99"),
        ("CASCADE__HEALTH__REDIS_PROBE_TTL_S", "99"),
    ],
)
def test_config_hash_ignores_what_cannot_change_results(
    name: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = config_hash()
    monkeypatch.setenv(name, value)
    assert config_hash() == before


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CASCADE__PROJECT__SEED", "7"),
        ("CASCADE__SCOPE__CARRIERS", '["DL"]'),
        ("CASCADE__PREDICTION__DELAY_THRESHOLD_MIN", "30"),
        ("CASCADE__EVENTS__METAR_LATENCY_MIN", "20"),
        ("CASCADE__FEATURES__STATS_MIN_COUNT", "10"),
        ("CASCADE__TRAINING__LGBM__NUM_LEAVES", "31"),
        ("CASCADE__REGISTRY__CHAMPION_ALIAS", "other"),  # part of prediction_id
        ("CASCADE__PROMOTION__MIN_GAIN", "0.1"),
        ("CASCADE__MONITORING__WINDOW_HOURS", "12"),
        ("CASCADE__REPLAY__WARMUP_HOURS", "12"),
        ("CASCADE__SCORER__SHADOW", "false"),
        ("CASCADE__DASHBOARD__RANKING_ALPHA", "0.5"),
    ],
)
def test_config_hash_follows_what_can_change_results(
    name: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = config_hash()
    monkeypatch.setenv(name, value)
    assert config_hash() != before


# --- Immutability and paths -----------------------------------------------------------------------


def test_settings_are_frozen() -> None:
    settings = load_settings()
    with pytest.raises(ValidationError):
        settings.project = settings.project  # type: ignore[misc]
    with pytest.raises(ValidationError):
        settings.kafka.bootstrap_servers = "other"  # type: ignore[misc]


def test_mapping_fields_cannot_be_changed() -> None:
    settings = get_settings()
    samples = settings.training.horizon_sampling
    topics = settings.kafka.topics
    with pytest.raises(TypeError):
        samples["120"] = 0.0  # type: ignore[index]
    with pytest.raises(TypeError):
        del samples["120"]  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        topics["evil"] = topics["dlq.v1"]  # type: ignore[index]
    for mutator in ("update", "pop", "popitem", "clear", "setdefault"):
        assert not hasattr(samples, mutator)
        assert not hasattr(topics, mutator)


def test_a_consumer_cannot_change_the_config_hash_input() -> None:
    settings = get_settings()
    before = settings.hashable_dump()
    with pytest.raises(TypeError):
        settings.training.horizon_sampling["120"] = 0.0  # type: ignore[index]
    # A dump is a copy, so editing one must not reach the cached settings either.
    before_copy = copy.deepcopy(before)
    before["training"]["horizon_sampling"]["120"] = 0.0
    before["kafka"]["topics"].clear()
    assert get_settings() is settings
    assert settings.hashable_dump() == before_copy


def test_nothing_mutable_is_reachable_from_the_settings() -> None:
    def check(node: Any, path: str) -> None:
        assert not isinstance(node, dict | list | set), f"{path} is a mutable {type(node).__name__}"
        if isinstance(node, BaseModel):
            for name in type(node).model_fields:
                check(getattr(node, name), f"{path}.{name}")
        elif isinstance(node, Mapping):
            for key, value in node.items():
                check(value, f"{path}[{key!r}]")
        elif isinstance(node, tuple):
            for index, value in enumerate(node):
                check(value, f"{path}[{index}]")

    check(load_settings(), "settings")


def test_mapping_fields_read_and_compare_like_a_dict() -> None:
    settings = load_settings()
    samples = settings.training.horizon_sampling
    assert samples == {"120": 1.0, "default": 0.35}
    assert samples["120"] == 1.0
    assert samples.get("missing", -1.0) == -1.0
    assert list(samples) == ["120", "default"]
    assert dict(samples.items()) == {"120": 1.0, "default": 0.35}
    assert "120" in samples
    assert len(samples) == 2
    assert "'120': 1.0" in repr(settings.training)


def test_dumps_give_plain_json_ready_dicts() -> None:
    settings = load_settings()
    for dump in (settings.model_dump(), settings.model_dump(mode="json")):
        assert type(dump["training"]["horizon_sampling"]) is dict
        assert type(dump["kafka"]["topics"]) is dict
        assert type(dump["kafka"]["topics"]["dlq.v1"]) is dict
    assert json.loads(settings.model_dump_json())["kafka"]["topics"]["predictions.v1"][
        "partitions"
    ] == (settings.kafka.topics["predictions.v1"].partitions)
    # The planned config hash runs json.dumps on this, so it must hold only JSON types.
    assert json.dumps(settings.hashable_dump(), sort_keys=True)


def test_dumping_emits_no_serializer_warnings(recwarn: pytest.WarningsRecorder) -> None:
    settings = load_settings()
    settings.model_dump()
    settings.model_dump(mode="json")
    settings.model_dump_json()
    settings.hashable_dump()
    assert [str(warning.message) for warning in recwarn] == []


def test_settings_survive_pickle_and_deepcopy() -> None:
    # Worker processes receive settings by pickling; read-only fields must not break that.
    settings = load_settings()
    for clone in (
        pickle.loads(pickle.dumps(settings)),
        copy.deepcopy(settings),
        settings.model_copy(deep=True),
    ):
        assert clone.hashable_dump() == settings.hashable_dump()
        assert clone.kafka.topics["dlq.v1"] == settings.kafka.topics["dlq.v1"]
        with pytest.raises(TypeError):
            clone.training.horizon_sampling["120"] = 0.0


def test_mapping_fields_still_take_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASCADE__TRAINING__HORIZON_SAMPLING", '{"120": 0.5}')
    monkeypatch.setenv(
        "CASCADE__KAFKA__TOPICS", '{"x.v1": {"partitions": 2, "retention_hours": 3}}'
    )
    settings = load_settings()
    assert settings.training.horizon_sampling == {"120": 0.5, "default": 0.35}
    assert settings.kafka.topics["x.v1"].partitions == 2
    assert settings.kafka.topics["dlq.v1"].partitions == 1
    monkeypatch.delenv("CASCADE__TRAINING__HORIZON_SAMPLING")
    monkeypatch.setenv("CASCADE__TRAINING__HORIZON_SAMPLING__DEFAULT", "0.9")
    assert load_settings().training.horizon_sampling == {"120": 1.0, "default": 0.9}
    overridden = load_settings(training={"horizon_sampling": {"60": 0.1}})
    assert overridden.training.horizon_sampling["60"] == 0.1


def test_mapping_values_are_still_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASCADE__TRAINING__HORIZON_SAMPLING", '{"120": "not-a-number"}')
    with pytest.raises(ValidationError):
        load_settings()
    monkeypatch.delenv("CASCADE__TRAINING__HORIZON_SAMPLING")
    monkeypatch.setenv("CASCADE__KAFKA__TOPICS", '{"x.v1": {"partition": 2}}')
    with pytest.raises(ValidationError):
        load_settings()


def test_default_paths_are_absolute_and_anchored_at_the_repo() -> None:
    settings = load_settings()
    assert settings.project_root == REPO_ROOT
    assert settings.data_path == REPO_ROOT / "data"
    assert settings.reports_path == REPO_ROOT / "reports"
    assert settings.http_cache_path == REPO_ROOT / "data" / "cache" / "http"


def test_paths_do_not_depend_on_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CASCADE_CONFIG_FILE", str(DEFAULT_YAML))
    monkeypatch.chdir(tmp_path)
    assert load_settings().data_path == REPO_ROOT / "data"


def test_absolute_data_dir_override_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASCADE__PROJECT__DATA_DIR", "/mnt/cascade-data")
    assert load_settings().data_path == Path("/mnt/cascade-data")


def test_config_outside_a_configs_directory_anchors_at_its_own_directory(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    path.write_text(DEFAULT_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    assert load_settings(config_file=path).data_path == tmp_path.resolve() / "data"


# --- Finding the files ----------------------------------------------------------------------------


def make_project(root: Path, bootstrap: str) -> None:
    """Create a project directory whose config is recognizable by its Kafka address."""
    config = default_block()
    config["kafka"]["bootstrap_servers"] = bootstrap
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "default.yaml").write_text(yaml.safe_dump(config))


def test_config_file_variable_wins_over_the_upward_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_project(tmp_path / "near", "near:1")
    make_project(tmp_path / "chosen", "chosen:1")
    monkeypatch.chdir(tmp_path / "near")
    monkeypatch.setenv("CASCADE_CONFIG_FILE", str(tmp_path / "chosen" / "configs" / "default.yaml"))
    assert load_settings().kafka.bootstrap_servers == "chosen:1"


def test_upward_search_finds_the_nearest_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_project(tmp_path, "nearest:1")
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    monkeypatch.chdir(deep)
    settings = load_settings()
    assert settings.kafka.bootstrap_servers == "nearest:1"
    assert settings.project_root == tmp_path.resolve()


def test_falls_back_to_the_source_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert load_settings().project_root == REPO_ROOT


@pytest.mark.parametrize("variable", ["CASCADE_CONFIG_FILE", "CASCADE_ENV_FILE"])
def test_a_missing_file_named_by_a_variable_raises(
    variable: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(variable, str(tmp_path / "absent"))
    with pytest.raises(FileNotFoundError, match=variable):
        load_settings()


@pytest.mark.parametrize("variable", ["CASCADE_CONFIG_FILE", "CASCADE_ENV_FILE"])
def test_a_directory_named_by_a_variable_raises(
    variable: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # For the env file this used to load nothing and raise nothing, so a typo looked like a config
    # with no credentials, on default ports.
    monkeypatch.setenv(variable, str(tmp_path))
    with pytest.raises(IsADirectoryError, match=variable):
        load_settings()


def test_explicit_directories_raise(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError, match="config_file"):
        load_settings(config_file=tmp_path)
    with pytest.raises(IsADirectoryError, match="env_file"):
        load_settings(env_file=tmp_path)


def test_missing_explicit_files_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="config_file"):
        load_settings(config_file=tmp_path / "absent.yaml")
    with pytest.raises(FileNotFoundError, match="env_file"):
        load_settings(env_file=tmp_path / "absent.env")


def test_default_dotenv_is_the_one_in_the_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_project(tmp_path, "yaml:1")
    write_env(tmp_path / ".env", CASCADE__KAFKA__BOOTSTRAP_SERVERS="dotenv:1")
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path / "sub")
    monkeypatch.delenv("CASCADE_ENV_FILE")
    assert load_settings().kafka.bootstrap_servers == "dotenv:1"


def test_env_file_variable_replaces_the_default_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_project(tmp_path, "yaml:1")
    write_env(tmp_path / ".env", CASCADE__KAFKA__BOOTSTRAP_SERVERS="default-dotenv:1")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CASCADE_ENV_FILE", os.devnull)
    assert load_settings().kafka.bootstrap_servers == "yaml:1"


def test_direct_settings_call_uses_the_same_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_project(tmp_path, "yaml:1")
    monkeypatch.chdir(tmp_path)
    settings = Settings(kafka={"bootstrap_servers": "kwarg:1"})
    assert settings.kafka.bootstrap_servers == "kwarg:1"
    assert settings.project_root == tmp_path.resolve()


# --- Caching and test isolation -------------------------------------------------------------------


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


def test_conftest_hides_the_developer_environment() -> None:
    assert os.environ["CASCADE_ENV_FILE"] == os.devnull
    leaked = [
        name
        for name in os.environ
        if name.startswith(("CASCADE__", "POSTGRES_", "AWS_", "MLFLOW_"))
    ]
    assert leaked == []
    assert load_settings().postgres.password is None
