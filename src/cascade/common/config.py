"""Typed, frozen configuration: one object every pipeline, service and test reads.

Why this exists: ``configs/default.yaml`` holds every tunable (golden rule "no magic numbers"), and
each deployment changes only what differs between a laptop and a container. The rules below keep
that safe:

* **Precedence** (highest first): keyword arguments, ``CASCADE__SECTION__KEY`` in the process
  environment, ``CASCADE__SECTION__KEY`` in ``.env``, standard tool variables, YAML. Tool variables
  (``POSTGRES_USER``, ``AWS_ACCESS_KEY_ID``, ...) are what compose already shares with its
  containers, so reading them here means no value has to be repeated in ``.env``.
* **Typos fail loudly.** Every section forbids unknown keys and unknown ``CASCADE__`` sections
  raise, because a misspelled override that silently falls back to a default looks exactly like a
  working system while running on the wrong value. ``training.horizon_sampling`` has data as keys,
  so its keys are checked by shape: minutes or ``default``. Two things are not caught. An empty
  value counts as unset, because compose often passes ``${VAR:-}``, so a misspelled name holding one
  is skipped; it was overriding nothing anyway. And a complete new entry in ``kafka.topics`` is a
  new topic, not a typo.
* **Secrets stay out of output.** They are ``SecretStr``, default ``None``, and excluded from
  ``repr`` and from dumps, so a logged or hashed config can never carry them. Validation errors hide
  their input for the same reason: otherwise a misspelled ``CASCADE__POSTGRES__PASSWORD`` would
  print the password inside the error that reports the typo.
* **Immutable.** Models are frozen, sequences are tuples and mappings are read-only, so one consumer
  cannot change the cached instance behind the back of another, or change the input of the config
  hash (golden rule 5).

Loading never changes ``os.environ``: the config file and ``.env`` are read as data, so importing
this module has no effect on child processes or other libraries.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    SerializerFunctionWrapHandler,
    StringConstraints,
    WrapSerializer,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

_ENV_PREFIX = "CASCADE__"
_ENV_DELIMITER = "__"
_CONFIG_FILE_VARIABLE = "CASCADE_CONFIG_FILE"
_ENV_FILE_VARIABLE = "CASCADE_ENV_FILE"
_DEFAULT_CONFIG_RELATIVE = Path("configs") / "default.yaml"
_HORIZON_SAMPLING_KEY = re.compile(r"[0-9]+|default")

# Standard variables that compose and the client tools already share, mapped to (section, key).
_TOOL_VARIABLES: dict[str, tuple[str, str]] = {
    "POSTGRES_USER": ("postgres", "user"),
    "POSTGRES_PASSWORD": ("postgres", "password"),
    "POSTGRES_READONLY_USER": ("postgres", "readonly_user"),
    "POSTGRES_READONLY_PASSWORD": ("postgres", "readonly_password"),
    "AWS_ACCESS_KEY_ID": ("s3", "access_key_id"),
    "AWS_SECRET_ACCESS_KEY": ("s3", "secret_access_key"),
    "MLFLOW_TRACKING_URI": ("mlflow", "tracking_uri"),
    "AIRFLOW_ADMIN_USER": ("airflow", "username"),
    "AIRFLOW_ADMIN_PASSWORD": ("airflow", "password"),
    "MLFLOW_S3_ENDPOINT_URL": ("s3", "endpoint_url"),
}

_K = TypeVar("_K")
_V = TypeVar("_V")


class _FrozenDict(Mapping[_K, _V]):
    """A dict that cannot be changed, because ``frozen=True`` only protects a model's attributes.

    Without this, ``settings.kafka.topics["x"] = ...`` would edit the cached instance for the whole
    process. ``types.MappingProxyType`` would be shorter, but it cannot be pickled or deep-copied,
    which would stop ``Settings`` from reaching a worker process.
    """

    def __init__(self, items: Mapping[_K, _V]) -> None:
        self._items = dict(items)

    def __getitem__(self, key: _K) -> _V:
        return self._items[key]

    def __iter__(self) -> Iterator[_K]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return repr(self._items)


def _serialize_as_dict(value: Mapping[Any, Any], serialize: SerializerFunctionWrapHandler) -> Any:
    """Give pydantic's dict serializer a real dict, so dumps stay plain and JSON-ready."""
    return serialize(dict(value))


ReadOnlyMapping = Annotated[
    Mapping[_K, _V], AfterValidator(_FrozenDict), WrapSerializer(_serialize_as_dict)
]

YearMonth = Annotated[str, StringConstraints(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]


def _secret_field() -> Any:
    """Declare a credential: ``None`` unless the environment supplies it, and never dumped."""
    return Field(default=None, repr=False, exclude=True)


class _Section(BaseModel):
    """Base for every config section: unknown keys are errors and values cannot change."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class ProjectSettings(_Section):
    """Project identity, the global seed, data locations and log verbosity."""

    name: str
    seed: int
    data_dir: Path
    reports_dir: Path
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    log_max_depth: int = Field(gt=0)


class ScopeSettings(_Section):
    """What data the project covers: carriers, hubs and the month range."""

    carriers: tuple[str, ...]
    hubs: tuple[str, ...]
    data_start: YearMonth
    data_end: YearMonth
    stats_start: YearMonth
    sample_month: YearMonth
    exclude_airports: tuple[str, ...]


class SplitsSettings(_Section):
    """Time-based splits by scheduled departure date; a replay end of ``None`` means latest."""

    train: tuple[date, date]
    valid: tuple[date, date]
    test: tuple[date, date]
    replay: tuple[date, date | None]


class ReferenceSettings(_Section):
    """Rules for the airport reference and the weather-station mapping (chapter 02 section 4)."""

    territory_networks: tuple[str, ...]
    station_max_km: float = Field(gt=0)
    min_flight_coverage: float = Field(ge=0, le=1)


class ValidationSettings(_Section):
    """Data-quality thresholds shared by the normalizers and the validation suites."""

    time_consistency_tolerance_min: float = Field(ge=0)
    min_time_consistency: float = Field(ge=0, le=1)
    sched_block_min_range: tuple[float, float]
    min_act_out_share: float = Field(ge=0, le=1)
    min_tail_share: float = Field(ge=0, le=1)
    row_count_tolerance: float = Field(ge=0)
    row_count_trailing_months: int = Field(gt=0)
    metar_min_reports_per_station_month: int = Field(ge=0)
    metar_max_vis_missing_share: float = Field(ge=0, le=1)
    metar_wind_kt_max: float = Field(gt=0)
    metar_ceiling_ft_max: float = Field(gt=0)


class PredictionSettings(_Section):
    """The label threshold and when flights get scored."""

    delay_threshold_min: int
    horizons_min: tuple[int, ...]
    primary_horizon_min: int
    scoring_window_min: int
    cascade_lookahead_hours: int
    metar_retrigger: Literal["none", "fltcat_change"]


class EventsSettings(_Section):
    """When each kind of information counts as available (golden rule 1)."""

    schedule_lead_hours: int
    metar_latency_min: int
    taf_latency_min: int
    clock_tick_min: int
    cancel_known_at: str
    divert_known_at: str


class RotationSettings(_Section):
    """Rules for chaining legs of one aircraft and for its minimum turn time."""

    max_turn_hours: int
    chain_lookback_hours: int
    min_turn_default_min: int
    min_turn_bounds_min: tuple[int, int]
    min_turn_quantile: float


class FeaturesSettings(_Section):
    """Feature engine windows, caps and statistics smoothing."""

    schema_version: str
    weather_lookback_hours: int
    metar_max_age_min: int
    overdue_lookback_min: int
    stats_lookback_months: int
    stats_min_count: int
    stats_prior_weight: float
    ceiling_cap_ft: int
    visibility_cap_sm: float
    holiday_window_days: int
    backfill_workers: int = Field(gt=0)


class LgbmSettings(_Section):
    """LightGBM training parameters."""

    objective: str
    learning_rate: float
    num_leaves: int
    min_data_in_leaf: int
    feature_fraction: float
    bagging_fraction: float
    bagging_freq: int
    lambda_l2: float
    n_estimators: int
    early_stopping_rounds: int


class TuningSettings(_Section):
    """Limits of the Optuna search."""

    enabled: bool
    n_trials: int
    timeout_min: int


class TrainingSettings(_Section):
    """Training data sampling, model parameters and calibration."""

    horizon_sampling: ReadOnlyMapping[str, float]
    max_rows: int
    float_dtype: Literal["float32", "float64"]
    categorical: tuple[str, ...]
    monotone_increasing: tuple[str, ...]
    lgbm: LgbmSettings
    calibration: str
    quantiles: tuple[float, ...]
    delay_clip_min: int
    tuning: TuningSettings
    retrain_window_months: int
    retrain_valid_months: int = Field(gt=0)
    dataset_dir: str
    skeleton_train_days: int = Field(gt=0, lt=31)
    baseline_max_rows: int = Field(gt=0)

    @field_validator("horizon_sampling")
    @classmethod
    def _horizon_sampling_keys_are_horizons(
        cls, samples: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Refuse a key that is neither minutes nor ``default``; only the key names are reported.

        The keys are free-form data, so ``extra="forbid"`` cannot see them. Without this check
        ``CASCADE__TRAINING__HORIZON_SAMPLING__DEFUALT=0.9`` would load, leave the real default in
        force and sample training rows at a rate nobody asked for.
        """
        unknown = sorted(key for key in samples if not _HORIZON_SAMPLING_KEY.fullmatch(key))
        if unknown:
            raise ValueError(f"keys must be minutes or 'default', got {unknown}")
        return samples


class RegistrySettings(_Section):
    """MLflow registered model name and aliases."""

    model_name: str
    champion_alias: str
    challenger_alias: str
    previous_alias: str


class PromotionSettings(_Section):
    """The explicit gate a challenger must pass before it becomes champion."""

    primary_metric: str
    min_gain: float
    max_slice_regression: float
    max_ece: float
    min_shadow_labels: int
    min_slice_rows: int = Field(ge=0)
    initial_min_gain_vs_baseline: float


class AlertSettings(_Section):
    """Thresholds that turn monitoring metrics into alerts."""

    drift_share_warn: float
    pr_auc_drop: float
    consecutive_windows: int
    stale_metar_share: float
    base_rate_shift_abs: float


class MonitoringSettings(_Section):
    """Monitoring windows, drift inputs and alert thresholds."""

    window_hours: int = Field(gt=0, le=24)
    report_window_hours: int = Field(gt=0, le=24)
    window_offset_hours: int = Field(ge=0, lt=24)
    label_completeness: float
    reference_rows: int
    current_sample_rows: int = Field(gt=0)
    drift_features: tuple[str, ...]
    drift_threshold_quantile: float = Field(gt=0, lt=1)
    calibration_min_rows: int = Field(gt=0)
    psi_bins: int = Field(gt=1)
    run_interval_s: float = Field(gt=0)
    active_grace_hours: float = Field(ge=0)
    service_port: int
    alerts: AlertSettings

    @field_validator("window_hours", "report_window_hours")
    @classmethod
    def _divides_a_day(cls, value: int) -> int:
        if 24 % value:
            raise ValueError(f"window lengths must divide 24 hours, got {value}")
        return value

    @model_validator(mode="after")
    def _report_windows_are_unions_of_windows(self) -> MonitoringSettings:
        # A daily window is then exactly four 6-hour windows, so the boards line them up.
        if self.report_window_hours % self.window_hours:
            raise ValueError("report_window_hours must be a multiple of window_hours")
        return self


class ReplaySettings(_Section):
    """Replay producer defaults."""

    topic: str
    default_speed: int
    warmup_hours: int


class TopicSettings(_Section):
    """Size and retention of one Kafka topic."""

    partitions: int
    retention_hours: int


class KafkaSettings(_Section):
    """Kafka connection and topics; names such as ``replay.events.v1`` are dict keys."""

    bootstrap_servers: str
    replication_factor: int
    admin_timeout_s: int
    topics: ReadOnlyMapping[str, TopicSettings]


class ScorerSettings(_Section):
    """Scorer worker: where BentoML is and how requests get batched."""

    bento_url: str
    max_batch: int
    max_wait_ms: int
    shadow: bool
    max_retries: int
    retry_backoff_s: float = Field(ge=0)
    request_timeout_s: float = Field(gt=0)
    pause_after_failed_batches: int = Field(gt=0)
    max_buffered_batches: int = Field(gt=0)
    pause_probe_s: float = Field(gt=0)


class ServingSettings(_Section):
    """How the BentoML service follows the registry."""

    alias_poll_s: float = Field(gt=0)


class StreamSettings(_Section):
    """Polling, commit and health timings of the stream workers."""

    processor_metrics_port: int
    scorer_metrics_port: int
    poll_timeout_s: float = Field(gt=0)
    commit_every_messages: int = Field(gt=0)
    run_poll_s: float = Field(gt=0)
    heartbeat_max_age_s: float = Field(gt=0)
    replay_status_poll_s: float = Field(gt=0)
    processor_ready_timeout_s: float = Field(gt=0)


class DashboardSettings(_Section):
    """OCC dashboard refresh and ranking weights."""

    refresh_seconds: int
    ranking_alpha: float
    ranking_beta: float
    alert_budget_share: float
    explain_max_rows: int = Field(ge=0)
    network_window_hours: int = Field(gt=0)
    processor_url: str
    scorer_url: str
    links: ReadOnlyMapping[str, str]


class HttpSettings(_Section):
    """Etiquette for public APIs (02 section 2): identification, retries and pacing."""

    user_agent: str
    timeout_s: float
    max_retries: int = Field(ge=0)
    backoff_base_s: float = Field(ge=0)
    retry_after_max_s: float = Field(ge=0)
    cache_dir: Path
    iem_sleep_s: float
    awc_min_interval_s: float
    nas_poll_s: int


class LiveSettings(_Section):
    """Live polling intervals (P1)."""

    metar_poll_s: int
    taf_poll_s: int
    stations: Literal["hubs", "network"]


class PostgresSettings(_Section):
    """Postgres connection; ``user`` and both passwords come from the environment."""

    host: str
    port: int
    database: str
    user: str = "cascade"
    readonly_user: str
    connect_timeout_s: int
    password: SecretStr | None = _secret_field()
    readonly_password: SecretStr | None = _secret_field()


class RedisSettings(_Section):
    """Redis connection (Feast online store)."""

    host: str
    port: int
    db: int


class FeastSettings(_Section):
    """Feast projects, Redis databases and the airport-state push interval (chapter 04 section 11).

    Feast serves the dashboard and the what-if API; models only see the vector inside a scoring
    request (ADR-003), so these keys cannot change a model and stay out of the config hash.
    """

    repo_dir: Path
    projects: ReadOnlyMapping[Literal["sim", "live"], str]
    redis_dbs: ReadOnlyMapping[Literal["sim", "live"], int]
    push_interval_min: int = Field(gt=0)
    airport_state_ttl_hours: int = Field(gt=0)
    stats_ttl_days: int = Field(gt=0)


class AirflowSettings(_Section):
    """Airflow's REST API, used by the monitor to start a retraining DAG run."""

    base_url: str
    retrain_dag_id: str
    timeout_s: float = Field(gt=0)
    username: str | None = None
    password: SecretStr | None = _secret_field()


class MlflowSettings(_Section):
    """MLflow tracking server."""

    tracking_uri: str
    healthcheck_experiment: str


class S3BucketSettings(_Section):
    """Bucket names on the S3 endpoint."""

    mlflow_artifacts: str
    dvc: str
    reports: str


class S3Settings(_Section):
    """S3 endpoint (MinIO locally); credentials come from the environment."""

    endpoint_url: str
    region: str
    buckets: S3BucketSettings
    access_key_id: SecretStr | None = _secret_field()
    secret_access_key: SecretStr | None = _secret_field()


class HealthSettings(_Section):
    """Time limits of ``cascade check core``: a dead service must fail in seconds, not minutes."""

    client_timeout_s: int = Field(gt=0)
    check_timeout_s: int = Field(gt=0)
    redis_probe_ttl_s: int = Field(gt=0)


@dataclass(frozen=True)
class _SourcePaths:
    """The files one settings load reads, and the root that relative data paths anchor to."""

    config_file: Path
    env_file: Path | None
    project_root: Path


# pydantic-settings builds its sources in a classmethod that sees no instance, so ``load_settings``
# hands its explicit paths over through this variable. A ContextVar keeps concurrent loads apart.
_requested_paths: ContextVar[_SourcePaths | None] = ContextVar(
    "cascade_settings_paths", default=None
)


def _existing_file(path: Path, origin: str) -> Path:
    """Return ``path`` as absolute, or raise: a mistyped explicit path must not be ignored.

    A directory is refused because the dotenv reader skips one without a word, which would look like
    a config with no credentials. The test is not ``is_file``, because the null device has to stay
    valid: that is how tests turn ``.env`` off.
    """
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{origin} points to a missing file: {resolved}")
    if resolved.is_dir():
        raise IsADirectoryError(f"{origin} points to a directory, not a file: {resolved}")
    return resolved


def _discover_config_file() -> Path:
    """Find the YAML: ``CASCADE_CONFIG_FILE``, then upward from cwd, then the source tree.

    The upward search lets commands run from any repo subdirectory. The source tree fallback covers
    an editable install run from outside the repo. A wheel in site-packages has neither, so images
    set ``CASCADE_CONFIG_FILE``.
    """
    explicit = os.environ.get(_CONFIG_FILE_VARIABLE)
    if explicit:
        return _existing_file(Path(explicit), _CONFIG_FILE_VARIABLE)
    cwd = Path.cwd()
    for directory in (cwd, *cwd.parents):
        candidate = directory / _DEFAULT_CONFIG_RELATIVE
        if candidate.is_file():
            return candidate.resolve()
    fallback = Path(__file__).resolve().parents[3] / _DEFAULT_CONFIG_RELATIVE
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"No {_DEFAULT_CONFIG_RELATIVE} above {cwd} or in the source tree; "
        f"set {_CONFIG_FILE_VARIABLE}."
    )


def _project_root(config_file: Path) -> Path:
    """Anchor relative data paths: the parent of ``configs/``, else the YAML's own directory."""
    parent = config_file.parent
    return parent.parent if parent.name == _DEFAULT_CONFIG_RELATIVE.parent.name else parent


def _resolve_paths(config_file: Path | None, env_file: Path | None) -> _SourcePaths:
    """Decide which files one load reads; explicit arguments win over discovery."""
    config = (
        _existing_file(Path(config_file), "config_file")
        if config_file is not None
        else _discover_config_file()
    )
    root = _project_root(config)
    explicit_env = os.environ.get(_ENV_FILE_VARIABLE)
    dotenv: Path | None
    if env_file is not None:
        dotenv = _existing_file(Path(env_file), "env_file")
    elif explicit_env:
        dotenv = _existing_file(Path(explicit_env), _ENV_FILE_VARIABLE)
    else:
        # A missing default .env is normal: containers get their variables from compose.
        candidate = root / ".env"
        dotenv = candidate if candidate.is_file() else None
    return _SourcePaths(config_file=config, env_file=dotenv, project_root=root)


def _active_paths() -> _SourcePaths:
    """Return the paths ``load_settings`` asked for; a direct ``Settings()`` discovers them."""
    return _requested_paths.get() or _resolve_paths(None, None)


def _reject_unknown_sections(settings_cls: type[BaseSettings], source: EnvSettingsSource) -> None:
    """Raise on ``CASCADE__<unknown section>__...``.

    Section models catch a misspelled key, but pydantic-settings only looks up the fields it knows,
    so a misspelled section name would otherwise be skipped without any error. Only the variable
    name is reported, never its value.
    """
    prefix = _ENV_PREFIX.lower()
    for name in source.env_vars:
        if not name.startswith(prefix):
            continue
        section = name[len(prefix) :].split(_ENV_DELIMITER.lower(), 1)[0]
        if section not in settings_cls.model_fields:
            raise ValueError(f"{name.upper()}: {section!r} is not a config section")


class _ToolVariablesSource(PydanticBaseSettingsSource):
    """Read standard tool variables into their sections, the process environment before ``.env``.

    It reuses the two environment sources' parsed variables, so an empty value means unset here
    just as it does for ``CASCADE__`` names. Compose often passes ``${VAR:-}`` as an empty string,
    which must not blank out a value set elsewhere.
    """

    def __init__(
        self,
        settings_cls: type[BaseSettings],
        process_env: EnvSettingsSource,
        dotenv: DotEnvSettingsSource,
    ) -> None:
        super().__init__(settings_cls)
        self._process_env = process_env
        self._dotenv = dotenv

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        """Satisfy the abstract interface; values come from ``__call__`` because they are nested."""
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        """Return the tool variables that are set, as ``{section: {key: value}}``."""
        values: dict[str, Any] = {}
        for variable, (section, key) in _TOOL_VARIABLES.items():
            name = variable.lower()
            value = self._process_env.env_vars.get(name) or self._dotenv.env_vars.get(name)
            if value:
                values.setdefault(section, {})[key] = value
        return values


class Settings(BaseSettings):
    """All Cascade configuration, one typed section per top-level YAML key."""

    # dotenv_filtering: .env also holds variables for compose, MinIO and Airflow, and with
    # extra="forbid" pydantic-settings would otherwise report each of them as an unknown field.
    model_config = SettingsConfigDict(
        env_prefix=_ENV_PREFIX,
        env_nested_delimiter=_ENV_DELIMITER,
        env_ignore_empty=True,
        dotenv_filtering="only_existing",
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    project: ProjectSettings
    scope: ScopeSettings
    splits: SplitsSettings
    reference: ReferenceSettings
    validation: ValidationSettings
    prediction: PredictionSettings
    events: EventsSettings
    rotation: RotationSettings
    features: FeaturesSettings
    training: TrainingSettings
    registry: RegistrySettings
    promotion: PromotionSettings
    monitoring: MonitoringSettings
    replay: ReplaySettings
    kafka: KafkaSettings
    scorer: ScorerSettings
    serving: ServingSettings
    stream: StreamSettings
    dashboard: DashboardSettings
    http: HttpSettings
    live: LiveSettings
    postgres: PostgresSettings
    redis: RedisSettings
    feast: FeastSettings
    airflow: AirflowSettings
    mlflow: MlflowSettings
    s3: S3Settings
    health: HealthSettings

    _root: Path = PrivateAttr()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Order the sources; pydantic-settings deep-merges them, so each overrides key by key."""
        paths = _active_paths()
        process_env = EnvSettingsSource(settings_cls)
        dotenv = DotEnvSettingsSource(settings_cls, env_file=paths.env_file)
        _reject_unknown_sections(settings_cls, process_env)
        _reject_unknown_sections(settings_cls, dotenv)
        return (
            init_settings,
            process_env,
            dotenv,
            _ToolVariablesSource(settings_cls, process_env, dotenv),
            YamlConfigSettingsSource(settings_cls, yaml_file=paths.config_file),
        )

    def model_post_init(self, context: Any, /) -> None:
        """Remember the project root, so data paths do not depend on the current directory."""
        self._root = _active_paths().project_root

    @property
    def project_root(self) -> Path:
        """The directory that relative paths in this config are anchored to."""
        return self._root

    @property
    def data_path(self) -> Path:
        """Absolute data directory, the same from any working directory."""
        return (self._root / self.project.data_dir).resolve()

    @property
    def reports_path(self) -> Path:
        """Absolute reports directory, the same from any working directory."""
        return (self._root / self.project.reports_dir).resolve()

    @property
    def http_cache_path(self) -> Path:
        """Absolute HTTP cache directory, the value to pass to ``HttpClient``."""
        return (self._root / self.http.cache_dir).resolve()

    def config_hash(self) -> str:
        """Return the sha256 of ``hashable_dump``, recorded in MLflow runs and ``sim_runs``."""
        text = json.dumps(self.hashable_dump(), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()

    def hashable_dump(self) -> dict[str, Any]:
        """Return the settings that define an experiment, for the config hash in ``sim_runs``.

        A config hash must say "same experiment" (golden rule 5), so it may only cover values that
        can change results. Otherwise a planned edit such as adding the repo URL to ``user_agent``
        would report every later run as a different experiment. Left out are:

        * where things are: hosts, connection sections and paths, which differ between a laptop and
          a container running the identical experiment;
        * how the platform talks to other systems: HTTP etiquette, admin and health time limits,
          replication, live polling and the stream workers' polling and commit timings, none of
          which touches a replayed result;
        * what only a person looks at: the project name, log settings and the dashboard's refresh.

        A key stays in when in doubt, such as the scorer's batching or a topic's retention: a false
        difference can be explained, while a missed one would call two experiments the same. Secrets
        are already excluded from every dump.
        """
        return self.model_dump(
            mode="json",
            exclude={
                "project": {"name", "data_dir", "reports_dir", "log_level", "log_max_depth"},
                "features": {"backfill_workers"},
                "training": {"dataset_dir"},
                "kafka": {"bootstrap_servers", "replication_factor", "admin_timeout_s"},
                "scorer": {
                    "bento_url",
                    "retry_backoff_s",
                    "request_timeout_s",
                    "pause_after_failed_batches",
                    "max_buffered_batches",
                    "pause_probe_s",
                },
                "dashboard": {
                    "refresh_seconds",
                    "explain_max_rows",
                    "processor_url",
                    "scorer_url",
                    "links",
                },
                "http": True,
                "live": True,
                "postgres": True,
                "redis": True,
                "feast": True,
                "mlflow": True,
                "airflow": True,
                "s3": True,
                "health": True,
                "stream": True,
                "serving": True,
                "monitoring": {"run_interval_s", "active_grace_hours", "service_port"},
            },
        )


def load_settings(
    config_file: Path | str | None = None,
    env_file: Path | str | None = None,
    **overrides: Any,
) -> Settings:
    """Build a fresh ``Settings``, optionally from explicit files; meant for tests and tools.

    ``overrides`` are the keyword arguments at the top of the precedence order, for example
    ``kafka={"bootstrap_servers": "broker:9092"}``.
    """
    paths = _resolve_paths(
        Path(config_file) if config_file is not None else None,
        Path(env_file) if env_file is not None else None,
    )
    token = _requested_paths.set(paths)
    try:
        return Settings(**overrides)
    finally:
        _requested_paths.reset(token)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, parsed once because they cannot change after startup."""
    return load_settings()
