"""Loads models through MLflow registry aliases and swaps them atomically (ADR-011).

The service never names a model version: it asks the registry which version an alias points to,
so a promotion or a rollback reaches serving without a rebuild. A version is loaded by its number,
not by the alias, so the record of what was loaded cannot change under a concurrent promotion.

``refresh`` loads a changed alias in full before it swaps the reference under a lock, so a request
sees either the old model or the new one, never a half-loaded one. A failed load keeps the old model
and is counted (chapter 06 section 4). An alias that does not exist, which is the normal state of
``challenger`` between retrainings, is not a failure: its model is unloaded, so shadow scoring
stops when the challenger is promoted or withdrawn.

``start_polling`` calls ``refresh`` every ``serving.alias_poll_s`` seconds on a daemon thread: the
hot reload of chapter 06 §4.

``on_change`` hears every swap and drop as ``(alias, version or None)``, which is how the service
keeps its ``cascade_model_version`` gauge equal to what is really in memory (chapter 07 §3).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from cascade.common.config import Settings
from cascade.common.logs import get_logger
from cascade.common.timeutils import utc_now

log = get_logger(__name__)


class ModelNotLoadedError(RuntimeError):
    """No model is loaded for the alias that was asked for."""


@dataclass(frozen=True)
class LoadedModel:
    """One model version in memory, with what identifies it."""

    name: str
    alias: str
    version: str
    run_id: str | None
    schema: dict[str, Any]
    model: Any
    loaded_at: datetime

    @property
    def feature_schema_version(self) -> str:
        """The schema version the model was trained on."""
        return str(self.schema["version"])

    @property
    def schema_hash(self) -> str:
        """The schema hash, category lists included."""
        return str(self.schema["schema_hash"])


# ``resolve`` returns (version, run id), or ``None`` when the alias does not exist.
ResolveVersion = Callable[[str], tuple[str, str | None] | None]
LoadVersion = Callable[[str, str], LoadedModel]


def _missing_alias(error: Exception) -> bool:
    """Whether MLflow said the alias does not exist (3.18: INVALID_PARAMETER_VALUE, "not found")."""
    text = str(error)
    return "alias" in text and "not found" in text


class ModelManager:
    """Holds the loaded model per alias; ``resolve`` and ``load`` are injectable for tests."""

    def __init__(
        self,
        name: str,
        aliases: Sequence[str],
        resolve: ResolveVersion,
        load: LoadVersion,
        on_failure: Callable[[str], None] | None = None,
        on_change: Callable[[str, str | None], None] | None = None,
    ) -> None:
        self.name = name
        self.aliases = tuple(aliases)
        self._resolve = resolve
        self._load = load
        self._on_failure = on_failure
        self._on_change = on_change
        self._models: dict[str, LoadedModel] = {}
        self._lock = threading.Lock()
        self._refreshing = threading.Lock()
        self._stop = threading.Event()
        self.load_failures = 0

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        on_failure: Callable[[str], None] | None = None,
        on_change: Callable[[str, str | None], None] | None = None,
    ) -> ModelManager:
        """Build a manager that reads the MLflow registry named in the config.

        The challenger is followed only when ``scorer.shadow`` is on, since nothing else uses it.
        """
        import mlflow
        from mlflow.tracking import MlflowClient

        registry = settings.registry
        client = MlflowClient(tracking_uri=settings.mlflow.tracking_uri)
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)

        def resolve(alias: str) -> tuple[str, str | None] | None:
            try:
                version = client.get_model_version_by_alias(registry.model_name, alias)
            except Exception as error:
                if _missing_alias(error):
                    return None
                raise
            return str(version.version), version.run_id

        def load(alias: str, version: str) -> LoadedModel:
            model = mlflow.pyfunc.load_model(f"models:/{registry.model_name}/{version}")
            schema = model.unwrap_python_model().parts.schema
            run_id = client.get_model_version(registry.model_name, version).run_id
            return LoadedModel(
                registry.model_name, alias, version, run_id, schema, model, utc_now()
            )

        aliases = [registry.champion_alias]
        if settings.scorer.shadow:
            aliases.append(registry.challenger_alias)
        return cls(registry.model_name, aliases, resolve, load, on_failure, on_change)

    def get(self, alias: str) -> LoadedModel:
        """Return the model loaded for an alias."""
        model = self.find(alias)
        if model is None:
            raise ModelNotLoadedError(f"no model loaded for alias {alias!r}")
        return model

    def find(self, alias: str) -> LoadedModel | None:
        """Return the model loaded for an alias, or ``None``."""
        with self._lock:
            return self._models.get(alias)

    def loaded(self) -> list[LoadedModel]:
        """Return every loaded model, in alias order."""
        with self._lock:
            return [self._models[alias] for alias in self.aliases if alias in self._models]

    def refresh(self) -> bool:
        """Load any alias whose version changed; return whether anything was swapped or dropped.

        Each alias is handled on its own, so one failing load cannot stop another alias from
        updating. A failure is logged and counted and leaves the previous model in place. Two
        refreshes never run at once (the poller and a startup call), so a version loads once.
        """
        changed = False
        with self._refreshing:
            for alias in self.aliases:
                try:
                    target = self._resolve(alias)
                    current = self.find(alias)
                    if target is None:
                        if current is not None:
                            with self._lock:
                                del self._models[alias]
                            changed = True
                            log.info("serving.model_unloaded", alias=alias, version=current.version)
                            self._changed(alias, None)
                        continue
                    version, _ = target
                    if current is not None and current.version == version:
                        continue
                    model = self._load(alias, version)
                except Exception as error:
                    self.load_failures += 1
                    if self._on_failure is not None:
                        self._on_failure(alias)
                    log.error("serving.model_load_failed", alias=alias, error=str(error)[:500])
                    continue
                with self._lock:
                    self._models[alias] = model
                changed = True
                log.info("serving.model_loaded", alias=alias, version=version)
                self._changed(alias, version)
        return changed

    def _changed(self, alias: str, version: str | None) -> None:
        """Tell ``on_change``; a failing listener is logged, never allowed to stop a refresh."""
        if self._on_change is None:
            return
        try:
            self._on_change(alias, version)
        except Exception as error:
            log.error("serving.on_change_failed", alias=alias, error=str(error)[:500])

    def start_polling(self, interval_s: float) -> threading.Thread:
        """Refresh every ``interval_s`` seconds on a daemon thread until ``stop_polling``."""

        def loop() -> None:
            while not self._stop.wait(interval_s):
                self.refresh()

        thread = threading.Thread(target=loop, name="alias-poller", daemon=True)
        thread.start()
        return thread

    def stop_polling(self) -> None:
        """Ask the polling thread to end after its current wait."""
        self._stop.set()
