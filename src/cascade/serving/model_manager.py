"""Loads models through MLflow registry aliases and swaps them atomically (ADR-011).

The service never names a model version: it asks the registry which version an alias points to,
so a promotion or a rollback reaches serving without a rebuild. A version is loaded by its number,
not by the alias, so the record of what was loaded cannot change under a concurrent promotion.

``refresh`` loads a changed alias in full before it swaps the reference under a lock, so a request
sees either the old model or the new one, never a half-loaded one. A failed load keeps the old model
and is counted (chapter 06 section 4). v0 serves the champion only; the 60-second poll and the
challenger arrive with T4.4.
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


ResolveVersion = Callable[[str], tuple[str, str | None]]
LoadVersion = Callable[[str, str], LoadedModel]


class ModelManager:
    """Holds the loaded model per alias; ``resolve`` and ``load`` are injectable for tests."""

    def __init__(
        self, name: str, aliases: Sequence[str], resolve: ResolveVersion, load: LoadVersion
    ) -> None:
        self.name = name
        self.aliases = tuple(aliases)
        self._resolve = resolve
        self._load = load
        self._models: dict[str, LoadedModel] = {}
        self._lock = threading.Lock()
        self.load_failures = 0

    @classmethod
    def from_settings(cls, settings: Settings) -> ModelManager:
        """Build a manager that reads the MLflow registry named in the config."""
        import mlflow
        from mlflow.tracking import MlflowClient

        registry = settings.registry
        client = MlflowClient(tracking_uri=settings.mlflow.tracking_uri)
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)

        def resolve(alias: str) -> tuple[str, str | None]:
            version = client.get_model_version_by_alias(registry.model_name, alias)
            return str(version.version), version.run_id

        def load(alias: str, version: str) -> LoadedModel:
            model = mlflow.pyfunc.load_model(f"models:/{registry.model_name}/{version}")
            schema = model.unwrap_python_model().parts.schema
            _, run_id = resolve(alias)
            return LoadedModel(
                registry.model_name, alias, version, run_id, schema, model, utc_now()
            )

        return cls(registry.model_name, [registry.champion_alias], resolve, load)

    def get(self, alias: str) -> LoadedModel:
        """Return the model loaded for an alias."""
        with self._lock:
            model = self._models.get(alias)
        if model is None:
            raise ModelNotLoadedError(f"no model loaded for alias {alias!r}")
        return model

    def loaded(self) -> list[LoadedModel]:
        """Return every loaded model, in alias order."""
        with self._lock:
            return [self._models[alias] for alias in self.aliases if alias in self._models]

    def refresh(self) -> bool:
        """Load any alias whose version changed; return whether anything was swapped.

        Each alias is handled on its own, so one failing load cannot stop another alias from
        updating. A failure is logged and counted and leaves the previous model in place.
        """
        swapped = False
        for alias in self.aliases:
            try:
                version, _ = self._resolve(alias)
                current = self._models.get(alias)
                if current is not None and current.version == version:
                    continue
                model = self._load(alias, version)
            except Exception as error:
                self.load_failures += 1
                log.error("serving.model_load_failed", alias=alias, error=str(error))
                continue
            with self._lock:
                self._models[alias] = model
            swapped = True
            log.info("serving.model_loaded", alias=alias, version=version)
        return swapped
