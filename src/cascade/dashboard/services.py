"""What the dashboard asks the running services: BentoML and the workers' health (09 §1).

BentoML answers four questions for the OCC: the latest Feast state of airports (``/airport_state``,
so the dashboard image needs no Feast client), why a flight scores high (``/explain``), what a
hypothetical flight would score (``/what_if``) and which models are loaded (``/model_info``).

Every call has a short timeout and returns ``None`` (or an error text) instead of raising: a slow
or absent service must cost one panel its content, never the whole page.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx
import pandas as pd

from cascade.common.config import Settings

TIMEOUT_S = 3.0
WHAT_IF_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class Health:
    """One service's answer to its health probe."""

    service: str
    url: str
    ok: bool
    detail: str


class Services:
    """HTTP calls to BentoML and the workers' health endpoints."""

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        self._bento = settings.scorer.bento_url.rstrip("/")
        self._mlflow = settings.mlflow.tracking_uri.rstrip("/")
        self._model = settings.registry.model_name
        self._probes = {
            "bento": f"{self._bento}/readyz",
            "processor": f"{settings.dashboard.processor_url.rstrip('/')}/healthz",
            "scorer": f"{settings.dashboard.scorer_url.rstrip('/')}/healthz",
        }
        self._client = httpx.Client(timeout=TIMEOUT_S, transport=transport)

    def _post(self, path: str, body: dict[str, Any], timeout: float = TIMEOUT_S) -> Any:
        response = self._client.post(f"{self._bento}{path}", json=body, timeout=timeout)
        response.raise_for_status()
        return response.json()

    def airport_states(self, airports: Sequence[str]) -> pd.DataFrame | None:
        """Return one row per airport with its state time and values, or ``None``."""
        if not airports:
            return pd.DataFrame(columns=["airport", "as_of"])
        try:
            answer = self._post("/airport_state", {"airports": list(airports), "mode": "sim"})
        except (httpx.HTTPError, ValueError):
            return None
        rows = [
            {"airport": item["airport"], "as_of": item["as_of"], **item["values"]}
            for item in answer
        ]
        frame = pd.DataFrame(rows)
        frame["as_of"] = pd.to_datetime(frame["as_of"], utc=True)
        return frame

    def explain(
        self,
        flight_id: str,
        features: dict[str, Any],
        schema_version: str,
        horizon_min: int,
        top_k: int = 3,
    ) -> list[dict[str, Any]] | None:
        """Return the champion's ``top_k`` contributions for one feature vector, or ``None``."""
        body = {
            "request": {
                "request_id": f"dashboard-{flight_id}",
                "flight_id": flight_id,
                "feature_schema_version": schema_version,
                "features": features,
                "horizon_min": int(horizon_min),
            },
            "top_k": top_k,
        }
        try:
            return list(self._post("/explain", body)["contributions"])
        except (httpx.HTTPError, ValueError, KeyError):
            return None

    def what_if(self, request: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        """Return the what-if answer, or ``None`` and the service's reason."""
        try:
            response = self._client.post(
                f"{self._bento}/what_if", json={"request": request}, timeout=WHAT_IF_TIMEOUT_S
            )
        except httpx.HTTPError as error:
            return None, f"BentoML unreachable: {type(error).__name__}"
        if response.status_code != 200:
            return None, _reason(response)
        return dict(response.json()), None

    def model_info(self) -> dict[str, Any] | None:
        """Return the loaded models, or ``None``."""
        try:
            return dict(self._post("/model_info", {}))
        except (httpx.HTTPError, ValueError):
            return None

    def _registry_get(self, path: str, **params: Any) -> dict[str, Any]:
        response = self._client.get(f"{self._mlflow}/api/2.0/mlflow/{path}", params=params)
        response.raise_for_status()
        return dict(response.json())

    def registry(self, limit: int = 8) -> dict[str, Any] | None:
        """Return the model registry's aliases and newest versions, or ``None``.

        MLflow is asked over its REST API, so the dashboard image does not need its client.
        """
        try:
            model = self._registry_get("registered-models/get", name=self._model)
            found = self._registry_get(
                "model-versions/search", filter=f"name='{self._model}'", max_results=200
            )
            aliases = {
                item["alias"]: str(item["version"])
                for item in model["registered_model"].get("aliases", [])
            }
            versions = [
                {
                    "version": str(item["version"]),
                    "created": pd.Timestamp(int(item["creation_timestamp"]), unit="ms", tz="UTC"),
                    "run_id": item.get("run_id"),
                    "tags": _pairs(item.get("tags", [])),
                }
                for item in found.get("model_versions", [])
            ]
        except (httpx.HTTPError, ValueError, KeyError):
            return None
        versions.sort(key=lambda item: int(item["version"]), reverse=True)
        return {"aliases": aliases, "versions": versions[:limit]}

    def training_run(self, run_id: str) -> dict[str, dict[str, Any]] | None:
        """Return the metrics, parameters and tags of one training run, or ``None``."""
        try:
            data = self._registry_get("runs/get", run_id=run_id)["run"]["data"]
        except (httpx.HTTPError, ValueError, KeyError):
            return None
        return {name: _pairs(data.get(name, [])) for name in ("metrics", "params", "tags")}

    def health(self) -> list[Health]:
        """Probe BentoML's ``/readyz`` and the processor's and scorer's ``/healthz``."""
        results = []
        for service, url in self._probes.items():
            try:
                response = self._client.get(url)
                results.append(
                    Health(service, url, response.status_code == 200, response.text[:200])
                )
            except httpx.HTTPError as error:
                results.append(Health(service, url, False, type(error).__name__))
        return results


def _pairs(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """MLflow answers metrics, parameters and tags as ``[{"key": ..., "value": ...}]``."""
    return {str(item["key"]): item.get("value") for item in items}


def _reason(response: httpx.Response) -> str:
    """BentoML 1.4 answers a 4xx/5xx with ``[{"error": reason}]``; fall back to the status code."""
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}: {response.text[:200]}"
    items = body if isinstance(body, list) else [body]
    reasons = [str(item["error"]) for item in items if isinstance(item, dict) and "error" in item]
    return "; ".join(reasons) or f"HTTP {response.status_code}"
