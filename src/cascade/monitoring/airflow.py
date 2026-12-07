"""Start an Airflow DAG run from the monitor (chapter 07 §5-7).

Airflow 3 replaced the old basic-auth REST API with JWTs: a client posts its user name and
password to ``/auth/token`` and sends the returned ``access_token`` as a Bearer token. A DAG run
is then ``POST /api/v2/dags/{dag_id}/dagRuns``, whose body requires ``logical_date`` (``null``
lets Airflow pick it) and takes ``dag_run_id``, ``conf`` and ``note``. Both were read from the
OpenAPI document shipped in ``apache/airflow:3.3.2-python3.11`` (project notes).

The run id is chosen here, from the alert, so a retried trigger asks for the same run and gets
HTTP 409 instead of a second retraining; 409 is therefore treated as success.
"""

from __future__ import annotations

from typing import Any

import httpx

from cascade.common.config import Settings
from cascade.common.logs import get_logger

log = get_logger(__name__)


class AirflowError(RuntimeError):
    """Airflow refused the call or could not be reached."""


class AirflowClient:
    """A small client for the two calls the monitor needs."""

    def __init__(
        self,
        base_url: str,
        username: str,
        password: str,
        timeout_s: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport
        )
        self._username = username
        self._password = password

    @classmethod
    def from_settings(cls, settings: Settings) -> AirflowClient:
        """A client for ``settings.airflow``; credentials come from ``AIRFLOW_ADMIN_*``."""
        config = settings.airflow
        if config.username is None or config.password is None:
            raise AirflowError("AIRFLOW_ADMIN_USER and AIRFLOW_ADMIN_PASSWORD are not set")
        return cls(
            config.base_url, config.username, config.password.get_secret_value(), config.timeout_s
        )

    def token(self) -> str:
        """A fresh access token."""
        try:
            response = self._client.post(
                "/auth/token", json={"username": self._username, "password": self._password}
            )
        except httpx.HTTPError as error:
            raise AirflowError(f"Airflow unreachable: {type(error).__name__}") from error
        if response.status_code not in (200, 201):
            raise AirflowError(f"token refused: HTTP {response.status_code}")
        token = response.json().get("access_token")
        if not isinstance(token, str) or not token:
            raise AirflowError("token response has no access_token")
        return token

    def trigger(
        self, dag_id: str, dag_run_id: str, conf: dict[str, Any], note: str | None = None
    ) -> str:
        """Start ``dag_id`` once under ``dag_run_id``; return the run id (also if it existed)."""
        headers = {"Authorization": f"Bearer {self.token()}"}
        body = {"logical_date": None, "dag_run_id": dag_run_id, "conf": conf, "note": note}
        try:
            response = self._client.post(
                f"/api/v2/dags/{dag_id}/dagRuns", json=body, headers=headers
            )
        except httpx.HTTPError as error:
            raise AirflowError(f"Airflow unreachable: {type(error).__name__}") from error
        if response.status_code == 409:
            log.info("airflow.run_exists", dag_id=dag_id, dag_run_id=dag_run_id)
            return dag_run_id
        if response.status_code != 200:
            raise AirflowError(
                f"trigger of {dag_id} refused: HTTP {response.status_code} {response.text[:300]}"
            )
        return str(response.json().get("dag_run_id", dag_run_id))

    def _get(self, path: str) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.token()}"}
        try:
            response = self._client.get(path, headers=headers)
        except httpx.HTTPError as error:
            raise AirflowError(f"Airflow unreachable: {type(error).__name__}") from error
        if response.status_code != 200:
            raise AirflowError(f"GET {path} refused: HTTP {response.status_code}")
        body = response.json()
        if not isinstance(body, dict):
            raise AirflowError(f"GET {path} returned {type(body).__name__}, not an object")
        return body

    def dag_run(self, dag_id: str, dag_run_id: str) -> dict[str, Any]:
        """One DAG run: state, start and end, run type, conf (drill logs read it)."""
        return self._get(f"/api/v2/dags/{dag_id}/dagRuns/{dag_run_id}")

    def task_instances(self, dag_id: str, dag_run_id: str) -> list[dict[str, Any]]:
        """The run's task instances, each with ``task_id``, ``state``, start, end, duration."""
        body = self._get(f"/api/v2/dags/{dag_id}/dagRuns/{dag_run_id}/taskInstances")
        return list(body.get("task_instances", []))

    def close(self) -> None:
        """Close the connection pool."""
        self._client.close()
