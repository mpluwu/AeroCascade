#!/usr/bin/env python3
"""Create ``.env`` from ``.env.example`` with fresh random secrets, or add new variables to it.

Why a script rather than "copy the file and edit it": a shared placeholder password is how demo
stacks end up reachable with a known credential, and a hand-edited password can contain a character
that breaks the MLflow backend URI. Generated values are URL-safe and unique to this machine.

It never changes an existing value, because a data volume stays tied to the credentials it was
created with: regenerating them would lock the stack out of its own Postgres and Kafka storage. For
the same reason it refuses to create a new file while those volumes exist. The compose project name
is fixed, so even a fresh clone elsewhere on the machine shares them. An existing file only gains
the variables a later task added to the template, because compose checks every variable it uses,
and one missing variable would stop every compose command.

Stdlib only, since it has to run before any environment exists, possibly on an older system Python.
It prints variable names only, so no secret ends up in a terminal scrollback or a CI log.
"""

from __future__ import annotations

import argparse
import base64
import os
import secrets
import subprocess
import sys
import uuid
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SECRET_MODE = 0o600
_TOKEN_BYTES = 32
_PLACEHOLDER_PREFIX = "change-me"
_CLUSTER_ID_VARIABLE = "KAFKA_CLUSTER_ID"
# The Airflow container writes data/ as this uid; the template's value is only a fallback.
_HOST_UID_VARIABLE = "AIRFLOW_UID"
# MinIO is the S3 endpoint and these are its root credentials, so each pair must stay equal.
_TIED_TO: dict[str, str] = {
    "AWS_ACCESS_KEY_ID": "MINIO_ROOT_USER",
    "AWS_SECRET_ACCESS_KEY": "MINIO_ROOT_PASSWORD",
}
# Named by compose as <project>_<volume>; a test keeps the two lists together equal to the volumes
# of docker-compose.yml. Grafana writes its admin password into its database on the first start
# only, so grafana-data is tied to the secrets as well. Prometheus and Alertmanager hold none.
DATA_VOLUMES = (
    "cascade_postgres-data",
    "cascade_kafka-data",
    "cascade_minio-data",
    "cascade_redis-data",
    "cascade_grafana-data",
)
UNTIED_VOLUMES = (
    "cascade_prometheus-data",
    "cascade_alertmanager-data",
    "cascade_airflow-logs",
)
_DOCKER_TIMEOUT_S = 10


def _token() -> str:
    """Return a random URL-safe secret; a leading dash would read as an option on a command line."""
    while True:
        token = secrets.token_urlsafe(_TOKEN_BYTES)
        if not token.startswith("-"):
            return token


def _cluster_id() -> str:
    """Return a 22-character base64url UUID, the only form Kafka accepts for a cluster id.

    Kafka's own generator also rejects a leading dash, for the same command-line reason.
    """
    while True:
        value = base64.urlsafe_b64encode(uuid.uuid4().bytes).decode().rstrip("=")
        if not value.startswith("-"):
            return value


def _parse_line(line: str) -> tuple[str, str] | None:
    """Return ``(name, value)`` for a variable line, ``None`` for a comment or a blank line."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return None
    name, value = stripped.split("=", 1)
    if name.startswith("export "):
        name = name[len("export ") :].strip()
    return name, value


def _parse(text: str) -> dict[str, str]:
    """Return every variable of a dotenv text, in file order."""
    entries = (_parse_line(line) for line in text.splitlines())
    return dict(entry for entry in entries if entry is not None)


def _fill(template: dict[str, str], known: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Return values for all template variables, and the names generated rather than copied.

    Values in ``known`` always win. Two passes, so a tied variable gets the value of its partner
    wherever each one sits in the file.
    """
    values = dict(known)
    generated: list[str] = []
    for name, value in template.items():
        if name in known or name in _TIED_TO:
            continue
        if name == _CLUSTER_ID_VARIABLE:
            values[name] = _cluster_id()
            generated.append(name)
        elif name == _HOST_UID_VARIABLE and hasattr(os, "getuid"):
            values[name] = str(os.getuid())
        elif value.startswith(_PLACEHOLDER_PREFIX):
            values[name] = _token()
            generated.append(name)
        else:
            values[name] = value
    for name, partner in _TIED_TO.items():
        if name in template and name not in known:
            values[name] = values[partner]
    return values, generated


def render_env(template: str) -> tuple[str, list[str]]:
    """Fill a template; return the new file text and the names of the generated variables."""
    values, generated = _fill(_parse(template), {})
    lines = []
    for line in template.splitlines():
        entry = _parse_line(line)
        lines.append(line if entry is None else f"{entry[0]}={values[entry[0]]}")
    return "\n".join(lines) + "\n", generated


def create_env_file(source: Path, destination: Path) -> list[str] | None:
    """Write ``destination`` from ``source``; return generated names, or ``None`` if it exists.

    ``O_EXCL`` makes the refusal atomic, and the mode is given at creation, so the file is never
    readable by others, not even for a moment between creating it and a later chmod.
    """
    text, generated = render_env(source.read_text(encoding="utf-8"))
    try:
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _SECRET_MODE)
    except FileExistsError:
        return None
    with os.fdopen(descriptor, "w", encoding="utf-8") as output:
        output.write(text)
    return generated


def add_missing_variables(source: Path, destination: Path) -> list[str]:
    """Append template variables absent from ``destination``; return their names.

    Appending is the point: existing bytes, values and the file's mode all stay exactly as they
    were. A file with nothing missing is not opened for writing at all.
    """
    existing = destination.read_text(encoding="utf-8")
    known = _parse(existing)
    template = _parse(source.read_text(encoding="utf-8"))
    missing = [name for name in template if name not in known]
    if not missing:
        return []
    values, _generated = _fill(template, known)
    separator = "" if not existing or existing.endswith("\n") else "\n"
    addition = "".join(f"{name}={values[name]}\n" for name in missing)
    with destination.open("a", encoding="utf-8") as output:
        output.write(separator + addition)
    return missing


def existing_data_volumes() -> list[str]:
    """Return the project's data volumes present on this machine.

    Without docker there is nothing to inspect, and compose could not start anything either, so
    that case counts as no volumes rather than as an error.
    """
    found = []
    for volume in DATA_VOLUMES:
        try:
            result = subprocess.run(
                ["docker", "volume", "inspect", volume],
                capture_output=True,
                check=False,
                timeout=_DOCKER_TIMEOUT_S,
            )
        except (OSError, subprocess.TimeoutExpired):
            return []
        if result.returncode == 0:
            found.append(volume)
    return found


def main(argv: list[str] | None = None) -> int:
    """Run the command line; exit 1 only when creating the file would strand existing volumes.

    The volume check applies only to the project's real ``.env``, not to an explicit destination.
    """
    parser = argparse.ArgumentParser(description="Create or update .env; values are never changed.")
    parser.add_argument("source", nargs="?", type=Path, default=_REPO_ROOT / ".env.example")
    parser.add_argument("destination", nargs="?", type=Path)
    arguments = parser.parse_args(argv)
    destination = arguments.destination or _REPO_ROOT / ".env"

    if destination.exists():
        added = add_missing_variables(arguments.source, destination)
        print(f"{destination} already exists, keeping every value in it.")
        if added:
            print(f"Added from the template: {', '.join(added)}.")
        return 0

    if arguments.destination is None:
        volumes = existing_data_volumes()
        if volumes:
            print(
                f"Refusing to create {destination}: these volumes are tied to the secrets of an "
                f"earlier .env, and new secrets would lock the stack out of them: "
                f"{', '.join(volumes)}.\n"
                "Either restore the old .env, or, to erase all local Postgres, Kafka, Redis and "
                f"MinIO data on purpose: docker volume rm {' '.join(volumes)}\n"
                "and then run this again. Containers using them must be removed first: make down.",
                file=sys.stderr,
            )
            return 1

    generated = create_env_file(arguments.source, destination)
    if generated is None:
        print(f"{destination} was created just now by something else, keeping it.")
        return 0
    print(f"Created {destination} (mode 600). Generated: {', '.join(generated)}.")
    print(f"Tied to their MinIO partners: {', '.join(_TIED_TO)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
