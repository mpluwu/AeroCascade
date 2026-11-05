#!/usr/bin/env python3
"""Create ``.env`` from ``.env.example`` with fresh random secrets, once.

Why a script rather than "copy the file and edit it": a shared placeholder password is how demo
stacks end up reachable with a known credential, and a hand-edited password can contain a character
that breaks the MLflow backend URI. Generated values are URL-safe and unique to this machine.

It never overwrites an existing file, because a data volume stays tied to the credentials it was
created with: regenerating them would lock the stack out of its own Postgres and Kafka storage.

Stdlib only, since it has to run before any environment exists. It prints variable names only, so
no secret ends up in a terminal scrollback or a CI log.
"""

from __future__ import annotations

import argparse
import base64
import os
import secrets
import sys
import uuid
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SECRET_MODE = 0o600
_TOKEN_BYTES = 32
_PLACEHOLDER_PREFIX = "change-me"
_CLUSTER_ID_VARIABLE = "KAFKA_CLUSTER_ID"
# MinIO is the S3 endpoint and these are its root credentials, so each pair must stay equal.
_TIED_TO: dict[str, str] = {
    "AWS_ACCESS_KEY_ID": "MINIO_ROOT_USER",
    "AWS_SECRET_ACCESS_KEY": "MINIO_ROOT_PASSWORD",
}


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
    return name, value


def render_env(template: str) -> tuple[str, list[str]]:
    """Fill a template; return the new file text and the names of the generated variables.

    Two passes, so a tied variable gets the value of its partner wherever each one sits in the file.
    """
    parsed = [_parse_line(line) for line in template.splitlines()]
    values: dict[str, str] = {}
    generated: list[str] = []
    for entry in parsed:
        if entry is None:
            continue
        name, value = entry
        if name in _TIED_TO:
            continue
        if name == _CLUSTER_ID_VARIABLE:
            values[name] = _cluster_id()
            generated.append(name)
        elif value.startswith(_PLACEHOLDER_PREFIX):
            values[name] = _token()
            generated.append(name)
        else:
            values[name] = value
    for name, partner in _TIED_TO.items():
        values[name] = values[partner]

    lines = [
        line if entry is None else f"{entry[0]}={values[entry[0]]}"
        for line, entry in zip(template.splitlines(), parsed, strict=True)
    ]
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


def main(argv: list[str] | None = None) -> int:
    """Run the command line; an existing file is a normal outcome, so it also exits 0."""
    parser = argparse.ArgumentParser(description="Create .env with random secrets, once.")
    parser.add_argument("source", nargs="?", type=Path, default=_REPO_ROOT / ".env.example")
    parser.add_argument("destination", nargs="?", type=Path, default=_REPO_ROOT / ".env")
    arguments = parser.parse_args(argv)

    generated = create_env_file(arguments.source, arguments.destination)
    if generated is None:
        print(f"{arguments.destination} already exists, keeping it.")
        return 0
    print(f"Created {arguments.destination} (mode 600). Generated: {', '.join(generated)}.")
    print(f"Tied to their MinIO partners: {', '.join(_TIED_TO)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
