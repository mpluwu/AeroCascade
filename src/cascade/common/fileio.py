"""File helpers: checksums and writes that never leave a half-written file behind.

Every pipeline step skips work whose output file already exists. That is only safe if a file at its
final path is always complete, so a crash during a write must leave nothing there.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_CHUNK_BYTES = 1024 * 1024


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in chunks so large files stay out of memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def atomic_write(dest: Path) -> Iterator[Path]:
    """Yield a temporary path to write; on success it replaces ``dest`` in one atomic step.

    The temp file sits in the destination directory because ``os.replace`` is only atomic within one
    filesystem. It is fsynced before the rename so a crash cannot expose a renamed but empty file.
    On any failure the temp file is removed and ``dest`` keeps its previous content.

    It yields a path, not a handle, so writers that only accept paths (pyarrow, DuckDB) can use it
    too. The temp file is created with ``os.open`` rather than ``tempfile.mkstemp`` because mkstemp
    forces mode 0600, which would stop other container users from reading the final file.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"
    os.close(os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
    try:
        yield temp
        descriptor = os.open(temp, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temp, dest)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
