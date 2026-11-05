"""File helpers: known checksums, atomic replacement and no temp files after a failure."""

import hashlib
import os
import stat
from pathlib import Path

import pytest

from cascade.common.fileio import atomic_write, sha256_file


def test_sha256_known_vector(tmp_path: Path) -> None:
    path = tmp_path / "abc"
    path.write_bytes(b"abc")
    assert sha256_file(path) == ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


def test_sha256_handles_files_larger_than_one_chunk(tmp_path: Path) -> None:
    data = b"x" * (3 * 1024 * 1024 + 7)
    path = tmp_path / "big"
    path.write_bytes(data)
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_atomic_write_creates_the_file_and_parents(tmp_path: Path) -> None:
    dest = tmp_path / "a" / "b" / "f.bin"
    with atomic_write(dest) as temp:
        temp.write_bytes(b"content")
    assert dest.read_bytes() == b"content"
    assert list(dest.parent.iterdir()) == [dest]


def test_atomic_write_keeps_dest_unchanged_until_it_finishes(tmp_path: Path) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(b"old")
    with atomic_write(dest) as temp:
        temp.write_bytes(b"new")
        assert dest.read_bytes() == b"old"
    assert dest.read_bytes() == b"new"


def test_temp_file_is_in_the_destination_directory(tmp_path: Path) -> None:
    # os.replace is only atomic on one filesystem.
    dest = tmp_path / "f"
    with atomic_write(dest) as temp:
        assert temp.parent == dest.parent
        temp.write_bytes(b"x")


def test_failure_removes_the_temp_file_and_keeps_the_old_content(tmp_path: Path) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(b"old")
    with pytest.raises(RuntimeError), atomic_write(dest) as temp:
        temp.write_bytes(b"half")
        raise RuntimeError("writer crashed")
    assert dest.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [dest]


def test_failure_with_no_previous_file_leaves_nothing(tmp_path: Path) -> None:
    dest = tmp_path / "f"
    with pytest.raises(KeyboardInterrupt), atomic_write(dest):
        raise KeyboardInterrupt
    assert list(tmp_path.iterdir()) == []


def test_writer_may_replace_the_temp_file(tmp_path: Path) -> None:
    # Libraries that write to a path may delete and recreate it, or remove it on their own failure.
    dest = tmp_path / "f"
    with atomic_write(dest) as temp:
        temp.unlink()
        temp.write_bytes(b"recreated")
    assert dest.read_bytes() == b"recreated"
    with pytest.raises(RuntimeError), atomic_write(tmp_path / "g") as temp:
        temp.unlink()
        raise RuntimeError
    assert list(tmp_path.iterdir()) == [dest]


def test_final_file_honours_the_umask(tmp_path: Path) -> None:
    # tempfile.mkstemp would force 0600 and lock out other container users.
    dest = tmp_path / "f"
    previous = os.umask(0o022)
    try:
        with atomic_write(dest) as temp:
            temp.write_bytes(b"x")
    finally:
        os.umask(previous)
    assert stat.S_IMODE(dest.stat().st_mode) == 0o644


def test_data_is_fsynced_before_the_rename(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(descriptor: int) -> None:
        events.append("fsync")
        real_fsync(descriptor)

    def replace(source: Path, target: Path) -> None:
        events.append("replace")
        real_replace(source, target)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    with atomic_write(tmp_path / "f") as temp:
        temp.write_bytes(b"x")
    assert events == ["fsync", "replace"]
