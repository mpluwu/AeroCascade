"""Seeded reservoir sampling (Algorithm R) for the current window's drift sample (chapter 07 §4).

A window can hold more snapshots than the drift test needs, and the monitor reads them from a
server-side cursor, so it never knows the count in advance. Algorithm R keeps a uniform sample of
fixed size ``k`` in one pass with ``O(k)`` memory: the first ``k`` items fill the reservoir; item
``i`` (0-based, ``i >= k``) then replaces a random slot with probability ``k / (i + 1)``.

The generator is seeded from the project seed, the sim run and the window, so a rerun of the
monitor over the same rows draws the same sample and writes the same drift numbers (golden rule 5),
while two windows still get independent samples.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from typing import Generic, TypeVar

import numpy as np

T = TypeVar("T")


def stable_seed(*parts: object) -> int:
    """A 64-bit seed from the text of ``parts``; the same parts always give the same seed."""
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big")


class Reservoir(Generic[T]):
    """A uniform sample of at most ``k`` items from a stream of unknown length."""

    def __init__(self, k: int, seed: int) -> None:
        if k <= 0:
            raise ValueError(f"reservoir size must be positive, got {k}")
        self.k = k
        self.seen = 0
        self.items: list[T] = []
        self._rng = np.random.default_rng(seed)

    def add(self, item: T) -> None:
        """Offer one item to the sample."""
        if self.seen < self.k:
            self.items.append(item)
        else:
            slot = int(self._rng.integers(0, self.seen + 1))
            if slot < self.k:
                self.items[slot] = item
        self.seen += 1

    def extend(self, items: Iterable[T]) -> None:
        """Offer every item of ``items`` in order."""
        for item in items:
            self.add(item)


def reservoir_sample(items: Iterable[T], k: int, seed: int) -> list[T]:
    """Return a seeded uniform sample of at most ``k`` items, in reservoir order."""
    reservoir: Reservoir[T] = Reservoir(k, seed)
    reservoir.extend(items)
    return reservoir.items
