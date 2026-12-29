"""Feast: online airport state and statistics for the dashboard and the what-if API (04 §11).

Importing this package imports Feast in a way that leaves the process's Prometheus metrics alone.
``feast.metrics`` (0.67) sets ``PROMETHEUS_MULTIPROCESS_DIR`` and ``PROMETHEUS_MULTIPROC_DIR`` when
it is imported, for Feast's own Gunicorn feature server. ``prometheus_client`` chooses in-memory or
file-backed values once, when it is first imported, by looking at those variables. So if Feast came
first, every metric of the processor would silently become file-backed, and two registries holding a
metric of the same name would share its value (found by the processor's unit tests). The guard:
import ``prometheus_client`` first, then Feast's metrics module, then put the variables back as
they were, so no later import or child process inherits them.
"""

from __future__ import annotations

import os

_MULTIPROCESS_VARIABLES = ("PROMETHEUS_MULTIPROCESS_DIR", "PROMETHEUS_MULTIPROC_DIR")


def _import_feast_keeping_prometheus_in_memory() -> None:
    before = {name: os.environ.get(name) for name in _MULTIPROCESS_VARIABLES}
    import prometheus_client  # noqa: F401  (must be imported before Feast; see above)

    # isort: split
    import feast.metrics  # noqa: F401  (imported now, so it cannot change anything later)

    for name, value in before.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


_import_feast_keeping_prometheus_in_memory()
