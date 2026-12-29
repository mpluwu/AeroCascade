"""Shared pytest setup.

Hypothesis picks random examples by default, so a run could fail once and then pass on a rerun with
no code change. Loading a derandomized profile here makes every property test reproducible, which
is what golden rule 5 (determinism) asks of the test suite too.

The autouse fixture keeps results the same on every machine. Without it, a developer's real ``.env``
or an exported ``CASCADE__`` variable would change what tests see, and a real password could end up
in a test failure message.
"""

import os
from collections.abc import Iterator

import pytest
from hypothesis import settings

from cascade.common.config import get_settings

settings.register_profile("cascade", derandomize=True)
settings.load_profile("cascade")

# Everything Settings reads from the environment: CASCADE__ overrides, CASCADE_CONFIG_FILE,
# CASCADE_ENV_FILE and the standard tool variables.
_SETTINGS_VARIABLE_PREFIXES = ("CASCADE", "POSTGRES_", "AWS_", "MLFLOW_")


@pytest.fixture(autouse=True)
def isolate_settings_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[None]:
    """Hide the developer's environment, ``.env`` and data from every test.

    ``CASCADE_ENV_FILE`` points at the null device because the default ``.env`` is located from the
    config file rather than the current directory, so changing directory would not escape it.
    The data and reports directories point at an empty temporary folder: code that reads them
    implicitly, such as the processor loading monthly statistics, must not give a result that
    depends on what a developer's ``data/`` holds. A test that needs data builds its own.
    The settings cache is cleared on both sides so no test sees another test's values.
    """
    for name in list(os.environ):
        if name.upper().startswith(_SETTINGS_VARIABLE_PREFIXES):
            monkeypatch.delenv(name)
    monkeypatch.setenv("CASCADE_ENV_FILE", os.devnull)
    scratch = tmp_path_factory.mktemp("cascade-data")
    monkeypatch.setenv("CASCADE__PROJECT__DATA_DIR", str(scratch / "data"))
    monkeypatch.setenv("CASCADE__PROJECT__REPORTS_DIR", str(scratch / "reports"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
