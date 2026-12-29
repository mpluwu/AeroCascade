"""Package layout: every repo-map package imports, stays light and has consistent metadata."""

import importlib
import importlib.metadata
import importlib.resources
import subprocess
import sys

import hypothesis
import pytest

import cascade

SUBPACKAGES = (
    "common",
    "reference",
    "ingest",
    "validate",
    "normalize",
    "rotation",
    "events",
    "features",
    "training",
    "serving",
    "stream",
    "monitoring",
    "dashboard",
    "reporting",
)

# Import names of what the extras bring in; an image with only the base dependencies has none.
HEAVY_LIBRARIES = (
    "airportsdata",
    "bentoml",
    "boto3",
    "confluent_kafka",
    "duckdb",
    "evidently",
    "fastapi",
    "feast",
    "great_expectations",
    "lightgbm",
    "matplotlib",
    "mlflow",
    "optuna",
    "pandas",
    "plotly",
    "prometheus_client",
    "pyarrow",
    "pydeck",
    "redis",
    "sklearn",
    "streamlit",
    "uvicorn",
)


def test_cli_and_packages_import_no_heavy_library() -> None:
    # A subprocess is needed: other tests in this process may already have imported these modules.
    probe = f"""
import importlib, sys
import cascade.cli
for name in {SUBPACKAGES!r}:
    importlib.import_module(f"cascade.{{name}}")
loaded = {{module.split(".")[0] for module in sys.modules}}
print(sorted(loaded & set({HEAVY_LIBRARIES!r})))
"""
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports_and_says_what_it_owns(name: str) -> None:
    module = importlib.import_module(f"cascade.{name}")
    assert module.__doc__ and module.__doc__.strip()


def test_version_matches_installed_metadata() -> None:
    assert cascade.__version__ == importlib.metadata.version("cascade")


def test_py_typed_marker_is_present() -> None:
    assert importlib.resources.files("cascade").joinpath("py.typed").is_file()


def test_hypothesis_runs_derandomized() -> None:
    # Guards tests/conftest.py: if the profile stopped loading, nothing else would fail visibly.
    assert hypothesis.settings().derandomize is True


def test_tests_never_read_the_repo_data_directory() -> None:
    # tests/conftest.py points data and reports at a temporary folder, so code that reads them
    # implicitly (the processor loading statistics, for one) cannot depend on a developer's data.
    from pathlib import Path

    from cascade.common.config import load_settings

    repo = Path(__file__).resolve().parents[2]
    settings = load_settings()
    assert settings.data_path != repo / "data"
    assert settings.reports_path != repo / "reports"
