"""T4.8 on the real stack: SIGKILL the processor and the scorer mid-run, lose and double nothing.

Runs ``scripts/restart_test.py`` on a 3-hour window at 120x (about 3 minutes, with docker kills).
Needs ``make up-stream`` and the backfilled sample month; it writes
``reports/assets/restart_test.json`` like ``make restart-test``.
"""

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_killing_workers_mid_run_loses_and_duplicates_nothing() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "restart_test.py"), "--hours", "3"],
        capture_output=True,
        text=True,
        timeout=900,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert '"nothing_lost_or_changed": true' in result.stdout
