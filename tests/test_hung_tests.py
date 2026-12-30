"""A test that hangs fails with a traceback, and the rest of the run goes on."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

HUNG = """
import threading


def wait_for_a_lock_nobody_releases():
    lock = threading.Lock()
    lock.acquire()
    lock.acquire()


def test_hangs():
    worker = threading.Thread(target=wait_for_a_lock_nobody_releases, daemon=True)
    worker.start()
    worker.join()


def test_after_it():
    pass
"""


def test_a_hung_test_fails_with_a_traceback_and_the_run_goes_on(
    tmp_path: Path, pytestconfig: pytest.Config
) -> None:
    # The inner run overrides the limit, so check that the repo sets one of its own.
    assert float(pytestconfig.getini("timeout")) > 0
    (tmp_path / "test_hung.py").write_text(HUNG, encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(ROOT / "pyproject.toml"),
            "-n",
            "0",
            "-p",
            "no:cacheprovider",
            str(tmp_path / "test_hung.py"),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTEST_TIMEOUT": "1"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert "1 failed, 1 passed" in result.stdout
    assert "Timeout (>1.0s)" in result.stdout
    # A stack line: the bare name also appears in the printed source.
    assert ", in wait_for_a_lock_nobody_releases" in result.stdout + result.stderr
