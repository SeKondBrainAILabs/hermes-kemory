"""The project's pytest settings fail a run on problems pytest would otherwise let pass."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def run_pytest(test_file: Path, source: str) -> subprocess.CompletedProcess[str]:
    """Run one throwaway test file under the project's pytest settings."""
    test_file.write_text(source)
    env = dict(os.environ)
    # Options or warning filters from the caller would hide a setting missing from the project.
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTHONWARNINGS", None)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-c", str(PYPROJECT), "-p", "no:cacheprovider", test_file],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        stdin=subprocess.DEVNULL,
        check=False,
    )


THREAD_RAISES = """
import threading


def fail():
    raise RuntimeError("boom in helper thread")


def test_starts_a_thread_that_raises():
    thread = threading.Thread(target=fail)
    thread.start()
    thread.join()
"""

UNKNOWN_MARKER = """
import pytest


@pytest.mark.skipfi(True, reason="typo of skipif")
def test_marked():
    pass
"""


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (THREAD_RAISES, "PytestUnhandledThreadExceptionWarning"),
        (UNKNOWN_MARKER, "'skipfi' not found in `markers` configuration option"),
    ],
    ids=["helper-thread-raises", "misspelled-marker"],
)
def test_pytest_run_fails(tmp_path: Path, source: str, expected: str) -> None:
    result = run_pytest(tmp_path / "test_sample.py", source)

    assert result.returncode != 0, result.stdout + result.stderr
    assert expected in result.stdout
