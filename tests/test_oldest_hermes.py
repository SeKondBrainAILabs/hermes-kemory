"""scripts/test-oldest-hermes.sh, run in a fake repository with stub `git` and `uv`.

The stubs keep the test off the network, and keep it from starting the real suite,
which the script itself runs.
"""

import dataclasses
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("test-oldest-hermes.sh", "fetch-hermes.sh")
OLDEST_SHA = "e06df9c2eae6901f4c88f464e0ae6e753c0428b8"
LOCK = "the developer's lock\n"

GIT_STUB = """#!/usr/bin/env bash
echo "$*" >> "$STUB_LOGS/git"
"""

# `uv sync` rewrites the lock, as the real one does against an older Hermes.
UV_STUB = """#!/usr/bin/env bash
pwd -P >> "$STUB_LOGS/uv-cwd"
step="$1"
if [[ "$step" == run ]]; then step="$2"; fi
echo "$step" >> "$STUB_LOGS/steps"
if [[ "$step" == sync ]]; then echo rewritten > uv.lock; fi
if [[ "$step" == "${FAIL_STEP:-}" ]]; then exit 7; fi
"""


@dataclasses.dataclass
class Run:
    returncode: int
    output: str
    repo: Path
    temp: Path
    logs: Path

    def log(self, name: str) -> list[str]:
        return (self.logs / name).read_text().splitlines()


def write(path: Path, text: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)


def run_script(tmp_path: Path, fail_step: str = "") -> Run:
    repo, temp, logs, stubs = (tmp_path / name for name in ("repo", "temp", "logs", "stubs"))
    for name in (
        "hermes_kemory/__init__.py",
        "tests/test_stub.py",
        "pyproject.toml",
        "README.md",
        ".python-version",
        ".hermes/marker",
    ):
        write(repo / name, "")
    write(repo / "uv.lock", LOCK)
    (repo / "scripts").mkdir()
    for script in SCRIPTS:
        shutil.copy(ROOT / "scripts" / script, repo / "scripts" / script)
    write(stubs / "git", GIT_STUB, 0o755)
    write(stubs / "uv", UV_STUB, 0o755)
    temp.mkdir()
    logs.mkdir()

    result = subprocess.run(
        [str(repo / "scripts" / SCRIPTS[0])],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
            "TMPDIR": str(temp),
            "STUB_LOGS": str(logs),
            "FAIL_STEP": fail_step,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return Run(result.returncode, result.stdout + result.stderr, repo, temp, logs)


@pytest.mark.parametrize(
    ("fail_step", "expected", "steps"),
    [
        ("", 0, ["sync", "mypy", "pytest"]),
        ("sync", 7, ["sync"]),
        ("mypy", 7, ["sync", "mypy"]),
        ("pytest", 7, ["sync", "mypy", "pytest"]),
    ],
)
def test_a_failing_step_fails_the_command(
    tmp_path: Path, fail_step: str, expected: int, steps: list[str]
) -> None:
    run = run_script(tmp_path, fail_step)

    assert run.returncode == expected, run.output
    assert run.log("steps") == steps


@pytest.mark.parametrize("fail_step", ["", "pytest"])
def test_the_checkout_is_left_untouched(tmp_path: Path, fail_step: str) -> None:
    run = run_script(tmp_path, fail_step)

    assert any(OLDEST_SHA in args for args in run.log("git")), run.output
    repo = run.repo.resolve()
    assert not any(Path(cwd).is_relative_to(repo) for cwd in run.log("uv-cwd"))
    assert (repo / "uv.lock").read_text() == LOCK
    assert (repo / ".hermes" / "marker").exists()
    assert list(run.temp.iterdir()) == []
