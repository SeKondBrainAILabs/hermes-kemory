"""A fresh clone must select Python >= 3.14 without a -p flag.

Hermes v0.22.3 declares its runtime dependencies (ruamel.yaml, openai, rich...)
only for python_version >= '3.14', so on an older interpreter `uv sync` installs
none of them and most of the suite fails with ModuleNotFoundError.
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _lower_bound(spec: str) -> tuple[int, int] | None:
    m = re.search(r">=\s*(\d+)\.(\d+)", spec)
    return (int(m.group(1)), int(m.group(2))) if m else None


def test_project_selects_python_314_or_newer() -> None:
    pin = ROOT / ".python-version"
    if pin.exists():
        m = re.match(r"\s*(?:cpython-)?(\d+)\.(\d+)", pin.read_text())
        assert m, f".python-version is unparsable: {pin.read_text()!r}"
        assert (int(m.group(1)), int(m.group(2))) >= (3, 14), pin.read_text()
        return
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    spec = data["project"]["requires-python"]
    bound = _lower_bound(spec)
    message = (
        f"no .python-version and requires-python = {spec!r}: uv may pick an "
        "interpreter below 3.14, where Hermes installs no runtime dependencies"
    )
    assert bound is not None, message
    assert bound >= (3, 14), message
