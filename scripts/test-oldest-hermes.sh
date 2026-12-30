#!/usr/bin/env bash
# Type-check and test the working tree against the oldest supported Hermes release.
#
# Usage: scripts/test-oldest-hermes.sh
#
# Needs network access. Everything happens in a temporary copy, so the developer's
# uv.lock, .venv/ and .hermes/ are left as they are.
set -euo pipefail

OLDEST_SHA="e06df9c2eae6901f4c88f464e0ae6e753c0428b8" # v0.22.0

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# These would point uv away from the copy, or stop it re-locking for the older Hermes.
unset UV_PROJECT_ENVIRONMENT UV_PYTHON UV_PROJECT UV_WORKING_DIR UV_LOCKED UV_FROZEN

cd "$root"
cp -R hermes_kemory tests scripts pyproject.toml uv.lock README.md .python-version "$work/"
cd "$work"

scripts/fetch-hermes.sh "$OLDEST_SHA"
uv sync --python 3.14
uv run mypy
uv run pytest -n 2
