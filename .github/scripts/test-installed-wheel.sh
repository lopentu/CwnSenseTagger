#!/usr/bin/env bash
# Install dist/*.whl into a fresh venv and run the offline test suite against it
# from a directory without src/, so the tests exercise the installed package.
set -euo pipefail

repo="$(pwd)"
work="$(mktemp -d)"
cp -r tests pyproject.toml "$work/"
cd "$work"

uv venv --quiet .venv
uv pip install --quiet --python .venv "$repo"/dist/*.whl --group "$repo/pyproject.toml:test"
.venv/bin/python -m pytest -p no:cacheprovider
