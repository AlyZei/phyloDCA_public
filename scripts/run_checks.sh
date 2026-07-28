#!/usr/bin/env bash
#
# Safety check to run before pushing edits or cutting a release.
#
# Builds phyloDCA in a throwaway virtualenv (never touches your normal dev
# environment), then: runs the test suite, builds the sdist/wheel, validates
# the distribution metadata, and smoke-tests the installed package + CLI.
#
# Usage: ./scripts/run_checks.sh
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# --- Pick a supported Python (ete3 breaks on 3.13+, see docs/installation.md) ---
PYTHON=""
for candidate in python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
        version="$("$candidate" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
        major="${version%.*}"
        minor="${version#*.}"
        if [ "$major" -eq 3 ] && [ "$minor" -ge 10 ] && [ "$minor" -le 12 ]; then
            PYTHON="$candidate"
            break
        fi
    fi
done

if [ -z "$PYTHON" ]; then
    echo "No supported Python (3.10-3.12) found on PATH." >&2
    echo "ete3 does not support 3.13+. Create one, e.g.:" >&2
    echo "  conda create -n phylodca-dev python=3.11" >&2
    exit 1
fi

echo "==> Using $($PYTHON --version) ($PYTHON)"

VENV_DIR="$(mktemp -d -t phylodca-check-XXXXXX)"
trap 'rm -rf "$VENV_DIR"' EXIT

echo "==> Creating throwaway venv at $VENV_DIR"
"$PYTHON" -m venv "$VENV_DIR"
PIP="$VENV_DIR/bin/pip"
PY="$VENV_DIR/bin/python"

"$PIP" install --upgrade pip -q

echo "==> Installing phyloDCA (editable) with dev extras"
"$PIP" install -q -e ".[dev]"

echo "==> Running test suite"
"$PY" -m pytest tests/ -q

echo "==> Building sdist + wheel"
rm -rf dist/ build/
"$PY" -m build -q

echo "==> Checking distribution metadata (twine check)"
"$VENV_DIR/bin/twine" check dist/*

echo "==> Installing the built wheel fresh (catches packaging-only bugs)"
"$PIP" uninstall -y phylodca -q
"$PIP" install -q --no-deps --force-reinstall dist/*.whl

echo "==> Smoke-testing import and CLI"
"$PY" -c "import utils; print('import utils: OK')"
"$VENV_DIR/bin/phylodca" --help >/dev/null && echo "phylodca --help: OK"
"$VENV_DIR/bin/phylodca" asr --help >/dev/null && echo "phylodca asr --help: OK"
"$VENV_DIR/bin/phylodca" sample --help >/dev/null && echo "phylodca sample --help: OK"
"$VENV_DIR/bin/phylodca" run --help >/dev/null && echo "phylodca run --help: OK"

echo ""
echo "All checks passed. Safe to commit/push, or tag a release."
