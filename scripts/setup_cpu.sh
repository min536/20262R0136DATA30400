#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -c 'import sys; assert (3, 10) <= sys.version_info[:2] < (3, 14), "Use Python 3.10-3.13; Python 3.11 is the tested reference"'
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  "$PYTHON_BIN" -m venv "$ROOT/.venv"
fi
if ! "$ROOT/.venv/bin/python" -m pip --version >/dev/null 2>&1; then
  "$ROOT/.venv/bin/python" -m ensurepip --upgrade
fi
"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/requirements-cpu.txt"
