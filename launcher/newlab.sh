#!/usr/bin/env bash
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)/newlab"
VENV="${XDG_DATA_HOME:-$HOME/.local/share}/hyperstrata/venv"
PY=""
for candidate in python3.13 python3.12 python3.11 python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 &&
     "$candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 11))' >/dev/null 2>&1; then
    PY="$candidate"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.11 or newer is required." >&2
  exit 1
fi
if [ ! -x "$VENV/bin/python" ]; then
  "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q -r "$HERE/requirements.txt"
fi
cd "$HERE"
exec "$VENV/bin/python" -m strata_lab "$@"
