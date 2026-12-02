#!/usr/bin/env bash
# HyperStrata lab - Linux and macOS entry. No PowerShell.
# Creates a venv outside the repository on first run, then starts the same Textual app.
set -eu

HERE="$(cd "$(dirname "$0")" && pwd)/newlab"
VENV="${XDG_DATA_HOME:-$HOME/.local/share}/hyperstrata/venv"
# v2 adds the server requirements: the lab runs serve/server.py with this venv.
MARKER="$VENV/.hyperstrata-lab-v2"

# Windows shells (Git Bash, MSYS, Cygwin) are not the Linux path: the venv layout differs and the
# batch file is the right entry there. Point at it instead of building a broken environment.
case "$(uname -s 2>/dev/null || echo unknown)" in
    MINGW*|MSYS*|CYGWIN*)
        echo "hyper lab: this is the Linux/macOS launcher. On Windows, run newlab.bat." >&2
        exit 1
        ;;
esac

py_ok() {
    command -v "$1" >/dev/null 2>&1 &&
        "$1" -c 'import sys; raise SystemExit(sys.version_info < (3, 11))' >/dev/null 2>&1
}

PY=""
for candidate in python3.13 python3.12 python3.11 python3 python; do
    if py_ok "$candidate"; then PY="$candidate"; break; fi
done

if [ -z "$PY" ]; then
    echo "hyper lab: Python 3.11 or newer is required." >&2
    echo "hyper lab: install it with your package manager, for example:" >&2
    echo "  Debian/Ubuntu: sudo apt install python3 python3-venv" >&2
    echo "  Fedora:        sudo dnf install python3" >&2
    echo "  Arch:          sudo pacman -S python" >&2
    exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
    if ! "$PY" -m venv "$VENV" 2>/dev/null; then
        echo "hyper lab: python3 -m venv failed. Install the venv module:" >&2
        echo "  Debian/Ubuntu: sudo apt install python3-venv" >&2
        exit 1
    fi
fi

if [ ! -f "$MARKER" ]; then
    if ! "$VENV/bin/python" -m pip install --disable-pip-version-check -q \
        -r "$HERE/../../requirements.txt"; then
        echo "hyper lab: could not install the server packages into $VENV" >&2
        echo "hyper lab: check the network, or run: $VENV/bin/python -m pip install -r $HERE/../../requirements.txt" >&2
        exit 1
    fi
    if ! "$VENV/bin/python" -m pip install --disable-pip-version-check -q \
        -r "$HERE/requirements.txt"; then
        echo "hyper lab: could not install the UI packages into $VENV" >&2
        echo "hyper lab: check the network, or run: $VENV/bin/python -m pip install -r $HERE/requirements.txt" >&2
        exit 1
    fi
    : > "$MARKER"
fi

cd "$HERE"
exec "$VENV/bin/python" -m hyperlab "$@"
