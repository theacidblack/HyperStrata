#!/bin/sh
# HyperStrata on Linux: the one entry. It builds the engine and the server on the first run, then
# starts a model. Windows opens hyper_lab.bat; this file is the same entry for Linux.
#
#   ./hyper_lab.sh                    pick a run config from settings/ or run/
#   ./hyper_lab.sh settings/one.json  start that run config
#
# A run config is the JSON in docs/LAUNCHERS.md. Set "exe" to this folder's build/hyper and
# "tokenizer" to a pack made with tools/strata_tokenizer.py.
#
# Env:
#   STRATA_PORT=8080   the API port
#   PYTHON=python3.12  the interpreter install.sh makes the venv with
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$here"

die() { printf 'hyper_lab: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = "Linux" ] || die "this entry is for Linux; open hyper_lab.bat on Windows"

# ---- build once -----------------------------------------------------------
if [ ! -x build/hyper ] || [ ! -x .venv/bin/python ]; then
  printf 'hyper_lab: first run: building the engine and the server, this takes a while\n'
  sh ./install.sh
fi

# ---- the run config -------------------------------------------------------
config=${1:-}
if [ -z "$config" ]; then
  list=$(ls -1 settings/*.json run/*.json 2>/dev/null || true)
  count=$(printf '%s\n' "$list" | sed '/^$/d' | wc -l)
  count=$(printf '%s' "$count" | tr -d ' ')
  case $count in
    ''|0)
      die "no run config yet: copy the JSON in docs/LAUNCHERS.md to settings/ and set exe, tokenizer and --model" ;;
    1)
      config=$(printf '%s\n' "$list" | sed '/^$/d') ;;
    *)
      printf 'hyper_lab: which run config?\n' >&2
      printf '%s\n' "$list" | sed '/^$/d' | nl -w2 -s') ' >&2
      printf 'number: ' >&2
      read -r pick || die "no choice made"
      config=$(printf '%s\n' "$list" | sed '/^$/d' | sed -n "${pick}p")
      [ -n "$config" ] || die "no config numbered $pick" ;;
  esac
fi
[ -f "$config" ] || die "no such run config: $config"
config=$(CDPATH= cd -- "$(dirname -- "$config")" && pwd)/$(basename -- "$config")

# ---- the card's shared libraries -----------------------------------------
# cuBLAS stays a shared library on Linux. A toolkit install that is not on the loader's path is
# added here; a copy of libcublas.so.* beside build/hyper works too.
if [ -d /usr/local/cuda/lib64 ]; then
  LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export LD_LIBRARY_PATH
fi

# Linux pins the experts it holds in RAM. Without the limit they stay in the file cache and get
# slower, but the run still works.
ulimit -l unlimited 2>/dev/null ||
  printf 'hyper_lab: could not raise the locked memory limit, experts stay in the file cache\n' >&2

port=${STRATA_PORT:-8080}
printf 'hyper_lab: %s\n' "$config"
printf 'hyper_lab: chat and API on http://127.0.0.1:%s\n' "$port"
exec .venv/bin/python -m serve.server --engine strata --config "$config" --port "$port" --open
