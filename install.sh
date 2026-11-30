#!/bin/sh
# HyperStrata installer for Linux.
#
# Builds the engine with CMake, makes the Python venv for the server, and prints the
# command that starts it. Run from any directory; it works in its own tree.
# No absolute paths and no secrets are written anywhere.
#
# Env:
#   STRATA_CUDA_ARCH=86   the card's compute capability without the dot (default: read from nvidia-smi)
#   STRATA_JOBS=8         parallel build jobs (default: the CPU count)
#   STRATA_REBUILD=1      rebuild even when build/hyper already exists
#   PYTHON=python3.12     the interpreter for the venv (default: python3)
#
# Windows: use install.bat.

set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$here"

say() { printf '%s\n' "$*"; }
die() { printf 'install: %s\n' "$*" >&2; exit 1; }

say "HyperStrata installer"
say "tree: $here"

[ "$(uname -s)" = "Linux" ] || die "this script is for Linux; use install.bat on Windows"

# ---- the card -------------------------------------------------------------
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found: install the NVIDIA driver first"
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)
[ -n "${gpu:-}" ] || die "nvidia-smi reports no card: this engine needs an NVIDIA GPU"
say "card: $gpu"

arch=${STRATA_CUDA_ARCH:-}
if [ -z "$arch" ]; then
  cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 || true)
  arch=$(printf '%s' "${cap:-}" | tr -d ' .')
fi
if [ -z "$arch" ]; then
  # an older driver does not report compute_cap: map the card's series, as docs/BUILD.md does.
  # The long names come first where one contains another: A100 before A10, L40 before L4.
  case "$gpu" in
    *"RTX 50"*) arch=120 ;;
    *"RTX 40"*|*"L40"*|*"L4"*) arch=89 ;;
    *"A100"*|*"A30"*) arch=80 ;;
    *"RTX 30"*|*"A4000"*|*"A5000"*|*"A6000"*|*"A40"*|*"A10"*|*"A16"*) arch=86 ;;
    *"GTX 16"*|*"RTX 20"*|*"T4"*) arch=75 ;;
    *"GTX 10"*|*"P100"*) arch=61 ;;
  esac
fi
if [ -z "$arch" ]; then
  die "cannot read the card's compute capability: set STRATA_CUDA_ARCH to 61, 75, 80, 86, 89 or 120 (docs/BUILD.md)"
fi
say "cuda arch: $arch"

# ---- the engine -----------------------------------------------------------
engine=build/hyper

if [ -x "$engine" ] && [ "${STRATA_REBUILD:-0}" != "1" ]; then
  say "engine: using the existing $engine (STRATA_REBUILD=1 rebuilds it)"
else
  command -v cmake >/dev/null 2>&1 || die "cmake not found: install CMake 3.24 or newer"
  cmake_version=$(cmake --version | head -n 1 | tr -dc '0-9.' | cut -d. -f1-2)
  say "cmake: $cmake_version"
  command -v nvcc >/dev/null 2>&1 || die "nvcc not found: install the CUDA toolkit (13.x for RTX 50, 12.x for GTX 10), then open a new shell"
  nvcc --version | tail -n 1 || true

  jobs=${STRATA_JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}
  arch_arg="-DCMAKE_CUDA_ARCHITECTURES=$arch"
  sm60_arg=""
  if [ "$arch" = "61" ]; then
    # a Pascal card needs the experimental switch and a CUDA 12.x toolkit
    sm60_arg="-DSTRATA_EXPERIMENTAL_SM60=ON"
    say "arch 61 is an experimental build: it needs a CUDA 12.x toolkit"
  fi

  say "configure: cmake -S . -B build-hyper $arch_arg $sm60_arg"
  # shellcheck disable=SC2086
  cmake -S . -B build-hyper \
        -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=ON \
        -DGGML_NATIVE=ON \
        $arch_arg \
        $sm60_arg
  cmake --build build-hyper --target hyper --parallel "$jobs"
  mkdir -p build
  cp build-hyper/hyper "$engine"
fi

"$engine" --version || die "the engine did not start: see docs/BUILD.md section 9"

# ---- the server -----------------------------------------------------------
py=${PYTHON:-python3}
command -v "$py" >/dev/null 2>&1 || die "python3 not found: install Python 3.11 or newer"
"$py" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' \
  || die "$py is older than 3.11: install Python 3.11 or newer"

if [ ! -x .venv/bin/python ]; then
  say "venv: creating .venv"
  "$py" -m venv .venv
fi
.venv/bin/python -m pip install --no-cache-dir --upgrade pip >/dev/null
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt

# ---- what to do next ------------------------------------------------------
say ""
say "engine:     $here/$engine"
say "server:     $here/.venv"
say ""
say "The Linux lab screen is not in this build yet. Start the server directly:"
say "  .venv/bin/python -m serve.server --engine strata --config <run.json> --port 8080"
say ""
say "The run config is the JSON the lab writes (serve/runconfig.py): set \"exe\" to"
say "  $here/build/hyper"
say "and \"tokenizer\" to a tokenizer pack made with tools/strata_tokenizer.py."
say ""
say "Linux pins expert memory, so raise the lock limit before a long run:"
say "  ulimit -l unlimited        (or a limits.conf entry for your user)"
