# Qwen4 engine container

This folder is the Qwen4 unit of the HyperStrata engine.

Qwen4-35B-A3B is the primary model of the project. It is one of four model
families carried by a single binary, `hyper.exe`; the other three are Qwen3.6,
Flint and Inkling 2. Each family owns a unit, and the host picks one unit at
start-up from the GGUF architecture string. Qwen4's string is `qwen4exp`.

The unit is hold-out complete: it carries its engine sources, its own copy of
the shared primitives, and its test and bench sources in one place, so an edit
here has one blast radius.

## Layout

| path | what |
| --- | --- |
| `*.cpp`, `*.cu`, `*.hpp`, `*.cuh` at the folder root | the engine sources of this unit: `qwen4.cpp`/`qwen4.hpp` and the `qwen4_*` helper, kernel, profile and test files |
| `deps/` | this unit's own copy of the shared layer: `deps/src/kernels`, `deps/src/platform`, `deps/src/core`, `deps/src/spec`, `deps/src/prefill`, and the matching headers under `deps/include/strata` |
| `AGENTS.md` | the agent rules for engine work |
| `ARCHITECTURE.md` | the design notes for this unit |
| `BENCH.md` | the bench notes and the numbers on record |
| `README.md` | this file |
| `FILES.md` | the file inventory: own files, prune candidates, binary sources, tests, deps counts |
| `ISOLATION.md` | the read-only isolation audit: every include, symbol, `main`, arch mention and link library |

## What stays external

| item | why it is not copied here |
| --- | --- |
| the CUDA toolkit | installed on the machine, found by CMake; `cuda_runtime.h`, `cuda_fp16.h`, `cublas_v2.h` and `nvcc` come from it |
| the pinned llama.cpp checkout used by ggml | configured and downloaded once by the top-level CMake; `ggml.h`, `ggml-cpu.h`, `gguf.h`, `llama.h`, `mtmd-*.h` and the llama.cpp `.cuh` tile headers come from there |
| the Python server in `serve/` | shared by all four families and outside the engine binary; it speaks the protocol to `hyper.exe` |

`deps/` is a copy of the shared primitives, not a copy of those three.

## Isolation rule

- A file in this folder belongs to Qwen4. Editing it must not change how any
  other arch runs or how fast it runs.
- No file here may include another arch's folder, header or internals, and no
  other arch may include this one. The families meet only at the engine
  interface and the registry rows.
- If a change here would move another arch, the change belongs in the shared
  layer and must be measured on all four arches.
- A file shared by more than one arch is copied into the arch that needs the
  change; the copies are allowed to diverge.

## Snapshot rule

The 108 copied engine files at the folder root are a snapshot of the engine
sources, taken byte for byte from `dev/src/hyper` and its shared layer, and
proved identical by `python tools/scaffold_deps.py --arch qwen4 --verify`.

Do not edit a copied file as a shortcut for a design change. A design change
gets its own commit on the source of truth, then the snapshot is refreshed.
Treat the copy as a container: read it, audit it, but do not fork it by hand.
