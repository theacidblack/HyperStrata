# Flint container

## What this is

This folder is the Flint engine container: Flint 40B-A2.5B, GGUF architecture string `flint`.
Flint is one of four engine units compiled into the single binary `hyper.exe`:

| family   | unit                 |
| -------- | -------------------- |
| Qwen3.6  | `qwen35.*`           |
| Flint    | `flint.*` (this)     |
| Inkling 2| `inkling2.*`         |
| Qwen4    | `qwen4*.*`           |

The container holds the Flint unit plus its own copy of every shared primitive it links
against, so it is close to a repository of its own. It still builds as one target inside
`hyper.exe`; it is not a separate binary.

## Layout

| path            | what                                                                                  |
| --------------- | ------------------------------------------------------------------------------------- |
| folder root     | the engine sources themselves: `flint.cpp`, `flint.hpp`, `engine.cpp`, `main.cpp`, `kernels.cu`, the tests and benches |
| `deps/`         | this container's own byte-identical copy of `src/kernels`, `src/platform`, `src/core`, `src/spec`, `src/prefill` and `include` |
| `AGENTS.md`     | the container rules for this arch                                                      |
| `ARCHITECTURE.md` | how the Flint unit is put together                                                   |
| `BENCH.md`      | the pinned numbers for this container                                                  |
| `FILES.md`      | inventory: own files, other-arch files, deps counts, uncertain cases                   |
| `ISOLATION.md`  | read-only audit: what leaves this folder, blast radius, linked libraries               |
| `README.md`     | this file                                                                              |

## What stays external

Three things are deliberately outside the container and stay outside it:

1. The CUDA toolkit. `cuda_runtime.h`, `cuda_fp16.h`, `cuda.h`, `cublas_v2.h` and `mma.h`
   come from the installed toolkit, not from `deps/`.
2. The pinned llama.cpp checkout that ggml supplies. `ggml.h`, `ggml-cpu.h`, `gguf.h`,
   `llama.h`, `mtmd-image.h`, `mtmd-helper.h`, `clip.h`, `clip-impl.h` and the CUDA kernels
   `common.cuh`, `cp-async.cuh`, `fattn-common.cuh`, `fattn-swizzle.cuh`, `mma.cuh`,
   `mmq.cuh`, `quantize.cuh` come from that checkout.
3. The shared Python server in `serve/`. It is not C++ and is not part of `hyper.exe`.

The C library, the C++ standard library and the Windows (or POSIX) headers are also external
by definition.

## Isolation rule

Editing a file in this folder must not change how another arch runs. No file here may include
another arch folder or call another arch's internals. The four arches meet only at the
`Engine` virtual interface and the single registry row per layer.

The copies of the other arches' sources that sit in this folder (see `FILES.md`) are the
snapshot's other units, not Flint's. They are prune candidates for the container: removing
them from this folder must not remove anything Flint needs. While they are present, edit them
only as part of that arch's own work.

## Snapshot rule

The 108 copied engine files are a snapshot of the flat `src/hyper` tree, taken byte for byte.
They are read-only here. Do not edit a copied source as a shortcut for a design change: make
the design change in the owning container, then re-sync the snapshot. `deps/` is refreshed
the same way with `tools/scaffold_deps.py --arch flint --apply`, and `--verify` must print
`deps OK`.
