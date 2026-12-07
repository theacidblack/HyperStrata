# Inkling 2 container

## What this is

This folder is the Inkling-2-Mini engine unit. It is one of four architectures
(Qwen3.6, Flint, Inkling 2, Qwen4) that are linked into the single binary
`hyper.exe`. The folder is a container: it holds its own arch sources, its own
copy of the shared primitives it compiles against, and its own notes. It is not
a separate repository and it does not produce a separate binary.

Status: scaffold. The 108 engine files here are a byte-identical snapshot copied
from `dev/src/hyper/` and `dev/include`/`dev/src`. The build still reads the
originals; nothing in this folder is wired into CMake yet.

## Layout

| path | what it is |
| --- | --- |
| `<root>/*.cpp, *.hpp, *.cu, *.cuh` | engine sources, 108 files, the snapshot |
| `deps/include` | own copy of `dev/include` (strata headers) |
| `deps/src` | own copy of the shared sources: `src/kernels`, `src/platform`, `src/core`, `src/spec`, `src/prefill` |
| `AGENTS.md` | code, build and test rules for this unit |
| `ARCHITECTURE.md` | how the engine is put together |
| `BENCH.md` | how the unit is measured |
| `README.md` | this file |

`deps/` mirrors the shared layer exactly: `deps/include/strata/{artifact,core,
hip_compat,hyper,kernels,kernels/cpu,ngram,plan,platform,platform/hip_compat,
prefill,program,spec}` and `deps/src/{core,kernels,kernels/cpu,kernels/cuda,
platform,prefill,spec}`. 357 files, 4,896,596 bytes. The copy is checked by
`python tools/scaffold_deps.py --arch inkling2 --verify`.

## What stays external

- The CUDA toolkit: `nvcc`, `cuda_runtime.h`, `cuda.h`, cuBLAS. Installed on the
  machine, not vendored here.
- The pinned llama.cpp checkout used by ggml: `ggml.h`, `ggml-cpu.h`, `llama.h`,
  and the mmq template instances. It lives outside this folder and is pinned by
  the top-level build.
- The shared Python server in `dev/serve/`. It talks to the binary over the
  protocol; it is not part of this unit.
- The mtmd/clip headers behind `STRATA_ENABLE_VISION` (`clip.h`, `llama.h`,
  `mtmd-image.h`, `mtmd-helper.h`).

## Isolation rule

Editing a file in this folder must not change the behaviour of another arch.
A file here may not `#include` another arch's folder, and no other arch may
include this one. Shared behaviour is reached only through the copy under
`deps/`, which is itself a copy of the shared layer and carries no arch branch
outside the one registry per layer.

The 108 copied engine files are a snapshot. Do not edit them as a shortcut for
a design change: a change belongs in `dev/src/hyper/`, in the arch's own unit,
and then the snapshot is refreshed. A local edit here is invisible to the build
and will be overwritten by the next copy.
