# qwen35 container

## What this is

This folder is the Qwen3.6 engine container. It owns Qwen3.6-35B-A3B and its
distills (Cyber-Tiel on preset `tiel36`, `clover_moe` as the text-only sibling).
It is one of four engine units, and all four build into the one `hyper.exe`:
flint, inkling2, qwen35, qwen4.

The container is self-contained on purpose: it carries its own copy of the
headers and kernel sources it includes, under `deps\`, so a read or a build of
this unit does not have to reach into a sibling folder. It is not a separate
repository and it is not a separate binary; `dev\CMakeLists.txt` still owns the
`hyper` target.

Status: the 108 engine files at this folder's root are a verified byte-identical
snapshot of `dev\src\hyper\` (plus this unit's own files). The build still reads
the originals at `src\hyper\` and `src\kernels\`; wiring the `hyper` target to
this folder is a later change.

## Layout

| path | what |
| --- | --- |
| `*.cpp`, `*.hpp`, `*.cu`, `*.cuh` at the root | engine sources: this unit's files plus the shared primitives and the other three arches, as copied |
| `deps\include\` | this container's copy of `src\include\` (the `strata\` headers), 163 files |
| `deps\src\` | this container's copy of `src\kernels`, `src\platform`, `src\core`, `src\spec` and `src\prefill`, 194 files |
| `AGENTS.md` | container rules, written before the move |
| `ARCHITECTURE.md` | engine internals: load order, buffers, layer path |
| `BENCH.md` | bench pin: best three, tolerance, seal state |
| `FILES.md` | what every file here is, by class |
| `ISOLATION.md` | read-only audit: what leaves the folder, and where other archs are named |
| `README.md` | this file |

The unit's own sources are `qwen35.cpp`, `qwen35.hpp`, `q35_scratch_arena.hpp`,
`gdn_mma.hpp`, `gdn_mma_control.hpp`, and their tests. Everything else at the
root belongs to a shared primitive or to another arch; `FILES.md` splits them.

## What is external and stays external

These are not copied into `deps\` and must not be:

- The CUDA toolkit: `nvcc`, the runtime headers (`cuda_runtime.h`, `cuda_fp16.h`,
  `cublas_v2.h`), cuBLAS and the driver library. Found by CMake, linked into
  `hyper.exe`.
- The pinned llama.cpp checkout that supplies ggml, llama and mtmd
  (`3cf03257f219afbe7334045ff7c6a06ac68c627d`, or `STRATA_GGML_DIR` when set).
  `ggml.h`, `ggml-cpu.h`, `gguf.h`, `llama.h`, the clip/mtmd headers and the
  `common.cuh` / `mmq.cuh` / `mma.cuh` kernel headers all come from there.
- The shared Python server in `dev\serve\`. It stays one file set for all four
  arches, with one row per arch and no per-arch code.

## Isolation rule

- Editing a file in this folder must not change the behaviour of another arch.
  The other three units have their own folders and their own files; a change
  that is measured here is measured here.
- No file in this folder may include a file from another arch folder. The only
  cross-folder includes allowed are `deps\include\strata\...` (shared
  primitives), the CUDA toolkit and the pinned llama.cpp tree.
- The shared engine files at this root (`engine.cpp`, `engine.hpp`, `main.cpp`,
  `kernels.cu`, `fattn.cu`, ...) are shared by all four arches. They are where
  the other arches are named; `ISOLATION.md` lists every such line, because any
  edit there is a four-arch edit, not a Qwen edit.

## The snapshot rule

The 108 copied engine files are a snapshot. Do not edit them as a shortcut for
a design change: an edit there changes a copy, not the build, and it hides the
real change from review. A design change goes to the originals under
`dev\src\hyper\` and `dev\src\kernels\`, and the snapshot is refreshed from
them. Only this unit's own files and the three documents above are authored
here.
