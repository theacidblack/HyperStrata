# qwen35 container

## What this is

This folder is the Qwen3.6 engine container, trimmed to one family. It owns
Qwen3.6-35B-A3B and every model trained from it: the GGUF arch strings
`qwen35moe` and `clover_moe`, with Cyber-Tiel a `qwen35moe` distill. It is one
unit of the one `hyper.exe`; the other families live in their own folders.

The folder is self-contained on purpose: it carries its own copy of the shared
headers and sources it includes, under `deps\`. It is not a separate repository
and not a separate binary. The parent `dev\CMakeLists.txt` builds this folder
through the generated wrappers in `src\hyper\shell\gen\qwen35\`.

Status: the `CMakeLists.txt` here is not added by the parent; the wrapper route
in `dev\CMakeLists.txt` is the build entry.

## Layout

| path | what |
| --- | --- |
| root `.cpp`, `.cu`, `.hpp`, `.cuh` | this unit's files, the shared engine frame, and the shared kernel copies |
| `deps\include\strata\` | copied shared headers, 163 files |
| `deps\src\` | copied shared sources: core, kernels, ngram, platform, prefill, spec, 196 files |
| `CMakeLists.txt` | `hs_qwen35_unit`, not added by the parent |
| `AGENTS.md` | container rules |
| `ARCHITECTURE.md` | load order, buffers, layer path |
| `BENCH.md` | bench pin; all PENDING |
| `FILES.md` | what every file here is |
| `ISOLATION.md` | what leaves the folder, and what still names another family |
| `README.md` | this file |

The unit's own files are `qwen35.cpp`, `qwen35.hpp`, `q35_scratch_arena.hpp`,
`q35_scratch_arena_test.cpp`, `gdn_mma_control.hpp` and `gdn_mma.hpp`.

## Removed

Every file for Flint, Inkling 2 and Qwen4 was deleted: `flint.*`, `inkling2*`,
`ink_kv_fmt_test.cu` and the 35 `qwen4*` files. In this copy the family table,
the factory and the CLI are trimmed to Qwen3.6 as well. Shared comments, the
`STRATA_*` environment read and the Inkling-only `--help` text remain; they are
listed in `ISOLATION.md`.

## What remains shared

- `deps\`: the copied dependency snapshot, kept beside the sources and compiled
  by nothing in this folder.
- `kernels.cu`, `fwht.cu`, `mmq*.cu`, `fattn.cu`: copies of the shared CUDA
  primitives. In the current milestone the parent compiles each once, in
  `strata_poly_engine` and `strata_poly_mmq`. The local `CMakeLists.txt`
  excludes them for that reason.
- The engine frame: `engine.cpp`/`.hpp`, `main.cpp`, `dev_*`, `vision*`,
  `spill`, `cpu_experts`, the conversation store and the policy headers.

## Pending

- The parent does not add `CMakeLists.txt`; it builds the generated wrappers
  instead. A manual configure is the only route for this file.
- The parent's include root is `src\include`; this target uses `deps\include`.
  The two are not proven equal here.
- Shared comments and the Inkling-only help text still name other families.
- No bench number exists; `BENCH.md` is PENDING.

## Isolation rule

Editing a file here must not change another family. No file here may include
another family's unit header. The only shared entries are `deps\include`,
`deps\src`, the CUDA toolkit and the pinned llama.cpp tree.
