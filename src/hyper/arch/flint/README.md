# Flint container

## What this is

This folder is the Flint engine container, trimmed to one family. It owns Flint
40B-A2.5B: the GGUF arch string `flint`. It is one unit of the one `hyper.exe`;
the other families live in their own folders and their files are not here.

It is not a separate repository
and not a separate binary. The parent `CMakeLists.txt` builds this folder
through the generated wrappers in `src\hyper\shell\gen\flint\`.

Status: the `CMakeLists.txt` here is not added by the parent; the wrapper route
in `CMakeLists.txt` is the build entry.

## Layout

| path | what |
| --- | --- |
| `runtime/` | the host frame: `main.cpp`, `engine.cpp`/`.hpp`, `runtime.hpp`, the CLI and environment helpers, `dev_*` |
| `model/` | `flint.cpp`, this unit's layers |
| `kernels/` | the CUDA primitives: `kernels.cu`, `fwht.cu`, `mmq*`, `native_mmvq.cu`, `fused_gr.cu`, the `.cuh` helpers and the `gdn_mma*` headers |
| `experts/`, `cache/`, `drafter/`, `platform/`, `vision/` | the expert, conversation-store, drafter, device/memory and vision modules |
| `tests/kernels/`, `tests/host/`, `tests/bench/`, `tests/manual/` | the tests, benches and parity tools |
| `flint.hpp` | the unit's header, at the folder root |
| `BUILD.txt` | the 21 sources the parent compiles |
| `CMakeLists.txt` | `hs_flint_unit`, not added by the parent |
| `AGENTS.md` | container rules |
| `ARCHITECTURE.md` | load order, buffers, layer path |
| `BENCH.md` | bench pin; all PENDING |
| `FILES.md` | what every file here is |
| `ISOLATION.md` | what leaves the folder, and what still names another family |
| `README.md` | this file |

The unit's own files are `model/flint.cpp` and `flint.hpp`. There is no dedicated Flint
test; `tests/kernels/sink_attend_test.cu` is the closest and needs a card.

## Removed

Every file for Qwen3.6, Inkling 2 and Qwen4 was deleted: `qwen35.*`,
`q35_scratch_arena*`, `inkling2*`, `ink_kv_fmt_test.cu` and the 35 `qwen4*`
files. In this copy the family table, factory, vision table and CLI are trimmed
to Flint as well. Shared comments and the Inkling-only `--help` text remain; they
are listed in `ISOLATION.md`.

## What remains shared

- `kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/mmq*.cu` and the
  `kernels/gdn_mma*` kernels: copies of the shared CUDA primitives. In the current
  milestone the parent compiles each once, in `strata_poly_engine` and
  `strata_poly_mmq`. The local `CMakeLists.txt` compiles no `.cu` file.
- The engine frame: `runtime/engine.cpp`/`.hpp`, `runtime/main.cpp`, `runtime/dev_*`,
  `vision/vision*`, `cache/spill.*`, `experts/cpu_experts.*`, the conversation store
  and the policy headers.

## Pending

- The parent does not add `CMakeLists.txt`; it builds the generated wrappers
  instead. A manual configure is the only route for this file.
- Shared comments and the Inkling-only help text still name other families.
- No bench number exists; `BENCH.md` is PENDING.

## Isolation rule

Editing a file here must not change another family. No file here may include
another family's unit header. The only shared entries are the CUDA toolkit and the pinned llama.cpp tree.
