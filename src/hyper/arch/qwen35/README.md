# qwen35 container

## What this is

This folder is the Qwen3.6 engine container, trimmed to one family. It owns
Qwen3.6-35B-A3B and every model trained from it: the GGUF arch strings
`qwen35moe` and `clover_moe`, with Cyber-Tiel a `qwen35moe` distill. It is one
unit of the one `hyper.exe`; the other families live in their own folders.

It is not a separate repository
and not a separate binary. The parent `CMakeLists.txt` builds this folder
through the generated wrappers in `src\hyper\shell\gen\qwen35\`.

Status: the `CMakeLists.txt` here is not added by the parent; the wrapper route
in `CMakeLists.txt` is the build entry.

## Layout

| path | what |
| --- | --- |
| `qwen35.hpp` | the unit's public face, at the root |
| `runtime/` | `main.cpp`, `engine.*`, the policy headers, `dev_*` |
| `model/` | `qwen35.cpp`, `q35_scratch_arena.hpp`, `gdn_mma_control.hpp` |
| `kernels/` | `kernels.cu`, `fwht.cu`, `mmq*`, `native_mmvq.cu`, `fused_gr.cu`, `gdn_mma.hpp` and the kernel headers |
| `attention/` | `fattn.cu`, `fattn.hpp`, `fattn_mma.cuh` |
| `experts/` | `cpu_experts.*`, `expert_hint.hpp`, `stage_copy.hpp`, `stage_plan.hpp` |
| `cache/` | `conversations.hpp`, `spill.*`, `cache_policy.hpp` |
| `drafter/` | `draft_policy.cpp`, `suffix_drafter.cpp`, `guesses.hpp` |
| `platform/` | `device.cu`, `memory.cpp`, `gpu_lane.cpp` |
| `vision/` | `vision.cpp`, `vision.hpp`, `vision_registry.hpp` |
| `tests/{model,kernels,attention,host}/` | the 23 test and bench copies |
| `BUILD.txt` | the 22 compiled sources, the authoritative list |
| `CMakeLists.txt` | `hs_qwen35_unit`, not added by the parent |
| `AGENTS.md` | container rules |
| `ARCHITECTURE.md` | load order, buffers, layer path |
| `BENCH.md` | bench pin; all PENDING |
| `FILES.md` | what every file here is |
| `ISOLATION.md` | what leaves the folder, and what still names another family |
| `README.md` | this file |

The unit's own files are `model/qwen35.cpp`, `qwen35.hpp`,
`model/q35_scratch_arena.hpp`, `tests/model/q35_scratch_arena_test.cpp`,
`model/gdn_mma_control.hpp` and `kernels/gdn_mma.hpp`.

## Removed

Every file for Flint, Inkling 2 and Qwen4 was deleted: `flint.*`, `inkling2*`,
`ink_kv_fmt_test.cu` and the 35 `qwen4*` files. In this copy the family table,
the factory and the CLI are trimmed to Qwen3.6 as well. Shared comments, the
`STRATA_*` environment read and the Inkling-only `--help` text remain; they are
listed in `ISOLATION.md`.

## What remains shared

- `kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/mmq*.cu`, `attention/fattn.cu`:
  copies of the shared CUDA primitives. In the current milestone the parent
  compiles each once, in `strata_poly_engine` and `strata_poly_mmq`. The local
  `CMakeLists.txt` is not added by the parent for that reason.
- The engine frame: `runtime/engine.cpp`/`.hpp`, `runtime/main.cpp`,
  `runtime/dev_*`, `vision/vision*`, `cache/spill`, `experts/cpu_experts`, the
  conversation store and the policy headers.

## Pending

- The parent does not add `CMakeLists.txt`; it builds the generated wrappers
  instead. A manual configure is the only route for this file.
- Shared comments and the Inkling-only help text still name other families.
- No bench number exists; `BENCH.md` is PENDING.

## Isolation rule

Editing a file here must not change another family. No file here may include
another family's unit header. The only shared entries are the CUDA toolkit and the pinned llama.cpp tree.
