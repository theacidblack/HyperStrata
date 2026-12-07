# qwen35 container

## What this is

This folder is the Qwen3.6 engine container, trimmed to one family. It owns
Qwen3.6-35B-A3B and every model trained from it: the GGUF arch strings
`qwen35moe` and `clover_moe`, with Cyber-Tiel a `qwen35moe` distill. It is one
unit of the one `hyper.exe`; the other families live in their own folders.

It is not a separate repository and not a separate binary. The parent
`CMakeLists.txt` builds this folder through the generated wrappers in
`src\hyper\shell\gen\qwen35\`, one wrapper per source in `BUILD.txt`.

Status: `BUILD.txt` is the only source list in this folder. There is no
`CMakeLists.txt` here; a manual configure is not a route.

## How it loads and runs

1. `dev/hyper_lab.bat` (Windows) or `dev/hyper_lab.sh` starts the lab.
2. The lab writes a run config and starts `serve/server.py --engine strata`.
3. The server starts `hyper.exe --serve` with the model, `--max-context`, threads,
   batch and KV format; every value comes from the config, never from this folder.
4. The engine resolves the GGUF through `artifact/gguf_reader.hpp`, checks the
   geometry and the metadata gates in `model/metadata_gates.hpp`, then loads the
   blocks through `model/qwen35.cpp`.
5. A prompt is a batch at or above `kStageRows = 32` rows, a decode step below
   it; `ARCHITECTURE.md` has the layer path and the buffer plan.

Why the design is this way: one binary hosts four engines, so this folder owns
everything on the Qwen3.6 path (loader, geometry, attention, GDN, experts, cache,
KV, drafter, kernels, flags and tests) and reaches the host only through the
`Engine` interface and its registry row. The siblings' copies of a proven module
are copied here and then tuned for this model; nothing is linked across engines.

## Docs

One responsibility per doc:

| file | owns |
| --- | --- |
| `README.md` | what this engine is, what it owns, how it loads and runs, why |
| `ARCHITECTURE.md` | module boundaries, load order, buffers, data flow |
| `FILES.md` | the file inventory, with the evidence for every deletion |
| `ISOLATION.md` | exactly what this engine may include, and why |
| `PROVENANCE.md` | what came from where and what was adapted |
| `AGENTS.md` | the rules and the traps that break silently |
| `GAP.md` | open gaps, with ids |
| `SUPPORT.md` | quant and lane coverage; PENDING where unmeasured |
| `BENCH.md` | numbers from a real run only; PENDING until one exists |
| `TODO.md` | open work, with owner tags (local, not committed) |

A doc that names a deleted file, or a number no run produced, is a defect.

## Layout

| path | what |
| --- | --- |
| `qwen35.hpp` | the unit's public face, at the root |
| `runtime/` | `main.cpp`, `engine.*`, the policy headers, `dev_*` |
| `model/` | `qwen35.cpp`, `q35_scratch_arena.hpp`, `metadata_gates.hpp`, `gdn_mma_control.hpp` |
| `kernels/` | `kernels.cu`, `fwht.cu`, `mmq*`, `iq_kernels.cu`, `native_mmvq.cu`, `verify_kernels.cu`, `gdn_mma*` and the kernel headers |
| `attention/` | `fattn.cu`, `fattn.hpp`, `fattn_mma.cuh` |
| `experts/` | `cpu_experts.*`, `expert_hint.hpp`, `stage_copy.hpp`, `stage_plan.hpp` |
| `cache/` | `conversations.hpp`, `spill.*`, `cache_policy.hpp` |
| `drafter/` | `draft_policy.cpp`, `suffix_drafter.cpp`, `guesses.hpp` |
| `platform/` | `device.cu`, `memory.*`, `gpu_lane.cpp`, `cpu_relax.hpp`, `utf8_path.hpp` |
| `vision/` | `vision.cpp`, `vision.hpp`, `vision_registry.hpp` |
| `artifact/` | `gguf_reader.hpp`, `gguf_split.hpp`, `model_family.hpp` |
| `core/` | host headers: geometry, device, lane and tier, batch, quota, guard |
| `spec/` | `draft_policy.hpp`, `suffix_drafter.hpp` |
| `shell/` | `prelude.hpp`, included by every generated wrapper |
| `tests/engines/qwen35/{host,kernels,model}/` | the 6 tests this engine still carries |
| `BUILD.txt` | the 24 compiled sources, the authoritative list |
| `AGENTS.md` | container rules |
| `ARCHITECTURE.md` | load order, buffers, layer path |
| `BENCH.md` | bench pin; all PENDING |
| `FILES.md` | what every file here is |
| `GAP.md`, `ISOLATION.md` | the earlier audits; wave 2 notes supersede their counts |
| `README.md` | this file |

The unit's own files are `model/qwen35.cpp`, `qwen35.hpp`,
`model/q35_scratch_arena.hpp`, `tests/engines/qwen35/model/q35_scratch_arena_test.cpp`,
`model/gdn_mma_control.hpp`, `model/metadata_gates.hpp` and
`kernels/gdn_mma.hpp`.

## Removed

Cross-engine note: the three sibling engine folders are named in this one
paragraph only because their files were deleted from this container, which is a
fact about this folder's history that cannot be checked without them. Nothing
here links or includes them.

Every file for Flint, Inkling 2 and Qwen4 was deleted: `flint.*`, `inkling2*`,
`ink_kv_fmt_test.cu` and the 35 `qwen4*` files. In this copy the family table,
the factory and the CLI are trimmed to Qwen3.6 as well. Shared comments and the
`HYPER_*` environment read remain; they are listed in `ISOLATION.md`.

Wave 2 (2026-12-07) deleted 25 more files the engine cannot reach: three
hyper-connection/progress headers and 22 test copies of tests CMake builds
elsewhere or builds nowhere. `FILES.md` section 5 names each one with its
evidence. The six tests this engine carries now live under
`tests/engines/qwen35/`.

## What remains shared

- `kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/mmq*.cu`,
  `kernels/iq_kernels.cu`, `kernels/native_mmvq.cu`, `kernels/verify_kernels.cu`,
  `attention/fattn.cu`: copies carried by this engine, compiled as its own
  wrappers in `hyper_qwen35`. The flat `src/hyper/` copies remain only for the
  tests CMake builds there.
- The engine frame: `runtime/engine.cpp`/`.hpp`, `runtime/main.cpp`,
  `runtime/dev_*`, `vision/vision*`, `cache/spill`, `experts/cpu_experts`, the
  conversation store and the policy headers.

## Pending

- Shared comments still name other families; they are prose, not code paths.
- No bench number exists; `BENCH.md` is PENDING.
- `GAP.md` and `ISOLATION.md` were written before the wrapper build; their open
  rows and include list were re-checked and corrected on 2026-12-07.

## Isolation rule

Editing a file here must not change another family. No file here may include
another family's unit header. The only shared entries are the CUDA toolkit, the
pinned llama.cpp tree and the host headers under `src/hyper/host/`.
