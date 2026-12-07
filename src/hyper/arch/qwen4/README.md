# Qwen4 engine unit

This folder is a trimmed copy of the HyperStrata engine that carries one family:
Qwen4, with the GGUF arch string `qwen4exp`. The full engine serves four families
in one binary; this copy was cut to one so the unit can be read, audited and
later built on its own.

Qwen4-35B-A3B is the primary model of the project (owner order, 2026-12-04).

The parent build compiles this folder through the generated wrappers in
`src/hyper/shell/gen/qwen4/`. `BUILD.txt` is the authoritative source list; the
`CMakeLists.txt` here is not added by the parent.

## Counts, from a listing on 2026-12-07

| item | count |
| --- | ---: |
| files total | 113 |
| source and document files (excluding the two build files) | 111 |
| compiled sources | 33 |
| headers | 43 |
| test/bench copies | 26 |
| Markdown documents | 9 |
| `BUILD.txt`, `CMakeLists.txt` | 2 |

The 33 compiled sources are 16 C++ and 17 CUDA. The 26 test/bench copies are 10
live, 14 dead copies of `src/hyper/*` tests, and 2 orphans with no target.

## Layout

| path | what |
| --- | --- |
| `qwen4.hpp` | the unit's interface; stays at the engine root |
| `runtime/` | host: entry point, engine, runtime state, dev metrics, CLI and policy headers |
| `model/` | the unit: loader, geometry, trunk, layout, math, replay, profiler |
| `hyper_connections/` | the two hyper-connection passes |
| `ple/` | the PLE n-gram reader and its batched block |
| `attention/` | the QSA indexer, the sparse mask and tiled attention |
| `gdn/` | the fused GDN step |
| `experts/` | the CPU expert path, staging, the shared expert |
| `drafter/` | MTP packing, guesses, the draft and suffix drafter |
| `kernels/` | kernels, FWHT, MMQ, native MMVQ, fused GR, GDN MMA headers |
| `cache/` | the conversation store, spill and cache policy |
| `platform/` | device, GPU lane and memory |
| `vision/` | the image encoder and its registry |
| `tests/model/`, `tests/kernels/`, `tests/host/`, `tests/tools/` | the 26 test, bench and parity files |
| `BUILD.txt` | the 33 compiled sources, in wrapper order |
| `CMakeLists.txt` | a partial manual target; not added by the parent |

## What the unit owns

- the loader, geometry, trunk loop and output rows (`model/qwen4.cpp`, `qwen4.hpp`);
- shape refusals (`model/qwen4_layout.hpp`) and the GDN host rule
  (`model/qwen4_math.hpp`);
- hyper-connections, PLE reader and block, QSA indexer, sparse and tiled
  attention, the fused GDN step, MTP packaging, the shared-expert kernel and the
  profiler;
- block 40, the MTP block, which is not a trunk layer;
- the four Qwen4 tests (`tests/model/qwen4_gdn_test.cu`,
  `tests/model/qwen4_attend_mask_test.cu`,
  `tests/model/qwen4_attend_flash_test.cu`,
  `tests/model/qwen4_kv_fmt_test.cu`).

## What was removed

11 other-arch files: `qwen35.cpp`, `qwen35.hpp`, `q35_scratch_arena.hpp`,
`q35_scratch_arena_test.cpp`, `flint.cpp`, `flint.hpp`, `inkling2.cpp`,
`inkling2.cu`, `inkling2.hpp`, `inkling2_kernels.hpp`, `ink_kv_fmt_test.cu`.
Their registry rows, vision rows and CLI wiring went with them: `engine.cpp` now
has one `Family` value (`kQwen4`) and one family row, `vision_registry.hpp` holds
only the `qwen4exp` row, and `main.cpp` opens as a Qwen4 engine.

## What stays shared

The engine host and the shared helpers were copied from `src/hyper/` into this
container, one responsibility per file: `runtime/engine.*`, `runtime/main.cpp`,
`kernels/kernels.cu`, `kernels/fwht.cu`, the `kernels/mmq*` files,
`experts/cpu_experts.*`, `cache/spill.*`, `vision/*`, `runtime/dev_*`, the policy
headers, `runtime/runtime.hpp`, `cache/conversations.hpp`, `experts/stage_*`,
`kernels/gdn_mma*`, and the shared test and bench copies.

There is no `fattn*` file in this folder. `kernels/mmq.hpp` is the full MMQ
facade, not a forwarding stub.

## Pending

- The unit has no wired build: `hyper_qwen4_unit` is not added by the parent's
  `CMakeLists.txt`, and a standalone configure must first define the
  `hyper_*` and ggml targets it links.
- The include paths in `CMakeLists.txt` take llama.cpp from
  `${hyper_llamacpp_SOURCE_DIR}` and fail with a clear `message(FATAL_ERROR)`
  when the parent has not defined it; no local checkout path remains.
- `src/core/conversation_*.cpp` are not compiled by the unit target.
- The family row grants q8_0 and fp16 KV while the workspace record says Qwen4
  runs q4_0 only; unresolved without a run.
- `vision/vision.cpp` no longer carries the `inkling2v` projector branch, and
  `runtime/engine.hpp` names `HYPER_STAGE_INFO`, not `INKLING2_STAGE_INFO`.
- `BENCH.md` has no binary or commit for this unit yet.
