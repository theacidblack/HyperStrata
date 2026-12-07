# Qwen4 engine unit

This folder is a trimmed copy of the HyperStrata engine that carries one family:
Qwen4, with the GGUF arch string `qwen4exp`. The full engine serves four families
in one binary; this copy was cut to one so the unit can be read, audited and
later built on its own.

Qwen4-35B-A3B is the primary model of the project (owner order, 2026-12-04).

The parent build compiles this folder through the generated wrappers in
`src/hyper/shell/gen/qwen4/`. The `CMakeLists.txt` here is not added by the
parent; the wrapper route is the build entry.

## Counts, from a listing on 2026-12-07

| item | count |
| --- | ---: |
| engine files, own unit | 35 |
| engine files, shared | 62 |
| of the 97 above, tests and benches (4 own, 22 shared) | 26 |
| documents | 7 |
| `CMakeLists.txt` | 1 |
| files at the folder root | 105 |
| files under `deps/` | 359 |

## Layout

| path | what |
| --- | --- |
| `qwen4.cpp`, `qwen4.hpp` | the unit: loader, geometry, trunk, output rows |
| `qwen4_layout.hpp`, `qwen4_math.hpp` | shape tables and the delta-net host rule |
| `qwen4_hc*`, `qwen4_hc2*` | hyper-connection kernels |
| `qwen4_ple*` | the PLE n-gram reader and its batched block |
| `qwen4_qsa*` | the QSA indexer |
| `qwen4_attend_mask*`, `qwen4_attend_flash*` | sparse and tiled attention |
| `qwen4_gdn*` | the fused GDN step |
| `qwen4_mtp*`, `qwen4_replay.hpp`, `qwen4_shexp*`, `qwen4_profile*` | block 40, replay, shared expert, profiler |
| root `*.cpp`, `*.hpp`, `*.cu`, `*.cuh` | the 62 shared engine files |
| `deps/` | an inert snapshot of the shared layer, headers and sources; nothing here compiles it |
| `CMakeLists.txt` | one static library, `hs_qwen4_unit`; not added by the parent |
| `AGENTS.md`, `ARCHITECTURE.md`, `BENCH.md`, `FILES.md`, `GAP.md`, `ISOLATION.md`, `README.md` | the notes |

## What the unit owns

- the loader, geometry, trunk loop and output rows (`qwen4.cpp`, `qwen4.hpp`);
- shape refusals (`qwen4_layout.hpp`) and the GDN host rule (`qwen4_math.hpp`);
- hyper-connections, PLE reader and block, QSA indexer, sparse and tiled
  attention, the fused GDN step, MTP packaging, the shared-expert kernel and the
  profiler;
- block 40, the MTP block, which is not a trunk layer;
- the four qwen4 tests (`qwen4_gdn_test.cu`, `qwen4_attend_mask_test.cu`,
  `qwen4_attend_flash_test.cu`, `qwen4_kv_fmt_test.cu`).

## What was removed

11 other-arch files: `qwen35.cpp`, `qwen35.hpp`, `q35_scratch_arena.hpp`,
`q35_scratch_arena_test.cpp`, `flint.cpp`, `flint.hpp`, `inkling2.cpp`,
`inkling2.cu`, `inkling2.hpp`, `inkling2_kernels.hpp`, `ink_kv_fmt_test.cu`.
Their registry rows, vision rows and CLI wiring went with them: `engine.cpp` now
has one `Family` value (`kQwen4`) and one family row, `vision_registry.hpp` holds
only the `qwen4exp` row, and `main.cpp` opens as a Qwen4 engine.

## What stays shared

- 62 shared engine files, copied from `dev/src/hyper/`: `engine.cpp`,
  `engine.hpp`, `main.cpp`, `kernels.cu`, `fwht.cu`, `mmq*`, `fattn*`,
  `cpu_experts`, `spill`, `vision*`, `dev_*`, the policy headers, `runtime.hpp`,
  `conversations.hpp`, `stage_*`, `gdn_mma*`, and the shared tests and benches.
- `deps/`: 359 files (163 under `deps/include/strata`, 196 under `deps/src`).
  An inert snapshot only; nothing is compiled from it, and its `include/`
  directory sits last on the include path, after the live include.
- The parent compiles the shared kernels once in this milestone: `kernels.cu`
  and `fwht.cu` in `strata_poly_engine`; `mmq.cu`, `mmq_nvfp4*.cu` and
  `fattn.cu` in `strata_poly_mmq`. This folder's `CMakeLists.txt` lists copies
  of them, so one copy has to be dropped at wire-in time (GAP P2-4).
- `fattn.hpp` and `mmq.hpp` here are forwarding stubs to the shared headers in `src/hyper/`; they
  carry no declarations.

## Pending

- The unit has no wired build: `hs_qwen4_unit` is not added by
  `dev/CMakeLists.txt`, and a standalone configure must first define the
  `strata_*` and ggml targets it links.
- The include paths in `CMakeLists.txt` take llama.cpp from
  `${strata_llamacpp_SOURCE_DIR}` and fail with a clear `message(FATAL_ERROR)`
  when the parent has not defined it; no local checkout path remains.
- `deps/src/core/conversation_*.cpp` are not compiled by the unit target.
- The family row grants q8_0 and fp16 KV while the workspace record says Qwen4
  runs q4_0 only; unresolved without a run.
- `vision.cpp` no longer carries the `inkling2v` projector branch, and
  `engine.hpp` names `STRATA_STAGE_INFO`, not `INKLING2_STAGE_INFO`.
- `BENCH.md` has no binary or commit for this unit yet.
