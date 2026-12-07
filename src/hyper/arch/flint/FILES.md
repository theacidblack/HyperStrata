# Flint file inventory

Derived by listing this folder after the 2026-12-07 reachability cut. Nothing
here is guessed.

108 files: 97 source and header files (21 `.cpp`, 10 `.cu`, 5 `.cuh`, 61
`.hpp`), 10 Markdown docs and `BUILD.txt`. 23 of the 97 are compiled
(`BUILD.txt`); 5 more are test sources a root `CMakeLists.txt` target names
directly; 3 are manual tools no target compiles. There is no `CMakeLists.txt`
in this folder: the parent builds the generated wrappers under
`src/hyper/shell/gen/flint/`.

94 of the 97 source and header files are reachable from `BUILD.txt` plus
`shell/prelude.hpp` and the five named tests. The three that are not are the
manual tools in section 4.

## Layout

| path | files | what |
| --- | ---: | --- |
| `flint.hpp` | 1 | the unit's header, at the folder root |
| `artifact/` | 3 | `gguf_reader.hpp`, `gguf_split.hpp`, `model_family.hpp` |
| `runtime/` | 19 | host frame: `main.cpp`, `engine.cpp`/`.hpp`, `runtime.hpp`, the CLI and environment helpers, `dev_*`, `meta_policy.hpp`, `subsystem_log.hpp`, `resident_gate.hpp` |
| `model/` | 1 | `flint.cpp`, the unit's layers |
| `kernels/` | 27 | the CUDA primitives: `kernels.cu`, `fwht.cu`, `mmq*`, `native_mmvq.cu`, `iq_kernels.cu`, `verify_kernels.cu`, `gdn_mma.cu`, the quant role lists (`quant_roles.hpp`), the `.cuh` helpers and the `gdn_mma*` headers |
| `experts/` | 5 | `cpu_experts.*`, `expert_hint.hpp`, `stage_copy.hpp`, `stage_plan.hpp` |
| `cache/` | 3 | `conversations.hpp`, `spill.cpp`/`.hpp` |
| `drafter/` | 3 | `draft_policy.cpp`, `suffix_drafter.cpp`, `guesses.hpp` |
| `platform/` | 6 | `device.cu`, `memory.cpp`/`.hpp`, `gpu_lane.cpp`, `cpu_relax.hpp`, `utf8_path.hpp` |
| `vision/` | 3 | `vision.cpp`/`.hpp`, `vision_registry.hpp` |
| `core/` | 15 | the host policy headers the frame reads |
| `spec/` | 2 | `draft_policy.hpp`, `suffix_drafter.hpp` |
| `shell/` | 1 | `prelude.hpp`, included by every generated wrapper |
| `tests/` | 8 | see section 4 |
| root docs | 10 | `AGENTS.md`, `ARCHITECTURE.md`, `BENCH.md`, `FILES.md`, `GAP.md`, `ISOLATION.md`, `PROVENANCE.md`, `README.md`, `SUPPORT.md`, `TODO.md` |

## 1. Unit files (Flint)

| file | class | pulled in by |
| --- | --- | --- |
| `model/flint.cpp` | unit source | `BUILD.txt` |
| `flint.hpp` | unit header | `model/flint.cpp`, `runtime/engine.cpp` |

There is no dedicated Flint unit test in this folder. The closest is
`tests/host/meta_policy_test.cpp`, which pins the four metadata rules this unit
enforces, but it is a metadata test, not a model test.

## 2. Removed from this folder

Every file for the other three families was deleted. None remains. The family
names appear here only because the record of what is no longer on disk is part
of a file inventory.

| family | deleted |
| --- | --- |
| Qwen3.6 | `qwen35.cpp`, `qwen35.hpp`, `q35_scratch_arena.hpp`, `q35_scratch_arena_test.cpp` |
| Inkling 2 | `inkling2.cpp`, `inkling2.cu`, `inkling2.hpp`, `inkling2_kernels.hpp`, `ink_kv_fmt_test.cu` |
| Qwen4 | the 35 `qwen4*` files, including `qwen4_ple.*` and the four `qwen4_*_test.cu` |

The code that named those files was trimmed in this copy as well: `runtime/engine.cpp`
now has `enum class Family { kFlint }` and one registry row; `vision/vision_registry.hpp`
holds the `flint` row only; `runtime/main.cpp` no longer includes or calls the Qwen4 PLE
table. This trim is local to the copy; the parent builds the copy through
`src/hyper/shell/gen/flint/`.

The five `gdn_mma*` files stayed in `kernels/`: they carry no family prefix and are part
of the shared GDN MMA kernel path compiled from `kernels/kernels.cu` under
`HYPER_GDN_MMA`. Flint's own model does not use GDN.

Cut 2026-12-07 (this wave), because nothing in the build or the tests reached them:

| file | why it went |
| --- | --- |
| `core/progress.hpp` | no file in this folder includes it; the shell's copy is `include/hyper/core/progress.hpp` |
| `kernels/bf16_bits.hpp` | no file in this folder includes it; the shared kernels include `hyper/kernels/bf16_bits.hpp` |
| `kernels/gdn_mma_control.hpp` | included only by `tests/host/gdn_mma_control_test.cpp`, which no target compiled |
| `tests/host/{conversations,guesses,stage_copy,workers,gdn_mma_control,draft_race}_test.cpp` | copies of tests a root target compiles from `arch/qwen4/tests/host/` or `src/hyper/`; same fact, same basename (`draft_race_test.cpp` has no target anywhere, so it guarded nothing) |
| `tests/kernels/{attend,fattn,fdec128,fwht,gdn_mma,gemm_small,kv_q8,mmq_tiles,mxfp4,norm_q8,route,sink_attend,store_rot}_test.*` | copies of the registered `src/hyper/*_test.*` targets, differing only in the file banner and the include path |

## 3. Shared engine sources present

`runtime/main.cpp`, `runtime/engine.cpp`/`.hpp`, `runtime/dev_env.*`, `runtime/dev_log.*`,
`runtime/dev_steps.*`, `experts/cpu_experts.*`, `runtime/cpu_pin_list.hpp`,
`kernels/kernels.cu`, `kernels/fwht.cu`, `cache/spill.*`, `vision/vision.cpp`/`.hpp`,
`vision/vision_registry.hpp`, `cache/conversations.hpp`, `drafter/guesses.hpp`,
`experts/stage_copy.hpp`, `experts/stage_plan.hpp`, `runtime/runtime.hpp`,
`runtime/cache_policy.hpp`, `runtime/read_policy.hpp`, `runtime/env_policy.hpp`,
`runtime/resident_gate.hpp`, `experts/expert_hint.hpp`, `runtime/main_cli_env.hpp`,
`runtime/subsystem_log.hpp`, `runtime/halves_policy.hpp`, `kernels/mmq.cu`/`.hpp`,
`kernels/mmq_nvfp4.cu`, `kernels/mmq_nvfp4_halves.cu`, `kernels/iq_kernels.cu`,
`kernels/verify_kernels.cu` and the `kernels/gdn_mma*` files.

## 4. Tests and tools present

8 files. Five are compiled by a root `CMakeLists.txt` target that names this
folder's path directly:

| file | target |
| --- | --- |
| `tests/host/meta_policy_test.cpp` | `flint_meta_test` (host only, fast lane) |
| `tests/host/resident_gate_test.cpp` | `flint_resident_gate_test` (host only, fast lane) |
| `tests/kernels/quant_rows_test.cpp` | `flint_quant_rows_test` (compiles this engine's `iq_kernels.cu`, `native_mmvq.cu`, `verify_kernels.cu`) |
| `tests/kernels/mmq_tile_test.cpp` | `flint_mmq_tile_test` (compiles this engine's `mmq*.cu`) |
| `tests/kernels/iq1s_parity_test.cpp` | `flint_iq1s_parity_test` (needs a card, skips 77) |

Three are manual tools no target compiles; they are kept on purpose:

| file | what |
| --- | --- |
| `tests/bench/draft_cpu_bench.cpp` | what a CPU drafter would cost a window; the registered copy is `arch/qwen4/tests/tools/draft_cpu_bench.cpp` |
| `tests/manual/expert_parity.cpp` | compare the expert path against a CPU reference |
| `tests/manual/gdn_mma_state_test.cpp` | the GDN MMA state walk; Flint does not call GDN |

## 5. Compiled sources

`BUILD.txt` names these 23, in wrapper order:

`runtime/main.cpp`, `runtime/engine.cpp`, `model/flint.cpp`, `runtime/dev_log.cpp`,
`runtime/dev_env.cpp`, `runtime/dev_steps.cpp`, `experts/cpu_experts.cpp`,
`cache/spill.cpp`, `vision/vision.cpp`, `platform/gpu_lane.cpp`, `platform/memory.cpp`,
`drafter/draft_policy.cpp`, `drafter/suffix_drafter.cpp`, `kernels/kernels.cu`,
`kernels/fwht.cu`, `kernels/mmq.cu`, `kernels/mmq_nvfp4.cu`,
`kernels/mmq_nvfp4_halves.cu`, `kernels/native_mmvq.cu`, `kernels/iq_kernels.cu`,
`kernels/verify_kernels.cu`, `kernels/gdn_mma.cu`, `platform/device.cu`.

## 6. Notes

- Live code still names other families in comments, and `artifact/model_family.hpp`
  carries an unreachable `Qwen35Moe` enum row. The per-file list is in
  `ISOLATION.md` section 4; `TODO.md` W6 tracks the removal.
- one comment in `vision/vision_registry.hpp` still says the help joins "qwen35moe
  and Inkling 2", although the table now holds the `flint` row only.
- The stage switches are family-neutral: `HYPER_STAGE_INFO`,
  `HYPER_STAGE_LOG`, `HYPER_STAGE_GROUP_MAX` in the shared staging code
  (`runtime/engine.cpp`) and `HYPER_NVFP4_HALVES` in
  `kernels/mmq_nvfp4_halves.cu`. The Inkling 2V projector case is gone from
  `vision/vision.cpp`.
- One include leaves the folder for a generated header: `platform/device.cu`
  includes `hyper_build_arch.h`, written by the build into
  `build-hyper/generated/`.
