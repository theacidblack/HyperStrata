# Flint file inventory

Derived by listing this folder. Nothing here is guessed.

83 files: 73 sources (24 `.cpp`, 20 `.cu`, 3 `.cuh`, 26 `.hpp`), 9 Markdown
docs and `BUILD.txt`. `CMakeLists.txt` makes 84 entries. 21 sources are compiled
(`BUILD.txt`); 23 are test, bench and parity copies.

## Layout

| path | what |
| --- | --- |
| `flint.hpp` | the unit's header, at the folder root |
| `runtime/` | host frame: `main.cpp`, `engine.cpp`/`.hpp`, `runtime.hpp`, the CLI and environment helpers, `dev_*`, `subsystem_log.hpp`, `resident_gate.hpp` |
| `model/` | `flint.cpp`, the unit's layers |
| `kernels/` | the CUDA primitives: `kernels.cu`, `fwht.cu`, `mmq*`, `native_mmvq.cu`, `fused_gr.cu`, the `.cuh` helpers and the `gdn_mma*` headers |
| `experts/` | `cpu_experts.*`, `expert_hint.hpp`, `stage_copy.hpp`, `stage_plan.hpp` |
| `cache/` | `conversations.hpp`, `spill.cpp`/`.hpp` |
| `drafter/` | `draft_policy.cpp`, `suffix_drafter.cpp`, `guesses.hpp` |
| `platform/` | `device.cu`, `memory.cpp`, `gpu_lane.cpp` |
| `vision/` | `vision.cpp`/`.hpp`, `vision_registry.hpp` |
| `tests/kernels/` | the CUDA kernel tests, 13 files |
| `tests/host/` | the host-helper tests, 7 files |
| `tests/bench/` | `draft_cpu_bench.cpp` |
| `tests/manual/` | `expert_parity.cpp`, `gdn_mma_state_test.cpp` |
| `BUILD.txt`, `CMakeLists.txt` | build metadata |
| `*.md` | the container docs |

## 1. Unit files (Flint)

| file | class | pulled in by |
| --- | --- | --- |
| `model/flint.cpp` | unit source | `hyper_flint_unit` in `CMakeLists.txt` |
| `flint.hpp` | unit header | `model/flint.cpp:3`, `runtime/engine.cpp` |

There is no dedicated Flint unit test in this folder. `tests/kernels/sink_attend_test.cu`
is the closest: a manual hardware check of the attention shape (heads, sinks,
window ring).

## 2. Removed from this folder

Every file for the other three families was deleted. None remains:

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

## 3. Shared engine sources present

`runtime/main.cpp`, `runtime/engine.cpp`/`.hpp`, `runtime/dev_env.*`, `runtime/dev_log.*`,
`runtime/dev_steps.*`, `experts/cpu_experts.*`, `runtime/cpu_pin_list.hpp`,
`kernels/kernels.cu`, `kernels/fwht.cu`, `cache/spill.*`, `vision/vision.cpp`/`.hpp`,
`vision/vision_registry.hpp`, `cache/conversations.hpp`, `drafter/guesses.hpp`,
`experts/stage_copy.hpp`, `experts/stage_plan.hpp`, `runtime/runtime.hpp`,
`runtime/cache_policy.hpp`, `runtime/read_policy.hpp`, `runtime/env_policy.hpp`,
`runtime/resident_gate.hpp`, `experts/expert_hint.hpp`, `runtime/main_cli_env.hpp`, `runtime/subsystem_log.hpp`,
`runtime/halves_policy.hpp`, `kernels/mmq.cu`/`.hpp`, `kernels/mmq_nvfp4.cu`,
`kernels/mmq_nvfp4_halves.cu`, and the `kernels/gdn_mma*` files.

`kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/mmq*.cu` are copies of the shared CUDA
primitives. In the current milestone the parent compiles each once, in
`hyper_engine` and `hyper_mmq`; `CMakeLists.txt` here compiles no
`.cu` file at all.

## 4. Tests and benches present

23 files: a name ending `_test.*` or `_bench.*`, plus `expert_parity.cpp`.

| file | notes |
| --- | --- |
| `tests/kernels/sink_attend_test.cu` | the closest to a Flint test; manual, needs a card |
| `tests/kernels/attend_test.cu`, `tests/kernels/fattn_test.cu`, `tests/kernels/fdec128_test.cu`, `tests/kernels/fwht_test.cu` | shared attention and Hadamard |
| `tests/kernels/gemm_small_test.cu`, `tests/kernels/mmq_tiles_test.cu`, `tests/kernels/mxfp4_test.cu`, `tests/kernels/norm_q8_test.cu` | shared kernels |
| `tests/kernels/kv_q8_test.cpp`, `tests/kernels/store_rot_test.cu` | shared KV and rotation |
| `tests/kernels/route_test.cu`, `tests/manual/expert_parity.cpp` | shared routing and expert parity |
| `tests/host/gdn_mma_control_test.cpp`, `tests/manual/gdn_mma_state_test.cpp`, `tests/kernels/gdn_mma_test.cu` | shared GDN MMA path |
| `tests/host/conversations_test.cpp`, `tests/host/guesses_test.cpp`, `tests/host/stage_copy_test.cpp`, `tests/host/workers_test.cpp`, `tests/host/draft_race_test.cpp` | shared host helpers |
| `tests/host/resident_gate_test.cpp` | the full-VRAM gate: `runtime/resident_gate.hpp`, host only, no card |
| `tests/bench/draft_cpu_bench.cpp` | shared bench |

## 5. Compiled sources

`BUILD.txt` names these 21, in wrapper order:

`runtime/main.cpp`, `runtime/engine.cpp`, `model/flint.cpp`, `runtime/dev_log.cpp`,
`runtime/dev_env.cpp`, `runtime/dev_steps.cpp`, `experts/cpu_experts.cpp`,
`cache/spill.cpp`, `vision/vision.cpp`, `platform/gpu_lane.cpp`, `platform/memory.cpp`,
`drafter/draft_policy.cpp`, `drafter/suffix_drafter.cpp`, `kernels/kernels.cu`,
`kernels/fwht.cu`, `kernels/mmq.cu`, `kernels/mmq_nvfp4.cu`,
`kernels/mmq_nvfp4_halves.cu`, `kernels/native_mmvq.cu`, `kernels/fused_gr.cu`,
`platform/device.cu`.

## 6. Notes

- Shared files still name other families in comments: `runtime/engine.cpp`,
  `runtime/engine.hpp`, `kernels/mmq_nvfp4_halves.cu`, `tests/kernels/fattn_test.cu`,
  `runtime/main.cpp`, `runtime/halves_policy.hpp`, `tests/kernels/fdec128_test.cu`,
  `kernels/kernels.cu`, `kernels/mmq.cu`, `runtime/subsystem_log.hpp`,
  `vision/vision_registry.hpp`.
- `runtime/main.cpp:1` still says the binary is "Qwen3.6, Flint and Inkling 2".
- `vision/vision_registry.hpp:50` still says the help joins "qwen35moe and Inkling 2",
  although the table now holds the `flint` row only.
- The stage switches are family-neutral now: `HYPER_STAGE_INFO`,
  `HYPER_STAGE_LOG`, `HYPER_STAGE_GROUP_MAX` in the shared staging code
  (`runtime/engine.cpp:8056`, `8104`, `8178`, `8182`) and `HYPER_NVFP4_HALVES` in
  `kernels/mmq_nvfp4_halves.cu`. The Inkling 2V projector case is gone from
  `vision/vision.cpp`.
