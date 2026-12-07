# FILES

Inventory of `src/hyper/arch/inkling2` in its module layout, after the move of
2026-12-07. Every row was derived by listing this folder; no file is invented and
no count is carried over from the flat tree.

Totals: 85 files on disk. That is 22 compiled sources, 23 test/bench copies,
29 headers, 9 documents, `BUILD.txt` and `CMakeLists.txt`. The audit figure of
83 files / 2,053,673 bytes counts the same tree without `TODO.md` and `BUILD.txt`;
the byte figures below are the audit-time sizes. The move changes no content
except include lines and the leading path banner.

## 1. The tree

| folder | files | what |
| --- | ---: | --- |
| `.` | 12 | `inkling2.hpp`, `BUILD.txt`, `CMakeLists.txt`, 9 documents |
| `runtime/` | 16 | host, CLI, startup storybook, developer log, policies |
| `model/` | 3 | the Inkling 2 unit: loader, card kernels, kernel declarations |
| `kernels/` | 12 | shared kernel bodies, mmq facades, tile helpers |
| `platform/` | 3 | CUDA device, lane table, host memory |
| `experts/` | 5 | CPU experts, staging, expert hint table |
| `cache/` | 4 | conversation store, spill, cache policy |
| `drafter/` | 3 | draft policy, suffix drafter, guesses |
| `vision/` | 3 | in-engine image encoder and registry |
| `tests/model/` | 2 | the KV-format test and its control header |
| `tests/kernels/` | 13 | kernel tests |
| `tests/host/` | 6 | host and store tests |
| `tests/tools/` | 3 | parity tool, CPU bench, GDN state test |

## 2. Own unit files (Inkling 2)

| file | bytes | role |
| --- | ---: | --- |
| `inkling2.hpp` | 14,306 | `class Inkling2 final : public Engine`, `Ctrl`, `Block`, `Slot`, `DsLayer` |
| `model/inkling2.cpp` | 65,769 | loader, geometry, slots, route, layer head and tail, state save and load |
| `model/inkling2.cu` | 101,344 | the unit's card kernels |
| `model/inkling2_kernels.hpp` | 12,872 | kernel declarations and argument structs |
| `tests/model/ink_kv_fmt_test.cu` | 19,715 | the unit's KV-format test, own `main()` |

The two arch strings, `inkling2` and `inkling2_loop`, both map to
`Family::kInkling2`; the unit tells them apart by `general.architecture`.

## 3. Compiled sources (22)

`BUILD.txt` is the authoritative list and the order the wrappers are generated in.

| group | sources |
| --- | --- |
| `# cpp` | `runtime/main.cpp`, `runtime/engine.cpp`, `model/inkling2.cpp`, `runtime/dev_log.cpp`, `runtime/dev_env.cpp`, `runtime/dev_steps.cpp`, `experts/cpu_experts.cpp`, `cache/spill.cpp`, `vision/vision.cpp`, `platform/gpu_lane.cpp`, `platform/memory.cpp`, `drafter/draft_policy.cpp`, `drafter/suffix_drafter.cpp` |
| `# cu` | `kernels/kernels.cu`, `kernels/fwht.cu`, `model/inkling2.cu`, `kernels/mmq.cu`, `kernels/mmq_nvfp4.cu`, `kernels/mmq_nvfp4_halves.cu`, `kernels/native_mmvq.cu`, `kernels/fused_gr.cu`, `platform/device.cu` |

Not in the folder and not in the unit: `src/hyper/host/conversation_memory.cpp` and
`src/hyper/host/conversation_file.cpp`.

## 4. Headers (29)

| module | headers |
| --- | --- |
| `.` | `inkling2.hpp` |
| `runtime/` | `engine.hpp`, `runtime.hpp`, `main_cli_env.hpp`, `cpu_pin_list.hpp`, `env_policy.hpp`, `halves_policy.hpp`, `read_policy.hpp`, `dev_env.hpp`, `dev_log.hpp`, `dev_steps.hpp`, `subsystem_log.hpp` |
| `model/` | `inkling2_kernels.hpp` |
| `kernels/` | `mmq.hpp`, `gdn_mma.hpp`, `q8_1_il.cuh`, `s26_tsum.cuh`, `slots.cuh` |
| `experts/` | `cpu_experts.hpp`, `stage_copy.hpp`, `stage_plan.hpp`, `expert_hint.hpp` |
| `cache/` | `conversations.hpp`, `spill.hpp`, `cache_policy.hpp` |
| `drafter/` | `guesses.hpp` |
| `vision/` | `vision.hpp`, `vision_registry.hpp` |
| `tests/model/` | `gdn_mma_control.hpp` |

- `mmq.hpp` is the full mmq facade, not a forwarding stub.
- `gdn_mma.hpp` is a 575-byte facade over `hyper/kernels/gdn_mma.hpp`.
- There is no `fattn.hpp` in this folder. `fattn_test.cu` and `fdec128_test.cu`
  include `fattn.hpp` through the parent include path, not from here.
- `slots.cuh` describes `native_mmvq` matrix slots, not the 48 application slots.

## 5. Tests, benches and tools (23)

All are compiled by their own targets in the parent build, never into the unit.

| file | what it checks |
| --- | --- |
| `tests/model/ink_kv_fmt_test.cu` | the unit's q4_0, q8_0 and fp16 KV lanes |
| `tests/tools/expert_parity.cpp` | the hyper expert path against the reference |
| `tests/kernels/attend_test.cu`, `tests/kernels/fattn_test.cu`, `tests/kernels/sink_attend_test.cu`, `tests/kernels/fdec128_test.cu` | shared attention kernels |
| `tests/kernels/fwht_test.cu`, `tests/kernels/gemm_small_test.cu`, `tests/kernels/norm_q8_test.cu`, `tests/kernels/route_test.cu`, `tests/kernels/store_rot_test.cu` | shared kernels |
| `tests/kernels/mmq_tiles_test.cu`, `tests/kernels/mxfp4_test.cu` | shared mmq and mxfp4 |
| `tests/kernels/kv_q8_test.cpp` | shared KV formats |
| `tests/host/guesses_test.cpp`, `tests/host/draft_race_test.cpp` | speculative policy |
| `tests/host/conversations_test.cpp`, `tests/host/stage_copy_test.cpp`, `tests/host/workers_test.cpp` | store, staging, workers |
| `tests/kernels/gdn_mma_test.cu`, `tests/host/gdn_mma_control_test.cpp`, `tests/tools/gdn_mma_state_test.cpp` | shared GDN MMA |
| `tests/tools/draft_cpu_bench.cpp` | the only bench |

`gdn_mma_control.hpp` is test-only: `tests/host/gdn_mma_control_test.cpp` is its
sole includer and no engine TU reaches it.

## 6. Documents

`AGENTS.md`, `ARCHITECTURE.md`, `BENCH.md`, `FILES.md`, `GAP.md`, `ISOLATION.md`,
`PROVENANCE.md`, `README.md`, `TODO.md`.

## 7. Files removed by the trim

Deleted from this copy, 41 files belonging to the other three families (5 of them
tests).

| family | count | files |
| --- | ---: | --- |
| qwen35 | 2 | `qwen35.cpp`, `qwen35.hpp` |
| q35 | 2 | `q35_scratch_arena.hpp`, `q35_scratch_arena_test.cpp` |
| flint | 2 | `flint.cpp`, `flint.hpp` |
| qwen4 | 35 | `qwen4.cpp`, `qwen4.hpp` and the 33 `qwen4_*` files, four of them tests |

The five gdn files (`kernels/gdn_mma.hpp`, `tests/model/gdn_mma_control.hpp`,
`tests/host/gdn_mma_control_test.cpp`, `tests/tools/gdn_mma_state_test.cpp`,
`tests/kernels/gdn_mma_test.cu`) were kept: they exercise the shared GDN MMA
primitive that `kernels/kernels.cu` still carries.

Nothing in `model/inkling2.cpp`, `model/inkling2.cu` or `inkling2.hpp` names
another arch.

## 8. Uncertain classification

| file | reason |
| --- | --- |
| `kernels/mmq_nvfp4_halves.cu` | Inkling-2-only code path (`INKLING2_NVFP4_HALVES`), but built into `hyper_mmq` in the parent tree, not into this unit. |
| `kernels/mmq.cu` | Shared dispatcher; touches Inkling 2 only through the `nvfp4_halves_*` fork. |
| `runtime/halves_policy.hpp` | Shared policy header with no Inkling 2 symbol. |
| `runtime/engine.cpp`, `runtime/engine.hpp` | Shared host. Trimmed to one family, but still the file that holds the registry. |
| `vision/vision.cpp`, `vision/vision_registry.hpp` | Shared projector switch, now with the Inkling 2 rows only. |
