# FILES

Inventory of `src/hyper/arch/inkling2` after the wave-2 cut of 2026-12-07.
Every row was derived by listing this folder; no file is invented and no count is
carried over from an earlier tree.

Totals: 112 files on disk. That is 24 compiled sources, 12 test/bench/tool
copies, 65 headers, 10 documents and `BUILD.txt`. Without `TODO.md` and
`BUILD.txt` it is 110 files, 2,483,016 bytes. Wave 2 deleted 19 files and changed
no source content.

## 1. The tree

| folder | files | what |
| --- | ---: | --- |
| `.` | 12 | `inkling2.hpp`, `BUILD.txt`, 10 documents |
| `runtime/` | 16 | host, CLI, startup storybook, developer log, policies |
| `model/` | 4 | the Inkling 2 unit: loader, card kernels, kernel declarations, metadata defaults |
| `kernels/` | 27 | kernel bodies, mmq facades, IQ and native weight paths, tile helpers |
| `platform/` | 6 | CUDA device, lane table, host memory, path and CPU-relax helpers |
| `experts/` | 5 | CPU experts, staging, expert hint table |
| `cache/` | 4 | conversation store, spill, cache policy |
| `drafter/` | 3 | draft policy, suffix drafter, guesses |
| `vision/` | 3 | in-engine image encoder and registry |
| `core/` | 15 | shared policy headers: expert, geometry, quota, window, lane |
| `artifact/` | 3 | GGUF reader and split, model-family string map |
| `spec/` | 2 | drafter interface headers |
| `shell/` | 1 | `prelude.hpp`, included by every generated wrapper |
| `tests/host/` | 5 | host and store tests |
| `tests/kernels/` | 3 | quant-row and quant-lane tests |
| `tests/model/` | 1 | the KV-format test |
| `tests/tools/` | 3 | parity tool, CPU bench, GDN state test |

## 2. Own unit files (Inkling 2)

| file | bytes | role |
| --- | ---: | --- |
| `inkling2.hpp` | 14,320 | `class Inkling2 final : public Engine`, `Ctrl`, `Block`, `Slot`, `DsLayer` |
| `model/inkling2.cpp` | 67,605 | loader, geometry, slots, route, layer head and tail, state save and load |
| `model/inkling2.cu` | 103,281 | the unit's card kernels |
| `model/inkling2_kernels.hpp` | 13,054 | kernel declarations and argument structs |
| `tests/model/ink_kv_fmt_test.cu` | 20,133 | the unit's KV-format test, own `main()` |

The two arch strings, `inkling2` and `inkling2_loop`, both map to
`Family::kInkling2`; the unit tells them apart by `general.architecture`.

## 3. Compiled sources (24)

`BUILD.txt` is the authoritative list and the order the wrappers are generated
in. `src/hyper/shell/gen/inkling2/` holds exactly 24 wrappers that match it name
for name; the parent builds them as `hyper_inkling2`
(`dev/CMakeLists.txt:2168-2208`).

| group | sources |
| --- | --- |
| `# cpp` (13) | `runtime/main.cpp`, `runtime/engine.cpp`, `model/inkling2.cpp`, `runtime/dev_log.cpp`, `runtime/dev_env.cpp`, `runtime/dev_steps.cpp`, `experts/cpu_experts.cpp`, `cache/spill.cpp`, `vision/vision.cpp`, `platform/gpu_lane.cpp`, `platform/memory.cpp`, `drafter/draft_policy.cpp`, `drafter/suffix_drafter.cpp` |
| `# cu` (11) | `kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/gdn_mma.cu`, `model/inkling2.cu`, `kernels/mmq.cu`, `kernels/mmq_nvfp4.cu`, `kernels/mmq_nvfp4_halves.cu`, `kernels/native_mmvq.cu`, `kernels/iq_kernels.cu`, `kernels/verify_kernels.cu`, `platform/device.cu` |

Not in the folder and not in the unit: `src/hyper/host/conversation_memory.cpp` and
`src/hyper/host/conversation_file.cpp`.

## 4. Headers (65)

| module | count | headers |
| --- | ---: | --- |
| `.` | 1 | `inkling2.hpp` |
| `runtime/` | 11 | `engine.hpp`, `runtime.hpp`, `main_cli_env.hpp`, `cpu_pin_list.hpp`, `env_policy.hpp`, `halves_policy.hpp`, `read_policy.hpp`, `dev_env.hpp`, `dev_log.hpp`, `dev_steps.hpp`, `subsystem_log.hpp` |
| `model/` | 2 | `inkling2_kernels.hpp`, `meta_defaults.hpp` |
| `kernels/` | 18 | `kernels.hpp`, `mmq.hpp`, `native_mmvq.hpp`, `iq_kernels.hpp`, `quant_sets.hpp`, `verify_kernels.hpp`, `fwht.hpp`, `gdn_mma.hpp`, `gdn_mma.cuh`, `gdn_mma_helpers.cuh`, `gdn_mma_policy.hpp`, `dp4a.hpp`, `gfx_arch.hpp`, `pdl.hpp`, `q8_1_finite.hpp`, `q8_1_il.cuh`, `s26_tsum.cuh`, `slots.cuh` |
| `platform/` | 3 | `memory.hpp`, `utf8_path.hpp`, `cpu_relax.hpp` |
| `experts/` | 4 | `cpu_experts.hpp`, `stage_copy.hpp`, `stage_plan.hpp`, `expert_hint.hpp` |
| `cache/` | 3 | `conversations.hpp`, `spill.hpp`, `cache_policy.hpp` |
| `core/` | 15 | `batch_finish.hpp`, `batch_rows.hpp`, `device.hpp`, `emulate.hpp`, `expert_policy.hpp`, `expert_prefetch.hpp`, `family_split.hpp`, `geometry.hpp`, `gpu_lane.hpp`, `gpu_tier.hpp`, `hold_quota.hpp`, `logit_guard.hpp`, `sm75_series.hpp`, `tail_policy.hpp`, `window_budget.hpp` |
| `artifact/` | 3 | `gguf_reader.hpp`, `gguf_split.hpp`, `model_family.hpp` |
| `spec/` | 2 | `draft_policy.hpp`, `suffix_drafter.hpp` |
| `drafter/` | 1 | `guesses.hpp` |
| `vision/` | 2 | `vision.hpp`, `vision_registry.hpp` |
| `shell/` | 1 | `prelude.hpp` |

- `mmq.hpp` is the full mmq facade, not a forwarding stub.
- `gdn_mma.hpp` is a 575-byte facade over `hyper/kernels/gdn_mma.hpp`.
- There is no `fattn.hpp` in this folder and no test here includes one.
- `slots.cuh` describes `native_mmvq` matrix slots, not the 48 application slots.

## 5. Tests, benches and tools (12)

All are compiled by their own targets in the parent build, never into the unit.

| file | what it checks | target |
| --- | --- | --- |
| `tests/model/ink_kv_fmt_test.cu` | the unit's q4_0, q8_0 and fp16 KV lanes | `hyper_ink_kv_fmt_test` (`add_test`) |
| `tests/kernels/quant_rows_test.cpp` | the engine's own quant tables agree on which types have a row, and the one list per role in `kernels/quant_sets.hpp` holds the reviewed ids | `inkling2_quant_rows_test` (`add_test`) |
| `tests/kernels/iq1_s_parity_test.cu` | IQ1_S dot against a host dot | `inkling2_iq1_s_parity_test` (`add_test`) |
| `tests/kernels/mmq_fallback_test.cu` | Q2_0 (42) has no MMQ row and the fallback answers | `inkling2_mmq_fallback_test` (`add_test`) |
| `tests/host/meta_required_test.cpp` | the metadata resolver's refusal text and defaults | `inkling2_meta_test` (`add_test`) |
| `tests/host/conversations_test.cpp` | the conversation store | hand-built, root twin registered |
| `tests/host/guesses_test.cpp` | speculative policy | hand-built, root twin registered |
| `tests/host/stage_copy_test.cpp` | staging copies | hand-built, root twin registered |
| `tests/host/workers_test.cpp` | expert workers | hand-built, root twin registered |
| `tests/tools/expert_parity.cpp` | the hyper expert path against the reference | manual, needs a model |
| `tests/tools/draft_cpu_bench.cpp` | the CPU drafter's cost a window | manual, needs a model |
| `tests/tools/gdn_mma_state_test.cpp` | the shared GDN MMA state | manual |

The four hand-built host tests are copies of the qwen4 tests that the parent
registers (`hyper_guesses_test`, `glm_conversations_test`, etc.); no parent line
names these copies.

## 6. Documents

`AGENTS.md`, `ARCHITECTURE.md`, `BENCH.md`, `FILES.md`, `GAP.md`, `ISOLATION.md`,
`PROVENANCE.md`, `README.md`, `SUPPORT.md`, `TODO.md`.

## 7. Files removed by the trim

Deleted from this copy before wave 2, 41 files belonging to the other three
families (5 of them tests).

| family | count | files |
| --- | ---: | --- |
| qwen35 | 2 | `qwen35.cpp`, `qwen35.hpp` |
| q35 | 2 | `q35_scratch_arena.hpp`, `q35_scratch_arena_test.cpp` |
| flint | 2 | `flint.cpp`, `flint.hpp` |
| qwen4 | 35 | `qwen4.cpp`, `qwen4.hpp` and the 33 `qwen4_*` files, four of them tests |

Nothing in `model/inkling2.cpp`, `model/inkling2.cu` or `inkling2.hpp` names
another arch.

## 8. Files removed by wave 2 (2026-12-07)

19 files, none reached by `BUILD.txt`, a wrapper, or any include from a live
source.

### 8a. Orphan headers (3)

| file | bytes | evidence |
| --- | ---: | --- |
| `core/progress.hpp` | 3,770 | Nothing in the folder includes it and no live source calls `progress_at`, `progress_beat`, `progress_tick`, `progress_allow` or `progress_now_ms`. The only match for the name is the engine's own `WarmProgress` (`runtime/engine.hpp:47`, `runtime/engine.cpp:1106`), a different type. Root twin: `include/hyper/core/progress.hpp`. |
| `kernels/bf16_bits.hpp` | 2,714 | No `#include` in the folder names it. Root twin: `include/hyper/kernels/bf16_bits.hpp`, pinned by the registered `bf16_bits_test`. |
| `kernels/fused_gr.hpp` | 6,788 | The only definitions of its declarations were `kernels/fused_gr.cu`, which was dropped from `BUILD.txt` and is not in the folder. `fused_gr_*` appears in no other file here; Inkling 2's stream mix is `ink_mix` (`model/inkling2.cu`). Root twin: `include/hyper/kernels/fused_gr.hpp`. |

### 8b. Test-only GDN files (2)

| file | bytes | evidence |
| --- | ---: | --- |
| `tests/host/gdn_mma_control_test.cpp` | 2,778 | Identical to the registered root copy (`dev/CMakeLists.txt:1896-1897`, `hyper_gdn_mma_control_test`) except the banner and its include line. Nothing here builds this copy. |
| `tests/model/gdn_mma_control.hpp` | 985 | Sole includer was the copy above; identical to the root header except one banner line. |

`kernels/gdn_mma.hpp` and `tests/tools/gdn_mma_state_test.cpp` stay: the first is
included by `kernels/kernels.cu`, the second is a manual tool.

### 8c. Unregistered draft test (1)

| file | bytes | evidence |
| --- | ---: | --- |
| `tests/host/draft_race_test.cpp` | 4,753 | No target in `dev/CMakeLists.txt` names it for any arch. The copy is byte-identical to `arch/qwen4/tests/host/draft_race_test.cpp` except the banner, so no fact is lost. It needs a model file and a card, and no lane runs it. |

### 8d. Kernel-test copies (13)

Each is byte-identical to the registered root `src/hyper/<name>` except the
banner and its include line, and both check the same fact. `dev/CMakeLists.txt`
names the root copy, not this one.

| file | root twin and target |
| --- | --- |
| `tests/kernels/attend_test.cu` | `src/hyper/attend_test.cu`, `hyper_attend_test` |
| `tests/kernels/fattn_test.cu` | `src/hyper/fattn_test.cu`, `hyper_fattn_test` |
| `tests/kernels/fdec128_test.cu` | `src/hyper/fdec128_test.cu`, `hyper_fdec128_test` |
| `tests/kernels/fwht_test.cu` | `src/hyper/fwht_test.cu`, `hyper_fwht_test` |
| `tests/kernels/gdn_mma_test.cu` | `src/hyper/gdn_mma_test.cu`, `hyper_gdn_mma_test` |
| `tests/kernels/gemm_small_test.cu` | `src/hyper/gemm_small_test.cu`, `hyper_gemm_small_test` |
| `tests/kernels/kv_q8_test.cpp` | `src/hyper/kv_q8_test.cpp`, `hyper_kv_q8_test` |
| `tests/kernels/mmq_tiles_test.cu` | `src/hyper/mmq_tiles_test.cu`, `hyper_mmq_tiles_test` |
| `tests/kernels/mxfp4_test.cu` | `src/hyper/mxfp4_test.cu`, `hyper_mxfp4_test` |
| `tests/kernels/norm_q8_test.cu` | `src/hyper/norm_q8_test.cu`, `hyper_norm_q8_test` |
| `tests/kernels/route_test.cu` | `src/hyper/route_test.cu`, `hyper_route_test` |
| `tests/kernels/sink_attend_test.cu` | `src/hyper/sink_attend_test.cu`, `hyper_sink_attend_test` |
| `tests/kernels/store_rot_test.cu` | `src/hyper/store_rot_test.cu`, `hyper_store_rot_test` |

`iq1_s_parity_test.cu`, `mmq_fallback_test.cu` and `quant_rows_test.cpp` stay:
the parent registers them from *these* paths, per engine
(`dev/CMakeLists.txt:2286-2360`).

## 9. Uncertain classification

| file | reason |
| --- | --- |
| `kernels/mmq_nvfp4_halves.cu` | Inkling-2-only code path (`INKLING2_NVFP4_HALVES`), but built into `hyper_mmq` in the parent tree, not into this unit. |
| `kernels/mmq.cu` | Shared dispatcher; touches Inkling 2 only through the `nvfp4_halves_*` fork. |
| `runtime/halves_policy.hpp` | Shared policy header with no Inkling 2 symbol. |
| `runtime/engine.cpp`, `runtime/engine.hpp` | Shared host. Trimmed to one family, but still the file that holds the registry. |
| `vision/vision.cpp`, `vision/vision_registry.hpp` | Shared projector switch, now with the Inkling 2 rows only. |
| `tests/host/conversations_test.cpp`, `guesses_test.cpp`, `stage_copy_test.cpp`, `workers_test.cpp` | Copies of registered qwen4 tests; kept here because the parent registers the qwen4 path and these copies are the container's own record. |
