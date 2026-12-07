# FILES

Inventory of `src/hyper/arch/inkling2` after the wave-3 support pass of 2026-12-07.
Every row was derived by listing this folder; no file is invented and no count is
carried over from an earlier tree.

Totals: 95 files on disk. That is 23 compiled sources, 61 headers, 10
documents and `BUILD.txt`; the 5 test sources live under
`tests/engines/inkling2/`. Without `TODO.md` and `BUILD.txt` it is
93 files. Wave 2 deleted 19 files and changed no source content; wave 3 deleted
one more, `artifact/model_family.hpp`, which no source included.

## 1. The tree

| folder | files | what |
| --- | ---: | --- |
| `.` | 12 | `inkling2.hpp`, `BUILD.txt`, 10 documents |
| `runtime/` | 16 | host, CLI, startup storybook, developer log, policies |
| `model/` | 4 | the Inkling 2 unit: loader, card kernels, kernel declarations, metadata defaults |
| `kernels/` | 22 | kernel bodies, mmq facades, IQ and native weight paths, tile helpers |
| `platform/` | 6 | CUDA device, lane table, host memory, path and CPU-relax helpers |
| `experts/` | 5 | CPU experts, staging, expert hint table |
| `cache/` | 4 | conversation store, spill, cache policy |
| `drafter/` | 3 | draft policy, suffix drafter, guesses |
| `vision/` | 3 | in-engine image encoder and registry |
| `core/` | 15 | shared policy headers: expert, geometry, quota, window, lane |
| `artifact/` | 2 | GGUF reader and split |
| `spec/` | 2 | drafter interface headers |
| `shell/` | 1 | `prelude.hpp`, included by every generated wrapper |
| `tests/engines/inkling2/host/` | 1 | the metadata test |
| `tests/engines/inkling2/kernels/` | 3 | quant-row and quant-lane tests |
| `tests/engines/inkling2/model/` | 1 | the KV-format test |

## 2. Own unit files (Inkling 2)

| file | bytes | role |
| --- | ---: | --- |
| `inkling2.hpp` | 14,320 | `class Inkling2 final : public Engine`, `Ctrl`, `Block`, `Slot`, `DsLayer` |
| `model/inkling2.cpp` | 67,605 | loader, geometry, slots, route, layer head and tail, state save and load |
| `model/inkling2.cu` | 103,272 | the unit's card kernels |
| `model/inkling2_kernels.hpp` | 13,054 | kernel declarations and argument structs |
| `tests/engines/inkling2/model/ink_kv_fmt_test.cu` | 20,126 | the unit's KV-format test, own `main()` |

The two arch strings, `inkling2` and `inkling2_loop`, both map to
`Family::kInkling2`; the unit tells them apart by `general.architecture`.

## 3. Compiled sources (23)

`BUILD.txt` is the authoritative list and the order the wrappers are generated
in. `src/hyper/shell/gen/inkling2/` holds exactly 23 wrappers that match it name
for name; the parent builds them as `hyper_inkling2`
(`dev/CMakeLists.txt:2168-2208`).

| group | sources |
| --- | --- |
| `# cpp` (13) | `runtime/main.cpp`, `runtime/engine.cpp`, `model/inkling2.cpp`, `runtime/dev_log.cpp`, `runtime/dev_env.cpp`, `runtime/dev_steps.cpp`, `experts/cpu_experts.cpp`, `cache/spill.cpp`, `vision/vision.cpp`, `platform/gpu_lane.cpp`, `platform/memory.cpp`, `drafter/draft_policy.cpp`, `drafter/suffix_drafter.cpp` |
| `# cu` (10) | `kernels/kernels.cu`, `kernels/fwht.cu`, `model/inkling2.cu`, `kernels/mmq.cu`, `kernels/mmq_nvfp4.cu`, `kernels/mmq_nvfp4_halves.cu`, `kernels/native_mmvq.cu`, `kernels/iq_kernels.cu`, `kernels/verify_kernels.cu`, `platform/device.cu` |

Not in the folder and not in the unit: `src/hyper/host/conversation_memory.cpp` and
`src/hyper/host/conversation_file.cpp`.

## 4. Headers (61)

| module | count | headers |
| --- | ---: | --- |
| `.` | 1 | `inkling2.hpp` |
| `runtime/` | 11 | `engine.hpp`, `runtime.hpp`, `main_cli_env.hpp`, `cpu_pin_list.hpp`, `env_policy.hpp`, `halves_policy.hpp`, `read_policy.hpp`, `dev_env.hpp`, `dev_log.hpp`, `dev_steps.hpp`, `subsystem_log.hpp` |
| `model/` | 2 | `inkling2_kernels.hpp`, `meta_defaults.hpp` |
| `kernels/` | 14 | `kernels.hpp`, `mmq.hpp`, `native_mmvq.hpp`, `iq_kernels.hpp`, `quant_sets.hpp`, `verify_kernels.hpp`, `fwht.hpp`, `dp4a.hpp`, `gfx_arch.hpp`, `pdl.hpp`, `q8_1_finite.hpp`, `q8_1_il.cuh`, `s26_tsum.cuh`, `slots.cuh` |
| `platform/` | 3 | `memory.hpp`, `utf8_path.hpp`, `cpu_relax.hpp` |
| `experts/` | 4 | `cpu_experts.hpp`, `stage_copy.hpp`, `stage_plan.hpp`, `expert_hint.hpp` |
| `cache/` | 3 | `conversations.hpp`, `spill.hpp`, `cache_policy.hpp` |
| `core/` | 15 | `batch_finish.hpp`, `batch_rows.hpp`, `device.hpp`, `emulate.hpp`, `expert_policy.hpp`, `expert_prefetch.hpp`, `family_split.hpp`, `geometry.hpp`, `gpu_lane.hpp`, `gpu_tier.hpp`, `hold_quota.hpp`, `logit_guard.hpp`, `sm75_series.hpp`, `tail_policy.hpp`, `window_budget.hpp` |
| `artifact/` | 2 | `gguf_reader.hpp`, `gguf_split.hpp` |
| `spec/` | 2 | `draft_policy.hpp`, `suffix_drafter.hpp` |
| `drafter/` | 1 | `guesses.hpp` |
| `vision/` | 2 | `vision.hpp`, `vision_registry.hpp` |
| `shell/` | 1 | `prelude.hpp` |

- `mmq.hpp` is the full mmq facade, not a forwarding stub.
- There is no `fattn.hpp` in this folder and no test here includes one.
- `slots.cuh` describes `native_mmvq` matrix slots, not the 48 application slots.

## 5. Tests, benches and tools (5)

All are compiled by their own targets in the parent build, never into the unit.

| file | what it checks | target |
| --- | --- | --- |
| `tests/engines/inkling2/model/ink_kv_fmt_test.cu` | the unit's q4_0, q8_0 and fp16 KV lanes | `hyper_ink_kv_fmt_test` (`add_test`) |
| `tests/engines/inkling2/kernels/quant_rows_test.cpp` | the engine's own quant tables agree on which types have a row, and the one list per role in `kernels/quant_sets.hpp` holds the reviewed ids | `inkling2_quant_rows_test` (`add_test`) |
| `tests/engines/inkling2/kernels/iq1_s_parity_test.cu` | IQ1_S dot against a host dot | `inkling2_iq1_s_parity_test` (`add_test`) |
| `tests/engines/inkling2/kernels/mmq_fallback_test.cu` | Q2_0 (42) has no MMQ row and the fallback answers | `inkling2_mmq_fallback_test` (`add_test`) |
| `tests/engines/inkling2/host/meta_required_test.cpp` | the metadata resolver's refusal text and defaults | `inkling2_meta_test` (`add_test`) |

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

Three orphan headers were deleted; each has a live root twin:
`include/hyper/core/progress.hpp`, `include/hyper/kernels/bf16_bits.hpp` and
`include/hyper/kernels/fused_gr.hpp`.

### 8b. Test-only GDN files (2)

Two test-only GDN files were deleted; nothing here builds either copy. The kernel
wave then removed the last GDN copy from this folder: `kernels/gdn_mma.cu`, its
facade, its two `.cuh` helpers and `kernels/gdn_mma_policy.hpp`, none of which
had a caller or an includer left. GDN is a delta-net state this model has no
layer for.

### 8c. Unregistered draft test (1)

One unregistered draft test was deleted. No target in `dev/CMakeLists.txt` names
it for any arch. The copy was byte-identical to
`tests/engines/qwen4/manual/draft_race_test.cpp` except the banner, so no fact
is lost. It needs a model file and a card, and no lane runs it.

### 8d. Kernel-test copies (13)

Thirteen kernel-test copies were deleted. Each was byte-identical to the
registered original now under `tests/oracle/` except the banner and its include
line, and both check the same fact. `dev/CMakeLists.txt` names the registered
copy, not these.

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
