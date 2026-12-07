# FILES

Derived by listing this folder and reading the `add_executable(hyper ...)`
block in `dev/CMakeLists.txt` (starts line 2037, closes line 2050). Nothing here
is invented; counts come from `Get-ChildItem` and `Select-String` on this tree.

Totals: 111 files at the folder root before these notes were written (108 engine
files plus `AGENTS.md`, `ARCHITECTURE.md`, `BENCH.md`), 2,627,590 bytes. Add the
three notes and it is 114.

## 1. Own unit files (Inkling 2)

Verified by grepping `inkling2|Inkling 2|Inkling2|INKLING2` and reading the
match count per file.

| file | bytes | inkling matches | role |
| --- | --- | --- | --- |
| `inkling2.cpp` | 65,769 | 62 | loader, layer compose, host orchestration (`strata::poly`, class `Inkling2` in the header) |
| `inkling2.hpp` | 14,306 | 12 | the unit's interface: `class Inkling2 final : public Engine`, `Ctrl`, `Block`, `Slot`, `DsLayer` |
| `inkling2.cu` | 101,344 | 16 | the unit's card kernels |
| `inkling2_kernels.hpp` | 12,872 | 4 | kernel declarations and argument structs (`InkStates`, `InkPost`, `InkAttn`) |
| `ink_kv_fmt_test.cu` | 19,715 | 3 | the unit's KV-format test, own `main()` at line 228 |

Linked to Inkling 2 but shared, so NOT own unit files (marked uncertain):

| file | inkling matches | why uncertain |
| --- | --- | --- |
| `mmq_nvfp4_halves.cu` | 5 (`INKLING2_NVFP4_HALVES` at 16, 112, 116, 117) | Inkling-2-only fork path, but built into `strata_poly_mmq` (`CMakeLists.txt:2008`), not into `hyper` |
| `mmq.cu` | 1 (comment at 20-21) | poly dispatcher; calls `nvfp4_halves_takes` / `nvfp4_halves_mul` |
| `engine.cpp` | 21 | shared host; holds the family enum, registry rows and factory switch |
| `engine.hpp` | 10 | shared base class; carries the Inkling 2 staging counters and comments |
| `vision.cpp` | 2 (97-98) | shared projector switch; maps `PROJECTOR_TYPE_INKLING2V` |
| `vision_registry.hpp` | 3 (9, 28, 56) | shared registry row `{"inkling2", true, "inkling2v", nullptr}` |

## 2. Other-arch files present (prune candidates)

46 files. None is referenced by `inkling2.cpp`, `inkling2.cu` or
`inkling2.hpp`; the word `gdn` does not appear in any Inkling 2 file.

| family | count | files |
| --- | --- | --- |
| qwen35 | 2 | `qwen35.cpp` 56,342; `qwen35.hpp` 7,871 |
| q35 | 2 | `q35_scratch_arena.hpp` 1,187; `q35_scratch_arena_test.cpp` 4,423 |
| gdn | 5 | `gdn_mma.hpp` 575; `gdn_mma_control.hpp` 901; `gdn_mma_control_test.cpp` 2,774; `gdn_mma_state_test.cpp` 4,791; `gdn_mma_test.cu` 10,488 |
| flint | 2 | `flint.cpp` 32,723; `flint.hpp` 4,690 |
| qwen4 | 35 | `qwen4.cpp` 114,624; `qwen4.hpp` 21,591; `qwen4_attend_flash.cu` 230; `qwen4_attend_flash.cuh` 38,279; `qwen4_attend_flash.hpp` 7,911; `qwen4_attend_flash_test.cu` 23,806; `qwen4_attend_mask.cu` 8,284; `qwen4_attend_mask.hpp` 7,336; `qwen4_attend_mask_test.cu` 22,852; `qwen4_attn_chain.cu` 10,027; `qwen4_attn_chain.hpp` 3,054; `qwen4_gdn.cu` 21,822; `qwen4_gdn.hpp` 5,505; `qwen4_gdn_test.cu` 23,940; `qwen4_hc.cu` 23,644; `qwen4_hc.hpp` 18,342; `qwen4_hc2.cu` 15,609; `qwen4_hc2.hpp` 3,665; `qwen4_kv_fmt_test.cu` 18,962; `qwen4_layout.hpp` 25,739; `qwen4_math.hpp` 3,095; `qwen4_mtp.cu` 1,111; `qwen4_mtp.hpp` 2,107; `qwen4_ple.cpp` 79,344; `qwen4_ple.hpp` 22,022; `qwen4_ple_block.cu` 16,553; `qwen4_ple_block.hpp` 10,576; `qwen4_profile.cpp` 7,919; `qwen4_profile.hpp` 11,952; `qwen4_qsa.cpp` 4,089; `qwen4_qsa.cu` 90,471; `qwen4_qsa.hpp` 25,454; `qwen4_replay.hpp` 2,459; `qwen4_shexp.cu` 9,192; `qwen4_shexp.hpp` 16,676 |

## 3. Engine binary sources

The `add_executable(hyper ...)` block, `dev/CMakeLists.txt:2037-2050`, 29
sources. 27 are in this folder; 2 are outside it (`src/core/`).

| # | source | in this folder |
| --- | --- | --- |
| 1 | `src/hyper/main.cpp` | yes |
| 2 | `src/hyper/engine.cpp` | yes |
| 3 | `src/hyper/qwen35.cpp` | yes (other arch) |
| 4 | `src/hyper/qwen4.cpp` | yes (other arch) |
| 5 | `src/hyper/qwen4_hc.cu` | yes (other arch) |
| 6 | `src/hyper/qwen4_hc2.cu` | yes (other arch) |
| 7 | `src/hyper/qwen4_mtp.cu` | yes (other arch) |
| 8 | `src/hyper/qwen4_ple.cpp` | yes (other arch) |
| 9 | `src/hyper/qwen4_shexp.cu` | yes (other arch) |
| 10 | `src/hyper/qwen4_profile.cpp` | yes (other arch) |
| 11 | `src/hyper/qwen4_ple_block.cu` | yes (other arch) |
| 12 | `src/hyper/qwen4_qsa.cpp` | yes (other arch) |
| 13 | `src/hyper/qwen4_qsa.cu` | yes (other arch) |
| 14 | `src/hyper/qwen4_attend_mask.cu` | yes (other arch) |
| 15 | `src/hyper/qwen4_attend_flash.cu` | yes (other arch) |
| 16 | `src/hyper/qwen4_gdn.cu` | yes (other arch) |
| 17 | `src/hyper/flint.cpp` | yes (other arch) |
| 18 | `src/hyper/inkling2.cpp` | yes (own) |
| 19 | `src/hyper/inkling2.cu` | yes (own) |
| 20 | `src/hyper/dev_log.cpp` | yes (shared) |
| 21 | `src/hyper/dev_env.cpp` | yes (shared) |
| 22 | `src/hyper/dev_steps.cpp` | yes (shared) |
| 23 | `src/hyper/cpu_experts.cpp` | yes (shared) |
| 24 | `src/hyper/kernels.cu` | yes (shared) |
| 25 | `src/hyper/fwht.cu` | yes (shared) |
| 26 | `src/hyper/spill.cpp` | yes (shared) |
| 27 | `src/hyper/vision.cpp` | yes (shared) |
| 28 | `src/core/conversation_memory.cpp` | no |
| 29 | `src/core/conversation_file.cpp` | no |

Present here but not in the target: the headers `engine.hpp`, `main_cli_env.hpp`,
`runtime.hpp`, `conversations.hpp`, `cache_policy.hpp`, `env_policy.hpp`,
`halves_policy.hpp`, `read_policy.hpp`, `stage_plan.hpp`, `stage_copy.hpp`,
`expert_hint.hpp`, `guesses.hpp`, `cpu_pin_list.hpp`, `cpu_experts.hpp`,
`dev_env.hpp`, `dev_log.hpp`, `dev_steps.hpp`, `spill.hpp`, `fattn.hpp`,
`mmq.hpp`, `subsystem_log.hpp`, `vision.hpp`, `vision_registry.hpp`, plus every
test and bench file, plus the other-arch headers.

## 4. Tests and benches present

28 files match `_test.*`, `_bench.*` or `expert_parity.cpp`.

| file | bytes | arch |
| --- | --- | --- |
| `ink_kv_fmt_test.cu` | 19,715 | Inkling 2 |
| `expert_parity.cpp` | 16,726 | shared (poly experts) |
| `attend_test.cu` | 6,212 | shared (fattn) |
| `conversations_test.cpp` | 25,403 | shared |
| `draft_race_test.cpp` | 4,733 | shared |
| `fattn_test.cu` | 22,010 | shared (fattn) |
| `fdec128_test.cu` | 9,922 | shared (fdecode 128) |
| `fwht_test.cu` | 4,403 | shared (fwht) |
| `gemm_small_test.cu` | 2,669 | shared (kernels) |
| `guesses_test.cpp` | 9,967 | shared (spec) |
| `kv_q8_test.cpp` | 11,499 | shared (KV) |
| `mmq_tiles_test.cu` | 8,699 | shared (mmq) |
| `mxfp4_test.cu` | 6,244 | shared (mmq) |
| `norm_q8_test.cu` | 3,210 | shared (kernels) |
| `route_test.cu` | 6,417 | shared (kernels) |
| `sink_attend_test.cu` | 16,535 | shared (fattn) |
| `stage_copy_test.cpp` | 7,229 | shared (staging) |
| `store_rot_test.cu` | 10,070 | shared (kernels) |
| `workers_test.cpp` | 1,519 | shared (spill) |
| `draft_cpu_bench.cpp` | 16,133 | shared, bench (`_bench`) |
| `gdn_mma_control_test.cpp` | 2,774 | qwen4 / gdn |
| `gdn_mma_state_test.cpp` | 4,791 | qwen4 / gdn |
| `gdn_mma_test.cu` | 10,488 | qwen4 / gdn |
| `q35_scratch_arena_test.cpp` | 4,423 | qwen35 |
| `qwen4_attend_flash_test.cu` | 23,806 | qwen4 |
| `qwen4_attend_mask_test.cu` | 22,852 | qwen4 |
| `qwen4_gdn_test.cu` | 23,940 | qwen4 |
| `qwen4_kv_fmt_test.cu` | 18,962 | qwen4 |

28 rows, 28 files: `draft_cpu_bench.cpp` is the only `_bench.*` file, and
`expert_parity.cpp` is the only non-suffixed test entry.

## 5. Deps inventory

`deps/` total: 357 files, 4,896,596 bytes. Matches
`scaffold_deps.py --verify` (`source=357 missing=0 different=0`).

| deps subtree | files | bytes |
| --- | --- | --- |
| `include/strata/artifact` | 4 | 44,069 |
| `include/strata/core` | 52 | 560,752 |
| `include/strata/hip_compat` | 7 | 26,331 |
| `include/strata/hyper` | 2 | 39,278 |
| `include/strata/kernels` | 53 | 276,425 |
| `include/strata/kernels/cpu` | 11 | 54,060 |
| `include/strata/ngram` | 1 | 5,338 |
| `include/strata/plan` | 1 | 9,396 |
| `include/strata/platform` | 6 | 36,569 |
| `include/strata/platform/hip_compat` | 5 | 18,090 |
| `include/strata/prefill` | 9 | 63,792 |
| `include/strata/program` | 8 | 29,699 |
| `include/strata/spec` | 4 | 13,353 |
| `include/` subtotal | 163 | 1,177,152 |
| `src/core` | 25 | 374,146 |
| `src/kernels` | 71 | 1,181,547 |
| `src/kernels/cpu` | 32 | 422,272 |
| `src/kernels/cuda` | 53 | 1,658,355 |
| `src/platform` | 5 | 41,512 |
| `src/prefill` | 1 | 5,874 |
| `src/spec` | 7 | 35,738 |
| `src/` subtotal | 194 | 3,719,444 |

`deps/src` holds the copy of `src/kernels`, `src/platform`, `src/core`,
`src/spec` and `src/prefill`. It also holds `src/kernels/cuda`, which is not in
the brief's list but is present in the source tree and was copied with it.

## 6. Uncertain classification

| file | reason |
| --- | --- |
| `mmq_nvfp4_halves.cu` | Inkling-2-only code path (`INKLING2_NVFP4_HALVES`) but built into `strata_poly_mmq`, not into `hyper`. Own-file for the arch, shared-file for the build. |
| `mmq.cu` | Poly dispatcher, shared. Touches Inkling 2 only through the `nvfp4_halves_*` fork at `mmq.cu:20-25, 85, 186-189`. |
| `halves_policy.hpp` | Shared policy header; its comments cite Qwen4 (`:6`, `:32`) and it is named "halves" like the Inkling 2 fork, but it holds no Inkling 2 symbol. |
| `engine.cpp`, `engine.hpp` | Shared host. They must stay here because the unit compiles against `Engine`, but they contain all four arches' registry rows. Splitting them is blast-radius work, not a file move. |
| `vision.cpp`, `vision_registry.hpp` | Shared projector switch with one Inkling 2 row (`inkling2v`). |
| `deps/src/kernels/cuda` | Present in `deps/` but not named in the brief's layout list. |
| `src/core/conversation_memory.cpp`, `src/core/conversation_file.cpp` | Named in `add_executable(hyper)` but live outside this folder; they are counted under `deps/src/core` as copies. |
