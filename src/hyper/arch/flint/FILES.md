# FILES - Flint container inventory

Derived by listing this folder and reading the `add_executable(hyper ...)` block in
`dev/CMakeLists.txt` (lines 2037-2050). Nothing here is guessed.

Totals at snapshot time: 111 files at the folder root (108 copied engine sources plus
`AGENTS.md`, `ARCHITECTURE.md`, `BENCH.md`), plus 357 files under `deps/`.

## 1. Own unit files (Flint)

The seven files named for this scaffold, each checked for existence and for a reference
from this container or from the CMake build.

| file                | exists | referenced by                                                    | verdict |
| ------------------- | ------ | ---------------------------------------------------------------- | ------- |
| `flint.cpp`         | yes    | `add_executable(hyper ...)` line 2043; also `poly_draft_race_test` 2184, `poly_gdn_mma_state_test` 2024 | own |
| `flint.hpp`         | yes    | included by `flint.cpp:3` and `engine.cpp:10`; a header, so no CMake entry | own |
| `sink_attend_test.cu` | yes  | `poly_sink_attend_test` line 2247 (run by hand, no `add_test`)     | own (Flint heads, sinks, window ring) |
| `store_rot_test.cu` | yes    | `poly_store_rot_test` line 2229, `add_test` 2234                  | shared: `--kv-rotate` is used by all four units |
| `fwht.cu`           | yes    | `add_executable(hyper ...)` line 2048; also tests 2222, 2229, 2239, 2193, 2030 | shared kernel, not Flint-only |
| `fwht_test.cu`      | yes    | `poly_fwht_test` line 2222, `add_test` 2226                       | shared test |
| `halves_policy.hpp` | yes    | included only by `engine.cpp:5`; no CMake entry                   | not referenced by the Flint unit; engine-level shared header |

Notes on the three that are not Flint-only:

- `fwht.cu` and `fwht_test.cu` implement the KV Hadamard transform. `flint.cpp`, `kernels.cu`,
  `inkling2.cpp`, `inkling2.cu` and `qwen35.cpp` all call `fwht_*`, so the file cannot move
  under Flint alone without forking it first.
- `store_rot_test.cu` exercises the `--kv-rotate` store and gate paths. `flint.cpp`,
  `qwen35.cpp`, `inkling2.cpp` and `qwen4.cpp` all read `kv_rotate`.
- `halves_policy.hpp` is header-only window policy consumed by `engine.cpp`, the shared engine
  translation unit, not by `flint.cpp`. Today it is a shared file.

There is no dedicated Flint unit test in this folder. The only Flint-specific test artifact
is `sink_attend_test.cu`, and it is a manual hardware check.

## 2. Other-arch files present (prune candidates)

49 files in this folder belong to the other three units. They are here because the snapshot
copied the whole flat `src/hyper` tree. They are not Flint's and are prune candidates.

Pattern groups: `qwen35*`, `q35*`, `gdn*`, `inkling2*`, `ink*`, `qwen4*`.

| group      | files |
| ---------- | ----- |
| `qwen35*`  | `qwen35.cpp`, `qwen35.hpp` |
| `q35*`     | `q35_scratch_arena.hpp`, `q35_scratch_arena_test.cpp` |
| `gdn*`     | `gdn_mma.hpp`, `gdn_mma_control.hpp`, `gdn_mma_control_test.cpp`, `gdn_mma_state_test.cpp`, `gdn_mma_test.cu` |
| `inkling2*`| `inkling2.cpp`, `inkling2.cu`, `inkling2.hpp`, `inkling2_kernels.hpp` |
| `ink*`     | `ink_kv_fmt_test.cu` |
| `qwen4*`   | `qwen4.cpp`, `qwen4.hpp`, `qwen4_attend_flash.cu`, `qwen4_attend_flash.cuh`, `qwen4_attend_flash.hpp`, `qwen4_attend_flash_test.cu`, `qwen4_attend_mask.cu`, `qwen4_attend_mask.hpp`, `qwen4_attend_mask_test.cu`, `qwen4_attn_chain.cu`, `qwen4_attn_chain.hpp`, `qwen4_gdn.cu`, `qwen4_gdn.hpp`, `qwen4_gdn_test.cu`, `qwen4_hc.cu`, `qwen4_hc.hpp`, `qwen4_hc2.cu`, `qwen4_hc2.hpp`, `qwen4_kv_fmt_test.cu`, `qwen4_layout.hpp`, `qwen4_math.hpp`, `qwen4_mtp.cu`, `qwen4_mtp.hpp`, `qwen4_ple.cpp`, `qwen4_ple.hpp`, `qwen4_ple_block.cu`, `qwen4_ple_block.hpp`, `qwen4_profile.cpp`, `qwen4_profile.hpp`, `qwen4_qsa.cpp`, `qwen4_qsa.cu`, `qwen4_qsa.hpp`, `qwen4_replay.hpp`, `qwen4_shexp.cu`, `qwen4_shexp.hpp` |

Counts: `qwen35*` 2, `q35*` 2, `gdn*` 5, `inkling2*` 4, `ink*` 1, `qwen4*` 35. Total 49.

`gdn*` and `q35*` do not carry a family prefix, but they are not Flint: `gdn_mma` is the
gated-delta-net MMA shared with Qwen4, and `q35_scratch_arena` is the Qwen3.6 scratch arena.

## 3. Engine binary sources

The exact 29 entries of `add_executable(hyper ...)` in `dev/CMakeLists.txt`, lines 2037-2050:

| # | source | in this folder |
| - | ------ | -------------- |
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
| 17 | `src/hyper/flint.cpp` | yes (own) |
| 18 | `src/hyper/inkling2.cpp` | yes (other arch) |
| 19 | `src/hyper/inkling2.cu` | yes (other arch) |
| 20 | `src/hyper/dev_log.cpp` | yes |
| 21 | `src/hyper/dev_env.cpp` | yes |
| 22 | `src/hyper/dev_steps.cpp` | yes |
| 23 | `src/hyper/cpu_experts.cpp` | yes |
| 24 | `src/hyper/kernels.cu` | yes |
| 25 | `src/hyper/fwht.cu` | yes |
| 26 | `src/hyper/spill.cpp` | yes |
| 27 | `src/hyper/vision.cpp` | yes |
| 28 | `src/core/conversation_memory.cpp` | no - `deps/src/core/conversation_memory.cpp` |
| 29 | `src/core/conversation_file.cpp` | no - `deps/src/core/conversation_file.cpp` |

Only one of the 29 is Flint's own unit: `flint.cpp`. The headers the binary needs
(`engine.hpp`, `flint.hpp`) come in through includes, not through the source list.

## 4. Tests and benches present

28 files match `_test.*`, `_bench.*` or `expert_parity.cpp`.

| file | owner |
| ---- | ----- |
| `attend_test.cu` | shared attention kernel check |
| `conversations_test.cpp` | shared conversation store |
| `draft_cpu_bench.cpp` | shared drafter bench |
| `draft_race_test.cpp` | shared drafter race check |
| `expert_parity.cpp` | shared expert parity |
| `fattn_test.cu` | shared flash-attention kernel check |
| `fdec128_test.cu` | shared decode kernel check (128-value head) |
| `fwht_test.cu` | shared Hadamard check |
| `gdn_mma_control_test.cpp` | other arch (gdn) |
| `gdn_mma_state_test.cpp` | other arch (gdn) |
| `gdn_mma_test.cu` | other arch (gdn) |
| `gemm_small_test.cu` | shared small-GEMM check |
| `guesses_test.cpp` | shared draft guesses |
| `ink_kv_fmt_test.cu` | other arch (Inkling 2) |
| `kv_q8_test.cpp` | shared KV q8_0 check |
| `mmq_tiles_test.cu` | shared MMQ tile check |
| `mxfp4_test.cu` | shared MXFP4 check |
| `norm_q8_test.cu` | shared norm/Q8_1 check |
| `q35_scratch_arena_test.cpp` | other arch (Qwen3.6) |
| `qwen4_attend_flash_test.cu` | other arch (Qwen4) |
| `qwen4_attend_mask_test.cu` | other arch (Qwen4) |
| `qwen4_gdn_test.cu` | other arch (Qwen4) |
| `qwen4_kv_fmt_test.cu` | other arch (Qwen4) |
| `route_test.cu` | shared router check |
| `sink_attend_test.cu` | Flint (manual hardware check) |
| `stage_copy_test.cpp` | shared staging copy |
| `store_rot_test.cu` | shared `--kv-rotate`, run by every arch |
| `workers_test.cpp` | shared worker pool |

There is no `_bench.*` file at the root other than `draft_cpu_bench.cpp`.

## 5. Deps inventory

Each subtree is a byte-identical copy of the matching `dev/` tree.

| deps subtree | files | bytes |
| ------------ | ----: | ----: |
| `deps/include/strata` | 163 | 1,177,152 |
| `deps/src/core` | 25 | 374,146 |
| `deps/src/kernels` | 156 | 3,262,174 |
| `deps/src/platform` | 5 | 41,512 |
| `deps/src/prefill` | 1 | 5,874 |
| `deps/src/spec` | 7 | 35,738 |
| **total** | **357** | **4,896,596** |

`scaffold_deps.py --verify` reported: `flint: deps OK source=357 missing=0 different=0`.

## 6. Uncertain classification

Files this inventory could not assign to exactly one owner, with the reason:

| file | why it is uncertain |
| ---- | ------------------- |
| `halves_policy.hpp` | listed as an own file, but no Flint file includes it; only the shared `engine.cpp:5` does. It is engine-level policy today. |
| `fwht.cu`, `fwht_test.cu` | listed as own files, but `flint.cpp`, `kernels.cu`, `inkling2.cpp`, `inkling2.cu` and `qwen35.cpp` all call `fwht_*`. Either fork the file into Flint or keep it shared; today it is shared. |
| `store_rot_test.cu` | `--kv-rotate` is read by all four units, so this test guards shared behaviour, not a Flint trait alone. |
| `kernels.cu`, `fattn.cu`, `fattn_mma.cuh`, `mmq.cu`, `mmq_nvfp4.cu`, `mmq_nvfp4_halves.cu`, `cpu_experts.cpp/.hpp`, `spill.cpp/.hpp`, `vision.cpp/.hpp` | shared engine primitives. No single arch owns them and none is in the "own" list, but none is in the other-arch list either. |
| `engine.cpp`, `engine.hpp`, `main.cpp`, `runtime.hpp`, `main_cli_env.hpp` | host frame and unit interface. Shared by all four units; the blast radius for every change. |
| `conversations.hpp`, `conversations_test.cpp` | conversation store header and test; the store implementation (`.cpp`) is in `deps/src/core`, so this folder holds only the header side. |
| `dev_env.*`, `dev_log.*`, `dev_steps.*`, `expert_hint.hpp`, `guesses.hpp`, `stage_copy.hpp`, `stage_plan.hpp`, `subsystem_log.hpp`, `cache_policy.hpp`, `env_policy.hpp`, `read_policy.hpp`, `cpu_pin_list.hpp` | engine instrumentation, expert cache and staging helpers. Used by more than one arch; no per-arch marker. |
| `gdn_mma*`, `q35_scratch_arena*` | no family in the name, so the prefix filter alone would miss them; content and CMake targets place them with Qwen4 and Qwen3.6. |
| `qwen4_replay.hpp`, `qwen4_math.hpp`, `qwen4_layout.hpp` | headers with no `.cpp` of their own; they are Qwen4's by prefix, but the classifier cannot see a translation unit to confirm usage. |
