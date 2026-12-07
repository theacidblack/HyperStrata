# qwen35 file inventory

Derived by listing this folder and by reading the `add_executable(hyper ...)`
block and the test targets in `dev\CMakeLists.txt`. Nothing here is inferred
from names alone; where a name is ambiguous, the file is in "Uncertain".

Counts at the root: 111 files, of which 108 are engine sources (26 `.cpp`,
34 `.cu`, 2 `.cuh`, 46 `.hpp`); the other three are `AGENTS.md`,
`ARCHITECTURE.md` and `BENCH.md`, written before this audit, which adds
`FILES.md` and `ISOLATION.md`. `README.md` completes the container documents.

## 1. Own unit files (Qwen3.6)

All nine are present. "Referenced from" is the line that pulls the file in.

| file | exists | referenced from | class |
| --- | --- | --- | --- |
| `qwen35.cpp` | yes | `dev\CMakeLists.txt:2037` (`hyper` target); includes `qwen35.hpp` at `qwen35.cpp:3` | unit source |
| `qwen35.hpp` | yes | `qwen35.cpp:3` | unit header |
| `q35_scratch_arena.hpp` | yes | `qwen35.cpp:5` | unit support header |
| `q35_scratch_arena_test.cpp` | yes | `dev\CMakeLists.txt:1889` (`poly_q35_scratch_arena_test`); includes `q35_scratch_arena.hpp:2` | unit test |
| `gdn_mma.hpp` | yes | `qwen35.cpp:14` (inside `#ifdef STRATA_POLY_GDN_MMA`); aliases `strata/kernels/gdn_mma.hpp` | unit support header |
| `gdn_mma_control.hpp` | yes | `qwen35.hpp:11` | unit support header |
| `gdn_mma_control_test.cpp` | yes | `dev\CMakeLists.txt:1887` (`poly_gdn_mma_control_test`); includes `gdn_mma_control.hpp:2` | unit test |
| `gdn_mma_state_test.cpp` | yes | `dev\CMakeLists.txt:2023` (`poly_gdn_mma_state_test`, which also links `qwen35.cpp`) | unit test |
| `gdn_mma_test.cu` | yes | `dev\CMakeLists.txt:2017` (`poly_gdn_mma_test`); includes `gdn_mma.hpp:4` | unit test |

Marked not referenced by the unit: none. The four test files are referenced by
their own CMake targets, not by the unit sources, which is the normal shape for
a test.

## 2. Other-arch files present (prune candidates)

These belong to another unit. They are here only because the snapshot copied the
whole of `src\hyper\`. None of them may be included from Qwen code.

Flint (2):

| file |
| --- |
| `flint.cpp` |
| `flint.hpp` |

Inkling 2 (5):

| file |
| --- |
| `inkling2.cpp` |
| `inkling2.cu` |
| `inkling2.hpp` |
| `inkling2_kernels.hpp` |
| `ink_kv_fmt_test.cu` (name does not match `inkling2*`; see Uncertain) |

Qwen4 (34):

| file | file |
| --- | --- |
| `qwen4.cpp` | `qwen4_hc2.cu` |
| `qwen4.hpp` | `qwen4_hc2.hpp` |
| `qwen4_attend_flash.cu` | `qwen4_kv_fmt_test.cu` |
| `qwen4_attend_flash.cuh` | `qwen4_layout.hpp` |
| `qwen4_attend_flash.hpp` | `qwen4_math.hpp` |
| `qwen4_attend_flash_test.cu` | `qwen4_mtp.cu` |
| `qwen4_attend_mask.cu` | `qwen4_mtp.hpp` |
| `qwen4_attend_mask.hpp` | `qwen4_ple.cpp` |
| `qwen4_attend_mask_test.cu` | `qwen4_ple.hpp` |
| `qwen4_attn_chain.cu` | `qwen4_ple_block.cu` |
| `qwen4_attn_chain.hpp` | `qwen4_ple_block.hpp` |
| `qwen4_gdn.cu` | `qwen4_profile.cpp` |
| `qwen4_gdn.hpp` | `qwen4_profile.hpp` |
| `qwen4_gdn_test.cu` | `qwen4_qsa.cpp` |
| `qwen4_hc.cu` | `qwen4_qsa.cu` |
| `qwen4_hc.hpp` | `qwen4_qsa.hpp` |
| `qwen4_replay.hpp` | `qwen4_shexp.cu` |
| `qwen4_shexp.hpp` | |

Total other-arch files: 41 (2 + 5 + 34).

## 3. Engine binary sources

The exact `add_executable(hyper ...)` list, `dev\CMakeLists.txt:2037-2050`.
It is one target for all four arches and applies to every copy of these files.

| # | path as written in CMake |
| --- | --- |
| 1 | `src/hyper/main.cpp` |
| 2 | `src/hyper/engine.cpp` |
| 3 | `src/hyper/qwen35.cpp` |
| 4 | `src/hyper/qwen4.cpp` |
| 5 | `src/hyper/qwen4_hc.cu` |
| 6 | `src/hyper/qwen4_hc2.cu` |
| 7 | `src/hyper/qwen4_mtp.cu` |
| 8 | `src/hyper/qwen4_ple.cpp` |
| 9 | `src/hyper/qwen4_shexp.cu` |
| 10 | `src/hyper/qwen4_profile.cpp` |
| 11 | `src/hyper/qwen4_ple_block.cu` |
| 12 | `src/hyper/qwen4_qsa.cpp` |
| 13 | `src/hyper/qwen4_qsa.cu` |
| 14 | `src/hyper/qwen4_attend_mask.cu` |
| 15 | `src/hyper/qwen4_attend_flash.cu` |
| 16 | `src/hyper/qwen4_gdn.cu` |
| 17 | `src/hyper/flint.cpp` |
| 18 | `src/hyper/inkling2.cpp` |
| 19 | `src/hyper/inkling2.cu` |
| 20 | `src/hyper/dev_log.cpp` |
| 21 | `src/hyper/dev_env.cpp` |
| 22 | `src/hyper/dev_steps.cpp` |
| 23 | `src/hyper/cpu_experts.cpp` |
| 24 | `src/hyper/kernels.cu` |
| 25 | `src/hyper/fwht.cu` |
| 26 | `src/hyper/spill.cpp` |
| 27 | `src/hyper/vision.cpp` |
| 28 | `src/core/conversation_memory.cpp` |
| 29 | `src/core/conversation_file.cpp` |

29 entries. Only one is Qwen3.6 (`qwen35.cpp`, #3). Three are Qwen4-only
`*.cpp`/`*.cu` files, and `inkling2.cu`, `vision.cpp` and the two `src/core`
files are not at this root at all (`src/core` has its own copy under
`deps\src\core`).

## 4. Tests and benches present

28 files. Names ending `_test.*`, `_bench.*`, plus `expert_parity.cpp`.

| file | belongs to |
| --- | --- |
| `q35_scratch_arena_test.cpp` | this unit |
| `gdn_mma_control_test.cpp` | this unit |
| `gdn_mma_state_test.cpp` | this unit |
| `gdn_mma_test.cu` | this unit |
| `attend_test.cu` | shared (fattn) |
| `fattn_test.cu` | shared (fattn) |
| `fdec128_test.cu` | shared (decode kernel) |
| `fwht_test.cu` | shared (fwht) |
| `gemm_small_test.cu` | shared (kernels) |
| `kv_q8_test.cpp` | shared (KV cache) |
| `mmq_tiles_test.cu` | shared (mmq) |
| `mxfp4_test.cu` | shared (mmq/quant) |
| `norm_q8_test.cu` | shared (norm) |
| `route_test.cu` | shared (MoE routing) |
| `sink_attend_test.cu` | shared (fattn) |
| `store_rot_test.cu` | shared (KV rotation) |
| `conversations_test.cpp` | shared (conversation store) |
| `guesses_test.cpp` | shared (draft guesses) |
| `stage_copy_test.cpp` | shared (stage copy) |
| `workers_test.cpp` | shared (thread pool) |
| `draft_race_test.cpp` | shared (draft/race) |
| `draft_cpu_bench.cpp` | bench, shared |
| `expert_parity.cpp` | parity check, shared |
| `ink_kv_fmt_test.cu` | Inkling 2 |
| `qwen4_attend_flash_test.cu` | Qwen4 |
| `qwen4_attend_mask_test.cu` | Qwen4 |
| `qwen4_gdn_test.cu` | Qwen4 |
| `qwen4_kv_fmt_test.cu` | Qwen4 |

## 5. Deps inventory

`deps\` holds 357 files, 4,896,596 bytes. Verify output: `deps OK source=357
missing=0 different=0`.

| subtree | files | bytes |
| --- | --- | --- |
| `deps\include\` (all under `strata\`; no top-level files) | 163 | 1,177,152 |
| `deps\src\core` | 25 | 374,146 |
| `deps\src\kernels` (71 at top, plus `cpu`, `cuda`) | 156 | 3,262,174 |
| `deps\src\kernels\cpu` | 32 | 422,272 |
| `deps\src\kernels\cuda` | 53 | 1,658,355 |
| `deps\src\platform` | 5 | 41,512 |
| `deps\src\prefill` | 1 | 5,874 |
| `deps\src\spec` | 7 | 35,738 |
| `deps\src` total | 194 | 3,719,444 |
| `deps` total | 357 | 4,896,596 |

`deps\src` and `deps\include` each have no files at their own level; every file
is one level down. The nested `kernels` rows are a breakdown of the row above
them, not extra files.

## 6. Uncertain classification

| file | why it is not placed cleanly |
| --- | --- |
| `ink_kv_fmt_test.cu` | an Inkling 2 test (it includes `inkling2_kernels.hpp:16`), but its name starts `ink_`, so it does not match the `inkling2*` pattern. Listed under Inkling 2 in section 2, and named here because a mechanical `inkling2*` prune would miss it. |
| `gdn_mma_test.cu` | the same file name exists twice: this copy, used by `poly_gdn_mma_test` (`dev\CMakeLists.txt:2017`), and `src\kernels\gdn_mma_test.cu`, used by `gdn_mma_test` (`dev\CMakeLists.txt:1907`). Counted as this unit's test; the two copies are not proven identical here. |
| `gdn_mma.hpp` | this unit's name for a header that is a two-line alias over `strata/kernels/gdn_mma.hpp`. Counted as this unit's support header, but all real declarations are in `deps\include\strata\kernels\gdn_mma.hpp`. |
| `expert_parity.cpp` | a parity tool with a `main()`, no `_test` or `_bench` suffix. Counted as a shared test in section 4 by the explicit instruction, not by its name. |
| `vision.cpp`, `vision_registry.hpp` | shared vision path, but `vision.cpp` is in the `hyper` target while `vision_registry.hpp` is a plain header with one row per arch (Flint, Inkling 2, Qwen4 in it). Classified shared, not Qwen. |
| 58 shared root files | `main.cpp`, `engine.*`, `kernels.cu`, the `dev_*`, `spill`, `vision`, `cpu_experts`, `fattn`, `mmq`, `fwht`, `guesses`, `halves_policy`, `stage_*`, `runtime`, `cache_policy`, `read_policy`, `env_policy`, `subsystem_log`, `expert_hint`, `cpu_pin_list`, `conversations`, `main_cli_env` and the other shared headers: primitives of the one binary, owned by no unit. Not tabulated one by one because nothing about them is ambiguous; they are the shared layer, 108 - 9 own - 41 other-arch = 58. |
