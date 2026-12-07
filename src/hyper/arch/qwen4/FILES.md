# File inventory

Derived by listing the folder and reading `dev/CMakeLists.txt`. Line numbers
are the lines in `dev/CMakeLists.txt` where the file name appears.

Folder root holds 111 files: 35 own Qwen4 files, 11 other-arch files, 23 other
tests and benches, 39 shared engine files, 3 documents. Plus `deps/` below.

## 1. Own unit files (Qwen4)

Every file below exists in the folder and is either in the `hyper` target or
included by a file that is. `hyper` block: `add_executable(hyper ...)` at
`dev/CMakeLists.txt:2037-2050`.

| file | kind | built into hyper | other reference |
| --- | --- | --- | --- |
| qwen4.cpp | loader and layers | yes (2038) | included by main.cpp:17 chain |
| qwen4.hpp | unit header | header | included by engine.cpp:15, qwen4.cpp:11 |
| qwen4_hc.cu | kernels | yes (2038) | qwen4_hc_fused_test (529) |
| qwen4_hc.hpp | header | header | included by qwen4.cpp:15, qwen4_hc2.hpp:28 |
| qwen4_hc2.cu | kernels | yes (2038) | qwen4_hc2_test (541) |
| qwen4_hc2.hpp | header | header | included by qwen4.cpp:16 |
| qwen4_mtp.cu | block-40 kernels | yes (2038) | - |
| qwen4_mtp.hpp | header | header | included by qwen4.cpp:18 |
| qwen4_ple.cpp | PLE reader | yes (2038) | qwen4_ple_test (2365) |
| qwen4_ple.hpp | header | header | included by qwen4.hpp:49, main.cpp:17 |
| qwen4_ple_block.cu | kernels | yes (2041) | qwen4_ple_block_batch_test (2423) |
| qwen4_ple_block.hpp | header | header | included by qwen4.cpp:20 |
| qwen4_qsa.cpp | QSA selection | yes (2041) | qwen4_qsa_test (2392) |
| qwen4_qsa.cu | QSA kernels | yes (2041) | qwen4_qsa_gpu_test (2404) |
| qwen4_qsa.hpp | header | header | included by qwen4.hpp:50 |
| qwen4_attend_mask.cu | sparse attention | yes (2042) | qwen4_attend_mask_test (2375) |
| qwen4_attend_mask.hpp | header | header | included by qwen4.cpp:21 |
| qwen4_attend_flash.cu | tiled attention | yes (2042) | qwen4_attend_flash_test (2385) |
| qwen4_attend_flash.cuh | device header | header | included by qwen4_attend_flash.cu:3 |
| qwen4_attend_flash.hpp | header | header | included by qwen4.cpp:22 |
| qwen4_gdn.cu | gated-delta-net kernels | yes (2042) | qwen4_gdn_test (2462) |
| qwen4_gdn.hpp | header | header | included by qwen4.cpp:14 |
| qwen4_layout.hpp | geometry tables | header | included by qwen4.hpp:48 |
| qwen4_math.hpp | host arithmetic | header | included by qwen4.cpp:17, qwen4_gdn.cu:26 |
| qwen4_profile.cpp | profiler | yes (2040) | - |
| qwen4_profile.hpp | header | header | included by qwen4.cpp:24 |
| qwen4_replay.hpp | replay rule | header | included by qwen4.hpp:51 |
| qwen4_shexp.cu | shared-expert kernels | yes (2039) | - |
| qwen4_shexp.hpp | header | header | included by qwen4.cpp:19 |
| qwen4_attn_chain.cu | fused attention chain | NO | UNCERTAIN, see 6 |
| qwen4_attn_chain.hpp | header | header | included only by qwen4_attn_chain.cu:6 |
| qwen4_attend_flash_test.cu | test | test target (2385) | - |
| qwen4_attend_mask_test.cu | test | test target (2375) | - |
| qwen4_gdn_test.cu | test | test target (2462) | - |
| qwen4_kv_fmt_test.cu | test | test target (2498) | - |

Own file check: 35 `qwen4*` files exist. 34 are reachable from a compiled
target (directly or through a header that is). 1 is not: `qwen4_attn_chain.cu`
and its header.

`mxfp4_test.cu` is NOT listed as own: see 6.

## 2. Other-arch files present (prune candidates)

These belong to Qwen3.6, Flint or Inkling 2. They compile into `hyper`, so
they are also blast-radius carriers, but they are not Qwen4's to own.

| file | arch | notes |
| --- | --- | --- |
| qwen35.cpp | Qwen3.6 | `hyper` (2037) |
| qwen35.hpp | Qwen3.6 | included by engine.cpp:14 |
| q35_scratch_arena.hpp | Qwen3.6 | included by qwen35.cpp:5 |
| q35_scratch_arena_test.cpp | Qwen3.6 | poly_q35_scratch_arena_test |
| flint.cpp | Flint | `hyper` (2043) |
| flint.hpp | Flint | included by engine.cpp:10 |
| inkling2.cpp | Inkling 2 | `hyper` (2043) |
| inkling2.cu | Inkling 2 | `hyper` (2044) |
| inkling2.hpp | Inkling 2 | included by engine.cpp:11 |
| inkling2_kernels.hpp | Inkling 2 | included by inkling2.cpp:8, inkling2.cu:8 |
| ink_kv_fmt_test.cu | Inkling 2 | poly_ink_kv_fmt_test |

Prune scope: 11 files. Removing them would require the registry and the
`hyper` target to stop naming them, which is not this container's job.

## 3. Engine binary sources

The exact file list of `add_executable(hyper ...)`, `dev/CMakeLists.txt:2037-2050`.
29 files.

| source | in this folder |
| --- | --- |
| src/hyper/main.cpp | yes |
| src/hyper/engine.cpp | yes |
| src/hyper/qwen35.cpp | yes |
| src/hyper/qwen4.cpp | yes |
| src/hyper/qwen4_hc.cu | yes |
| src/hyper/qwen4_hc2.cu | yes |
| src/hyper/qwen4_mtp.cu | yes |
| src/hyper/qwen4_ple.cpp | yes |
| src/hyper/qwen4_shexp.cu | yes |
| src/hyper/qwen4_profile.cpp | yes |
| src/hyper/qwen4_ple_block.cu | yes |
| src/hyper/qwen4_qsa.cpp | yes |
| src/hyper/qwen4_qsa.cu | yes |
| src/hyper/qwen4_attend_mask.cu | yes |
| src/hyper/qwen4_attend_flash.cu | yes |
| src/hyper/qwen4_gdn.cu | yes |
| src/hyper/flint.cpp | yes |
| src/hyper/inkling2.cpp | yes |
| src/hyper/inkling2.cu | yes |
| src/hyper/dev_log.cpp | yes |
| src/hyper/dev_env.cpp | yes |
| src/hyper/dev_steps.cpp | yes |
| src/hyper/cpu_experts.cpp | yes |
| src/hyper/kernels.cu | yes |
| src/hyper/fwht.cu | yes |
| src/hyper/spill.cpp | yes |
| src/hyper/vision.cpp | yes |
| src/core/conversation_memory.cpp | NO, stays external (dev/src/core) |
| src/core/conversation_file.cpp | NO, stays external (dev/src/core) |

27 of 29 binary sources are in the container. The two `src/core` files are not
copied: they are the conversation store of the shared layer.

## 4. Tests and benches present

28 files (4 of them also counted as own Qwen4 files). All 28 have a CMake
target; none is orphaned.

| file | target |
| --- | --- |
| attend_test.cu | poly_attend_test |
| conversations_test.cpp | glm_conversations_test |
| draft_cpu_bench.cpp | poly_draft_cpu_bench |
| draft_race_test.cpp | poly_draft_race_test |
| expert_parity.cpp | poly_expert_parity |
| fattn_test.cu | poly_fattn_test |
| fdec128_test.cu | poly_fdec128_test |
| fwht_test.cu | poly_fwht_test |
| gdn_mma_control_test.cpp | poly_gdn_mma_control_test |
| gdn_mma_state_test.cpp | poly_gdn_mma_state_test |
| gdn_mma_test.cu | poly_gdn_mma_test |
| gemm_small_test.cu | poly_gemm_small_test |
| guesses_test.cpp | poly_guesses_test |
| ink_kv_fmt_test.cu | poly_ink_kv_fmt_test |
| kv_q8_test.cpp | poly_kv_q8_test |
| mmq_tiles_test.cu | poly_mmq_tiles_test |
| mxfp4_test.cu | poly_mxfp4_test |
| norm_q8_test.cu | poly_norm_q8_test |
| q35_scratch_arena_test.cpp | poly_q35_scratch_arena_test |
| qwen4_attend_flash_test.cu | qwen4_attend_flash_test |
| qwen4_attend_mask_test.cu | qwen4_attend_mask_test |
| qwen4_gdn_test.cu | qwen4_gdn_test |
| qwen4_kv_fmt_test.cu | qwen4_kv_fmt_test |
| route_test.cu | poly_route_test |
| sink_attend_test.cu | poly_sink_attend_test |
| stage_copy_test.cpp | poly_stream_stage_test |
| store_rot_test.cu | poly_store_rot_test |
| workers_test.cpp | poly_workers_test |

Note: `guesses_test.cpp` links `src/spec/draft_policy.cpp`, which is outside
this folder.

## 5. Deps inventory

357 files, 4,896,596 bytes. Verify: `deps OK source=357 missing=0 different=0`.

| subtree | files | bytes |
| --- | --- | --- |
| deps/include (total) | 163 | 1,177,152 |
| deps/src (total) | 194 | 3,719,444 |
| deps/src/kernels | 156 | 3,262,174 |
| deps/src/core | 25 | 374,146 |
| deps/src/spec | 7 | 35,738 |
| deps/src/platform | 5 | 41,512 |
| deps/src/prefill | 1 | 5,874 |

`deps/include` by `strata` subtree:

| subtree | files | bytes |
| --- | --- | --- |
| strata/kernels | 64 | 330,485 |
| strata/core | 52 | 560,752 |
| strata/platform | 11 | 54,659 |
| strata/prefill | 9 | 63,792 |
| strata/program | 8 | 29,699 |
| strata/hip_compat | 7 | 26,331 |
| strata/artifact | 4 | 44,069 |
| strata/spec | 4 | 13,353 |
| strata/hyper | 2 | 39,278 |
| strata/ngram | 1 | 5,338 |
| strata/plan | 1 | 9,396 |
| deps/src/kernels/cpu | (in src/kernels) | - |
| deps/src/kernels/cuda | (in src/kernels) | - |

`deps/src/kernels/cuda` holds 53 files: 47 `.cu` sources, 5 `.cuh` tile
headers (`gdn_mma.cuh`, `gdn_mma_helpers.cuh`, `q8_1_il.cuh`, `s26_tsum.cuh`,
`slots.cuh`) and 1 `.json` provenance file. `deps/src/kernels/cpu` holds 32
files, 422,272 bytes. They are in `deps/src`,
not in `deps/include`, so a quoted include such as `"common.cuh"` resolves only
through a compiler include path. The llama.cpp tile headers `common.cuh`,
`mmq.cuh`, `quantize.cuh`, `cp-async.cuh`, `mma.cuh`, `fattn-common.cuh` and
`fattn-swizzle.cuh` are not in `deps/` at all; they come from the external
llama.cpp checkout. See ISOLATION.md.

## 6. Uncertain classification

| file | reason |
| --- | --- |
| qwen4_attn_chain.cu | Qwen4 by name and content, but no `add_executable` or `target_sources` names it, and no compiled file includes its header. Its test `tests/core/qwen4_attn_chain_test.cu` is also not in CMake. Compiles nowhere today. Kept in the folder as own work-in-progress. |
| qwen4_attn_chain.hpp | Same: included only by qwen4_attn_chain.cu, which nothing builds. |
| mxfp4_test.cu | Registered as `poly_mxfp4_test` (2289). Tests the generic MXFP4 (type 39) product in `strata::kernels::native_mmvq()` against ggml's dequantizer. It names no Qwen4 symbol and includes no Qwen4 header, so it is a shared kernel test, not a Qwen4 unit test. Left as shared, not own. |

## Rest: shared engine snapshot (39 files, for the record)

cache_policy.hpp, conversations.hpp, cpu_experts.cpp, cpu_experts.hpp,
cpu_pin_list.hpp, dev_env.cpp, dev_env.hpp, dev_log.cpp, dev_log.hpp,
dev_steps.cpp, dev_steps.hpp, engine.cpp, engine.hpp, env_policy.hpp,
expert_hint.hpp, fattn.cu, fattn.hpp, fattn_mma.cuh, fwht.cu, gdn_mma.hpp,
gdn_mma_control.hpp, halves_policy.hpp, kernels.cu, main.cpp, main_cli_env.hpp,
mmq.cu, mmq.hpp, mmq_nvfp4.cu, mmq_nvfp4_halves.cu, read_policy.hpp,
runtime.hpp, spill.cpp, spill.hpp, stage_copy.hpp, stage_plan.hpp,
subsystem_log.hpp, vision.cpp, vision.hpp, vision_registry.hpp.

Plus AGENTS.md, ARCHITECTURE.md, BENCH.md.
