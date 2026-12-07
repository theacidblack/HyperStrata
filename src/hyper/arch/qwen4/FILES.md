# FILES

Inventory of `dev/src/hyper/arch/qwen4` after the trim of 2026-12-07. Every row
was derived by listing this folder; counts were taken on 2026-12-07.

Totals: 103 files at the folder root, 2,318,475 bytes, plus `deps/` (359 files,
4,949,772 bytes). The 103 are 33 own Qwen4 files, 62 shared engine files, 7
documents and `CMakeLists.txt`. Of the 95 engine files, 26 are tests or benches
(4 own, 22 shared).

## 1. Own unit files (Qwen4)

| file | bytes | role |
| --- | ---: | --- |
| `qwen4.cpp` | 114,624 | loader, geometry, trunk, output rows |
| `qwen4.hpp` | 21,591 | the unit's interface |
| `qwen4_layout.hpp` | 25,739 | shape tables and refusals |
| `qwen4_math.hpp` | 3,095 | the GDN host rule |
| `qwen4_hc.cu` | 23,644 | hyper-connection kernels |
| `qwen4_hc.hpp` | 18,342 | hyper-connection declarations |
| `qwen4_hc2.cu` | 15,609 | the second hyper-connection pass |
| `qwen4_hc2.hpp` | 3,665 | its declarations |
| `qwen4_ple.cpp` | 79,344 | PLE reader |
| `qwen4_ple.hpp` | 22,022 | PLE declarations |
| `qwen4_ple_block.cu` | 16,553 | the batched PLE block |
| `qwen4_ple_block.hpp` | 10,576 | its declarations |
| `qwen4_qsa.cpp` | 4,089 | QSA host oracle |
| `qwen4_qsa.cu` | 90,471 | QSA device kernels |
| `qwen4_qsa.hpp` | 25,454 | QSA declarations |
| `qwen4_attend_mask.cu` | 8,284 | sparse attention mask |
| `qwen4_attend_mask.hpp` | 7,336 | its declarations |
| `qwen4_attend_flash.cu` | 230 | tiled attention launcher |
| `qwen4_attend_flash.cuh` | 38,279 | the tile device code |
| `qwen4_attend_flash.hpp` | 7,911 | its declarations |
| `qwen4_gdn.cu` | 21,822 | the fused GDN step |
| `qwen4_gdn.hpp` | 5,505 | its declarations |
| `qwen4_mtp.cu` | 1,111 | MTP packing |
| `qwen4_mtp.hpp` | 2,107 | its declarations |
| `qwen4_shexp.cu` | 9,192 | shared-expert kernel |
| `qwen4_shexp.hpp` | 16,676 | its declarations |
| `qwen4_profile.cpp` | 7,919 | prefill profiler |
| `qwen4_profile.hpp` | 11,952 | its declarations |
| `qwen4_replay.hpp` | 2,459 | replay rule |
| `qwen4_gdn_test.cu` | 23,940 | the fused GDN test |
| `qwen4_attend_mask_test.cu` | 22,852 | the sparse mask test |
| `qwen4_attend_flash_test.cu` | 23,806 | the tiled attention test |
| `qwen4_kv_fmt_test.cu` | 18,962 | the KV format test |

`qwen4_attn_chain.cu` and its header were deleted on 2026-12-07: nothing in this
folder included the header and no target compiled the source. The unregistered
test `tests/core/qwen4_attn_chain_test.cu` is outside this folder and is not
counted here.

## 2. Files removed by the trim

11 files, all other-arch:

| file | arch |
| --- | --- |
| `qwen35.cpp`, `qwen35.hpp` | Qwen3.6 |
| `q35_scratch_arena.hpp`, `q35_scratch_arena_test.cpp` | Qwen3.6 |
| `flint.cpp`, `flint.hpp` | Flint |
| `inkling2.cpp`, `inkling2.cu`, `inkling2.hpp`, `inkling2_kernels.hpp`, `ink_kv_fmt_test.cu` | Inkling 2 |

## 3. Engine binary sources

The engine entry point is `main.cpp`; the unit is `qwen4.cpp` plus its `_cu`,
`_cpp` and header helpers. `CMakeLists.txt` here lists 14 shared TUs, 14 Qwen4
TUs and the headers, and builds them as `hs_qwen4_unit`.

| group | sources |
| --- | --- |
| host | `main.cpp`, `engine.cpp` |
| own Qwen4 | `qwen4.cpp`, `qwen4_ple.cpp`, `qwen4_profile.cpp`, `qwen4_qsa.cpp`, `qwen4_attend_flash.cu`, `qwen4_attend_mask.cu`, `qwen4_gdn.cu`, `qwen4_hc.cu`, `qwen4_hc2.cu`, `qwen4_mtp.cu`, `qwen4_ple_block.cu`, `qwen4_qsa.cu`, `qwen4_shexp.cu` |
| shared TUs | `dev_log.cpp`, `dev_env.cpp`, `dev_steps.cpp`, `cpu_experts.cpp`, `kernels.cu`, `fwht.cu`, `spill.cpp`, `vision.cpp`, `mmq.cu`, `mmq_nvfp4.cu`, `mmq_nvfp4_halves.cu`, `fattn.cu` |

Not in the folder: `src/core/conversation_memory.cpp` and
`src/core/conversation_file.cpp`. Their `deps/` copies exist but are not
compiled; a linking executable needs them.

## 4. Tests, benches and the parity tool

26 files. All have a parent target; none is orphaned.

| file | target |
| --- | --- |
| `attend_test.cu` | `poly_attend_test` |
| `conversations_test.cpp` | `glm_conversations_test` |
| `draft_cpu_bench.cpp` | `poly_draft_cpu_bench` |
| `draft_race_test.cpp` | `poly_draft_race_test` |
| `expert_parity.cpp` | `poly_expert_parity` |
| `fattn_test.cu` | `poly_fattn_test` |
| `fdec128_test.cu` | `poly_fdec128_test` |
| `fwht_test.cu` | `poly_fwht_test` |
| `gdn_mma_control_test.cpp` | `poly_gdn_mma_control_test` |
| `gdn_mma_state_test.cpp` | `poly_gdn_mma_state_test` |
| `gdn_mma_test.cu` | `poly_gdn_mma_test` |
| `gemm_small_test.cu` | `poly_gemm_small_test` |
| `guesses_test.cpp` | `poly_guesses_test` |
| `kv_q8_test.cpp` | `poly_kv_q8_test` |
| `mmq_tiles_test.cu` | `poly_mmq_tiles_test` |
| `mxfp4_test.cu` | `poly_mxfp4_test` |
| `norm_q8_test.cu` | `poly_norm_q8_test` |
| `qwen4_attend_flash_test.cu` | `qwen4_attend_flash_test` |
| `qwen4_attend_mask_test.cu` | `qwen4_attend_mask_test` |
| `qwen4_gdn_test.cu` | `qwen4_gdn_test` |
| `qwen4_kv_fmt_test.cu` | `qwen4_kv_fmt_test` |
| `route_test.cu` | `poly_route_test` |
| `sink_attend_test.cu` | `poly_sink_attend_test` |
| `stage_copy_test.cpp` | `poly_stream_stage_test` |
| `store_rot_test.cu` | `poly_store_rot_test` |
| `workers_test.cpp` | `poly_workers_test` |

`guesses_test.cpp` links `src/spec/draft_policy.cpp`, which is outside this
folder.

## 5. Deps inventory

`deps/` holds 359 files, 4,949,772 bytes. That is 2 more than the 357-file
figure the first scaffold recorded: `src/ngram/ple_reader.cpp` and its test were added on purpose.
`deps/` is an inert snapshot of the shared layer: no file under it is compiled
here, and its `include/` directory sits last on the unit's include path, after
the live `${CMAKE_SOURCE_DIR}/include`, so it is never authoritative.

| subtree | files |
| --- | ---: |
| `deps/include/strata` (artifact, core, hip_compat, hyper, kernels, ngram, plan, platform, prefill, program, spec) | 163 |
| `deps/src/core` | 25 |
| `deps/src/kernels` (with `cpu` and `cuda`) | 156 |
| `deps/src/ngram` | 1 |
| `deps/src/platform` | 5 |
| `deps/src/prefill` | 1 |
| `deps/src/spec` | 7 |

The llama.cpp tile headers (`common.cuh`, `mmq.cuh`, `quantize.cuh`,
`cp-async.cuh`, `mma.cuh`, `fattn-common.cuh`, `fattn-swizzle.cuh`) and
`ggml.h`, `ggml-cpu.h`, `gguf.h`, `llama.h`, the clip/mtmd headers are not in
`deps/`. They come from the pinned llama.cpp checkout.

## 6. Shared engine files kept (62)

40 non-test files: `cache_policy.hpp`, `conversations.hpp`, `cpu_experts.cpp`,
`cpu_experts.hpp`, `cpu_pin_list.hpp`, `dev_env.cpp`, `dev_env.hpp`,
`dev_log.cpp`, `dev_log.hpp`, `dev_steps.cpp`, `dev_steps.hpp`, `engine.cpp`,
`engine.hpp`, `env_policy.hpp`, `expert_hint.hpp`, `fattn.cu`, `fattn.hpp`,
`fattn_mma.cuh`, `fwht.cu`, `gdn_mma.hpp`, `gdn_mma_control.hpp`,
`guesses.hpp`, `halves_policy.hpp`, `kernels.cu`, `main.cpp`,
`main_cli_env.hpp`, `mmq.cu`, `mmq.hpp`, `mmq_nvfp4.cu`,
`mmq_nvfp4_halves.cu`, `read_policy.hpp`, `runtime.hpp`, `spill.cpp`,
`spill.hpp`, `stage_copy.hpp`, `stage_plan.hpp`, `subsystem_log.hpp`,
`vision.cpp`, `vision.hpp`, `vision_registry.hpp`.

Plus the 22 shared tests and benches listed in section 4.

## 7. Note on `mxfp4_test.cu`

Registered as `poly_mxfp4_test`. It tests the generic MXFP4 (type 39) product in
`strata::kernels::native_mmvq()` against ggml's dequantizer. It names no Qwen4
symbol, so it stays a shared kernel test, not a unit test.
