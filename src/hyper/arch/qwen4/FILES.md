# FILES

Inventory of `src/hyper/arch/qwen4` after the module reorganisation of
2026-12-07. Every row was derived by listing this folder.

Totals: 162 files, from a listing on 2026-12-07 after the GDN MMA copy and the
`fused_gr.cu` removal. That is 160 source and document files plus `BUILD.txt`
and `CMakeLists.txt`. The 160 are 36 CUDA sources, 31 C++ sources, 83 headers
(`.hpp`/`.cuh`) and 10 Markdown documents. `BUILD.txt` is the authoritative list
and holds 35 compiled sources (16 C++ and 19 CUDA); the remaining sources are
the 26 test/bench copies.

The 26 test/bench copies are 10 live (registered against this folder), 16
that are not live: 14 dead copies of `src/hyper/*` tests whose parent
targets still compile the flat copy, and 2 orphans with no target at all.

There is no `fattn*` file here. `kernels/mmq.hpp` is the full MMQ facade,
not a forwarding stub.

## runtime/

| file | bytes | role |
| --- | ---: | --- |
| `main.cpp` | 153,941 | the engine entry point and CLI |
| `engine.cpp` | 470,316 | the engine host shared by the unit |
| `engine.hpp` | 103,505 | the engine interface |
| `runtime.hpp` | 10,550 | state the engine's sources share |
| `main_cli_env.hpp` | 3,653 | the host parser's environment-flag helper |
| `cpu_pin_list.hpp` | 5,958 | the host parser's CPU pin list helper |
| `env_policy.hpp` | 1,051 | switches that are on unless the user says off |
| `halves_policy.hpp` | 1,537 | when the window's two halves may run |
| `read_policy.hpp` | 1,383 | how a prompt read keeps its residual rows |
| `dev_env.cpp` | 16,923 | the startup storybook gather and formatter |
| `dev_env.hpp` | 4,935 | the startup storybook |
| `dev_log.cpp` | 6,427 | the developer metrics line, formatting half |
| `dev_log.hpp` | 4,860 | the developer metrics line |
| `dev_steps.cpp` | 1,685 | the decode step histogram's one line |
| `dev_steps.hpp` | 946 | the decode step histogram |
| `subsystem_log.hpp` | 2,123 | the subsystem labels that never share |

## model/

| file | bytes | role |
| --- | ---: | --- |
| `qwen4.cpp` | 114,747 | loader, geometry, trunk, output rows |
| `qwen4_layout.hpp` | 25,756 | shape tables and refusals |
| `qwen4_math.hpp` | 3,112 | the GDN host rule |
| `qwen4_replay.hpp` | 2,476 | the replay rule |
| `qwen4_profile.cpp` | 7,944 | the event half of the prefill profile |
| `qwen4_profile.hpp` | 11,969 | the prefill profile: stages, counters, report |

## hyper_connections/

| file | bytes | role |
| --- | ---: | --- |
| `qwen4_hc.cu` | 23,673 | hyper-connection kernels |
| `qwen4_hc.hpp` | 18,371 | hyper-connection declarations |
| `qwen4_hc2.cu` | 15,638 | the second hyper-connection pass |
| `qwen4_hc2.hpp` | 3,694 | its declarations |

## ple/

| file | bytes | role |
| --- | ---: | --- |
| `qwen4_ple.cpp` | 79,359 | the PLE reader |
| `qwen4_ple.hpp` | 22,045 | PLE declarations |
| `qwen4_ple_block.cu` | 16,568 | the batched PLE block |
| `qwen4_ple_block.hpp` | 10,591 | its declarations |

## attention/

| file | bytes | role |
| --- | ---: | --- |
| `qwen4_qsa.cpp` | 4,110 | the QSA host oracle |
| `qwen4_qsa.cu` | 90,492 | QSA device kernels |
| `qwen4_qsa.hpp` | 25,475 | QSA declarations |
| `qwen4_attend_mask.cu` | 8,305 | the sparse attention mask |
| `qwen4_attend_mask.hpp` | 7,357 | its declarations |
| `qwen4_attend_flash.cu` | 251 | the tiled attention launcher |
| `qwen4_attend_flash.cuh` | 38,300 | the tile device code |
| `qwen4_attend_flash.hpp` | 7,932 | its declarations |

## gdn/

| file | bytes | role |
| --- | ---: | --- |
| `qwen4_gdn.cu` | 21,843 | the fused GDN step |
| `qwen4_gdn.hpp` | 5,520 | its declarations |

## experts/

| file | bytes | role |
| --- | ---: | --- |
| `cpu_experts.cpp` | 24,592 | routed experts on the CPU from GGUF bytes |
| `cpu_experts.hpp` | 6,876 | its declarations |
| `expert_hint.hpp` | 18,883 | which experts are used together |
| `stage_copy.hpp` | 4,128 | non-overlapping copies into upload-only buffers |
| `stage_plan.hpp` | 3,697 | the staging path's host decisions |
| `qwen4_shexp.cu` | 9,211 | the shared-expert kernel |
| `qwen4_shexp.hpp` | 16,695 | its declarations |

## drafter/

| file | bytes | role |
| --- | ---: | --- |
| `qwen4_mtp.cu` | 1,130 | MTP input packing |
| `qwen4_mtp.hpp` | 2,126 | its declarations |
| `guesses.hpp` | 8,681 | a round's guesses from the draft block |
| `draft_policy.cpp` | 8,236 | the drafter's policy |
| `suffix_drafter.cpp` | 3,512 | the suffix drafter |

## kernels/

| file | bytes | role |
| --- | ---: | --- |
| `kernels.cu` | 254,295 | the engine's general kernels |
| `fwht.cu` | 1,951 | the KV head's Hadamard transform |
| `native_mmvq.cu` | 170,351 | the native quantized matrix-vector product |
| `mmq.cu` | 9,250 | llama.cpp's quantized matrix products |
| `mmq.hpp` | 2,754 | the full MMQ facade (not a stub) |
| `mmq_nvfp4.cu` | 1,928 | NVFP4 tiles with 8-bit activations |
| `mmq_nvfp4_halves.cu` | 15,817 | NVFP4 prompt products as fp16 halves |
| `gdn_mma.cu` | 20,994 | this engine's own GDN MMA kernel and host adapter |
| `gdn_mma.cuh` | 1,000 | its argument struct and device declarations |
| `gdn_mma_helpers.cuh` | 6,568 | the ldmatrix/swizzle helpers the kernel uses |
| `gdn_mma_policy.hpp` | 1,124 | host-only arch/shape/schedule rules |
| `gdn_mma.hpp` | 2,670 | opt-in CUDA GDN prefill: the GDN MMA args and the fused step |
| `gdn_mma_control.hpp` | 901 | the GDN opt-in lifecycle |
| `q8_1_il.cuh` | 3,802 | the interleaved q8_1 activation copy |
| `slots.cuh` | 831 | a slots launch's matrix/column/output layout |
| `s26_tsum.cuh` | 3,159 | several warp sums at once |

## cache/

| file | bytes | role |
| --- | ---: | --- |
| `conversations.hpp` | 33,802 | the conversations a server has read |
| `spill.cpp` | 8,463 | cache spill |
| `spill.hpp` | 2,464 | memory for what the conversation cache keeps |
| `cache_policy.hpp` | 749 | the conversation cache's defaults |

## platform/

| file | bytes | role |
| --- | ---: | --- |
| `device.cu` | 19,701 | the CUDA side of the runtime core |
| `gpu_lane.cpp` | 7,675 | the GPU lane table |
| `memory.cpp` | 13,181 | platform memory |

## vision/

| file | bytes | role |
| --- | ---: | --- |
| `vision.cpp` | 13,077 | the in-engine image encoder |
| `vision.hpp` | 1,936 | the image encoder's declarations |
| `vision_registry.hpp` | 2,616 | which architectures read pictures |

## Root

| file | bytes | role |
| --- | ---: | --- |
| `qwen4.hpp` | 21,636 | the unit's interface; stays at the engine root |

## Compiled sources (33)

| module | C++ | CUDA |
| --- | ---: | ---: |
| `runtime/` | 5 | 0 |
| `model/` | 2 | 0 |
| `hyper_connections/` | 0 | 2 |
| `ple/` | 1 | 1 |
| `attention/` | 1 | 3 |
| `gdn/` | 0 | 1 |
| `experts/` | 1 | 1 |
| `drafter/` | 2 | 1 |
| `kernels/` | 0 | 7 |
| `cache/` | 1 | 0 |
| `platform/` | 2 | 1 |
| `vision/` | 1 | 0 |
| total | 16 | 17 |

## Tests, benches and tools

Wave 2026-12-07b added three files after the totals above were counted: `kernels/mmq_tile.hpp`
(the MMQ tile rule), `tests/kernels/iq1s_parity_test.cu` and `tests/kernels/mmq_tile_test.cpp`.
Both tests need a parent target; neither is registered yet.

| path | bytes | role |
| --- | ---: | --- |
| `tests/model/qwen4_attend_mask_test.cu` | 22,885 | live: `qwen4_attend_mask_test` |
| `tests/model/qwen4_attend_flash_test.cu` | 23,849 | live: `qwen4_attend_flash_test` |
| `tests/model/qwen4_gdn_test.cu` | 23,981 | live: `qwen4_gdn_test` |
| `tests/model/qwen4_kv_fmt_test.cu` | 18,985 | live: `qwen4_kv_fmt_test` |
| `tests/kernels/attend_test.cu` | 6,237 | dead copy: parent builds `src/hyper/attend_test.cu` |
| `tests/kernels/fattn_test.cu` | 22,035 | dead copy: parent builds `src/hyper/fattn_test.cu` |
| `tests/kernels/fdec128_test.cu` | 9,947 | dead copy: parent builds `src/hyper/fdec128_test.cu` |
| `tests/kernels/fwht_test.cu` | 4,428 | dead copy: parent builds `src/hyper/fwht_test.cu` |
| `tests/kernels/gdn_mma_test.cu` | 10,505 | dead copy: parent builds `src/hyper/gdn_mma_test.cu` |
| `tests/kernels/gemm_small_test.cu` | 2,694 | dead copy: parent builds `src/hyper/gemm_small_test.cu` |
| `tests/kernels/kv_q8_test.cpp` | 11,524 | dead copy: parent builds `src/hyper/kv_q8_test.cpp` |
| `tests/kernels/mmq_tiles_test.cu` | 8,732 | dead copy: parent builds `src/hyper/mmq_tiles_test.cu` |
| `tests/kernels/mxfp4_test.cu` | 6,269 | dead copy: parent builds `src/hyper/mxfp4_test.cu` |
| `tests/kernels/norm_q8_test.cu` | 3,235 | dead copy: parent builds `src/hyper/norm_q8_test.cu` |
| `tests/kernels/route_test.cu` | 6,442 | dead copy: parent builds `src/hyper/route_test.cu` |
| `tests/kernels/sink_attend_test.cu` | 16,560 | dead copy: parent builds `src/hyper/sink_attend_test.cu` |
| `tests/kernels/store_rot_test.cu` | 10,095 | dead copy: parent builds `src/hyper/store_rot_test.cu` |
| `tests/host/conversations_test.cpp` | 25,431 | live: `glm_conversations_test` |
| `tests/host/draft_race_test.cpp` | 4,763 | orphan: no target |
| `tests/host/gdn_mma_control_test.cpp` | 2,782 | dead copy: parent builds `src/hyper/gdn_mma_control_test.cpp` |
| `tests/host/guesses_test.cpp` | 9,997 | live: `hyper_guesses_test` |
| `tests/host/stage_copy_test.cpp` | 7,237 | live: `hyper_stream_stage_test` |
| `tests/host/workers_test.cpp` | 1,549 | live: `hyper_workers_test` |
| `tests/tools/draft_cpu_bench.cpp` | 16,141 | live: `hyper_draft_cpu_bench` |
| `tests/tools/expert_parity.cpp` | 16,765 | live: `hyper_expert_parity` |
| `tests/tools/gdn_mma_state_test.cpp` | 4,799 | orphan: no target |

10 live, 14 dead copies of `src/hyper/*` tests, 2 orphans (26 total).

`tests/host/guesses_test.cpp` links `src/spec/draft_policy.cpp`, which is
outside this folder.

## Documents

`AGENTS.md`, `ARCHITECTURE.md`, `BENCH.md`, `FILES.md`, `GAP.md`,
`ISOLATION.md`, `PROVENANCE.md`, `README.md`, `TODO.md`.

## Build metadata

`BUILD.txt` (33 sources) and `CMakeLists.txt` (a partial manual target;
the parent builds through the generated wrappers).

## Note on `tests/kernels/mxfp4_test.cu`

Registered as `hyper_mxfp4_test` from the flat `src/hyper/` copy. It tests
the generic MXFP4 (type 39) product in `hyper::kernels::native_mmvq()`
against ggml's dequantizer. It names no Qwen4 symbol, so it stays a shared
kernel test, not a unit test.
