# FILES

Inventory of `src/hyper/arch/qwen4`, wave 2 (2026-12-07), byte counts refreshed
after the wave-3 return. Every row and every count below was derived by listing
this folder; no number here is carried over from an earlier page.

Totals: **130 files, 2,873,141 bytes**. That is 129 source and document files
plus `BUILD.txt`. The 129 are 35 compiled sources, 83 headers (`.hpp`/`.cuh`)
and 11 Markdown documents.

There is no `CMakeLists.txt` in this folder: the parent builds the engine as the
`hyper_qwen4` library from the generated wrappers in
`src/hyper/shell/gen/qwen4/`, and `BUILD.txt` is the authoritative source list.

The 21 test and bench files are 19 registered against this folder, one manual
tool with no target (`tests/engines/qwen4/tools/gdn_mma_state_test.cpp`) and one hand-run
harness with no target (`tests/engines/qwen4/manual/draft_race_test.cpp`).

There is no `fattn*` file here. `kernels/mmq.hpp` is the full MMQ facade, not a
forwarding stub.

## runtime/ (18)

| file | bytes | role |
| --- | ---: | --- |
| `main.cpp` | 156,020 | the engine entry point and CLI |
| `engine.cpp` | 481,003 | the engine host shared by the unit |
| `engine.hpp` | 104,951 | the engine interface |
| `runtime.hpp` | 10,200 | what the engine's sources share |
| `main_cli_env.hpp` | 3,651 | the host parser's environment-flag helper |
| `cpu_pin_list.hpp` | 5,956 | the host parser's CPU pin list helper |
| `env_policy.hpp` | 1,036 | switches that are on unless the user says off |
| `halves_policy.hpp` | 1,520 | when the window's two halves may run |
| `read_policy.hpp` | 1,368 | how a prompt read keeps its residual rows |
| `draft_sync.hpp` | 1,779 | when a guess may skip cover()'s drain (arm, off by default) |
| `router_ahead.hpp` | 2,176 | the router lookahead's refusal, with the reason |
| `dev_env.cpp` | 17,100 | the startup storybook gather and formatter |
| `dev_env.hpp` | 4,914 | the startup storybook |
| `dev_log.cpp` | 6,412 | the developer metrics line, formatting half |
| `dev_log.hpp` | 4,843 | the developer metrics line |
| `dev_steps.cpp` | 1,671 | the decode step histogram's one line |
| `dev_steps.hpp` | 931 | the decode step histogram |
| `subsystem_log.hpp` | 2,105 | the subsystem labels that never share |

## model/ (7)

| file | bytes | role |
| --- | ---: | --- |
| `qwen4.cpp` | 115,973 | loader, geometry, trunk, output rows |
| `qwen4_layout.hpp` | 30,648 | shape tables and refusals |
| `qwen4_math.hpp` | 3,100 | the GDN host rule |
| `qwen4_meta.hpp` | 6,878 | the metadata keys a missing value must not silently replace |
| `qwen4_profile.cpp` | 7,927 | the event half of the prefill profile |
| `qwen4_profile.hpp` | 11,952 | the prefill profile: stages, counters, report |
| `qwen4_replay.hpp` | 2,461 | the replay rule |

## hyper_connections/ (4)

| file | bytes | role |
| --- | ---: | --- |
| `qwen4_hc.cu` | 23,177 | hyper-connection kernels |
| `qwen4_hc.hpp` | 19,500 | hyper-connection declarations |
| `qwen4_hc2.cu` | 15,624 | the second hyper-connection pass |
| `qwen4_hc2.hpp` | 3,680 | its declarations |

## ple/ (4)

| file | bytes | role |
| --- | ---: | --- |
| `qwen4_ple.cpp` | 79,531 | the PLE reader |
| `qwen4_ple.hpp` | 22,020 | PLE declarations |
| `qwen4_ple_block.cu` | 16,554 | the batched PLE block |
| `qwen4_ple_block.hpp` | 10,577 | its declarations |

## attention/ (8)

| file | bytes | role |
| --- | ---: | --- |
| `qwen4_qsa.cpp` | 4,096 | the QSA host oracle |
| `qwen4_qsa.cu` | 90,473 | QSA device kernels |
| `qwen4_qsa.hpp` | 25,452 | QSA declarations |
| `qwen4_attend_mask.cu` | 8,291 | the sparse attention mask |
| `qwen4_attend_mask.hpp` | 7,343 | its declarations |
| `qwen4_attend_flash.cu` | 251 | the tiled attention launcher |
| `qwen4_attend_flash.cuh` | 38,286 | the tile device code |
| `qwen4_attend_flash.hpp` | 7,918 | its declarations |

## gdn/ (2)

| file | bytes | role |
| --- | ---: | --- |
| `qwen4_gdn.cu` | 21,820 | the fused GDN step |
| `qwen4_gdn.hpp` | 5,504 | its declarations |

## experts/ (8)

| file | bytes | role |
| --- | ---: | --- |
| `cpu_experts.cpp` | 25,072 | routed experts on the CPU from GGUF bytes |
| `cpu_experts.hpp` | 6,861 | its declarations |
| `expert_hint.hpp` | 18,869 | which experts are used together, and which follow which |
| `qwen4_row_table.hpp` | 2,304 | one rule for a prompt batch's MoE row table, host builder and card builder alike |
| `stage_copy.hpp` | 4,114 | non-overlapping copies into upload-only buffers |
| `stage_plan.hpp` | 3,681 | the staging path's host decisions, apart from its DMA |
| `qwen4_shexp.cu` | 9,577 | the shared-expert kernel |
| `qwen4_shexp.hpp` | 18,363 | its declarations |

## drafter/ (5)

| file | bytes | role |
| --- | ---: | --- |
| `qwen4_mtp.cu` | 1,116 | MTP input packing |
| `qwen4_mtp.hpp` | 2,101 | its declarations |
| `guesses.hpp` | 8,812 | a round's guesses from the draft block |
| `draft_policy.cpp` | 8,404 | the drafter's policy |
| `suffix_drafter.cpp` | 3,600 | the suffix drafter |

## kernels/ (27)

| file | bytes | role |
| --- | ---: | --- |
| `kernels.cu` | 170,033 | the engine's general kernels |
| `kernels.hpp` | 19,725 | its declarations |
| `fwht.cu` | 1,987 | the KV head's Hadamard transform |
| `fwht.hpp` | 3,385 | its declarations |
| `native_mmvq.cu` | 174,888 | the native quantized matrix-vector product |
| `native_mmvq.hpp` | 13,269 | its declarations |
| `iq_kernels.cu` | 248,182 | the i-quant formats' product |
| `iq_kernels.hpp` | 9,322 | its declarations |
| `verify_kernels.cu` | 84,589 | the verify window's kernels and the PDL host calls |
| `verify_kernels.hpp` | 16,152 | its declarations |
| `mmq.cu` | 11,191 | llama.cpp's quantized matrix products |
| `mmq.hpp` | 3,009 | the full MMQ facade (not a stub) |
| `mmq_tile.hpp` | 2,183 | the tile rule of `mul_mat_q_switch_J()` |
| `mmq_nvfp4.cu` | 1,951 | NVFP4 tiles with 8-bit activations |
| `mmq_nvfp4_halves.cu` | 15,784 | NVFP4 prompt products as fp16 halves |
| `gdn_mma.cu` | 20,994 | this engine's own GDN MMA kernel and host adapter |
| `gdn_mma.cuh` | 1,000 | its argument struct and device declarations |
| `gdn_mma_helpers.cuh` | 6,568 | the ldmatrix/swizzle helpers the kernel uses |
| `gdn_mma_policy.hpp` | 1,124 | host-only arch/shape/schedule rules |
| `gdn_mma.hpp` | 2,670 | opt-in CUDA GDN prefill: the GDN MMA args and the fused step |
| `q8_1_il.cuh` | 3,892 | the interleaved q8_1 activation copy |
| `q8_1_finite.hpp` | 1,681 | the q8_1 block's scale and sum, kept finite |
| `slots.cuh` | 847 | a slots launch's matrix/column/output layout |
| `s26_tsum.cuh` | 3,156 | several warp sums at once |
| `dp4a.hpp` | 2,910 | the two instructions Pascal (sm_60) does not have |
| `pdl.hpp` | 5,359 | programmatic dependent launch for the verify chain |
| `gfx_arch.hpp` | 2,211 | which AMD architecture names the matrix-core code |

## cache/ (4)

| file | bytes | role |
| --- | ---: | --- |
| `conversations.hpp` | 33,751 | the conversations a server has read |
| `spill.cpp` | 8,548 | cache spill |
| `spill.hpp` | 2,442 | memory for what the conversation cache keeps |
| `cache_policy.hpp` | 734 | the conversation cache's defaults |

## platform/ (6)

| file | bytes | role |
| --- | ---: | --- |
| `device.cu` | 10,190 | the CUDA side of the runtime core |
| `gpu_lane.cpp` | 7,813 | the GPU lane table |
| `memory.cpp` | 13,596 | platform memory |
| `memory.hpp` | 5,447 | keeping a large host region resident |
| `cpu_relax.hpp` | 926 | a pause for a spin loop, on every CPU this engine builds for |
| `utf8_path.hpp` | 4,453 | open a path that arrives as UTF-8 |

## vision/ (3)

| file | bytes | role |
| --- | ---: | --- |
| `vision.cpp` | 13,044 | the in-engine image encoder |
| `vision.hpp` | 1,919 | the image encoder's declarations |
| `vision_registry.hpp` | 2,602 | which architectures read pictures |

## core/ (15)

| file | bytes | role |
| --- | ---: | --- |
| `batch_finish.hpp` | 1,187 | why a batch slot's answer ends with the token just produced |
| `batch_rows.hpp` | 2,147 | the row layout of a batch window |
| `device.hpp` | 6,320 | the device arena and the runtime's device facts |
| `emulate.hpp` | 1,669 | `HYPER_EMULATE_CC`: another GPU generation's paths, tests only |
| `expert_policy.hpp` | 69,330 | the adaptive expert-cache policy |
| `expert_prefetch.hpp` | 10,028 | the in-flight book for a predicted copy |
| `family_split.hpp` | 1,073 | whether this engine's family may place layers on more than one card |
| `geometry.hpp` | 4,466 | the shape this engine's kernels are compiled for |
| `gpu_lane.hpp` | 4,431 | the compute lanes this engine has code for |
| `gpu_tier.hpp` | 5,057 | which kernel tier each supported lane may run |
| `hold_quota.hpp` | 3,273 | the working-set minimum a RAM hold raises |
| `logit_guard.hpp` | 1,836 | when a logits row cannot be sampled from |
| `sm75_series.hpp` | 2,297 | the Turing 7.5 kernel series, one opt-in switch |
| `tail_policy.hpp` | 3,285 | when an expert outside VRAM may be left out of a call |
| `window_budget.hpp` | 5,862 | a speculative window's scratch arithmetic |

## artifact/ (3)

| file | bytes | role |
| --- | ---: | --- |
| `gguf_reader.hpp` | 23,327 | the GGUF reader |
| `gguf_split.hpp` | 2,473 | the shards of a split model |
| `model_family.hpp` | 507 | the family tag (`Unknown` only) |

## spec/ (2)

| file | bytes | role |
| --- | ---: | --- |
| `draft_policy.hpp` | 4,138 | per verify round: the MTP window or a lookup window |
| `suffix_drafter.hpp` | 2,613 | the suffix-lookup drafter, no weights and no GPU |

## shell/ (1)

| file | bytes | role |
| --- | ---: | --- |
| `prelude.hpp` | 4,683 | the shared global-scope prelude the generated wrappers include |

## Root (2)

| file | bytes | role |
| --- | ---: | --- |
| `qwen4.hpp` | 22,043 | the unit's interface; stays at the engine root |
| `BUILD.txt` | 1,160 | the 35 compiled sources, in wrapper order |

## Compiled sources (35)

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
| `kernels/` | 0 | 9 |
| `cache/` | 1 | 0 |
| `platform/` | 2 | 1 |
| `vision/` | 1 | 0 |
| total | 16 | 19 |

## Tests, benches and tools (19)

| path | bytes | role |
| --- | ---: | --- |
| `tests/engines/qwen4/model/qwen4_attend_mask_test.cu` | 22,831 | live: `qwen4_attend_mask_test` |
| `tests/engines/qwen4/model/qwen4_attend_flash_test.cu` | 23,751 | live: `qwen4_attend_flash_test` |
| `tests/engines/qwen4/model/qwen4_gdn_test.cu` | 23,952 | live: `qwen4_gdn_test` |
| `tests/engines/qwen4/model/qwen4_kv_fmt_test.cu` | 18,966 | live: `qwen4_kv_fmt_test` |
| `tests/engines/qwen4/model/qwen4_metadata_test.cpp` | 9,238 | live: `qwen4_meta_test` |
| `tests/engines/qwen4/model/qwen4_route_card_test.cpp` | 8,491 | live: `qwen4_qwen4_route_card_test` |
| `tests/engines/qwen4/model/qwen4_profile_decode_test.cpp` | 7,112 | live: `qwen4_profile_decode_test` |
| `tests/engines/qwen4/model/qwen4_row_table_test.cpp` | 13,151 | live: `qwen4_qwen4_row_table_test` |
| `tests/engines/qwen4/kernels/quant_rows_test.cpp` | 10,738 | live: `qwen4_quant_rows_test` |
| `tests/engines/qwen4/kernels/mmq_tile_test.cpp` | 2,915 | live: `qwen4_mmq_tile_test` |
| `tests/engines/qwen4/kernels/iq1s_parity_test.cu` | 7,259 | live: `qwen4_iq1s_parity_test` |
| `tests/engines/qwen4/kernels/mmvq_splitk_parity_test.cu` | 9,821 | live: `qwen4_mmvq_splitk_parity_test` |
| `tests/engines/qwen4/host/conversations_test.cpp` | 25,972 | live: `glm_conversations_test` |
| `tests/engines/qwen4/host/guesses_test.cpp` | 10,212 | live: `hyper_guesses_test` |
| `tests/engines/qwen4/host/stage_copy_test.cpp` | 7,311 | live: `hyper_stream_stage_test` |
| `tests/engines/qwen4/host/workers_test.cpp` | 1,580 | live: `hyper_workers_test` |
| `tests/engines/qwen4/host/nextn_optional_test.cpp` | 3,661 | live: `qwen4_nextn_optional_test` |
| `tests/engines/qwen4/tools/draft_cpu_bench.cpp` | 16,539 | live: `hyper_draft_cpu_bench` |
| `tests/engines/qwen4/tools/expert_parity.cpp` | 16,753 | live: `hyper_expert_parity` |
| `tests/engines/qwen4/tools/gdn_mma_state_test.cpp` | 4,791 | manual tool: takes a model and a prompt, no target |
| `tests/engines/qwen4/manual/draft_race_test.cpp` | 4,852 | hand-run harness: needs a model and a card, no target |

19 live, 1 manual tool, 1 hand-run harness (21 total).

`tests/engines/qwen4/host/guesses_test.cpp` links `src/spec/draft_policy.cpp`, which is outside
this folder.

## Documents (11)

`AGENTS.md`, `ARCHITECTURE.md`, `BENCH.md`, `FILES.md`, `GAP.md`, `ISOLATION.md`,
`MODEL.md`, `PROVENANCE.md`, `README.md`, `SUPPORT.md`, `TODO.md`.

## Build metadata

`BUILD.txt` (35 sources: 16 C++ and 19 CUDA). The parent builds them as the
`hyper_qwen4` library through the generated wrappers; this folder carries no
CMake target of its own.

## Removed in wave 2 (2026-12-07)

18 files, 137,785 bytes, all provably unreachable from `BUILD.txt`, from this
folder's include graph, from `dev/CMakeLists.txt` and from the test scripts.
Fourteen were dead test copies and four were headers nothing in the folder
included any more.
