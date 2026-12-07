# qwen35 file inventory

Derived by listing this folder. Nothing here is inferred from names alone.

86 files: 76 are code (22 compiled sources, 23 test and bench copies, 31 headers),
8 are docs, and `BUILD.txt` + `CMakeLists.txt` make the rest. A local `TODO.md`
is not counted.

The container is one engine root (`src/hyper/arch/qwen35/`) with module folders.
Every basename is unchanged; the wrapper generator names wrappers from the
basename. Includes inside the container are engine-relative (`runtime/engine.hpp`,
`kernels/mmq.hpp`); a file that includes a header in its own folder keeps a bare
name.

## 1. Modules

| dir | code files | what |
| --- | ---: | --- |
| root | 1 | `qwen35.hpp`, the unit's public face |
| `runtime/` | 16 | host frame: entry point, engine, policies, dev lines |
| `model/` | 3 | the Qwen35 unit, the scratch arena, the GDN opt-in control |
| `kernels/` | 15 | CUDA primitives, the MMQ path, the GDN MMA alias |
| `attention/` | 3 | flash attention: launcher, header, MMA kernel |
| `experts/` | 5 | CPU experts and the expert staging path |
| `cache/` | 4 | the conversation cache and its spill store |
| `drafter/` | 3 | drafter policy, suffix drafter, guesses |
| `platform/` | 3 | device, memory, GPU lane |
| `vision/` | 3 | the in-engine image encoder and its registry |
| `tests/model/` | 5 | this unit's GDN, arena and draft tests |
| `tests/kernels/` | 11 | shared kernel tests |
| `tests/attention/` | 4 | shared attention tests |
| `tests/host/` | 7 | shared host tests and benches |

`BUILD.txt` lists the 22 compiled sources. It is the authoritative source list;
`CMakeLists.txt` repeats it for a manual configure and is not added by the parent.

## 2. Unit files (Qwen3.6)

| file | class | pulled in by |
| --- | --- | --- |
| `qwen35.hpp` | unit header, public face | `model/qwen35.cpp:3`, `runtime/engine.cpp:12` |
| `model/qwen35.cpp` | unit source | the unit target |
| `model/q35_scratch_arena.hpp` | per-token scratch arena | `model/qwen35.cpp:5`, `tests/model/q35_scratch_arena_test.cpp` |
| `model/metadata_gates.hpp` | the metadata keys that decide a run: declared context, absent nextn, the draft-only file shape, absent rope width, missing token table, stop ids | `model/qwen35.cpp:6`, `runtime/engine.cpp`, `runtime/main.cpp`, `tests/host/metadata_gates_test.cpp`, `tests/host/draft_file_gate_test.cpp` |
| `model/gdn_mma_control.hpp` | GDN MMA opt-in control | `qwen35.hpp:11` |
| `kernels/gdn_mma.hpp` | the GDN MMA args and adapter declarations, carried here instead of the shared `hyper/kernels/gdn_mma.hpp` | `model/qwen35.cpp` under `HYPER_GDN_MMA`, `kernels/kernels.cu` |
| `kernels/gdn_mma.cu` | the GDN MMA kernel and its host adapter: this engine's own copy | `BUILD.txt` (cu group) |
| `kernels/gdn_mma.cuh`, `kernels/gdn_mma_helpers.cuh` | the GDN MMA argument descriptor and the swizzled ldmatrix helpers: this engine's own copies | `kernels/gdn_mma.cu` |

`tests/model/gdn_mma_test.cu`, `tests/model/gdn_mma_control_test.cpp` and
`tests/model/gdn_mma_state_test.cpp` are this unit's GDN tests.
`tests/attention/sink_attend_test.cu` is a shared attention check written for
Flint's sink logits; it pins no Qwen3.6 trait.

## 3. Runtime frame (16)

| file | class |
| --- | --- |
| `runtime/main.cpp` | the engine entry point: CLI, serve loop, dev lines |
| `runtime/engine.cpp` | what every architecture shares: files, weights, experts, state |
| `runtime/engine.hpp` | the `Engine` interface |
| `runtime/runtime.hpp` | what the engine's sources share and its users do not see |
| `runtime/main_cli_env.hpp` | the CLI's environment-flag helper |
| `runtime/cpu_pin_list.hpp` | the CPU pin list parser |
| `runtime/env_policy.hpp` | switches that are on unless the user says off |
| `runtime/halves_policy.hpp` | when the window's two halves may run |
| `runtime/read_policy.hpp` | how a prompt read keeps its residual rows |
| `runtime/dev_env.cpp`, `.hpp` | the startup storybook |
| `runtime/dev_log.cpp`, `.hpp` | the developer metrics line |
| `runtime/dev_steps.cpp`, `.hpp` | the decode step histogram |
| `runtime/subsystem_log.hpp` | the subsystem labels |

## 4. Kernels, attention, experts, cache, drafter, platform, vision (33)

| file | class |
| --- | --- |
| `kernels/kernels.cu` | `head_norm_rope`, `conv4_silu`, `gdn_step`, the stores, `route_rows` and the rest |
| `kernels/fwht.cu` | the KV head's Hadamard transform |
| `kernels/mmq.cu`, `kernels/mmq.hpp` | llama.cpp's quantized matrix products for the prompt path |
| `kernels/mmq_gate.hpp` | the one gate a batched expert product passes before the tile kernels (header-only) |
| `kernels/mmq_nvfp4.cu`, `kernels/mmq_nvfp4_halves.cu` | the NVFP4 prompt products, W4A8 and the halves lane |
| `kernels/native_mmvq.cu` | the card's own matrix-vector products |
| `kernels/q8_1_il.cuh`, `kernels/s26_tsum.cuh`, `kernels/slots.cuh` | the interleaved q8_1 copy, the batched warp sums, the slots launch layout |
| `kernels/gdn_mma.hpp`, `kernels/gdn_mma.cu` | the GDN MMA adapter header and its kernel |
| `attention/fattn.cu` | the launcher that replaces llama.cpp's `launch_fattn()`, plus `fdec_*` |
| `attention/fattn.hpp` | the prompt-batch attention entry |
| `attention/fattn_mma.cuh` | llama.cpp's flash-attention MMA kernel, MIT, three marked changes |
| `experts/cpu_experts.cpp`, `.hpp` | routed experts computed on the CPU from their GGUF bytes |
| `experts/expert_hint.hpp` | a cheap memory of which experts are used together |
| `experts/stage_copy.hpp` | non-overlapping CPU copies into upload-only buffers |
| `experts/stage_plan.hpp` | the expert staging path's host decisions |
| `cache/conversations.hpp` | the conversations a server has read |
| `cache/spill.cpp`, `.hpp` | memory for what the cache keeps between requests |
| `cache/cache_policy.hpp` | the conversation cache's defaults |
| `drafter/draft_policy.cpp` | the drafter policy unit |
| `drafter/suffix_drafter.cpp` | the repeat lookup that needs no weights |
| `drafter/guesses.hpp` | a round's guesses from the draft block |
| `platform/device.cu` | the CUDA side of the runtime core |
| `platform/memory.cpp` | memory helpers |
| `platform/gpu_lane.cpp` | the lane table |
| `vision/vision.cpp`, `.hpp` | the in-engine image encoder |
| `vision/vision_registry.hpp` | which architectures read pictures |

## 5. Removed from this folder

Every file for the other three families was deleted. None remains:

| family | deleted |
| --- | --- |
| Flint | `flint.cpp`, `flint.hpp` |
| Inkling 2 | `inkling2.cpp`, `inkling2.cu`, `inkling2.hpp`, `inkling2_kernels.hpp`, `ink_kv_fmt_test.cu` |
| Qwen4 | the 35 `qwen4*` files, including `qwen4_ple.*` and the four `qwen4_*_test.cu` |

The code that named those files was trimmed in this copy as well:
`runtime/engine.cpp` now has `enum class Family { kQwen36 }` and one registry row,
`runtime/main.cpp` no longer includes or calls the Qwen4 PLE table. This trim is
local to the copy; the parent builds the copy through `src/hyper/shell/gen/qwen35/`.

## 6. Shared engine sources present

`runtime/main.cpp`, `runtime/engine.cpp`/`.hpp`, `runtime/dev_env.*`,
`runtime/dev_log.*`, `runtime/dev_steps.*`, `experts/cpu_experts.*`,
`runtime/cpu_pin_list.hpp`, `kernels/kernels.cu`, `kernels/fwht.cu`,
`cache/spill.*`, `vision/vision.cpp`/`.hpp`, `vision/vision_registry.hpp`,
`cache/conversations.hpp`, `drafter/guesses.hpp`, `experts/stage_copy.hpp`,
`experts/stage_plan.hpp`, `runtime/runtime.hpp`, `cache/cache_policy.hpp`,
`runtime/read_policy.hpp`, `runtime/env_policy.hpp`, `experts/expert_hint.hpp`,
`runtime/main_cli_env.hpp`, `runtime/subsystem_log.hpp`,
`runtime/halves_policy.hpp`, `attention/fattn.cu`/`.hpp`,
`attention/fattn_mma.cuh`, `kernels/mmq.cu`/`.hpp`, `kernels/mmq_nvfp4.cu`,
`kernels/mmq_nvfp4_halves.cu`.

`kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/mmq*.cu` and
`attention/fattn.cu` are copies of the shared CUDA primitives. In the current
milestone the parent compiles each once, in `hyper_engine` and
`hyper_mmq`; `CMakeLists.txt` here is inert.

## 7. Tests and benches present

23 files: a name ending `_test.*` or `_bench.*`, plus `expert_parity.cpp`.

| file | owner |
| --- | --- |
| `tests/model/q35_scratch_arena_test.cpp` | this unit |
| `tests/model/gdn_mma_control_test.cpp` | this unit |
| `tests/model/gdn_mma_state_test.cpp` | this unit |
| `tests/model/gdn_mma_test.cu` | this unit |
| `tests/model/draft_race_test.cpp` | shared draft |
| `tests/attention/sink_attend_test.cu` | shared check of Flint's sink attention |
| `tests/attention/attend_test.cu`, `fattn_test.cu`, `fdec128_test.cu` | shared attention |
| `tests/kernels/fwht_test.cu`, `gemm_small_test.cu`, `mmq_tiles_test.cu`, `mxfp4_test.cu` | shared kernels |
| `tests/kernels/iq1_s_test.cu` | IQ1_S (19): dequant and product against ggml's row decode, plus slots parity |
| `tests/kernels/mmq_gate_test.cpp` | the batch gate before the tile kernels (`kernels/mmq_gate.hpp`) |
| `tests/kernels/kv_q8_test.cpp`, `store_rot_test.cu`, `norm_q8_test.cu` | shared KV and norm |
| `tests/kernels/route_test.cu`, `tests/host/expert_parity.cpp` | shared MoE routing |
| `tests/host/conversations_test.cpp`, `guesses_test.cpp` | shared store and drafter |
| `tests/host/stage_copy_test.cpp`, `workers_test.cpp` | shared host helpers |
| `tests/host/draft_cpu_bench.cpp` | shared bench |

## 8. Notes

- `gdn_mma*` carries no family prefix. It is the shared GDN MMA path, called
  from `model/qwen35.cpp` and `kernels/kernels.cu`, and is kept in this folder.
- Shared files still name other families in comments: `runtime/engine.cpp`,
  `runtime/engine.hpp`, `kernels/kernels.cu`, `attention/fattn.cu`,
  `runtime/main.cpp`, and a few tests. They are prose, not code paths.
- The staging switches that still run are read by `runtime/engine.cpp` under the
  family-neutral names `HYPER_STAGE_INFO` at 8057, `HYPER_STAGE_LOG` at 8105
  and `HYPER_STAGE_GROUP_MAX` at 8179 and 8183. They are inert for a
  one-family build but still read the environment.
- `vision/vision.cpp` no longer dispatches an Inkling projector type; the Qwen
  MLP/VL cases remain.