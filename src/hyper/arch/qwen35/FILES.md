# qwen35 file inventory

Derived by listing this folder on 2026-12-07, after the wave 2 strip. Nothing
here is inferred from names alone.

111 files: 100 are code (24 compiled sources, 6 test copies, 70 headers), 10 are
markdown docs, and `BUILD.txt` makes the rest. `TODO.md` is local and not
committed, but it is one of the 10 docs in this count. (`kernels/quant_roles.hpp`
was added by wave 3 on 2026-12-07.)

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
| `model/` | 4 | the Qwen35 unit, the scratch arena, the metadata gates, the GDN opt-in control |
| `kernels/` | 28 | CUDA primitives, the MMQ path, the GDN MMA path |
| `attention/` | 3 | flash attention: launcher, header, MMA kernel |
| `experts/` | 5 | CPU experts and the expert staging path |
| `cache/` | 4 | the conversation cache and its spill store |
| `drafter/` | 3 | drafter policy, suffix drafter, guesses |
| `platform/` | 6 | device, memory, GPU lane, UTF-8 paths, CPU relax |
| `vision/` | 3 | the in-engine image encoder and its registry |
| `artifact/` | 3 | the GGUF reader, its split-file helper, the family table |
| `core/` | 15 | host headers: geometry, device, lane and tier, batch, quota, guard |
| `spec/` | 2 | the drafter policy and suffix drafter interfaces |
| `shell/` | 1 | `prelude.hpp`, the header every generated wrapper includes |
| `tests/host/` | 2 | host-only rule tests |
| `tests/kernels/` | 3 | kernel rule tests |
| `tests/model/` | 1 | this unit's arena test |
| `tests/attention/` | 0 | emptied by wave 2; the folder is kept |

`BUILD.txt` lists the 24 compiled sources. It is the authoritative source list
and it matches the 24 generated wrappers in `src/hyper/shell/gen/qwen35/`. There
is no `CMakeLists.txt` in this folder; the parent builds the wrappers.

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

## 4. Kernels, attention, experts, cache, drafter, platform, vision, artifact, core, spec, shell (72)

| file | class |
| --- | --- |
| `kernels/kernels.cu` | `head_norm_rope`, `conv4_silu`, `gdn_step`, the stores, `route_rows` and the rest |
| `kernels/fwht.cu` | the KV head's Hadamard transform |
| `kernels/mmq.cu`, `kernels/mmq.hpp` | llama.cpp's quantized matrix products for the prompt path |
| `kernels/mmq_gate.hpp` | the one gate a batched expert product passes before the tile kernels (header-only) |
| `kernels/mmq_nvfp4.cu`, `kernels/mmq_nvfp4_halves.cu` | the NVFP4 prompt products, W4A8 and the halves lane |
| `kernels/native_mmvq.cu` | the card's own matrix-vector products |
| `kernels/iq_kernels.cu` | the IQ, K-quant and NVFP4 matrix-vector products and dequantizers |
| `kernels/quant_roles.hpp` | one macro list per quant role; the functions that dispatch a role consume it (header-only) |
| `kernels/verify_kernels.cu` | the verifier's kernels and the PDL launch contract |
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
| `platform/memory.cpp`, `.hpp` | memory helpers |
| `platform/gpu_lane.cpp` | the lane table |
| `platform/cpu_relax.hpp` | the CPU spin hint |
| `platform/utf8_path.hpp` | UTF-8 path conversion |
| `vision/vision.cpp`, `.hpp` | the in-engine image encoder |
| `vision/vision_registry.hpp` | which architectures read pictures |
| `artifact/gguf_reader.hpp` | the GGUF metadata and tensor reader |
| `artifact/gguf_split.hpp` | split-file naming |
| `artifact/model_family.hpp` | the family table the reader and geometry use |
| `core/geometry.hpp` | the geometry record |
| `core/device.hpp` | card facts and the lane rule |
| `core/gpu_lane.hpp`, `core/gpu_tier.hpp` | the host lane table and the tier rule |
| `core/batch_finish.hpp`, `core/batch_rows.hpp` | batch completion and row layout |
| `core/family_split.hpp` | the split-file gate |
| `core/expert_policy.hpp`, `core/expert_prefetch.hpp` | expert choice and prefetch policy |
| `core/hold_quota.hpp` | the cache hold quota |
| `core/logit_guard.hpp` | logit sanity |
| `core/tail_policy.hpp` | the tail window rule |
| `core/window_budget.hpp` | the window budget |
| `core/sm75_series.hpp` | the sm_75 series switch |
| `core/emulate.hpp` | the reference-card override for tests |
| `spec/draft_policy.hpp` | the drafter policy interface |
| `spec/suffix_drafter.hpp` | the suffix drafter interface |
| `shell/prelude.hpp` | the wrapper prelude; every generated wrapper includes it |

`kernels/gdn_mma*` carries no family prefix. It is this engine's GDN MMA path,
called from `model/qwen35.cpp` and `kernels/kernels.cu`.

## 5. Removed from this folder

The other three families were deleted before wave 2. Their names appear only in
this table, so the deletion record can be checked against the workspace layout;
nothing here links them.

| family | deleted |
| --- | --- |
| Flint | `flint.cpp`, `flint.hpp` |
| Inkling 2 | `inkling2.cpp`, `inkling2.cu`, `inkling2.hpp`, `inkling2_kernels.hpp`, `ink_kv_fmt_test.cu` |
| Qwen4 | the 35 `qwen4*` files, including `qwen4_ple.*` and the four `qwen4_*_test.cu` |

Wave 2 (2026-12-07) removed the files this engine cannot reach. Each row names
the evidence that it is not live. Cross-engine note: the rows that name
`arch/qwen4/` do so because that is where CMake's live copy of the same test
sits; the path is the evidence, not a dependency.

| deleted | evidence |
| --- | --- |
| `core/progress.hpp` | no include or call in the folder; the live copy is `include/hyper/core/progress.hpp` |
| `kernels/bf16_bits.hpp` | no include in the folder; hyper-connection/Qwen4 code; live copy is `include/hyper/kernels/bf16_bits.hpp` |
| `kernels/fused_gr.hpp` | no include in the folder; `FusedGrArgs` is hyper-connection work; live copy is `include/hyper/kernels/fused_gr.hpp` |
| `tests/attention/attend_test.cu`, `fattn_test.cu`, `fdec128_test.cu`, `sink_attend_test.cu` | copies of registered tests: `hyper_attend_test`, `hyper_fattn_test`, `hyper_fdec128_test`, `hyper_sink_attend_test` compile `src/hyper/*.cu`, not these |
| `tests/host/conversations_test.cpp`, `guesses_test.cpp`, `stage_copy_test.cpp`, `workers_test.cpp` | copies of registered tests; CMake compiles the `arch/qwen4/tests/host/` copies |
| `tests/host/draft_cpu_bench.cpp`, `expert_parity.cpp` | copies of the manual tools CMake builds from `arch/qwen4/tests/tools/` |
| `tests/kernels/fwht_test.cu`, `gemm_small_test.cu`, `kv_q8_test.cpp`, `mmq_tiles_test.cu`, `mxfp4_test.cu`, `norm_q8_test.cu`, `route_test.cu`, `store_rot_test.cu` | copies of registered tests; CMake compiles the `src/hyper/` copies |
| `tests/model/draft_race_test.cpp`, `gdn_mma_state_test.cpp` | no `add_executable` or `add_test` names either file anywhere in `dev/CMakeLists.txt` |
| `tests/model/gdn_mma_control_test.cpp` | copy of `src/hyper/gdn_mma_control_test.cpp`, which `hyper_gdn_mma_control_test` compiles |
| `tests/model/gdn_mma_test.cu` | copy of `src/hyper/gdn_mma_test.cu`, compiled by `hyper_gdn_mma_test`; this copy also escaped the folder through `../../../../../kernels/cuda/` |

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
`kernels/mmq_nvfp4_halves.cu`, `kernels/iq_kernels.cu`, `kernels/native_mmvq.cu`,
`kernels/verify_kernels.cu`, `platform/device.cu`, `platform/gpu_lane.cpp`,
`platform/memory.cpp`, `artifact/*`, `core/*`, `spec/*`, `shell/prelude.hpp`.

The parent compiles these as this engine's own wrappers in `hyper_qwen35`; the
flat `src/hyper/` copies remain only for the tests that CMake still builds there.

## 7. Tests present

6 files. Each one is compiled by an executable in `dev/CMakeLists.txt`:

| file | owner | CMake executable |
| --- | --- | --- |
| `tests/model/q35_scratch_arena_test.cpp` | this unit | `hyper_q35_scratch_arena_test` |
| `tests/host/metadata_gates_test.cpp` | this unit | `qwen35_meta_test` |
| `tests/host/draft_file_gate_test.cpp` | this unit | `qwen35_draft_file_gate_test` |
| `tests/kernels/quant_rows_test.cpp` | this unit | `qwen35_quant_rows_test` |
| `tests/kernels/mmq_gate_test.cpp` | this unit | `qwen35_mmq_gate_test` |
| `tests/kernels/iq1_s_test.cu` | this unit | `qwen35_iq1_s_test` |

This container has no manual, bench or tools folder. The only bench and the only
tool this engine had were copies of the ones CMake builds from
`arch/qwen4/tests/tools/` (cross-engine note: the path is the live copy, not a
dependency).

## 8. Notes

- Shared files still name other families in comments: `runtime/engine.cpp`,
  `runtime/engine.hpp`, `kernels/kernels.cu`, `attention/fattn.cu`,
  `runtime/main.cpp`. They are prose, not code paths.
- The staging switches that still run are read by `runtime/engine.cpp` under the
  family-neutral names `HYPER_STAGE_INFO` at 8057, `HYPER_STAGE_LOG` at 8105
  and `HYPER_STAGE_GROUP_MAX` at 8179 and 8183. They are inert for a
  one-family build but still read the environment.
- `vision/vision.cpp` no longer dispatches a projector type this engine does not
  use; the Qwen MLP/VL cases remain.
- `runtime/subsystem_log.hpp` is live: `runtime/main.cpp` uses it for the repeat
  lookup counters. Only its header comment names a subsystem this engine does not
  run.
