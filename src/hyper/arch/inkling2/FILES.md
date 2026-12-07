# FILES

Inventory of `dev/src/hyper/arch/inkling2` after the trim of 2026-12-07. Every
row was derived by listing this folder; no file is invented and no count is
carried over from the untrimmed tree. Counts were taken on 2026-12-07.

Totals: 75 files at the folder root, 1,812,223 bytes, plus `deps/` (359 files,
4,949,772 bytes). The 75 are 5 own Inkling 2 files, 62 shared engine files, 7
documents and `CMakeLists.txt`. Of the 67 engine files, 23 are tests or benches
(1 own, 22 shared).

## 1. Own unit files (Inkling 2)

| file | bytes | role |
| --- | ---: | --- |
| `inkling2.cpp` | 65,769 | loader, geometry, slots, route, layer head and tail, state save and load |
| `inkling2.hpp` | 14,306 | `class Inkling2 final : public Engine`, `Ctrl`, `Block`, `Slot`, `DsLayer` |
| `inkling2.cu` | 101,344 | the unit's card kernels |
| `inkling2_kernels.hpp` | 12,872 | kernel declarations and argument structs |
| `ink_kv_fmt_test.cu` | 19,715 | the unit's KV-format test, own `main()` |

The two arch strings, `inkling2` and `inkling2_loop`, both map to
`Family::kInkling2`; the unit tells them apart by `general.architecture`.

## 2. Files removed by the trim

Deleted from this copy, 41 files belonging to the other three families (5 of
them tests).

| family | count | files |
| --- | ---: | --- |
| qwen35 | 2 | `qwen35.cpp`, `qwen35.hpp` |
| q35 | 2 | `q35_scratch_arena.hpp`, `q35_scratch_arena_test.cpp` |
| flint | 2 | `flint.cpp`, `flint.hpp` |
| qwen4 | 35 | `qwen4.cpp`, `qwen4.hpp` and the 33 `qwen4_*` files, four of them tests |

The five gdn files (`gdn_mma.hpp`, `gdn_mma_control.hpp`,
`gdn_mma_control_test.cpp`, `gdn_mma_state_test.cpp`, `gdn_mma_test.cu`) were
kept: they exercise the shared GDN MMA primitive that `kernels.cu` still
carries. `gdn_mma_control.hpp` is test-only: `gdn_mma_control_test.cpp` is its
sole includer and no engine TU reaches it.

Nothing in `inkling2.cpp`, `inkling2.cu` or `inkling2.hpp` names another arch.

## 3. Engine binary sources

The engine entry point is `main.cpp` (2,713 lines at the last count), which reads
`engine.cpp`, the unit's four sources and the shared files. `CMakeLists.txt`
here builds them as `hs_inkling2_unit`, minus tests, benches and
`expert_parity.cpp`.

| group | sources |
| --- | --- |
| host | `main.cpp`, `engine.cpp` |
| own unit | `inkling2.cpp`, `inkling2.cu` |
| shared TUs | `dev_log.cpp`, `dev_env.cpp`, `dev_steps.cpp`, `cpu_experts.cpp`, `kernels.cu`, `fwht.cu`, `spill.cpp`, `vision.cpp` |

Not in the folder and not in the unit target:
`src/core/conversation_memory.cpp` and `src/core/conversation_file.cpp`. Their
`deps/` copies exist but are not compiled; a linking executable needs them.

## 4. Tests, benches and the parity tool

23 files. All are compiled by their own targets in the parent build, never into
the unit.

| file | what it checks |
| --- | --- |
| `ink_kv_fmt_test.cu` | the unit's q4_0, q8_0 and fp16 KV lanes |
| `expert_parity.cpp` | the poly expert path against the reference |
| `attend_test.cu`, `fattn_test.cu`, `sink_attend_test.cu`, `fdec128_test.cu` | shared attention kernels |
| `fwht_test.cu`, `gemm_small_test.cu`, `norm_q8_test.cu`, `route_test.cu`, `store_rot_test.cu` | shared kernels |
| `mmq_tiles_test.cu`, `mxfp4_test.cu` | shared mmq and mxfp4 |
| `kv_q8_test.cpp` | shared KV formats |
| `guesses_test.cpp`, `draft_race_test.cpp` | speculative policy |
| `conversations_test.cpp`, `stage_copy_test.cpp`, `workers_test.cpp` | store, staging, workers |
| `gdn_mma_test.cu`, `gdn_mma_control_test.cpp`, `gdn_mma_state_test.cpp` | shared GDN MMA |
| `draft_cpu_bench.cpp` | the only bench |

## 5. Deps inventory

`deps/` holds 359 files, 4,949,772 bytes. That is 2 more files than the
357-file figure the first scaffold recorded: `src/ngram/ple_reader.cpp` and its test were added to
the snapshot on purpose. It is an inert snapshot: nothing under it is compiled and no `deps/`
directory is on an include path in the milestone build.

| subtree | files |
| --- | ---: |
| `deps/include/strata` (artifact, core, hip_compat, hyper, kernels, ngram, plan, platform, prefill, program, spec) | 163 |
| `deps/src/core` | 25 |
| `deps/src/kernels` (with `cpu` and `cuda`) | 156 |
| `deps/src/ngram` | 1 |
| `deps/src/platform` | 5 |
| `deps/src/prefill` | 1 |
| `deps/src/spec` | 7 |

`deps/src/kernels/cuda` holds the llama.cpp-shaped tile sources and
`gdn_mma.cuh`; the llama.cpp tile headers themselves (`common.cuh`, `mmq.cuh`,
`quantize.cuh`, `cp-async.cuh`, `mma.cuh`, `fattn-common.cuh`,
`fattn-swizzle.cuh`) and `ggml.h`, `llama.h`, the clip/mtmd headers are not in
`deps/`. They come from the pinned llama.cpp checkout.

## 6. Uncertain classification

| file | reason |
| --- | --- |
| `mmq_nvfp4_halves.cu` | Inkling-2-only code path (`INKLING2_NVFP4_HALVES`), but built into `strata_poly_mmq` in the parent tree, not into this unit. |
| `mmq.cu` | Shared dispatcher; touches Inkling 2 only through the `nvfp4_halves_*` fork. |
| `halves_policy.hpp` | Shared policy header with no Inkling 2 symbol. |
| `engine.cpp`, `engine.hpp` | Shared host. Trimmed to one family, but still the file that holds the registry. |
| `vision.cpp`, `vision_registry.hpp` | Shared projector switch, now with the Inkling 2 rows only. |
| `deps/` | An inert snapshot: not compiled, not on any include path. |
