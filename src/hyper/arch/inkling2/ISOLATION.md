# ISOLATION

Read-only audit of `dev/src/hyper/arch/inkling2`. Every claim carries
`file:line`. Scope note: the audit covers the 108 engine files at the folder
root. `deps/` is a verbatim copy of the shared layer; its includes resolve
inside `deps/` and are audited only where noted at the end.

Commands used: `Select-String` for `#include`, `extern "C"`, `main(`, and
`qwen35|qwen4|flint`; `Get-ChildItem` for counts. Nothing was built or run.

## 1. Includes that leave this folder

Every `#include` whose target is not a file in this folder. Grouped by header.

### 1a. Project headers (strata/...)

| header | file:line |
| --- | --- |
| `strata/hyper/kernels.hpp` | attend_test.cu:6, engine.cpp:17, engine.hpp:21, expert_parity.cpp:15, fattn.hpp:13, fattn_test.cu:24, fdec128_test.cu:11, flint.cpp:7, gdn_mma_test.cu:2, gemm_small_test.cu:6, inkling2.cpp:11, inkling2.cu:11, inkling2_kernels.hpp:5, ink_kv_fmt_test.cu:17, kernels.cu:3, kv_q8_test.cpp:10, norm_q8_test.cu:7, qwen35.cpp:11, qwen4.cpp:27, qwen4_attend_mask_test.cu:9, qwen4_gdn_test.cu:12, qwen4_kv_fmt_test.cu:16, route_test.cu:8, sink_attend_test.cu:11, store_rot_test.cu:10 |
| `strata/hyper/fwht.hpp` | flint.cpp:6, fwht.cu:9, fwht_test.cu:10, inkling2.cpp:9, inkling2.cu:10, kernels.cu:4, qwen35.cpp:10, store_rot_test.cu:9 |
| `strata/kernels/native_mmvq.hpp` | engine.cpp:23, expert_parity.cpp:16, flint.cpp:8, inkling2.cpp:10, mxfp4_test.cu:7, norm_q8_test.cu:6, qwen35.cpp:12, qwen4.cpp:28, qwen4_gdn.cu:28 |
| `strata/kernels/gdn_mma_policy.hpp` | kernels.cu:9, qwen4_gdn_test.cu:15 |
| `strata/kernels/gdn_mma.hpp` | gdn_mma.hpp:3 |
| `strata/kernels/dp4a.hpp` | kernels.cu:6 |
| `strata/kernels/q8_1_finite.hpp` | qwen4_attn_chain.cu:14 |
| `strata/core/tail_policy.hpp` | engine.cpp:21, main.cpp:26 |
| `strata/core/batch_rows.hpp` | engine.cpp:18 |
| `strata/core/family_split.hpp` | engine.cpp:19 |
| `strata/core/hold_quota.hpp` | engine.cpp:20 |
| `strata/core/window_budget.hpp` | engine.cpp:22 |
| `strata/core/expert_policy.hpp` | engine.hpp:19 |
| `strata/core/expert_prefetch.hpp` | engine.hpp:20 |
| `strata/core/gpu_tier.hpp` | kernels.cu:5 |
| `strata/core/conversation_file.hpp` | main.cpp:21 |
| `strata/core/conversation_memory.hpp` | main.cpp:22 |
| `strata/core/device.hpp` | main.cpp:23 |
| `strata/core/gpu_lane.hpp` | main.cpp:24 |
| `strata/core/batch_finish.hpp` | main.cpp:25 |
| `strata/core/logit_guard.hpp` | main.cpp:27 |
| `strata/platform/memory.hpp` | engine.cpp:24 |
| `strata/platform/utf8_path.hpp` | engine.cpp:25 |
| `strata/spec/draft_policy.hpp` | guesses.hpp:19, main.cpp:28 |
| `strata/spec/suffix_drafter.hpp` | main.cpp:29 |
| `strata/artifact/gguf_reader.hpp` | expert_parity.cpp:14, qwen4_layout.hpp:10, runtime.hpp:6 |

Not resolved here: `strata/hyper/kernels.hpp` and `strata/hyper/fwht.hpp`
resolve to `include/strata/hyper` (`deps/include/strata/hyper`, 2 files,
39,278 bytes). The other `strata/...` paths resolve into `deps/include`.

### 1b. Vendored C libraries (ggml, llama, mtmd, clip)

| header | file:line |
| --- | --- |
| `ggml.h` | cpu_experts.cpp:4, draft_cpu_bench.cpp:14, engine.cpp:27, expert_parity.cpp:18, mxfp4_test.cu:9, qwen4.cpp:30 |
| `ggml-cpu.h` | cpu_experts.cpp:5, draft_cpu_bench.cpp:15, vision.cpp:26 |
| `llama.h` | vision.cpp:28 |
| `clip.h` | vision.cpp:24 |
| `clip-impl.h` | vision.cpp:25 |
| `mtmd-image.h` | vision.cpp:29 |
| `mtmd-helper.h` | vision.cpp:30 |

### 1c. CUDA toolkit and system headers

| header | file:line |
| --- | --- |
| `<cuda_runtime.h>` | attend_test.cu:9, dev_env.cpp:19, engine.cpp:30, expert_parity.cpp:20, fattn_test.cu:28, fdec128_test.cu:14, fwht.cu:11, fwht_test.cu:12, gdn_mma_test.cu:8, gemm_small_test.cu:9, inkling2.cu:14, ink_kv_fmt_test.cu:19, kernels.cu:14, kv_q8_test.cpp:13, main.cpp:32, mmq_nvfp4_halves.cu:19, mmq_tiles_test.cu:12, mxfp4_test.cu:12, norm_q8_test.cu:9, qwen4_attend_flash.cuh:23, qwen4_attend_flash_test.cu:11, qwen4_attend_mask.cu:13, qwen4_attend_mask_test.cu:12, qwen4_attn_chain.cu:9, qwen4_gdn.cu:30, qwen4_gdn_test.cu:18, qwen4_hc.cu:20, qwen4_hc2.cu:22, qwen4_kv_fmt_test.cu:18, qwen4_mtp.cu:4, qwen4_ple_block.cu:6, qwen4_profile.cpp:13, qwen4_qsa.cu:7, qwen4_shexp.cu:25, route_test.cu:10, runtime.hpp:8, sink_attend_test.cu:15, store_rot_test.cu:12 |
| `<cuda_fp16.h>` | attend_test.cu:8, fattn_test.cu:27, fdec128_test.cu:13, inkling2.cu:13, kernels.cu:13, kv_q8_test.cpp:12, mmq_nvfp4_halves.cu:18, mxfp4_test.cu:11, qwen4_attend_flash.cuh:22, qwen4_attend_flash_test.cu:10, qwen4_attend_mask.cu:14, qwen4_attend_mask_test.cu:11, qwen4_attn_chain.cu:8, qwen4_hc.cu:19, qwen4_hc2.cu:21, qwen4_qsa.cu:8, qwen4_shexp.cu:24, sink_attend_test.cu:14 |
| `<cuda.h>` | engine.cpp:29, main.cpp:31 |
| `<cublas_v2.h>` | dev_env.cpp:18, fattn_test.cu:26 |
| `<strata/platform/cpu_relax.hpp>` (angle form) | cpu_experts.cpp:10, engine.cpp:43 |
| `<windows.h>` | dev_env.cpp:29, engine.cpp:62 |
| `<winternl.h>` | dev_env.cpp:30 |
| `<intrin.h>` | dev_env.cpp:32, engine.cpp:63 |
| `<cpuid.h>` | dev_env.cpp:34 |
| `<sys/utsname.h>` | dev_env.cpp:37 |
| `<sys/mman.h>` | engine.cpp:54 |
| `<sys/resource.h>` | engine.cpp:55 |
| `<sched.h>` | engine.cpp:52 |
| `<fcntl.h>` | engine.cpp:53 |
| `<unistd.h>` | dev_env.cpp:38, engine.cpp:56 |
| `<psapi.h>` | engine.cpp:64 |
| `<immintrin.h>` | draft_cpu_bench.cpp:28, engine.cpp:63 |
| `<climits>` | kernels.cu:17 |

Standard library headers (`<algorithm>`, `<vector>`, ...) and the C library
are excluded from this table; they leave the folder but belong to no project.

### 1d. Relative escape

| include | file:line |
| --- | --- |
| `"../kernels/cuda/gdn_mma.cuh"` | gdn_mma_test.cu:5 |

This is the only include in the folder that climbs out with `..`. It reaches
`src/kernels/cuda/gdn_mma.cuh`, a qwen4/gdn path.

## 2. extern "C" symbols defined in this folder

One definition, in the folder root:

| file:line | symbol |
| --- | --- |
| main.cpp:103 | `extern "C" void stop_signal_handler(int)` |

No other file defines an `extern "C"` symbol. No `extern "C" { ... }` block
exists in the folder.

Inside `deps/` (copy, not audited in depth): `deps/include/strata/prefill/
mmq_kq_abi.hpp:14` and `deps/src/kernels/cpu/q8k_quant_parity.cpp:31`.

## 3. Definitions of main(

29 files define `main(`. Only `main.cpp:2214` is the engine entry point; the
rest are test and bench programs.

| file:line | signature |
| --- | --- |
| main.cpp:2214 | `int main(int argc, char** argv)` (engine) |
| attend_test.cu:104 | `int main()` |
| conversations_test.cpp:545 | `int main()` |
| draft_cpu_bench.cpp:196 | `int main(int argc, char** argv)` |
| draft_race_test.cpp:55 | `int main(int argc, char** argv)` |
| expert_parity.cpp:69 | `int main(int argc, char** argv)` |
| fattn_test.cu:339 | `int main(int argc, char** argv)` |
| fdec128_test.cu:210 | `int main() { return fdec128_check(); }` |
| fwht_test.cu:108 | `int main()` |
| gdn_mma_control_test.cpp:36 | `int main()` |
| gdn_mma_state_test.cpp:35 | `int main(int argc, char** argv)` |
| gdn_mma_test.cu:161 | `int main()` |
| gemm_small_test.cu:49 | `int main()` |
| guesses_test.cpp:193 | `int main()` |
| ink_kv_fmt_test.cu:228 | `int main()` |
| kv_q8_test.cpp:221 | `int main()` |
| mmq_tiles_test.cu:136 | `int main()` |
| mxfp4_test.cu:142 | `int main()` |
| norm_q8_test.cu:64 | `int main()` |
| q35_scratch_arena_test.cpp:101 | `int main()` |
| qwen4_attend_flash_test.cu:506 | `int main() { return run(); }` |
| qwen4_attend_mask_test.cu:483 | `int main() { return run(); }` |
| qwen4_gdn_test.cu:540 | `int main() { return run(); }` |
| qwen4_kv_fmt_test.cu:281 | `int main()` |
| route_test.cu:115 | `int main()` |
| sink_attend_test.cu:256 | `int main(int argc, char** argv)` |
| stage_copy_test.cpp:146 | `int main()` |
| store_rot_test.cu:73 | `int main()` |
| workers_test.cpp:13 | `int main()` |

## 4. Blast radius: other arch names in engine-level shared files

Engine-level shared files here: `engine.cpp`, `engine.hpp`, `main.cpp`,
`kernels.cu`, `fattn.cu`, `fattn.hpp`, `halves_policy.hpp`,
`subsystem_log.hpp`, `vision.cpp`, `vision_registry.hpp`, plus the shared tests
`fattn_test.cu`, `sink_attend_test.cu`, `fdec128_test.cu`. Mentions inside
`qwen35.cpp`, `qwen4*.{cpp,hpp,cu,cuh}`, `flint.*`, `gdn_mma*` are their own
arch's code and are not counted here.

### 4a. Hard coupling: includes and type use

| file:line | text |
| --- | --- |
| engine.cpp:10 | `#include "flint.hpp"` |
| engine.cpp:11 | `#include "inkling2.hpp"` |
| engine.cpp:14 | `#include "qwen35.hpp"` |
| engine.cpp:15 | `#include "qwen4.hpp"` |
| main.cpp:17 | `#include "qwen4_ple.hpp"` |

`engine.cpp` is the single host that pulls all four arch headers. `main.cpp`
reaches Qwen4's PLE table directly through `strata::poly::qwen4::` at
main.cpp:1529, 1530, 1531, 1631, 1701. These two files are the real blast
radius: an Inkling 2 change cannot remove them without breaking Qwen4.

### 4b. Family registry rows (engine.cpp)

| file:line | text |
| --- | --- |
| engine.cpp:1992 | `enum class Family { kQwen36, kFlint, kInkling2, kQwen4 };` |
| engine.cpp:2018 | `/* kQwen36 */ {"qwen35moe", "qwen35moe", ...}` |
| engine.cpp:2019 | `/* kFlint */ {"flint", "flint", ...}` |
| engine.cpp:2023 | `/* kInkling2 */ {"inkling2", "Inkling 2", ...}` |
| engine.cpp:2028 | `/* kQwen4 */ {"qwen4exp", "Qwen4", ...}` |
| engine.cpp:2042 | `{"qwen35moe", Family::kQwen36, "qwen35moe"},` |
| engine.cpp:2044 | `{"flint", Family::kFlint, "flint"},` |
| engine.cpp:2045 | `{"inkling2", Family::kInkling2, "Inkling 2"},` |
| engine.cpp:2046 | `{"inkling2_loop", Family::kInkling2, "Inkling 2"},` |
| engine.cpp:2047 | `{"qwen4exp", Family::kQwen4, "Qwen4"},` |
| engine.cpp:2157 | `case Family::kQwen36: return std::make_unique<Qwen35>();` |
| engine.cpp:2158 | `case Family::kFlint: return std::make_unique<Flint>();` |
| engine.cpp:2159 | `case Family::kInkling2: return std::make_unique<Inkling2>();` |
| engine.cpp:2160 | `case Family::kQwen4: return std::make_unique<Qwen4>();` |

### 4c. Shared-header behaviour keyed on other arches

| file:line | text |
| --- | --- |
| engine.hpp:7 | comment: "an architecture is a class derived from it (qwen35.hpp, flint.hpp, ...)" |
| engine.hpp:60 | "q8_0 is qwen35moe's; int8 and int8k are Gemma 4's" |
| engine.hpp:170 | "--cache-bias, qwen35moe only" |
| engine.hpp:275 | arch string list including `"qwen35moe"`, `"flint"`, `"qwen4exp"` |
| engine.hpp:358 | "Qwen4's per-layer embedding pass" |
| engine.hpp:385 | "Qwen4's PLE" |
| engine.hpp:714 | "Qwen4's four hyper-connection" |
| engine.hpp:723 | "Qwen4's four streams" |
| engine.hpp:947 | "clover_moe is not qwen35moe here" |
| engine.hpp:1377 | "48 KiB for Flint's 12,032" |
| engine.cpp:1942 | "Flint NanoPlus" |
| engine.cpp:2010 | "the deferred path, Qwen4 only" |
| engine.cpp:2037 | "Clover is a qwen35moe model" |
| engine.cpp:2933 | "Qwen4 runs the v1" |
| engine.cpp:4592 | "a 3.5 GiB cache on Flint" |
| engine.cpp:4905 | "10,496 on Qwen4" |

### 4d. Shared kernels and policies with other-arch branches

| file:line | text |
| --- | --- |
| kernels.cu:164 | "Flint read a prompt" |
| kernels.cu:1476 | "in groups of 8 (Flint's)" |
| kernels.cu:1508 | "Heads of 128 values in groups of 8 (Flint's full layers)" |
| kernels.cu:1530 | "a head of 128 values (Flint's)" |
| kernels.cu:2134 | "heads of 128 values in groups of 8 (Flint's)" |
| kernels.cu:2729 | "Qwen35::route_block() on the card" |
| kernels.cu:3342 | "(Flint's full layers)" |
| kernels.cu:4163 | "Flint is the family this is for" |
| fattn.cu:255 | "a 256-value head (Flint, Inkling 2)" |
| fattn.cu:700 | "256 for Flint and Inkling 2, 128 for Qwen3.6" |
| fattn.hpp:6 | "Qwen35::attn" |
| fattn_test.cu:44 | "Qwen35's score_ (kScoreFloats)" |
| fattn_test.cu:361 | "256 (Flint, Inkling 2) and 128 (Qwen3.6)" |
| fattn_test.cu:377 | "Qwen35's score_ (--prompt-batch 4096)" |
| sink_attend_test.cu:1 | "for Flint's attention" |
| sink_attend_test.cu:50 | "Flint's caches stored as q4_0" |
| fdec128_test.cu:4 | "written for a 256-value head (Flint, Inkling 2)" |
| halves_policy.hpp:6 | "the Qwen4 mirror found" |
| halves_policy.hpp:32 | "An arch that refuses (Qwen4)" |
| subsystem_log.hpp:2 | "Qwen4's PLE n-gram table" |

### 4e. main.cpp: Qwen4 flags and help text

| file:line | text |
| --- | --- |
| main.cpp:1529-1531 | `strata::poly::qwen4::PleTable`, `ple_live_table()`, `ple->stats()` |
| main.cpp:1631 | `strata::poly::qwen4::PleTable::Stats` |
| main.cpp:1644 | `STRATA_QWEN4_IDX_KV` |
| main.cpp:1701 | `strata::poly::qwen4::ple_request_line(` |
| main.cpp:1951-1955 | help text for `--ple-cache-mb`, `--qsa-top`, `--idx-kv` |
| main.cpp:2306-2321 | `STRATA_QWEN4_PLE_CACHE_MB`, `STRATA_QWEN4_QSA_TOP`, `STRATA_QWEN4_IDX_KV` |
| main.cpp:2721 | `STRATA_QWEN4_IDX_KV` |
| main.cpp:1 | banner: "hyper: Qwen3.6, Flint and Inkling 2" |

### 4f. Vision registry and projector switch

| file:line | text |
| --- | --- |
| vision_registry.hpp:8 | "Qwen3.6 (qwen35moe) expects the qwen3vl merger" |
| vision_registry.hpp:9 | "Flint is text only. Inkling 2 expects its own inkling2v" |
| vision_registry.hpp:25 | `{"qwen35moe", true, "qwen3vl_merger", nullptr},` |
| vision_registry.hpp:27 | `{"flint", false, nullptr, "..."},` |
| vision_registry.hpp:28 | `{"inkling2", true, "inkling2v", nullptr},` |
| vision_registry.hpp:29 | `{"qwen4exp", true, "qwen3vl_merger", nullptr},` |
| vision.cpp:97-98 | `case PROJECTOR_TYPE_INKLING2V: return mtmd_image_preprocessor_inkling2v(ctx);` |

### 4g. Inkling 2 code sitting in shared files

These are the reverse direction: Inkling 2 names in files that other arches
also compile.

| file:line | text |
| --- | --- |
| engine.cpp:6668, 8081, 8129, 8203, 8207 | `INKLING2_STAGE_INFO`, `INKLING2_STAGE_LOG`, `INKLING2_GROUP_MAX` |
| engine.cpp:6991 | `INKLING2_NVFP4_HALVES=1` |
| engine.cpp:3945-3951 | `if (runner && runner->family != Family::kInkling2)` |
| engine.cpp:2167, 2366, 2389, 3161 | Inkling 2 layout and cache comments |
| engine.hpp:129, 587, 646, 1115-1119 | Inkling 2 staging counters and comments |
| mmq.cu:20-25, 85, 186-189 | `nvfp4_halves_takes`, `nvfp4_halves_mul` dispatch |
| mmq_nvfp4_halves.cu:16, 112, 116, 117 | `INKLING2_NVFP4_HALVES` |

### Top blast-radius lines

1. engine.cpp:10, 14, 15 plus engine.cpp:1992, 2157-2160: the host includes and
   constructs every arch. Inkling 2 cannot be built alone while these exist.
2. main.cpp:17 plus main.cpp:1529-1701: the CLI links Qwen4's PLE table
   directly, not through the engine interface.
3. kernels.cu:2729 calling `Qwen35::route_block()` and kernels.cu:4163 "Flint is
   the family this is for": shared kernels carry per-arch tuning branches.
4. engine.hpp:60, 170, 947: shared header documents qwen35moe-only behaviour.
5. mmq_nvfp4_halves.cu: the only Inkling-2-only fork path, and it lives in the
   poly library, not in this unit.

## 5. Libraries the hyper target links

From `dev/CMakeLists.txt:2062-2065`:

```
target_link_libraries(hyper PRIVATE strata_poly_mmq strata_kernels strata_spec ggml-cpu ggml-base
                                         ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                         ${_strata_poly_driver}
                                         Threads::Threads)
```

| entry | resolves to |
| --- | --- |
| `strata_poly_mmq` | object/static lib; owns `src/hyper/mmq_nvfp4_halves.cu` (CMakeLists.txt:2008) |
| `strata_kernels` | static lib (CMakeLists.txt:726); `strata_kernels_cpu` is its CPU part (CMakeLists.txt:1474) |
| `strata_spec` | static lib (CMakeLists.txt:1446) |
| `ggml-cpu` | pinned llama.cpp checkout |
| `ggml-base` | pinned llama.cpp checkout |
| `${_strata_gpu_blas_target}` | CUDA: cuBLAS; HIP: hipBLAS |
| `${_strata_gpu_runtime_target}` | CUDA: cudart (static); HIP: HIP runtime |
| `${_strata_poly_driver}` | `CUDA::cuda_driver`, or empty on HIP (CMakeLists.txt:2062 area) |
| `Threads::Threads` | system threads |

Conditional, `STRATA_ENABLE_VISION` only (CMakeLists.txt:2069):

```
target_link_libraries(hyper PRIVATE mtmd llama)
```

Also conditional: `STRATA_DEV_ENV_CUDA=1` is defined on the target
(CMakeLists.txt:2054), and cuBLAS DLLs are copied beside `hyper.exe` on
Windows when `STRATA_ENABLE_CUDA` is set (CMakeLists.txt:2075 onward).

## 6. deps scope note

`deps/` is a byte-identical copy: 357 files, 4,896,596 bytes, verified by
`python tools/scaffold_deps.py --arch inkling2 --verify` (`source=357
missing=0 different=0`). Its includes are relative to `deps/` itself, so the
copy is self-contained as a tree. It is not compiled today; the build still
reads `dev/include` and `dev/src`.
