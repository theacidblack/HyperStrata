# Isolation audit (read-only)

Audit of `src/hyper/arch/qwen4` as it stands. Every claim carries `file:line`.
No file was modified to produce this document.

Summary: 797 `#include` lines. 72 point at `strata/...` headers in `deps/`.
582 are angle-bracket system and CUDA headers (67 distinct). 116 are quoted
local headers. 27 quoted headers leave the folder without a `strata/` prefix.
One include leaves the folder by relative path.

## 1. Includes that leave the folder

### 1a. `strata/...` project headers (resolved from `deps/include`)

| header | n | locations |
| --- | --- | --- |
| strata/artifact/gguf_reader.hpp | 3 | expert_parity.cpp:14, qwen4_layout.hpp:10, runtime.hpp:6 |
| strata/core/batch_finish.hpp | 1 | main.cpp:25 |
| strata/core/batch_rows.hpp | 1 | engine.cpp:18 |
| strata/core/conversation_file.hpp | 1 | main.cpp:21 |
| strata/core/conversation_memory.hpp | 1 | main.cpp:22 |
| strata/core/device.hpp | 1 | main.cpp:23 |
| strata/core/expert_policy.hpp | 1 | engine.hpp:19 |
| strata/core/expert_prefetch.hpp | 1 | engine.hpp:20 |
| strata/core/family_split.hpp | 1 | engine.cpp:19 |
| strata/core/gpu_lane.hpp | 1 | main.cpp:24 |
| strata/core/gpu_tier.hpp | 1 | kernels.cu:5 |
| strata/core/hold_quota.hpp | 1 | engine.cpp:20 |
| strata/core/logit_guard.hpp | 1 | main.cpp:27 |
| strata/core/tail_policy.hpp | 2 | engine.cpp:21, main.cpp:26 |
| strata/core/window_budget.hpp | 1 | engine.cpp:22 |
| strata/hyper/fwht.hpp | 8 | flint.cpp:6, inkling2.cpp:9, qwen35.cpp:10, fwht.cu:9, fwht_test.cu:10, inkling2.cu:10, kernels.cu:4, store_rot_test.cu:9 |
| strata/hyper/kernels.hpp | 25 | engine.cpp:17, engine.hpp:21, expert_parity.cpp:15, flint.cpp:7, inkling2.cpp:11, qwen35.cpp:11, qwen4.cpp:27, fattn.hpp:13, inkling2_kernels.hpp:5, attend_test.cu:6, fattn_test.cu:24, fdec128_test.cu:11, gdn_mma_test.cu:2, gemm_small_test.cu:6, inkling2.cu:11, ink_kv_fmt_test.cu:17, kernels.cu:3, kv_q8_test.cpp:10, norm_q8_test.cu:7, qwen4_attend_mask_test.cu:9, qwen4_gdn_test.cu:12, qwen4_kv_fmt_test.cu:16, route_test.cu:8, sink_attend_test.cu:11, store_rot_test.cu:10 |
| strata/kernels/dp4a.hpp | 1 | kernels.cu:6 |
| strata/kernels/gdn_mma.hpp | 1 | gdn_mma.hpp:3 |
| strata/kernels/gdn_mma_policy.hpp | 2 | kernels.cu:9, qwen4_gdn_test.cu:15 |
| strata/kernels/native_mmvq.hpp | 9 | engine.cpp:23, expert_parity.cpp:16, flint.cpp:8, inkling2.cpp:10, qwen35.cpp:12, qwen4.cpp:28, mxfp4_test.cu:7, norm_q8_test.cu:6, qwen4_gdn.cu:28 |
| strata/kernels/q8_1_finite.hpp | 1 | qwen4_attn_chain.cu:14 |
| strata/platform/memory.hpp | 1 | engine.cpp:24 |
| strata/platform/utf8_path.hpp | 1 | engine.cpp:25 |
| strata/platform/cpu_relax.hpp | 2 | cpu_experts.cpp:10, engine.cpp:43 (angle brackets) |
| strata/spec/draft_policy.hpp | 2 | main.cpp:28, guesses.hpp:19 |
| strata/spec/suffix_drafter.hpp | 1 | main.cpp:29 |

27 distinct headers, 72 include lines. `deps/include/strata` holds all of them.

### 1b. ggml and llama project headers (external llama.cpp checkout)

| header | n | locations |
| --- | --- | --- |
| ggml.h | 6 | cpu_experts.cpp:4, draft_cpu_bench.cpp:14, engine.cpp:27, expert_parity.cpp:18, qwen4.cpp:30, mxfp4_test.cu:9 |
| ggml-cpu.h | 3 | cpu_experts.cpp:5, draft_cpu_bench.cpp:15, vision.cpp:26 |
| gguf.h | 1 | vision.cpp:27 |
| llama.h | 1 | vision.cpp:28 |
| clip.h | 1 | vision.cpp:24 |
| clip-impl.h | 1 | vision.cpp:25 |
| mtmd-image.h | 1 | vision.cpp:29 |
| mtmd-helper.h | 1 | vision.cpp:30 |

None of these is in `deps/`. They resolve only through the pinned llama.cpp
checkout and its include directories, configured by the top-level CMake.

### 1c. llama.cpp tile `.cuh` headers (external checkout)

| header | n | locations |
| --- | --- | --- |
| common.cuh | 3 | mmq.cu:5, mmq_nvfp4.cu:9, fattn_mma.cuh:14 |
| mmq.cuh | 2 | mmq.cu:6, mmq_nvfp4.cu:15 |
| quantize.cuh | 1 | mmq.cu:7 |
| cp-async.cuh | 1 | fattn_mma.cuh:15 |
| mma.cuh | 1 | fattn_mma.cuh:16 |
| fattn-common.cuh | 1 | fattn_mma.cuh:17 |
| fattn-swizzle.cuh | 1 | fattn_mma.cuh:18 |

None of the seven is in `deps/`; verified by recursive search. These files are
not relocatable into the container without also copying the headers, and the
`.cuh` names would collide with the llama.cpp versions if both are on the path.

### 1d. Relative include that escapes the folder

| include | location | resolves to |
| --- | --- | --- |
| `#include "../kernels/cuda/gdn_mma.cuh"` | gdn_mma_test.cu:5 | `src/hyper/kernels/cuda/gdn_mma.cuh`, which does not exist in `dev/`. The only existing copy is `deps/src/kernels/cuda/gdn_mma.cuh`. |

This is the one include that leaves the folder by path. Inside the container it
is already broken; it needs the include path instead of the relative form.

### 1e. Angle-bracket system and CUDA headers

582 lines, 67 distinct names. Groups:

- CUDA: `cuda.h`, `cuda_runtime.h`, `cuda_fp16.h`, `cublas_v2.h`, `mma.h`.
- C standard: `cstddef`, `cstdint`, `cstdio`, `cstdlib`, `cstring`, `cerrno`,
  `cctype`, `climits`, `cfloat`, `cwchar`, `cmath`, `cstdarg`, `chrono`,
  `initializer_list`, `iterator`, `limits`, `new`, `optional`, `string`,
  `tuple`, `type_traits`.
- C++ containers and threads: `algorithm`, `array`, `atomic`, `bit`, `deque`,
  `filesystem`, `fstream`, `functional`, `iostream`, `map`, `memory`, `mutex`,
  `numeric`, `random`, `set`, `sstream`, `stdexcept`, `thread`, `unordered_map`,
  `unordered_set`, `utility`, `vector`, `condition_variable`, `csignal`,
  `exception`.
- Platform: `windows.h`, `winternl.h`, `psapi.h`, `intrin.h`, `immintrin.h`,
  `emmintrin.h`, `cpuid.h`, `sched.h`, `fcntl.h`, `sys/mman.h`,
  `sys/resource.h`, `sys/stat.h`, `sys/mount.h`, `sys/vfs.h`, `sys/utsname.h`,
  `unistd.h`.

## 2. `extern "C"` symbols defined in this folder

| symbol | location |
| --- | --- |
| `void stop_signal_handler(int)` | main.cpp:103 |

One definition in the whole folder. No other `extern "C"` block or definition
exists here.

## 3. `main(` definitions

29 definitions. One is the engine entry point; the other 28 are test and bench
entry points, linked only into their own targets.

| file:line | role |
| --- | --- |
| main.cpp:2214 | engine entry point, `int main(int argc, char** argv)` |
| conversations_test.cpp:545 | test |
| draft_cpu_bench.cpp:196 | bench |
| draft_race_test.cpp:55 | test |
| expert_parity.cpp:69 | test |
| gdn_mma_control_test.cpp:36 | test |
| gdn_mma_state_test.cpp:35 | test |
| guesses_test.cpp:193 | test |
| kv_q8_test.cpp:221 | test |
| q35_scratch_arena_test.cpp:101 | test (other arch) |
| stage_copy_test.cpp:146 | test |
| workers_test.cpp:13 | test |
| attend_test.cu:104 | test |
| fattn_test.cu:339 | test |
| fdec128_test.cu:210 | test |
| fwht_test.cu:108 | test |
| gdn_mma_test.cu:161 | test |
| gemm_small_test.cu:49 | test |
| ink_kv_fmt_test.cu:228 | test (other arch) |
| mmq_tiles_test.cu:136 | test |
| mxfp4_test.cu:142 | test |
| norm_q8_test.cu:64 | test |
| qwen4_attend_flash_test.cu:506 | test |
| qwen4_attend_mask_test.cu:483 | test |
| qwen4_gdn_test.cu:540 | test |
| qwen4_kv_fmt_test.cu:281 | test |
| route_test.cu:115 | test |
| sink_attend_test.cu:256 | test |
| store_rot_test.cu:73 | test |

## 4. Blast radius: another arch's name in shared engine files here

These are the lines to work through when the registry is split. Grouped by
shared file. Other-arch unit files themselves (`qwen35.*`, `q35_*`, `flint.*`,
`inkling2.*`, `ink_*`) are excluded here; they are declared in FILES.md section 2.

### engine.cpp (27) - the registry itself, expected

- engine.cpp:10 `#include "flint.hpp"` (code, include)
- engine.cpp:11 `#include "inkling2.hpp"` (code, include)
- engine.cpp:14 `#include "qwen35.hpp"` (code, include)
- engine.cpp:1942 comment: Flint NanoPlus mixed-block size
- engine.cpp:1992 `enum class Family { kQwen36, kFlint, kInkling2, kQwen4 };`
- engine.cpp:2018 family row `{"qwen35moe", ...}`
- engine.cpp:2019 family row `{"flint", ...}`
- engine.cpp:2023 family row `{"inkling2", ...}`
- engine.cpp:2037-2046 arch-string table rows: qwen35moe, clover_moe, flint, inkling2, inkling2_loop
- engine.cpp:2157-2159 `make_unique<Qwen35>()`, `<Flint>()`, `<Inkling2>()`
- engine.cpp:3951 `runner->family != Family::kInkling2` (code, behaviour branch)
- engine.cpp:4592 comment (Flint cache size)
- engine.cpp:6668, 8081, 8129, 8203, 8207 `INKLING2_*` env names and comments
- engine.cpp:6991 comment, `INKLING2_NVFP4_HALVES`

Lines that are more than registry/comment: 3951 is a real behaviour branch keyed
on the family; the `INKLING2_*` env names at 6668-8207 are read by shared
staging code but named for one arch.

### engine.hpp (12) - names only

- engine.hpp:7-8 comment naming qwen35.hpp, flint.hpp, inkling2.hpp
- engine.hpp:60 comment, qwen35moe q8_0
- engine.hpp:170 comment, qwen35moe cache-bias
- engine.hpp:275 comment, arch list
- engine.hpp:947 comment, qwen35moe
- engine.hpp:1115-1119 `INKLING2_STAGE_INFO` member comments
- engine.hpp:1377 comment, Flint expert count

All comments. No code branches on an arch here.

### kernels.cu (8) - comments only

- kernels.cu:164, 1476, 1508, 1530, 2134, 3342, 4163 comment "Flint"
- kernels.cu:2729 comment "Qwen35::route_block()"

### vision_registry.hpp (6) - a second registry

- vision_registry.hpp:8-9 comment
- vision_registry.hpp:25 `{"qwen35moe", true, "qwen3vl_merger", nullptr}`
- vision_registry.hpp:27 `{"flint", false, ...}`
- vision_registry.hpp:28 `{"inkling2", true, "inkling2v", nullptr}`
- vision_registry.hpp:56 comment, --help text

This is a per-arch table, so it is the same class of file as the family table.

### main.cpp (1)

- main.cpp:1 comment: "Qwen3.6, Flint and Inkling 2 from their GGUF files."

Stale text: it omits Qwen4.

### vision.cpp (2)

- vision.cpp:97 `case PROJECTOR_TYPE_INKLING2V:`
- vision.cpp:98 `mtmd_image_preprocessor_inkling2v`

A projector type, not a family branch.

### fattn.cu (2), fattn.hpp (1), fattn_test.cu (3), fdec128_test.cu (1), sink_attend_test.cu (2) - comments only

- fattn.hpp:6 comment, `Qwen35::attn`
- fattn.cu:255, 700 comment, head widths per family
- fattn_test.cu:44, 361, 377 comment
- fdec128_test.cu:4 comment
- sink_attend_test.cu:1, 50 comment

### mmq.cu (1), mmq_nvfp4_halves.cu (4)

- mmq.cu:20 comment
- mmq_nvfp4_halves.cu:16, 112, 116 comment
- mmq_nvfp4_halves.cu:117 `std::getenv("INKLING2_NVFP4_HALVES")` (code, an arch-named env switch in a shared kernel)

### qwen4.hpp (1) - own file, for the record

- qwen4.hpp:189 comment referencing `Qwen35`'s Block naming

Top three to fix first, by code weight rather than comment count:

1. `engine.cpp:3951` - a real behaviour branch on `Family::kInkling2` in shared host code.
2. `mmq_nvfp4_halves.cu:117` - an `INKLING2_*` switch read by a shared kernel.
3. `engine.cpp:6668-8207` - `INKLING2_*` env names read by shared staging code in engine.cpp.

The rest are comments, or the family table and the vision projector table, which
are the two places a registry lookup is allowed.

## 5. Libraries the `hyper` target links

From `dev/CMakeLists.txt:2062-2070` (the target block begins at 2037):

| library | note |
| --- | --- |
| strata_poly_mmq | project |
| strata_kernels | project |
| strata_spec | project |
| ggml-cpu | llama.cpp checkout |
| ggml-base | llama.cpp checkout |
| `${_strata_gpu_blas_target}` | cuBLAS (or HIP equivalent) |
| `${_strata_gpu_runtime_target}` | CUDA runtime |
| `${_strata_poly_driver}` | `CUDA::cuda_driver` when HIP is off; empty under HIP |
| Threads::Threads | system |
| mtmd | only when `STRATA_ENABLE_VISION` |
| llama | only when `STRATA_ENABLE_VISION` |

Compile definitions on the target: `STRATA_DEV_ENV_CUDA=1` always
(CMakeLists.txt:2054); `STRATA_ENABLE_VISION=1` when vision is on (2068).

Include directories: `${CMAKE_CURRENT_SOURCE_DIR}/include` and
`${_strata_gpu_include_directories}` (CMakeLists.txt:2051). Neither points at
this container. `dev/src/hyper` and `dev/src` are added for test targets
elsewhere, not for `hyper`.
