# ISOLATION - read-only audit of the Flint container

Scope: the engine sources at this folder root (111 files, of which 108 are the copied
snapshot). `deps/` is audited only where it answers a question. Every claim below names a
file and line. No file was edited to produce this audit.

## 1. Includes that leave this folder

797 include lines exist across the root sources. They fall into four classes.

### 1a. Quote includes resolved outside the folder

These are the only `"..."` includes whose name is not a file at this folder root.

| include | site |
| ------- | ---- |
| `ggml.h` | `cpu_experts.cpp:4`, `draft_cpu_bench.cpp:14`, `engine.cpp:27`, `expert_parity.cpp:18`, `mxfp4_test.cu:9`, `qwen4.cpp:30` |
| `ggml-cpu.h` | `cpu_experts.cpp:5`, `draft_cpu_bench.cpp:15`, `vision.cpp:26` |
| `gguf.h` | `vision.cpp:27` |
| `llama.h` | `vision.cpp:28` |
| `mtmd-image.h` | `vision.cpp:29` |
| `mtmd-helper.h` | `vision.cpp:30` |
| `clip.h` | `vision.cpp:24` |
| `clip-impl.h` | `vision.cpp:25` |
| `common.cuh` | `fattn_mma.cuh:14`, `mmq.cu:5`, `mmq_nvfp4.cu:9` |
| `cp-async.cuh` | `fattn_mma.cuh:15` |
| `mma.cuh` | `fattn_mma.cuh:16` |
| `fattn-common.cuh` | `fattn_mma.cuh:17` |
| `fattn-swizzle.cuh` | `fattn_mma.cuh:18` |
| `mmq.cuh` | `mmq.cu:6`, `mmq_nvfp4.cu:15` |
| `quantize.cuh` | `mmq.cu:7` |
| `../kernels/cuda/gdn_mma.cuh` | `gdn_mma_test.cu:5` |

All seventeen resolve in two places only: the pinned llama.cpp checkout (ggml, llama, mtmd,
clip and the llama.cpp CUDA kernels) and `deps/src/kernels/cuda/gdn_mma.cuh` for the relative
one (`deps/src/kernels/cuda/gdn_mma.cuh` exists). None reaches into another arch folder.

The remaining quote includes are `engine.hpp`, `flint.hpp`, `halves_policy.hpp`, `kernels.hpp`,
the other root headers, and `strata/...`; the `strata/...` group is 1b.

### 1b. `strata/...` includes

All 26 distinct `strata/...` headers used by the root sources resolve inside this container
under `deps/include/strata/...` (verified file by file). Counts and first sites:

| include | count | first sites |
| ------- | ----: | ----------- |
| `strata/hyper/kernels.hpp` | 25 | `attend_test.cu:6`, `engine.cpp:17`, `engine.hpp:21`, `fattn.hpp:13` |
| `strata/hyper/fwht.hpp` | 8 | `flint.cpp:6`, `fwht.cu:9`, `fwht_test.cu:10`, `inkling2.cpp:9` |
| `strata/kernels/native_mmvq.hpp` | 9 | `engine.cpp:23`, `expert_parity.cpp:16`, `flint.cpp:8`, `inkling2.cpp:10` |
| `strata/artifact/gguf_reader.hpp` | 3 | `expert_parity.cpp:14`, `qwen4_layout.hpp:10`, `runtime.hpp:6` |
| `strata/core/tail_policy.hpp` | 2 | `engine.cpp:21`, `main.cpp:26` |
| `strata/spec/draft_policy.hpp` | 2 | `guesses.hpp:19`, `main.cpp:28` |
| `strata/kernels/gdn_mma_policy.hpp` | 2 | `kernels.cu:9`, `qwen4_gdn_test.cu:15` |
| `strata/core/batch_finish.hpp` | 1 | `main.cpp:25` |
| `strata/core/batch_rows.hpp` | 1 | `engine.cpp:18` |
| `strata/core/conversation_file.hpp` | 1 | `main.cpp:21` |
| `strata/core/conversation_memory.hpp` | 1 | `main.cpp:22` |
| `strata/core/device.hpp` | 1 | `main.cpp:23` |
| `strata/core/expert_policy.hpp` | 1 | `engine.hpp:19` |
| `strata/core/expert_prefetch.hpp` | 1 | `engine.hpp:20` |
| `strata/core/family_split.hpp` | 1 | `engine.cpp:19` |
| `strata/core/gpu_lane.hpp` | 1 | `main.cpp:24` |
| `strata/core/gpu_tier.hpp` | 1 | `kernels.cu:5` |
| `strata/core/hold_quota.hpp` | 1 | `engine.cpp:20` |
| `strata/core/logit_guard.hpp` | 1 | `main.cpp:27` |
| `strata/core/window_budget.hpp` | 1 | `engine.cpp:22` |
| `strata/kernels/dp4a.hpp` | 1 | `kernels.cu:6` |
| `strata/kernels/q8_1_finite.hpp` | 1 | `qwen4_attn_chain.cu:14` |
| `strata/platform/memory.hpp` | 1 | `engine.cpp:24` |
| `strata/platform/utf8_path.hpp` | 1 | `engine.cpp:25` |
| `strata/spec/suffix_drafter.hpp` | 1 | `main.cpp:29` |

One more `strata/...` include is written with angle brackets, `strata/platform/cpu_relax.hpp`
at `cpu_experts.cpp:10` and `engine.cpp:43`; it also resolves in
`deps/include/strata/platform/cpu_relax.hpp`.

Conclusion: the container is self-contained for its own headers. Nothing here includes a
path under `arch/qwen35`, `arch/inkling2` or `arch/qwen4`.

### 1c. Angle-bracket standard library headers

| header | count | first sites |
| ------ | ----: | ----------- |
| `algorithm` | 45 | `attend_test.cu:11`, `conversations.hpp:18`, `cpu_experts.cpp:7` |
| `array` | 4 | `q35_scratch_arena.hpp:4`, `qwen4_ple.hpp:30` |
| `atomic` | 6 | `cpu_experts.hpp:8`, `engine.cpp:33`, `engine.hpp:23` |
| `bit` | 1 | `engine.cpp:34` |
| `cctype` | 1 | `qwen4_ple.cpp:23` |
| `cerrno` | 2 | `main_cli_env.hpp:9`, `qwen4_ple.cpp:24` |
| `cfloat` | 1 | `mmq_tiles_test.cu:15` |
| `chrono` | 12 | `conversations.hpp:19`, `draft_cpu_bench.cpp:18`, `engine.cpp:35` |
| `climits` | 1 | `kernels.cu:17` |
| `cmath` | 40 | `attend_test.cu:12`, `cpu_experts.cpp:8`, `dev_steps.cpp:5` |
| `condition_variable` | 5 | `engine.cpp:37`, `engine.hpp:25`, `main.cpp:38` |
| `csignal` | 1 | `main.cpp:39` |
| `cstdarg` | 1 | `dev_log.cpp:6` |
| `cstddef` | 20 | `engine.hpp:26`, `expert_hint.hpp:48`, `fattn.hpp:15` |
| `cstdint` | 28 | `conversations.hpp:20`, `cpu_experts.hpp:9`, `engine.hpp:27` |
| `cstdio` | 45 | `attend_test.cu:13`, `conversations.hpp:21`, `dev_env.cpp:11` |
| `cstdlib` | 40 | `conversations_test.cpp:8`, `cpu_pin_list.hpp:10`, `dev_env.cpp:12` |
| `cstring` | 35 | `attend_test.cu:14`, `conversations_test.cpp:9`, `cpu_experts.cpp:9` |
| `cwchar` | 1 | `spill.cpp:8` |
| `deque` | 3 | `engine.hpp:28`, `main.cpp:43`, `spill.cpp:9` |
| `exception` | 1 | `engine.cpp:41` |
| `filesystem` | 2 | `engine.cpp:42`, `main.cpp:44` |
| `fstream` | 3 | `draft_cpu_bench.cpp:23`, `gdn_mma_state_test.cpp:7`, `main.cpp:45` |
| `functional` | 5 | `conversations.hpp:22`, `cpu_experts.hpp:10`, `main.cpp:46` |
| `initializer_list` | 1 | `gdn_mma_control_test.cpp:5` |
| `iostream` | 1 | `main.cpp:47` |
| `iterator` | 1 | `gdn_mma_state_test.cpp:8` |
| `limits` | 3 | `q35_scratch_arena.hpp:6`, `q35_scratch_arena_test.cpp:6`, `qwen4_ple.cpp:30` |
| `map` | 3 | `engine.hpp:29`, `expert_parity.cpp:26`, `vision.cpp:16` |
| `memory` | 6 | `conversations.hpp:23`, `cpu_experts.hpp:11`, `engine.hpp:30` |
| `mutex` | 8 | `cpu_experts.cpp:11`, `cpu_experts.hpp:12`, `engine.cpp:44` |
| `new` | 4 | `conversations.hpp:24`, `engine.cpp:45`, `qwen4_ple.cpp:31` |
| `numeric` | 5 | `cpu_experts.cpp:12`, `dev_steps.cpp:7`, `engine.cpp:46` |
| `optional` | 2 | `engine.hpp:32`, `gdn_mma_control_test.cpp:6` |
| `random` | 23 | `attend_test.cu:15`, `conversations_test.cpp:10`, `expert_parity.cpp:27` |
| `set` | 1 | `expert_parity.cpp:28` |
| `sstream` | 1 | `gdn_mma_state_test.cpp:9` |
| `stdexcept` | 25 | `cpu_experts.cpp:13`, `engine.cpp:47`, `expert_parity.cpp:29` |
| `string` | 32 | `cpu_experts.hpp:13`, `cpu_pin_list.hpp:11`, `dev_env.cpp:14` |
| `thread` | 9 | `conversations_test.cpp:11`, `cpu_experts.hpp:14`, `engine.cpp:48` |
| `tuple` | 1 | `expert_parity.cpp:30` |
| `type_traits` | 1 | `kernels.cu:23` |
| `unordered_map` | 3 | `engine.cpp:49`, `main.cpp:53`, `runtime.hpp:17` |
| `unordered_set` | 1 | `qwen4_ple.cpp:35` |
| `utility` | 7 | `attend_test.cu:16`, `conversations.hpp:25`, `cpu_experts.hpp:15` |
| `vector` | 43 | `attend_test.cu:17`, `conversations.hpp:26`, `cpu_experts.hpp:16` |

### 1d. Angle-bracket toolkit and OS headers

CUDA toolkit (external, by design):

| header | count | first sites |
| ------ | ----: | ----------- |
| `cuda_runtime.h` | 38 | `attend_test.cu:9`, `dev_env.cpp:19`, `engine.cpp:30` |
| `cuda_fp16.h` | 18 | `attend_test.cu:8`, `fattn_test.cu:27`, `fdec128_test.cu:13` |
| `cublas_v2.h` | 5 | `dev_env.cpp:18`, `fattn_test.cu:26`, `gemm_small_test.cu:8` |
| `cuda.h` | 2 | `engine.cpp:29`, `main.cpp:31` |
| `mma.h` | 1 | `mmq_nvfp4_halves.cu:22` |

OS and CPU headers (external, by design):

| header | count | first sites |
| ------ | ----: | ----------- |
| `windows.h` | 6 | `dev_env.cpp:29`, `engine.cpp:62`, `main.cpp:66` |
| `winternl.h` | 1 | `dev_env.cpp:30` |
| `psapi.h` | 1 | `engine.cpp:64` |
| `intrin.h` | 2 | `dev_env.cpp:32`, `stage_copy_test.cpp:8` |
| `emmintrin.h` | 2 | `stage_copy.hpp:9`, `stage_copy_test.cpp:11` |
| `immintrin.h` | 2 | `draft_cpu_bench.cpp:28`, `engine.cpp:63` |
| `cpuid.h` | 1 | `dev_env.cpp:34` |
| `unistd.h` | 5 | `dev_env.cpp:38`, `engine.cpp:56`, `qwen4_ple.cpp:45` |
| `fcntl.h` | 3 | `engine.cpp:53`, `qwen4_ple.cpp:42`, `spill.cpp:23` |
| `sched.h` | 2 | `engine.cpp:52`, `main.cpp:57` |
| `sys/mman.h` | 4 | `engine.cpp:54`, `qwen4_ple.cpp:43`, `spill.cpp:24` |
| `sys/mount.h` | 1 | `spill.cpp:26` |
| `sys/resource.h` | 1 | `engine.cpp:55` |
| `sys/stat.h` | 1 | `qwen4_ple.cpp:44` |
| `sys/utsname.h` | 1 | `dev_env.cpp:37` |
| `sys/vfs.h` | 1 | `spill.cpp:28` |

## 2. `extern "C"` symbols defined here

Exactly one at the folder root:

- `main.cpp:103` - `extern "C" void stop_signal_handler(int)`, a POSIX signal handler in the
  non-Windows branch of `main.cpp`. It stores one atomic flag (`main.cpp:105`).

The `deps/` copy holds no `extern "C"` definition.

## 3. Definitions of `main(`

29 definitions at the folder root, one per test or bench translation unit. Only
`main.cpp:2214` is the engine binary's entry point; the rest are test/bench executables.

C++ translation units:

| file:line | file:line |
| --------- | --------- |
| `conversations_test.cpp:545` | `draft_cpu_bench.cpp:196` |
| `draft_race_test.cpp:55` | `expert_parity.cpp:69` |
| `gdn_mma_control_test.cpp:36` | `gdn_mma_state_test.cpp:35` |
| `guesses_test.cpp:193` | `kv_q8_test.cpp:221` |
| `main.cpp:2214` | `q35_scratch_arena_test.cpp:101` |
| `stage_copy_test.cpp:146` | `workers_test.cpp:13` |

CUDA translation units:

| file:line | file:line |
| --------- | --------- |
| `attend_test.cu:104` | `fattn_test.cu:339` |
| `fdec128_test.cu:210` | `fwht_test.cu:108` |
| `gdn_mma_test.cu:161` | `gemm_small_test.cu:49` |
| `ink_kv_fmt_test.cu:228` | `mmq_tiles_test.cu:136` |
| `mxfp4_test.cu:142` | `norm_q8_test.cu:64` |
| `qwen4_attend_flash_test.cu:506` | `qwen4_attend_mask_test.cu:483` |
| `qwen4_gdn_test.cu:540` | `qwen4_kv_fmt_test.cu:281` |
| `route_test.cu:115` | `sink_attend_test.cu:256` |
| `store_rot_test.cu:73` | |

Not counted: `deps/` holds 92 more `main(` definitions, all copies of test and bench sources
under `deps/src/kernels`, `deps/src/core`, `deps/src/spec` and `deps/src/platform`. None is
in the `add_executable(hyper ...)` list, so none links into the engine.

## 4. Blast radius: other arch names in shared files

80 lines in this folder name `qwen35`, `inkling2` or `qwen4` outside the 49 other-arch files.
They are grouped below. This is the worklist for making the container truly Flint-only.

### 4a. Shared engine includes another arch's header (highest risk)

- `engine.cpp:11` - `#include "inkling2.hpp"`
- `engine.cpp:14` - `#include "qwen35.hpp"`
- `engine.cpp:15` - `#include "qwen4.hpp"`
- `main.cpp:17` - `#include "qwen4_ple.hpp"`

The host (`main.cpp`) reaching into Qwen4's PLE header is the clearest boundary defect: the
host itself depends on one arch's file.

### 4b. Registry rows and factory (the sanctioned door, still shared)

- `engine.cpp:1992` - `enum class Family { kQwen36, kFlint, kInkling2, kQwen4 };`
- `engine.cpp:2018` - `kQwen36` row, arch strings `qwen35moe`
- `engine.cpp:2023` - `kInkling2` row, arch string `inkling2`
- `engine.cpp:2028` - `kQwen4` row, arch string `qwen4exp`
- `engine.cpp:2042`, `2045`, `2046`, `2047` - arch-string to family table
- `engine.cpp:2157` - `case Family::kQwen36: return std::make_unique<Qwen35>();`
- `engine.cpp:2159` - `case Family::kInkling2: return std::make_unique<Inkling2>();`
- `engine.cpp:2160` - `case Family::kQwen4: return std::make_unique<Qwen4>();`
- `engine.cpp:2933` - comment on Qwen4 admission
- `engine.cpp:3951` - `if (runner && runner->family != Family::kInkling2)`
- `engine.cpp:4905` - comment naming Qwen4's expert count

This group is expected while four units share one host. It is not Flint's file anyway, which
is exactly why it must not be edited for Flint.

### 4c. Qwen4 knobs in the host CLI

- `main.cpp:1529`, `1530`, `1531`, `1631`, `1701` - `strata::poly::qwen4::PleTable` use
- `main.cpp:1644` - `std::getenv("STRATA_QWEN4_IDX_KV")`
- `main.cpp:1951`, `1952`, `1953`, `1954`, `1955` - help text for `--ple-cache-mb`,
  `--qsa-top`, `--idx-kv`
- `main.cpp:2306`, `2309`, `2316`, `2321` - knob dispatch to `STRATA_QWEN4_*`
- `main.cpp:2721` - `std::getenv("STRATA_QWEN4_IDX_KV")` again

### 4d. Inkling 2 fields and env in the shared engine

- `engine.hpp:7`, `engine.hpp:8` - header comment naming `qwen35.hpp`, `inkling2.hpp`
- `engine.hpp:60`, `170`, `275`, `358`, `385`, `714`, `723`, `947` - field comments naming
  qwen35moe, Qwen4, clover_moe
- `engine.hpp:1115`-`1119` - five `INKLING2_STAGE_INFO` counters on the shared `Engine` class
- `engine.cpp:6668`, `6991`, `8081`, `8129`, `8203`, `8207` - `INKLING2_*` comments and
  `std::getenv` calls
- `mmq.cu:20`, `mmq_nvfp4_halves.cu:16`, `112`, `116`, `117` - `INKLING2_NVFP4_HALVES`
  env and comments

### 4e. Shared kernel and policy comments

- `kernels.cu:2729` - comment naming `Qwen35::route_block()`
- `halves_policy.hpp:6`, `halves_policy.hpp:32` - Qwen4 window-halves comments
- `fattn.hpp:6` - comment naming `Qwen35::attn`
- `fattn_test.cu:44`, `377` - comments naming `Qwen35`
- `subsystem_log.hpp:2` - comment naming Qwen4's PLE table

### 4f. Vision registry

- `vision_registry.hpp:8`, `9` - comment naming Qwen3.6, Inkling 2, Qwen4
- `vision_registry.hpp:25` - `{"qwen35moe", ...}` row
- `vision_registry.hpp:28` - `{"inkling2", ...}` row
- `vision_registry.hpp:29` - `{"qwen4exp", ...}` row
- `vision_registry.hpp:56` - `--help` join text naming Qwen3.6 and Inkling 2
- `vision.cpp:97`, `98` - `PROJECTOR_TYPE_INKLING2V` and
  `mtmd_image_preprocessor_inkling2v`

Top five lines to fix first, in order of coupling caused:

1. `main.cpp:17` - the host includes `qwen4_ple.hpp`.
2. `engine.cpp:11`, `14`, `15` - the shared engine includes all three arch headers.
3. `engine.hpp:1115`-`1119` - Inkling 2 staging state on the shared `Engine` class.
4. `main.cpp:1529`-`2721` - Qwen4 PLE and env knobs in the host CLI.
5. `vision.cpp:97`, `98` - Inkling 2 projector type in shared vision code.

## 5. Libraries the `hyper` target links

From `dev/CMakeLists.txt` lines 2062-2069, with the target values set at lines 294-299:

| library | source |
| ------- | ------ |
| `strata_poly_mmq` | repository target |
| `strata_kernels` | repository target |
| `strata_spec` | repository target |
| `ggml-cpu` | pinned llama.cpp checkout |
| `ggml-base` | pinned llama.cpp checkout |
| `CUDA::cublas` | CUDA toolkit (`_strata_gpu_blas_target`, line 298) |
| `CUDA::cudart_static` | CUDA toolkit (`_strata_gpu_runtime_target`, line 294; line 296 uses the shared `CUDA::cudart` when static is unavailable) |
| `CUDA::cuda_driver` | CUDA toolkit (`_strata_poly_driver`, line 2060; empty under HIP, line 2058) |
| `Threads::Threads` | host thread library |
| `mtmd`, `llama` | only when `STRATA_ENABLE_VISION` is on (line 2069) |

Include directories for the target: `include/` and the CUDA toolkit include directory
(line 2051). The container supplies `include/` through `deps/include/`.

Nothing links against another arch library, because there is only one engine binary and no
per-arch library exists.
