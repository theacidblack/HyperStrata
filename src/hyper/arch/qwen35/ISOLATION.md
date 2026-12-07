# qwen35 isolation audit

Read-only audit of `dev\src\hyper\arch\qwen35\`. Every claim carries `file:line`.
Scope: the 108 engine files at the folder root; `deps\` is excluded (it is a
byte-verified copy, and it is the folder's own payload, not an escape). Paths
without a directory are relative to this folder. No file was edited to produce
this audit.

Summary: 98 includes leave the folder (70 quoted `strata/...`, 2 angle-bracket
`strata/...`, 26 third-party), plus 582 system headers. One `extern "C"` symbol
is defined here. 29 files define `main()`. 90 lines in 15 shared files name
another arch. The `hyper` target links 9 libraries.

## 1. Includes that leave this folder

### 1.1 Project headers, quoted (`strata/...`): 70 occurrences, 26 headers

All 26 resolve inside `deps\include\`, so the container satisfies them locally;
they still cross the folder boundary. None of them resolves to another arch.

| target | n | file:line |
| --- | --- | --- |
| `strata/artifact/gguf_reader.hpp` | 3 | `expert_parity.cpp:14`, `qwen4_layout.hpp:10`, `runtime.hpp:6` |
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
| `strata/core/tail_policy.hpp` | 2 | `engine.cpp:21`, `main.cpp:26` |
| `strata/core/window_budget.hpp` | 1 | `engine.cpp:22` |
| `strata/hyper/fwht.hpp` | 8 | `flint.cpp:6`, `fwht.cu:9`, `fwht_test.cu:10`, `inkling2.cpp:9`, `inkling2.cu:10`, `kernels.cu:4`, `qwen35.cpp:10`, `store_rot_test.cu:9` |
| `strata/hyper/kernels.hpp` | 25 | `attend_test.cu:6`, `engine.cpp:17`, `engine.hpp:21`, `expert_parity.cpp:15`, `fattn.hpp:13`, `fattn_test.cu:24`, `fdec128_test.cu:11`, `flint.cpp:7`, `gdn_mma_test.cu:2`, `gemm_small_test.cu:6`, `inkling2.cpp:11`, `inkling2.cu:11`, `inkling2_kernels.hpp:5`, `ink_kv_fmt_test.cu:17`, `kernels.cu:3`, `kv_q8_test.cpp:10`, `norm_q8_test.cu:7`, `qwen35.cpp:11`, `qwen4.cpp:27`, `qwen4_attend_mask_test.cu:9`, `qwen4_gdn_test.cu:12`, `qwen4_kv_fmt_test.cu:16`, `route_test.cu:8`, `sink_attend_test.cu:11`, `store_rot_test.cu:10` |
| `strata/kernels/dp4a.hpp` | 1 | `kernels.cu:6` |
| `strata/kernels/gdn_mma.hpp` | 1 | `gdn_mma.hpp:3` |
| `strata/kernels/gdn_mma_policy.hpp` | 2 | `kernels.cu:9`, `qwen4_gdn_test.cu:15` |
| `strata/kernels/native_mmvq.hpp` | 9 | `engine.cpp:23`, `expert_parity.cpp:16`, `flint.cpp:8`, `inkling2.cpp:10`, `mxfp4_test.cu:7`, `norm_q8_test.cu:6`, `qwen35.cpp:12`, `qwen4.cpp:28`, `qwen4_gdn.cu:28` |
| `strata/kernels/q8_1_finite.hpp` | 1 | `qwen4_attn_chain.cu:14` |
| `strata/platform/memory.hpp` | 1 | `engine.cpp:24` |
| `strata/platform/utf8_path.hpp` | 1 | `engine.cpp:25` |
| `strata/spec/draft_policy.hpp` | 2 | `guesses.hpp:19`, `main.cpp:28` |
| `strata/spec/suffix_drafter.hpp` | 1 | `main.cpp:29` |

### 1.2 Project header, angle brackets: 2 occurrences

| target | file:line |
| --- | --- |
| `<strata/platform/cpu_relax.hpp>` | `cpu_experts.cpp:10`, `engine.cpp:43` |

### 1.3 Third-party and relative includes: 26 occurrences

None of these is in `deps\`. They come from the CUDA toolkit or the pinned
llama.cpp checkout, and one (`../kernels/cuda/gdn_mma.cuh`) is a relative path
out of this folder.

| target | n | file:line | supplied by |
| --- | --- | --- | --- |
| `ggml.h` | 6 | `cpu_experts.cpp:4`, `draft_cpu_bench.cpp:14`, `engine.cpp:27`, `expert_parity.cpp:18`, `mxfp4_test.cu:9`, `qwen4.cpp:30` | pinned llama.cpp |
| `ggml-cpu.h` | 3 | `cpu_experts.cpp:5`, `draft_cpu_bench.cpp:15`, `vision.cpp:26` | pinned llama.cpp |
| `gguf.h` | 1 | `vision.cpp:27` | pinned llama.cpp |
| `llama.h` | 1 | `vision.cpp:28` | pinned llama.cpp |
| `clip.h` | 1 | `vision.cpp:24` | pinned llama.cpp |
| `clip-impl.h` | 1 | `vision.cpp:25` | pinned llama.cpp |
| `mtmd-image.h` | 1 | `vision.cpp:29` | pinned llama.cpp |
| `mtmd-helper.h` | 1 | `vision.cpp:30` | pinned llama.cpp |
| `common.cuh` | 3 | `fattn_mma.cuh:14`, `mmq.cu:5`, `mmq_nvfp4.cu:9` | pinned llama.cpp |
| `mmq.cuh` | 2 | `mmq.cu:6`, `mmq_nvfp4.cu:15` | pinned llama.cpp |
| `mma.cuh` | 1 | `fattn_mma.cuh:16` | pinned llama.cpp |
| `cp-async.cuh` | 1 | `fattn_mma.cuh:15` | pinned llama.cpp |
| `fattn-common.cuh` | 1 | `fattn_mma.cuh:17` | pinned llama.cpp |
| `fattn-swizzle.cuh` | 1 | `fattn_mma.cuh:18` | pinned llama.cpp |
| `quantize.cuh` | 1 | `mmq.cu:7` | pinned llama.cpp |
| `../kernels/cuda/gdn_mma.cuh` | 1 | `gdn_mma_test.cu:5` | `dev\src\kernels\cuda\` (outside the container) |

### 1.4 System and toolkit headers: 584 angle-bracket includes

582 are C++ standard library, Windows/POSIX or CUDA toolkit headers; 2 are the
project header in 1.2. Counts by header (occurrences, not lines):

| header | n | header | n | header | n |
| --- | --- | --- | --- | --- | --- |
| `algorithm` | 45 | `cstdio` | 45 | `vector` | 43 |
| `cmath` | 40 | `cstdlib` | 40 | `cuda_runtime.h` | 38 |
| `cstring` | 35 | `string` | 32 | `cstdint` | 28 |
| `stdexcept` | 25 | `random` | 23 | `cstddef` | 20 |
| `cuda_fp16.h` | 18 | `chrono` | 12 | `thread` | 9 |
| `mutex` | 8 | `utility` | 7 | `atomic` | 6 |
| `memory` | 6 | `windows.h` | 6 | `cublas_v2.h` | 5 |
| `condition_variable` | 5 | `functional` | 5 | `numeric` | 5 |
| `unistd.h` | 5 | `array` | 4 | `new` | 4 |
| `sys/mman.h` | 4 | `deque` | 3 | `fcntl.h` | 3 |
| `filesystem` | 3 | `fstream` | 3 | `limits` | 3 |
| `map` | 3 | `unordered_map` | 3 | `cerrno` | 2 |
| `cuda.h` | 2 | `emmintrin.h` | 2 | `immintrin.h` | 2 |
| `intrin.h` | 2 | `optional` | 2 | `sched.h` | 2 |
| `strata/platform/cpu_relax.hpp` | 2 | `bit` | 1 | `cctype` | 1 |
| `cfloat` | 1 | `climits` | 1 | `cpuid.h` | 1 |
| `csignal` | 1 | `cstdarg` | 1 | `cwchar` | 1 |
| `exception` | 1 | `initializer_list` | 1 | `iostream` | 1 |
| `iterator` | 1 | `mma.h` | 1 | `psapi.h` | 1 |
| `set` | 1 | `sstream` | 1 | `sys/mount.h` | 1 |
| `sys/resource.h` | 1 | `sys/stat.h` | 1 | `sys/utsname.h` | 1 |
| `sys/vfs.h` | 1 | `tuple` | 1 | `type_traits` | 1 |
| `unordered_set` | 1 | `winternl.h` | 1 | | |

## 2. extern "C" symbols defined here

One definition in the whole folder.

| symbol | file:line | note |
| --- | --- | --- |
| `stop_signal_handler(int)` | `main.cpp:103` | signal handler; body is one atomic store. Defined only under the non-Windows branch (`main.cpp:101-102` closes `#else`); the Windows path uses `SetConsoleCtrlHandler`. |

No `extern "C" { }` block and no other `extern "C"` definition was found in the
26 `.cpp`, 46 `.hpp`, 34 `.cu` and 2 `.cuh` files at the root.

## 3. Definitions of main(, per file

29 files. Only one is in the engine binary (`main.cpp`); the rest are test and
bench executables.

| file:line | signature |
| --- | --- |
| `main.cpp:2214` | `int main(int argc, char** argv)` |
| `conversations_test.cpp:545` | `int main()` |
| `draft_cpu_bench.cpp:196` | `int main(int argc, char** argv)` |
| `draft_race_test.cpp:55` | `int main(int argc, char** argv)` |
| `expert_parity.cpp:69` | `int main(int argc, char** argv)` |
| `gdn_mma_control_test.cpp:36` | `int main()` |
| `gdn_mma_state_test.cpp:35` | `int main(int argc, char** argv)` |
| `guesses_test.cpp:193` | `int main()` |
| `kv_q8_test.cpp:221` | `int main()` |
| `q35_scratch_arena_test.cpp:101` | `int main()` |
| `stage_copy_test.cpp:146` | `int main()` |
| `workers_test.cpp:13` | `int main()` |
| `attend_test.cu:104` | `int main()` |
| `fattn_test.cu:339` | `int main(int argc, char** argv)` |
| `fdec128_test.cu:210` | `int main() { return fdec128_check(); }` |
| `fwht_test.cu:108` | `int main()` |
| `gdn_mma_test.cu:161` | `int main()` |
| `gemm_small_test.cu:49` | `int main()` |
| `ink_kv_fmt_test.cu:228` | `int main()` |
| `mmq_tiles_test.cu:136` | `int main()` |
| `mxfp4_test.cu:142` | `int main()` |
| `norm_q8_test.cu:64` | `int main()` |
| `qwen4_attend_flash_test.cu:506` | `int main() { return run(); }` |
| `qwen4_attend_mask_test.cu:483` | `int main() { return run(); }` |
| `qwen4_gdn_test.cu:540` | `int main() { return run(); }` |
| `qwen4_kv_fmt_test.cu:281` | `int main()` |
| `route_test.cu:115` | `int main()` |
| `sink_attend_test.cu:256` | `int main(int argc, char** argv)` |
| `store_rot_test.cu:73` | `int main()` |

## 4. Mentions of another arch in shared engine files

Scan: the 58 root files that are not `qwen35*`, `q35_*`, `gdn_mma*`, `flint*`,
`inkling2*`, `qwen4*`, searched for `flint|inkling2|qwen4`. Result: 90 lines in
15 files. This is the blast-radius worklist: every line below is a file shared
by all four arches.

### 4.1 engine.cpp - 29 lines (the registry and the factory)

| file:line | kind |
| --- | --- |
| `engine.cpp:10` | include `flint.hpp` |
| `engine.cpp:11` | include `inkling2.hpp` |
| `engine.cpp:15` | include `qwen4.hpp` |
| `engine.cpp:1942` | comment, Flint NanoPlus block sizes |
| `engine.cpp:1992` | code: `enum class Family { kQwen36, kFlint, kInkling2, kQwen4 }` |
| `engine.cpp:2010` | doc comment, Qwen4 deferred path |
| `engine.cpp:2019` | registry row `"flint"` |
| `engine.cpp:2023` | registry row `"inkling2"` |
| `engine.cpp:2024` | comment, Qwen4 KV default |
| `engine.cpp:2028` | registry row `"qwen4exp"` |
| `engine.cpp:2038` | comment, inkling2_loop layout |
| `engine.cpp:2040` | comment, inkling2 block count |
| `engine.cpp:2044` | code: arch string `"flint"` -> `kFlint` |
| `engine.cpp:2045` | code: arch string `"inkling2"` -> `kInkling2` |
| `engine.cpp:2046` | code: arch string `"inkling2_loop"` -> `kInkling2` |
| `engine.cpp:2047` | code: arch string `"qwen4exp"` -> `kQwen4` |
| `engine.cpp:2158` | code: `case Family::kFlint: return make_unique<Flint>()` |
| `engine.cpp:2159` | code: `case Family::kInkling2: return make_unique<Inkling2>()` |
| `engine.cpp:2160` | code: `case Family::kQwen4: return make_unique<Qwen4>()` |
| `engine.cpp:2933` | comment, Qwen4 v1 admission |
| `engine.cpp:3951` | code: `runner->family != Family::kInkling2` |
| `engine.cpp:4592` | comment, Flint cache size |
| `engine.cpp:4905` | comment, Qwen4 expert count |
| `engine.cpp:6668` | comment, INKLING2_STAGE_INFO |
| `engine.cpp:6991` | comment, INKLING2_NVFP4_HALVES |
| `engine.cpp:8081` | code: `getenv("INKLING2_STAGE_INFO")` |
| `engine.cpp:8129` | code: `getenv("INKLING2_STAGE_LOG")` |
| `engine.cpp:8203` | code: `getenv("INKLING2_GROUP_MAX")` |
| `engine.cpp:8207` | code: `stage_group_cap_why = "INKLING2_GROUP_MAX"` |

### 4.2 main.cpp - 18 lines (Qwen4 PLE and Qwen4 flags)

| file:line | kind |
| --- | --- |
| `main.cpp:1` | comment: "Qwen3.6, Flint and Inkling 2" |
| `main.cpp:17` | include `qwen4_ple.hpp` |
| `main.cpp:1529` | code: `strata::poly::qwen4::ple_live_table()` |
| `main.cpp:1530` | code: `strata::poly::qwen4::PleTable::Stats` |
| `main.cpp:1531` | code: `qwen4::PleTable::Stats{}` |
| `main.cpp:1631` | code: `ple->stats()` on a Qwen4 table |
| `main.cpp:1644` | code: `getenv("STRATA_QWEN4_IDX_KV")` |
| `main.cpp:1701` | code: `qwen4::ple_request_line(...)` |
| `main.cpp:1951` | help text, `--ple-cache-mb` (Qwen4) |
| `main.cpp:1952` | help text, `STRATA_QWEN4_PLE_CACHE_MB` |
| `main.cpp:1953` | help text, `--qsa-top` (Qwen4) |
| `main.cpp:1954` | help text, `STRATA_QWEN4_QSA_TOP` |
| `main.cpp:1955` | help text, `--idx-kv` (Qwen4) |
| `main.cpp:2306` | comment, Qwen4's two knobs |
| `main.cpp:2309` | code: `STRATA_QWEN4_PLE_CACHE_MB` / `STRATA_QWEN4_QSA_TOP` |
| `main.cpp:2316` | comment + code, indexer cache is a Qwen4 knob |
| `main.cpp:2321` | code: `apply_text_env(..., "STRATA_QWEN4_IDX_KV", ...)` |
| `main.cpp:2721` | code: `getenv("STRATA_QWEN4_IDX_KV")` |

### 4.3 engine.hpp - 13 lines

| file:line | kind |
| --- | --- |
| `engine.hpp:7` | comment: `Engine` is what every arch shares |
| `engine.hpp:8` | comment: examples `flint.hpp`, `inkling2.hpp` |
| `engine.hpp:275` | doc: arch string list incl. `flint`, `inkling2`, `qwen4exp` |
| `engine.hpp:358` | doc: Qwen4 per-layer embedding |
| `engine.hpp:385` | doc: Qwen4 PLE reads |
| `engine.hpp:714` | doc: Qwen4 four-stream output |
| `engine.hpp:723` | doc: Qwen4 four streams |
| `engine.hpp:1115` | field comment, INKLING2_STAGE_INFO (`stage_kept_`, `stage_recopy_`) |
| `engine.hpp:1116` | field comment, INKLING2_STAGE_INFO (`stage_copies_`) |
| `engine.hpp:1117` | field comment, INKLING2_STAGE_INFO (`stage_moved_`) |
| `engine.hpp:1118` | field comment, INKLING2_STAGE_INFO (`stage_seen_`) |
| `engine.hpp:1119` | field comment, INKLING2_STAGE_INFO (`stage_calls_`, `stage_groups_`) |
| `engine.hpp:1377` | comment, Flint expert count |

### 4.4 kernels.cu - 7 lines (all comments)

`kernels.cu:164` (Flint prefill timing), `kernels.cu:1476` (Flint's key groups),
`kernels.cu:1508` (Flint head 128), `kernels.cu:1530` (Flint head 128),
`kernels.cu:2134` (Flint head 128), `kernels.cu:3342` (Flint q4 rows),
`kernels.cu:4163` (Flint is the family for this path).

### 4.5 mmq_nvfp4_halves.cu - 4 lines

`mmq_nvfp4_halves.cu:16` (comment), `:112` (comment), `:116` (comment),
`:117` (code: `getenv("INKLING2_NVFP4_HALVES")`).

### 4.6 vision_registry.hpp - 4 lines (code: one row per arch)

`vision_registry.hpp:9` (comment), `:27` (`{"flint", false, ...}`),
`:28` (`{"inkling2", true, "inkling2v", nullptr}`),
`:29` (`{"qwen4exp", true, "qwen3vl_merger", nullptr}`).

### 4.7 Remaining 15 lines

| file:line | kind |
| --- | --- |
| `fattn.cu:255` | comment: 256-wide head (Flint, Inkling 2) |
| `fattn.cu:700` | comment: 256 for Flint and Inkling 2, 128 for Qwen3.6 |
| `fattn_test.cu:361` | comment: 256 (Flint, Inkling 2) and 128 (Qwen3.6) |
| `fdec128_test.cu:4` | comment: kernel written for 256-wide head |
| `halves_policy.hpp:6` | comment: Qwen4 mirror found the bug |
| `halves_policy.hpp:32` | doc: an arch that refuses (Qwen4) |
| `ink_kv_fmt_test.cu:16` | include `inkling2_kernels.hpp` |
| `ink_kv_fmt_test.cu:194` | comment: `Inkling2::next_layer` order |
| `ink_kv_fmt_test.cu:318` | comment: `inkling2_kernels.hpp` pointers |
| `mmq.cu:20` | comment: `INKLING2_NVFP4_HALVES` |
| `sink_attend_test.cu:1` | comment: Flint's attention |
| `sink_attend_test.cu:50` | comment: Flint's q4_0 caches |
| `subsystem_log.hpp:2` | comment: Qwen4 PLE n-gram table |
| `vision.cpp:97` | code: `case PROJECTOR_TYPE_INKLING2V:` |
| `vision.cpp:98` | code: `make_unique<mtmd_image_preprocessor_inkling2v>` |

### 4.8 What the worklist means

Lines that carry behaviour, not prose, are the real coupling: `engine.cpp:10-15`
(other-arch includes in the shared translation unit), `engine.cpp:1992`,
`engine.cpp:2044-2047`, `engine.cpp:2158-2160` (family enum, arch strings,
factory), `main.cpp:17` and `main.cpp:1529-1701`, `main.cpp:2306-2321`,
`main.cpp:2721` (Qwen4 PLE and flags in the shared CLI), `vision_registry.hpp:27-29`
(one row per arch), `vision.cpp:97-98`, `engine.cpp:8081-8207` and
`mmq_nvfp4_halves.cu:117` (Inkling 2 environment knobs read from shared code).
The other 60-odd lines are comments that name an arch to explain a shared
constant; they cost nothing at run time but they are why the shared files read
as four-arch files.

## 5. Libraries the hyper target links

From `dev\CMakeLists.txt:2062-2064`, unconditional:

| library | what |
| --- | --- |
| `strata_poly_mmq` | the project's quantized matmul / MMA objects (built from `src/hyper/mmq*.cu`; also carries the optional `strata_gdn_mma` link and `STRATA_POLY_GDN_MMA`) |
| `strata_kernels` | shared kernels object library |
| `strata_spec` | draft/speculative decoding support |
| `ggml-cpu` | ggml CPU backend, from the pinned llama.cpp tree |
| `ggml-base` | ggml core, from the pinned llama.cpp tree |
| `${_strata_gpu_blas_target}` | cuBLAS (CUDA build) |
| `${_strata_gpu_runtime_target}` | CUDA runtime |
| `${_strata_poly_driver}` | `CUDA::cuda_driver`; empty under `STRATA_ENABLE_HIP` (`dev\CMakeLists.txt:2057-2061`) |
| `Threads::Threads` | host threads |

Conditional, `dev\CMakeLists.txt:2067-2069`: when `STRATA_ENABLE_VISION` is ON
(default ON, `dev\CMakeLists.txt:107`), the target adds `-DSTRATA_ENABLE_VISION=1`
and links `mtmd` and `llama` from the pinned llama.cpp tree.

Always defined: `-DSTRATA_DEV_ENV_CUDA=1` (`dev\CMakeLists.txt:2054`).
Include directories: `include` and the GPU include dirs
(`dev\CMakeLists.txt:2051`). Note that `include` is the repo's `src\include`,
not `deps\include`; nothing in the current target reads this folder's deps yet.
