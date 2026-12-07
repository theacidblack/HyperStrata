# qwen35 isolation audit

Read-only audit of `dev\src\hyper\arch\qwen35\`. Scope: the 66 engine sources at
the root; `deps\` is excluded except where it answers a question. Paths without
a directory are relative to this folder.

Summary: the family table, factory and CLI are trimmed to Qwen3.6. No include
names another arch folder or another arch's unit header. Includes that leave the
folder are the shared `strata/...` headers (resolved from the live include tree,
not from `deps\`), the CUDA toolkit, the pinned llama.cpp tree, and one relative
path into `deps\`. `deps\` is an inert snapshot: it is not compiled and it is
not on any include path in the milestone build. Every other-family name left is
prose, except the family-neutral `STRATA_*` environment read.

## 1. Includes that leave this folder

| class | where it resolves |
| --- | --- |
| quoted `strata/...` | the live include tree (not `deps\`) |
| `<strata/platform/cpu_relax.hpp>` | the live include tree (not `deps\`) |
| `ggml.h`, `ggml-cpu.h`, `gguf.h`, `llama.h`, `clip*.h`, `mtmd-*.h` | pinned llama.cpp checkout |
| `common.cuh`, `mmq.cuh`, `mma.cuh`, `cp-async.cuh`, `fattn-*.cuh`, `quantize.cuh` | pinned llama.cpp checkout |
| `deps/src/kernels/cuda/gdn_mma.cuh` | `gdn_mma_test.cu:5`, a relative include into this folder's inert `deps\` snapshot |
| `cuda_runtime.h`, `cuda_fp16.h`, `cuda.h`, `cublas_v2.h`, `mma.h` | CUDA toolkit |
| standard library, Windows/POSIX | system |

No include resolves under `arch/flint`, `arch/inkling2` or `arch/qwen4`. The
relative include in `gdn_mma_test.cu` points into this folder's own `deps\`.

## 2. `extern "C"` symbols defined here

One: `stop_signal_handler(int)` at `main.cpp:102`. It is the non-Windows signal
handler and stores one atomic flag.

## 3. Definitions of `main(`

24: the engine entry point at `main.cpp` and one per test or bench file.

## 4. Other-family names in shared files

47 lines in 13 files. All are comments or `--help` text, except the four
`std::getenv` calls in the shared staging code.

| file | lines | kind |
| --- | ---: | --- |
| `engine.cpp` | 12 | comments, plus `getenv("STRATA_STAGE_INFO")` at 8057, `STRATA_STAGE_LOG` at 8105, `STRATA_STAGE_GROUP_MAX` at 8179 and 8183 |
| `engine.hpp` | 9 | comments, including the five `stage_*` counters at 1110-1114 |
| `kernels.cu` | 7 | comments |
| `mmq_nvfp4_halves.cu` | 5 | comments and `STRATA_NVFP4_HALVES` |
| `fattn.cu` | 2 | comments |
| `main.cpp` | 2 | `--help` text for the Inkling-only flags `--attn-requant` and `--loop-bf16` |
| `halves_policy.hpp`, `sink_attend_test.cu`, `vision.cpp` | 2 each | comments |
| `fattn_test.cu`, `fdec128_test.cu`, `mmq.cu`, `subsystem_log.hpp` | 1 each | comments |

What is gone: the other-unit `#include`s in `engine.cpp`, their enum members,
registry rows, arch-string rows and factory cases, and the Qwen4 PLE include and
calls in `main.cpp`. What remains is dead help text, dead comments and the
family-neutral `STRATA_*` environment read.

## 5. Libraries a build links

From this folder's `CMakeLists.txt` (inert until the parent adds it):

| library | what |
| --- | --- |
| `strata_poly_mmq` | shared quantized matmul / MMA |
| `strata_kernels` | shared kernels |
| `strata_spec` | draft support |
| `ggml-cpu`, `ggml-base` | pinned llama.cpp |
| `${_strata_gpu_blas_target}` | cuBLAS |
| `${_strata_gpu_runtime_target}` | CUDA runtime |
| `${_strata_poly_driver}` | CUDA driver; empty under HIP |
| `Threads::Threads` | host threads |
| `mtmd`, `llama` | only with `STRATA_ENABLE_VISION` |

The parent's current `hyper` target links the same set from its flat sources.
The local include list uses the live `include` tree; `deps\` is an inert
snapshot and is not on the include path of any target.
