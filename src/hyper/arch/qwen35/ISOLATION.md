# qwen35 isolation audit

Read-only audit of `src\hyper\arch\qwen35\`. Scope: the 99 code files in the
module tree after wave 2 (2026-12-07). Paths without
a directory are relative to this folder.

Summary: the family table, factory and CLI are trimmed to Qwen3.6. No include
names another arch folder or another arch's unit header. Includes that leave the
folder are the shared `hyper/...` headers (resolved from the live include tree),
the CUDA toolkit, the pinned llama.cpp tree. Every other-family name left is
prose, except the family-neutral `HYPER_*` environment read.

## 1. Includes that leave this folder

Allowed, in full:

| class | where it resolves | why |
| --- | --- | --- |
| this folder | `arch/qwen35/` | every engine-relative include (`runtime/engine.hpp`, `kernels/mmq.hpp`) and the bare name inside the same folder |
| the pinned llama.cpp import | `hyper_llamacpp`: `ggml.h`, `ggml-cpu.h`, `gguf.h`, `llama.h`, `clip*.h`, `mtmd-*.h`, `common.cuh`, `mmq.cuh`, `mma.cuh`, `cp-async.cuh`, `fattn-*.cuh`, `quantize.cuh` | the engine runs llama.cpp's arithmetic and imports its CUDA kernels; the target is `hyper_llamacpp` |
| the host conversation store | `hyper/host/conversation_file.hpp`, `hyper/host/conversation_memory.hpp`, included by `runtime/main.cpp` and `shell/prelude.hpp` | the server owns conversation storage; the engine calls that surface instead of keeping its own copy |
| CUDA toolkit | `cuda_runtime.h`, `cuda_fp16.h`, `cuda.h`, `cublas_v2.h`, `mma.h` | this is a CUDA engine |
| standard library, Windows/POSIX | system | portability |

`attention/fattn.cu` and `attention/fattn.hpp` are shared with two host tests by
design (`hyper_fattn_test` and `hyper_fdec128_test` in `dev/CMakeLists.txt`
compile `src/hyper/*.cu` and this folder's `attention/fattn.cu`). The copy here
is the one the engine unit compiles; the two tests exercise the same launcher.

No include resolves under a sibling engine folder (cross-engine note: naming the
sibling is the isolation check itself, not a dependency).

## 2. `extern "C"` symbols defined here

One: `stop_signal_handler(int)` at `runtime/main.cpp:102`. It is the non-Windows signal
handler and stores one atomic flag.

## 3. Definitions of `main(`

7: the engine entry point at `runtime/main.cpp` and one per test file.

## 4. Other-family names in shared files

Comments and `--help` text only, except the four `std::getenv` calls in the
shared staging code. The per-file line counts below are from the earlier audit
and were not re-counted after wave 2; the deleted test copies are noted under
the table.

| file | lines | kind |
| --- | ---: | --- |
| `runtime/engine.cpp` | 12 | comments, plus `getenv("HYPER_STAGE_INFO")` at 8057, `HYPER_STAGE_LOG` at 8105, `HYPER_STAGE_GROUP_MAX` at 8179 and 8183 |
| `runtime/engine.hpp` | 9 | comments, including the five `stage_*` counters at 1110-1114 |
| `kernels/kernels.cu` | 7 | comments |
| `kernels/mmq_nvfp4_halves.cu` | 5 | comments and `HYPER_NVFP4_HALVES` |
| `attention/fattn.cu` | 2 | comments |
| `runtime/main.cpp` | 2 | `--help` text for two flags that belong to another engine (`--attn-requant`, `--loop-bf16`) |
| `runtime/halves_policy.hpp`, `vision/vision.cpp` | 2 each | comments |
| `kernels/mmq.cu`, `runtime/subsystem_log.hpp` | 1 each | comments |

What is gone: the other-unit `#include`s in `engine.cpp`, their enum members,
registry rows, arch-string rows and factory cases, and another engine's PLE
include and calls in `main.cpp`. What remains is dead help text, dead comments
and the family-neutral `HYPER_*` environment read.

## 5. Libraries a build links

From the parent's `hyper_qwen35` target, which compiles the generated wrappers
from `BUILD.txt`; this folder has no `CMakeLists.txt`:

| library | what |
| --- | --- |
| `hyper_llamacpp` | llama.cpp adapter |
| `hyper_mmq` | shared quantized matmul / MMA |
| `ggml-cpu`, `ggml-base` | pinned llama.cpp |
| `${_hyper_gpu_blas_target}` | cuBLAS |
| `${_hyper_gpu_runtime_target}` | CUDA runtime |
| `${_hyper_driver}` | CUDA driver; empty under HIP |
| `Threads::Threads` | host threads |
| `mtmd`, `llama` | only with `HYPER_ENABLE_VISION` |

The parent's include list is this folder, `dev/include`, the generated header
directory and the GPU include directories (`dev/CMakeLists.txt:2183-2187`).
