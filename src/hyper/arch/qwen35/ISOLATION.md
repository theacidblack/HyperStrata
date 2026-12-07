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

Comments only, except the four `std::getenv` calls in the shared staging code.
The counts below were re-taken on 2026-12-07 (wave 3), after the Qwen4-only and
backend residue was removed from this folder.

| file | lines | kind |
| --- | ---: | --- |
| `runtime/engine.cpp` | 22 | comments, plus `getenv("HYPER_STAGE_INFO")` at 8057, `HYPER_STAGE_LOG` at 8105, `HYPER_STAGE_GROUP_MAX` at 8179 and 8183 |
| `runtime/engine.hpp` | 4 | comments, including the five `stage_*` counters at 1110-1114 |
| `runtime/runtime.hpp` | 3 | comments (another model's prompt-read figures, quoted for scale) |
| `kernels/q8_1_finite.hpp` | 2 | `kHalfMax` false matches for the LFM token; not a family name |

Clean in this wave: `core/expert_policy.hpp`, `core/family_split.hpp`,
`core/device.hpp`, `core/geometry.hpp`, `platform/device.cu`, `vision/vision.cpp`,
`vision/vision_registry.hpp` (the two rows are this family), `artifact/*`,
`cache/*`, `drafter/*`, `experts/*`, `spec/*` and `shell/prelude.hpp`. The HIP
arms are gone from `platform/device.cu`; a HIP-only helper left with no includer
would have gone with them, but every one was inline in that file.

What is gone: the other-unit `#include`s in `engine.cpp`, their enum members,
registry rows, arch-string rows and factory cases, and another engine's PLE
include and calls in `main.cpp`. What remains is dead comments and the
family-neutral `HYPER_*` environment read.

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
| `${_hyper_driver}` | CUDA driver |
| `Threads::Threads` | host threads |
| `mtmd`, `llama` | only with `HYPER_ENABLE_VISION` |

The parent's include list is this folder, `dev/include`, the generated header
directory and the GPU include directories (`dev/CMakeLists.txt:2183-2187`).
