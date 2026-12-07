# Flint isolation audit

Read-only audit of `dev\src\hyper\arch\flint\`. Scope: the 64 engine sources at
the root; `deps\` is excluded except where it answers a question. Paths without a
directory are relative to this folder.

Summary: the family table, factory, vision table and CLI are trimmed to Flint.
No include names another family's unit header. Includes that leave the folder are
the shared `strata/...` headers (resolved in `deps\include\`), the CUDA toolkit,
the pinned llama.cpp tree, and one relative path into `deps\`. Every
other-family name left is prose or `--help` text, except the `INKLING2_*`
environment read in the shared staging code.

## 1. Includes that leave this folder

| class | where it resolves |
| --- | --- |
| quoted `strata/...` | `deps\include\strata\...` |
| `<strata/platform/cpu_relax.hpp>` | `deps\include\strata\platform\cpu_relax.hpp` |
| `ggml.h`, `ggml-cpu.h`, `gguf.h`, `llama.h`, `clip*.h`, `mtmd-*.h` | pinned llama.cpp checkout |
| `common.cuh`, `mmq.cuh`, `mma.cuh`, `cp-async.cuh`, `fattn-*.cuh`, `quantize.cuh` | pinned llama.cpp checkout |
| `deps/src/kernels/cuda/gdn_mma.cuh` | `gdn_mma_test.cu:5`, inside this folder's `deps\` |
| `cuda_runtime.h`, `cuda_fp16.h`, `cuda.h`, `cublas_v2.h`, `mma.h` | CUDA toolkit |
| standard library, Windows/POSIX | system |

No include resolves under `arch/qwen35`, `arch/inkling2` or `arch/qwen4`. The
one relative include points into this folder's own `deps\`.

## 2. `extern "C"` symbols defined here

One: `stop_signal_handler(int)` at `main.cpp:102`, the non-Windows signal
handler. It stores one atomic flag.

## 3. Definitions of `main(`

23: the engine entry point at `main.cpp` and one per test or bench file.

## 4. Other-family names in shared files

53 lines in 13 files. All are comments or `--help` text, except the
`std::getenv` calls in the shared staging code.

| file | lines | kind |
| --- | ---: | --- |
| `engine.hpp` | 18 | comments, including five `stage_*` counters at 1111-1115 |
| `engine.cpp` | 13 | comments, plus `getenv("INKLING2_STAGE_INFO")` at 8056, `INKLING2_STAGE_LOG` at 8104, `INKLING2_GROUP_MAX` at 8178 and 8182 |
| `mmq_nvfp4_halves.cu` | 5 | comments and `INKLING2_NVFP4_HALVES` |
| `fattn_test.cu` | 3 | comments |
| `main.cpp` | 3 | header comment at line 1, and `--help` for `--attn-requant` and `--loop-bf16` at 2018, 2022 |
| `fattn.cu`, `halves_policy.hpp`, `vision.cpp` | 2 each | comments, and the projector case at `vision.cpp:97-98` |
| `fdec128_test.cu`, `kernels.cu`, `mmq.cu`, `subsystem_log.hpp`, `vision_registry.hpp` | 1 each | comments |

What is gone: the other-unit `#include`s in `engine.cpp`, their enum members,
registry rows, arch-string rows and factory cases; the Qwen4 PLE include and
calls in `main.cpp`; and the other families' rows in `vision_registry.hpp`. What
remains is dead help text, dead comments and the `INKLING2_*` environment read.

## 5. Libraries a build links

From this folder's `CMakeLists.txt` (inert until the parent adds it):

| library | what |
| --- | --- |
| `strata_poly_mmq` | shared quantized matmul / MMA |
| `strata_kernels` | shared kernels |
| `strata_spec` | draft support |
| `ggml-cpu`, `ggml-base` | pinned llama.cpp |
| `Threads::Threads` | host threads |
| `mtmd`, `llama` | only when those targets exist |

The target compiles `.cpp` only; every `.cu` comes from the parent's
`strata_poly_engine` and `strata_poly_mmq`. Its include list does not add
`deps\include`; that is gap P0-3 in `GAP.md`.
