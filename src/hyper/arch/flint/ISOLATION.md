# Flint isolation audit

Read-only audit of `src\hyper\arch\flint\`. Scope: the 71 engine sources,
by module. Paths are relative to this folder.

Summary: the family table, factory, vision table and CLI are trimmed to Flint.
No include names another family's unit header. Includes that leave the folder are
the live shared `strata/...` headers (resolved in the parent's `include`), the
CUDA toolkit, the pinned llama.cpp tree. Every other-family name left is prose or `--help`
text; the stage switches are now family-neutral `STRATA_*` reads.

## 1. Includes that leave this folder

| class | where it resolves |
| --- | --- |
| quoted `strata/...` | live parent include tree, `include\strata\...` |
| `<strata/platform/cpu_relax.hpp>` | live parent include tree, `include\strata\platform\cpu_relax.hpp` |
| `ggml.h`, `ggml-cpu.h`, `gguf.h`, `llama.h`, `clip*.h`, `mtmd-*.h` | pinned llama.cpp checkout |
| `common.cuh`, `mmq.cuh`, `mma.cuh`, `cp-async.cuh`, `fattn-*.cuh`, `quantize.cuh` | pinned llama.cpp checkout |
| `src/kernels/cuda/gdn_mma.cuh` | `tests/kernels/gdn_mma_test.cu:5` |
| `cuda_runtime.h`, `cuda_fp16.h`, `cuda.h`, `cublas_v2.h`, `mma.h` | CUDA toolkit |
| standard library, Windows/POSIX | system |

No include resolves under `arch/qwen35`, `arch/inkling2` or `arch/qwen4`.

## 2. `extern "C"` symbols defined here

One: `stop_signal_handler(int)` at `main.cpp:102`, the non-Windows signal
handler. It stores one atomic flag.

## 3. Definitions of `main(`

23: the engine entry point at `runtime/main.cpp` and one per test or bench file.

## 4. Other-family names in shared files

Comments and `--help` text still name other families; the stage environment reads
are now family-neutral `STRATA_*` names.

| file | lines | kind |
| --- | ---: | --- |
| `runtime/engine.hpp` | 3 | comments (file provenance, Inkling-only flags, arch list) |
| `runtime/engine.cpp` | 4 | comments |
| `kernels/mmq_nvfp4_halves.cu` | 4 | comments and family-neutral `STRATA_NVFP4_HALVES` |
| `tests/kernels/fattn_test.cu` | 3 | comments |
| `runtime/main.cpp` | 3 | header comment at line 1, and `--help` for `--attn-requant` and `--loop-bf16` at 2018, 2022 |
| `runtime/halves_policy.hpp` | 2 | comments |
| `tests/kernels/fdec128_test.cu`, `kernels/kernels.cu`, `kernels/mmq.cu`, `runtime/subsystem_log.hpp`, `vision/vision_registry.hpp` | 1 each | comments |

What is gone: the other-unit `#include`s in `runtime/engine.cpp`, their enum members,
registry rows, arch-string rows and factory cases; the Qwen4 PLE include and
calls in `runtime/main.cpp`; the other families' rows in `vision/vision_registry.hpp`; and the
Inkling 2V projector case in `vision/vision.cpp`. What remains is dead help text and
dead comments; the stage reads carry family-neutral names.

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
`strata_poly_engine` and `strata_poly_mmq`. The live `strata/...` headers resolve in the parent's
`include` tree.
