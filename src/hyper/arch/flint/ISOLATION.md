# Flint isolation

What this engine may include, and what it still names that it should not. Names of
the other three engines appear here on purpose: an isolation page has to say what
was excluded, and which engine the frame was copied from. Nothing on this page is
a claim that those engines share code with this one.

Scope: `src/hyper/arch/flint/`. Paths are relative to this folder.

## 1. What may be included

| kind | allowed | resolves to |
| --- | --- | --- |
| its own headers | `#include "model/..."`, `"kernels/..."`, `"runtime/..."` and the rest | this folder, first on the include path |
| `<platform/cpu_relax.hpp>` | yes, angle form | this folder, `platform/cpu_relax.hpp` |
| quoted `hyper/host/...` | the host conversation store only | `include/hyper/host/` |
| `hyper_build_arch.h` | generated arch stamp | `build-hyper/generated/` |
| `ggml.h`, `ggml-cpu.h`, `gguf.h`, `llama.h`, `clip*.h`, `mtmd-*.h` | pinned llama.cpp | imported by `hyper_llamacpp`, which exports `ggml/include`, `ggml/src`, `src/ggml-cuda` |
| `common.cuh`, `mmq.cuh`, `mma.cuh`, `cp-async.cuh`, `fattn-*.cuh`, `quantize.cuh` | pinned llama.cpp CUDA kernels | same import |
| `cuda_runtime.h`, `cuda_fp16.h`, `cuda.h`, `cublas_v2.h`, `mma.h` | CUDA toolkit | the toolkit |
| standard library, Windows/POSIX | system | the system |

Measured 2026-12-07 (P3): no include resolves under `arch/qwen35/`,
`arch/inkling2/` or `arch/qwen4/`; those engines are named here because the
exclusion is the point of the page. The quoted includes that leave the folder are,
in full: the pinned llama.cpp headers in the table above (including
`common.cuh`, `mmq.cuh`, `mma.cuh`, `quantize.cuh` and `ggml-common.h` from its CUDA
tree), `hyper_build_arch.h`, and `hyper/host/conversation_file.hpp` /
`hyper/host/conversation_memory.hpp` (both in `shell/prelude.hpp`).

Every generated wrapper starts with `shell/prelude.hpp`, so the prelude is live even
though no engine source includes it.

## 2. `extern "C"` symbols defined here

One: `stop_signal_handler(int)` in `runtime/main.cpp`, the non-Windows signal
handler. It stores one atomic flag.

## 3. Definitions of `main(`

Six: the engine entry point at `runtime/main.cpp` and five test sources a root target
names (`tests/engines/flint/host/meta_policy_test.cpp`, `tests/engines/flint/host/resident_gate_test.cpp`,
`tests/engines/flint/kernels/quant_rows_test.cpp`, `tests/engines/flint/kernels/mmq_tile_test.cpp`,
`tests/engines/flint/kernels/iq1s_parity_test.cpp`).

## 4. Other-family names that remain

Two files, fourteen lines, measured 2026-12-07 after the P3 sweep. Both are
compatibility surfaces, not reachable shape; neither changes this engine's
behaviour today. (The sweep's `LFM` token also matches `kHalfMin` / `kHalfMax` /
`half_min_` in `core/expert_policy.hpp`, `kernels/q8_1_finite.hpp` and
`runtime/engine.cpp`; those thirteen lines are a false positive, not a family.)

| file | lines that name another family | kind |
| --- | ---: | --- |
| `kernels/kernels.hpp` | 6 | declarations of the `dsv4_*` kernels. No definition and no caller in this engine; they belong to the Qwen4 indexer and are dead here. Recorded for the kernels owner, not edited from the support layer |
| `vision/vision.cpp` | 8 | projector kinds from llama.cpp's own `clip.h` (`PROJECTOR_TYPE_GLM_EDGE`, `GLM4V`, `GEMMA3`, `GEMMA3NV`, `GEMMA4V`, `GEMMA4UV`, `LFM2` and its preprocessor). The switch maps the library's enum onto its preprocessors; the `flint` row has no projector, so it is never entered |

Removed 2026-12-07 (P3): `artifact/model_family.hpp` and `core/geometry.hpp`
(the Qwen4 geometry struct and the unreachable `Qwen35Moe` family row), the
`qwen35moe` architecture guard and the family helpers in
`artifact/gguf_reader.hpp`, the `inkling2` arm in `core/family_split.hpp`, the
HIP/ROCm arms in `platform/device.cu`, and the PLE and indexer fields in
`runtime/dev_log.*`, `runtime/main.cpp` and `runtime/dev_env.cpp`.

What is gone from earlier waves: the other-unit `#include`s in `runtime/engine.cpp`,
their enum members, registry rows, arch-string rows and factory cases; the Qwen4
PLE include and calls in `runtime/main.cpp`; the other families' rows in
`vision/vision_registry.hpp`; and the Inkling 2V projector case in
`vision/vision.cpp`.

## 5. Libraries a build links

There is no `CMakeLists.txt` in this folder. The parent builds `hyper_flint` from
the generated wrappers and links:

| library | what |
| --- | --- |
| `hyper_llamacpp` | INTERFACE target: the pinned llama.cpp include tree |
| `hyper_mmq` | shared quantized matmul / MMA instances |
| `ggml-cpu`, `ggml-base` | pinned llama.cpp |
| `cuda`, `cudart` (or the platform equivalent) | driver and runtime |
| `Threads::Threads` | host threads |
| `mtmd`, `llama` | only when `HYPER_ENABLE_VISION` is on |

The target compiles this folder's `.cpp` and `.cu` sources directly, inside the
`hyper_flint` namespace; there is no shared engine library.
