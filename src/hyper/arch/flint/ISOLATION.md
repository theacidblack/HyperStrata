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

Measured 2026-12-07: the only quoted includes that leave the folder are
`hyper/host/conversation_file.hpp` and `hyper/host/conversation_memory.hpp`
(both in `shell/prelude.hpp`). No include resolves under `arch/qwen35/`,
`arch/inkling2/` or `arch/qwen4/`; those engines are named here because the
exclusion is the point of the page.

Every generated wrapper starts with `shell/prelude.hpp`, so the prelude is live even
though no engine source includes it.

## 2. `extern "C"` symbols defined here

One: `stop_signal_handler(int)` in `runtime/main.cpp`, the non-Windows signal
handler. It stores one atomic flag.

## 3. Definitions of `main(`

Nine: the engine entry point at `runtime/main.cpp`, five test sources a root target
names (`tests/host/meta_policy_test.cpp`, `tests/host/resident_gate_test.cpp`,
`tests/kernels/quant_rows_test.cpp`, `tests/kernels/mmq_tile_test.cpp`,
`tests/kernels/iq1s_parity_test.cpp`), and the three manual tools
(`tests/bench/draft_cpu_bench.cpp`, `tests/manual/expert_parity.cpp`,
`tests/manual/gdn_mma_state_test.cpp`).

## 4. Other-family names that remain

Comments and one metadata enum row. They are defects under
`src/hyper/AGENTS.md` rule 4 and are tracked in `TODO.md` W6; none of them changes
this engine's behaviour today.

| file | lines that name another family | kind |
| --- | ---: | --- |
| `runtime/engine.cpp` | 23 | comments |
| `artifact/gguf_reader.hpp` | 17 | comments and a `qwen35moe` architecture check |
| `runtime/engine.hpp` | 13 | comments |
| `kernels/kernels.cu` | 8 | comments |
| `artifact/model_family.hpp` | 7 | the `Qwen35Moe` enum row and its strings; the row is unreachable for a `flint` file |
| `core/expert_policy.hpp` | 7 | comments |
| `vision/vision.cpp` | 6 | comments |
| `runtime/runtime.hpp` | 4 | comments |
| `cache/conversations.hpp` | 3 | comments |
| `kernels/kernels.hpp` | 3 | comments |
| `core/family_split.hpp`, `core/geometry.hpp`, `kernels/iq_kernels.cu`, `runtime/halves_policy.hpp`, `kernels/q8_1_finite.hpp` | 2 each | comments |
| `cache/spill.hpp`, `kernels/mmq_nvfp4_halves.cu`, `kernels/native_mmvq.cu`, `vision/vision_registry.hpp` | 1 each | comments |

What is gone: the other-unit `#include`s in `runtime/engine.cpp`, their enum members,
registry rows, arch-string rows and factory cases; the Qwen4 PLE include and
calls in `runtime/main.cpp`; the other families' rows in `vision/vision_registry.hpp`;
and the Inkling 2V projector case in `vision/vision.cpp`.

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
