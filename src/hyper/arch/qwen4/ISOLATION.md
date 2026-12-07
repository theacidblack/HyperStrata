# ISOLATION

Read-only audit of `src/hyper/arch/qwen4` after the module reorganisation,
2026-12-07. Every claim was checked against this folder; nothing was built or run.

Scope: 113 files in the module tree. That is 111 source and document files plus
`BUILD.txt` and `CMakeLists.txt`: 33 compiled sources, 43 headers, 26 test/bench
copies and 9 Markdown documents.

## 1. Architecture isolation

The folder names one family, and the other arch unit files are gone. What
remains are comments and env names in shared files:

| file | count | what |
| --- | ---: | --- |
| `runtime/engine.cpp` | 6 | `STRATA_STAGE_INFO`, `STRATA_STAGE_LOG`, `STRATA_STAGE_GROUP_MAX` reads and comments in shared staging code |
| `runtime/engine.hpp` | 5 | `STRATA_STAGE_INFO` member comments (1110-1114) |
| `vision/vision.cpp` | 0 | the `PROJECTOR_TYPE_INKLING2V` branch was deleted |
| `kernels/mmq_nvfp4_halves.cu` | 5 | `STRATA_NVFP4_HALVES` |
| `kernels/kernels.cu` | 8 | comments naming Flint and Qwen35 |
| `kernels/fattn*` | - | no such file exists here |
| `kernels/mmq.cu` 1, `vision/vision_registry.hpp` 0 | 1 | comments only |
| `qwen4.hpp` | 1 | comment naming `Qwen35`'s Block (189) |

No code branch is keyed on another family. The registry is trimmed to one value:

| file:line | text |
| --- | --- |
| `runtime/engine.cpp:1989` | `enum class Family { kQwen4 };` |
| `runtime/engine.cpp:2019` | the one family row, `{"qwen4exp", "Qwen4", ...}` |
| `runtime/engine.cpp:2030` | the arch-name row `qwen4exp` |
| `runtime/engine.cpp:2140` | `case Family::kQwen4: return std::make_unique<Qwen4>();` |
| `vision/vision_registry.hpp:24` | the one row, `{"qwen4exp", true, "qwen3vl_merger", nullptr}` |

`runtime/engine.cpp:10-11,14` no longer include another arch's header; only
`qwen4.hpp` is included (12). `runtime/main.cpp` includes `ple/qwen4_ple.hpp`,
which is this unit's own file.

## 2. Includes

### 2a. Project headers (`strata/...`)

35 distinct headers, unchanged by the move. The live `${CMAKE_SOURCE_DIR}/include`
comes first on the unit's include path. They span `strata/hyper/*`,
`strata/kernels/*`, the `strata/core/*` policies and the conversation headers,
`strata/platform/*`, `strata/spec/*` and `strata/artifact/gguf_reader.hpp`.

### 2b. Engine-relative includes

Every include that names a file in this folder is now engine-relative, and the
engine folder itself is the only engine include root. A file in the same module
as its header keeps a bare include; a file in another module uses the module
prefix, such as `runtime/engine.hpp`, `kernels/mmq.hpp`,
`experts/stage_copy.hpp` or `attention/qwen4_attend_mask.hpp`.

`kernels/mmq.hpp` is the full MMQ facade, not a forwarding stub. There is no
`fattn.hpp` here: `tests/kernels/fattn_test.cu` and
`tests/kernels/fdec128_test.cu` still name `"fattn.hpp"`, which does not resolve
inside this folder. Both are dead copies of `src/hyper/*` tests.

### 2c. External headers

- llama.cpp checkout: `ggml.h`, `ggml-cpu.h`, `gguf.h`, `llama.h`, `clip.h`,
  `clip-impl.h`, `mtmd-image.h`, `mtmd-helper.h`.
- llama.cpp tile headers: `common.cuh`, `mmq.cuh`, `quantize.cuh`.
- CUDA: `cuda_runtime.h`, `cuda_fp16.h`, `cuda.h`, `cublas_v2.h`.
- System and platform headers, including `windows.h`, `psapi.h`, `unistd.h`,
  `sys/mman.h`, `strata_build_arch.h`.

### 2d. Relative includes that leave the folder

| include | location | resolves to |
| --- | --- | --- |
| `"../../../../kernels/cuda/gdn_mma.cuh"` | `tests/kernels/gdn_mma_test.cu:5` | `src/kernels/cuda/gdn_mma.cuh`, which exists |

## 3. `extern "C"` symbols and `main(`

- One `extern "C"` definition: `runtime/main.cpp:103`, `stop_signal_handler(int)`.
- 27 `main(` definitions: `runtime/main.cpp:2214` is the engine, the other 26
  are the tests, the bench and `tests/tools/expert_parity.cpp`.

## 4. Libraries the unit target names

From `CMakeLists.txt`:

| entry | resolves to |
| --- | --- |
| `strata_poly_mmq` | the parent's mmq and NVFP4 library |
| `strata_kernels` | the parent's kernels library |
| `strata_spec` | the parent's spec library |
| `ggml-cpu`, `ggml-base` | the pinned llama.cpp checkout |
| `Threads::Threads` | system threads |
| `mtmd`, `llama` | only when `STRATA_ENABLE_VISION` |

Compile definitions: `STRATA_DEV_ENV_CUDA=1`, `STRATA_Q6K_EXPERTS=1`,
`GGML_USE_CPU`, `STRATA_POLY_GDN_MMA=1`, and `STRATA_ENABLE_VISION=1` when
vision is on. No link entry points at this folder, and the target is not added
by the parent yet.

The include directories in `CMakeLists.txt` name the pinned llama.cpp source
tree (`include`, `ggml/include`, `src`, `tools/mtmd`) plus
`${CMAKE_CURRENT_SOURCE_DIR}`, the engine root that resolves the module prefixes.

## 5. Symbol overlap to settle at wire-in

The parent compiles the shared kernels once:

| library | sources |
| --- | --- |
| `strata_poly_engine` (`dev/CMakeLists.txt:2174`) | `src/hyper/kernels.cu`, `src/hyper/fwht.cu` |
| `strata_poly_mmq` (`dev/CMakeLists.txt:1996,2008`) | `mmq.cu`, `mmq_nvfp4*.cu` and the llama.cpp tiles |

The unit target lists its copies of `kernels/kernels.cu`, `kernels/mmq.cu` and
`kernels/mmq_nvfp4*.cu` as well. Building both defines the same symbols twice, so
one copy must be dropped at wire-in time (GAP P2-4). Nothing links the unit
target today.
