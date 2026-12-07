# ISOLATION

Read-only audit of `dev/src/hyper/arch/qwen4` after the trim, 2026-12-07. Every
claim was checked against this folder; nothing was built or run.

Scope: the 105 files at the folder root. `deps/` is a snapshot of the shared
layer; its own includes resolve inside `deps/` and are not audited here.

## 1. Architecture isolation

The folder names one family, and the other arch unit files are gone. What
remains are comments and env names in shared files:

| file | count | what |
| --- | ---: | --- |
| engine.cpp | 6 | `STRATA_STAGE_INFO`, `STRATA_STAGE_LOG`, `STRATA_STAGE_GROUP_MAX` reads and comments in shared staging code |
| engine.hpp | 5 | `STRATA_STAGE_INFO` member comments (1110-1114) |
| vision.cpp | 0 | the `PROJECTOR_TYPE_INKLING2V` branch was deleted |
| mmq_nvfp4_halves.cu | 5 | `STRATA_NVFP4_HALVES` |
| kernels.cu | 8 | comments naming Flint and Qwen35 |
| fattn.cu 2, fattn.hpp 1, fattn_test.cu 3, fdec128_test.cu 1, sink_attend_test.cu 2, mmq.cu 1 | 10 | comments only |
| qwen4.hpp | 1 | comment naming `Qwen35`'s Block (189) |

No code branch is keyed on another family. The registry is trimmed to one value:

| file:line | text |
| --- | --- |
| engine.cpp:1989 | `enum class Family { kQwen4 };` |
| engine.cpp:2019 | the one family row, `{"qwen4exp", "Qwen4", ...}` |
| engine.cpp:2030 | the arch-name row `qwen4exp` |
| engine.cpp:2140 | `case Family::kQwen4: return std::make_unique<Qwen4>();` |
| vision_registry.hpp:24 | the one row, `{"qwen4exp", true, "qwen3vl_merger", nullptr}` |

`engine.cpp:10-11,14` no longer include another arch's header; only
`qwen4.hpp` is included (12). `main.cpp:17` includes `qwen4_ple.hpp`, which is
this unit's own file.

## 2. Includes that leave the folder

### 2a. Project headers (`strata/...`)

27 distinct headers. The live `${CMAKE_SOURCE_DIR}/include` comes first on the
unit's include path; the copy under `deps/include/strata` is a last-resort
fallback and is never the authoritative one. The headers are
`strata/hyper/kernels.hpp`, `strata/hyper/fwht.hpp`, `strata/kernels/native_mmvq.hpp`,
`strata/kernels/gdn_mma*`, `strata/kernels/dp4a.hpp`,
`strata/kernels/q8_1_finite.hpp`, the `strata/core/*` policies and the
conversation headers, `strata/platform/*`, `strata/spec/*`, and
`strata/artifact/gguf_reader.hpp`.

### 2b. Forwarding stubs

`fattn.hpp` and `mmq.hpp` are 234 and 230 bytes. They carry no declarations;
they forward to the flat tree with `#include "../../fattn.hpp"` and
`#include "../../mmq.hpp"`. From this folder those resolve to
`dev/src/hyper/fattn.hpp` and `dev/src/hyper/mmq.hpp`. The comment in each says
the flat copy is compiled once into `strata_poly_mmq`.

### 2c. External headers

- llama.cpp checkout: `ggml.h`, `ggml-cpu.h`, `gguf.h`, `llama.h`, `clip.h`,
  `clip-impl.h`, `mtmd-image.h`, `mtmd-helper.h`.
- llama.cpp tile headers: `common.cuh`, `mmq.cuh`, `quantize.cuh`,
  `cp-async.cuh`, `mma.cuh`, `fattn-common.cuh`, `fattn-swizzle.cuh`.
- CUDA: `cuda_runtime.h`, `cuda_fp16.h`, `cuda.h`, `cublas_v2.h`.
- System and platform headers, including `windows.h`, `psapi.h`, `unistd.h`,
  `sys/mman.h`.

None of these is in `deps/`.

### 2d. Relative includes that leave the folder

| include | location | resolves to |
| --- | --- | --- |
| `"../../fattn.hpp"` | fattn.hpp:5 | the flat `src/hyper/fattn.hpp` |
| `"../../mmq.hpp"` | mmq.hpp:5 | the flat `src/hyper/mmq.hpp` |
| `"deps/src/kernels/cuda/gdn_mma.cuh"` | gdn_mma_test.cu:5 | `deps/src/kernels/cuda/gdn_mma.cuh`, which exists |

The gdn include was `../kernels/cuda/gdn_mma.cuh` before the trim and did not
resolve; it now points into `deps/` and does.

## 3. `extern "C"` symbols and `main(`

- One `extern "C"` definition: `main.cpp:103`, `stop_signal_handler(int)`.
- 27 `main(` definitions: `main.cpp:2214` is the engine, the other 26 are the
  tests, the bench and `expert_parity.cpp`.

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

The include directories in `CMakeLists.txt` name a local
`../hyper-lab/src/llama.cpp` checkout (`include`, `ggml/include`, `src`,
`tools/mtmd`). That path is machine-specific and must be replaced before the
file can be configured anywhere else.

## 5. Symbol overlap to settle at wire-in

The parent compiles the shared kernels once:

| library | sources |
| --- | --- |
| `strata_poly_engine` (`dev/CMakeLists.txt:2174`) | `src/hyper/kernels.cu`, `src/hyper/fwht.cu` |
| `strata_poly_mmq` (`dev/CMakeLists.txt:1996,2008`) | `mmq.cu`, `fattn.cu`, `mmq_nvfp4*.cu` and the llama.cpp tiles |

The unit target lists its copies of `kernels.cu`, `mmq.cu`, `fattn.cu` and
`mmq_nvfp4*.cu` as well. Building both defines the same symbols twice, so one
copy must be dropped at wire-in time (GAP P2-4). Nothing links the unit target
today.

## 6. deps scope

`deps/` is an inert snapshot: 359 files, 4,949,772 bytes, split 163 under
`deps/include/strata` and 196 under `deps/src`. No file under it is compiled
from here. The 2 files above the first scaffold's 357 are `src/ngram/ple_reader.cpp` and its test, added on purpose.

The snapshot still carries the untrimmed shared tables, such as the family split
rule and the arch string tables. It is not authoritative: `deps/include` is the
last include directory, after the live `${CMAKE_SOURCE_DIR}/include`, so a unit
built here reads the trimmed live headers first.
