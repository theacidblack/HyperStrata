# ISOLATION

Read-only audit of `src/hyper/arch/inkling2` after the trim, 2026-12-07.
Every claim below was checked against this folder; nothing was built or run.

Scope: the 75 files at the folder root.

## 1. Architecture isolation

The folder names one family, and nothing else. A grep for `qwen4`, `qwen35`,
`flint` over every root `.cpp`, `.hpp`, `.cu` and `.cuh` returns 0 matches.

The registry is trimmed to one value:

| file:line | text |
| --- | --- |
| engine.cpp:1989 | `enum class Family { kInkling2 };` |
| engine.cpp:2018 | the one family row, `{"inkling2", "Inkling 2", ...}` |
| engine.cpp:2032-2033 | arch rows `inkling2` and `inkling2_loop`, both `Family::kInkling2` |
| engine.cpp:2143 | `case Family::kInkling2: return std::make_unique<Inkling2>();` |
| vision_registry.hpp:24-27 | the two rows, both `inkling2v` |

The staging code in `engine.cpp` still reads the env names
`INKLING2_STAGE_INFO`, `INKLING2_STAGE_LOG` and `INKLING2_GROUP_MAX`, and
`mmq_nvfp4_halves.cu` reads `INKLING2_NVFP4_HALVES`. Those are this unit's own
arch, so they are not cross-arch leaks; they are Inkling policy that still lives
in shared files.

## 2. Includes that leave the folder

### 2a. Project headers (`strata/...`)

| header | example callers |
| --- | --- |
| `strata/hyper/kernels.hpp` | engine.cpp:14, engine.hpp:21, inkling2.cpp, inkling2.cu, kernels.cu |
| `strata/hyper/fwht.hpp` | inkling2.cpp, inkling2.cu, fwht.cu, kernels.cu |
| `strata/kernels/native_mmvq.hpp` | engine.cpp:21, qwen4-free engine files, inkling2.cpp |
| `strata/kernels/gdn_mma_policy.hpp` | kernels.cu:9 |
| `strata/kernels/dp4a.hpp` | kernels.cu |
| `strata/core/*` | tail_policy, batch_rows, family_split, hold_quota, window_budget, expert_policy, expert_prefetch, conversation_file, conversation_memory, device, gpu_lane, gpu_tier, batch_finish, logit_guard |
| `strata/platform/*` | memory.hpp, utf8_path.hpp, cpu_relax.hpp |
| `strata/spec/*` | draft_policy.hpp, suffix_drafter.hpp |
| `strata/artifact/gguf_reader.hpp` | expert_parity.cpp, runtime.hpp |

25 distinct headers, all found in the live `include/strata` tree, which heads
the include path.

### 2b. Forwarding stubs

`fattn.hpp`, `mmq.hpp` and `gdn_mma.hpp` are 230, 226 and 263 bytes. They carry
no declarations; they forward to the flat tree:

```
#include "../../fattn.hpp"
#include "../../mmq.hpp"
#include "../../gdn_mma.hpp"
```

From this folder that resolves to `src/hyper/fattn.hpp`, `src/hyper/mmq.hpp`
and `src/hyper/gdn_mma.hpp`. The comment in each says the flat copy is compiled
once into the shared libraries, and the unit carries no second declaration set.

### 2c. External headers

- llama.cpp checkout: `ggml.h`, `ggml-cpu.h`, `gguf.h`, `llama.h`, `clip.h`,
  `clip-impl.h`, `mtmd-image.h`, `mtmd-helper.h`.
- llama.cpp tile headers: `common.cuh`, `mmq.cuh`, `quantize.cuh`,
  `cp-async.cuh`, `mma.cuh`, `fattn-common.cuh`, `fattn-swizzle.cuh`.
- CUDA: `cuda_runtime.h`, `cuda_fp16.h`, `cuda.h`, `cublas_v2.h`.
- System and platform headers, including `windows.h`, `psapi.h`, `unistd.h`,
  `sys/mman.h`.

### 2d. Relative includes that leave the folder

| include | location | resolves to |
| --- | --- | --- |
| `"../../fattn.hpp"` | fattn.hpp:4 | the flat `src/hyper/fattn.hpp` |
| `"../../mmq.hpp"` | mmq.hpp:4 | the flat `src/hyper/mmq.hpp` |
| `"../../gdn_mma.hpp"` | gdn_mma.hpp:5 | the flat `src/hyper/gdn_mma.hpp` |
| `"src/kernels/cuda/gdn_mma.cuh"` | gdn_mma_test.cu:5 | `src/kernels/cuda/gdn_mma.cuh`, which exists |

## 3. `extern "C"` symbols and `main(`

- One `extern "C"` definition: `main.cpp:102`, `stop_signal_handler(int)`.
- 24 `main(` definitions: `main.cpp:2183` is the engine, the other 23 are the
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

Compile definitions on the target: `STRATA_DEV_ENV_CUDA=1`,
`STRATA_Q6K_EXPERTS=1`, `GGML_USE_CPU`, `STRATA_POLY_GDN_MMA=1`, and
`STRATA_ENABLE_VISION=1` when vision is on.

No link entry here points at this folder. The target is not added by the parent
yet.

## 5. Symbol overlap to settle at wire-in

The parent compiles the shared kernels once:

| library | sources |
| --- | --- |
| `strata_poly_engine` (`CMakeLists.txt:2174`) | `src/hyper/kernels.cu`, `src/hyper/fwht.cu` |
| `strata_poly_mmq` | `mmq.cu`, `mmq_nvfp4*.cu`, `fattn.cu` and the llama.cpp tiles |

The unit target also lists its copies of `kernels.cu`, `fwht.cu`, `mmq.cu`,
`fattn.cu` and `mmq_nvfp4*.cu`. Building both defines the same symbols twice, so
one copy must be dropped at wire-in time (GAP P2-4). Nothing links the unit
target today, so no build is broken by this.
