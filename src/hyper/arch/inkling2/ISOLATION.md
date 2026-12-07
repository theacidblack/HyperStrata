# ISOLATION

Read-only audit of `src/hyper/arch/inkling2` after the trim and the module move,
2026-12-07. Every claim below was checked against this folder; nothing was built
or run.

Scope: 85 files on disk (83 without `TODO.md` and `BUILD.txt`).

## 1. Architecture isolation

The folder names one family, and nothing else. A grep for `qwen4`, `qwen35`,
`flint` over every `.cpp`, `.hpp`, `.cu` and `.cuh` returns 0 matches.

The registry is trimmed to one value:

| file:line | text |
| --- | --- |
| `runtime/engine.cpp:1989` | `enum class Family { kInkling2 };` |
| `runtime/engine.cpp:2018` | the one family row, `{"inkling2", "Inkling 2", ...}` |
| `runtime/engine.cpp:2032-2033` | arch rows `inkling2` and `inkling2_loop`, both `Family::kInkling2` |
| `runtime/engine.cpp:2143` | `case Family::kInkling2: return std::make_unique<Inkling2>();` |
| `vision/vision_registry.hpp:24-27` | the two rows, both `inkling2v` |

The staging code in `runtime/engine.cpp` still reads the env names
`INKLING2_STAGE_INFO`, `INKLING2_STAGE_LOG` and `INKLING2_GROUP_MAX`, and
`kernels/mmq_nvfp4_halves.cu` reads `INKLING2_NVFP4_HALVES`. Those are this
unit's own arch, so they are not cross-arch leaks; they are Inkling policy that
still lives in shared files.

## 2. Includes that leave the folder

### 2a. Project headers (`strata/...`)

| header | example callers |
| --- | --- |
| `strata/hyper/kernels.hpp` | `runtime/engine.cpp:14`, `runtime/engine.hpp:22`, `model/inkling2.cpp`, `model/inkling2.cu`, `kernels/kernels.cu` |
| `strata/hyper/fwht.hpp` | `model/inkling2.cpp`, `model/inkling2.cu`, `kernels/fwht.cu`, `kernels/kernels.cu` |
| `strata/kernels/native_mmvq.hpp` | `runtime/engine.cpp:20`, `kernels/native_mmvq.cu`, `model/inkling2.cpp` |
| `strata/kernels/gdn_mma_policy.hpp` | `kernels/kernels.cu:9` |
| `strata/kernels/dp4a.hpp` | `kernels/kernels.cu`, `kernels/native_mmvq.cu` |
| `strata/core/*` | tail_policy, batch_rows, family_split, hold_quota, window_budget, expert_policy, expert_prefetch, conversation_file, conversation_memory, device, gpu_lane, gpu_tier, batch_finish, logit_guard |
| `strata/platform/*` | memory.hpp, utf8_path.hpp, cpu_relax.hpp |
| `strata/spec/*` | draft_policy.hpp, suffix_drafter.hpp |
| `strata/artifact/gguf_reader.hpp` | `tests/tools/expert_parity.cpp`, `runtime/runtime.hpp` |

25 distinct headers, all found in the live `include/strata` tree, which heads
the include path.

### 2b. Engine-local facades

- `kernels/mmq.hpp` is the full mmq facade: it carries the declarations and
  includes only `<cstddef>` and `<cstdint>`. It is not a forwarding stub.
- `kernels/gdn_mma.hpp` is a 575-byte facade over `strata/kernels/gdn_mma.hpp`;
  it re-exports `kernels::gdn_mma_available` and declares `gdn_mma_step`.
- There is no `fattn.hpp` in this folder. `tests/kernels/fattn_test.cu` and
  `tests/kernels/fdec128_test.cu` include `fattn.hpp` through the parent include
  path, which is where the flat `src/hyper/fattn.hpp` lives.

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
| `"../../../../../kernels/cuda/gdn_mma.cuh"` | `tests/kernels/gdn_mma_test.cu:5` | `dev/src/kernels/cuda/gdn_mma.cuh`, which exists |

Every other engine-local include is a module path from this folder's root, for
example `"runtime/engine.hpp"`, `"kernels/mmq.hpp"` or
`"experts/stage_copy.hpp"`.

## 3. `extern "C"` symbols and `main(`

- One `extern "C"` definition: `runtime/main.cpp:102`, `stop_signal_handler(int)`.
- 24 `main(` definitions: `runtime/main.cpp:2183` is the engine, the other 23 are
  the tests, the bench and `tests/tools/expert_parity.cpp`.

## 4. Build entry

- `BUILD.txt` lists the 22 compiled sources with module-relative paths.
- The folder `CMakeLists.txt` is a note, not a target. The old
  `hs_inkling2_unit` GLOB described the flat tree and is gone. The parent builds
  this folder through the generated wrappers in `shell/gen/inkling2/`.
- The targets a wired build would link (`strata_poly_mmq`, `strata_kernels`,
  `strata_spec`, `ggml-cpu`, `ggml-base`, and `mtmd`/`llama` under vision) are
  defined by the parent `CMakeLists.txt`.

## 5. Symbol overlap to settle at wire-in

The parent compiles the shared kernels once:

| library | sources |
| --- | --- |
| `strata_poly_engine` (`CMakeLists.txt:2174`) | `src/hyper/kernels.cu`, `src/hyper/fwht.cu` |
| `strata_poly_mmq` | `mmq.cu`, `mmq_nvfp4*.cu`, `fattn.cu` and the llama.cpp tiles |

This folder also lists its copies at `kernels/kernels.cu`, `kernels/fwht.cu`,
`kernels/mmq.cu` and `kernels/mmq_nvfp4*.cu`. Building both defines the same
symbols twice, so one copy must be dropped at wire-in time (GAP P2-4). Nothing
links this folder's copies today, so no build is broken by this.
