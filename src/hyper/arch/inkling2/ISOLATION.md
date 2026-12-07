# ISOLATION

What this engine may include, and why. Rewritten 2026-12-07 after the wave-2 cut;
nothing was built or run.

Scope: 112 files on disk (110 without `TODO.md` and `BUILD.txt`).

## 1. What this engine may include

Three sources, and nothing else:

1. **Its own folder.** Every engine-local include is a module path from this
   folder's root, for example `"runtime/engine.hpp"`, `"kernels/mmq.hpp"` or
   `"experts/stage_copy.hpp"`. `dev/CMakeLists.txt:2183-2187` puts
   `src/hyper/arch/inkling2` first on the include path, so a copied header always
   wins over a same-named header elsewhere.
2. **The host conversation store**, `hyper/host/conversation_file.hpp` and
   `hyper/host/conversation_memory.hpp` (`runtime/main.cpp`, `shell/prelude.hpp`).
   The store belongs to the shell, not to an engine; it is the one project
   surface a wrapper keeps global (see section 4).
3. **The pinned llama.cpp checkout**, reached through `hyper_llamacpp`:
   `ggml.h`, `ggml-cpu.h`, `gguf.h`, `llama.h`, `clip.h`, `clip-impl.h`,
   `mtmd-image.h`, `mtmd-helper.h`, and the `ggml-cuda` tile headers `common.cuh`,
   `mmq.cuh`, `quantize.cuh`, `mma.cuh`. Plus CUDA (`cuda_runtime.h`,
   `cuda_fp16.h`, `cuda.h`, `cublas_v2.h`), the generated
   `hyper_build_arch.h`, and system headers (`windows.h`, `psapi.h`, `unistd.h`,
   `sys/mman.h`, intrinsics).

Anything else that compiles or links is an engine of another family, and the rule
is no: no cross-engine include, no cross-engine link. The only doors are the
`Engine` interface and the registry row (`../AGENTS.md` rule 3).

## 2. Architecture isolation

The folder names one family, and nothing else. A grep for `qwen4`, `qwen35`,
`flint` over every `.cpp`, `.hpp`, `.cu` and `.cuh` returns 0 matches.

The registry is trimmed to one value:

| file:line | text |
| --- | --- |
| `runtime/engine.cpp:2001` | `enum class Family { kInkling2 };` |
| `runtime/engine.cpp:2030` | the one family row, `{"inkling2", "Inkling 2", ...}` |
| `runtime/engine.cpp:2044-2045` | arch rows `inkling2` and `inkling2_loop`, both `Family::kInkling2` |
| `runtime/engine.cpp:2155` | `case Family::kInkling2: return std::make_unique<Inkling2>();` |
| `vision/vision_registry.hpp:23-24` | the two rows, both `inkling2v` |

The staging code in `runtime/engine.cpp` still reads the env names
`INKLING2_STAGE_INFO`, `INKLING2_STAGE_LOG` and `INKLING2_GROUP_MAX`, and
`kernels/mmq_nvfp4_halves.cu` reads `INKLING2_NVFP4_HALVES`. Those are this
unit's own arch, so they are not cross-arch leaks; they are Inkling policy that
still lives in shared files.

## 3. Project headers that leave the folder (`hyper/...`)

| header | example callers |
| --- | --- |
| `hyper/hyper/kernels.hpp` | `runtime/engine.cpp`, `runtime/engine.hpp`, `model/inkling2.cpp`, `model/inkling2.cu`, `kernels/kernels.cu` |
| `hyper/hyper/fwht.hpp` | `model/inkling2.cpp`, `model/inkling2.cu`, `kernels/fwht.cu`, `kernels/kernels.cu` |
| `hyper/kernels/native_mmvq.hpp` | `runtime/engine.cpp`, `kernels/native_mmvq.cu`, `model/inkling2.cpp` |
| `hyper/kernels/gdn_mma_policy.hpp` | `kernels/kernels.cu` |
| `hyper/kernels/dp4a.hpp` | `kernels/kernels.cu`, `kernels/native_mmvq.cu` |
| `hyper/core/*` | tail_policy, batch_rows, family_split, hold_quota, window_budget, expert_policy, expert_prefetch, conversation_file, conversation_memory, device, gpu_lane, gpu_tier, batch_finish, logit_guard |
| `hyper/platform/*` | memory.hpp, utf8_path.hpp, cpu_relax.hpp |
| `hyper/spec/*` | draft_policy.hpp, suffix_drafter.hpp |
| `hyper/artifact/gguf_reader.hpp` | `tests/tools/expert_parity.cpp`, `runtime/runtime.hpp` |

Every one of them is found in the live `include/hyper` tree. They resolve there
today; the self-contained pass copies them into this folder and then the list
shrinks to the host conversation store alone.

## 4. Wrapper boundary

Each of the 24 sources in `BUILD.txt` has one generated wrapper in
`src/hyper/shell/gen/inkling2/`, which includes `shell/prelude.hpp`, opens
`namespace hyper_inkling2`, and includes the source by relative path. Every
project header a wrapper reaches is parsed inside that namespace, so its symbols
belong to this engine alone.

One surface stays global: the shell's conversation store, re-exported by a
`using namespace ::hyper;` inside the wrapper, because the store belongs to the
host and not to any engine (`shell/gen/inkling2/w_kernels.cu` shows the shape).

## 5. Engine-local facades and their exact contents

- `kernels/mmq.hpp` is the full mmq facade: it carries the declarations and
  includes only `<cstddef>` and `<cstdint>`. It is not a forwarding stub.
- `kernels/gdn_mma.hpp` is a 575-byte facade over `hyper/kernels/gdn_mma.hpp`;
  it re-exports `kernels::gdn_mma_available` and declares `gdn_mma_step`.
  `kernels/kernels.cu` includes it, but `gdn_mma_step` (`kernels.cu:4389`) has no
  caller here. The registered GDN test at the root
  (`src/hyper/gdn_mma_test.cu`) is the one that carries the
  `kernels/cuda/gdn_mma.cuh` include; no test here reaches out of the folder.
- There is no `fattn.hpp` in this folder and no test here includes one; the
  files that did (`fattn_test.cu`, `fdec128_test.cu`) were duplicates of the
  registered root tests and were deleted in wave 2.

## 6. `extern "C"` symbols and `main(`

- One `extern "C"` definition: `runtime/main.cpp:106`, `stop_signal_handler(int)`.
- 13 `main(` definitions: `runtime/main.cpp:2187` is the engine; the other 12 are
  the 9 tests, the 2 tools and the bench. No test here defines a symbol the
  engine also defines.

## 7. Build entry

- `BUILD.txt` lists the 24 compiled sources with module-relative paths; the 24
  wrappers match it name for name, and nothing else in the folder is compiled.
- There is no `CMakeLists.txt` in this folder. The parent builds
  `hyper_inkling2` from the wrappers (`dev/CMakeLists.txt:2168-2208`) and links
  it into `hyper` (2061).
- The targets the engine links are defined by the parent: `hyper_llamacpp`,
  `hyper_mmq`, `ggml-cpu`, `ggml-base`, the GPU BLAS and runtime targets, and
  `mtmd`/`llama` under vision.

## 8. Symbol overlap that still needs a decision

The parent builds `hyper_mmq` from llama.cpp's `quantize.cu`, the MMQ template
instances and `ggml_cuda_host.cu` (`dev/CMakeLists.txt:2015`), and every engine
links it. This folder also lists its own `kernels/mmq.cu`, `kernels/mmq_nvfp4.cu`
and `kernels/mmq_nvfp4_halves.cu`, compiled inside `hyper_inkling2`'s namespace,
so the two do not collide. There is no `hyper_engine` library any more: the root
`src/hyper/kernels.cu` and `fwht.cu` are now only test inputs, and each engine
carries its own copies.

What is left is a size question, not a link error: the engine carries kernel
code it may not need. That is GAP P2-1, and it is measured, not assumed.

## 9. Cross-engine note

This audit is per engine. Where it names another family it is only to say why a
file is here or gone: PROVENANCE records what came from the old flat tree and
GAP P2-1/P2-2 record what the trim removed. No other family is reachable from
this folder.
