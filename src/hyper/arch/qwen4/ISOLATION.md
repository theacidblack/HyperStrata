# ISOLATION

What this engine may include, and what proves it. Read-only audit of
`src/hyper/arch/qwen4` after the wave-2 sweep, 2026-12-07. Every claim was
checked against this folder; nothing was built or run.

Scope: 238 files. That is 237 source and document files plus `BUILD.txt`: 101
compiled sources, 125 headers (`.hpp`/`.cuh`) and 11 Markdown documents. Every
code file is compiled; the QSA device bodies live in `attention/qsa/`. The 22
test and bench files live under `tests/engines/qwen4/`. This folder carries no
`CMakeLists.txt`; the parent builds it as `hyper_qwen4` from the generated
wrappers.

## 1. The three things this engine may include

An `#include` from a compiled source in this folder may name exactly one of
these, and nothing else:

1. **A file in this folder.** The engine root is the include root, so a file in
   another module uses the module prefix (`runtime/engine.hpp`, `kernels/mmq/mmq.hpp`,
   `attention/qwen4_attend_mask.hpp`); a file beside its own header uses the bare
   name.
2. **A pinned llama.cpp or ggml header**, through the `hyper_llamacpp` checkout the
   parent configures: `ggml.h`, `ggml-common.h`, `ggml-cpu.h`, `gguf.h`,
   `llama.h`, `clip.h`, `clip-impl.h`, `mtmd-image.h`, `mtmd-helper.h`,
   `common.cuh`, `mmq.cuh`, `quantize.cuh`, `mma.cuh`. They are third-party (MIT)
   and are never copied into this folder.
3. **The host conversation store, `hyper/host/`.** Two headers,
   `conversation_file.hpp` and `conversation_memory.hpp`, at two sites:
   `runtime/cli/main.cpp` and `shell/prelude.hpp`. The engine calls
   `hyper::core::SessionHasher`, `SessionIdentityBuilder`, `session_error_name`,
   `conversation_memory_admit` and `available_host_bytes` from there. Session
   storage is a shell and server responsibility, not a model one, so this is
   recorded as debt in `PROVENANCE.md` rather than claimed as engine ownership.

Three further headers come from the build, not from a tree: `hyper_build_arch.h`
(generated per CUDA architecture), `<cuda_runtime.h>`/`<cuda_fp16.h>`/`<cuda.h>`/
`<cublas_v2.h>`, and the platform and C++ standard headers.

The whole out-of-folder project-header set is those two `hyper/host/` files.
Nothing else under `hyper/` is included by this engine today: every other
inherited helper was copied in and is now engine-relative.

## 2. What it must not include

- **Another arch's folder.** A grep for `arch/qwen35`, `arch/flint` and
  `arch/inkling2` over every `.cpp`, `.cu`, `.hpp` and `.cuh` here returns
  nothing, and no include leaves this folder by a `../` path.
- **A relative path that escapes the tree.** The one such include that existed,
  `"../../../../../kernels/cuda/gdn_mma.cuh"` in a dead test copy, went with that
  copy in wave 2.
- **A shared model layer.** There is no generic model layer to include: the unit
  carries its own loader, geometry, attention, experts, KV and drafter.

## 3. The registry is one row each

| file | text |
| --- | --- |
| `runtime/engine.cpp` | `enum class Family { kQwen4 };` |
| `runtime/engine.cpp` | the one family row, `{"qwen4exp", "Qwen4", ...}` |
| `runtime/engine.cpp` | the arch-name row `qwen4exp` |
| the engine host split (`runtime/engine/load/alloc.cpp` at the 2026-12-09 listing) | `case Family::kQwen4: return std::make_unique<Qwen4>();` |
| `vision/vision_registry.hpp` | the one row, `{"qwen4exp", true, "qwen3vl_merger", nullptr}` |

`runtime/engine.cpp` includes only `qwen4.hpp` of this unit. `runtime/cli/main.cpp`
includes `ple/qwen4_ple.hpp`, which is this unit's own file.

The other engines are named in this folder only in history notes. The one piece
that was more than a comment is gone: `artifact/model_family.hpp` no longer knows
another family's architecture string, and `artifact/gguf_reader.hpp` no longer
carries a per-family key guard or a `check_architecture()` that refuses every
other architecture by name. `ModelFamily` keeps `Unknown` only, because
`core/geometry.hpp` holds the tag in `ModelGeometry`. No Qwen4 code called the
removed functions; the unit reads its shape through `model/qwen4_layout.hpp`
(GAP P2-15, done 2026-12-07).

## 4. `extern "C"` symbols and `main(`

- One `extern "C"` definition: `runtime/cli/main.cpp`, `stop_signal_handler(int)`.
- 24 `main(` definitions: `runtime/cli/main.cpp` is the engine, the other 23 are
  the test, bench and tool files in `tests/engines/qwen4/`.

## 5. Libraries the engine's sources need

The parent builds them as the `hyper_qwen4` static library (`dev/CMakeLists.txt:2299-2348`,
the per-arch loop) and links, from that target: `hyper_llamacpp`
(the pinned llama.cpp import), `hyper_mmq` (the parent's MMQ and NVFP4 library),
`ggml-cpu`, `ggml-base`, the BLAS and runtime targets, the driver and
`Threads::Threads`, plus `mtmd`/`llama` only when `HYPER_ENABLE_VISION`.

Compile definitions the target sets: `HYPER_DEV_ENV_CUDA=1`,
`HYPER_Q6K_EXPERTS=1`, `HYPER_GDN_MMA=1`, `HYPER_NVFP4=1`, the Qwen4-only
`HYPER_GDN_MMA_KERNELS=1` (`dev/CMakeLists.txt:2319-2328`), and
`HYPER_ENABLE_VISION=1` when vision is on.

## 6. Copies and the shared kernel surface

The parent also builds `hyper_mmq` from `mmq.cu` and the NVFP4 tiles, while this
folder carries its own copies of `kernels/misc/kernels.cu`, `kernels/mmq/mmq.cu` and
`kernels/mmq/mmq_nvfp4*.cu`. Every wrapper compiles its source inside
`namespace hyper_qwen4` (`src/hyper/shell/gen/qwen4/w_engine.cpp`), so the two
copies do not collide at link time. Whether the unit should keep a copy at all is
an optimization question (GAP P2-4), not a link question.
