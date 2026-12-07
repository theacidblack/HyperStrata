# GAP: arch/inkling2 -> a working single-arch engine unit

Read-only audit, updated 2026-12-07 for the trimmed tree. Nothing was built, run
or edited except this file. Evidence is `file:line` against this folder and
`dev/`. Paths are relative to `dev/src/hyper/arch/inkling2/` unless they start
with `dev/`.

What the trim already settled: 41 other-arch files deleted, the registry cut to
one family, the vision table cut to the two Inkling 2 arch strings, and the CLI
banner and Qwen4 wiring removed.

Size: S = under 30 min, M = 1-4 h, L = a day or more. State: open, partial,
done.

## P0: blocks a build of this folder as its own target

| id | state | gap | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P0-1 | partial | A build entry exists but the parent never names it. | `CMakeLists.txt` defines `hs_inkling2_unit` (STATIC, line 54). `dev/CMakeLists.txt` has no `add_subdirectory` for `arch/inkling2`; the `hyper` target at 2041 lists flat `src/hyper/*.cpp` only. | Add one `add_subdirectory` (or a `STRATA_ARCH` block) after the `hyper` target. | M |
| P0-2 | partial | The target's source list omits the conversation store, and its include dirs mix this folder with the flat tree. | `CMakeLists.txt` globs root `*.cpp`/`*.cu`; `main.cpp:21-22` include the conversation headers and `main.cpp` calls into `strata::core::conversation_memory_admit`. Bodies live at `deps/src/core/conversation_*.cpp` and are not compiled here. | Add the two `deps/src/core` sources to the linking host, or copy them into a small local library. | S |
| P0-3 | open | The link set has no CMake of its own inside `deps/`; the target names parent targets that only exist in a `dev/` configure. | `CMakeLists.txt` links `strata_poly_mmq`, `strata_kernels`, `strata_spec`, `ggml-cpu`, `ggml-base` (`dev/CMakeLists.txt:2000,730,1450`, ggml at 662-681). | Keep the folder inside `dev/` and link the parent targets, or port one CMake per deps library. | L |
| P0-4 | partial | ggml headers come only from the checkout, and the include dirs point at `${_strata_gg}`, which a standalone configure does not define. | `engine.cpp:27` includes `ggml.h`; `cpu_experts.cpp:4-5` include `ggml.h` and `ggml-cpu.h`; `CMakeLists.txt` include list has `${_strata_gg}/include` and `${strata_llamacpp_SOURCE_DIR}/include`, the latter now guarded by a `FATAL_ERROR` when the parent has not set it. | Define those variables, or link `ggml-base`, which propagates its include dir. | S |
| P0-5 | open | llama.cpp `ggml-cuda` tile headers are not on the unit's include path. Only bites if the unit compiles `mmq.cu`/`fattn.cu` itself. | `fattn_mma.cuh:14-18` includes `common.cuh`, `cp-async.cuh`, `mma.cuh`, `fattn-common.cuh`, `fattn-swizzle.cuh`; `mmq.cu:5-7` includes `common.cuh`, `mmq.cuh`, `quantize.cuh`; `mmq_nvfp4.cu:9,15`. `CMakeLists.txt` has no `${_strata_gg}/src/ggml-cuda`. | Add that include dir, or drop those TUs and link `strata_poly_mmq`, which owns them (1996, 2008). | S |
| P0-6 | partial | The compile definitions are present; the CUDA arch list and the link set are not. | `CMakeLists.txt` sets `STRATA_DEV_ENV_CUDA=1`, `STRATA_Q6K_EXPERTS=1`, `GGML_USE_CPU`, `STRATA_POLY_GDN_MMA=1`; it does not set `CUDA_ARCHITECTURES`, `${_strata_gpu_blas_target}`, `${_strata_gpu_runtime_target}` or `${_strata_poly_driver}`. | Copy the arch rule (`dev/CMakeLists.txt:186-224`) and the link entries from the `hyper` target. | S |

## P1: blocks a serve, or the unit's own lane

| id | state | gap | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P1-1 | open | The namespaced multi-arch entry has no wrappers for inkling2, so `-DSTRATA_MULTI_ARCH=ON` aborts at configure. | `dev/CMakeLists.txt` globs `shell/gen/<arch>/*` and fails when empty; only `shell/gen/qwen4` exists. `shell/main.cpp:92` already calls `hs_inkling2_entry`. | Run `python tools/make_unity.py --arch inkling2`, then reconfigure. | S |
| P1-2 | done | The registry knew four families; it now knows one. | `engine.cpp:1989` `enum class Family { kInkling2 };`; one family row at 2018; two arch rows at 2032-2033; one factory case at 2143. `main.cpp:17` no longer includes `qwen4_ple.hpp`. | None left. | - |
| P1-3 | open | `--mmproj` needs the patched llama.cpp checkout. Text serve is unaffected. | `vision.cpp:22-30`; the parent links `mtmd llama` under vision; the patch step is named in `dev/AGENTS.md`. | Keep `STRATA_ENABLE_VISION` off for a text unit; for vision run `tools/vision/Add-Inkling2v.ps1` then rebuild. UNVERIFIED that the pinned commit lacks the projector. | M |
| P1-4 | done | The only `..` include did not resolve. | `gdn_mma_test.cu:5` now reads `#include "deps/src/kernels/cuda/gdn_mma.cuh"`, which exists. | None left. | - |
| P1-5 | open | `main.cpp` help text still names the Qwen3.6 family in three places. | `main.cpp:1917`, `1975`, `1994`. | Reword to Inkling 2, or to the generic family wording. | XS |

## P2: cleanup and doc debt

| id | state | gap | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P2-1 | done | 41 other-arch unit files sat at root. | Removed; `FILES.md` section 2 lists what went. | None left. | - |
| P2-2 | done | Other-arch tests and benches sat at root. | Removed with P2-1. | None left. | - |
| P2-3 | done | The keep set is now the truth. | 5 own files, 62 shared engine files, 23 tests/benches. | Keep shared tests per kernel, not per arch. | - |
| P2-4 | open | `mmq_nvfp4_halves.cu` is Inkling-2-only code but is built into `strata_poly_mmq`. | `dev/CMakeLists.txt:2000`; also `kernels.cu`/`fwht.cu` build in `strata_poly_engine` (2178), and `mmq.cu`/`fattn.cu` in `strata_poly_mmq` (2000). The unit target lists copies of all of them. | At wire-in, drop the unit's copies of `kernels.cu`, `fwht.cu`, `mmq.cu`, `fattn.cu` and `mmq_nvfp4*.cu`, and keep `mmq_nvfp4_halves.cu` in the unit only. | S |
| P2-5 | done | `AGENTS.md` said the code had not moved and cited stale CMake lines. | Rewritten 2026-12-07; the test target is `poly_ink_kv_fmt_test`, `add_test` at `dev/CMakeLists.txt:2322`. | None left. | - |
| P2-6 | done | `ARCHITECTURE.md` carried the same stale premise. | Rewritten 2026-12-07. | None left. | - |
| P2-7 | done | `README.md` called the folder a scaffold. | Rewritten 2026-12-07. | None left. | - |
| P2-8 | open | `BENCH.md` names a guard that is not in the tree and an arch string that misses `inkling2_loop`. | `BENCH.md:42` "the guard resolves it from the workspace"; `BENCH.md:18` `arch = inkling2`. | Name the real script or mark the guard PENDING; write `arch = inkling2, inkling2_loop`. Not part of this rewrite. | S |
| P2-9 | done | `FILES.md` and `ISOLATION.md` described the untrimmed tree. | Both rewritten 2026-12-07 from a listing of this folder. | None left. | - |
| P2-10 | open | `engine.hpp` still carries `INKLING2_STAGE_INFO` member comments, and `engine.cpp` reads the `INKLING2_*` env names from shared staging code. | `engine.hpp:1108-1112`; `engine.cpp:8055,8103` and the `INKLING2_GROUP_MAX` reads at 8177-8181. These are this unit's own arch names, not another arch's. | Move the staging policy here when the shared `read()` is split; until then, leave them. | M |

## Bottom line

P0: 6 (1 partial entry, 2 open, 3 partial detail). P1: 5 (2 done, 3 open).
P2: 10 (5 done, 5 open).

Biggest blocker is still the build entry: `hs_inkling2_unit` exists but no parent
line names the folder, so nothing here compiles as a unit today. Next is P0-3,
the missing CMake for the `deps/` libraries, and P2-4, the duplicate kernel TUs
that must be dropped before an executable can link both the unit and the
parent's `strata_poly_engine`/`strata_poly_mmq`.

## State 2026-12-07 (multi-arch milestone)

- The container builds as `hs_<arch>` from the generated per-file wrappers; `hyper_multi`
  (option `STRATA_MULTI_ARCH`) links all four containers into one binary with the shell.
- `mmq.hpp`, `fattn.hpp` and `gdn_mma.hpp` here are forwarding stubs to the flat headers: the
  shared kernels are still compiled once, so this folder is not yet self-contained.
- The `kernels.cu`, `fwht.cu`, `mmq*.cu` and `fattn.cu` copies in this folder are not compiled by
  the milestone build; wave 2 forks them into `hs_<arch>` and drops the shared poly libraries.
  A fork also needs `ggml-cuda/quantize.cu`, `ggml-cuda/template-instances/mmq-instance-{mxfp4,nvfp4}.cu`
  and `src/prefill/ggml_cuda_host.cu` copied here and wrapped, or the link fails (tried and reverted
  2026-12-07).
- A load test with this container's model through `hyper_multi` passed (see `docs/MEMORY.md`).
- Still open: `deps/` is an inert snapshot, not compiled and on no include path; `INKLING2_*` stage
  switches remain in the shared stage path; the container `CMakeLists.txt` is not added by the
  parent yet.
