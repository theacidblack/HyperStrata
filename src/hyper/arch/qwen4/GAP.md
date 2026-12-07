# GAP: arch/qwen4 -> a working single-arch engine unit

Read-only audit, updated 2026-12-07 for the trimmed tree. Nothing was built, no
server was started, no file here was edited except this file.

What the trim already settled: the 11 other-arch files deleted, the registry cut
to `kQwen4`, the vision table cut to `qwen4exp`, `runtime/engine.cpp` no longer including
another arch's header, and the CLI text rewording.

Priority key: P0 blocks a Qwen4-only build; P1 builds but blocks a correct serve
or the unit's own lane; P2 is cleanup. Sizes: XS < 10 lines, S < 50, M < 300,
L = a new target plus sources. State: open, partial, done.

## P0: blocks the build

| # | state | what | evidence (file:line) | fix | size |
| --- | --- | --- | --- | --- | --- |
| P0-1 | partial | A build entry exists but the parent never names it. | `CMakeLists.txt` defines `hyper_qwen4_unit` (STATIC, line 53). `dev/CMakeLists.txt` has no `add_subdirectory` for `arch/qwen4`; the only route is the generated wrapper `src/hyper/shell/gen/qwen4/w_engine.cpp:14`, built by the parent's `shell/gen` glob at `dev/CMakeLists.txt:2194-2195`. | Add one `add_subdirectory` (or a `HYPER_ARCH_QWEN4` option) after the `hyper` target. | M |
| P0-2 | done | The parent's per-arch wrapper set is Qwen4-only. | `src/hyper/shell/gen/qwen4/` holds only `w_engine.cpp`, `w_main.cpp`, the shared engine wrappers and the `w_qwen4*` files; a grep for `qwen35`, `flint` and `inkling` returns nothing. The unit's own `CMakeLists.txt` lists Qwen4 sources only. | None left. | - |
| P0-3 | done | The registry named the other three arches. | `runtime/engine.cpp:1989` `enum class Family { kQwen4 };`; one family row at 2019; one arch row at 2030; one factory case at 2140; `runtime/engine.cpp:10-11,14` no longer include the other headers. The q4_0 message at 3925-3931 is unconditional. | None left. | - |
| P0-4 | done | The quoted ggml, llama, clip and mtmd headers resolve only through a configured checkout. | `CMakeLists.txt` now takes them from `${hyper_llamacpp_SOURCE_DIR}` and fails with a clear `message(FATAL_ERROR)` when the parent has not defined it; no local `../hyper-lab/src/llama.cpp` path remains. | None left. | - |
| P0-5 | closed | One relative include escaped the folder. | deps/ snapshot deleted from the container | - | - |
| P0-6 | partial | The compile definitions are present; the CUDA arch rule and the BLAS/runtime links are not. | `CMakeLists.txt` sets `HYPER_DEV_ENV_CUDA=1`, `HYPER_Q6K_EXPERTS=1`, `GGML_USE_CPU`, `HYPER_GDN_MMA_KERNELS=1`; it does not set `CUDA_ARCHITECTURES`, `${_hyper_gpu_blas_target}`, `${_hyper_gpu_runtime_target}` or `${_hyper_driver}`. | Copy the arch rule (`dev/CMakeLists.txt:186-224`) and the four link entries from the `hyper` target. | M |
| P0-7 | open | No in-folder target builds the shared library sources this unit links; it names parent targets instead. | `CMakeLists.txt` links `hyper_mmq`, `hyper_kernels`, `hyper_spec`, `ggml-cpu`, `ggml-base` (`dev/CMakeLists.txt:1996,726,1446`, ggml at 662-681). The two conversation sources are not compiled at all. | Keep the folder inside `dev/` and link the parent targets, then add `src/core/conversation_*.cpp` to the host. | L |
| P0-8 | open | The wrapper route needs `prelude.hpp` from outside the folder. | `src/hyper/shell/gen/qwen4/w_engine.cpp:3` includes it; the only copy is `src/hyper/shell/prelude.hpp`, and the parent adds that directory to the include path (`dev/CMakeLists.txt:2203`). | Copy it in, or drop the wrapper route and compile the `.cpp`/`.cu` directly. | S |

## P1: builds, blocks a correct serve or the unit's test lane

| # | state | what | evidence (file:line) | fix | size |
| --- | --- | --- | --- | --- | --- |
| P1-1 | closed | The conversation store the engine uses is the shared `src/core` file; the folder holds only the `deps/` copy. | deps/ snapshot deleted from the container | - | S |
| P1-2 | open | Pictures: with vision off, `--mmproj` is refused; with it on, the unit needs the clip/mtmd headers and the `mtmd`/`llama` targets. | `vision/vision.cpp:22-30`; `vision/vision_registry.hpp:24` maps Qwen4 to `qwen3vl_merger`. | Decide text-only or copy the vision branch with its two targets; do not leave it half-declared. | M |
| P1-3 | partial | Most Qwen4 host tests live outside the folder and are registered inline by the parent. | `tests/core/qwen4_*` (30 files); the four in-folder `tests/model/qwen4_*_test.cu` are here; `dev/tests` has no `CMakeLists.txt`, so `add_subdirectory(tests)` is skipped. | Copy the host tests into the unit and register them in its `CMakeLists.txt`, or keep them in the parent battery. | M |
| P1-4 | open | The family row grants q8_0 and fp16 KV, while the workspace record says Qwen4 runs q4_0 only and q8_0 does not start. | `runtime/engine.cpp:2019` row has the q8_0 and fp16 columns true; `docs/MEMORY.md` says q8_0 does not start and f16 is too large. UNVERIFIED: needs a run. | Prove with `hyper --model <qwen4> --kv q8_0`; if it fails, set the columns false for kQwen4. | XS |

## P2: cleanup and doc debt

| # | state | what | evidence (file:line) | fix | size |
| --- | --- | --- | --- | --- | --- |
| P2-1 | done | `qwen4_attn_chain.cu`/`.hpp` are deleted. | Nothing in the folder included the header; `dev/CMakeLists.txt` never named the source; both files were removed on 2026-12-07. The unregistered `tests/core/qwen4_attn_chain_test.cu` remains outside this folder. | None left here. | - |
| P2-2 | done | Other-arch unit files sat in the folder. | The 11 files in `FILES.md` section 2 were deleted. | None left. | - |
| P2-3 | done | Other-arch and generic tests/benches no longer belong to a Qwen4 unit. | `FILES.md` lists 26 test/bench copies: 10 live, 14 dead copies of `src/hyper/*` tests, 2 orphans. | Wire the 10 live ones to the module paths, or drop the dead copies and orphans. | S |
| P2-4 | open | The unit's copies of `kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/mmq.cu` and `kernels/mmq_nvfp4*.cu` collide with the parent libraries. | `dev/CMakeLists.txt:2174` (`hyper_engine`) and 1996, 2008 (`hyper_mmq`); `CMakeLists.txt` lists the same TUs. There is no `fattn.cu` copy in this folder. | Drop the unit's copies, keep `kernels/mmq_nvfp4_halves.cu` in the unit only. | S |
| P2-5 | done | `main.cpp` help text no longer names another family. | `runtime/main.cpp:1` opens as a Qwen4 engine, and a grep for `Qwen3.6` and `Inkling` over the file returns 0 matches. | None left. | - |
| P2-6 | done | The staging switches and their member comments are family-neutral. | `runtime/engine.hpp:1110-1114` now names `HYPER_STAGE_INFO`; `runtime/engine.cpp` reads `HYPER_STAGE_INFO`, `HYPER_STAGE_LOG` and `HYPER_STAGE_GROUP_MAX` (`qwen4.hpp:189` still names `Qwen35` and is outside this pass). | None left in `runtime/engine.hpp`. | - |
| P2-7 | done | The vision registry had rows for the other arches. | `vision/vision_registry.hpp` now has the one `qwen4exp` row. | None left. | - |
| P2-8 | done | `vision.cpp` no longer keeps the Inkling 2 projector branch. | `vision/vision.cpp` lost the `case PROJECTOR_TYPE_INKLING2V` branch on 2026-12-07; Qwen4 maps to `qwen3vl_merger`. | None left. | - |
| P2-9 | closed | `deps/` is an inert snapshot, not compiled and not authoritative. | deps/ snapshot deleted from the container | - | - |
| P2-10 | done | `AGENTS.md` said the code was not here yet and undercounted it. | Rewritten 2026-12-07. | None left. | - |
| P2-11 | done | `ARCHITECTURE.md` repeated the "not here yet" claim and had stale `engine.cpp` line refs. | Rewritten 2026-12-07 with the current numbers. | None left. | - |
| P2-12 | done | `FILES.md` counts had drifted. | Rewritten 2026-12-07 from a listing: 113 files, 33 compiled, 111 source/document files. | None left. | - |
| P2-13 | closed | `FILES.md` said the conversation sources were not copied. | deps/ snapshot deleted from the container | - | - |
| P2-14 | open | `BENCH.md` cannot name a binary or a commit for this unit, because no per-arch target is wired. | `BENCH.md` carries `binary = PENDING`. | Fill from the first Qwen4-only build; keep PENDING until measured. | XS |

## Keep when the folder goes Qwen4-only

The host, kernel, cache, platform and vision modules listed in `FILES.md` stay
(do not prune). All 33 compiled sources stay.

## Counts and the biggest blocker

- P0: 8 (4 done, 2 partial, 2 open)
- P1: 4 (1 partial, 3 open)
- P2: 14 (12 done, 2 open)

Biggest blocker: P0-1. No working target names the folder, so the unit is not
exercised; the only current route compiles the copy inside `hyper_qwen4` from
`src/hyper/shell/gen/`, together with the other three arches (P0-2). Next is
P0-6 and P0-4: the missing CUDA arch and runtime links, and the pinned llama.cpp
include paths, make the new `CMakeLists.txt` unrunnable off this machine.

## State 2026-12-07 (multi-arch milestone)

- The container builds as `hs_<arch>` from the generated per-file wrappers; `hyper_multi`
  (option `HYPER_MULTI_ARCH`) links all four containers into one binary with the shell.
- `kernels/mmq.hpp` here is the full MMQ facade. There is no `fattn.hpp` or `fattn.cu`
  copy in this folder; `kernels/mmq.cu` and `kernels/mmq_nvfp4*.cu` are the shared
  kernel copies, and `src/hyper/kernels.cu` is the flat reference.
- The `kernels/kernels.cu`, `kernels/fwht.cu` and `kernels/mmq*` copies in this folder
  are not compiled by the milestone build; wave 2 forks them into `hs_<arch>` and
  drops the shared hyper libraries.
  A fork also needs `ggml-cuda/quantize.cu`, `ggml-cuda/template-instances/mmq-instance-{mxfp4,nvfp4}.cu`
  and `src/hyper/host/ggml_cuda_host.cu` copied here and wrapped, or the link fails (tried and reverted
  2026-12-07).
- A load test with this container's model through `hyper_multi` passed (see `docs/MEMORY.md`).
- Settled this pass: the `INKLING2_*` stage switches are now `HYPER_STAGE_*` and
  `HYPER_NVFP4_HALVES`.
- Still open: the container `CMakeLists.txt` is not added by the parent yet.
