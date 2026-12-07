# Flint GAP audit

Read-only audit of `dev\src\hyper\arch\flint\`. No build, no git, no server.
Scope: the 64 root engine files, `deps\` (359 files), the six container docs.

Format: P0 blocks a build, P1 blocks a serve (or a one-family build), P2 cleanup.
Size: S = under an hour, M = a day, L = multi-day. Status says what the trim
changed; nothing was re-verified by a build.

## P0 - blocks a build

| # | gap | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P0-1 | No per-arch build entry. | open, narrowed: `CMakeLists.txt` now exists (`hs_flint_unit`) but the parent does not `add_subdirectory` it. | the file says "NOT ADDED BY THE PARENT YET"; `dev/CMakeLists.txt` does not name `arch/flint`. | Add the `add_subdirectory` call when the parent switches off the generated wrappers. | S |
| P0-2 | One source needed by the kernel library was absent: `src/ngram/ple_reader.cpp`. | fixed in this copy | `deps/src/ngram` now holds 2 files; `deps/src/kernels/ngram.cpp` includes `strata/ngram/ple_reader.hpp`. | none | - |
| P0-3 | `deps/` is wired to nothing. | open | `CMakeLists.txt` here adds `${CMAKE_SOURCE_DIR}/include` and this folder, but not `deps/include`; no `.cu` is compiled. | Add `deps/include` to the include list so the audited copy is the compiled copy. | config only |
| P0-4 | The llama.cpp checkout is an undeclared build input. | open | `engine.cpp` includes `ggml.h`; `cpu_experts.cpp` `ggml.h`, `ggml-cpu.h`; `vision.cpp` `clip*.h`, `gguf.h`, `llama.h`, `mtmd-*.h`; `mmq*.cu` and `fattn_mma.cuh` the llama.cpp CUDA kernels. None is in this folder. | Carry `STRATA_GGML_DIR` plus the FetchContent fallback and its includes. | ~40 lines |
| P0-5 | The CUDA gate and target flags are not carried. | partly fixed | `CMakeLists.txt` sets `STRATA_DEV_ENV_CUDA=1`, `STRATA_Q6K_EXPERTS=1`, `STRATA_POLY_GDN_MMA=1`, `GGML_USE_CPU` and `/bigobj`; it does not carry the parent's arch gate or the mmq CUDA flags. | Copy the gate; add the two flags if mmq objects ever build here. | ~50 lines |

## P1 - blocks a serve, or a one-family build

| # | gap | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P1-1 | `engine.cpp` included and constructed the three other units. | fixed in this copy | `engine.cpp:1989` is `enum class Family { kFlint }`; one registry row, one factory case; no other-unit include. | none | - |
| P1-2 | `main.cpp` reached into Qwen4's PLE table and env knobs. | fixed in this copy | no `qwen4` include or call remains in `main.cpp`. | none | - |
| P1-3 | `engine.hpp` carried Inkling 2 staging state and arch-named comments. | open | `engine.hpp:1111-1115` five `stage_*` counters; comments at 7-8, 125, 271, 354, 381, 583, 642, 710, 719, 1373. | Reword comments; drop the counters with the staging code. | ~20 lines |
| P1-4 | `engine.cpp` kept an Inkling 2 exception and Inkling env reads. | open | `engine.cpp:8056,8104,8178,8182` `INKLING2_*`; comments at 2007, 2143, 2342, 2365, 2909, 3137, 4880, 6643, 6966. | Rename or delete with the staging code; cosmetic for a one-family build. | ~10 lines |
| P1-5 | The vision registry and encoder named the other families. | fixed in this copy (one comment left) | `vision_registry.hpp` holds the `flint` row only; line 50 still says the help joins "qwen35moe and Inkling 2". `vision.cpp:97-98` still handles the Inkling 2V projector. | Reword line 50; delete the projector case. | S |
| P1-6 | One `..` include did not resolve in the folder. | fixed in this copy | `gdn_mma_test.cu:5` now includes `deps/src/kernels/cuda/gdn_mma.cuh`, which exists here. | none | - |
| P1-7 | Prune order: the deletes could not land before the registry and host trim. | fixed | the trim and the deletes are both in this copy. | none | - |
| P1-8 | `--help` text hardcoded the other families. | open | `main.cpp:1` names Qwen3.6 and Inkling 2; `main.cpp:2018,2022` print the Inkling-only flags. | Reword line 1; delete the two help lines. | ~10 lines |
| P1-9 | The startup line reported a Qwen4 cache name. | fixed in this copy | no `STRATA_QWEN4_IDX_KV` remains in `main.cpp`. | none | - |

## P2 - cleanup

| # | gap | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P2-1 | 49 other-unit files sat at the root. | fixed | 44 deleted (Qwen3.6, Inkling 2, Qwen4); the five `gdn_mma*` files stayed as shared kernel support. | none | - |
| P2-2 | 28 tests and benches sat at the root, none Flint's but one. | open by design | 22 remain; `sink_attend_test.cu` is the closest to a Flint check, the rest are shared. | Keep; the shared tests guard shared primitives. | - |
| P2-3 | `deps/src` carried 92 test `main(` definitions. | open | the snapshot keeps the shared test sources. | Decide with the parent; not a build blocker. | M |
| P2-4 | Two docs said the move had not happened. | fixed | `AGENTS.md` and `ARCHITECTURE.md` rewritten for the trimmed folder. | none | - |
| P2-5 | `ARCHITECTURE.md` paths and line numbers were the flat tree's. | fixed | paths are relative to this folder; kernel paths point at `kernels.cu` or `deps/`. | none | - |
| P2-6 | Root file count was wrong. | fixed | 72 files: 64 sources, 7 docs, `CMakeLists.txt`. | none | - |
| P2-7 | `deps/` was called byte-identical but was not. | fixed | `deps/src/ngram` is present; the total is 359 files. | none | - |
| P2-8 | `--verify` overstated completeness. | fixed in wording | `FILES.md` states the snapshot contents and count; it does not repeat the tool's `missing=0`. | none | - |
| P2-9 | CMake line references in `FILES.md` had drifted. | fixed | `FILES.md` cites target names, not line numbers. | none | - |
| P2-10 | `README.md` described a build that did not exist. | fixed | says the `CMakeLists.txt` is inert and the parent still builds the flat tree. | none | - |
| P2-11 | `BENCH.md` is consistent, not stale. | no change | PENDING rows remain; no target runs yet. | none | 0 |

Counts: P0 5 (2 fixed), P1 9 (6 fixed), P2 11 (9 fixed, 2 open by design).

## Single biggest blocker

P0-1 with P0-3: the entry exists but nothing builds from this folder, and the
entry does not yet point at `deps/`. Every other gap stays invisible to a build.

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
- Still open: `deps/` is not on the include path; `INKLING2_*` stage switches remain in the shared
  stage path; the container `CMakeLists.txt` is not added by the parent yet.
