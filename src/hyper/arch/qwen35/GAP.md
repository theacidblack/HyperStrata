# qwen35 GAP audit

Read-only audit of `dev\src\hyper\arch\qwen35\`. No build, no git, no server.
Scope: the 66 root engine files, `deps\` (359 files), the six container docs.

Format: P0 blocks a build, P1 blocks a serve (or a one-family build), P2 cleanup.
Size: S = under an hour, M = a day, L = multi-day. Status says what the trim
changed; nothing was re-verified by a build.

## P0 - blocks a build

| # | what | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P0-1 | No build entry for this folder. | open, narrowed: `CMakeLists.txt` now exists (`hs_qwen35_unit`) but the parent does not `add_subdirectory` it. | the file says "NOT ADDED BY THE PARENT YET"; `dev\CMakeLists.txt` does not name `arch/qwen35`. | Add the `add_subdirectory` call when the parent switches off the flat tree. | S |
| P0-2 | llama.cpp/ggml headers are not in the folder or in `deps\`. | open | `engine.cpp` includes `ggml.h`; `cpu_experts.cpp` includes `ggml.h`, `ggml-cpu.h`; `vision.cpp` includes `clip*.h`, `gguf.h`, `llama.h`, `mtmd-*.h`; `mmq*.cu` and `fattn_mma.cuh` include the llama.cpp CUDA kernels. All are absent from this folder. | Keep the pinned checkout as a build input (`STRATA_GGML_DIR` or FetchContent) and add its includes. | M |
| P0-3 | `src/ngram/ple_reader.cpp` was absent from `deps\`. | fixed in this copy | `deps\src\ngram` now holds 2 files; `deps\src\kernels\ngram.cpp` includes `strata/ngram/ple_reader.hpp`. | none | - |
| P0-4 | The static libraries the engine links are defined only in the parent. | open | `strata_core`, `strata_kernels`, `strata_spec`, `strata_poly_mmq` are defined in `dev\CMakeLists.txt`; this folder defines none. | The local `CMakeLists.txt` links them by name and leaves them to the parent. Keep it that way until the parent moves them. | L |
| P0-5 | `ggml_cuda_host.cu` is in `deps\` but no target compiles it. | open | `deps\src\prefill\ggml_cuda_host.cu` exists; the parent's `strata_poly_mmq` lists `src/prefill/ggml_cuda_host.cu`. | Resolve with the parent's mmq library; the local `CMakeLists.txt` does not compile it. | S |
| P0-6 | CUDA arch and per-target options are not fully carried. | partly fixed | the local `CMakeLists.txt` sets `STRATA_DEV_ENV_CUDA=1`, `STRATA_Q6K_EXPERTS=1`, `STRATA_POLY_GDN_MMA=1`, `GGML_USE_CPU` and `/bigobj`; it does not carry the parent's arch gate or `-use_fast_math --extended-lambda` for the mmq objects. | Keep the parent's arch gate; add the two CUDA flags if the mmq objects ever build here. | M |

## P1 - blocks a serve, or a one-family build

| # | what | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P1-1 | `main.cpp` called the Qwen4 PLE table. | fixed in this copy | no `qwen4` include or call remains in `main.cpp`; the three flags are gone. | none | - |
| P1-2 | `engine.cpp` included and constructed the other three units. | fixed in this copy | `engine.cpp:1989` is `enum class Family { kQwen36 }`; one registry row, one factory case; no other-unit include. | none | - |
| P1-3 | Staging instrumentation remains in the shared engine; its switches are now family-neutral. | open, renamed | `engine.hpp:1110-1114` (`stage_*` counters); `engine.cpp:8057,8105,8179,8183` (`STRATA_STAGE_*`), plus comments. | Remove with the staging code when it is no longer wanted; it compiles. | L |
| P1-4 | Inkling-only CLI stays in `main.cpp`. | open | `--attn-requant` and `--loop-bf16` help at `main.cpp:2018`, `2022`. | Delete the help and parse lines when the flags go. | S |
| P1-5 | `vision_registry.hpp` carried a row for every family. | fixed in this copy | the table now holds `qwen35moe` and `clover_moe` only. | none | - |
| P1-6 | `vision.cpp` dispatched an Inkling projector case. | fixed in this copy | no `PROJECTOR_TYPE_INKLING2V` case remains; the Qwen MLP/VL cases do. | none | - |
| P1-7 | A relative include escaped the folder. | fixed in this copy | `gdn_mma_test.cu:5` now includes `deps/src/kernels/cuda/gdn_mma.cuh`, which exists here. | none | - |
| P1-8 | The parent's `poly_gdn_mma_state_test` compiles all four units. | open (parent-side) | `dev\CMakeLists.txt` lists every unit's sources in that target. | Drop the non-Qwen source groups when the parent prunes. | S |
| P1-9 | `engine.hpp` comments named the other families. | fixed in this copy | the stage counters use `STRATA_STAGE_INFO`; the flag, carry-rows and visits comments are family-neutral. | none | - |

## P2 - cleanup

| # | what | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P2-1 | `AGENTS.md` said the code had not moved. | fixed | rewritten for the trimmed folder. | none | - |
| P2-2 | `ARCHITECTURE.md` repeated the move claim. | fixed | rewritten; paths are relative to this folder. | none | - |
| P2-3 | `FILES.md` root count was stale. | fixed | now 74 files: 66 sources, 7 docs, `CMakeLists.txt`. | none | - |
| P2-4 | `FILES.md` deps inventory omitted `src\ngram`. | fixed | `deps\src\ngram` row added, 2 files. | none | - |
| P2-5 | `README.md` described a build that did not exist. | fixed | says the `CMakeLists.txt` is inert and the parent still builds the flat tree. | none | - |
| P2-6 | 49 other-unit files sat at the root. | fixed | the Flint, Inkling 2 and Qwen4 files are deleted; the unit files remain. | none | - |
| P2-7 | 28 tests and benches at the root, none Qwen-only. | open by design | 23 remain; the unit's four GDN/arena tests plus the shared checks. | Keep; the shared tests guard shared primitives. | - |
| P2-8 | `deps\src` carries test `main(` definitions. | open | the snapshot keeps the shared test sources. | Decide with the parent; not a build blocker. | M |

## What the trim settled

Pruned: the 49 other-unit files and the Qwen4 PLE path in `main.cpp`; the
registry, factory and vision table are one family. Kept: `qwen35.cpp`,
`qwen35.hpp`, `q35_scratch_arena.hpp`, `q35_scratch_arena_test.cpp`,
`gdn_mma_control.hpp`, `gdn_mma.hpp`, their GDN tests, and the shared engine
frame and kernel copies.

`deps\` is unchanged at 359 files and now includes `src\ngram`.

## Single biggest blocker

P0-1: the entry exists but nothing builds from this folder, so every other gap
stays invisible to a build until the parent adds it.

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
- `deps/` is an inert snapshot: not compiled and not on any include path in the milestone build.
- The stage switches remain in the shared stage path under the neutral `STRATA_STAGE_*` names.
- Still open: the container `CMakeLists.txt` is not added by the parent yet.
