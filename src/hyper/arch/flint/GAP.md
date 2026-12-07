# Flint GAP audit

Read-only audit of `dev\src\hyper\arch\flint\`. No build, no git, no server.
Scope: the 71 engine sources, by module, and the container docs.

Format: P0 blocks a build, P1 blocks a serve (or a one-family build), P2 cleanup.
Size: S = under an hour, M = a day, L = multi-day. Status says what the trim
changed; nothing was re-verified by a build.

## P0 - blocks a build

| # | gap | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P0-1 | No per-arch build entry. | open, narrowed: `CMakeLists.txt` now exists (`hyper_flint_unit`) but the parent does not `add_subdirectory` it. | the file says "NOT ADDED BY THE PARENT YET"; `dev/CMakeLists.txt` does not name `arch/flint`. | Add the `add_subdirectory` call when the parent switches off the generated wrappers. | S |
| P0-2 | One source needed by the kernel library was absent: `src/ngram/ple_reader.cpp`. | closed | deps/ snapshot deleted from the container | - | - |
| P0-3 | `deps/` is wired to nothing. | closed | deps/ snapshot deleted from the container | - | - |
| P0-4 | The llama.cpp checkout is an undeclared build input. | open | `runtime/engine.cpp` includes `ggml.h`; `experts/cpu_experts.cpp` `ggml.h`, `ggml-cpu.h`; `vision/vision.cpp` `clip*.h`, `gguf.h`, `llama.h`, `mtmd-*.h`; `kernels/mmq*.cu` the llama.cpp CUDA kernels. None is in this folder. | Carry `HYPER_GGML_DIR` plus the FetchContent fallback and its includes. | ~40 lines |
| P0-5 | The CUDA gate and target flags are not carried. | partly fixed | `CMakeLists.txt` sets `HYPER_DEV_ENV_CUDA=1`, `HYPER_Q6K_EXPERTS=1`, `HYPER_GDN_MMA=1`, `GGML_USE_CPU` and `/bigobj`; it does not carry the parent's arch gate or the mmq CUDA flags. | Copy the gate; add the two flags if mmq objects ever build here. | ~50 lines |

## P1 - blocks a serve, or a one-family build

| # | gap | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P1-1 | `runtime/engine.cpp` included and constructed the three other units. | fixed in this copy | `runtime/engine.cpp:1989` is `enum class Family { kFlint }`; one registry row, one factory case; no other-unit include. | none | - |
| P1-2 | `runtime/main.cpp` reached into Qwen4's PLE table and env knobs. | fixed in this copy | no `qwen4` include or call remains in `runtime/main.cpp`. | none | - |
| P1-3 | `runtime/engine.hpp` carried Inkling 2 staging state and arch-named comments. | partly fixed in this copy | five `stage_*` counters at 1111-1115 now cite `HYPER_STAGE_INFO`; the residual and visit comments at 581 and 640 are family-neutral; generic base comments still mention Inkling 2 at 7-8 and 125. | Finish rewording; drop the counters with the staging code. | ~5 lines |
| P1-4 | `runtime/engine.cpp` kept an Inkling 2 exception and Inkling env reads. | partly fixed in this copy | `runtime/engine.cpp:8056,8104,8178,8182` now read `HYPER_STAGE_INFO`, `HYPER_STAGE_LOG` and `HYPER_STAGE_GROUP_MAX`; the old Inkling-named comments at 6643 and 6966 are reworded. | Finish other-family comment cleanup; cosmetic for a one-family build. | ~5 lines |
| P1-5 | The vision registry and encoder named the other families. | partly fixed in this copy (one comment left) | `vision/vision_registry.hpp` holds the `flint` row only; line 50 still says the help joins "qwen35moe and Inkling 2". The Inkling 2V projector case is deleted from `vision/vision.cpp`. | Reword line 50. | S |
| P1-6 | One `..` include did not resolve in the folder. | closed | deps/ snapshot deleted from the container | - | - |
| P1-7 | Prune order: the deletes could not land before the registry and host trim. | fixed | the trim and the deletes are both in this copy. | none | - |
| P1-8 | `--help` text hardcoded the other families. | open | `runtime/main.cpp:1` names Qwen3.6 and Inkling 2; `runtime/main.cpp:2018,2022` print the Inkling-only flags. | Reword line 1; delete the two help lines. | ~10 lines |
| P1-9 | The startup line reported a Qwen4 cache name. | fixed in this copy | no `HYPER_QWEN4_IDX_KV` remains in `runtime/main.cpp`. | none | - |

## P2 - cleanup

| # | gap | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P2-1 | 49 other-unit files sat at the root. | fixed | 44 deleted (Qwen3.6, Inkling 2, Qwen4); the five `gdn_mma*` files stayed as shared kernel support. | none | - |
| P2-2 | 28 tests and benches sat at the root, none Flint's but one. | open by design | 22 remain; `tests/kernels/sink_attend_test.cu` is the closest to a Flint check, the rest are shared. | Keep; the shared tests guard shared primitives. | - |
| P2-3 | `deps/src` carried 92 test `main(` definitions. | closed | deps/ snapshot deleted from the container | - | M |
| P2-4 | Two docs said the move had not happened. | fixed | `AGENTS.md` and `ARCHITECTURE.md` rewritten for the trimmed folder. | none | - |
| P2-5 | `ARCHITECTURE.md` paths and line numbers were the flat tree's. | fixed | paths are relative to this folder; kernel paths point at `kernels/kernels.cu` or `deps/`. | none | - |
| P2-6 | Root file count was wrong. | fixed | 81 files: 71 sources, 9 docs, `BUILD.txt`; `CMakeLists.txt` makes 82 entries. | none | - |
| P2-7 | `deps/` was called byte-identical but was not. | closed | deps/ snapshot deleted from the container | - | - |
| P2-8 | `--verify` overstated completeness. | fixed in wording | `FILES.md` states the snapshot contents and count; it does not repeat the tool's `missing=0`. | none | - |
| P2-9 | CMake line references in `FILES.md` had drifted. | fixed | `FILES.md` cites target names, not line numbers. | none | - |
| P2-10 | `README.md` described a build that did not exist. | fixed | says the `CMakeLists.txt` is inert and the parent still builds the flat tree. | none | - |
| P2-11 | `BENCH.md` is consistent, not stale. | no change | PENDING rows remain; no target runs yet. | none | 0 |

Counts: P0 5 (1 fixed, 1 not a gap, 1 partly fixed, 2 open), P1 9 (5 fixed, 3 partly fixed, 1 open), P2 11 (9 fixed, 2 open by design).

## Single biggest blocker

P0-1: the entry exists but the parent does not `add_subdirectory` it, so nothing
builds from this folder's `CMakeLists.txt`. Every other gap stays invisible
to a build.

## State 2026-12-07 (multi-arch milestone)

- The container sources are compiled as `hyper_<arch>` through the generated per-file
  wrappers; this folder's `CMakeLists.txt` is not added by the parent yet, so it builds
  nothing.
- `kernels/mmq.hpp`, `fattn.hpp` and `kernels/gdn_mma.hpp` here are forwarding stubs to the flat headers: the
  shared kernels are still compiled once, so this folder is not yet self-contained.
- The `kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/mmq*.cu` and `fattn.cu` copies in this folder are not compiled by
  the milestone build; wave 2 forks them into `hyper_<arch>` and drops the shared hyper libraries.
  A fork also needs `ggml-cuda/quantize.cu`, `ggml-cuda/template-instances/mmq-instance-{mxfp4,nvfp4}.cu`
  and `src/hyper/host/ggml_cuda_host.cu` copied here and wrapped, or the link fails (tried and reverted
  2026-12-07).
- A load test with this container's model through `hyper_multi` passed (see `docs/MEMORY.md`).
- Still open: the container `CMakeLists.txt` is not added by the parent yet; the
  `INKLING2_*` stage switches are now the family-neutral `HYPER_STAGE_*` names.
