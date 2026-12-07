# Flint gaps

Open gaps with ids. Read-only findings unless a row says otherwise; no build, no
run, no git from this folder. Every row was re-checked against the folder on
2026-12-07. A row is closed only when the evidence line is true today.

Format: P0 blocks a build, P1 blocks a serve (or a one-family build), P2 cleanup.
Size: S = under an hour, M = a day, L = multi-day.

## P0 - blocks a build

None open. The root `CMakeLists.txt` builds `hyper_flint` from the 23 sources
`BUILD.txt` names, through the generated wrappers under
`src/hyper/shell/gen/flint/`, and links `hyper_llamacpp`, `hyper_mmq`,
`ggml-cpu`, `ggml-base`, the CUDA runtime and `Threads`. A model load and a run
are still the owner's step (`TODO.md` W0); a build is not blocked by this folder.

| # | gap | status |
| --- | --- | --- |
| P0-1 | No per-arch build entry. | closed: there is no `CMakeLists.txt` here by design; the parent's wrapper loop is the entry. |
| P0-2 | A source the kernel library needed was absent. | closed: the deps snapshot was deleted. |
| P0-3 | `deps/` was wired to nothing. | closed: deleted. |
| P0-4 | The llama.cpp checkout is a build input. | closed: `hyper_llamacpp` is an INTERFACE target exporting `ggml/include`, `ggml/src`, `src/ggml-cuda`. |
| P0-5 | CUDA gate and target flags were not carried. | closed: the parent sets `HYPER_DEV_ENV_CUDA=1`, `HYPER_Q6K_EXPERTS=1`, `HYPER_GDN_MMA=1`, `HYPER_NVFP4=1`, `/bigobj` and `--extended-lambda -use_fast_math` for `hyper_flint`. |

## P1 - blocks a serve, or a one-family build

| # | gap | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P1-1 | `runtime/engine.cpp` included the other units. | fixed | `enum class Family { kFlint }`, one registry row, one factory case. | none | - |
| P1-2 | `runtime/main.cpp` reached into another unit's tables. | fixed | no other-unit include or call remains. | none | - |
| P1-3 | `runtime/engine.hpp` carried another unit's staging state. | fixed in this copy | the staging counters cite `HYPER_STAGE_INFO`; generic base comments still name an engine, tracked in P2-14. | finish the comment sweep | S |
| P1-4 | `runtime/engine.cpp` kept another unit's env reads. | fixed in this copy | the stage switches read `HYPER_STAGE_INFO`, `HYPER_STAGE_LOG` and `HYPER_STAGE_GROUP_MAX`. | none | - |
| P1-5 | The vision registry named other architectures. | fixed 2026-12-07 (P3) | `vision/vision_registry.hpp` holds the `flint` row only; the help comment says the list is empty. | none | - |
| P1-6 | One `..` include did not resolve in the folder. | closed | deps snapshot deleted. | none | - |
| P1-7 | The deletes could not land before the registry trim. | fixed | both are in this copy. | none | - |
| P1-8 | `--help` text hardcoded other families. | closed | `runtime/main.cpp` names no family; the two family-only flags are not in the CLI. | none | - |
| P1-9 | The startup line reported another unit's cache name. | fixed | no such env name remains in `runtime/main.cpp`. | none | - |

## P2 - cleanup

| # | gap | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P2-1 | Other-unit files sat at the root. | fixed | the other units' files were deleted; the five `gdn_mma*` files stayed as shared kernel support. | none | - |
| P2-2 | Uncompiled test and bench copies sat here. | fixed 2026-12-07 | 22 copies cut; no bench or manual tool copy remains. | none | - |
| P2-3 | `deps/src` carried test `main(` definitions. | closed | deps snapshot deleted. | none | - |
| P2-4 | Two docs said the move had not happened. | fixed | `AGENTS.md` and `ARCHITECTURE.md` describe the trimmed folder. | none | - |
| P2-5 | `ARCHITECTURE.md` paths were the flat tree's. | fixed | paths are relative to this folder. | none | - |
| P2-6 | The root file count was wrong. | fixed 2026-12-07 (P3) | 97 files: 86 source and header, 10 Markdown, `BUILD.txt`; all 86 reachable. | none | - |
| P2-7 | `deps/` was called byte-identical but was not. | closed | deleted. | none | - |
| P2-8 | `--verify` overstated completeness. | fixed in wording | `FILES.md` states counts and evidence, not a tool's summary. | none | - |
| P2-9 | CMake line references in `FILES.md` had drifted. | fixed | `FILES.md` cites target names, not line numbers. | none | - |
| P2-10 | `README.md` described a build that did not exist. | fixed | it states the wrapper route and that no `CMakeLists.txt` exists here. | none | - |
| P2-11 | `BENCH.md` is consistent, not stale. | no change | every number is PENDING; no run exists. | none | 0 |
| P2-12 | `runtime/engine.hpp` still comments a flag (`--attn-requant`) that no CLI parses; its `guess_type_` field takes the value from the guess-table path. `loop_bf16` and the looped-core weight table are already gone (P1). | open | `guess_type_` has no writer that a CLI reaches; the flag text is documentation only. | reword the comment to name what sets `guess_type_`, or delete the field with the code it serves | S |
| P2-13 | `artifact/model_family.hpp` carried an unreachable `Qwen35Moe` enum row, and `artifact/gguf_reader.hpp` had a `qwen35moe` check beside it. | fixed 2026-12-07 (P3) | no compiled source called `check_architecture`, `check_engine_architecture` or `model_family`; the load path uses the engine's own `kFamilies` row. Both headers and the guard were deleted, with the `ModelFamily` field in `core/geometry.hpp`. | none | - |
| P2-14 | Live code names other families in comments. | fixed 2026-12-07 (P3) | `ISOLATION.md` section 4 now lists two files: six dead `dsv4_*` declarations in `kernels/kernels.hpp` and eight `clip.h` projector kinds in `vision/vision.cpp`. Every comment hit was neutralised. | the `dsv4_*` declarations are the kernels wave's job | S |

Counts: P0 5 (all closed), P1 9 (all fixed or closed), P2 14 (13 closed,
fixed or no change; 1 open: P2-12).

## Single biggest blocker

P2-12: `runtime/engine.hpp` still comments a flag `--attn-requant` that no CLI
parses, beside a `guess_type_` field. It is the only open gap, it changes no
behaviour, and it is a frame file, so it is not the support layer's to edit.
Everything else the earlier audits found (the dead family row, the dead guard,
the foreign comments) is closed.

## State 2026-12-07 (multi-arch milestone)

- The container sources are compiled as `hyper_flint` through the generated
  per-file wrappers in `src/hyper/shell/gen/flint/`; there is no per-folder
  `CMakeLists.txt`.
- `kernels/mmq.hpp`, `kernels/gdn_mma.hpp`, `kernels/fwht.hpp` and
  `kernels/native_mmvq.hpp` are this engine's own declarations, not forwarding
  stubs.
- `kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/iq_kernels.cu`,
  `kernels/verify_kernels.cu`, `kernels/mmq*.cu` and `platform/device.cu` are
  compiled here per engine from `BUILD.txt`.
- A load test through the binary is recorded in `docs/MEMORY.md`; nothing here
  re-runs it.
- Still open: P2-12.
