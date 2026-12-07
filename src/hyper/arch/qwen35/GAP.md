# qwen35 GAP audit

Read-only audit of `dev\src\hyper\arch\qwen35\`. No build, no git, no server.
Scope: the code files in the module tree, the docs beside them.

**Superseded 2026-12-07 (wave 2).** The parent builds this folder from the 24
wrappers generated out of `BUILD.txt`; the folder has no `CMakeLists.txt`. Rows
that claim a local CMake file or a "flat tree" build, and the file counts they
carried, are history; the current counts are in `FILES.md` and the wave 2 note in
`TODO.md`.

Format: P0 blocks a build, P1 blocks a serve (or a one-family build), P2 cleanup.
Size: S = under an hour, M = a day, L = multi-day. Status says what the trim
changed; nothing was re-verified by a build.

## P0 - blocks a build

| # | what | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P0-1 | No build entry for this folder. | closed 2026-12-07 (wave 2) | the parent builds `hyper_qwen35` from the 24 generated wrappers produced from `BUILD.txt` (`dev/CMakeLists.txt:2167-2208`); there is no local `CMakeLists.txt` | none | - |
| P0-2 | llama.cpp/ggml headers are not in the folder or in `deps\`. | open | `engine.cpp` includes `ggml.h`; `cpu_experts.cpp` includes `ggml.h`, `ggml-cpu.h`; `vision.cpp` includes `clip*.h`, `gguf.h`, `llama.h`, `mtmd-*.h`; `mmq*.cu` and `fattn_mma.cuh` include the llama.cpp CUDA kernels. All are absent from this folder. | Keep the pinned checkout as a build input (`HYPER_GGML_DIR` or FetchContent) and add its includes. | M |
| P0-3 | `src/ngram/ple_reader.cpp` was absent from `deps\`. | closed | deps/ snapshot deleted from the container | - | - |
| P0-4 | The static libraries the engine links are defined only in the parent. | closed by design | `hyper_llamacpp`, `hyper_mmq`, `ggml-cpu`, `ggml-base` are linked by the parent's `hyper_qwen35` target (`dev/CMakeLists.txt:2204-2206`); this folder defines no targets | none | - |
| P0-5 | `ggml_cuda_host.cu` is in `deps\` but no target compiles it. | closed | deps/ snapshot deleted from the container | - | S |
| P0-6 | CUDA arch and per-target options are not fully carried. | closed | the parent's target sets `HYPER_DEV_ENV_CUDA=1`, `HYPER_Q6K_EXPERTS=1`, `HYPER_GDN_MMA=1`, `HYPER_NVFP4=1`, `/bigobj` and `--extended-lambda -use_fast_math` (`dev/CMakeLists.txt:2188-2199`) | none | - |

## P1 - blocks a serve, or a one-family build

| # | what | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P1-1 | `main.cpp` called a sibling engine's PLE table. | fixed in this copy | no include or call remains in `main.cpp`; the three flags are gone. | none | - |
| P1-2 | `engine.cpp` included and constructed the other three units. | fixed in this copy | `engine.cpp:1989` is `enum class Family { kQwen36 }`; one registry row, one factory case; no other-unit include. | none | - |
| P1-3 | Staging instrumentation remains in the shared engine; its switches are now family-neutral. | open, renamed | `engine.hpp:1110-1114` (`stage_*` counters); `engine.cpp:8057,8105,8179,8183` (`HYPER_STAGE_*`), plus comments. | Remove with the staging code when it is no longer wanted; it compiles. | L |
| P1-4 | A sibling engine's CLI help stays in `main.cpp`. | partly fixed in this copy | the `--attn-requant` and `--loop-bf16` help and parse lines are gone from `main.cpp`. The two `Options` members remain unset in `engine.hpp:127,129`; they are dead fields, not a CLI surface. | Remove the two fields with the guess-type branch when the runtime is next edited. | S |
| P1-5 | `vision_registry.hpp` carried a row for every family. | fixed in this copy | the table now holds `qwen35moe` and `clover_moe` only. | none | - |
| P1-6 | `vision.cpp` dispatched a sibling engine's projector case. | fixed in this copy | the constructor's projector check admits only `qwen3vl_merger`, and the preprocessor switch now names only `PROJECTOR_TYPE_QWEN3VL`; every other type falls to the `default` refusal. | none | - |
| P1-7 | A relative include escaped the folder. | closed | deps/ snapshot deleted from the container | - | - |
| P1-8 | A parent target was said to compile all four units' GDN state test. | closed 2026-12-07 (wave 2) | no `hyper_gdn_mma_state_test` target exists in `dev/CMakeLists.txt`; the copy here had no target and was deleted | none | - |
| P1-9 | `engine.hpp` comments named the other families. | fixed in this copy | the stage counters use `HYPER_STAGE_INFO`; the flag, carry-rows and visits comments are family-neutral. | none | - |

## P2 - cleanup

| # | what | status | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P2-1 | `AGENTS.md` said the code had not moved. | fixed | rewritten for the trimmed folder. | none | - |
| P2-2 | `ARCHITECTURE.md` repeated the move claim. | fixed | rewritten; paths are relative to this folder. | none | - |
| P2-3 | `FILES.md` root count was stale. | fixed | now 110 files: 99 code (24 compiled, 6 tests, 69 headers), 10 docs, `BUILD.txt` (`FILES.md` section 1) | none | - |
| P2-4 | `FILES.md` deps inventory omitted `src\ngram`. | closed | deps/ snapshot deleted from the container | - | - |
| P2-5 | `README.md` described a build that did not exist. | fixed | says the parent builds the `BUILD.txt` wrappers and that there is no local `CMakeLists.txt`. | none | - |
| P2-6 | 49 other-unit files sat at the root. | fixed | the three sibling engines' files are deleted; the unit files remain. | none | - |
| P2-7 | 28 tests and benches sat at the root, none Qwen-only. | fixed 2026-12-07 (wave 2) | 6 tests remain under `tests/engines/qwen35/`; all six are wired. The 22 copies had a registered twin elsewhere or no target. | none | - |
| P2-8 | `deps\src` carries test `main(` definitions. | closed | deps/ snapshot deleted from the container | - | M |

## What the trim settled

Pruned: the 49 other-unit files and another engine's PLE path in `main.cpp`; the
registry, factory and vision table are one family. Kept: `qwen35.cpp`,
`qwen35.hpp`, `q35_scratch_arena.hpp`, `q35_scratch_arena_test.cpp`,
`gdn_mma_control.hpp`, `gdn_mma.hpp`, this unit's remaining tests, and the
engine frame and kernel copies.

## Single biggest blocker

None open in P0. The largest open item is P1-3 (the staging instrumentation that
is still read under family-neutral names); it compiles and is not a build block.

## State 2026-12-07 (after wave 2)

- The parent builds this container as `hyper_qwen35` from the 24 generated wrappers
  in `src/hyper/shell/gen/qwen35/`, one per `BUILD.txt` source
  (`dev/CMakeLists.txt:2167-2208`). There is no local `CMakeLists.txt`.
- The folder is 110 files / 2,462,129 bytes (this folder plus its six tests,
  measured 2026-12-07 wave 3): 24 compiled sources, 6 wired tests,
  69 headers, 10 docs, `BUILD.txt`. No include leaves the folder except this
  folder, the pinned llama.cpp headers, the host conversation store and CUDA.
- The six wired tests live under `tests/engines/qwen35/`.
- Nothing in this container has been built, tested or loaded since the strip.
  A number stays PENDING until a run produces it.
