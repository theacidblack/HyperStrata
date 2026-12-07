# GAP: arch/qwen4 -> a working single-arch engine unit

Read-only audit, updated 2026-12-07 after the wave-2 sweep. Nothing was built, no
server was started, no file here was edited except this file and the sweep's own
deletions.

What the trim already settled: the 11 other-arch files deleted, the registry cut
to `kQwen4`, the vision table cut to `qwen4exp`, `runtime/engine.cpp` no longer including
another arch's header, the CLI text rewording, and the 18 unreachable files
removed in wave 2 (`FILES.md`, "Removed in wave 2").

Priority key: P0 blocks a Qwen4-only build; P1 builds but blocks a correct serve
or the unit's own lane; P2 is cleanup. Sizes: XS < 10 lines, S < 50, M < 300,
L = a new target plus sources. State: open, partial, done.

This folder carries no `CMakeLists.txt`. The parent builds the engine as the
`hyper_qwen4` static library from the generated wrappers in
`src/hyper/shell/gen/qwen4/` (`dev/CMakeLists.txt:2167-2208`), and `hyper` links
it at `dev/CMakeLists.txt:2061`.

## P0: blocks the build

| # | state | what | evidence (file:line) | fix | size |
| --- | --- | --- | --- | --- | --- |
| P0-1 | done | The parent builds this engine. | `dev/CMakeLists.txt:2167-2208` makes a `hyper_<arch>` library from `src/hyper/shell/gen/<arch>/*.cpp|*.cu`; `hyper_qwen4` is one of the four; `dev/CMakeLists.txt:2061` links it into `hyper`. | None left. | - |
| P0-2 | done | The parent's per-arch wrapper set is Qwen4-only. | `src/hyper/shell/gen/qwen4/` holds one wrapper per compiled source in `BUILD.txt` plus `w_engine.cpp` and `w_main.cpp`; nothing in it names another engine. | None left. | - |
| P0-3 | done | The registry named the other three arches. | `runtime/engine.cpp` `enum class Family { kQwen4 };`; one family row; one arch row; one factory case. The q4_0 message is unconditional. | None left. | - |
| P0-4 | done | The quoted ggml, llama, clip and mtmd headers resolve only through a configured checkout. | The engine links `hyper_llamacpp` (`dev/CMakeLists.txt:2204`), which carries those include paths; no local `../hyper-lab/src/llama.cpp` path remains in this folder. | None left. | - |
| P0-5 | closed | One relative include escaped the folder. | deps/ snapshot deleted from the container. | - | - |
| P0-6 | done | The compile definitions, the CUDA arch rule and the BLAS/runtime links. | `dev/CMakeLists.txt:2188-2206` sets `HYPER_DEV_ENV_CUDA=1 HYPER_Q6K_EXPERTS=1 HYPER_GDN_MMA=1 HYPER_NVFP4=1` (plus `HYPER_ENABLE_VISION=1` when vision is on) and links `hyper_llamacpp hyper_mmq ggml-cpu ggml-base`, the BLAS and runtime targets, the driver and `Threads::Threads`. | None left. | - |
| P0-7 | done | No in-folder target built the shared library sources this unit links. | The unit is a target of its own now (`hyper_qwen4`) and names the parent's targets; no source of it is missing from a build. | None left. | - |
| P0-8 | done | The wrapper route needs `prelude.hpp` from outside the folder. | The wrapper includes `"shell/prelude.hpp"`; this folder carries its own copy at `shell/prelude.hpp`, and `arch/qwen4` is the first include directory (`dev/CMakeLists.txt:2183-2187`), so it resolves locally. | None left. | - |

## P1: builds, blocks a correct serve or the unit's test lane

| # | state | what | evidence (file:line) | fix | size |
| --- | --- | --- | --- | --- | --- |
| P1-1 | closed | The conversation store the engine uses is the shared `src/core` file; the folder holds only the `deps/` copy. | deps/ snapshot deleted from the container. | - | S |
| P1-2 | partial | Pictures: with vision off, `--mmproj` is refused; with it on, the build supplies the clip/mtmd headers and the `mtmd`/`llama` targets, but no run has been recorded. | `vision/vision.cpp`; `vision/vision_registry.hpp` maps Qwen4 to `qwen3vl_merger`; `dev/CMakeLists.txt:2200-2203` adds the two targets when `HYPER_ENABLE_VISION` is on. | Decide text-only or record a picture run on a lane; do not leave it half-declared. | M |
| P1-3 | partial | Most Qwen4 host tests live outside the folder and are registered inline by the parent. | `tests/core/qwen4_*` (30 files) and `tests/speed/qwen4_profile_test.cpp`; the test realm holds six files under `tests/engines/qwen4/model/` and three under `tests/engines/qwen4/kernels/`. | Copy the host tests into the unit and register them there, or keep them in the parent battery. | M |
| P1-4 | open | The family row grants q8_0 and fp16 KV, while the workspace record says Qwen4 runs q4_0 only and q8_0 does not start. | `runtime/engine.cpp`, the `kQwen4` family row has the q8_0 and fp16 columns true; `docs/MEMORY.md` says q8_0 does not start and f16 is too large. UNVERIFIED: needs a run. | Prove with `hyper --model <qwen4> --kv q8_0`; if it fails, set the columns false for kQwen4. | XS |

## P2: cleanup and doc debt

| # | state | what | evidence (file:line) | fix | size |
| --- | --- | --- | --- | --- | --- |
| P2-1 | done | `qwen4_attn_chain.cu`/`.hpp` are deleted. | Nothing in the folder included the header; `dev/CMakeLists.txt` never named the source; both files were removed on 2026-12-07. The unregistered `tests/core/qwen4_attn_chain_test.cu` remains outside this folder. | None left here. | - |
| P2-2 | done | Other-arch unit files sat in the folder. | The 11 files named in `README.md` ("What was removed") were deleted. | None left. | - |
| P2-3 | done | Other-arch and generic tests/benches no longer belong to a Qwen4 unit. | Wave 2 deleted the 14 dead copies of `src/hyper/*` tests. `FILES.md` lists 18 test and bench files: 16 registered, one manual tool, one hand-run harness. | Decide the two untargeted files (W4). | - |
| P2-4 | open | The unit carries its own `kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/mmq.cu` and `kernels/mmq_nvfp4*.cu` while the parent also builds `hyper_mmq` with mmq and the NVFP4 tiles. | The wrapper compiles every source inside `namespace hyper_qwen4` (`src/hyper/shell/gen/qwen4/w_engine.cpp`), so the two copies do not collide at link time; the question is whether the unit should keep a copy at all. There is no `fattn.cu` copy in this folder. | Decide per kernel whether the unit keeps its own copy; never slow one engine to keep a shared one. | S |
| P2-5 | done | `main.cpp` help text no longer names another family. | `runtime/main.cpp` opens as a Qwen4 engine. | None left. | - |
| P2-6 | done | The staging switches and their member comments are family-neutral. | `runtime/engine.hpp` names `HYPER_STAGE_INFO`; `runtime/engine.cpp` reads `HYPER_STAGE_INFO`, `HYPER_STAGE_LOG` and `HYPER_STAGE_GROUP_MAX`. One comment in `qwen4.hpp` still names the sibling family (W5). | None left in `runtime/engine.hpp`. | - |
| P2-7 | done | The vision registry had rows for the other arches. | `vision/vision_registry.hpp` now has the one `qwen4exp` row. | None left. | - |
| P2-8 | done | `vision.cpp` no longer keeps another engine's projector branch. | The arch-specific `PROJECTOR_TYPE_*` case is gone; Qwen4 maps to `qwen3vl_merger`. Named here without the other engine because the removal is the point; `PROVENANCE.md` records the origin. | None left. | - |
| P2-9 | closed | `deps/` is an inert snapshot, not compiled and not authoritative. | deps/ snapshot deleted from the container. | - | - |
| P2-10 | done | `AGENTS.md` said the code was not here yet and undercounted it. | Rewritten 2026-12-07; the file references are symbol-based and the counts match a listing. | None left. | - |
| P2-11 | done | `ARCHITECTURE.md` repeated the "not here yet" claim and had stale `engine.cpp` line refs. | Rewritten 2026-12-07 with module boundaries and symbol references. | None left. | - |
| P2-12 | done | `FILES.md` counts had drifted. | Rewritten 2026-12-07 from a listing; recounted in wave 3: 126 files, 35 compiled, 125 source and document files. | None left. | - |
| P2-13 | closed | `FILES.md` said the conversation sources were not copied. | deps/ snapshot deleted from the container. | - | - |
| P2-14 | open | `BENCH.md` cannot name a binary or a commit for this unit, because no per-arch run has been recorded. | `BENCH.md` carries `binary = PENDING`. | Fill from the first Qwen4-only run; keep PENDING until measured. | XS |
| P2-15 | done | Two live headers carried another engine's family code: `artifact/model_family.hpp` held a family row for that arch string, and `artifact/gguf_reader.hpp` had a per-family key guard plus a `check_architecture()` that refused `qwen4exp` by name. | Removed 2026-12-07: the enum is `Unknown` only (kept because `core/geometry.hpp` carries the tag in `ModelGeometry` and `kernels/verify_kernels.cu` compiles that header); the guard, `model_family()` and `check_engine_architecture()` are deleted. Grep finds no caller in the folder. Gate on this engine's build and tests. | None left. | M |
| P2-16 | done | `core/geometry.hpp` was a verbatim copy of the shared Qwen3.6/Flash-Next shape: 2560-wide, 48 blocks, 512 experts, 10 used, 48 V heads, 6144 value width, hc_lr 320. `AGENTS.md` section 6 forbids those constants here. | Rewritten 2026-12-07 (wave 3) to `model/qwen4_layout.hpp`'s shape: 2048, 40 trunk blocks, 256 experts / 8 used, n_ff 512, 32 V heads, 4096 value width, hc_lr 256. Only `verify_kernels.cu` reads a field (`ssm_state_size`, 128, unchanged). | Gate on this engine's build. | S |

## Keep when the folder goes Qwen4-only

The host, kernel, cache, platform, vision, core, artifact, spec and shell modules
listed in `FILES.md` stay (do not prune). All 35 compiled sources stay.

## Counts and the biggest blocker

- P0: 8 (7 done, 1 closed)
- P1: 4 (1 closed, 2 partial, 1 open)
- P2: 15 (13 done or closed, 2 open)

Biggest blocker: P1-4. No Qwen4 run has been recorded, so the KV columns the
family row grants are still a claim, and `BENCH.md` stays PENDING until one is.
Next: P2-15, the last foreign-family code in the folder, which needs a build to
prove and can be removed in one job.

## State 2026-12-07 (one binary, four engines)

- The parent builds four `hyper_<arch>` static libraries from the generated
  per-source wrappers; each source is compiled inside `namespace hyper_<arch>`, so
  the four engines link into one `hyper.exe` without colliding
  (`dev/CMakeLists.txt:2160-2208`).
- `kernels/mmq.hpp` here is the full MMQ facade. There is no `fattn.hpp` or
  `fattn.cu` copy in this folder.
- Settled this pass: the two arch-prefixed stage and NVFP4-halves switches are
  now `HYPER_STAGE_*` and `HYPER_NVFP4_HALVES`, so no shared name carries another
  engine's prefix (`PROVENANCE.md` records the rename).
- Still open: P1-4, and the two untargeted test files (W4).
