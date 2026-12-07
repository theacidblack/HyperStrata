# GAP: arch/inkling2 -> a working single-arch engine unit

Open gaps only. Rewritten 2026-12-07 after the wave-2 cut; closed items are named
in the closing note, not left as rows. Nothing was built or run for this list.
Evidence is a `file:line` or a named symbol, against this folder and `dev/`.

Size: S = under 30 min, M = 1-4 h, L = a day or more.

## P0: blocks a build of this folder as its own target

| id | state | gap | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P0-1 | done | No build entry named this folder. | `dev/CMakeLists.txt:2168-2208` builds `hyper_inkling2` from the 23 wrappers in `src/hyper/shell/gen/inkling2/`, and 2064 links it into `hyper`. There is no folder `CMakeLists.txt`; `BUILD.txt` is the source list. | None left. | - |
| P0-2 | done (recorded debt) | The conversation store is not compiled inside the container. | `runtime/main.cpp` includes `hyper/host/conversation_*.hpp`; the bodies are `src/hyper/host/conversation_memory.cpp` and `conversation_file.cpp`, compiled into the shell target `hyper` (`dev/CMakeLists.txt:2047-2048`) and re-exported by each wrapper. | Leave as the one shared surface; `PROVENANCE.md` records it as debt. | - |

## P1: blocks a serve, or the unit's own lane

| id | state | gap | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P1-1 | open | `--mmproj` needs the patched llama.cpp checkout. Text serve is unaffected. | `vision/vision.cpp:129-154`; the parent links `mtmd llama` under vision; the patch step is named in `dev/AGENTS.md`. | Keep `HYPER_ENABLE_VISION` off for a text unit; for vision run `tools/vision/Add-Inkling2v.ps1` then rebuild. UNVERIFIED that the pinned commit lacks the projector. | M |
| P1-2 | open | No run has been recorded for this container. | `BENCH.md` is PENDING in every row; `TODO.md` W0 "One short model run stays open". | The owner starts a server; record the engine's own read and decode lines. | S |

## P2: cleanup and doc debt

| id | state | gap | evidence | fix | size |
| --- | --- | --- | --- | --- | --- |
| P2-1 | open | The engine carries kernel TUs that also exist in `hyper_mmq`, built into this namespace. | `BUILD.txt` lists `kernels/mmq.cu`, `kernels/mmq_nvfp4.cu`, `kernels/mmq_nvfp4_halves.cu`, `kernels/kernels.cu`, `kernels/fwht.cu`; `hyper_mmq` carries llama.cpp's MMQ instances (`dev/CMakeLists.txt:2015`). No symbol collision now, because the engine's copies compile inside `hyper_inkling2`. | Measure what the copies cost, then drop the ones the engine does not need. Keep `kernels/mmq_nvfp4_halves.cu`, which is Inkling 2's own path. | S |
| P2-2 | open | `runtime/engine.hpp` carries `INKLING2_*` member comments, and `runtime/engine.cpp` reads the `INKLING2_*` env names from shared staging code. | `runtime/engine.hpp:1110-1114`; the `INKLING2_GROUP_MAX` reads in `runtime/engine.cpp`. These are this unit's own arch names, not another arch's. | Move the staging policy here when the shared `read()` is split; until then, leave them. | M |

## Closed in wave 2 (2026-12-07), with the evidence

- **Old P0-4/P0-5, ggml and tile headers**: `hyper_llamacpp` is an INTERFACE
  target carrying `${_hyper_gg}/include`, `${_hyper_gg}/src` and the `ggml-cuda`
  directory (`dev/CMakeLists.txt:2008-2010`), and the engine links it (2204). Both
  header questions are answered by the build.
- **Old P0-6, compile definitions**: the wrapper target sets
  `HYPER_DEV_ENV_CUDA=1 HYPER_Q6K_EXPERTS=1 HYPER_GDN_MMA=1 HYPER_NVFP4=1`
  (`dev/CMakeLists.txt:2188-2189`).
- **No inkling2 wrappers** (was P1-1): 23 wrappers exist and match `BUILD.txt`
  name for name.
- **Old P1-5, help text named another family**: a grep for `qwen` over
  `runtime/main.cpp` returns 0 matches.
- **Old P2-5, stale test-target line**: the KV test's `add_test` is at
  `dev/CMakeLists.txt:2282`.
- **Old P2-8, the bench guard**: the guard is `dev/tools/arch_guard.py`; it
  resolves `rts-v1` from `<workspace>/livetesting/prompts/archive/`
  (`arch_guard.py:57-58`). `BENCH.md` now names it.
- **Old P2-9, FILES and ISOLATION described an older tree**: both were rewritten
  from a listing of this folder.

## Bottom line

P0: closed. P1: 2 open - the vision patch and a first recorded run. P2: 2 open -
the duplicate kernel TUs and the staging-policy move. The first recorded run is
the one that turns every PENDING row into a fact.
