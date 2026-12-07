# Inkling 2 engine unit

This folder is a trimmed copy of the HyperStrata engine that carries one family:
Inkling 2, with the GGUF arch strings `inkling2` (root layout) and
`inkling2_loop` (24-layer loop layout). The full engine serves four families in
one binary; this copy was cut to one so the unit can be read, audited and later
built on its own.

The parent build compiles this folder through the generated wrappers in
`src/hyper/shell/gen/inkling2/`. The `CMakeLists.txt` here is not added by the
parent; the wrapper route is the build entry.

## Counts, from a listing on 2026-12-07

| item | count |
| --- | ---: |
| engine files, own unit | 5 |
| engine files, shared | 62 |
| of the 67 above, tests and benches (1 own, 22 shared) | 23 |
| documents | 7 |
| `CMakeLists.txt` | 1 |
| files at the folder root | 75 |
| files under `deps/` | 359 |

## Layout

| path | what |
| --- | --- |
| `inkling2.cpp`, `inkling2.hpp`, `inkling2.cu`, `inkling2_kernels.hpp` | the unit: loader, geometry, slots, route, layer head and tail, kernels |
| `ink_kv_fmt_test.cu` | the unit's KV-format test |
| root `*.cpp`, `*.hpp`, `*.cu`, `*.cuh` | the 62 shared engine files: host, registry, shared kernels, policy headers, shared tests |
| `deps/` | an inert snapshot of the shared layer, headers and sources: not compiled, not on any include path |
| `CMakeLists.txt` | one static library, `hs_inkling2_unit`; not added by the parent |
| `AGENTS.md` | rules, traps, tests, definition of done |
| `ARCHITECTURE.md` | engine internals |
| `FILES.md` | the inventory of every file this folder holds |
| `ISOLATION.md` | the include, symbol and registry audit |
| `GAP.md` | what still blocks a build and a serve |
| `BENCH.md` | the bench notes |

## What the unit owns

- the loader, geometry checks and refusals (`inkling2.cpp`, `inkling2.hpp`);
- the card kernels: residual mix, loop controllers, short convolutions, clips,
  attention, KV store, experts' SiTU (`inkling2.cu`, `inkling2_kernels.hpp`);
- the loop layout: slot and pass arithmetic, `next_layer`, `visits`, graph keys;
- the DSpark drafter: `ds_open`, `ds_commit`, `ds_block`, `draft_step`, `DsLayer`;
- the KV rules: q4_0 by default, q8_0 and fp16 opt-in;
- `ink_kv_fmt_test.cu`.

## What was removed

- the Qwen3.6, Flint and Qwen4 unit files (46 files: `qwen35.*`, `q35_*`,
  `flint.*`, `qwen4*`, `gdn_mma*`);
- their tests and benches (8 files, such as `qwen4_gdn_test.cu` and
  `q35_scratch_arena_test.cpp`);
- their registry rows, vision rows and CLI wiring: `engine.cpp` now has one
  `Family` value (`kInkling2`) and one family row, `vision_registry.hpp` holds
  the two Inkling 2 arch strings, and `main.cpp` opens as an Inkling 2 engine.

## What stays shared

- 62 shared engine files, copied from `dev/src/hyper/`: `engine.cpp`,
  `engine.hpp`, `main.cpp`, `kernels.cu`, `fwht.cu`, `mmq*`, `fattn*`,
  `cpu_experts`, `spill`, `vision*`, `dev_*`, the policy headers, `runtime.hpp`,
  `conversations.hpp`, `stage_*`, and the shared tests and benches.
- `deps/`: 359 files (163 under `deps/include/strata`, 196 under `deps/src`
  across `core`, `kernels`, `ngram`, `platform`, `prefill`, `spec`). It is an
  inert snapshot: not compiled and on no include path.
- The parent compiles the shared kernels once in this milestone: `kernels.cu`
  and `fwht.cu` in `strata_poly_engine`; `mmq.cu`, `mmq_nvfp4*.cu` and
  `fattn.cu` in `strata_poly_mmq`. This folder's `CMakeLists.txt` lists copies
  of them, so one copy has to be dropped at wire-in time (GAP P2-4).

## Pending

- The unit has no wired build: `hs_inkling2_unit` is not added by
  `dev/CMakeLists.txt`, and a standalone configure must first define the
  `strata_*` and ggml targets it links.
- `deps/src/core/conversation_memory.cpp` and `conversation_file.cpp` are not
  compiled by the unit target; a linking executable needs them from its host.
- `strata/hyper/kernels.hpp` and the other `strata/...` includes resolve from the
  live `dev/include` tree, which heads the include path. `deps/include` holds
  copies but is an inert snapshot on no include path in the milestone build.
- `main.cpp` help text still names Qwen3.6 in three lines (1917, 1975, 1994).
- `BENCH.md` still lists a stale guard and an arch string that omits
  `inkling2_loop`; it was not part of this rewrite.
- No test pins `slot_of`, `next_layer` or `visits`.
