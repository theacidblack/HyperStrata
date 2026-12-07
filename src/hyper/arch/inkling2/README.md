# Inkling 2 engine unit

This folder is a trimmed copy of the HyperStrata engine that carries one family:
Inkling 2, with the GGUF arch strings `inkling2` (root layout) and
`inkling2_loop` (24-layer loop layout). The full engine serves four families in
one binary; this copy was cut to one so the unit can be read, audited and later
built on its own.

The parent build compiles this folder through the generated wrappers in
`src/hyper/shell/gen/inkling2/`, one wrapper per source in `BUILD.txt`. The
`CMakeLists.txt` here is a note and is not added by the parent; the wrapper route
is the build entry.

## Counts, from a listing on 2026-12-07

| item | count |
| --- | ---: |
| compiled sources | 22 |
| test/bench copies | 23 |
| headers | 29 |
| documents | 9 |
| `BUILD.txt`, `CMakeLists.txt` | 2 |
| files on disk | 85 |
| audit count without `TODO.md` and `BUILD.txt` | 83 |

The audit figure is 83 files / 2,053,673 bytes, measured before the module move.
Moving and rewiring include lines changes no source content.

## Layout

| path | what |
| --- | --- |
| `inkling2.hpp` | the public face: `class Inkling2 final : public Engine` |
| `runtime/` | `main.cpp`, `engine.cpp`, `engine.hpp`, `runtime.hpp`, CLI helpers, `dev_*` metrics, policy headers |
| `model/` | `inkling2.cpp`, `inkling2.cu`, `inkling2_kernels.hpp` |
| `kernels/` | `kernels.cu`, `fwht.cu`, `mmq*`, `native_mmvq.cu`, `fused_gr.cu`, tile helpers, `gdn_mma.hpp` |
| `platform/` | `device.cu`, `gpu_lane.cpp`, `memory.cpp` |
| `experts/` | `cpu_experts.*`, `stage_copy.hpp`, `stage_plan.hpp`, `expert_hint.hpp` |
| `cache/` | `conversations.hpp`, `spill.*`, `cache_policy.hpp` |
| `drafter/` | `draft_policy.cpp`, `suffix_drafter.cpp`, `guesses.hpp` |
| `vision/` | `vision.cpp`, `vision.hpp`, `vision_registry.hpp` |
| `tests/model/` | `ink_kv_fmt_test.cu`, `gdn_mma_control.hpp` |
| `tests/kernels/` | the 13 kernel tests |
| `tests/host/` | the 6 host and store tests |
| `tests/tools/` | `expert_parity.cpp`, `draft_cpu_bench.cpp`, `gdn_mma_state_test.cpp` |
| `BUILD.txt` | the 22 compiled sources, relative to this folder |
| `CMakeLists.txt` | a note; not added by the parent |

Documents: `AGENTS.md` (rules, traps, tests, definition of done),
`ARCHITECTURE.md` (internals), `FILES.md` (inventory), `ISOLATION.md` (include,
symbol and registry audit), `GAP.md` (what still blocks a build and a serve),
`BENCH.md` (bench notes), `PROVENANCE.md` (upstream origin), `README.md` (this
page), `TODO.md` (open work).

## What the unit owns

- the loader, geometry checks and refusals (`model/inkling2.cpp`, `inkling2.hpp`);
- the card kernels: residual mix, loop controllers, short convolutions, clips,
  attention, KV store, experts' SiTU (`model/inkling2.cu`,
  `model/inkling2_kernels.hpp`);
- the loop layout: slot and pass arithmetic, `next_layer`, `visits`, graph keys;
- the DSpark drafter: `ds_open`, `ds_commit`, `ds_block`, `draft_step`, `DsLayer`;
- the KV rules: q4_0 by default, q8_0 and fp16 opt-in;
- `tests/model/ink_kv_fmt_test.cu`.

## What was removed

- the Qwen3.6, Flint and Qwen4 unit files (46 files: `qwen35.*`, `q35_*`,
  `flint.*`, `qwen4*`, `gdn_mma*`);
- their tests and benches (8 files, such as `qwen4_gdn_test.cu` and
  `q35_scratch_arena_test.cpp`);
- their registry rows, vision rows and CLI wiring: `runtime/engine.cpp` now has
  one `Family` value (`kInkling2`) and one family row,
  `vision/vision_registry.hpp` holds the two Inkling 2 arch strings, and
  `runtime/main.cpp` opens as an Inkling 2 engine.

## What stays shared

- 62 shared engine files, copied from `src/hyper/`: `runtime/engine.*`,
  `runtime/main.cpp`, `kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/mmq*`,
  `experts/cpu_experts*`, `cache/spill*`, `vision/*`, `runtime/dev_*`, the policy
  headers, `runtime/runtime.hpp`, `cache/conversations.hpp`,
  `experts/stage_*`, and the shared tests and benches. There is no `fattn.hpp`
  and no `fattn.cu` here.
- The parent compiles the shared kernels once in this milestone:
  `kernels/kernels.cu` and `kernels/fwht.cu` in `hyper_engine`;
  `kernels/mmq.cu`, `kernels/mmq_nvfp4*.cu` in `hyper_mmq`. This folder's
  copies are listed in `BUILD.txt`, so one copy has to be dropped at wire-in time
  (GAP P2-4).

## Pending

- `BUILD.txt` is the only source list; the four folder `CMakeLists.txt` files are notes and are
  deleted in the strip wave. The parent does not add a target for this folder.
- `hyper/hyper/kernels.hpp` and the other `hyper/...` includes resolve from the live `include`
  tree today; the self-contained pass copies them into this folder.
- `runtime/main.cpp` help names no other family (checked 2026-12-07).
- `BENCH.md` names `inkling2_loop` beside `inkling2` in the pin (2026-12-07).
- No test pins `slot_of`, `next_layer` or `visits` yet: they are engine internals with no law
  recorded in `tests/`, and a test that only repeats the code is not a test.
