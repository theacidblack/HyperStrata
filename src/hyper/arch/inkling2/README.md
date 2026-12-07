# Inkling 2 engine unit

This folder is a trimmed copy of the HyperStrata engine that carries one family:
Inkling 2, with the GGUF arch strings `inkling2` (root layout) and
`inkling2_loop` (24-layer loop layout). The full engine serves four families in
one binary; this copy was cut to one so the unit can be read, audited and built
on its own.

The parent build compiles this folder through the generated wrappers in
`src/hyper/shell/gen/inkling2/`, one wrapper per source in `BUILD.txt`, into the
target `hyper_inkling2` (`dev/CMakeLists.txt:2168-2208`). There is no
`CMakeLists.txt` in this folder; `BUILD.txt` is the only source list.

## Counts, from a listing on 2026-12-07, wave 2

| item | count |
| --- | ---: |
| compiled sources (`BUILD.txt`) | 24 |
| test/bench/tool copies | 12 |
| headers | 65 |
| documents | 10 |
| `BUILD.txt` | 1 |
| files on disk | 112 |
| files without `TODO.md` and `BUILD.txt` | 110 |

The 110 files outside the two local files are 2,483,016 bytes. Wave 2 deleted 19
files and changed no source content; the byte figure was re-measured after the
docs were updated.

## Layout

| path | files | what |
| --- | ---: | --- |
| `inkling2.hpp` | 1 | the public face: `class Inkling2 final : public Engine` |
| `runtime/` | 16 | `main.cpp`, `engine.cpp`, `engine.hpp`, `runtime.hpp`, CLI helpers, `dev_*` metrics, policy headers |
| `model/` | 4 | `inkling2.cpp`, `inkling2.cu`, `inkling2_kernels.hpp`, `meta_defaults.hpp` |
| `kernels/` | 26 | `kernels.cu`, `fwht.cu`, `mmq*`, `native_mmvq.cu`, `iq_kernels.cu`, `verify_kernels.cu`, `gdn_mma*`, tile helpers |
| `platform/` | 6 | `device.cu`, `gpu_lane.cpp`, `memory.cpp`, `utf8_path.hpp`, `cpu_relax.hpp` |
| `experts/` | 5 | `cpu_experts.*`, `stage_copy.hpp`, `stage_plan.hpp`, `expert_hint.hpp` |
| `cache/` | 4 | `conversations.hpp`, `spill.*`, `cache_policy.hpp` |
| `drafter/` | 3 | `draft_policy.cpp`, `suffix_drafter.cpp`, `guesses.hpp` |
| `core/` | 15 | the shared policy headers (`expert_policy.hpp`, `geometry.hpp`, `hold_quota.hpp`, `window_budget.hpp`, `gpu_tier.hpp`, ...) |
| `spec/` | 2 | `draft_policy.hpp`, `suffix_drafter.hpp` |
| `artifact/` | 3 | `gguf_reader.hpp`, `gguf_split.hpp`, `model_family.hpp` |
| `shell/` | 1 | `prelude.hpp`, included by every generated wrapper |
| `vision/` | 3 | `vision.cpp`, `vision.hpp`, `vision_registry.hpp` |
| `tests/host/` | 5 | `conversations_test.cpp`, `guesses_test.cpp`, `meta_required_test.cpp`, `stage_copy_test.cpp`, `workers_test.cpp` |
| `tests/kernels/` | 3 | `iq1_s_parity_test.cu`, `mmq_fallback_test.cu`, `quant_rows_test.cpp` |
| `tests/model/` | 1 | `ink_kv_fmt_test.cu` |
| `tests/tools/` | 3 | `expert_parity.cpp`, `draft_cpu_bench.cpp`, `gdn_mma_state_test.cpp` |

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

- the Qwen3.6, Flint and Qwen4 unit files (41 files: `qwen35.*`, `q35_*`,
  `flint.*`, `qwen4*`), 5 of them tests;
- their registry rows, vision rows and CLI wiring: `runtime/engine.cpp` now has
  one `Family` value (`kInkling2`) and one family row,
  `vision/vision_registry.hpp` holds the two Inkling 2 arch strings, and
  `runtime/main.cpp` opens as an Inkling 2 engine;
- 19 files in wave 2 (2026-12-07) that nothing in the folder reached: three
  orphan headers (`core/progress.hpp`, `kernels/bf16_bits.hpp`,
  `kernels/fused_gr.hpp`), two test-only GDN files and one unregistered draft
  test, and 13 kernel-test copies whose registered twin is the root
  `src/hyper/<name>`. `FILES.md` section 8 lists them with the evidence.

## What stays shared

- The shared engine files, copied from the old flat tree: `runtime/engine.*`,
  `runtime/main.cpp`, `kernels/kernels.cu`, `kernels/fwht.cu`, `kernels/mmq*`,
  `kernels/native_mmvq.cu`, `kernels/iq_kernels.cu`, `kernels/verify_kernels.cu`,
  `kernels/gdn_mma*`, `experts/cpu_experts*`, `cache/spill*`, `vision/*`,
  `runtime/dev_*`, the policy headers, `runtime/runtime.hpp`,
  `cache/conversations.hpp`, `experts/stage_*`, and the shared tests. There is no
  `fattn.hpp` and no `fattn.cu` here.
- Nothing is defined twice. The parent builds llama.cpp's MMQ instances and the
  ggml-cuda host adapter into `hyper_mmq` (`dev/CMakeLists.txt:2015`), and each
  engine compiles its own `kernels.cu`, `fwht.cu` and `mmq*.cu` inside its own
  namespace, so the engine's copies and the library do not collide. Whether the
  engine still needs every copy is a size question, recorded as GAP P2-1.

## How it loads and runs

`Engine::open` picks the unit from the registry row; `Engine::load` runs
`load_geometry`, then `load_layer` twice (size the arena, fill it), then
`alloc_caches`, `assign_scratch`, `load_drafter`. A token walks layers 0-17, the
12-layer core three times, then 18-23: 48 applications over 48 cache slots. KV is
per slot, q4_0 by default. The details and the line anchors are in
`ARCHITECTURE.md`; the geometry that must not break is in `AGENTS.md` section 9.

## Why it is shaped this way

One engine, one folder. The loop layout, the 48 slots, the DSpark drafter and the
`inkling2v` projector exist for this model only, so nothing here is generalised
into shared code and nothing here reaches another engine. The cost of that
isolation is duplication: `kernels/`, `experts/`, `cache/` and `platform/` hold
copies, and a change made for this model stops at this folder. The two doors out
are the `Engine` interface and the registry row (`ISOLATION.md`).

## The doc set

- `README.md` (this page): what this engine is, what it owns, how it loads and
  runs, why it is shaped this way.
- `ARCHITECTURE.md`: module boundaries, load order, slots and route, buffers and
  data flow, flags, refusal messages.
- `FILES.md`: the inventory, and the evidence for every file that was deleted.
- `ISOLATION.md`: exactly what this engine may include, and why.
- `PROVENANCE.md`: what came from where, and what was adapted or dropped.
- `AGENTS.md`: the rules and the traps; the definition of done.
- `GAP.md`: open gaps, with ids and sizes.
- `SUPPORT.md`: quant, lane and published-file coverage; PENDING where unmeasured.
- `BENCH.md`: the pin, the config and the history; numbers only from a real run.
- `TODO.md`: open work with owner tags.

A doc that names a deleted file, or a number no run produced, is a defect, the
same as a failing test.

## Pending

- `BUILD.txt` is the only source list. The parent builds the folder as
  `hyper_inkling2` from the 24 generated wrappers; nothing in the folder is
  compiled any other way.
- `hyper/hyper/kernels.hpp` and the other `hyper/...` includes resolve from the live
  `include` tree today; the self-contained pass copies them into this folder.
- `runtime/main.cpp` help names no other family (checked 2026-12-07).
- `BENCH.md` names `inkling2_loop` beside `inkling2` in the pin (2026-12-07).
- No test pins `slot_of`, `next_layer` or `visits` yet: they are engine internals
  with no law recorded in `tests/`, and a test that only repeats the code is not
  a test.
