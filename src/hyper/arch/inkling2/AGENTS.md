# Inkling 2 container

Code moves here later by the modularization commit (RAW/plan/qwen4-2026-12-04/MODULARIZE.md). Until
then the files stay in `src/hyper/`, and these two pages are the contract for the move.

Read `../AGENTS.md` first: one arch, one directory, two doors. `ARCHITECTURE.md` beside this file
holds the internals. The model facts, the tensor table and the byte counts live in
`dev/docs/models/inkling2.md`; this page links it and never repeats it.

## 1. Scope

The container owns, for the Inkling 2 family only:

- the unit: loader, geometry, layer head and tail, output rows, route, state save and load
  (`inkling2.hpp`, `inkling2.cpp`);
- the kernels: the residual-stream mix, the loop controllers, the short convolutions, the clips,
  the attention, the cache store and the experts' SiTU (`inkling2.cu`, `inkling2_kernels.hpp`);
- the DSpark drafter: `ds_open`, `ds_commit`, `ds_block`, `draft_step` and the `DsLayer` state;
- the loop layout: the slot and pass arithmetic, `next_layer`, `visits`, the graph keys, the
  grouped read and the staging slices;
- the KV rules: q4_0 by default, q8_0 and fp16 opt-in, and the row layout each format takes;
- its own tests, named in section 5.

It covers two file arches: `inkling2`, the official root layout, and `inkling2_loop`, the 24-layer
loop layout. The engine's registry row maps both to `Family::kInkling2`; the unit tells them apart
by `general.architecture` (`root_layout_`, `inkling2.cpp` 62-73). The accepted-string law lives in
the shared registry tests, not here.

## 2. The loop is an Inkling-only feature

- 24 physical layers of weights make 48 layer applications. The 12-layer core is applied three
  times per token: 24 + (3 - 1) * 12 = 48.
- 48 cache slots follow. A slot is one application of one layer: its own attention rows and its
  own convolution state. The routed experts belong to the layer, whatever the pass.
- The geometry comes from the GGUF: `loop.start`, `loop.end`, `loop.count` and `loop.gate_rank`
  (the loop layout), or `loop.core_start`, `loop.core_end`, `num_loops` and `loop.gate_rank` (the
  root layout). `first_u_any` accepts either pair (`inkling2.cpp` 116-125).
- The loader refuses three shapes:
  - a core wider than two blocks: "a loop core of more than two blocks is not supported";
  - a varying pass count (`loop.varying` not 0): "a loop of a varying number of passes is not
    supported";
  - a root `block_count` that is neither the physical count nor the slot count: "the root file's
    block_count does not agree with its layers, loop core and passes".
- No other family has this. It must not be generalised into shared code. The read grouping, the
  group cap, the borrow floors and the staging slices are Inkling policy parked in shared `read()`
  today (`docs/ENGINE_UNITS.md` leaks L5, L6, L11); they move here, and they stay here.

## 3. Traits that break silently if copied from another arch

- The slot machinery. `slot_of(il, pass)` maps pass 0 to slot `il` and later core passes to
  `n_layer_ + (pass - 1) * (core_end_ - core_start_) + (il - core_start_)` (`inkling2.hpp`
  113-115). A 24-slot copy halves the cache and corrupts passes 1 and 2.
- The visit order. `visit_of(il, pass)` gives the application number in run order; the drafter's
  three feature taps index into it. `next_layer` returns `core_start_` again after the core's last
  layer until the passes are done, then resets `pass_`.
- `pass_` is `mutable`. The base engine advances the loop in a const call (`next_layer`), and
  `head_key`/`tail_key` derive the graph keys from `pass_of`. A plain member breaks the recorder.
- The layer index the KV is stored at. Caches are allocated and saved per slot, never per layer
  (`alloc_caches` 333-361, `save_slots` 1119-1149, `card_row_bytes` 1172-1176). A layer-indexed
  copy writes a later pass into an earlier slot.
- The drafter policy. DSpark is a separate `dflash` file (`ds_open`), not a nextn layer. Its
  kernels read q4_0 rows in registers, so another `--kv` is refused, not turned off
  (`inkling2.cpp` 55-59). It also clears `block_layer_` and defaults the window to `ds_block_`.
- The KV format handling. One row is the format's bytes plus its scales: q4_0 half-width nibbles,
  q8_0 one code a value, fp16 halves only (`quants_row`, `scales_row`, `kv_row`; `store_kv` 772-801).
  `ink_kv_fmt_test.cu` pins the three lanes against a host reference. Do not assume another
  arch's row arithmetic.
- Anything the unit's own tests pin: see section 5. A copied trait that no test pins will drift
  without a failure.

## 4. Performance protocol

- A speed claim needs the engine's own clock line, from one binary, on one prompt and one config.
- One variable per run. Two runs of the same binary, one flag apart, is the only A/B that counts.
- A number from another arch never transfers. Qwen3.6 or Flint figures are not evidence for this
  arch, and this arch's figures are not evidence for them (`../AGENTS.md` rules 8-11).
- The grouped read, the staging slices and the cache policy each move a number here. Measure
  before and after; keep the old path working until the new one wins the median.

## 5. Tests by name

- `poly_ink_kv_fmt_test` (`src/hyper/ink_kv_fmt_test.cu`, CMake 2084-2091). Writes the same K and V
  into q4_0, q8_0 and fp16 caches and checks each lane against a host reference. Needs a card and
  exits 77 without one.
- `tests/arch/inkling2_loop_layout_test.py`. The loop layout is accepted: the engine registers
  `inkling2_loop`, the server resolves it to `inkling2`, the unit picks the root layout by the
  `inkling2` name alone, reads the four loop keys, and refuses a wide core, a varying pass count
  and a disagreeing `block_count`.
- `tests/arch/vision_registry_test.cpp`. The `inkling2v` projector and the `--mmproj` refusal for
  other arches.
- `tests/arch/registry_parity_test.py`. The accepted arch strings across engine, server and lab.
- `src/core/family_split_test.cpp`. Inkling 2 runs on one card; an explicit split is refused.
- `serve/test_inkling.py`, `serve/test_vision_arch.py`, `serve/test_vision_inengine.py`. The
  template, the call format and the in-engine encoder for this family.
- `tests/speed/perf_model_test.py` carries the 40.0 t/s family target. It is a target, not a
  measurement.
- Gap: no test pins `slot_of`, `next_layer` or `visits`. The loop arithmetic is checked only by a
  live run. A new test for it belongs in this container.

## 6. Forbidden

- No edit to the other three arches: their units, kernels, defaults or tests.
- No generalising the loop into shared code, and no shared file that learns the arch outside the
  registry row.
- No context reduction. 131072 is the shipped context; never lower it, in a run or in a lab arm.
- No new KV default for this arch and no q8_0 or fp16 speed arm without an owner order.

## 7. Definition of done

- The change is built clean, `ctest` passes, and the fast lane stays inside its budget.
- The change ships a test that fails when it is reverted.
- The other three arches are untouched in files, behaviour and speed.
- Anything that touches the forward path is route-tested on a real file with the archived prompt.
- Status is written back in the same session: the measured number to `docs/memory/runs.md`, the
  model-level status to the Status section of `dev/docs/models/inkling2.md`, the internals to
  `ARCHITECTURE.md` here. Unmeasured stays PENDING.
