# Inkling 2 engine rules

This is the rule sheet for the Inkling 2 unit in this folder. The code is here,
not in `src/hyper/`; the parent build compiles it through the generated wrappers
in `src/hyper/shell/gen/inkling2/`, and the `CMakeLists.txt` here is not added by
the parent.

Read `../AGENTS.md` first: one arch, one directory, two doors.
`ARCHITECTURE.md` beside this file holds the internals. Model facts, tensors and
byte counts live in `docs/models/inkling2.md`.

## 1. Scope

The unit owns, for the Inkling 2 family only:

- the loader, geometry, layer head and tail, output rows, route, state save and
  load (`inkling2.hpp`, `model/inkling2.cpp`);
- the kernels: residual-stream mix, loop controllers, short convolutions, clips,
  attention, the KV store and the experts' SiTU (`model/inkling2.cu`,
  `model/inkling2_kernels.hpp`);
- the DSpark drafter: `ds_open`, `ds_commit`, `ds_block`, `draft_step`, `DsLayer`;
- the loop layout: slot and pass arithmetic, `next_layer`, `visits`, graph keys;
- the KV rules: q4_0 by default, q8_0 and fp16 opt-in;
- `tests/model/ink_kv_fmt_test.cu`.

Two arch strings map here: `inkling2`, the root layout, and `inkling2_loop`, the
24-layer loop layout. `Family::kInkling2` covers both; the unit tells them apart
by `general.architecture` (`root_layout_`, `model/inkling2.cpp` 62-73).

## 2. The loop is an Inkling-only feature

- 24 physical layers make 48 applications: 24 + (3 - 1) * 12 = 48.
- 48 cache slots follow. A slot is one application of one layer: its own
  attention rows and its own convolution state.
- The geometry comes from the GGUF loop keys: `loop.start`, `loop.end`,
  `loop.count` and `loop.gate_rank`, or `loop.core_start`, `loop.core_end`,
  `num_loops` and `loop.gate_rank`. `first_u_any` accepts either pair
  (`model/inkling2.cpp` 116-125).
- The loader refuses a core wider than two blocks, a varying pass count, and a
  root `block_count` that disagrees with its layers, loop core and passes.
- No other family has this. Do not generalise it into shared code. The read
  grouping, group cap, borrow floors and staging slices are Inkling policy that
  still sits in shared `read()` (`docs/ENGINE_UNITS.md` leaks L5, L6, L11); they
  belong here.

## 3. Traits that break silently if copied from another arch

- The slot machinery: `slot_of(il, pass)` is `il` for pass 0, then
  `n_layer_ + (pass - 1) * (core_end_ - core_start_) + (il - core_start_)`
  (`inkling2.hpp` 113-115). A 24-slot copy halves the cache and corrupts later
  passes.
- The visit order: `visit_of(il, pass)` is the application number; the
  drafter's feature taps index it. `next_layer` returns `core_start_` again after
  the core's last layer until the passes are done, then resets `pass_`.
- `pass_` is `mutable`: the base engine advances the loop in a const call, and
  the graph keys derive from `pass_of`.
- KV is stored per slot, never per layer (`alloc_caches` 333-361, `save_slots`
  1119-1149, `card_row_bytes` 1172-1176).
- DSpark is a separate `dflash` file (`ds_open`), not a nextn layer. Its kernels
  read q4_0 rows in registers, so another `--kv` is refused, not turned off
  (`model/inkling2.cpp` 55-59).
- One KV row is the format's bytes plus its scales: q4_0 half-width nibbles,
  q8_0 one code a value, fp16 halves only. `tests/model/ink_kv_fmt_test.cu` pins the three
  lanes.

## 4. Performance protocol

- A speed claim needs the engine's own clock line, one binary, one prompt, one
  config.
- One variable per run. Two runs of the same binary, one flag apart, is the only
  A/B that counts.
- A number from another arch never transfers.
- Measure before and after; keep the old path until the new one wins the median.

## 5. Tests

- `poly_ink_kv_fmt_test` (`tests/model/ink_kv_fmt_test.cu`, `add_test` in the parent
  CMakeLists at 2322). Writes the same K and V into q4_0, q8_0 and fp16 caches
  and checks each lane against a host reference. Needs a card; exits 77 without
  one.
- `tests/arch/inkling2_loop_layout_test.py`: the loop layout is accepted, both
  arch strings register, and the three refusals fire.
- `tests/arch/vision_registry_test.cpp`: the `inkling2v` projector and the
  `--mmproj` refusal for other arches.
- `tests/arch/registry_parity_test.py`: the arch strings agree across engine,
  server and lab.
- `src/core/family_split_test.cpp`: Inkling 2 runs on one card; an explicit
  split is refused.
- `serve/test_inkling.py`, `serve/test_vision_arch.py`,
  `serve/test_vision_inengine.py`: the template, the call format and the
  in-engine encoder.
- `tests/speed/perf_model_test.py` carries the 40.0 t/s family target. A target,
  not a measurement.
- Gap: no test pins `slot_of`, `next_layer` or `visits`. A new test for it
  belongs in this folder.

## 6. Forbidden

- No edit to another arch's unit, kernels, defaults or tests.
- No generalising the loop into shared code.
- No context reduction: 131072 is the shipped context.
- No new KV default and no q8_0 or fp16 speed arm without an owner order.
- No editing this folder's `CMakeLists.txt` as part of a code change; it is a
  note, and `BUILD.txt` is the source list.

## 7. Definition of done

- The change is built clean and the fast lane stays inside its budget.
- The change ships a test that fails when it is reverted.
- The other three arches' files, behaviour and speed are untouched.
- Anything on the forward path is route-tested on a real file with the archived
  prompt.
- Status is written back in the same session; unmeasured stays PENDING.
## Work list

`TODO.md` beside this file is this engine's open work and is not committed. Read it
before starting, and update it when a task is accepted or finished. This folder uses
the container skeleton in `../README.md`: keep the module names.
