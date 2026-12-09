# Inkling 2 engine rules

This is the rule sheet for the Inkling 2 unit in this folder. The code is here,
not in `src/hyper/`; the parent build compiles it through the generated wrappers
in `src/hyper/shell/gen/inkling2/`, and there is no `CMakeLists.txt` here.

Read `../AGENTS.md` first: one arch, one directory, two doors.
`ARCHITECTURE.md` beside this file holds the internals. Model facts, tensors and
byte counts live in `docs/models/inkling2.md`.

## Compatibility resolver

This engine has one compatibility resolver, split by role:

- `platform/gpu_lane.cpp` with `core/gpu_lane.hpp`: the lane table `kLanes` and
  `gpu_lane(cc)`; one row a compute capability, with its `windows` flag and every
  capability bit it has.
- `core/gpu_tier.hpp`: the variant registry `kLaneRules`, one rule a lane, mapping a
  lane to the kernel tier it may run and its portable fallback.
- `platform/device.cu`: the `cudaDeviceProp` read, the driver and toolkit report, and
  the architecture refusals.

The inputs are the card's compute capability, its `cudaDeviceProp`, the toolkit and
driver, and the lane's `windows` flag. The OS split itself is compile time, `_WIN32`
against `__linux__`. Subsystems ask the resolver; they never read the card.

Every kernel, cache policy, KV format, graph path and staging path this engine adds
must have an optimized variant for each architecture that needs one and a correct
fallback for every other supported lane and for both Windows and Linux. No code here
may assume the owner's lane (sm_86) or Windows; a hardcoded architecture check outside
`platform/` and `core/gpu_*` is a defect. A region that cannot run on a lane is refused
by name through the resolver, never skipped silently.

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
- `tests/engines/inkling2/model/ink_kv_fmt_test.cu`.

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
- KV is stored per slot, never per layer (`alloc_caches` at `model/inkling2.cpp:341`,
  `save_slots` at `:1127`, `card_row_bytes` at `:1180`).
- DSpark is a separate `dflash` file (`ds_open`), not a nextn layer. Its kernels
  read q4_0 rows in registers, so another `--kv` is refused, not turned off
  (`model/inkling2.cpp` 55-59).
- One KV row is the format's bytes plus its scales: q4_0 half-width nibbles,
  q8_0 one code a value, fp16 halves only. `tests/engines/inkling2/model/ink_kv_fmt_test.cu` pins the three
  lanes.

## 4. Performance protocol

- A speed claim needs the engine's own clock line, one binary, one prompt, one
  config.
- One variable per run. Two runs of the same binary, one flag apart, is the only
  A/B that counts.
- A number from another arch never transfers.
- Measure before and after; keep the old path until the new one wins the median.

## 5. Tests

- `hyper_ink_kv_fmt_test` (`tests/engines/inkling2/model/ink_kv_fmt_test.cu`, `add_test` in the parent
  CMakeLists at 2282). Writes the same K and V into q4_0, q8_0 and fp16 caches
  and checks each lane against a host reference. Needs a card; exits 77 without
  one.
- `inkling2_quant_rows_test` (`tests/engines/inkling2/kernels/quant_rows_test.cpp`),
  `inkling2_iq1_s_parity_test` (`tests/engines/inkling2/kernels/iq1_s_parity_test.cu`) and
  `inkling2_mmq_fallback_test` (`tests/engines/inkling2/kernels/mmq_fallback_test.cu`): the parent
  registers all three from this folder's paths (`dev/CMakeLists.txt` 2289-2364).
- `inkling2_meta_test` (`tests/engines/inkling2/host/meta_required_test.cpp`,
  `dev/CMakeLists.txt:2373`): the required-metadata refusals.
- `tests/arch/inkling2_loop_layout_test.py`: the loop layout is accepted, both
  arch strings register, and the three refusals fire.
- `tests/arch/vision_registry_test.cpp`: the `inkling2v` projector and the
  `--mmproj` refusal for other arches.
- `tests/arch/registry_parity_test.py`: the arch strings agree across engine,
  server and lab.
- `tests/core/family_split_test.cpp`: Inkling 2 runs on one card; an explicit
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
- No editing a folder `CMakeLists.txt` as part of a code change; there is none in
  this folder and `BUILD.txt` is the source list.

## 7. Definition of done

- The change is built clean and the fast lane stays inside its budget.
- The change ships a test that fails when it is reverted.
- The other three arches' files, behaviour and speed are untouched.
- Anything on the forward path is route-tested on a real file with the archived
  prompt.
- Status is written back in the same session; unmeasured stays PENDING.
## 8. Ecosystem coverage (owner order 2026-12-07)

This engine is the engine for Inkling-2-Mini, https://huggingface.co/unsloth/Inkling-2-Mini-GGUF.
Users download that model's published files, not our reference quant, so the
engine must run every GGUF published for it, on every supported lane.

- Quant types are never removed and never narrowed. A type another arch keeps is
  compiled here too; NVFP4 stays on every arch.
- Before claiming coverage, list the model's published files (the Unsloth repo plus
  the third-party authors users actually pick) and mark each NATIVE, CONVERTED or
  REFUSED. A file converted at load may not fit the rig, so say so rather than
  calling it supported.
- The same survey covers the non-weight assets: chat template, tokenizer, mmproj
  (this is the arch that reads pictures), draft/MTP head, generation config. Each
  one is read correctly or refused by name. Silently ignoring one is a defect.
- A gap goes into `TODO.md` under W11, ranked by how many published files hit it.
- The GGUF is the source of truth. The tokenizer, merges, special tokens, chat
  template, generation hints, heads and projector are read from the file at load,
  once, and run natively. No per-model template in code, no required side file.
  A missing key falls back to a named default printed once, or refuses by name
  with the missing key; never another model's template.
- Memory is the user's, not the rig's. Never refuse a file because it does not fit
  this 8 GB / 32 GB machine: print the resident estimate and let the machine
  decide. A 24 GB card with 96 GB RAM running a Q8_0 or BF16 set at full size is a
  normal case, and a full-precision file must load when it fits.
- Coverage is not claimed from a dispatch table. It needs a load record per type on
  a real lane, and a parity check before the type is called working.

## 9. Model profile

The geometry a maintainer must not break:

- 24 physical layers, 12 of them run three times, 48 applications and 48 cache
  slots; `slot_of` maps layer and pass (`inkling2.hpp` 113-115,
  `docs/models/inkling2.md:42`). A 24-slot copy halves the cache.
- Hidden 2304; 24 query heads, 8 KV heads, key/value length 128
  (`docs/models/inkling2.md:45`); 128 experts, 8 routed a token
  (`docs/models/inkling2.md:23,51`).
- Attention has no rotary embedding: a learned relative bias of 16 bins over
  1024 positions plus a sink, and a 1024 sliding window with a five-true,
  one-false pattern (`docs/models/inkling2.md:46,48`).
- Activation is SiTU, not SiLU; the output is softcapped at 30.0
  (`docs/models/inkling2.md:52-54`).
- KV is per slot, never per layer (`alloc_caches`, `model/inkling2.cpp:341`). q4_0 is the
  default; q8_0 and fp16 are opt-in (this file, section 3; pinned by
  `tests/engines/inkling2/model/ink_kv_fmt_test.cu`). DSpark reads q4_0 rows in registers, so another
  `--kv` is refused (`model/inkling2.cpp` 55-59).
- Context in the file is 1,048,576; the engine ships 131072 and never lowers it
  (`docs/models/inkling2.md:270`; section 6 above).
- Vision is a separate `mmproj` file with the `inkling2v` projector,
  projection_dim 2304; a 640x640 picture makes 256 rows
  (`docs/models/inkling2.md:15,263`; `vision/vision.cpp` 132-154). This is the
  only arch that reads pictures.

## 10. Quant support

- `SUPPORT.md` beside this file is the claim of record: the native table at 41-64
  and the requantized/refused table at 79-87. A dispatch table alone is not
  support (`SUPPORT.md:7,16`).
- Any type change updates `SUPPORT.md` in the same change: add or remove the row,
  and change its verdict only with a load record and a parity check.
- Never narrow: a type another arch keeps is compiled here too. NVFP4 stays on
  every arch because the RTX 50 / lane 120 user has no other path
  (`SUPPORT.md:19-20`; `docs/os/MATRIX.md:26`).
- IQ1_S (19) sits in the native table with its parity marked PENDING: the code is
  transcribed and the parity test is registered, but no run is recorded.

## 11. Docs duty

Update these in the same session as the change, not later:

- `SUPPORT.md`: any quant, lane or published-file verdict.
- `TODO.md`: W9 quant gaps (heading at `TODO.md:151`), W10 lanes (`:315`), W11
  ecosystem (`:411`), W12 metadata (`:631`); add the task when accepted and mark
  it done when it lands.
- `BENCH.md`: every measured run, the best three and the append-only history
  (`BENCH.md:5,11,80`).
- `ARCHITECTURE.md`: internals, structure and any module move.
- `docs/models/inkling2.md`: geometry, tensor, template or byte-count facts.

A doc promise the code does not keep is a defect, the same as a failing test
(`docs/os/MATRIX.md` rule 4). Unmeasured stays PENDING; never write a number a
log does not hold.

## 12. Compatibility

- Windows x64 and Linux x64, on the twelve GPU lanes of `docs/os/MATRIX.md:12-27`.
  Lane 121 is Linux aarch64 and is REFUSED there (`docs/os/MATRIX.md:38`).
- A lane is upgraded only by a run record: build, `READY`, one served prompt
  (`docs/os/MATRIX.md:49-58`). Compile-only stays PENDING even when CI is green
  (`docs/os/MATRIX.md:45`). One run on 86 never upgrades 89
  (`docs/os/MATRIX.md:44`).
- CPU fallback is real, not silent success: an expert type with no native slot
  goes to the CPU workers (the `cpu_experts` calls at
  `runtime/engine.cpp:6516,6520`), and a non-native dense type is converted to
  BF16 inside `Engine::upload_as` (`runtime/engine.cpp:2273`). Say which lane a
  file takes.
- An unsupported card is refused by name, never crashed into: a major above every
  compiled SASS major stops at start (`dev/AGENTS.md`, Rules). Same for a wrong
  projector.
- Pictures need the `inkling2v` llama.cpp patch applied and the vision stage
  rebuilt (`tools/vision/Add-Inkling2v.ps1:3-7`); without it `vision.cpp:129-137`
  throws rather than guessing.
- No change here may make another engine's files, behaviour or lanes worse
  (`../AGENTS.md` rules 9 and 22).

## 13. Code quality and structure

- Keep the container skeleton and its fixed names: `runtime/`, `model/`,
  `kernels/`, `platform/`, plus `attention/`, `experts/`, `cache/`,
  `drafter/`, `vision/` when the model has them (`../README.md:59-81`). No
  synonyms.
- One responsibility per file. A file that gains a second one is split in the
  same change. No god file without a recorded plan; the current ones and their
  sizes are listed in `TODO.md` W5.
- No cross-engine include or link. This unit's only doors are the `Engine`
  interface and the registry row (`AGENTS.md` 6; `../AGENTS.md` 15,18).
- Comments explain why, not what. Source stays pure ASCII with CRLF
  (`dev/AGENTS.md`).
- A fix ships a test that fails on reversion (section 7). Two known holes:
  `slot_of`, `next_layer` and `visits` are unpinned (section 5).

## 14. Performance protocol, this engine's own clock

- Bar for this family: 900-1200 t/s prefill and 40 t/s decode at 128k
  (workspace `AGENTS.md` bar table; `tests/speed/perf_model_test.py` carries the
  40.0 target). A target is not a measurement.
- A speed claim is same-binary A/B, one variable per run, on `rts-v1` with the
  config in `BENCH.md:46-56` (context 131072, batch 1024, kv q4_0, seed 1234).
- The clock is `sum(dec_tok)/sum(dec_ms)` from `TEL reqend`, else the engine's
  own line (`BENCH.md:15`). Record it in `BENCH.md`; unmeasured is PENDING
  (`BENCH.md:76-78`).
- A number from another arch never transfers (section 4).
- Optimize only after the engine is wired, stripped and a baseline is recorded
  (`TODO.md:16-20`: wire W2 in progress, strip W6, optimize W8). Keep the old
  path until the new one wins the median (section 4).

## Work list

`TODO.md` beside this file is this engine's open work and is not committed. Read it
before starting, and update it when a task is accepted or finished. This folder uses
the container skeleton in `../README.md`: keep the module names.
