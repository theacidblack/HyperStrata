# Flint container rules

This folder is the trimmed Flint container. Read [ARCHITECTURE.md](ARCHITECTURE.md)
for the internals, [FILES.md](FILES.md) for what each file is, and
[the model page](../../../../docs/models/flint.md) for the model itself.

Line numbers below are this folder's own files; they move with the code.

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

## What this container owns

Flint 40B-A2.5B, GGUF arch string `flint`.

- The unit: `class Flint final : public Engine`, its `Block` per layer, and
  every override in `flint.hpp`.
- The loader: `load_geometry()` and `load_layer()`, including every shape check
  and refusal that belongs to this family.
- The attention path: `attn()`, `attn_rows()`, `store()`, `window_runs()`, the
  sink logit, the two per-layer flags, and the window ring.
- The expert and dense paths: `dense_ffn()`, `route()`, `route_card()`,
  `moe_shared()`. The cache and staging mechanics behind them stay shared.
- The KV rules: `alloc_caches()`, `card_row_bytes()`, `extra_bytes()`,
  `save_layer()`, `load_extra()`, `save_card_rows()`, `load_card_rows()`.
- Its flags, constants and defaults: `opt_.kv_format`, `opt_.kv_rotate`,
  `opt_.max_context`, and the file's constants.
- Its tests: none are dedicated to the model. `tests/engines/flint/host/meta_policy_test.cpp` pins
  the four metadata rules this unit enforces (no card);
  `tests/engines/flint/kernels/iq1s_parity_test.cpp` is the hardware check (needs a card, skips 77).

It does not own the shared primitives (kernels, platform, GGUF reader,
conversation store, protocol), the expert cache, or the host frame.

## Traits that break silently if copied from another family

Each item is read out of this unit's code, not assumed from the family name.

1. **Two separate per-layer flag lists.** `B.swa` comes from
   `attention.sliding_window_pattern` and `B.rope` from `attention.rope_pattern`.
   This file's 14 full blocks are 0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45,
   48; the other 35 are windowed.
2. **A full block takes no rope.** `n_rot = B.rope ? head_dim_ : 0`. Turning a
   position on those 14 layers moves every score.
3. **Norm then rope, fused, per head.** `head_norm_rope` reads one head's 128
   values, applies the RMS norm against `attn_q_norm` / `attn_k_norm`, then the
   rotation, then the optional Hadamard pass when `--kv-rotate` is on.
4. **A learned sink logit a head.** `attn_sinks.weight` is 32 floats; it enters
   both attention calls and weighs no value.
5. **A window layer's cache is a ring, not history.**
   `ring_ = min(max_context, window_ + rows_)` and `keep_ = min(window_, ring_)`;
   the last `keep_` positions are read as runs of ring rows.
6. **The gate is a sigmoid, and the picks are renormalised.**
   `expert_gating_func` must be 2 or the load throws. `route()` adds the
   per-expert bias only for the pick, takes the weights from the bare gates,
   divides by their sum with a floor of 6.103515625e-5, then applies
   `expert_weights_scale`.
7. **The shared expert is ungated and its output is the base of the routed sum.**
8. **The clamps are this arch's.** `clamp_exp_` and `clamp_shexp_` are infinite,
   and `half_sum_guard_` is on because block 46's down experts sum past a half's
   65,504.
9. **The output matrix is its own tensor.** `out_norm_` then the output head,
   never tied to `token_embd`.
10. **The tool-call format is the template's, not the engine's.** A test that
    pins it belongs to serve.
11. **The rope convention is this file's:** `rope.dimension_count` must equal
    `attention.key_length` (128) and `theta_scale_ = freq_base ^ (-2 / n_rot)`
    with base 10000. A partial-head rope is refused.
12. **The norm convention is RMS, epsilon is 1e-6, and keys and values have one
    width.**
13. **There is no drafter.** The header overrides no draft hook and the file has
    no nextn block. Do not inherit a draft policy.

## Performance protocol

- The clock is the engine's own: `sum(dec_tok) / sum(dec_ms)` from `TEL reqend`
  when the build prints it, else the engine's per-request line. No other clock
  is a speed claim.
- One variable per run. Same prompt, same config, same binary for both arms.
- The one test is a full control-agent run on a lab run config from
  `hyper-lab/run/`, with the reference prompt.
- Another family's number never transfers. A shared-primitive change is measured
  on every affected family.
- The 80 t/s decode target at 100k is a target, not a measurement. Unmeasured
  rows stay PENDING.

## Tests

- `tests/arch/registry_parity_test.py` - the `flint` row in the engine, serve and
  lab registries, and `vision` false in both places.
- `tests/arch/vision_registry_test.cpp` - the picture refusal names `flint`.
- `tests/speed/perf_model_test.py` - the 80 t/s target.
- `tests/prod/docs_contract_test.py` - the docs contract.

There is no dedicated Flint unit test. The traits above are pinned by code review
and the shared tests, not by a test that fails on revert. Adding one here is the
first test job for this container.

## Forbidden

- Adding a file for another family here, or editing another family's folder,
  defaults or tests to make this one pass.
- No context reduction. 131072 is the shipped working context.
- No kernel borrowed from another engine. Duplication is preferred over sharing.
- No q8_0 or fp16 speed arm without a new owner order. q4_0 is the default.
- No new `if (arch == ...)` in shared code. The registry row is the only door.
- Never edit another family's expectations to make a Flint test pass.

## Definition of done

1. It builds clean and `ctest` passes; a serve change also passes
   `python -m pytest serve -q`.
2. It ships a test that fails when the change is reverted.
3. Its fast lane stays under 180 s and its full lane under 480 s, parallel.
4. A change that can move a number has a same-binary A/B; otherwise PENDING.
5. Docs are written back in the same session.

Status lives in `docs/models/flint.md` (Status, Tuning, Benchmarks). What is not
measured is written PENDING; what is not on disk does not exist.
## 8. Ecosystem coverage (owner order 2026-12-07)

This engine is the engine for Flint, https://huggingface.co/unsloth/flint-GGUF.
Users download that model's published files, not our reference quant, so the
engine must run every GGUF published for it, on every supported lane.

- Quant types are never removed and never narrowed. A type another arch keeps is
  compiled here too; NVFP4 stays on every arch.
- Before claiming coverage, list the model's published files (the Unsloth repo plus
  the third-party authors users actually pick) and mark each NATIVE, CONVERTED or
  REFUSED. A file converted at load may not fit the rig, so say so rather than
  calling it supported.
- The same survey covers the non-weight assets: chat template, tokenizer, mmproj,
  draft/MTP head, generation config. Each one is read correctly or refused by name.
  Silently ignoring one is a defect.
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

## Work list

`TODO.md` beside this file is this engine's open work and is not committed. Read it
before starting, and update it when a task is accepted or finished. This folder uses
the container skeleton in `src/hyper/README.md` (`../../README.md`): keep the
module names.

## 9. Model profile (do not break these)

- 49 blocks, 2 dense then 47 MoE; 256 experts, 6 routed, plus 2 shared (width
  512 routed, 1024 shared); 39.8B total, about 2.5B active. Facts:
  `dev/docs/models/flint.md`, the architecture and parameter tables.
- 32 query heads, 4 KV heads, head width 128; one KV row is 512 values
  (`model/flint.cpp` `load_geometry`; `dev/docs/models/flint.md`;
  `ARCHITECTURE.md` section 3).
- 35 window layers, window 513, each a ring; 14 full layers with no rope
  (`model/flint.cpp` `load_geometry` and `load_layer`;
  `dev/docs/models/flint.md`).
  The two flag lists are read apart; never reuse one for the other.
- A learned sink logit a head, entering both attention calls
  (`model/flint.cpp` `load_layer`, `attn`; `dev/docs/models/flint.md`).
- Gate must be sigmoid (`expert_gating_func == 2`, `model/flint.cpp`
  `load_geometry`); picks are renormalised then scaled.
- KV is q4_0 by default; q8_0 and fp16 are opt-in (the `kFamilies` row in
  `runtime/engine.cpp`). q4_0 costs 576 B a layer-token, 8,064 B a token
  over the 14 full layers, about 1,008 MiB at 131072
  (`ARCHITECTURE.md` section 3).
- 262144 is declared in the file; 131072 is shipped and is not lowered
  (`dev/docs/models/flint.md`; `BENCH.md` config). `Options::max_context` in
  `engine.hpp` defaults to 8192, so the lab must pass 131072; never "fix" that
  by lowering.
- The output head is its own tensor, never tied to `token_embd`; block 46's
  down experts need `half_sum_guard_` (`AGENTS.md` traits 8-9).

## 10. Quant support

- `SUPPORT.md` is the claim of record: the native table, the requantized/refused
  table, then the per-file survey. A change to a type, a dispatch row or a file
  verdict updates it in the same change. A row needs a native row, a parity
  check and a load record on a lane; a dispatch table alone is not support.
- Quant types are never removed and never narrowed. A type another engine keeps
  is compiled here too, so NVFP4 40 stays on every arch, including the lanes that
  will only ever convert it (`AGENTS.md` section 8; `SUPPORT.md` Rule).
- A tensor outside the native table is converted to BF16 at load
  (`runtime/engine.cpp` `Engine::upload_as`), not silently run. Name the tensors
  and the file when that happens. UD-IQ1_M, UD-IQ2_XXS and UD-Q2_K_XL used to
  convert their IQ1_S tensors; 19 is in the native table now, so no tensor in
  them is outside it, and their load record is still PENDING (`TODO.md` W11).
- `SUPPORT.md` and the code must agree. IQ1_S 19 is in the native table and has
  its own kernel; the parity run is PENDING until it runs on a lane
  (`TODO.md` W9, W11).

## 11. Docs duty

| file | update when |
| --- | --- |
| `SUPPORT.md` | any type, dispatch, file verdict, asset or lane claim changes |
| `TODO.md` W9 / W10 / W11 | a quant gap, lane gap or ecosystem gap is accepted, changed or closed |
| `BENCH.md` | every speed run, the best three, a seal or unseal; append only |
| `ARCHITECTURE.md` | a load, geometry, buffer or cache layout changes |
| `dev/docs/models/flint.md` | Status, Tuning or Benchmarks change |
| `docs/os/MATRIX.md` | a lane tier changes; the orchestrator edits it, with the run record |

A doc promise the code does not keep is a defect, fixed in the same change, not
a later note. A new document over 8k tokens opens with a 10-line digest; a job
done twice becomes a runbook (`docs/RUNBOOKS.md`).

## 12. Compatibility

- Windows x64 and Linux x64. aarch64 only on lanes 100/103; 121 cannot build and
  macOS is refused (`docs/os/MATRIX.md`, "The 12 lanes" and Evidence; `TODO.md`
  W10). Lanes 60/61/70 refuse the default configure and need the experimental
  flag (`TODO.md` W10).
- The twelve lanes are 60, 61, 70, 75, 80, 86, 89, 90, 100, 103, 120, 121. A
  lane is upgraded only by a run on that card: build, `READY`, one prompt, one
  answer, then the row (`docs/os/MATRIX.md` rules 1-6). Compile-verified stays
  PENDING, and one run never upgrades another lane.
- `TODO.md` W10 is the per-lane code path and tier; read it before claiming a
  lane. A tier here may never be better than W10 and MATRIX.md say.
- CPU fallback exists: `experts/cpu_experts.cpp`, the host BF16 gemv path
  (`runtime/engine.cpp` `Engine::lin_raw`) and the no-CUDA build branch
  (`runtime/engine.cpp`). It is a fallback, never a speed claim.
- An unsupported lane or asset is refused by name, never a crash: the `flint`
  row has no projector, so `--mmproj` is refused before allocation
  (`runtime/engine.cpp`, `mmproj_refusal`); aarch64 lane 121 is refused for
  missing NEON kernels (`docs/os/MATRIX.md`).
- A change here never makes another engine's lanes worse. No cross-engine
  include, link or default; a shared-primitive change is measured on all four
  families.

## 13. Code quality and structure

- Module names are fixed by `src/hyper/README.md`: `runtime/`, `model/`,
  `kernels/`, `platform/`, plus `attention/`, `experts/`, `cache/`,
  `drafter/`, `vision/` when the model has them. No synonyms.
- One responsibility a file. A file that gains a second one is split in the same
  change. `runtime/engine.cpp` (about 469 KiB) is already the frame; do not grow
  it, and let W6 strip it rather than adding to it.
- No unit includes or links another unit's header or internals; duplication is
  preferred to sharing (`src/hyper/README.md`).
- Comments explain why, in plain words; line numbers move, so cite the symbol and
  the file together.
- A fix ships a test that fails when reverted. This container has no test for the
  model itself (attention, routing, KV ring); the five tests it has pin metadata,
  the resident gate, quant rows, the MMQ tile fallback and IQ1_S parity. Adding a
  model test is still open, and W4 tracks the rest.

## 14. Performance protocol, this engine's own clock

- The bar for this family is 1000-1200 t/s prefill and 60-80 t/s decode at 128k
  (workspace `AGENTS.md`, Bars). Both are PENDING here: `BENCH.md` has no record.
- The only clock is `sum(dec_tok)/sum(dec_ms)` from `TEL reqend`, else the
  engine's per-request line (`BENCH.md`; `AGENTS.md` Performance protocol).
  Another family's number never transfers.
- Same-binary A/B, one variable per run, same prompt and config: `rts-v1` from
  `livetesting/prompts/archive/PROMPTS-2026-10-18-rts-v1.md`, context 131072,
  batch 1024, kv q4_0, max_new 256, seed 1234 (`BENCH.md`).
- Record the window in `BENCH.md` (history, best three) before calling it a win.
  A tag marks a speed record or its control arm, never an instrument commit.
- Order is the program order: wired (W2), stripped (W6), baseline recorded
  (`BENCH.md`), then optimize (W8). No optimization while a phase before it is
  open. Unmeasured stays PENDING; an instrument needs an off-by-default env flag
  proven free by two runs of the same binary.

