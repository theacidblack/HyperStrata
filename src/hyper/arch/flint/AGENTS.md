# Flint container

Code moves here later by the modularization commit (`RAW/plan/qwen4-2026-12-04/MODULARIZE.md`);
until that commit lands, the unit is `src/hyper/flint.cpp` and `src/hyper/flint.hpp`.

Line numbers below are the current flat-file numbers. They move with the code.

## What this container owns

Flint 40B-A2.5B, GGUF arch string `flint`, the second of the four engine units.

- The unit: `class Flint final : public Engine`, its `Block` per layer, and every override in
  `flint.hpp:16-39`.
- The loader: `load_geometry()` and `load_layer()` (`flint.cpp:33-127`), including every shape
  check and every refusal that belongs to this family.
- The attention path: `attn()`, `attn_rows()`, `store()`, `window_runs()` (`flint.cpp:296-514`),
  the sink logit, the two per-layer flags, and the window ring.
- The expert and dense paths: `dense_ffn()`, `route()`, `route_card()`, `moe_shared()`
  (`flint.cpp:516-588`). The cache and staging mechanics behind them stay shared.
- The KV rules: `alloc_caches()`, `card_row_bytes()`, `extra_bytes()`, `save_layer()`,
  `load_extra()`, `save_card_rows()`, `load_card_rows()` (`flint.cpp:129-379`).
- Its flags, constants and defaults: `opt_.kv_format`, `opt_.kv_rotate`, `opt_.max_context`, and
  the constants at `flint.cpp:19-21`.
- Its tests: today none are dedicated to this unit (see Tests). A new test for a trait below
  belongs here, beside this file.

It does not own the shared primitives (kernels, platform, GGUF reader, conversation store,
protocol), the expert cache, or the host frame. It calls them or is called by them.

## Traits that break silently if copied from another arch

Each item is read out of this unit's code, not assumed from the family name.

1. **Two separate per-layer flag lists.** `B.swa` comes from `attention.sliding_window_pattern`
   and `B.rope` from `attention.rope_pattern` (`flint.cpp:99-100`). They are read apart because
   another Flint file may pair them differently. This file's 14 full blocks are 0, 1, 5, 9, 13,
   17, 21, 25, 29, 33, 37, 41, 45, 48; the other 35 are windowed (`docs/models/flint.md:53-57`).
   A quarter-of-layers rule copied from another arch gives a different model, not a slower one.
2. **A full block takes no rope.** `n_rot = B.rope ? head_dim_ : 0` (`flint.cpp:425`, `:466`).
   Turning a position on those 14 layers moves every score.
3. **Norm then rope, fused, per head.** `head_norm_rope` reads one head's 128 values, applies the
   RMS norm against `attn_q_norm` / `attn_k_norm`, then the rotation, then the optional Hadamard
   pass when `--kv-rotate` is on (`flint.cpp:427-431`). Norm weights are per head, not per model.
4. **A learned sink logit a head.** `attn_sinks.weight` is 32 floats; it enters both attention
   calls and weighs no value (`flint.cpp:109`, `:453`, `:458`). Dropping it removes one term from
   every softmax, and the answer stays fluent.
5. **A window layer's cache is a ring, not history.** `ring_ = min(max_context, window_ + rows_)`
   and `keep_ = min(window_, ring_)` (`flint.cpp:136-137`); the last `keep_` positions are read
   as runs of ring rows through `window_runs` (`flint.cpp:298-305`). A full-context ring on those
   35 layers wastes 35 times the memory.
6. **The gate is a sigmoid, and the picks are renormalised.** `expert_gating_func` must be 2 or
   the load throws (`flint.cpp:70`). `route()` takes the sigmoid of each score, adds the per-expert
   bias only for the *pick*, then takes the weights from the bare gates and divides by their sum,
   floored at 6.103515625e-5, when `expert_weights_norm` is true; `expert_weights_scale` then
   multiplies (`flint.cpp:19`, `:75-78`, `:552-574`). A softmax router copied from another arch
   changes every routed token.
7. **The shared expert is ungated and its output is the base of the routed sum.** `moe_shared()`
   runs for every token outside the pick (`flint.cpp:582-588`; header `flint.hpp:6-7`).
8. **The clamps are this arch's.** `clamp_exp_` and `clamp_shexp_` are infinite because this arch
   puts no limit on a SwiGLU's inputs, and `half_sum_guard_` is on because block 46's down experts
   sum past a half's 65,504 (`flint.cpp:86-90`). Copying another arch's limits changes the math.
9. **The output matrix is its own tensor.** `out_norm_` then the output head, never tied to
   `token_embd` (`flint.cpp:546-548`; `docs/models/flint.md:333-334`).
10. **The tool-call format the family emits is the template's, not the engine's:**
    `<tool_call>`, `<arg_key>`, `<arg_value>`, `<|observation|>`, plus a `<think>` reasoning
    block (`docs/models/flint.md:199-200`). The engine applies no parser for it; the server
    applies the template. A test that pins this format belongs to serve, not to the C++ unit.
11. **The rope convention is this file's:** `rope.dimension_count` must equal
    `attention.key_length` (128) and `theta_scale_ = freq_base ^ (-2 / n_rot)` with base 10000
    (`flint.cpp:79-84`; `docs/models/flint.md:48`). A partial-head rope is refused, not loaded.
12. **The norm convention is RMS, epsilon is 1e-6, and keys and values have one width**
    (`flint.cpp:53`; `docs/models/flint.md:49`).
13. **There is no drafter.** `flint.hpp` overrides no `load_drafter`, `draft_step` or
    `check_draft_block`; the header declares no draft fields (`flint.hpp:14-83`). The file has 779
    tensors and none is a nextn or draft block, so the engine has no drafter for this arch
    (`docs/models/flint.md:198`, `:346`). Do not inherit a draft policy.

## Performance protocol

- The clock is the engine's own: `sum(dec_tok) / sum(dec_ms)` from `TEL reqend` when the build
  prints it, else the engine's per-request line
  (`prompt N tokens = ... generated in Z ms (T tok/s)`). No other clock is a speed claim.
- One variable per run. Same prompt, same config, same binary for both arms. A cross-binary
  comparison is not an A/B.
- The one test is `livetesting/RtsRun.py` on a lab run config from `hyper-lab/run/`, with
  `livetesting/prompts/archive/PROMPTS-2026-10-18-rts-v1.md` (12.5-14.1k fresh tokens, stdin,
  real client). `livetesting/Invoke-PerfRun.ps1` and `tools/ab_engine.py` are retired.
- Another arch's number never transfers. A shared-primitive change is measured on all four
  arches; a change inside this unit must leave the other three unchanged in behaviour and speed.
- Shipped bar for this family: 80 t/s decode at 100k is the target in
  `tests/speed/perf_model_test.py`, not a measured value. The 2026-11-27 run measured 29.6 t/s at
  114,819 tokens (`docs/models/flint.md:354-355`). Unmeasured rows stay PENDING.

## Tests that pin the traits, by name

- `tests/arch/registry_parity_test.py` - the `flint` row in the engine, serve and lab registries,
  and `vision` false in both places.
- `tests/arch/vision_registry_test.cpp` - the picture refusal names `flint`, there is no
  projector, and `--help` leaves Flint out of the picture list.
- `tests/speed/perf_model_test.py` - the 80 t/s target.
- `tests/prod/docs_contract_test.py` - the docs contract.

There is no dedicated Flint unit test (`docs/models/flint.md:343-344`). The traits in the list
above are therefore pinned by code review and by the shared tests, not by a test that fails on
revert. Adding one here is the first test job for this container.

## Forbidden

- No edit to `qwen35.*`, `inkling2.*` or `qwen4*` files, defaults or tests. A Flint fix that
  needs one of those is a design error.
- No context reduction. 131072 is the shipped working context; never lower or suggest lowering it.
- No borrowed Qwen or Inkling kernel. Duplication is preferred over sharing; a kernel that only
  Flint calls belongs in this container. Never parameterise a shared kernel to fit Flint.
- No q8_0 or fp16 *speed* arm without a new owner order. q4_0 is the default and the target;
  q8_0 and fp16 stay opt-in and compile-and-run only.
- No new `if (arch == ...)` in shared code. The registry row is the only door.
- Never edit another arch's expectations to make a Flint test pass.

## Definition of done, and where status lives

A change is done when all of these hold:

1. It builds clean (`cmake --build build-hyper --config Release --target hyper`) and
   `ctest --test-dir build-hyper -C Release --output-on-failure` passes; a serve change also passes
   `python -m pytest serve -q`.
2. It ships a test that fails when the change is reverted, placed in this container (or the shared
   suite when the invariant is cross-arch).
3. Its fast lane stays under 180 s and its full lane under 480 s, parallel; a test over the budget
   is marked, split or fixed in the same change.
4. A change that can move a number has a same-binary A/B on the archived prompt; otherwise the
   number is PENDING.
5. Docs are written back in the same session. A tag marks a speed record or its control arm only.

Status lives in `docs/models/flint.md` (Status, Tuning, Benchmarks) and hot state in
`docs/MEMORY.md`. What is not measured is written PENDING; what is not on disk does not exist.
