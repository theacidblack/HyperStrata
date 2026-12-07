# Flint container rules

This folder is the trimmed Flint container. Read [ARCHITECTURE.md](ARCHITECTURE.md)
for the internals, [FILES.md](FILES.md) for what each file is, and
[the model page](../../../../docs/models/flint.md) for the model itself.

Line numbers below are this folder's own files; they move with the code.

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
- Its tests: none are dedicated to this unit. `tests/kernels/sink_attend_test.cu` is a manual
  hardware check.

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
- No borrowed Qwen or Inkling kernel. Duplication is preferred over sharing.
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
## Work list

`TODO.md` beside this file is this engine's open work and is not committed. Read it
before starting, and update it when a task is accepted or finished. This folder uses
the container skeleton in `../README.md`: keep the module names.
