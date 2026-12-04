# Qwen3.6 engine container

Container document. The code moves here in the 2026-12-04 modularize commit (MODULARIZE.md);
until then `qwen35.cpp` and `qwen35.hpp` sit two levels up, in `src/hyper/`.

Read [ARCHITECTURE.md](ARCHITECTURE.md) for the engine internals and
[the model page](../../../../docs/models/qwen36.md) for the model itself. The container rules
are [src/hyper/AGENTS.md](../../AGENTS.md); the repository rules are
[dev/AGENTS.md](../../../../AGENTS.md).

## 1. Scope

This container owns the Qwen3.6 engine:

- `qwen35.cpp` and `qwen35.hpp`: the `Qwen35` unit, its loader, its layer path, its routing.
- The gated delta net (GDN) path: convolution state, delta-rule state, the decay convention.
- The full-attention path: partial rotary, the quantized KV caches, the output gate.
- The nextn block and its drafter policy (`guess_vocab`, `block_mask`, `route_block`).
- The per-token scratch arena (`q35_scratch_arena.hpp`) and the GDN opt-in control
  (`gdn_mma_control.hpp`), with their tests.

It covers Qwen3.6-35B-A3B and every fine-tune of it, including Cyber-Tiel, which ships on the
`tiel36` preset. `clover_moe` is a text-only sibling that runs through the same unit; it is not
a separate arch. The three arch strings accepted for this family are `qwen35moe`, `clover_moe`
and `tiel36`.

A fine-tune is not an arch. It joins this container and gets a preset name, never a new
directory. Kernels, `fattn`, `gdn_mma`, the GGUF reader and the host stay shared primitives;
this container chooses which of them to call and with which shape.

## 2. Traits that break silently if copied from another arch

These are the facts a port from Flint, Inkling 2 or Qwen4 gets wrong without failing to build.
Each one produces plausible output, which is why it needs a test rather than a review.

1. **Partial rotary, 64 of 256 values, sections 11/11/10/0.** `load_geometry()` reads
   `rope.dimension_count` into `n_rot_` and `rope.dimension_sections` into `sections_`, then
   refuses a pair the sections leave to the spare axis. A full-width rope, or the sections of
   another arch, turns the wrong pairs. The model page carries the values.
2. **`ssm_a` sign.** This arch stores the decay rate, already `-exp(A_log)`; the engine uses it
   as stored. `clover_moe` stores `A_log` itself and the loader negates and exponentiates it.
   The convention is chosen from the arch string, and `STRATA_SSM_A_SIGN=normal|flipped`
   overrides it, because no metadata key names the convention. A copied default decays every
   GDN head at the wrong rate.
3. **Two different gates.** The GDN output gate is `z * sigmoid(z)` (SiLU, inside `gdn_step`).
   The attention output gate is plain `sigmoid(z)` (`mul_sigmoid`). Swapping them gives fluent,
   wrong text.
4. **The nextn block is layer `n_layer_`.** It is stored as block 40 of a 41-block file, after
   the 40 trunk layers, and it is a full-attention block. It shares `blocks_`, `layers_` and the
   cache indexing, so moving it, renumbering it, or assuming 40 blocks shifts every cache index.
   A Q6_K file ships without it; a walk that assumes 41 blocks must handle 40.
5. **The decode kernel takes head width 128 or 256 only.** Attention here is 256 wide, GDN is
   128 wide. Another width has no tensor-core decode kernel and must take the fallback.
6. **A q4_0 multi-row window must take `fdec_q4`.** `attn()`, `attn_block_pass()` and
   `attn_rows()` route a q4_0 cache through `fdec_q4` when the decode kernel is on. `fdec_q8`
   and `fdec_f16` read different row layouts; substituting one reads garbage or the wrong
   bytes.
7. **`guess_vocab()` is 131072**, half the tokenizer's 248320 slots. Guessing from the first
   131072 still writes Chinese answers faster than guessing from all slots, and English answers
   write no token past 77,000. Raising it to `n_vocab_` costs decode speed for no answer.
8. **Clover adds two hooks.** `block_mask()` returns the mask token and `route_block()` applies
   the `moe_block_coreset_top_p` coreset. Both are -1 / no-op for a stock Qwen file. A block
   path that runs without them, or a stock file that inherits them, changes the answer.

## 3. Performance protocol

- The engine's own clock is the only source. Use the per-request line, and
  `sum(dec_tok)/sum(dec_ms)` from the `TEL reqend` line when the build prints it.
- Same binary, same run config, same prompt, one variable per run. A number from another arch
  is never quoted for this one.
- An unmeasured number stays PENDING. Do not fill a table cell from arithmetic or from a
  comment unless the comment states it was measured.
- An instrument lands only behind an environment flag, off by default, proven free by two runs
  of the same binary.
- Before retrying a speed idea, read the dead ends on
  [the model page](../../../../docs/models/qwen36.md#dead-ends). The list is measured and
  dropped; a retry needs a new reason and a same-binary A/B.
- KV is q4_0 by default and the tested lane. q8_0 and fp16 are selectable by owner order
  2026-11-26; neither has a speed number here. No q8_0 or fp16 speed arm without a new owner
  order.
- Max context stays 131072. Never measure or ship a lower value.

## 4. Tests that pin the traits

C++ (`ctest`), all in the unit or beside it:

| test | pins |
| --- | --- |
| `poly_fdec128_test` | the 128-wide decode shape the GDN side depends on |
| `poly_guesses_test` | the 131072 guess vocabulary |
| `poly_q35_scratch_arena_test` | the arena plan: alignment, aliasing, overflow |
| `poly_gdn_mma_control_test` | the `STRATA_GDN_MMA` capture, one-shot init, fallback |
| `poly_gdn_mma_state_test` | the GDN state and snapshot contract |
| `poly_gdn_mma_policy_test` | when the GDN MMA path may be offered |
| `poly_store_rot_test` | the `--kv-rotate` store path |
| `poly_fattn_test` | the prompt-batch flash-attention path |
| `poly_kv_q8_test` | the q8_0 KV cache layout |
| `poly_route_test` | the router scores and top-k weights |
| `poly_norm_q8_test` | the fused add-rms-norm-q8_1 launch |

Python:

| test | pins |
| --- | --- |
| `tests/arch/registry_parity_test.py` | the three accepted arch strings, in all registry rows |
| `serve/test_archs.py` | the server's row for this family |
| `serve/test_q36_config.py` | the Qwen and Cyber-Tiel pad token differ |

Known gaps: no test in this tree pins the `ssm_a` sign convention or this family's rope
sections. Both are load-time behaviour, both break silently, and the first change to either
owes the test that would have caught it.

## 5. Forbidden

- Editing `flint.cpp`, `inkling2*`, `qwen4*`, their headers, defaults or tests. A fix for this
  arch never lands in another arch's files.
- Weakening the q4_0 default, or letting an unknown `--kv` value fall through to an fp16
  allocation.
- Lowering the shipped context, in a run config, a lab preset or a test.
- Adding an `if (arch == "...")` to shared code. The arch string is read here, in the loader,
  and nowhere else.
- Copying a trait from another arch because the code looks the same.

## 6. Definition of done

A change here is done when:

1. It builds clean and `ctest` passes, including the unit tests above.
2. The fast lane passes inside its 180 s budget; the full lane inside 480 s.
3. The other three arches pass their tests without an edit to those tests.
4. A speed claim has a same-binary A/B on the archived prompt and a `Perf-record:` trailer
   only when the clock clears the noise band.
5. The test that fails on revert is in the same change.
6. The model page and this container's documents are updated in the same session.

Where status lives: measured numbers, dates and PENDING items go in the Status table of
[the model page](../../../../docs/models/qwen36.md#status). Options and memory rules go in
[ENGINE.md](../../../../docs/ENGINE.md). Engine structure and the planned split go in
[ENGINE_UNITS.md](../../../../docs/ENGINE_UNITS.md). Nothing here repeats a number that those
pages own.
