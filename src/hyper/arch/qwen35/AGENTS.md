# qwen35 container rules

This folder is the trimmed Qwen3.6 container. Read [ARCHITECTURE.md](ARCHITECTURE.md)
for the internals, [FILES.md](FILES.md) for what each file is, and
[the model page](../../../../docs/models/qwen36.md) for the model itself.

## 1. Scope

This container owns the Qwen3.6 engine:

- `qwen35.cpp` and `qwen35.hpp`: the `Qwen35` unit, its loader, its layer path,
  its routing.
- The gated delta net path: convolution state, delta-rule state, the decay
  convention.
- The full-attention path: partial rotary, the quantized KV caches, the output
  gate.
- The nextn block and its drafter policy (`guess_vocab`, `block_mask`,
  `route_block`).
- The per-token scratch arena (`q35_scratch_arena.hpp`) and the GDN opt-in
  control (`gdn_mma_control.hpp`), with their tests.

It covers Qwen3.6-35B-A3B and every fine-tune of it. Two arch strings select this
family: `qwen35moe` and `clover_moe`. Cyber-Tiel is a `qwen35moe` distill and
ships on the `tiel36` preset; a preset is not an arch string. `clover_moe` is a
text-only sibling that runs through the same unit.

A fine-tune is not an arch. It joins this container and gets a preset name,
never a new directory. Kernels, `fattn`, `gdn_mma`, the GGUF reader and the host
stay shared primitives; this container chooses which of them to call and with
which shape.

## 2. Traits that break silently if copied from another family

1. **Partial rotary, 64 of 256 values, sections 11/11/10/0.** `load_geometry()`
   reads `rope.dimension_count` into `n_rot_` and `rope.dimension_sections` into
   `sections_`, then refuses a pair the sections leave to the spare axis.
2. **`ssm_a` sign.** This arch stores the decay rate, already `-exp(A_log)`;
   `clover_moe` stores `A_log` itself and the loader negates and exponentiates
   it. `STRATA_SSM_A_SIGN=normal|flipped` overrides it, because no metadata key
   names the convention.
3. **Two different gates.** The GDN output gate is `z * sigmoid(z)` (SiLU,
   inside `gdn_step`). The attention output gate is plain `sigmoid(z)`
   (`mul_sigmoid`).
4. **The nextn block is layer `n_layer_`.** It is block 40 of a 41-block file,
   after the 40 trunk layers, and it is a full-attention block. It shares
   `blocks_`, `layers_` and the cache indexing. A Q6_K file ships without it.
5. **The decode kernel takes head width 128 or 256 only.** Attention here is 256
   wide, GDN is 128 wide. Another width must take the fallback.
6. **A q4_0 multi-row window must take `fdec_q4`.** `fdec_q8` and `fdec_f16`
   read different row layouts.
7. **`guess_vocab()` is 131072**, half the tokenizer's 248320 slots. Raising it
   to `n_vocab_` costs decode speed for no answer.
8. **Clover adds two hooks.** `block_mask()` returns the mask token and
   `route_block()` applies the `moe_block_coreset_top_p` coreset. Both are -1 /
   no-op for a stock Qwen file.

## 3. Performance protocol

- The engine's own clock is the only source: the per-request line, and
  `sum(dec_tok)/sum(dec_ms)` from `TEL reqend` when the build prints it.
- Same binary, same run config, same prompt, one variable per run. A number from
  another family is never quoted for this one.
- An unmeasured number stays PENDING.
- An instrument lands only behind an environment flag, off by default, proven
  free by two runs of the same binary.
- KV is q4_0 by default and the tested lane. q8_0 and fp16 are selectable by
  owner order 2026-11-26; neither has a speed number here.
- Max context stays 131072. Never measure or ship a lower value.

## 4. Tests that pin the traits

C++ (`ctest`), in this folder or in the shared suite:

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
| `tests/arch/registry_parity_test.py` | the two arch strings, in all registry rows |
| `serve/test_archs.py` | the server's row for this family |
| `serve/test_q36_config.py` | the Qwen and Cyber-Tiel pad token differ |

Known gaps: no test pins the `ssm_a` sign convention or this family's rope
sections. Both break silently; the first change to either owes the test.

## 5. Forbidden

- Adding a file for another family here, or editing another family's folder,
  defaults or tests to make this one pass. A fix for this arch lands in this
  folder.
- Weakening the q4_0 default, or letting an unknown `--kv` value fall through to
  an fp16 allocation.
- Lowering the shipped context, in a run config, a lab preset or a test.
- Adding an `if (arch == "...")` to shared code. The arch string is read in the
  loader and the registry row, nowhere else.
- Copying a trait from another family because the code looks the same.

## 6. Definition of done

1. It builds clean and `ctest` passes, including the tests above.
2. The fast lane passes inside its 180 s budget; the full lane inside 480 s.
3. The other families pass their tests without an edit to those tests.
4. A speed claim has a same-binary A/B on the archived prompt.
5. The test that fails on revert is in the same change.
6. The model page and this folder's documents are updated in the same session.

Measured numbers, dates and PENDING items live on
[the model page](../../../../docs/models/qwen36.md#status). Options and memory
rules live in [ENGINE.md](../../../../docs/ENGINE.md). Nothing here repeats a
number those pages own.
## Work list

`TODO.md` beside this file is this engine's open work and is not committed. Read it
before starting, and update it when a task is accepted or finished. This folder uses
the container skeleton in `../README.md`: keep the module names.
