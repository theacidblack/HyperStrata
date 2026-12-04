# Qwen3.6 engine internals

Container document. The code moves here in the 2026-12-04 modularize commit (MODULARIZE.md);
until then `qwen35.cpp` and `qwen35.hpp` sit two levels up, in `src/hyper/`.

This page is engine internals. The model, its files, its benchmark scores and its open status
belong to [the model page](../../../../docs/models/qwen36.md). Options, memory placement and
serving belong to [ENGINE.md](../../../../docs/ENGINE.md). The planned split of the tree belongs
to [ENGINE_UNITS.md](../../../../docs/ENGINE_UNITS.md). Rules for this container are in
[AGENTS.md](AGENTS.md).

## 1. Where it sits

`Qwen35` is one class, `final`, deriving from `Engine`. Everything the host knows about this
family is the virtual set in `qwen35.hpp` and one registry row per layer (`engine.cpp`,
`serve/archs.py`, the lab arch table). No shared file names a Qwen string outside that row.

| phase | hooks implemented here |
| --- | --- |
| load | `load_geometry`, `load_layer`, `check_draft_block`, `alloc_caches`, `assign_scratch`, `save_layer` |
| layer | `layer_head`, `layer_tail`, `output_rows` |
| decode | `route`, `route_card`, `moe_shared`, `attn`, `attn_rows`, `gdn` |
| block guesses | `block_attend`, `block_rows`, `head_key`, `block_mask`, `route_block` |
| KV | `card_row_bytes`, `save_card_rows`, `load_card_rows`, `turn` |
| policy | `guess_vocab` (131072), `sees` (text only for Clover), `reads_picture_rows`, `snaps_spread`, `streams` (1), `widest` |

The unit calls shared primitives only: kernels in `src/hyper/kernels.cu`, attention in
`src/hyper/fattn.cu`, the opt-in GDN MMA in `src/kernels/cuda/gdn_mma.cu`, the projection
wrapper `lin()` and the MoE machinery in `engine.cpp`.

## 2. Entry points and load order

1. `load_geometry()`. Captures the `STRATA_GDN_MMA` request once, then reads the shape:
   attention head counts, `head_dim`, `n_rot_` from `rope.dimension_count` (full width when the
   key is absent), SSM state size, key heads, value heads, inner size, and
   `conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_` (8192 on Qwen3.6).
2. Geometry validation, then the arch split. `clover_` is true only for `clover_moe`;
   `ssm_a_flipped_` starts as `clover_` and is then overridden by `STRATA_SSM_A_SIGN`. A Clover
   file also loads `mask_` and `coreset_`; a Qwen file must carry `rope.dimension_sections`
   and every pair it uses must not belong to the spare axis.
3. `theta_scale_ = freq_base ^ (-2 / n_rot_)`, `attn_scale_ = 1 / sqrt(head_dim)`, and both
   SwiGLU clamp tables set to `INFINITY` for `n_layer_ + 1` blocks (the last is the draft block).
4. `load_layer(il)`, once per block. A block is GDN when `attn_qkv.weight` exists, otherwise it
   is full attention. GDN loads `wqkv`, `wz`, `conv`, `dt`, `a`, `alpha`, `beta`, `o_norm`, `wo`;
   attention loads `wq`, `wk`, `wv`, `q_norm`, `k_norm`, `wo`. Every block loads its MoE weights
   and the shared expert's gate. A Clover file with a mask token also loads `conv_right`,
   `bd_scale`, `bd_hist_b` and `bd_hist_c`. `load_layer` runs twice: pass 0 sizes the arena,
   pass 1 fills it (ENGINE_UNITS.md, trap 1). Do not allocate or launch on pass 0.
5. `begin_pass()` resets `blocks_` and the GDN/attention counters at the start of a pass.
6. `check_draft_block()` refuses a draft block that is a GDN block; `--no-draft` loads the
   model without it.
7. `alloc_caches()` allocates the attention caches or the recurrent state, and sizes the
   score chunk and the picture-position buffer.
8. `assign_scratch()` lays out the per-token arena, then probes the flash-attention, q4 flash
   and decode kernels once and prints one line for each.

## 3. Buffers and workspace

### Recurrent state

Each GDN block owns two regions in `state_`, one behind the other:

- `past`: 3 * `conv_dim_` floats, the convolution's last three inputs a channel.
- `s`: `v_heads_ * s_dim_ * s_dim_` floats, the delta-rule state.

`recurrent_floats()` = `n_gdn_ * (3 * conv_dim_ + v_heads_ * s_dim_ * s_dim_)`. On Qwen3.6
that is 548,864 floats (2.09 MiB) per GDN block. A snapshot copies the block's region whole.

### KV caches

Only attention blocks own K and V caches. `n_attn_` counts the draft block, so Qwen3.6 has 11.

| format | bytes a row, K and V for one layer | how |
| --- | ---: | --- |
| q4_0 | 576 | n/2 nibbles plus one fp16 scale per 32 values, twice |
| q8_0 | 1088 | n int8 codes plus one fp16 scale per 32 values, twice |
| fp16 | 2048 | n fp16 halves, twice |

n = `n_kv_ * head_dim_` = 2 * 256 = 512 values. 576 bytes a row times 11 layers is 6,336 bytes
a token. At 131072 that is 830,472,192 bytes, 792 MiB. At 262144 it is 1,660,944,384 bytes,
1.55 GiB, which is not shipped. `card_row_bytes()` returns `n_attn_` times the row.

A q4_0 row is 9/32 of an fp16 row and 9/17 of a q8_0 row. That ratio is the reason q4_0 is the
default: the cache leaves VRAM for the expert cache.

### Per-token scratch

`assign_scratch()` plans one arena with two disjoint families and takes the larger. Sizes are
float counts, aligned to 64 floats (256 bytes):

| family | members |
| --- | --- |
| recurrent | `proj_`, `qkv_`, `z_`, `alpha_`, `beta_`, `gated_` |
| attention | `qg_`, `q_`, `kraw_`, `k_`, `v_`, `att_`, and `awork_` when the call is a prompt batch |

`proj_`/`qkv_` are `n * conv_dim_`; `z_`/`gated_` are `n * d_inner_`; `alpha_`/`beta_` are
`n * v_heads_`; `qg_` is 2 * heads; `q_` and `att_` are heads; `kraw_`, `k_`, `v_` are
`n * n_kv_ * head_dim_`; heads = `n * n_head_ * head_dim_`.

Outside the arena, deliberately:

- `score_`: `chunk_ * n_head_ * max_context` floats. `kScoreFloats` is 16,777,216 floats
  (64 MiB). `chunk_ = clamp(kScoreFloats / (n_head_ * max_context), fewest, rows_)`, where
  `fewest` is 1 without a Clover mask and the guess window with one.
- `q8w_`: the K and V blocks a q8_0 or q4_0 prompt batch dequantizes, two halves of
  `work_halves_ = kQ8WorkRows * n_kv_ * head_dim_` floats with `kQ8WorkRows = 2048`. Bounded, so
  it does not grow with context.
- `axes_` / `h_axes_`: three int32 rotary positions a row, sized for a whole read when the read
  has a picture among its rows. A text-only read uploads nothing.
- `sg_`: `n` floats, the shared expert's gate.

## 4. Kernel inventory

The unit has no kernels of its own. It sequences these.

| file | function | used for |
| --- | --- | --- |
| `src/hyper/kernels.cu` | `head_norm_rope` | RMS norm of each Q/K head, then the partial rotary; optional fused rotate for `--kv-rotate` |
| | `conv4_silu` | the 4-tap causal convolution and SiLU over `conv_dim_`, with the state advanced and snapshots taken |
| | `gdn_step` | the delta-rule step per value head: decay `exp(softplus(alpha + dt) * a)`, `sigmoid(beta)` on the error, output `rms_norm(o) * o_norm * silu(z)` |
| | `mul_sigmoid` | the attention output gate, `sigmoid(z)`, with the fused un-rotate under `--kv-rotate` |
| | `store_q4` / `store_q4_at` | K or V into a q4_0 cache, at a position or at a recorded row list |
| | `store_q8` / `store_q8_at` | the q8_0 cache |
| | `store_f16` / `store_f16_at` | the fp16 cache |
| | `swiglu_clamp` | the shared expert's SwiGLU |
| | `route_rows` | router scores to top-k ids and normalized weights on the card |
| | `coreset_mask` | Clover's block coreset, applied before `route_rows` |
| | `conv4_block_silu` | the block-guess convolution, right taps, state read only |
| | `gdn_block` | the block-guess delta-rule step, state read only |
| `src/kernels/cuda/native_mmvq.cu` | `native_add_rms_norm_q8_1` | residual add, RMS norm and q8_1 quantization in one launch |
| | `native_quantize_q8_1` | the same quantization alone, for the odd-width fallback |
| `src/hyper/fattn.cu` | `fattn_fits`, `fattn_q8`, `fattn_q4`, `fattn_f16` | a prompt batch through llama.cpp's flash-attention MMA kernel |
| | `fdec_fits`, `fdec_q8`, `fdec_q4`, `fdec_f16` | a few tokens through the tensor-core decode kernel |
| `src/kernels/cuda/gdn_mma.cu` | `gdn_mma_available`, `gdn_mma_step` | the opt-in chunked GDN prefill, behind `STRATA_GDN_MMA=1` and the `STRATA_POLY_GDN_MMA` build flag |
| `src/hyper/engine.cpp` | `lin` | every projection: quantized input, MMQ for a batch, MMVQ for a token |
| | `attend`, `attend_batch` | the fallback attention when a decode or prompt kernel is off or does not fit |

Measured kernel costs on disk: only two, both in comments in `qwen35.cpp` and neither dated.

| path | measured | context |
| --- | --- | --- |
| prompt attention through `fattn` | 8,210 t/s read instead of 5,837 | 100K context, RTX PRO 6000 held to 12 GB |
| decode through `fdec_*` | 230 t/s written instead of 106 | 100K context, same card |

The decode kernel was the slower one below 4,096 positions, which is why `fdec_from_` defaults
to 4096. There is no per-kernel timing table. Do not invent one.

## 5. Decode and prefill paths

The split is `kStageRows = 32` rows. At or above it the call is a prompt batch; below it, a
decode step.

### Every layer

`layer_head` runs the input norm. A fused `native_add_rms_norm_q8_1` is used when
`n_embd_ % 32 == 0`; otherwise `axpy` + `rms_norm` + `native_quantize_q8_1`. Then the block:
`gdn()` or `attn()` (or their `_block_pass` variants). Then the FFN norm, the same way, then
`moe_router()` unless the call is batched. `layer_tail` adds the residual. `output_rows` runs
the final RMS norm.

### GDN block

1. `lin` for `wqkv` (into `proj_`), `wz` (into `z_`), `alpha`, `beta`.
2. `conv4_silu` over `proj_`, reading and advancing `past`, writing `qkv_`.
3. `gdn_step` over `qkv_`, `alpha_`, `beta_`, `dt`, `a`, reading and advancing `s`, applying
   `o_norm`, writing `gated_`. With `STRATA_GDN_MMA=1`, a prompt batch and no recording, the
   step is `gdn_mma_step` first; if it returns false the same `gdn_step` runs.
4. `lin` for `wo`.

On a decode step with a row list (`step()`), each sequence's rows run one or two at a time with
its own `past` and `s`, and the snapshot lands at the row the caller asked for.

### Attention block

1. `lin` for `wq` into `qg_` (2 * `head_dim_` a head: query then gate).
2. `head_norm_rope` on Q, reading the gate half only later.
3. `attn_store`: `lin` for `wk`, `head_norm_rope` on K, `lin` for `wv`, then the matching
   `store_q4`/`store_q8`/`store_f16` for K and V.
4. Attention itself:
   - prompt batch: `fattn_q4` for q4_0 (default, `STRATA_FATTN_Q4=0` turns it off), `fattn_q8`
     for q8_0, `fattn_f16` for fp16, each falling back to `attend_batch`.
   - decode: `fdec_q4` / `fdec_q8` / `fdec_f16` when the kernel fits and the position is at or
     past `fdec_from_`, otherwise `attend`.
   - block guesses: `attn_block_pass`, the same decode choice, all guesses in one launch.
   - a row list: `attn_rows`, per sequence, its own cache through `seq_buf`.
5. `mul_sigmoid` applies the gate from the second half of `qg_`.
6. `lin` for `wo`.

### Clover block guesses

`gdn_block_pass` uses `conv4_block_silu` and `gdn_block`, both state-read-only, and stores the
block's weights in `score_` because no attention runs at the same time. `route_card` applies
`coreset_mask` before `route_rows`; `route_block` trims the host scores to the same set.

### Routing and the shared expert

`route` is a softmax over all experts, the `n_used_` likeliest, weights normalized to one with a
floor of `6.103515625e-5` (ggml's MoE graph). A fast path handles `n_used_ <= 16` in one pass;
a non-finite score falls back to the general search, which keeps the old exact answer. The
shared expert runs `swiglu_clamp` and is multiplied by the sigmoid of its own gate.

## 6. Flags and environment

| name | default | effect here |
| --- | --- | --- |
| `--kv q4_0\|q8_0\|fp16` | q4_0 | cache layout; any other value is refused |
| `--kv-rotate` | off | keep K, V and Q in the Hadamard basis; needs head width 64, 128 or 256 |
| `--max-context N` | 8192 engine, 131072 shipped | cache rows; never ship less than 131072 |
| `--prompt-batch N` | 1024 | rows a prompt call takes; the 32-row boundary is `kStageRows` |
| `--no-draft` | off | load without the nextn block when `check_draft_block()` would refuse it |
| `--mtp on\|off` | on where the file has a block | use the model's own draft block |
| `--mtp-guesses N` | 3 | guesses a round |
| `--window N` | 8 | pass ceiling: token plus guesses |
| `--ngram*` | on, 7 guesses, match 3 | repeat lookup, independent of the block |
| `--tail-skip N` | 2 shipped | drop a below-place expert only when it would come from the CPU |
| `STRATA_SSM_A_SIGN` | unset: from the arch string | `normal` or `flipped`; any other value is refused |
| `STRATA_GDN_MMA` | unset/0: off | `1` offers the chunked GDN prefill when the build has it |
| `STRATA_FATTN` | unset: on where it fits | `0` never uses the prompt flash kernel; `1` prints the decision even when no kernel fits |
| `STRATA_FATTN_Q4` | unset: on | `0` sends a q4_0 prompt batch back to `attend_batch` |
| `STRATA_FDEC` | unset: on from 4096 positions | `0` never; `1` from the first position |
| `STRATA_POLY_GDN_MMA` | build flag | compiles the GDN MMA path; without it the probe says CUDA is required |

## 7. Refusals

One sentence each, before the model is used:

- `unsupported model: bad attention.head_count` (also: head count not divisible by KV heads,
  or above 256).
- `unsupported model: the attention's keys and values differ in length`.
- `unsupported model: bad rope.dimension_count`.
- `unsupported model: ssm.conv_kernel is not 4`.
- `unsupported model: ssm.state_size is not a multiple of 32 up to 256`.
- `unsupported model: bad ssm head counts`.
- `unsupported model: no rope.dimension_sections` and `unsupported model: empty
  rope.dimension_sections`.
- `unsupported model: the rotary embedding leaves pairs to an axis text has no position on`.
- `--kv-rotate needs an attention key length of 64, 128 or 256 values (fwht_rows); this model
  has N`.
- `--kv q8_0 needs n_kv*head_dim to be a multiple of 32 (ggml QK8_0); this model has N`.
- `--kv q4_0 needs n_kv*head_dim AND head_dim to be multiples of 32 (ggml QK4_0); this model has
  N values and head_dim M`.
- `Qwen3.6's KV cache is q4_0 by default; --kv q8_0 or --kv fp16 are the only other formats, and
  this run asked for neither`.
- `STRATA_SSM_A_SIGN is 'normal' or 'flipped', not 'X'`.
- `the block that guesses ahead is not one this engine runs; --no-draft loads the model without
  it`.
- `read_axes: a read's rotary positions overflow their buffer`.
- `save_rows: the rows are outside the context` and `load_rows: the rows are outside what was
  saved`.
- `scratch arena overflow` (from `q35_scratch_arena.hpp`).

## 8. Measured numbers

Model-level, from the Status table of
[the model page](../../../../docs/models/qwen36.md#status). The dates are the page's.

| item | value | date |
| --- | --- | ---: |
| prefill, fresh prompt | 1989 t/s | 2026-11-29 |
| prefill, canon | 2041.9 t/s | 2026-11-29 |
| decode, weighted | 128.1 t/s over 43 requests | 2026-12-04 |
| decode, median | 120.3 t/s | 2026-12-04 |
| decode, range | 62.2-151.1 t/s | 2026-12-04 |
| decode, peak | 165.8 t/s | 2026-12-04 |
| drafts accepted | 17,570 / 19,354 = 90.8% | 2026-12-04 |
| Cyber-Tiel Q4, 48k with a picture | 74-77 t/s | 2026-11-27 |

One lever on the same page has a before and after: tail skip 2, 46.4 t/s before and 61.9-65.3
t/s after at 12k. The page records no date for that pair.

Cache arithmetic, from the page's Bytes section and this unit's loader: 576 bytes a row, 6,336
bytes a token over 11 attention layers, 830,472,192 bytes (792 MiB) at 131072. These are
arithmetic, not measurements.

PENDING, and it stays PENDING until a log line says otherwise: 128k-context workloads; Q5_K_M
and Q6_K speed; q8_0 and fp16 KV quality and speed; the run config behind each number above.

## 9. Where to look next

- Model files, shapes, scores, dead ends, status: [qwen36.md](../../../../docs/models/qwen36.md).
- Options, memory placement, KV table, MTP flags: [ENGINE.md](../../../../docs/ENGINE.md).
- Current tree and the move plan: [ENGINE_UNITS.md](../../../../docs/ENGINE_UNITS.md).
- Container rules and the trap list: [AGENTS.md](AGENTS.md).
- Kernel declarations: `include/strata/hyper/kernels.hpp` and `src/hyper/fattn.hpp`.
