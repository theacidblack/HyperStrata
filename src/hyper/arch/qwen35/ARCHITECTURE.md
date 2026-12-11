# Qwen3.6 engine internals

This page describes the trimmed Qwen3.6 container. The model, its files, its
benchmarks and its status belong to [the model page](../../../../docs/models/qwen36.md).
Options and memory placement belong to [ENGINE.md](../../../../docs/ENGINE.md).
Container rules are in [AGENTS.md](AGENTS.md).

Paths below without a directory are in this container; the module each file lives
in is the table in [FILES.md](FILES.md). The parent builds this container as
`hyper_qwen35` from the generated wrappers, one per source in `BUILD.txt`; the
`kernels/` and `attention/` copies here are the ones compiled into that unit.

## 0. Module boundaries and data flow

| module | owns | may be called from |
| --- | --- | --- |
| `model/` | the `Qwen35` unit, geometry gates, scratch arena, GDN opt-in | `runtime/` |
| `runtime/` | the host frame, entry point, engine interface, policies | the host only (`main.cpp`) |
| `kernels/` | CUDA primitives, MMQ, IQ, GDN MMA | `model/`, `runtime/` |
| `attention/` | flash attention and the decode launchers | `model/`, the two host tests |
| `experts/` | CPU experts and the staging path | `runtime/` |
| `cache/`, `drafter/`, `vision/`, `platform/` | their named subsystem | `runtime/`, `model/` |
| `artifact/`, `core/`, `spec/`, `shell/` | headers only: GGUF, geometry and lane facts, interfaces, wrapper prelude | any module |

Data flow, one direction: the host opens the GGUF through `artifact/`, the unit
checks geometry and metadata, loads blocks into `model/`, and each layer calls
`kernels/` / `attention/` and returns rows to the host. No module reaches back
into `runtime/`; the only door out of the container is the `Engine` interface.

## 1. Where it sits

`Qwen35` is one class, `final`, deriving from `Engine`. Everything the host
knows about this family is the virtual set in `qwen35.hpp` and one registry row
per layer (`engine.cpp`, `serve/archs.py`, the lab arch table). In this copy the
family enum, table and factory hold `kQwen36` only.

| phase | hooks implemented here |
| --- | --- |
| load | `load_geometry`, `load_layer`, `check_draft_block`, `alloc_caches`, `assign_scratch`, `save_layer` |
| layer | `layer_head`, `layer_tail`, `output_rows` |
| decode | `route`, `route_card`, `moe_shared`, `attn`, `attn_rows`, `gdn` |
| block guesses | `block_attend`, `block_rows`, `head_key`, `block_mask`, `route_block` |
| KV | `card_row_bytes`, `save_card_rows`, `load_card_rows`, `turn` |
| policy | `guess_vocab` (131072), `sees` (text only for Clover), `reads_picture_rows`, `snaps_spread`, `streams` (1), `widest` |

## 2. Entry points and load order

1. `load_geometry()`. Captures the `HYPER_GDN_MMA` request once, then reads the
   shape: attention head counts, `head_dim`, `n_rot_` from `rope.dimension_count`,
   SSM state size, key heads, value heads, inner size, and
   `conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_` (8192 on Qwen3.6).
2. Geometry validation, then the arch split. `clover_` is true only for
   `clover_moe`; `ssm_a_flipped_` starts as `clover_` and is overridden by
   `HYPER_SSM_A_SIGN`. A Clover file also loads `mask_` and `coreset_`; a Qwen
   file must carry `rope.dimension_sections`.
3. `theta_scale_ = freq_base ^ (-2 / n_rot_)`, `attn_scale_ = 1 / sqrt(head_dim)`,
   and both SwiGLU clamp tables set to `INFINITY` for `n_layer_ + 1` blocks.
4. `load_layer(il)`, once per block. A block is GDN when `attn_qkv.weight`
   exists, otherwise full attention. GDN loads `wqkv`, `wz`, `conv`, `dt`, `a`,
   `alpha`, `beta`, `o_norm`, `wo`; attention loads `wq`, `wk`, `wv`, `q_norm`,
   `k_norm`, `wo`. Every block loads its MoE weights and the shared expert's
   gate. `load_layer` runs twice: pass 0 sizes the arena, pass 1 fills it. Do
   not allocate or launch on pass 0.
5. `begin_pass()` resets `blocks_` and the GDN/attention counters.
6. `check_draft_block()` refuses a draft block that is a GDN block; `--no-draft`
   loads the model without it.
7. `alloc_caches()` allocates the attention caches or the recurrent state.
8. `assign_scratch()` lays out the per-token arena, then probes the
   flash-attention, q4 flash and decode kernels once.

## 3. Buffers and workspace

### Recurrent state

Each GDN block owns two regions in `state_`:

- `past`: 3 * `conv_dim_` floats, the convolution's last three inputs a channel.
- `s`: `v_heads_ * s_dim_ * s_dim_` floats, the delta-rule state.

`recurrent_floats()` = `n_gdn_ * (3 * conv_dim_ + v_heads_ * s_dim_ * s_dim_)`.
On Qwen3.6 that is 548,864 floats (2.09 MiB) per GDN block. A snapshot copies the
block's region whole.

### KV caches

Only attention blocks own K and V caches. `n_attn_` counts the draft block, so
Qwen3.6 has 11.

| format | bytes a row, K and V for one layer | how |
| --- | ---: | --- |
| q4_0 | 576 | n/2 nibbles plus one fp16 scale per 32 values, twice |
| q8_0 | 1088 | n int8 codes plus one fp16 scale per 32 values, twice |
| fp16 | 2048 | n fp16 halves, twice |

n = `n_kv_ * head_dim_` = 2 * 256 = 512 values. 576 bytes a row times 11 layers
is 6,336 bytes a token. At 131072 that is 830,472,192 bytes, 792 MiB. A q4_0 row
is 9/32 of an fp16 row and 9/17 of a q8_0 row; that ratio is why q4_0 is the
default.

### Per-token scratch

`assign_scratch()` plans one arena with two disjoint families and takes the
larger. Sizes are float counts, aligned to 64 floats (256 bytes):

| family | members |
| --- | --- |
| recurrent | `proj_`, `qkv_`, `z_`, `alpha_`, `beta_`, `gated_` |
| attention | `qg_`, `q_`, `kraw_`, `k_`, `v_`, `att_`, and `awork_` for a prompt batch |

Outside the arena: `score_` (64 MiB plan), `q8w_` (2048-row dequant window),
`axes_`/`h_axes_` (rotary positions, picture reads only) and `sg_` (shared expert
gate).

## 4. Kernel inventory

The `Qwen35` class has no kernels of its own. It sequences the files this
engine compiles:

| file | functions | used for |
| --- | --- | --- |
| `kernels.cu` | `head_norm_rope`, `conv4_silu`, `gdn_step`, `mul_sigmoid`, `store_q4*`, `store_q8*`, `store_f16*`, `swiglu_clamp`, `route_rows`, `coreset_mask`, `conv4_block_silu`, `gdn_block` | the Qwen3.6 layer path |
| `kernels/native_mmvq.cu` | `native_add_rms_norm_q8_1`, `native_quantize_q8_1` | the fused residual add and norm |
| `attention/fattn.cu` | `fattn_*`, `fdec_*` | prompt-batch and decode attention |
| `kernels/gdn_mma.cu` | `gdn_mma_available`, `gdn_mma_step` | the opt-in chunked GDN prefill |
| `engine.cpp` | `lin`, `attend`, `attend_batch` | projections and the attention fallback |

## 5. Decode and prefill

The split is `kStageRows = 32` rows. At or above it the call is a prompt batch;
below it, a decode step.

- Every layer: input norm (fused `native_add_rms_norm_q8_1` when
  `n_embd_ % 32 == 0`), then `gdn()` or `attn()`, then the FFN norm, then
  `moe_router()` unless batched; `layer_tail` adds the residual.
- GDN block: `lin` for `wqkv`, `wz`, `alpha`, `beta`; `conv4_silu`; `gdn_step`
  (or `gdn_mma_step` first under `HYPER_GDN_MMA=1`); `lin` for `wo`.
- Attention block: `lin` for `wq` into `qg_`; `head_norm_rope`; `attn_store`
  (`wk`, norm, `wv`, the matching store); attention (`fattn_*` for a prompt
  batch, `fdec_*` for decode, `attend`/`attend_batch` as fallback); `mul_sigmoid`;
  `lin` for `wo`.
- Clover block guesses: `conv4_block_silu` and `gdn_block`, both state-read-only,
  with `coreset_mask` before `route_rows`.
- Routing: `route` is a softmax over all experts, the `n_used_` likeliest,
  weights normalized to one with a floor of `6.103515625e-5`. The shared expert
  runs `swiglu_clamp` and is multiplied by the sigmoid of its own gate.

## 6. Flags and environment

| name | default | effect here |
| --- | --- | --- |
| `--kv q4_0\|q8_0\|fp16` | q4_0 | cache layout; any other value is refused |
| `--kv-rotate` | off | keep K, V and Q in the Hadamard basis; needs head width 64, 128 or 256 |
| `--max-context N` | 8192 engine, 131072 shipped | cache rows; never ship less than 131072 |
| `--prompt-batch N` | 1024 | rows a prompt call takes |
| `--no-draft` | off | load without the nextn block |
| `--mtp on\|off` | on where the file has a block | use the model's own draft block |
| `--mtp-guesses N` | 3 | guesses a round |
| `--window N` | 8 | pass ceiling: token plus guesses |
| `--ngram*` | on, 7 guesses, match 2 | repeat lookup |
| `--tail-skip N` | 2 shipped | drop a below-place expert only when it would come from the CPU |
| `HYPER_SSM_A_SIGN` | unset: from the arch string | `normal` or `flipped`; any other value is refused |
| `HYPER_GDN_MMA` | unset/0: off | `1` offers the chunked GDN prefill when the build has it (`HYPER_GDN_MMA=1` is also the build definition) |
| `HYPER_FATTN` | unset: on where it fits | `0` never uses the prompt flash kernel |
| `HYPER_FATTN_Q4` | unset: on | `0` sends a q4_0 prompt batch back to `attend_batch` |
| `HYPER_FDEC` | unset: on from 4096 positions | `0` never; `1` from the first position |

Sampling penalties: the engine standalone defaults `penalty_last_n` to 4096 (0 = off,
-1 = the whole history; `--penalty-last-n`, `--presence-penalty`,
`--frequency-penalty`, `--repeat-penalty` set them), and the server injects
`penalty_last_n=4096` whenever any penalty is on (`serve/engine_service.py`), so the
window is the same on both paths. Keys this engine does not own (the shared server
fronts every arch: `pcie_frac`, `ckpt`, `pin`, `cvec`, ...) are skipped and named
once on stderr, never refused - refusing would break the other engines' requests.

## 7. Refusals

One sentence each, before the model is used:

- `unsupported model: bad attention.head_count` (also: head count not divisible
  by KV heads, or above 256).
- `unsupported model: the attention's keys and values differ in length`.
- `unsupported model: bad rope.dimension_count`.
- `unsupported model: ssm.conv_kernel is not 4`.
- `unsupported model: ssm.state_size is not a multiple of 32 up to 256`.
- `unsupported model: bad ssm head counts`.
- `unsupported model: no rope.dimension_sections` and
  `unsupported model: empty rope.dimension_sections`.
- `unsupported model: the rotary embedding leaves pairs to an axis text has no
  position on`.
- `--kv-rotate needs an attention key length of 64, 128 or 256 values
  (fwht_rows); this model has N`.
- `--kv q8_0 needs n_kv*head_dim to be a multiple of 32 (ggml QK8_0); this model
  has N`.
- `--kv q4_0 needs n_kv*head_dim AND head_dim to be multiples of 32 (ggml QK4_0);
  this model has N values and head_dim M`.
- `Qwen3.6's KV cache is q4_0 by default; --kv q8_0 or --kv fp16 are the only
  other formats, and this run asked for neither`.
- `HYPER_SSM_A_SIGN is 'normal' or 'flipped', not 'X'`.
- `the block that guesses ahead is not one this engine runs; --no-draft loads
  the model without it`.
- `read_axes: a read's rotary positions overflow their buffer`.
- `save_rows: the rows are outside the context` and `load_rows: the rows are
  outside what was saved`.
- `scratch arena overflow` (from `q35_scratch_arena.hpp`).

## 8. Measured numbers

No number is measured in or re-checked by this folder. The model-level status
table, its dates and its PENDING rows live on
[the model page](../../../../docs/models/qwen36.md#status). Cache sizes above are
arithmetic from the loader, not measurements.

## 9. Where to look next

- Model files, shapes, scores, dead ends, status:
  [qwen36.md](../../../../docs/models/qwen36.md).
- Options, memory placement, KV table, MTP flags:
  [ENGINE.md](../../../../docs/ENGINE.md).
- Container rules and the trap list: [AGENTS.md](AGENTS.md).
- Kernel declarations: `kernels/kernels.hpp` and `attention/fattn.hpp`.
