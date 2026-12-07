# Inkling 2: engine internals

The unit's code is in this folder: `inkling2.hpp`, `model/inkling2.cpp`,
`model/inkling2.cu`, `model/inkling2_kernels.hpp`. The host it plugs into is
`runtime/engine.cpp` and `runtime/engine.hpp`, trimmed here to the Inkling 2
family.

Rules for the unit: `AGENTS.md` beside this file. Model facts and byte counts:
`docs/models/inkling2.md`. Shared engine rules: `docs/ENGINE.md`. Split
plan and traps: `docs/ENGINE_UNITS.md`. Measured runs: the project run log.

## 1. Entry points and load order

`Engine::open` selects the unit from the registry row and `Engine::load` drives
it. The unit is `class Inkling2 final : public Engine` (`inkling2.hpp` 22).

1. `load_geometry` (`model/inkling2.cpp` 34-211): batch and layer-split refusals, the
   KV format check and the q4_0 default, the drafter-beside-non-q4_0 refusal,
   `load_shape()`, then `root_layout_` from `general.architecture == "inkling2"`.
   In the root layout `block_count` counts slots, so the physical count is the
   highest `blk.N` (62-73). Then head geometry, `n_rel`, the checks `ink_attend()`
   needs, clips, scales, window, convolution taps, SiTU betas, soft cap, and the
   loop keys with the varying-pass and two-block-core refusals.
   `slots_` is sized to `n_layer_ + (n_pass_ - 1) * (core_end_ - core_start_)`
   and each slot is stamped through `slot_of` (163-166); `swa_` comes from
   `attention.sliding_window_pattern`; `ds_open()` runs when `--draft-model`
   names a `dflash` file.
2. `load_layer(il)`, called twice by the shared loader: pass 0 sizes the arena,
   pass 1 fills it. It uploads the six attention matrices, the sink, the clips,
   the relative bias table, the convolution taps, the norms, the residual
   queries, the loop controllers for a core layer, the routed experts and
   `exp_probs_b.bias`.
3. `alloc_caches` (333-361): `ring_ = min(max_context, window_ + rows_)`,
   `keep_ = min(window_, ring_)`. Full slots take `kv_alloc` rows for the whole
   context; window slots take `seq_alloc` rings.
4. `assign_scratch` (364-426): per-token buffers, score scratch, drafter buffers.
5. `load_drafter` (480-589), once, after the model's tensors have their places.
6. `run` calls `layer_head` and `layer_tail` per application; the shared `read`
   and `step` call `route`/`route_card`, `begin_pass`, `next_layer`, `visits`,
   `carry_rows`/`carry_at`, `stage_layer`/`stage_layers`.

## 2. Slots, visits and the route

- `slot_of(il, pass)`: pass 0 is slot `il`; pass p > 0 of the core is
  `n_layer_ + (p - 1) * (core_end_ - core_start_) + (il - core_start_)`.
- `pass_of(il)`: `pass_` inside the core, 0 outside it.
- `visit_of(il, pass)`: the application number in run order. The drafter's three
  feature taps index it.
- `next_layer(il)`: after `core_end_ - 1`, if another pass remains it increments
  the mutable `pass_` and returns `core_start_`; otherwise it resets `pass_` and
  returns `il + 1`. One token runs layers 0-17, the core three times, then
  18-23: 48 applications.
- `visits()` returns 48. `head_key`/`tail_key` give each application its own
  graph key.
- `route` (1055-1077): sigmoid on the logits plus the per-expert bias, the
  `n_used` largest picked, weights from the bare gates, normalized, times
  `expert_weights_scale`. `route_card` runs the same rule on the card.
- `moe_shared` only zeroes the expert sum: this model has no shared expert.

## 3. Buffers, workspace and KV bytes

Per-token buffers, all from `assign_scratch`: `bl_[4]`, `bank_`, `bank_out_`,
`in_[3]`, `xin_[3]`, `msg_[4]`, `cat_`, `ch_`, `gain_`, `forget_`, `mixf_`,
`q_`, `kraw_`, `k_`, `vraw_`, `v_`, `rr_`, `sink_`, `gate_`, `kdyn_`, `vdyn_`,
`att_`, `aoraw_`, `fc_`, plus `ck_` and `aq_`.

- Convolution past: `(taps_ - 1) * (2 * n_kv_ * head_dim_ + 2 * n_embd_)`. At 4
  taps, 8 key heads of 128, width 2304: 19,968 floats a slot, 958,464 floats for
  48 slots, 3,833,856 bytes.
- Score scratch: `ink_attend_floats(n_head, n_kv, dim, keys)` =
  `n_head * (keys + 1 + parts * dim)`. At 24 heads, 8 key heads, 128 values and
  131072 keys: 5,243,928 floats, about 20 MiB (computed, not measured).
- KV row, one side: q4_0 512 + 64 scale bytes = 576; q8_0 1024 + 64 = 1088;
  fp16 2048 with no scales. Both sides, one token, one slot: 1152, 2176, 4096.
- At 131072 a full slot is 1152 * 131072 = 150,994,944 bytes (144 MiB). Eight
  full slots are 1,207,959,552 bytes (1.125 GiB).
- A window slot's ring is `window_ + rows_` = 2048 rows, 2,359,296 bytes.
  Forty of them are 94,371,840 bytes (90 MiB).
- Whole cache at 131072 with q4_0: 1,306,165,248 bytes (1.216 GiB).
- `card_row_bytes()` reports the full slots only: 8 * 2 * 576 = 9,216 bytes a
  token. `extra_bytes()` reports the window rings' saved rows: 47,185,920 bytes.

## 4. Kernel inventory

All kernels are in `model/inkling2.cu`, declared in `model/inkling2_kernels.hpp`. One token
is one block; sums keep a fixed order.

| label | kernels | what it does |
| --- | --- | --- |
| `ink_mix` | `mix_row`, `ink_mix_kernel`, `launch_mix_nq` | mix over the residual streams |
| `ink_cat_norm`, `ink_gate` | `ink_cat_norm_kernel`, `ink_gate_kernel` | one loop controller |
| `ink_conv`, `ink_conv2`, `ink_conv_add` | the conv, state, snapshot and add kernels | the short causal convolution |
| `ink_post` | `ink_post_kernel`, `clip_head`, `rms_head` | query and key clips, value head RMS, relative clip |
| `ink_norm3` | `ink_norm3_kernel` | three RMS norms in one launch |
| `ink_softcap` | `ink_softcap_kernel` | `cap * tanh(x / cap)` |
| `ink_store_kv_q4` | `ink_store_kv_kernel` | both sides of a q4_0 row |
| `situ_rows` | `situ_rows_kernel`, `situ_scales` | experts' SiTU |
| `ink_attend` | score, softmax, value, join | decode attention |
| split path | `ink_attn_split_kernel`, `ink_attn_merge_kernel` | `INKLING2_ATTN_SPLIT=1` only |
| `ink_attend_batch` | `ink_flash_kernel`, `ink_flash_v2_kernel`, `ink_mma`, `ink_ldsm4`, `ink_cp16`, `ink_cp8` | prompt batch on tensor cores |
| format readers | `q4_lane`, `q4_lane32`, `q4_ref`, `kv_lane`, `kv_val`, `kv_ref` | nibble reads and the debug reference |
| drafter | `ds_mix_kernel`, `ds_rope_kernel`, `ds_tags_kernel`, `ds_attend_kernel`, `ds_block_in_kernel`, `ds_markov_in_kernel`, `ds_markov_step_kernel`, `q4_val` | DSpark |

Per-kernel cost on this rig: PENDING. Only per-request rates are recorded.

## 5. Decode and prefill

Decode, one token:

- `--kv-rotate`: K, V and Q enter the cache in the Hadamard basis; the store
  fuses the rotation, and the gate is applied after the result is un-rotated.
- `layer_head`: optional residual mix, controller pass, three norms, projections
  (pairs through `lin2`/`native_mmvq_slots` when shape and format allow),
  `ink_conv2`, `ink_post`, `ink_store_kv_q4`, `ink_attend`, the gate,
  `lin(B.wo, ...)`, `ink_conv_add`, then the experts and `moe_router`.
- `layer_tail`: `ink_conv_add` for the FFN; the last layer also runs
  `ds_commit(n)` when a drafter is loaded.

Prefill, `n >= kStageRows` (32):

- `lin()` takes the MMQ path and quantizes its own input.
- Two convolutions per layer are two `ink_conv` calls; the state kernel runs
  separately.
- `ink_attend_batch` is tried first and returns false for a shape it does not
  take.
- The shared `read` groups calls when `reads_by_layer()` is true;
  `carry_rows()` returns 6, and `stage_layer` returns a slice key, not a layer
  index (`docs/ENGINE_UNITS.md` trap 11).

## 6. Flags and environment

| flag | default | effect here |
| --- | --- | --- |
| `--kv` | q4_0 | q4_0, q8_0 or fp16; q4_0 is the tested lane |
| `--kv-rotate` | off | needs 64, 128 or 256 value heads |
| `--attn-requant` | empty | q4_0, q5_0 or iq4_nl on the six attention matrices |
| `--loop-bf16` | off | the loop controllers in BF16 instead of F32 |
| `--draft-model` | empty | a `dflash` file; needs `--kv q4_0` |
| `--window` | 0 -> 1, or the drafter's block | the pass ceiling |
| `--batch` | 0 | any other value is refused |
| `--layer-split` | empty | `auto` is cleared; an explicit split is refused |

Environment switches, all off unless stated: `INKLING2_GROUP_READ` (on),
`INKLING2_STAGE_SLICES`, `INKLING2_SPLIT_READ`, `INKLING2_Q4_CHECK`,
`INKLING2_DS_TRACE`, `INKLING2_ATTN_SPLIT`, `INKLING2_STAGE_INFO`,
`INKLING2_STAGE_LOG`.

## 7. Refusal messages

From `load_geometry`, all thrown as `unsupported model: <text>` unless the text
names the model:

- `Inkling 2 runs one sequence (--batch is not supported for it yet)`
- `Inkling 2 runs on one card (--layer-split is not supported for it yet)`
- `Inkling 2's attention caches are q4_0, q8_0 or fp16: --kv q4_0, --kv q8_0 or --kv fp16`
- `Inkling 2: --draft-model reads q4_0 cache rows, so it needs --kv q4_0; it cannot run with --kv <fmt>`
- `--kv-rotate needs an attention key length of 64, 128 or 256 values (fwht_rows); this model has <n>`
- `attention heads that ink_attend() does not take`, `bad attention heads`,
  `bad head size`, `bad attention.relative_length`, `bad clipping or scaling`,
  `bad attention.sliding_window`, `shortconv.l_cache is not 2 to 8`,
  `bad attn_res.block_size`, `bad activation.situ_beta`, `bad vocab_size_unpadded`
- `a loop of a varying number of passes is not supported`, `bad loop`,
  `a loop core of more than two blocks is not supported`,
  `the root file's block_count does not agree with its layers, loop core and passes`
- `attention.sliding_window_pattern has no value for every layer`
- `--attn-requant takes q4_0, q5_0 or iq4_nl`
- `inkling2: the file has no blk.N tensors to map`
- `inkling2: loop_res_query.weight and loop_kv_res_query.weight are not F32 [embedding, 2 x the core layers]`

From the drafter: `<file>: not a DSpark drafter of this model (<what>)`,
`inkling2: no drafter`, `draft: the drafter has no block to guess`.
`ink_attend` throws `ink_attend: heads of 64 or 128 values, up to 4 on a key
head, up to 32 relative values`.

## 8. Measured numbers

Engine clock unless the row says otherwise.

| date | config | measured | source |
| --- | --- | --- | --- |
| 2026-11-24 | 2,048-token read, same binary | grouped 604.8 / 603.6 t/s prefill, 33.3 / 33.1 t/s decode; eval path 395.6 / 410.5 t/s prefill | run log |
| 2026-11-24 | 12,952-token server read | grouped 447 t/s (29 s), eval 463 t/s (28 s) | same |
| 2026-11-24 | arena lending, 12,952 tokens | 863 t/s with group 11-12 and 896 MiB borrowed; group 14 was 301 t/s | same |
| 2026-11-28 | 17,011 tokens, same binary | reserve 256 MiB: 494.7 t/s read, 36.7 t/s decode; 1536 MiB: 949.4 t/s, 36.4 t/s | run log |
| 2026-11-28 | 4,264 tokens | 495.2 against 788.1 t/s read; decode 40.0 against 40.2 | same |
| 2026-11-29 | release session, 15,840 to 71,274 prompt tokens, ctx 131072 | 15,840 fresh in 16,633 ms = 952.3 t/s; 49,074 generated in 1,357,235 ms = 36.2 t/s weighted | run log |
| 2026-11-29 | same session, memory | load 9.2 s; 1,148 of 3,072 experts in VRAM (4.9 GiB); 8.9 GiB in RAM | same |
| 2026-12-01 | Linux, WSL2, CUDA 13.0, lane 86, ctx 4096 | READY in 99.8 s; 1,100 experts (4.6 GiB); 22 prompt tokens 18.5 t/s, 50 generated 27.9 t/s | `docs/models/inkling2.md` Status |

- The prefill bar is 900-1200 t/s; 952.3 sits inside it.
- The decode bar is 40 t/s at 128k; 36.2 is short, and 40.0 was seen only at
  4,264 tokens.
- The DSpark drafter gave 63.2 percent accepted guesses, decode equal to
  no-draft, and 126 fewer resident experts; it is not shipped.
- The Linux row is a smoke run, not a speed claim.
- No per-kernel or per-launch cost is measured. PENDING.

## 9. Pointers

- `docs/models/inkling2.md`: the file, the tensors, the quant types, the
  flags, the dead ends.
- `docs/ENGINE.md`: KV formats, context, expert cache, draft blocks.
- `docs/ENGINE_UNITS.md`: the container plan, the leaks, the traps.
- The project run log holds every run behind section 8.
- `AGENTS.md` here: rules, traps, tests, definition of done.
- `FILES.md`, `ISOLATION.md`, `GAP.md` here: the inventory, the audit, the gaps.
