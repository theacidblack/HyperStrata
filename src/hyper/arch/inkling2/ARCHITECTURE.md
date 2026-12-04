# Inkling 2: engine internals

Code moves here later by the modularization commit (RAW/plan/qwen4-2026-12-04/MODULARIZE.md). Until
then every path below names a file in `src/hyper/`.

Rules for this container: `AGENTS.md` beside this file. Model facts, tensor shapes and quant types:
`dev/docs/models/inkling2.md`. Shared engine rules: `dev/docs/ENGINE.md`. The split plan:
`dev/docs/ENGINE_UNITS.md`. Measured runs: `docs/memory/runs.md` (workspace).

## 1. Entry points and load order

`Engine::open` selects the unit from the registry row and `Engine::load` drives it. The unit is
`class Inkling2 final : public Engine` (`inkling2.hpp` 22). It overrides 36 hooks
(`docs/ENGINE_UNITS.md` 108-112).

1. `load_geometry` (`inkling2.cpp` 34-211). The order matters:
   - the batch and layer-split refusals, then the KV format check and the q4_0 default line;
   - a drafter beside a non-q4_0 cache is refused here;
   - `load_shape()`; then `root_layout_` is set from `general.architecture == "inkling2"`. In the
     root layout `block_count` counts slots, so the physical count is the highest `blk.N` present
     (`n_layer_`, 62-73). The loop layout declares 24.
   - head geometry, `n_rel`, the head-size and ratio checks `ink_attend()` needs, the clip and
     scale values, the window, the convolution taps, `attn_res.block_size`, the SiTU betas, the
     soft cap, the unpadded vocabulary;
   - the loop keys, the varying-pass refusal, the geometry check, the two-block core cap, and the
     root `block_count` agreement;
   - `slots_` is sized to `n_layer_ + (n_pass_ - 1) * (core_end_ - core_start_)` and each slot is
     stamped with its layer through `slot_of` (163-166); `swa_` is read from
     `attention.sliding_window_pattern`;
   - `ds_open()` when `--draft-model` names a `dflash` file; the default window; then the five env
     switches, each read once.
2. `load_layer(il)`, called twice by the shared loader: pass 0 sizes the arena and pass 1 fills it
   (`docs/ENGINE_UNITS.md` trap 1). It uploads the six attention matrices (requantized under
   `--attn-requant`), the sink, the clips and the relative bias table, whose column count must equal
   `sliding_window` on a window layer (248-250). Then the four convolution taps, the norms for the
   window or the full layout, the residual queries (`il > 0` only), the four loop controllers for a
   core layer, the routed experts, and `exp_probs_b.bias`.
3. `alloc_caches` (333-361). `ring_ = min(max_context, window_ + rows_)`; `keep_ = min(window_,
   ring_)`. Full slots take `kv_alloc` rows for the whole context; window slots take `seq_alloc`
   rings. Each slot's convolution past is a slice of `state_`.
4. `assign_scratch` (364-426). The per-token buffers, the score scratch, and the drafter's buffers
   when it is loaded.
5. `load_drafter` (480-589), once, after the model's tensors have their places.
6. `run` calls `layer_head` and `layer_tail` per application; the shared `read` and `step` call
   `route` / `route_card`, `begin_pass`, `next_layer`, `visits`, `carry_rows`/`carry_at`,
   `stage_layer`/`stage_layers`.

## 2. Slots, visits and the route

- `slot_of(il, pass)`: pass 0 is slot `il`; pass p > 0 of the core is
  `n_layer_ + (p - 1) * (core_end_ - core_start_) + (il - core_start_)`.
- `pass_of(il)`: `pass_` inside the core, 0 outside it.
- `visit_of(il, pass)`: the application number in run order. Layers before the core keep their
  index; a core application is `core_start_ + pass * core + il - core_start_;` later layers are
  shifted by `(n_pass_ - 1) * core`. The drafter's three feature taps index this number.
- `next_layer(il)`: after `core_end_ - 1`, if another pass remains it increments the mutable
  `pass_` and returns `core_start_`; otherwise it resets `pass_` to 0 and returns `il + 1`. So one
  token runs layers 0-17, then the core 6-17 twice more, then layers 18-23: 48 applications.
- `visits()` returns 48 for this file. `head_key`/`tail_key` give each application its own graph
  key: the pass, plus for a full layer the size of the rows it reads.
- `route` (1055-1077): sigmoid on the logits, plus the per-expert bias; the `n_used` largest of
  gate plus bias are picked; the weights come from the bare gates, normalized, then times
  `expert_weights_scale`. `route_card` runs the same rule on the card through `route_rows`.
- `moe_shared` only zeroes the expert sum: this model has no shared expert.

## 3. Buffers, workspace and KV bytes

Per-token buffers (`rows_` tokens, a row each), all from `assign_scratch`: `bl_[4]` (the residual
streams), `bank_`, `bank_out_`, `in_[3]`, `xin_[3]`, `msg_[4]`, `cat_` (2 x width), `ch_`
(`rows_ * rank_`), `gain_`, `forget_`, `mixf_`, `q_`, `kraw_`, `k_`, `vraw_`, `v_`, `rr_`, `sink_`,
`gate_`, `kdyn_`, `vdyn_`, `att_`, `aoraw_`, `fc_`, plus `ck_` (10 floats) and `aq_` (three Q8_1
slots for the attention's inputs).

- Convolution past: `past_floats() = (taps_ - 1) * (2 * n_kv_ * head_dim_ + 2 * n_embd_)`. At 4
  taps, 8 key heads of 128 and width 2304 that is 19,968 floats a slot, so 48 slots are 958,464
  floats, 3,833,856 bytes.
- Score scratch: `ink_attend_floats(n_head, n_kv, dim, keys)` = `n_head * (keys + 1 + parts * dim)`
  with `parts = ceil(keys / (warps * 8))` and `warps = value_warps(...)`. At 24 heads, 8 key heads,
  128 values and 131072 keys that is 5,243,928 floats, about 20 MiB (computed from the formula,
  not measured).
- KV row, one side: q4_0 512 value bytes plus 64 scale bytes = 576; q8_0 1024 plus 64 = 1088; fp16
  2048 with no scales. Both sides, one token, one slot: 1152, 2176, 4096 bytes.
- At 131072 a full slot is 1152 x 131072 = 150,994,944 bytes (144 MiB). Eight full slots are
  1,207,959,552 bytes (1.125 GiB).
- A window slot's ring is `window_ + rows_` = 2048 rows at the shipped config, 2,359,296 bytes a
  slot. Forty of them are 94,371,840 bytes (90 MiB).
- Whole cache at 131072 with q4_0: 1,306,165,248 bytes (1.216 GiB) including the convolution past.
  The q8_0 and fp16 totals are in the model page's KV table (188-192).
- `card_row_bytes()` reports the full slots only: 8 x 2 x 576 = 9,216 bytes a token across the
  whole cache. `extra_bytes()` reports the window rings' saved rows: 40 x 2 x 1024 x 576 =
  47,185,920 bytes, the `keep_` rows a ring that a checkpoint carries.

## 4. Kernel inventory

All kernels are in `inkling2.cu` and declared in `inkling2_kernels.hpp`. One token is one block;
sums keep a fixed order so a token gives the same bits in any company.

| label | kernel functions | what it does |
| --- | --- | --- |
| `ink_mix` | `mix_row`, `ink_mix_kernel`, `launch_mix_nq` | the mix over the residual streams: RMS each state, score it against a learned query, softmax, weighted sum |
| `ink_cat_norm`, `ink_gate` | `ink_cat_norm_kernel`, `ink_gate_kernel` | a loop controller: the normed pair, then `cur - tanh(forget) * cur + tanh(gain) * msg` |
| `ink_conv`, `ink_conv2`, `ink_conv_add` | `ink_conv_kernel`, `ink_conv2_kernel`, `ink_conv_state_kernel`, `ink_conv_snaps_kernel`, `ink_conv_add_kernel` | the short causal convolution with its residual, its state and a window's snapshots; `ink_conv2` does K and V in one launch, `ink_conv_add` does one token and folds the result onto the stream |
| `ink_post` | `ink_post_kernel`, `clip_head`, `rms_head` | the query clip (and `--kv-rotate`'s rotation), the key clip, the value's head RMS, the relative values' clip, in one launch |
| `ink_norm3` | `ink_norm3_kernel` | three RMS norms in one launch, one input after the other |
| `ink_softcap` | `ink_softcap_kernel` | `cap * tanh(x / cap)` and `-inf` past the unpadded vocabulary |
| `ink_store_kv_q4` | `ink_store_kv_kernel` | both sides of a q4_0 row in one launch, written where the row lies |
| `situ_rows` | `situ_rows_kernel`, `situ_scales` | the experts' SiTU with the per-expert scales |
| `ink_attend` | `ink_score_kernel`, `ink_softmax_kernel`, `ink_value_kernel`, `ink_join_kernel` | decode attention: scores in place from the cache, softmax with the extra term of score 0, value sums, join and gate |
| split path | `ink_attn_split_kernel`, `ink_attn_merge_kernel`, `launch_attn_split`, `attn_split_takes` | `INKLING2_ATTN_SPLIT=1` only: 8 splits over the keys, then a merge |
| `ink_attend_batch` | `ink_flash_kernel`, `ink_flash_v2_kernel`, `ink_mma`, `ink_ldsm4`, `ink_cp16`, `ink_cp8` | the prompt batch on the tensor cores, FlashAttention-2's way; the three formats share one path |
| format readers | `q4_lane`, `q4_lane32`, `q4_ref`, `kv_lane`, `kv_val`, `kv_ref`, `kv_lane_q4` | the fused nibble read, the 32-bit lane read for 128-value heads, and the debug reference |
| drafter | `ds_mix_kernel`, `ds_rope_kernel`, `ds_tags_kernel`, `ds_attend_kernel`, `ds_block_in_kernel`, `ds_markov_in_kernel`, `ds_markov_step_kernel`, `q4_val` | DSpark's four-feature mix, RoPE at a position, q4_0 ring store, block attention, the Markov head |

Per-kernel cost on this rig: PENDING. No timing of an individual kernel exists in the tree; the
only recorded numbers are per-request rates (section 6).

## 5. Decode and prefill paths

Decode, one token:

- `--kv-rotate`: K, V and Q enter the cache in the orthonormal Hadamard basis after every
  transform, and the store fuses the rotation; the gate is applied after the result is un-rotated.
- `layer_head`: optional residual mix, controller pass, three norms in one launch, the projections
  (pairs go through `lin2` / `native_mmvq_slots` in one launch when the format and shape allow),
  `ink_conv2` for K and V, `ink_post`, `ink_store_kv_q4` for both sides, `ink_attend`,
  the gate, `lin(B.wo, ...)`, `ink_conv_add` for the attention output onto the stream, then the
  experts' mix and `moe_router`.
- `layer_tail`: `ink_conv_add` for the FFN output onto the stream; when a drafter is loaded the
  last layer also runs `ds_commit(n)`.

Prefill, `n >= kStageRows` (32):

- `lin()` takes the MMQ path and quantizes its own input, so the Q8_1 staging in `layer_head` is
  skipped (`n < kStageRows` guards it).
- Two convolutions per layer are two `ink_conv` calls; the state kernel runs separately, because
  only the one-row path writes state inside the convolution kernel.
- `ink_attend_batch` is tried when `n >= kStageRows`; it returns false for a shape it does not take,
  and the caller runs `ink_attend`.
- The shared `read` groups calls when `reads_by_layer()` is true (`group_read_`). `carry_rows()`
  returns 6: four residual streams plus the core's bank and its output, moved between a group's
  calls through `carry_at`. `stage_layer` returns a slice key for a core layer, not a layer index,
  and `stage_layers` also sizes the staging buffer; the two are one decision
  (`docs/ENGINE_UNITS.md` trap 11).

## 6. Flags and environment

Engine flags this arch reads, with the shipped value:

| flag | default | effect here |
| --- | --- | --- |
| `--kv` | q4_0 | q4_0, q8_0 or fp16; q4_0 is the tested lane |
| `--kv-rotate` | off | needs 64, 128 or 256 value heads; on in the measured runs |
| `--attn-requant` | empty | q4_0, q5_0 or iq4_nl on the six attention matrices |
| `--loop-bf16` | off | the loop controllers in BF16 instead of F32 |
| `--draft-model` | empty | a `dflash` file; needs `--kv q4_0` |
| `--window` | 0 -> 1 (or the drafter's block) | the pass ceiling |
| `--batch` | 0 | any other value is refused |
| `--layer-split` | empty | `auto` is cleared; an explicit split is refused |

Environment switches, all debug or A/B, all off unless stated:

| name | default | effect |
| --- | --- | --- |
| `INKLING2_GROUP_READ` | on | `0` makes `reads_by_layer()` false and the shared `read` takes each call through `eval` |
| `INKLING2_STAGE_SLICES` | off | set: one staging slice a core layer instead of one buffer |
| `INKLING2_SPLIT_READ` | off | `1` sets `prompt_batch = 1`, one token a call |
| `INKLING2_Q4_CHECK` | off | `1` compares each checked read with a scalar reference; syncs, so graphs go off |
| `INKLING2_DS_TRACE` | off | `1` prints one drafter line a stage |
| `INKLING2_ATTN_SPLIT` | off | `1` splits decode attention 8 ways; 128-value heads, q4_0, aligned only |
| `INKLING2_STAGE_INFO`, `INKLING2_STAGE_LOG` | off | read by the shared `read` for staging counters and logs |

## 7. Refusal messages

From `load_geometry` (`inkling2.cpp` 34-211), all thrown as `unsupported model: <text>` unless the
text names the model itself:

- `Inkling 2 runs one sequence (--batch is not supported for it yet)`
- `Inkling 2 runs on one card (--layer-split is not supported for it yet)`
- `Inkling 2's attention caches are q4_0, q8_0 or fp16: --kv q4_0, --kv q8_0 or --kv fp16`
- `Inkling 2: --draft-model reads q4_0 cache rows, so it needs --kv q4_0; it cannot run with --kv <fmt>`
- `--kv-rotate needs an attention key length of 64, 128 or 256 values (fwht_rows); this model has <n>`
- `attention heads that ink_attend() does not take`
- `bad attention heads`, `bad head size`, `bad attention.relative_length`, `bad clipping or scaling`,
  `bad attention.sliding_window`, `shortconv.l_cache is not 2 to 8`, `bad attn_res.block_size`,
  `bad activation.situ_beta`, `bad vocab_size_unpadded`
- `a loop of a varying number of passes is not supported`
- `bad loop`
- `a loop core of more than two blocks is not supported`
- `the root file's block_count does not agree with its layers, loop core and passes`
- `attention.sliding_window_pattern has no value for every layer`
- `--attn-requant takes q4_0, q5_0 or iq4_nl`
- `inkling2: the file has no blk.N tensors to map`
- `<blk.N.tensor> is <shape>` and `<blk.N.tensor> does not have a column a position of the window`
- `inkling2: loop_res_query.weight and loop_kv_res_query.weight are not F32 [embedding, 2 x the core layers]`

From the drafter: `<file>: not a DSpark drafter of this model (<what>)`, and `inkling2: no drafter`
or `draft: the drafter has no block to guess` from `draft_step`. `ink_attend` throws
`ink_attend: heads of 64 or 128 values, up to 4 on a key head, up to 32 relative values`.

## 8. Measured numbers

Engine clock unless the row says otherwise. Source in the last column.

| date | config | measured | source |
| --- | --- | --- | --- |
| 2026-11-24 | 2,048-token read, same binary | grouped 604.8 / 603.6 t/s prefill, 33.3 / 33.1 t/s decode; eval path 395.6 / 410.5 t/s prefill | `docs/memory/runs.md` 84-91 |
| 2026-11-24 | 12,952-token server read | grouped 447 t/s (29 s), eval 463 t/s (28 s); hit 39.8 against 7.1 percent | same |
| 2026-11-24 | arena lending, 12,952 tokens | 863 t/s with group 11-12 and 896 MiB borrowed; group 14 was 301 t/s | same |
| 2026-11-28 | 17,011 tokens, same binary | reserve 256 MiB: 494.7 t/s read, 36.7 t/s decode; 1536 MiB: 949.4 t/s, 36.4 t/s | `docs/memory/runs.md` 172-178 |
| 2026-11-28 | 4,264 tokens | 495.2 against 788.1 t/s read; decode 40.0 against 40.2; rotate 514.9 against 495.2 | same |
| 2026-11-29 | release session, 15,840 to 71,274 prompt tokens, ctx 131072 | 15,840 fresh in 16,633 ms = 952.3 t/s; 49,074 generated in 1,357,235 ms = 36.2 t/s weighted (min 30.2, median 37.6, max 45.0) | `docs/memory/runs.md` 11-28 |
| 2026-11-29 | same session, memory | load 9.2 s; 1,148 of 3,072 experts in VRAM (4.9 GiB); 8.9 GiB of experts in RAM | same |
| 2026-12-01 | Linux, WSL2 Ubuntu 24.04.5, CUDA 13.0, lane 86, ctx 4096 | READY in 99.8 s; 1,100 experts (4.6 GiB); 22 prompt tokens 1.2 s (18.5 t/s), 50 generated 3.0 s (27.9 t/s) | `dev/docs/models/inkling2.md` Status, citing `CHANGELOG.md` 5-9 |

- The prefill bar is 900-1200 t/s; 952.3 sits inside it.
- The decode bar is 40 t/s at 128k; 36.2 is short, and 40.0 was seen only at 4,264 tokens.
- The DSpark drafter gave 63.2 percent accepted guesses, decode equal to no-draft, and 126 fewer
  resident experts; it is not shipped (model page, `BENCH.md` 120).
- The Linux row is a smoke run, not a speed claim. A 131072 run on that lane would settle it.
- No per-kernel or per-launch cost is measured. That stays PENDING.

## 9. Pointers

- `dev/docs/models/inkling2.md`: the file, the tensors, the quant types, the flags, the dead ends.
- `dev/docs/ENGINE.md`: KV formats, context, expert cache, draft blocks, `--vram-reserve-mib`.
- `dev/docs/ENGINE_UNITS.md`: the container plan, the leaks (L5, L6, L11), the traps.
- `docs/memory/runs.md`: every run behind section 8.
- `AGENTS.md` here: scope, isolation rules, tests, definition of done.
