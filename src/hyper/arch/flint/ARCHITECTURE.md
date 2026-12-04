# Flint engine internals

Code moves here later by the modularization commit (`RAW/plan/qwen4-2026-12-04/MODULARIZE.md`);
until that commit lands, the unit is `src/hyper/flint.cpp` and `src/hyper/flint.hpp`.

Line numbers are the current flat-file numbers. Every number below is either read from this unit's
code or listed on `docs/models/flint.md`; nothing is estimated.

## 1. Entry points and load order

The unit is `strata::poly::Flint` (`flint.hpp:14`). The host selects it from the GGUF arch string
`flint` through the one registry row (`engine.cpp` `Family` / `FamilyDesc` table; see
`docs/ENGINE_UNITS.md:43`, `:125-127`). No flag names the family.

The virtual set this unit overrides (`flint.hpp:16-39`):

| group | overrides |
| --- | --- |
| load / geometry | `load_geometry`, `load_layer`, `begin_pass`, `alloc_caches`, `assign_scratch` |
| per-layer work | `layer_head`, `layer_tail`, `output_rows`, `route`, `route_card`, `moe_shared` |
| KV and state | `card_row_bytes`, `save_card_rows`, `load_card_rows`, `extra_bytes`, `save_layer`, `load_extra`, `head_key` |
| policy | `recurrent_floats` (returns 0), `widest`, `streams` (returns 1), `batch_heads` (true) |

Load order:

1. `load_geometry()` (`flint.cpp:33`) calls the shared `load_shape()` first, then checks the two
   Inkling 2 flags, the head geometry, the window, both per-layer flag arrays, the gate function,
   the dense prefix, the expert-weight rules, the rope width and the base, and sets the clamps and
   the half-sum guard (`flint.cpp:86-90`).
2. `load_layer(il)` (`flint.cpp:93`) reads the two layer flags, uploads the attention weights and
   both norms and the sinks, then either the dense FFN or the routed and shared experts. It runs
   **twice** per layer: pass 0 only sizes the arena, pass 1 fills it. A hook that allocates or
   launches on pass 0 breaks the load (`docs/ENGINE_UNITS.md:400-402`; load block
   `engine.cpp:2387-2720`).
3. `alloc_caches()` (`flint.cpp:130`) validates the KV format and lays out the per-layer caches.
4. `assign_scratch()` (`flint.cpp:198`) sizes the per-token scratch and the prompt-batch
   workspace. The arena that calls both is the host `alloc` block (`engine.cpp:2721-2921`).
5. `begin_pass()` (`flint.cpp:31`) resets `blocks_` to one `Block` per layer at the start of a pass.

`layer_head` sets `Layer::fixed = true` because the attention launches read the position on the
card when they are recorded (`flint.cpp:103`). That is the CUDA-graph recording path; `at_` carries
the per-row positions when `recording_` is set (`flint.cpp:424`, `:478`).

## 2. Buffers, workspace, and the KV bytes a token

### Per-layer caches

One `Block` per layer (`flint.hpp:43-58`) holds the weight handles, the sink table, a zero-filled
router bias (`exp_probs_b.bias`, read only when the file has it), and the cache pointers. The cache
pointers hold whichever form `--kv` names: `keys`/`vals` (fp16), or `k_codes`+`k_scales` /
`v_codes`+`v_scales` (q8_0 or q4_0).

A full layer's rows live in the growth-capable KV arena (`kv_alloc`, one row at a time). A window
layer's rows live in one per-sequence block sized to the ring (`seq_alloc`), because a window
layer's rows are part of a sequence's saved state (`flint.cpp:150-192`, `:216-218`).

At this file's geometry, `n_kv_ = 4` and `head_dim_ = 128`, so one row is 512 values:

| format | codes/quants a row | scales a row | K+V a layer-token |
| --- | ---: | ---: | ---: |
| q4_0 | 256 B (two codes a byte) | 32 B (4 heads x 4 blocks x 2 B) | 576 B |
| q8_0 | 512 B (one code a value) | 32 B | 1,088 B |
| fp16 | 1,024 B (512 x 2 B) | 0 | 2,048 B |

`alloc_caches` prints the q4_0 and q8_0 figures itself (`flint.cpp:147-149`); the row formula is
`2 * (code_row + scale_row)` with `code_row = row/2` for q4_0, `row` for q8_0, and
`scale_row = n_kv * (head_dim/32) * 2` (`flint.cpp:145-149`). q4_0 = 576 matches
`docs/ENGINE.md:128`.

Growth at 131072:

- 14 full layers x 576 B = **8,064 B a token**. At 131072 that is 1,056,964,608 B = **1,008.0 MiB**
  (`docs/models/flint.md:183-184`).
- 35 window layers hold `ring_ = min(131072, 513 + 1024) = 1537` rows each, independent of context:
  35 x 1537 x 576 = **29.6 MiB** (`docs/models/flint.md:185-186`).
- Total q4_0 KV at 131072 = **about 1,037.6 MiB**; q8_0 over the same 14 layers 1,904.0 MiB, fp16
  3,584.0 MiB (`docs/models/flint.md:187-188`).

State and row traffic are sized from the same arithmetic: `card_row_bytes()` counts only full
layers, `extra_bytes()` counts window layers times `keep_` (`flint.cpp:219-229`, `:310-320`).
`save_layer`/`load_extra` move a window layer's last `keep_` rows as ring runs and zero the places
before a sequence's start (`flint.cpp:322-379`).

### Scratch (`assign_scratch`, `flint.cpp:198-214`)

Per-token buffers hold `rows_` rows:

- `qraw_`, `q_`, `att_`: `rows_ * n_head * head_dim` floats each.
- `kraw_`, `k_`, `v_`: `rows_ * n_kv * head_dim` floats each.
- `score_`: `chunk_ * n_head * max_context` floats. `chunk_` is
  `clamp(kScoreFloats / (n_head * max_context), 1, rows_)` with `kScoreFloats = 16 << 20`
  (`flint.cpp:20`, `:194`). At 32 heads and 131072 this is `16,777,216 / 4,194,304 = 4` tokens, so
  `score_` is 16,777,216 floats = 64 MiB.
- `awork_`: only when `rows_ >= kStageRows`; a prompt batch's attention staging (`flint.cpp:208`).
  `kStageRows = 32` in the shared runtime (`docs/ENGINE_UNITS.md:281`).
- `q8w_`: only when `rows_ >= kStageRows` and the cache is q8_0 or q4_0. It is
  `kQ8WorkRows = 2048` rows of K and V dequantized to fp16, side by side (`flint.cpp:21`,
  `:209-213`; `flint.hpp:82-83`).

## 3. Kernel inventory by file and function

All paths are today's tree. Declarations are in `include/strata/hyper/kernels.hpp`,
`include/strata/hyper/fwht.hpp` and `include/strata/kernels/native_mmvq.hpp`.

| function | defined in | used by Flint for |
| --- | --- | --- |
| `head_norm_rope` | `src/hyper/kernels.cu:3303` | per-head RMS norm, then rope, then the optional Hadamard, for Q and K (`flint.cpp:427-431`) |
| `store_f16_at` | `src/hyper/kernels.cu:3033` | fp16 cache store, with the window ring and the graph `at_` path |
| `store_q8_at` | `src/hyper/kernels.cu:3131` | q8_0 store, with scales; also the `--kv-rotate` fused value store |
| `store_q4_at` | `src/hyper/kernels.cu:3154` | q4_0 store, with scales; also the `--kv-rotate` fused value store |
| `attend` | `src/hyper/kernels.cu:3310` | attention for a few tokens; one token on the decode path |
| `attend_batch` | `src/hyper/kernels.cu:4144` | attention for a prompt batch (`n >= kStageRows`) |
| `fwht_rows` | `src/hyper/fwht.cu:42` | the output-side Hadamard when `--kv-rotate` is on (`flint.cpp:459`, `:511`) |
| `route_rows` | `src/hyper/kernels.cu:3280` | the card-side router, with the layer bias (`flint.cpp:578`) |
| `native_add_rms_norm_q8_1` | `src/kernels/cuda/native_mmvq.cu:2686` | residual add, RMS norm and the q8_1 quantize in one launch (`flint.cpp:528`, `:533`) |
| `rms_norm` | `src/hyper/kernels.cu:2896` | the output norm (`flint.cpp:547`) |
| `swiglu_clamp` | `src/hyper/kernels.cu:3241` | the dense and shared-expert SwiGLU (`flint.cpp:519`, `:586`) |
| `axpy` | `src/hyper/kernels.cu:3245` | the residual add (`flint.cpp:538`, `:544`) |
| `Engine::lin` / `Engine::lin_raw` | `src/hyper/engine.cpp:5131`, `:5145` | every weight-times-row product |

The routed-expert machinery itself (`moe_router`, `moe`, `moe_rows`, the CPU path, staging) is
shared and reached through the overrides `route`, `route_card` and `moe_shared`
(`docs/ENGINE_UNITS.md:53-56`). The `half_sum_guard_` bit this unit sets is consumed by shared
`lin_raw` and `moe_rows` (`docs/ENGINE_UNITS.md:141`).

## 4. Decode and prefill paths

### Decode (one token a pass)

`run` calls `layer_head` for each layer, then `layer_tail`:

1. `native_add_rms_norm_q8_1` adds `r_` and the previous output, norms with `attn_norm` and
   quantizes to q8_1 (`flint.cpp:528`).
2. `attn(B, pos_, 1)`: Q, K and V products; `head_norm_rope` on Q and K; `store` into the chosen
   cache form; `attend` with `n = 1`; optional `fwht_rows` on the attention output; the `wo`
   product (`flint.cpp:422-461`).
3. `native_add_rms_norm_q8_1` again for `ffn_norm`, then either `dense_ffn` for a leading dense
   layer or `moe_router` for an expert layer (`flint.cpp:533-541`).
4. `layer_tail` adds `fo_` into `r_` (`flint.cpp:544`).
5. `output_rows` applies `out_norm_`, and the host's `finish_logits` default writes the logits
   (`flint.cpp:546-548`).

The full blocks run with `n_rot = 0`; the windowed blocks run with `n_rot = head_dim_` and the
ring. Both use the same code, so the flag is the only difference (`flint.cpp:425`).

### Prefill (a prompt batch)

- `n >= kStageRows` takes `attend_batch` with `score_` and `awork_`; under q8_0 or q4_0 it
  dequantizes 2048 K/V rows at a time into `q8w_` (`flint.cpp:449-453`).
- `n < kStageRows` takes `attend` with `chunk_` (`flint.cpp:455-458`).
- Expert layers route on the card and run through the shared `moe_rows` when the batch is wide
  enough to be called batched (`flint.cpp:539`).

### Several answers at once

`attn_rows` (`flint.cpp:465`) does the products for all rows at once, then per row: the turn and
position from `at_`, the store into that row's own sequence cache (`seq_buf`), and the attention
sized to the row's window (`flint.cpp:476-512`). `--batch` takes this path.

## 5. Flags and environment with defaults

Flags this unit reads (`flint.cpp`):

| flag | default | effect here |
| --- | --- | --- |
| `--kv` | `q4_0` (`docs/ENGINE.md:132`) | q4_0, q8_0 or fp16. `kAuto` and anything else are refused by name (`flint.cpp:133-135`) |
| `--kv-rotate` | on in the shipped row (`docs/models/flint.md:268`) | one Hadamard transform a head; needs a 64, 128 or 256 wide head (`flint.cpp:59-61`), and fuses the value-side rotation into the store (`flint.cpp:388-391`) |
| `--max-context` | 8192 engine default (`docs/ENGINE.md:160`); 131072 shipped | the number of tokens the caches hold; also sizes `ring_`, `chunk_` and `score_` |
| `--prompt-batch` | 1024 (`docs/ENGINE.md:232`) | `rows_`; sizes the ring (`window_ + rows_`) and the scratch rows |
| `--attn-requant` | unset | refused: Inkling 2 only (`flint.cpp:36-37`) |
| `--loop-bf16` | unset | refused: Inkling 2 only (`flint.cpp:38-39`) |

Shipped host settings that shape a Flint run (`docs/models/flint.md:265-280`): `--window 1`,
`--draft off`, `--mtp off`, `--tail-skip 2`, `--expert-swaps 64`, `--expert-policy adaptive`,
`--vram-reserve-mib auto`, `--threads auto`, `--ram-experts-mib -1`, `--ngram on` with 7 guesses
and match 0. Sampling lives in the config's `sampling` block, not in an engine flag.

Environment: **`flint.cpp` and `flint.hpp` read no environment variable.** Shared code that can
still affect a Flint run: `STRATA_POLY_STAGED_TILES` (`engine.cpp:2435-2452`),
`STRATA_FREEZE_EXPERTS` (`engine.cpp:2461`), `STRATA_POLICY_STATS` (`docs/ENGINE.md:109`) and
`STRATA_CARD_ROUTING` (`docs/ENGINE.md:106`). All are off by default.

## 6. Refusals

At load, each is one sentence naming the cause (`flint.cpp:25-90`, `:133-144`):

| condition | message |
| --- | --- |
| `--attn-requant` given | `--attn-requant applies to Inkling 2 only; Flint does not read it` |
| `--loop-bf16` given | `--loop-bf16 applies to Inkling 2 only; Flint does not read it` |
| missing metadata key | `unsupported model: <key>` |
| head count, KV count, or a head count above 256 | `unsupported model: bad attention.head_count(_kv)` |
| keys and values of different widths | `unsupported model: the keys and values have different widths` |
| head width not a multiple of 4, or above 256 | `unsupported model: bad head size` |
| q4_0/q8_0 cache on a head not a multiple of 32 | `unsupported model: a q4_0 or q8_0 KV cache needs head_dim to be a multiple of 32 (ggml QK4_0/QK8_0)` |
| `--kv-rotate` on a head that is not 64, 128 or 256 | `unsupported model: --kv-rotate needs attention.key_length to be 64, 128 or 256, but this model's head is N values` |
| window not positive | `unsupported model: bad attention.sliding_window` |
| per-layer array shorter than the layers | `a per-layer value of the GGUF ends before its layers` |
| a gate that is not a sigmoid | `unsupported model: the expert gate is not a sigmoid` |
| dense count outside `0..n_layer-1` | `unsupported model: bad leading_dense_block_count` |
| `rope.dimension_count` differs from the head | `unsupported model: rope.dimension_count differs from attention.key_length` |
| KV format left at auto | `Flint's KV cache is q4_0 by default; --kv q8_0 or --kv fp16 are the only other formats, and this run asked for neither` |
| q4_0 row not a multiple of 32 | `--kv q4_0 needs n_kv*head_dim AND head_dim to be multiples of 32 (ggml QK4_0)` |
| q8_0 row not a multiple of 32 | `--kv q8_0 needs n_kv*head_dim AND head_dim to be multiples of 32 (ggml QK8_0)` |
| a router bias tensor of the wrong shape | `<blk> is <shape>, expected F32 [<n_expert>]` |

State moves throw a `std::logic_error` when rows fall outside the context or outside what was
saved (`flint.cpp:232-233`, `:263-264`).

Not implemented, and refused elsewhere: pictures (no projector; the server refuses by name) and a
drafter (no draft block in the file). See `docs/models/flint.md:346`, `:368-370`.

## 7. Measured numbers

Taken from `docs/models/flint.md` Status (`:348-377`); each row keeps its date and source.

| item | value | date, source |
| --- | --- | --- |
| load | 14.6 s; 2,578 of 12,032 expert slots (4.5 GiB) on card, 17.0 GiB outside in RAM | 2026-11-27, `runs.md:75` |
| decode at 114,819 tokens | 29.6 t/s, 12,167 generated, expert hit 33.1% | 2026-11-27, `runs.md:77` |
| decode across 90-115k | 28.5-30.6 t/s | 2026-11-27, `runs.md:79` |
| decode near 36k | 42.2-47.4 t/s | 2026-11-27, `runs.md:79` |
| cold read | 622 t/s at 90,485; 1,162 t/s at 32,975; 1,463 t/s at 13,213 | 2026-11-27, `runs.md:78` |
| short first run | 11,437 read at about 1,500 t/s; 56-57 t/s decode | 2026-11-18, `runs.md:104-108` |
| KV growth cost | cache 2,515 to 2,357 to 2,205 slots (3.87 GiB) | 2026-11-27, `runs.md:76` |
| decode at 131072 | PENDING; the deepest run had a 114,819-token prompt | `docs/models/flint.md:366` |
| same-binary A/B, this arch | PENDING; none exists | `docs/models/flint.md:365` |
| release row, 128K | PENDING; the row in `BENCH.md` is empty | `docs/models/flint.md:364` |
| published benchmarks | PENDING; the model card was not read | `docs/models/flint.md:367` |

The 80 t/s decode target is `tests/speed/perf_model_test.py`, not a measurement. The two runs above
are single runs, not A/B, and the 2026-11-18 machine was busy with two other sessions.

## 8. Where to read next

- Model page: `docs/models/flint.md` (file, tensors, per-block table, tuning, dead ends).
- Unit split and the target tree: `docs/ENGINE_UNITS.md` (sections 1, 3 and 5 for this unit).
- Engine-wide rules: `docs/ENGINE.md` (KV, context, memory placement, MTP and draft).
- Shipped knobs: `docs/LAUNCHERS.md` (the canonical Flint row).
- Paths that lost, before retrying one: `docs/perf/DEAD_ENDS.md`.
