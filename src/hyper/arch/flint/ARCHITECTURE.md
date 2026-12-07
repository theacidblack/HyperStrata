# Flint engine internals

This page describes the trimmed Flint container. The model, its files, its
benchmarks and its status belong to [the model page](../../../../docs/models/flint.md).
Options and memory placement belong to [ENGINE.md](../../../../docs/ENGINE.md).
Container rules are in [AGENTS.md](AGENTS.md).

Paths below are relative to this folder. `kernels/kernels.cu`, `kernels/fwht.cu`,
`kernels/mmq*.cu` and the `kernels/gdn_mma*` files are copies of shared primitives;
in the current milestone the parent compiles each once in `hyper_engine`
and `hyper_mmq`, and this folder's `CMakeLists.txt` compiles no `.cu`.

## 1. Where it sits

The unit is `hyper::Flint` (`flint.hpp`). The host selects it from the
GGUF arch string `flint` through the one registry row (`runtime/engine.cpp`, the
`Family`/`FamilyDesc` table; in this copy that table holds `kFlint` only).

The virtual set this unit overrides:

| group | overrides |
| --- | --- |
| load / geometry | `load_geometry`, `load_layer`, `begin_pass`, `alloc_caches`, `assign_scratch` |
| per-layer work | `layer_head`, `layer_tail`, `output_rows`, `route`, `route_card`, `moe_shared` |
| KV and state | `card_row_bytes`, `save_card_rows`, `load_card_rows`, `extra_bytes`, `save_layer`, `load_extra`, `head_key` |
| policy | `recurrent_floats` (returns 0), `widest`, `streams` (returns 1), `batch_heads` (true) |

## 2. Entry points and load order

1. `load_geometry()` calls the shared `load_shape()`, then checks the two
   Inkling 2 flags, the head geometry, the window, both per-layer flag arrays,
   the gate function, the dense prefix, the expert-weight rules, the rope width
   and base, and sets the clamps and the half-sum guard.
2. `load_layer(il)` reads the two layer flags, uploads the attention weights,
   both norms and the sinks, then either the dense FFN or the routed and shared
   experts. It runs twice per layer: pass 0 only sizes the arena, pass 1 fills
   it. Do not allocate or launch on pass 0.
3. `alloc_caches()` validates the KV format and lays out the per-layer caches.
4. `assign_scratch()` sizes the per-token scratch and the prompt-batch
   workspace.
5. `begin_pass()` resets `blocks_` to one `Block` per layer.

`layer_head` sets `Layer::fixed = true` because the attention launches read the
position on the card when they are recorded. That is the CUDA-graph recording
path; `at_` carries the per-row positions when `recording_` is set.

## 3. Buffers, workspace, and KV bytes a token

One `Block` per layer holds the weight handles, the sink table, a zero-filled
router bias (`exp_probs_b.bias`, read only when the file has it), and the cache
pointers: `keys`/`vals` (fp16), or `k_codes`+`k_scales` / `v_codes`+`v_scales`
(q8_0 or q4_0).

A full layer's rows live in the growth-capable KV arena; a window layer's rows
live in one per-sequence block sized to the ring, because a window layer's rows
are part of a sequence's saved state.

At this file's geometry, `n_kv_ = 4` and `head_dim_ = 128`, so one row is 512
values:

| format | codes a row | scales a row | K+V a layer-token |
| --- | ---: | ---: | ---: |
| q4_0 | 256 B (two codes a byte) | 32 B | 576 B |
| q8_0 | 512 B (one code a value) | 32 B | 1,088 B |
| fp16 | 1,024 B | 0 | 2,048 B |

Growth at 131072:

- 14 full layers x 576 B = 8,064 B a token, about 1,008 MiB.
- 35 window layers hold `ring_ = min(131072, 513 + 1024) = 1537` rows each,
  independent of context, about 29.6 MiB.
- Total q4_0 KV at 131072 is about 1,037.6 MiB.

`card_row_bytes()` counts only full layers; `extra_bytes()` counts window layers
times `keep_`. `save_layer`/`load_extra` move a window layer's last `keep_` rows
as ring runs and zero the places before a sequence's start.

Scratch holds `rows_` rows:

- `qraw_`, `q_`, `att_`: `rows_ * n_head * head_dim` floats each.
- `kraw_`, `k_`, `v_`: `rows_ * n_kv * head_dim` floats each.
- `score_`: `chunk_ * n_head * max_context` floats, 64 MiB at 32 heads and
  131072.
- `awork_`: only when `rows_ >= kStageRows` (32).
- `q8w_`: only for a prompt batch on a q8_0 or q4_0 cache; `kQ8WorkRows = 2048`
  rows of K and V dequantized to fp16.

## 4. Kernel inventory

| function | defined in | used for |
| --- | --- | --- |
| `head_norm_rope` | `kernels/kernels.cu` | per-head RMS norm, rope, optional Hadamard |
| `store_f16_at` | `kernels/kernels.cu` | fp16 cache store, window ring, graph path |
| `store_q8_at`, `store_q4_at` | `kernels/kernels.cu` | q8_0 / q4_0 store with scales |
| `attend` | `kernels/kernels.cu` | attention for a few tokens, decode |
| `attend_batch` | `kernels/kernels.cu` | attention for a prompt batch |
| `fwht_rows` | `kernels/fwht.cu` | the output-side Hadamard under `--kv-rotate` |
| `route_rows` | `kernels/kernels.cu` | the card-side router, with the layer bias |
| `native_add_rms_norm_q8_1` | `src/kernels/cuda/native_mmvq.cu` | fused residual add, norm and q8_1 |
| `rms_norm`, `swiglu_clamp`, `axpy` | `kernels/kernels.cu` | output norm, SwiGLU, residual |
| `Engine::lin` | `runtime/engine.cpp` | every weight-times-row product |

The routed-expert machinery (`moe_router`, `moe`, `moe_rows`, the CPU path,
staging) is shared and reached through `route`, `route_card` and `moe_shared`.
The `half_sum_guard_` bit this unit sets is consumed by shared `lin_raw` and
`moe_rows`.

A card that holds every expert runs the cache direct: `start_swaps()` (see
`runtime/engine.cpp`) starts no follower thread and no swap slots when the fill
proved a complete set, `run()`/`step()` skip `settle_swaps()` + `follow()` while
nothing is outside and nothing is on its way, and `card_moe()` stops comparing its
slot table after the call that copied it. The decision is `runtime/resident_gate.hpp`,
pinned by `tests/host/resident_gate_test.cpp`. The staging buffer is still allocated
at load (TODO.md W14, OPEN).

## 5. Decode and prefill

### Decode

1. `native_add_rms_norm_q8_1` adds the previous output, norms with `attn_norm`
   and quantizes to q8_1.
2. `attn(B, pos_, 1)`: Q, K and V products; `head_norm_rope` on Q and K;
   `store` into the chosen cache form; `attend` with `n = 1`; optional
   `fwht_rows`; the `wo` product.
3. `native_add_rms_norm_q8_1` for `ffn_norm`, then `dense_ffn` or `moe_router`.
4. `layer_tail` adds the output into the residual.
5. `output_rows` applies `out_norm_`, and the host's `finish_logits` writes the
   logits.

Full blocks run with `n_rot = 0`; windowed blocks run with `n_rot = head_dim_`
and the ring. The flag is the only difference.

### Prefill

- `n >= kStageRows` takes `attend_batch` with `score_` and `awork_`; under q8_0
  or q4_0 it dequantizes 2048 K/V rows at a time into `q8w_`.
- `n < kStageRows` takes `attend` with `chunk_`.
- Expert layers route on the card and run through shared `moe_rows` when the
  batch is wide enough.

### Several answers at once

`attn_rows` does the products for all rows, then per row: the turn and position
from `at_`, the store into that row's own sequence cache (`seq_buf`), and the
attention sized to the row's window. `--batch` takes this path.

## 6. Flags and environment

| flag | default | effect here |
| --- | --- | --- |
| `--kv` | `q4_0` | q4_0, q8_0 or fp16. `kAuto` and anything else are refused by name |
| `--kv-rotate` | on in the shipped row | one Hadamard transform a head; needs a 64, 128 or 256 wide head |
| `--max-context` | 8192 engine default; 131072 shipped | tokens the caches hold; also sizes `ring_`, `chunk_` and `score_` |
| `--prompt-batch` | 1024 | `rows_`; sizes the ring (`window_ + rows_`) and the scratch |
| `--attn-requant` | unset | refused: Inkling 2 only |
| `--loop-bf16` | unset | refused: Inkling 2 only |

Shipped host settings that shape a Flint run: `--window 1`, `--draft off`,
`--mtp off`, `--tail-skip 2`, `--expert-swaps 64`, `--expert-policy adaptive`,
`--vram-reserve-mib auto`, `--threads auto`, `--ram-experts-mib -1`, `--ngram on`
with 7 guesses. Sampling lives in the config's `sampling` block.

`model/flint.cpp` and `flint.hpp` read no environment variable. Shared code that can
still affect a Flint run: the `HYPER_STAGE_INFO`, `HYPER_STAGE_LOG` and
`HYPER_STAGE_GROUP_MAX` staging knobs, `HYPER_STAGED_TILES`,
`HYPER_FREEZE_EXPERTS`, `HYPER_POLICY_STATS` and `HYPER_CARD_ROUTING`. All are
off by default.

## 7. Refusals

At load, each is one sentence naming the cause:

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
| q4_0 or q8_0 row not a multiple of 32 | `--kv q4_0/q8_0 needs n_kv*head_dim AND head_dim to be multiples of 32` |
| a router bias tensor of the wrong shape | `<blk> is <shape>, expected F32 [<n_expert>]` |

State moves throw a `std::logic_error` when rows fall outside the context or
outside what was saved.

Not implemented: pictures (no projector; the server refuses by name) and a
drafter (no draft block in the file).

## 8. Measured numbers

No number is measured in or re-checked by this folder. The status table, its
dates and its PENDING rows live on
[the model page](../../../../docs/models/flint.md). The 80 t/s decode target is a
target in `tests/speed/perf_model_test.py`, not a measurement. KV sizes above are
arithmetic from the loader.

## 9. Where to read next

- Model page: [flint.md](../../../../docs/models/flint.md).
- Engine-wide rules: [ENGINE.md](../../../../docs/ENGINE.md).
- Container rules and the trap list: [AGENTS.md](AGENTS.md).
- Kernel declarations: `include/hyper/hyper/kernels.hpp` and `fattn.hpp`.
