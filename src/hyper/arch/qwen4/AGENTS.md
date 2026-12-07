# Qwen4 engine rules

This is the rule sheet for the Qwen4 unit in this folder. The code is here, not
in `src/hyper/`; the parent build compiles it through the generated wrappers in
`src/hyper/shell/gen/qwen4/`, and the `CMakeLists.txt` here is not added by the
parent.

Qwen4 is the primary model from 2026-12-04 (owner order). Read this page before
touching the unit. Every number below came from a recorded run; none is invented
and none is copied from another arch.

## 1. Scope

The unit owns:

| piece | files |
| --- | --- |
| unit, geometry, loader, trunk | `model/qwen4.cpp`, `qwen4.hpp` |
| layout and shape refusals | `model/qwen4_layout.hpp` |
| delta-net host rule | `model/qwen4_math.hpp` |
| hyper-connections | `hyper_connections/qwen4_hc.cu`, `hyper_connections/qwen4_hc.hpp`, `hyper_connections/qwen4_hc2.cu`, `hyper_connections/qwen4_hc2.hpp` |
| PLE reader and block | `ple/qwen4_ple.cpp`, `ple/qwen4_ple.hpp`, `ple/qwen4_ple_block.cu`, `ple/qwen4_ple_block.hpp` |
| QSA indexer | `attention/qwen4_qsa.cpp`, `attention/qwen4_qsa.cu`, `attention/qwen4_qsa.hpp` |
| attention | `attention/qwen4_attend_mask.cu`, `attention/qwen4_attend_mask.hpp`, `attention/qwen4_attend_flash.cu`, `attention/qwen4_attend_flash.cuh`, `attention/qwen4_attend_flash.hpp` |
| fused GDN step | `gdn/qwen4_gdn.cu`, `gdn/qwen4_gdn.hpp` |
| MTP packaging | `drafter/qwen4_mtp.cu`, `drafter/qwen4_mtp.hpp` |
| shared expert, profiler, replay | `experts/qwen4_shexp.cu`, `experts/qwen4_shexp.hpp`, `model/qwen4_profile.cpp`, `model/qwen4_profile.hpp`, `model/qwen4_replay.hpp` |
| tests | the four `qwen4_*_test.cu` under `tests/model/`, plus the host tests under `tests/core/` |

Rules:

- It never edits another arch's unit, tests, defaults or registry row.
- It never edits shared code without the shared-change measurement: a change in
  kernels, platform, the GGUF reader, the conversation store or the protocol is
  measured on all four arches with a same-binary A/B.
- Duplication is preferred over sharing. If Qwen4 needs different behaviour,
  copy the code here rather than parameterise a shared file.
- The only doors out are the `Engine` interface and the one registry row.

## 2. Traits that produce fluent wrong text if copied

A copy from another arch that keeps its own version of one of these still loads,
still runs, and still answers, wrongly.

| # | trait | exact fact | where it is pinned |
| --- | --- | --- | --- |
| 1 | GDN output gate | `sigmoid(z)`, never `z * sigmoid(z)` or SiLU. `z` is the last 4096 columns of `attn_qkv_gate`. The unit calls the shared `gdn_step` with a gate of 1, divides out `silu(1) = 0.7310585786300049`, then multiplies by `sigmoid(z)` | `model/qwen4.cpp` 206-208, 613-617; `model/qwen4_math.hpp` 4-23; `qwen4_gdn_math_test` |
| 2 | state decay | `ssm_a` is already `-exp(A_log)` in the file. Multiply and exponentiate once; do not negate or exponentiate again | `model/qwen4.cpp` 209-210; `qwen4_gdn_math_test` |
| 3 | attention query | `attn_q.weight` is `[q(256) \| gate(256)]` interleaved per head, 16 heads, 8192 wide. Head `h` is q at `h*512 + 0..255`, gate at `h*512 + 256..511`; the output gate is `sigmoid`, applied at stride 512 | `model/qwen4.cpp` 216-217, 671 |
| 4 | hyper-connection gamma | stored folded as `1 + w`. The stored F32 value is the multiplier; do not add 1. `blk.0.hc_attn_norm` mean 0.9396, `output_hc_norm` mean 3.3672 | `hyper_connections/qwen4_hc.hpp` 7; `qwen4_hc_math_test` |
| 5 | hyper-connection collapse and re-attach | branch input is the mean over the 4 streams, `h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]`; write-back is `X + b*h` with `b = 2*sigmoid(z/4)`, one `b` a stream. The mix is scaled by `1/4` on both paths; the carry is identity with no cross-stream matrix | `hyper_connections/qwen4_hc.hpp` 8-13, 33-50; `qwen4_hc_math_test` |
| 6 | QSA key pooling | a block key is the mean of its 4 raw keys taken BEFORE RMSNorm and BEFORE RoPE, then rotated at the block's first position `4b` | `attention/qwen4_qsa.hpp` 8-12, 99-112; `qwen4_qsa_test` |
| 7 | QSA score | unweighted rectified sum: `(1/sqrt(128)) * sum_h ReLU(q_idx[i,h] . kbar_b)`. No learned head weight, no softmax, no output projection | `attention/qwen4_qsa.hpp` 114-120; `qwen4_qsa_test` |
| 8 | QSA selection | top 512 complete blocks (2048 tokens at ratio 4) plus the trailing incomplete block, always. No sink block, no local window; below 2049 positions every block is selected | `attention/qwen4_qsa.hpp` 12-13, 51-52; `model/qwen4.cpp` 653-660 |
| 9 | compression ratio | `compress_ratios = 4` pools indexer keys only. The attention KV stays one K+V row a token | `attention/qwen4_qsa.hpp` 13-14; `model/qwen4.cpp` 327-338 |
| 10 | block 40 | the MTP block, not a trunk layer. `n_layer = block_count - nextn_predict_layers = 40`; block 40 has its own attention, MoE, hyper-connections and six `nextn.*` tensors, and must never enter the trunk loop | `qwen4.hpp` 35-38; `model/qwen4_layout.hpp` 328-329; `model/qwen4.cpp` 243-251, 1063-1066 |
| 11 | indexer RoPE pairing | the indexer query and pooled block key rotate with qwen4's rope type, pairing value `p` with `p + rotary/2`. An interleaved `(2p, 2p+1)` rotation keeps the same angles, so the error hides below 2049 positions | `attention/qwen4_qsa.hpp` 70-82; `qwen4_qsa_test` |
| 12 | indexer cache lifetime | the indexer cache tracks the attention cache cell for cell: one raw 128-value key a token, one pooled key a block. It is part of a saved conversation | `attention/qwen4_qsa.hpp`; the session save and load paths |
| 13 | block 40 attention | the reference block 40 is a QSA layer with its own indexer, not a dense layer | `model/qwen4.cpp` 651-657 |
| 14 | KV format and QSA | only q4_0 has the fused sparse attention path. q8_0 and fp16 have no sparse kernel, so above the QSA budget they must be refused by name | `model/qwen4.cpp` 655-657; `attention/qwen4_attend_mask.cu` |
| 15 | MTP input and kept rows | block 40's input copy takes the same event guard as the base draft path, and the drafter's row count never exceeds the rows actually kept | `model/qwen4.cpp` 1041-1066 |

Two more, easy to miss:

- There is no `attn_norm`, `post_attention_norm` or `output_norm` tensor in this
  file. The final norm is the four-stream `output_hc_norm`.
- The MTP input is the trunk's pre-final-mixer four-stream residual (`mtp_h_`),
  not the final mixer's 2048-wide output.

## 3. Streaming invariant for the n-gram table

The table is `per_layer_token_embd.weight`: 160,003,584 rows x 128 values,
IQ4_NL, 72 bytes a row, 11,520,258,048 bytes = 10.73 GiB, the whole of shard 2.
It is model weights, not a cache that may be dropped.

- Rows come from a read-only mapping of the shard by default: the pages live in
  the OS file cache, are evictable, and are never copied whole into the process.
  `STRATA_PLE_MMAP=0` keeps the positioned path: unbuffered `ReadFile` on
  4096-byte aligned pages, completed through an I/O completion port.
- It is never uploaded to VRAM and never held whole in private RAM.
- A change that makes the table resident in private RAM or VRAM is a defect.
  A read-only mapping is not residency.

Numbers to preserve: 16 rows a token (1,152 bytes of useful rows); measured
decode cost 43.2-45.1 KiB a token, flat; private bytes flat at 8100 MB over 400
decode steps.

## 4. Performance protocol

- The clock is the engine's own: `sum(dec_tok)/sum(dec_ms)` from `TEL reqend`
  when the build prints it, else the engine's per-request line.
- One variable per run, same prompt, same config, same binary. A claim needs a
  same-binary A/B. `tools/qwen4_ab.py` runs the arms and reports median, p10
  and p90 with a 5 percent noise band.
- Unmeasured stays PENDING. A number from another arch is never quoted here.
- Reproducibility first: set `STRATA_SPEC_FIXED=1` and `STRATA_FREEZE_EXPERTS=1`
  for any identity test or A/B. Without both, a repeat diverges.
- `STRATA_QWEN4_PROFILE=1` (`all` arms every call) is off by default and free in
  a same-binary A/B (on 716.4, off 711.4 t/s, warm).

Prefill is a separate bar: 2000 t/s or better (owner order, 2026-12-04). Measured
warm prefill is 1,056 t/s at 12,252 tokens, up from 763. At 2000 t/s a token
must cost 0.5 ms. Recorded stage costs: mask walk 2.0 ms a row at 131072; PLE
rows 0.69 ms a token cold; PLE per-token kernels 0.358 ms; expert staging
0.346 ms; GDN 0.162 ms a token. The cold first read after a load is 8.3 s of
serial page faults, a prefetch problem, not steady state.

Host budget: CPU expert path 24.1 / 24.8 / 26.9 GFLOP/s at 4 / 11 / 16 threads
(IQ4_XS/Q5_K band); 267 expert misses 63-70 ms a step, about 16 t/s with
everything else free. A six-thread expert-path measurement is PENDING.

## 5. Tests that pin the traits

- `qwen4_geometry_test`: the `qwen4exp` shape and every refusal.
- `qwen4_gdn_math_test`: the host rule, pins trait 1.
- `qwen4_gdn_test`: the fused GDN step against the four-call sequence.
- `qwen4_hc_math_test`: folded gamma, the mean over four streams, pins 4 and 5.
- `qwen4_ple_test`: the 64-bit hash, nine row formats, the ternary refusal, the
  bounded streaming read.
- `qwen4_ple_block_batch_test`: a chunk equals one call each, bit for bit, and
  the block issues 6 launches a chunk. Needs a card, skips 77.
- `qwen4_qsa_test`: pool before norm before RoPE, the rectified score, top-512
  with ties. Pins 6, 7, 8 and 9.
- `qwen4_qsa_gpu_test`: device selection equals the host oracle.
- `qwen4_attend_mask_test`: sparse against dense with an empty selection;
  agrees to 1.2e-7.
- `qwen4_attend_mask_walk_test`: the selected-block walk equals the prefix scan
  over 149,218 host checks; pins the prefill mask.
- `qwen4_kv_formats_test`: q4_0, q8_0 and fp16 row and token bytes, and the
  refusal of an unknown format by name.
- `qwen4_block_batch_test`: block 40's batched attention through one
  `block_attend()`; needs a card, skips 77.
- `tests/arch/registry_parity_test.py`: the family rows agree.

## 6. Forbidden

- No constant from the 2560-wide Qwen3.8-Flash-Next sibling: no 2560 embedding,
  160-wide PLE head, 320,001,536 rows, 90-byte rows, or 48 blocks.
- No borrowed sibling kernels. The inherited `ple_reader`, `idx_pool_kernel`,
  `gr.cu` and the Flash-Next MTP code are not this model.
- No edit to another arch's unit, defaults, tests or registry row.
- No lowering of the context. 131072 is the shipped run; 1M is capability, not
  target, on this 8 GB card.
- No q4_0 KV change without an owner order. q8_0 and fp16 are opt-in.
- No new resident copy of the n-gram table, in RAM or VRAM.
- No silent fallback that changes the model. A KV format without the sparse
  kernel is refused by name, and a missing tensor fails the load.
- No editing this folder's `CMakeLists.txt` as part of a code change; it is
  inert until the parent wires it in.

## 7. Definition of done

A change is done when:

1. The engine builds and the fast lane passes; a GPU change also passes its
   hardware test.
2. The change ships a test that fails when reverted, and no other arch's test
   was edited.
3. A speed claim has a same-binary A/B with the engine clock and one variable.
4. The docs that state the fact are updated in the same session: this page,
   `ARCHITECTURE.md`, or the model page.

Status lives in the workspace status record; phases and the dispatcher contract
in the roadmap; the file's numbers in the model fact table; measured speed in
the host-budget and expert-ceiling records. Do not invent a number that is not
in one of those.
## Work list

`TODO.md` beside this file is this engine's open work and is not committed. Read it
before starting, and update it when a task is accepted or finished. This folder uses
the container skeleton in `../README.md`: keep the module names.
