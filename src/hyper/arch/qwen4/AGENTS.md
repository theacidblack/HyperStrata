# Qwen4 engine rules

Container document only. The code named here is not in this directory yet; the modularization
commit moves it here (`RAW/plan/qwen4-2026-12-04/MODULARIZE.md` section 4). Until that move, the
same files sit flat in `src/hyper/`.

Qwen4 is the primary model from 2026-12-04 (owner order, `RAW/plan/qwen4-2026-12-04/ROADMAP.md`
8-10). Read this page before touching the Qwen4 engine. Every number is from the real file
(`RAW/plan/qwen4-2026-12-04/FACTS.md`), a repo path, or a measured record named inline.

## 1. Scope

This container owns the whole Qwen4 unit and nothing else:

| piece | files |
| --- | --- |
| unit, geometry, loader, trunk | `qwen4.cpp`, `qwen4.hpp` |
| layout and shape refusals | `qwen4_layout.hpp` |
| delta-net math rule | `qwen4_math.hpp` |
| hyper-connections | `qwen4_hc.cu`, `qwen4_hc.hpp` |
| PLE reader and block | `qwen4_ple.cpp`, `qwen4_ple.hpp`, `qwen4_ple_block.cu`, `qwen4_ple_block.hpp` |
| QSA indexer | `qwen4_qsa.cpp`, `qwen4_qsa.cu`, `qwen4_qsa.hpp` |
| sparse attention mask | `qwen4_attend_mask.cu`, `qwen4_attend_mask.hpp` |
| fused GDN step | `qwen4_gdn.cu`, `qwen4_gdn.hpp` |
| MTP packaging | `qwen4_mtp.cu`, `qwen4_mtp.hpp` |
| tests | `qwen4_gdn_test.cu`, `qwen4_attend_mask_test.cu`, and the six host tests under `dev/tests/core/` |

That list is 21 files, the count `MODULARIZE.md` section 1 assigns to `arch/qwen4/`.

Rules:

- It never edits another arch's unit, tests, defaults or registry row. Qwen3.6, Flint and
  Inkling 2 must keep their behaviour and speed when Qwen4 changes.
- It never edits shared code without the shared-change measurement: a change in kernels,
  platform, the GGUF reader, the conversation store or the protocol is measured on all four
  arches with a same-binary A/B (`dev/AGENTS.md`, isolation stops at the primitives).
- Duplication is preferred over sharing. If Qwen4 needs a different behaviour, copy the code
  into this container rather than parameterise a shared file for two arches.
- No file from another arch is included here. The only doors out are the `Engine` interface and
  the one registry row.

## 2. Traits that produce fluent wrong text if copied

Each line below is exact. A copy from Qwen3.6, Flint or Inkling 2 that keeps its own version of
one of these still loads, still runs, and still answers - wrongly.

| # | trait | exact fact | where it is pinned |
| --- | --- | --- | --- |
| 1 | GDN output gate | `sigmoid(z)`, never `z * sigmoid(z)` or SiLU. `z` is the last 4096 columns of `attn_qkv_gate`. The unit calls the shared `gdn_step` with a gate of 1, divides out `silu(1) = 0.7310585786300049`, then multiplies by `sigmoid(z)` | `qwen4.cpp` 206-208, 613-617; `qwen4_math.hpp` 4-23; `qwen4_gdn_math_test` |
| 2 | state decay | `ssm_a` is already `-exp(A_log)` in the file. Multiply and exponentiate once; do not negate or exponentiate again | `qwen4.cpp` 209-210; `FACTS.md` 90; `qwen4_gdn_math_test` |
| 3 | attention query | `attn_q.weight` is `[q(256) \| gate(256)]` interleaved per head, 16 heads, 8192 wide. Head `h` is q at `h*512 + 0..255`, gate at `h*512 + 256..511`; the output gate is `sigmoid`, applied at stride 512 | `qwen4.cpp` 216-217, 671; model page section 4 item 3 |
| 4 | hyper-connection gamma | stored folded as `1 + w`. The stored F32 value is the multiplier; do not add 1. `blk.0.hc_attn_norm` mean 0.9396, `output_hc_norm` mean 3.3672 | `qwen4_hc.hpp` 7; `qwen4_hc_math_test`; `R-B-HC.md` 145-159 |
| 5 | hyper-connection collapse and re-attach | branch input is the mean over the 4 streams, `h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]`; write-back is `X + b*h` with `b = 2*sigmoid(z/4)`, one `b` a stream. The mix is scaled by `1/4` on both paths; the carry is identity with no cross-stream matrix | `qwen4_hc.hpp` 8-13, 33-50; `qwen4_hc_math_test` |
| 6 | QSA key pooling | a block key is the mean of its 4 raw keys taken BEFORE RMSNorm and BEFORE RoPE, then rotated at the block's first position `4b`. Pooling after norm or after rope still yields in-range scores | `qwen4_qsa.hpp` 8-12, 99-112; `qwen4_qsa_test` |
| 7 | QSA score | unweighted rectified sum: `(1/sqrt(128)) * sum_h ReLU(q_idx[i,h] . kbar_b)`. No learned head weight, no softmax, no output projection | `qwen4_qsa.hpp` 114-120; `qwen4_qsa_test` |
| 8 | QSA selection | top 512 complete blocks (2048 tokens at ratio 4) plus the trailing incomplete block, always. No sink block, no local window; the selection is the causal mask itself. Below 2049 positions every block is selected, so dense attention is exact | `qwen4_qsa.hpp` 12-13, 51-52; `qwen4.cpp` 653-660; `qwen4_qsa_test` |
| 9 | compression ratio | `compress_ratios = 4` pools indexer keys only. The attention KV stays one K+V row a token; 4 does not divide the main cache | `qwen4_qsa.hpp` 13-14; `qwen4.cpp` 327-338; `P07.md` 13-16 |
| 10 | block 40 | the MTP block, not a trunk layer. `n_layer = block_count - nextn_predict_layers = 40`; block 40 has its own attention, MoE, hyper-connections and six `nextn.*` tensors, and must never enter the trunk loop | `qwen4.hpp` 35-38; `qwen4_layout.hpp` 328-329; `qwen4.cpp` 243-251, 1063-1066 |

Two more, easy to miss:

- There is no `attn_norm`, `post_attention_norm` or `output_norm` tensor in this file. Asking for
  one fails the load. The final norm is the four-stream `output_hc_norm`.
- The MTP input is the trunk's pre-final-mixer four-stream residual (`mtp_h_`), not the final
  mixer's 2048-wide output. `output_rows()` keeps it before mixing.

## 3. Streaming invariant for the n-gram table

The table is `per_layer_token_embd.weight`: 160,003,584 rows x 128 values, IQ4_NL, 72 bytes a
row, 11,520,258,048 bytes = 10.73 GiB, the whole of shard 2 (`FACTS.md` 150-162). It is model
weights, not a cache that may be dropped.

The invariant:

- Rows are read with positioned reads only: unbuffered `ReadFile` with `FILE_FLAG_NO_BUFFERING
  | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS`, completed through an I/O completion port,
  on 4096-byte aligned pages, one page a row and two when a row straddles a boundary.
- It is never mapped. `qwen4_ple.hpp` declares `kPleUsesFileMapping = false`; there is no mapping
  call in the reader.
- It is never uploaded to VRAM and never held whole in RAM. The cache is bounded in bytes.
- A change that makes the table resident, mapped, or uploaded is a defect, not a tuning choice.

The numbers to preserve:

- 16 rows a token (two n-gram sizes, 8 heads each), 1,152 bytes of useful rows.
- Measured decode cost 43.2-45.1 KiB a token, flat (`STATUS.md` 20; `P07.md` 28: 43,200-45,056
  bytes over six 64-token windows).
- Private bytes flat at 8100 MB over 400 decode steps, i.e. no 10.73 GiB table in the process
  (`STATUS.md` 21; `P07.md` 26).
- A write-up that shows a progress bar for the table, or a resident-set rise of 10.7 GiB, is
  describing a defect.

## 4. Performance protocol

- The clock is the engine's own: `sum(dec_tok)/sum(dec_ms)` from `TEL reqend` when the build
  prints it, else the engine's per-request line. Wall time is never converted into a token rate.
- One variable per run, same prompt, same config, same binary. A claim needs a same-binary A/B.
  Use `dev/tools/qwen4_ab.py`: it runs every arm against the same file, prompt, context and seed,
  refuses a stale binary, and reports median, p10 and p90 with a 5 percent noise band.
- Unmeasured stays PENDING. A guess is not a number, and a number from another arch is never
  quoted here.

Measured host budget (`PERF-HOST-BUDGET.md`, `PERF-EXPERT-CEILING.md`, 2026-12-04):

| item | measured |
| --- | --- |
| CPU expert path, IQ4_XS/Q5_K band | 24.1 / 24.8 / 26.9 GFLOP/s at 4 / 11 / 16 threads |
| CPU expert path, Q4_K/Q6_K band | 40.5 / 35.9 / 36.2 GFLOP/s; 41.5 / 46.8 / 46.4 ms for 267 experts |
| 267 expert misses, one step | 63-70 ms (budget run), 41-53 ms (ceiling run); about 16 t/s even with all else free |
| RAM stream, 506.5 MB expert-shaped | 23.2 GB/s read, 12.9 GB/s copy at 8 threads |
| one cold PLE 4 KiB page | median 197.3 us, p95 244.3 us |

The rule that follows: tokens per step is the lever. Experts are 18.58 GiB, the card holds about
2086 of 10240 slots, and a token routes 8 of 256 a layer. One token a step cannot pass about
16 t/s; the speed comes from how many tokens share one weight pass, not from a faster kernel
alone (`STATUS.md` 66-73; `PERF-EXPERT-CEILING.md` 67-80).

## 5. Tests that pin the traits

These tests must keep passing, and a change that breaks one is wrong until proven otherwise:

- `qwen4_geometry_test` - the `qwen4exp` shape from a synthetic header, and every refusal.
- `qwen4_gdn_math_test` - the host rule `gdn_out` equals `rms_norm(o) * ssm_norm * sigmoid(z)`
  and is nowhere near the SiLU form. Pins trait 1.
- `qwen4_gdn_test` - the fused GDN step against the four-call sequence, including `sigmoid(z)`.
- `qwen4_hc_math_test` - folded gamma, the mean over four streams, `2*sigmoid(z/4)` inject,
  `X + b*h`. Pins traits 4 and 5.
- `qwen4_ple_test` - the exact 64-bit hash, nine row formats, ternary refusal by name, the
  `<=` row check, and the bounded streaming read. Pins section 3.
- `qwen4_qsa_test` - mean-pool before norm before RoPE, the rectified head score, top-512 with
  ties, the 40 MiB-a-layer cache formula. Pins traits 6, 7, 8 and 9.
- `qwen4_qsa_gpu_test` - device selection equals the host oracle in the same ascending order.
- `qwen4_attend_mask_test` - the sparse mask against dense `attend()` with an empty selection,
  and against a double reference. Portability: the mask kernel agrees to 1.2e-7 (P07 52-53).
- `dev/tests/arch/registry_parity_test.py` - the family rows agree across the registry tables.

## 6. Forbidden

- No constant from the 2560-wide Qwen3.8-Flash-Next sibling: no 2560 embedding, 160-wide PLE
  head, 320,001,536 rows, 90-byte rows, or 48 blocks. `FACTS.md` is the only source for this
  file's shape.
- No borrowed sibling kernels. The inherited `ple_reader`, `idx_pool_kernel`, `gr.cu` and the
  Flash-Next MTP code are not this model; their constants load and answer and are still wrong
  (owner decision, `HANDOFF.md` 22-28).
- No edit to the Qwen3.6, Flint or Inkling 2 unit, defaults, tests or registry row.
- No lowering of the context. 131072 is the shipped run (`dev/AGENTS.md`); 1M is capability,
  not target, on this 8 GB card.
- No q4_0 KV change without an owner order. q8_0 and fp16 are opt-in, per run.
- No new resident copy of the n-gram table, in RAM or VRAM.

## 7. Definition of done, and where status lives

A change is done when all of these are true:

1. The engine builds (`cmake --build build-hyper --config Release --target hyper`) and the fast
   lane passes; a GPU change also passes its hardware test and names the card it needs.
2. The change ships a test that fails when it is reverted, in this container or the shared
   battery, and no other arch's test was edited.
3. A behaviour change has a same-binary A/B on the archived prompt if it claims speed, with the
   engine clock and one variable.
4. The docs that state the fact are updated in the same session: this page, `ARCHITECTURE.md`,
   `dev/docs/models/qwen4.md` or the status page.

Status lives in `RAW/plan/qwen4-2026-12-04/STATUS.md`. Phases and the dispatcher contract live in
`ROADMAP.md`; the file's numbers live in `FACTS.md`; measured speed lives in
`PERF-HOST-BUDGET.md` and `PERF-EXPERT-CEILING.md`. Do not invent a number that is not in one of
those, and do not copy a number from another arch.
