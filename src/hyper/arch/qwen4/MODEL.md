# Qwen4 35B-A3B: the model this engine runs

The architecture reference for `dev/src/hyper/arch/qwen4/`. Every fact below was read from the
shipped file or from this engine's source; nothing is recalled. Read this before optimizing or
porting anything in this unit: the numbers decide what is fast and what is impossible.

Sources, all read on 2026-12-08:
`Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf` metadata and tensor table,
`model/qwen4_layout.hpp` (the reader and its refusals), `qwen4.hpp` (the tensor map), `model/` (the block graph: `qwen4.cpp`, `block.cpp`,
`attend.cpp`, `loader.cpp`), `attention/qwen4_qsa.hpp`, `gdn/qwen4_gdn.hpp`,
`hyper_connections/qwen4_hc.hpp`, `ple/qwen4_ple.hpp`, `drafter/qwen4_mtp.hpp`.

## 1. Identity

| fact | value |
| --- | --- |
| name | Qwen4-35B-A3B |
| publisher | Unsloth, `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF` |
| quant | UD-Q4_K_M, `general.file_type 15`, `general.size_label 256x23B` |
| architecture string | `qwen4exp` |
| licence | apache-2.0 |
| shards | 2: 23,664,328,800 B + 11,520,258,240 B |
| tensors | 912 in the model, 334 in `mmproj-BF16.gguf` |
| weight bytes | 35,166,719,296 B = 32.76 GiB, plus the projector 0.88 GB |
| alignment | 32 |
| tokenizer | `gpt2` BPE, `qwen4` pre, vocab 248,320, eos 248,046, bos none |
| sampling in the file | temp 1.0, top_k 20, top_p 0.95 |

`split.no` is 1, `split.count` 2: `-00001` holds 911 tensors, `-00002` holds exactly one,
`per_layer_token_embd.weight`. That one tensor is 10.73 GiB, a third of the model.

## 2. Global parameters

Read and checked by `read_qwen4_shape()`. A file that differs on any of them is refused by name.

| key | value | meaning |
| --- | --- | --- |
| `block_count` | 41 | 40 trunk blocks + block 40 |
| `nextn_predict_layers` | 1 | block 40 is the MTP head |
| `context_length` | 1048576 | a file property, never the run's context |
| `embedding_length` | 2048 | hidden width |
| `attention.head_count` | 16 | Q heads |
| `attention.head_count_kv` | 2 | KV heads, so GQA 8:1 |
| `attention.key_length` | 256 | per head |
| `attention.value_length` | 256 | per head |
| `rope.dimension_count` | 64 | of 256 |
| `rope.dimension_sections` | 11, 11, 10, 0 | mRoPE |
| `rope.freq_base` | 1e7 | |
| `attention.layer_norm_rms_epsilon` | 1e-6 | |
| `expert_count` | 256 | routed experts a block |
| `expert_used_count` | 8 | routed a token |
| `expert_feed_forward_length` | 512 | an expert's width |
| `expert_shared_feed_forward_length` | 512 | the shared expert's width |
| `attention.indexer.head_count` | 4 | QSA indexer heads |
| `attention.indexer.key_length` | 128 | indexer key width |
| `attention.indexer.top_k` | 2048 | context tokens the indexer keeps |
| `hyper_connection.count` | 4 | residual streams |
| `hyper_connection.low_rank` | 256 | |
| `full_attention_interval` | 4 | a summary; the split itself is `recurrent_layers` |
| `ssm.conv_kernel` | 4 | GDN short convolution |
| `ssm.state_size` | 128 | a GDN head's state |
| `ssm.group_count` | 16 | GDN q/k groups |
| `ssm.time_step_rank` | 32 | GDN value heads |
| `ssm.inner_size` | 4096 | GDN value width |
| `ple.layers` | [1] | the PLE feeds block 1 |
| `ple.ngram_size` | 3 | |
| `ple.heads_per_ngram` | 8 | |
| `ple.conv_kernel` | 4 | |
| `ple.eos_token_id` | 248044 | |
| `ple.image_token_id` | 248056 | |
| `embedding_length_per_layer_input` | 128 | one PLE row |

## 3. Block layout

41 blocks. 30 gated-delta-net blocks, 11 full-attention blocks, and block 40, which is both the
last attention block and the MTP head. The file states the split explicitly in
`attention.recurrent_layers`; `compress_ratios` is 4 on each attention block and 0 elsewhere.

```
block  0  GDN
block  1  GDN     <- the PLE row for block 1 is added here
block  2  GDN
block  3  QSA attention   (compress 4)
...      one QSA block every 4th block
block 39  QSA attention
block 40  QSA attention + nextn/MTP head   (outside the trunk loop)
```

A full-attention block is `i % 4 == 3` or `i == 40`; everything else is GDN. `n_layer` is 40,
`n_recurrent` 30, `n_attn` 11 including block 40.

## 4. Tensors of one block

Shapes are GGUF order, `[columns, rows]`; a 3-D expert tensor adds the expert axis.

### GDN block (30 of them)

| tensor | shape | type | bytes |
| --- | --- | --- | --- |
| `attn_qkv_gate.weight` | 2048 x 12288 | Q8_0 | 26.74 MB |
| `ssm_beta_alpha.weight` | 2048 x 64 | Q8_0 | 139 KB |
| `ssm_conv1d.weight` | 4 x 8192 | F32 | 131 KB |
| `ssm_dt.bias` | 32 | F32 | 128 B |
| `ssm_a` | 32 | F32 | 128 B |
| `ssm_norm.weight` | 128 | F32 | 512 B |
| `ssm_out.weight` | 4096 x 2048 | Q8_0 | 8.91 MB |
| `hc_attn_norm.weight` | 8192 | F32 | 32.8 KB |
| `hc_attn_up.weight` | 256 x 8192 | Q8_0 | 2.23 MB |
| `hc_attn_down_inject.weight` | 8192 x 260 | Q8_0 | 2.26 MB |
| `hc_ffn_norm.weight` | 8192 | F32 | 32.8 KB |
| `hc_ffn_up.weight` | 256 x 8192 | Q8_0 | 2.23 MB |
| `hc_ffn_down_inject.weight` | 8192 x 260 | Q8_0 | 2.26 MB |
| `ffn_gate_inp.weight` | 2048 x 256 | F32 | 2.10 MB |
| `ffn_gate_inp_shexp.weight` | 2048 | F32 | 8.2 KB |
| `ffn_gate_exps.weight` | 2048 x 512 x 256 | IQ4_XS | 142.61 MB |
| `ffn_up_exps.weight` | 2048 x 512 x 256 | IQ4_XS | 142.61 MB |
| `ffn_down_exps.weight` | 512 x 2048 x 256 | Q5_K | 184.55 MB |
| `ffn_gate_shexp.weight` | 2048 x 512 | Q8_0 | 1.11 MB |
| `ffn_up_shexp.weight` | 2048 x 512 | Q8_0 | 1.11 MB |
| `ffn_down_shexp.weight` | 512 x 2048 | Q8_0 | 1.11 MB |

Dense 48.08 MiB, all 256 experts 448.00 MiB.

### Attention block (10 trunk + block 40 differs, see below)

| tensor | shape | type | bytes |
| --- | --- | --- | --- |
| `attn_q.weight` | 2048 x 8192 | Q8_0 | 17.83 MB |
| `attn_k.weight` | 2048 x 512 | Q8_0 | 1.11 MB |
| `attn_v.weight` | 2048 x 512 | Q8_0 | 1.11 MB |
| `attn_output.weight` | 4096 x 2048 | Q8_0 | 8.91 MB |
| `attn_q_norm.weight` | 256 | F32 | 1 KB |
| `attn_k_norm.weight` | 256 | F32 | 1 KB |
| `indexer.q_proj.weight` | 2048 x 512 | BF16 | 2.10 MB |
| `indexer.k_proj.weight` | 2048 x 128 | BF16 | 524 KB |
| `indexer.q_norm.weight` | 128 | F32 | 512 B |
| `indexer.k_norm.weight` | 128 | F32 | 512 B |
| hyper-connection and FFN tensors | as the GDN block | | |

Dense 43.95 MiB, all 256 experts 448.00 MiB.

`attn_q` is `[q 256 | gate 256]` per head, 16 heads, 8192 wide: head `h` is q at `h*512 + 0..255`
and its output gate at `h*512 + 256..511`. The gate is `sigmoid`, applied at stride 512.

### Block 40 (MTP)

Everything above, in Q5_K rather than Q8_0, plus six `nextn.*` tensors:

| tensor | shape | type | bytes |
| --- | --- | --- | --- |
| `nextn.eh_proj.weight` | 4096 x 2048 | Q5_K | 5.77 MB |
| `nextn.enorm.weight` | 2048 | F32 | 8.2 KB |
| `nextn.hnorm.weight` | 8192 | F32 | 32.8 KB |
| `nextn.hc_head_up.weight` | 256 x 8192 | Q5_K | 1.44 MB |
| `nextn.hc_head_down.weight` | 8192 x 256 | Q5_K | 1.44 MB |
| `nextn.hc_head_norm.weight` | 8192 | F32 | 32.8 KB |

Dense 38.37 MiB, all 256 experts 528.00 MiB. The whole block is 566.4 MiB, which is why loading
the drafter takes room from the expert cache.

### Whole-model and global tensors

| tensor | shape | type | bytes |
| --- | --- | --- | --- |
| `token_embd.weight` | 2048 x 248320 | Q5_K | 349.63 MB |
| `output.weight` | 2048 x 248320 | Q8_0 | 540.34 MB |
| `output_hc_norm.weight` | 8192 | F32 | 32.8 KB |
| `output_hc_up.weight` | 256 x 8192 | Q8_0 | 2.23 MB |
| `output_hc_down.weight` | 8192 x 256 | Q8_0 | 2.23 MB |
| `per_layer_token_embd.weight` | 128 x 160003584 | IQ4_NL | 11.52 GB |

Dense trunk total 1,922.16 MiB; global dense 853.03 MiB; routed experts 19.28 GiB; PLE 10.73 GiB.

There is no `attn_norm`, no `post_attention_norm`, no `output_norm`. The norm before every branch
is the hyper-connection norm; the final norm is the four-stream `output_hc_norm`.

## 5. The graph of one block

```
X (4 streams, 8192 wide = 4 x 2048)
  h_norm = hc_xxx_norm(X)                          RMS norm over the 4 pre-mixed streams
  h      = collapse(h_norm)                        mean over 4 streams of sigmoid(G[s]) * Xh[s]
  --- branch ---
  GDN block:  qkv_gate -> conv1d(4) -> decay/update -> ssm_norm -> ssm_out -> sigmoid(z) gate
  QSA block:  q_norm -> rope -> indexer select -> sparse attention -> sigmoid(z) gate
  ---
  X = re_attach(X, h)                              X + b*h, b = 2*sigmoid(z/4), one b a stream
  h_norm = hc_ffn_norm(X)
  h      = collapse(h_norm)
  MoE:  route 8 of 256 -> gate/up -> SiLU -> down -> weighted sum
        plus the shared expert: gate/up -> SiLU -> down, scaled by sigmoid(ffn_gate_inp_shexp)
  X = re_attach(X, h)
```

Block 1 adds its PLE row to the branch input before the block runs. Block 40 runs the same graph
with its own attention and its own experts, outside the trunk loop.

Exact rules that break the model silently if changed are in `AGENTS.md` section 2. The short list:
GDN gate is `sigmoid(z)` and not SiLU; `ssm_a` is already `-exp(A_log)`; the hc gamma is stored
folded as `1 + w`; QSA pools block keys before norm and before RoPE; the QSA score is an unweighted
rectified sum; block 40 never enters the trunk loop.

## 6. MoE routing

`ffn_gate_inp.weight` is 2048 x 256 in F32. Softmax over all 256 scores, take the 8 largest,
renormalise to sum 1. The delete-the-max search in `qwen4::route_experts()` is the reference and
the sorted 8-element form is the fast path; both keep the lower expert id on a tie. The shared
expert is a separate 512-wide MLP gated by `sigmoid(ffn_gate_inp_shexp . h)`.

Expert intermediates are 512 wide, so one expert is 3 x 2048 x 512 MACs and 1.75 MiB in this
quant. Eight of 256 is 1/32 of the file's expert bytes and 50.3 M MACs a block.

## 7. QSA: the sparse attention

Full-attention blocks only. 16 Q heads, 2 KV heads, head 256, RoPE 64 dims with mRoPE sections
11/11/10/0 at base 1e7. GQA is 8 query heads a KV head.

The indexer is separate and cheaper: 4 heads of width 128, BF16 projections, one raw key a token
and one pooled key a 4-token block, rotated at the block's first position. A block's score is
`(1/sqrt(128)) * sum_h ReLU(q_idx[h] . kbar_b)`; no softmax, no learned weight, no output
projection. The top 512 complete blocks (2,048 tokens) are kept plus the trailing incomplete
block. Below 2,049 positions every block is selected, which is why an indexer bug hides on short
prompts.

Every KV format has both attention arms: a sparse mask kernel and a tiled flash
kernel, the silent arm and the split arm, over q4_0, q8_0 and f16
(`attention/qwen4_attend_mask.cu` and `attention/qwen4_attend_flash.cuh`). Above
the 2,048-token budget the engine runs the sparse arm for the run's format; no
format is refused for lacking a sparse kernel. The indexer cache keeps one raw
key a token and one pooled key a 4-token block, a layer, and belongs to a saved
conversation.

## 8. GDN: the 30 delta-net blocks

`attn_qkv_gate` is 2048 x 12288: q 2048, k 2048, v 4096, and the gate z 4096 as the last columns.
32 value heads of width 128, 16 q/k groups, `ssm_a` of 32 values already negated and
exponentiated, a depth-4 causal convolution, and an RMS norm per head before `ssm_out` (4096 x
2048). The output is `sigmoid(z)` times the value, never SiLU. The state is 32 heads x 128 x 128.

## 9. Hyper-connections

Four residual streams of 2048. A branch sees the mean of the four streams, weighted by a sigmoid
of its own gate row; the branch output is written back to all four with a per-stream scale
`b = 2*sigmoid(z/4)`. Both the collapse and the re-attach are scaled by 1/4, and the carry is
identity: there is no cross-stream matrix. The norm's 8192 values are the four streams laid end to
end, and the stored gamma is folded as `1 + w`, so the stored value is the multiplier.

## 10. PLE: the 20B-lookup table

`per_layer_token_embd.weight` is 160,003,584 rows x 128 values, IQ4_NL, 72 B a row, 11.52 GB. It is
shard 2 in full. The table is split into 16 heads with their own offsets and row counts; the
n-gram (size 3, 8 heads an n-gram) picks 16 rows a token, 1,152 useful bytes. The rows are combined
by three `layer_multipliers`, passed through a depth-4 conv and three norms, and added to block 1.

The table is model weights read through a read-only mapping. It is never uploaded to VRAM, never
held whole in private RAM, and never dropped. A token asks for 16 rows of 72 bytes, one per head
offset, so no two rows share a 4,096-byte page: 9.6 pages a token, about 39 KiB fetched for 1,152
usable bytes. Warm, that is a memcpy under 0.2 ms; cold, a page was measured at 197 us and the
gather runs on the compute thread, which is the only case where it matters (up to ~1.9 ms a token).

The `PLE io: ...` line is one window's own delta: tokens, bytes, B/token, page reads, hits and misses all
cover the same span, and the window closes where those counters are taken (every 64 decode tokens, or once a
prompt call). The `ple: ... B/token` request line divides that same reader byte count by the request's tokens;
both are bytes, never a clock. The old form printed cumulative counters beside a per-window byte count and a
request wall under an `ms/token` label; neither is a PLE cost, and both are gone.

## 11. MTP head

Block 40 is a full attention block with its own experts and six `nextn.*` tensors. Its input is
`concat(eh_proj(h_trunk), enorm/hnorm(x_next))`: the trunk's pre-final-mixer four-stream residual
and the next token's embedding, projected back to 2048. Its four-stream residual is decoded by the
same final mixer, whose output feeds `output.weight`. Depth 2 is the shipped arm; a guess pays a
router fence of 3.5-4 ms.

## 12. Bytes and arithmetic per token (derived from the file)

Arithmetic over the tensor table, not a measurement. It is what the engine has to move.

| stream | bytes per token |
| --- | --- |
| dense trunk weights | 1,922.16 MiB |
| global dense, `output.weight` 540.34 MB the largest | 853.03 MiB |
| routed experts, 8 of 256, 40 trunk blocks, all miss | 600.50 MiB |
| MTP block, one expert | 2.06 MiB |
| **total, every expert missing** | **3,377.75 MiB** |
| same, KV q4_0 at 131,072 | + 792.0 MiB resident, +6,336 B a token (576 B x 11 QSA layers) |
| indexer cache at 131,072, q4_0 (11 layers: 72 raw + 18 pooled) | 123.75 MiB resident, +990 B a token (q8_0 233.75 MiB / 1,870; f16 440 MiB / 3,520) |

Compute is not the constraint: about 2.92 GMAC = 5.83 GFLOP a token at 8 experts, which is a few
percent of the card's throughput at any rate above 30 t/s. The engine is byte-bound:

| rate | aggregate bytes/s, all experts missing | with 91.5 percent expert hit in VRAM |
| --- | --- | --- |
| 56 t/s | 199.8 GB/s (45 percent of peak) | 166 GB/s |
| 100 t/s | 354.2 GB/s (79 percent of peak) | 295 GB/s |
| 200 t/s | 708.4 GB/s (158 percent of peak) | 590 GB/s |

The card is an RTX 3070 Ti Laptop: 46 SMs, 8 GB on a 256-bit bus, 448 GB/s peak.
That puts three roofs on the table: 126 t/s if every expert misses, 151 t/s at
the current 91.5 percent hit, and 154 t/s from the dense stream alone. Today's
56 t/s is 44 percent of the attainable roof, so the first wins are latency and
avoidable traffic, not bandwidth: a run at 100 t/s would already sit at 79
percent of peak DRAM, and would need acceptance and hit rate to rise with it.

Three consequences, and they order the whole optimization program:

1. **The dense stream is the floor.** 2.78 GiB a token is read whether or not an
   expert misses. At 56 t/s it is 158 GB/s. Improving the expert cache alone
   cannot pass it, and it caps the engine near 154 t/s.
2. **The LM head is 19 percent of that floor.** `output.weight` is 540 MB read in
   full for every token. Scoring fewer rows, or a cheaper head, moves more than
   any kernel tweak.
3. **MTP multiplies throughput without multiplying the dense stream**, because
   the guesses share the pass they were made from. Acceptance is therefore a
   first-class speed lever, not a quality knob.

The expert cache is 8.5 percent of the 10,240 expert-block slots after the 1,302 -> 873 trim, so
the RAM-side expert traffic is around 550 MiB a token, 31 GB/s at 56 t/s; that is the term that
competes with the OS page cache for the PLE table.

## 13. Quant map

| type | tensors | bytes | where |
| --- | --- | --- | --- |
| IQ4_NL | 1 | 10.73 GiB | the PLE table |
| Q5_K | 66 | 9.12 GiB | expert down, block 40, embeddings |
| Q4_K | 48 | 6.75 GiB | (other shards' expert rows) |
| Q8_0 | 413 | 2.24 GiB | attention, GDN, hc, shared experts, head |
| IQ4_XS | 16 | 2.13 GiB | expert gate/up |
| Q6_K | 8 | 1.64 GiB | |
| BF16 | 134 | 0.89 GiB | indexer projections |
| F32 | 559 | 0.11 GiB | norms, gates, `ssm_a` |
| F16 | 1 | 40 B | |

The engine must run every published file for this model, not only this quant. `SUPPORT.md` is the
claim of record; a type is never removed or narrowed.

## 14. What "correct" means here

A run is correct when the same prompt gives the same first tokens at the same sampling settings,
the stream ends with a stop token, and the answer is on topic. The traps that produce fluent wrong
text, and their tests, are listed in `AGENTS.md` section 2 and section 5. A speed change is only
accepted after that list still passes.
