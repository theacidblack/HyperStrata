# Qwen4 35B-A3B

Back to [MODELS.md](../MODELS.md).

Qwen4 35B-A3B is the project's primary model from 2026-12-04 (owner order, `ROADMAP.md` 8-10). It is the
fourth arch, `qwen4exp`, and the fourth unit in the engine. It is a hybrid: 30 gated delta net blocks, 10
dense-attention blocks that are Qwen Sparse Attention, the per-layer n-gram table (model weights)
streamed from NVMe, four residual streams in place of every layer norm, and an 11th attention block
used as the MTP drafter.

Every number below is from the file header and tensor table read on 2026-12-04 (`FACTS.md`), a repo path,
or a cited URL. Shapes are written in GGUF order, `ne0 x ne1`, which is the file's own order and the
reverse of PyTorch's. `blk.N` means decoder block N.

## Identity

| file | bytes | GiB | contents |
| --- | ---: | ---: | --- |
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,664,328,800 | 22.04 | trunk, embeddings, output head, hyper-connection mixers; 911 tensors (`R-F-VISION.md` 7) |
| `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11,520,258,240 | 10.73 | `per_layer_token_embd.weight` only; 1 tensor |
| both | 35,184,587,040 | 32.77 | split GGUF, 2 shards (`FACTS.md` 9-11) |

- Arch string `general.architecture = qwen4exp`. The engine must accept exactly that string (`FACTS.md` 12).
- Tensor count: the `FACTS.md` header line says 914 tensors over the two shards. The per-block inventory in
  section 3 of this page sums to 912, and `R-F-VISION.md` 7 records `split.tensors.count` 912 with 911+1
  enumerated. The 912 is the count the tensor table supports; the 914 header line is unverified and stays
  PENDING.
- Quant: one dynamic file, `UD-Q4_K_M` (Unsloth Dynamic). `general.file_type` is not recorded in the sources
  read, so the profile is named, not the enum. Types in the tensor table: IQ4_XS, IQ4_NL, Q5_K, Q6_K, Q8_0,
  BF16, F16, F32 (`FACTS.md` 74-148; `R-A-ARCH.md` 176-178). The file is mixed by band: layers 0..7 are
  IQ4_XS/Q5_K, 8..31 Q4_K/Q6_K, 32..40 Q5_K (`PERF-EXPERT-CEILING.md` 5).
- Publisher: Unsloth produced the GGUF (`UD` naming, `R-A-ARCH.md` 34-35, 472-475); the base checkpoint is
  `Qwen/Qwen4-35B-A3B` (`R-A-ARCH.md` 34). Licence: PENDING, not read in the sources for this page.
  Release date: PENDING, not sourced here.
- Parameter labels: the file name states 35B total and 3B active. `general.size_label` is `256x23B`
  (`FACTS.md` 13), recorded verbatim and not interpreted. The router routes 8 of 256 experts plus one shared
  expert of width 512 on every block (`FACTS.md` 29-32).
- The 41-blocks-by-256-experts layout is 10,496 expert slots; the model card calls the PLE n-gram table the
  "n-gram embedding" (about 20B parameters) and says it offloads to SSD (`FACTS.md` 160-162).

## Architecture

41 blocks. 30 are gated delta nets, 10 are trunk QSA attention, and block 40 is the MTP QSA block
(`FACTS.md` 67-72; `R-A-ARCH.md` 52-66).

- `qwen4exp.attention.recurrent_layers` has 41 values, true on the 30 delta nets and false on
  3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40.
- `qwen4exp.attention.compress_ratios` has 41 values, 4 on those 11 attention layers and 0 on the 30 delta
  nets (`FACTS.md` 41).
- `qwen4exp.full_attention_interval` 4. The attention layers are every fourth block starting at 3, so the
  key agrees with the array for the trunk; the array is the authority, not the interval.
- The main forward is 40 blocks plus the final hyper-connection head, not 41 blocks. Block 40 is not in the
  trunk (`R-A-ARCH.md` 54-57; `qwen4.cpp` 89-91, 882-885).

### Per-block table

| block | type | compress ratio | tensors carried |
| ---: | --- | ---: | --- |
| 0 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 1 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 + PLE 6 = 27 |
| 2 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 3 | QSA attention | 4 | QSA 6 + indexer 4 + MoE 8 + HC 6 = 24 |
| 4 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 5 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 6 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 7 | QSA attention | 4 | QSA 6 + indexer 4 + MoE 8 + HC 6 = 24 |
| 8 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 9 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 10 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 11 | QSA attention | 4 | QSA 6 + indexer 4 + MoE 8 + HC 6 = 24 |
| 12 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 13 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 14 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 15 | QSA attention | 4 | QSA 6 + indexer 4 + MoE 8 + HC 6 = 24 |
| 16 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 17 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 18 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 19 | QSA attention | 4 | QSA 6 + indexer 4 + MoE 8 + HC 6 = 24 |
| 20 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 21 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 22 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 23 | QSA attention | 4 | QSA 6 + indexer 4 + MoE 8 + HC 6 = 24 |
| 24 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 25 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 26 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 27 | QSA attention | 4 | QSA 6 + indexer 4 + MoE 8 + HC 6 = 24 |
| 28 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 29 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 30 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 31 | QSA attention | 4 | QSA 6 + indexer 4 + MoE 8 + HC 6 = 24 |
| 32 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 33 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 34 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 35 | QSA attention | 4 | QSA 6 + indexer 4 + MoE 8 + HC 6 = 24 |
| 36 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 37 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 38 | gated delta net | 0 | GDN 7 + MoE 8 + HC 6 = 21 |
| 39 | QSA attention | 4 | QSA 6 + indexer 4 + MoE 8 + HC 6 = 24 |
| 40 | QSA attention, MTP | 4 | QSA 6 + indexer 4 + MoE 8 + HC 6 + nextn 6 = 30 |

### The five per-block sets

Gated delta net set (30 blocks, `FACTS.md` 76-100):

| tensor | shape | type |
| --- | --- | --- |
| `attn_qkv_gate.weight` | [2048, 12288] | Q8_0 |
| `ssm_conv1d.weight` | [4, 8192] | F32 |
| `ssm_beta_alpha.weight` | [2048, 64] | Q8_0 |
| `ssm_a` | [32] | F32 |
| `ssm_dt.bias` | [32] | F32 |
| `ssm_norm.weight` | [128] | F32 |
| `ssm_out.weight` | [4096, 2048] | Q8_0 |

QSA attention set (10 trunk blocks plus block 40, `FACTS.md` 104-115):

| tensor | shape | type |
| --- | --- | --- |
| `attn_q.weight` | [2048, 8192] | Q8_0 |
| `attn_k.weight` | [2048, 512] | Q8_0 |
| `attn_v.weight` | [2048, 512] | Q8_0 |
| `attn_output.weight` | [4096, 2048] | Q8_0 |
| `attn_q_norm.weight` | [256] | F32 |
| `attn_k_norm.weight` | [256] | F32 |

Indexer set (the same 11 blocks, `FACTS.md` 111-114):

| tensor | shape | type |
| --- | --- | --- |
| `indexer.q_proj.weight` | [2048, 512] | BF16 |
| `indexer.k_proj.weight` | [2048, 128] | BF16 |
| `indexer.q_norm.weight` | [128] | F32 |
| `indexer.k_norm.weight` | [128] | F32 |

MoE set and hyper-connection set (all 41 blocks, `FACTS.md` 79-99):

| tensor | shape | type |
| --- | --- | --- |
| `ffn_gate_inp.weight` | [2048, 256] | F32 |
| `ffn_gate_inp_shexp.weight` | [2048] | F32 |
| `ffn_gate_exps.weight` | [2048, 512, 256] | IQ4_XS |
| `ffn_up_exps.weight` | [2048, 512, 256] | IQ4_XS |
| `ffn_down_exps.weight` | [512, 2048, 256] | Q5_K |
| `ffn_gate_shexp.weight` | [2048, 512] | Q8_0 |
| `ffn_up_shexp.weight` | [2048, 512] | Q8_0 |
| `ffn_down_shexp.weight` | [512, 2048] | Q8_0 |
| `hc_attn_norm.weight` | [8192] | F32 |
| `hc_attn_up.weight` | [256, 8192] | Q8_0 |
| `hc_attn_down_inject.weight` | [8192, 260] | Q8_0 |
| `hc_ffn_norm.weight` | [8192] | F32 |
| `hc_ffn_up.weight` | [256, 8192] | Q8_0 |
| `hc_ffn_down_inject.weight` | [8192, 260] | Q8_0 |

MTP extra set (block 40 only, `FACTS.md` 120-125):

| tensor | shape | type |
| --- | --- | --- |
| `nextn.eh_proj.weight` | [4096, 2048] | Q5_K |
| `nextn.enorm.weight` | [2048] | F32 |
| `nextn.hnorm.weight` | [8192] | F32 |
| `nextn.hc_head_up.weight` | [256, 8192] | Q5_K |
| `nextn.hc_head_down.weight` | [8192, 256] | Q5_K |
| `nextn.hc_head_norm.weight` | [8192] | F32 |

### Geometry

| key | value |
| --- | --- |
| `block_count` | 41 |
| `context_length` | 1,048,576 |
| `embedding_length` | 2048 |
| `attention.head_count` | 16 |
| `attention.head_count_kv` | 2 |
| `attention.key_length` | 256 |
| `attention.value_length` | 256 |
| `rope.dimension_count` | 64 |
| `rope.dimension_sections` | [11, 11, 10, 0] |
| `rope.freq_base` | 10000000.0 |
| `attention.layer_norm_rms_epsilon` | 1e-06 |
| `expert_count` | 256 |
| `expert_used_count` | 8 |
| `expert_feed_forward_length` | 512 |
| `expert_shared_feed_forward_length` | 512 |
| `nextn_predict_layers` | 1 |
| `ssm.conv_kernel` | 4 |
| `ssm.state_size` | 128 |
| `ssm.group_count` | 16 |
| `ssm.time_step_rank` | 32 |
| `ssm.inner_size` | 4096 |
| `hyper_connection.count` | 4 |
| `hyper_connection.low_rank` | 256 |
| `attention.indexer.head_count` | 4 |
| `attention.indexer.key_length` | 128 |
| `attention.indexer.top_k` | 2048 |
| `ple.layers` | [1] |
| `ple.ngram_size` | 3 |
| `ple.heads_per_ngram` | 8 |
| `ple.conv_kernel` | 4 |
| `ple.eos_token_id` | 248044 |
| `ple.image_token_id` | 248056 |
| `embedding_length_per_layer_input` | 128 |

(GGUF keys above are `qwen4exp.`-prefixed; read from `FACTS.md` 17-63.)

- Delta net geometry derived from the keys: 16 key heads and 32 value heads of state width 128, inner 4096,
  conv 8192 channels. 2048 + 2048 + 4096 + 4096 = 12,288, which is the width of `attn_qkv_gate.weight`
  (`R-A-ARCH.md` 82-114; `qwen4.cpp` 85-88).
- Attention geometry: 16 query heads of 256 over 2 KV heads of 256, group size 8, scale 1/16, head width
  256 (`R-A-ARCH.md` 254-266).
- RoPE: partial 64 of 256 rotated values, 32 pairs, base 1e7, sections 11 temporal / 11 height / 10 width /
  0 extra assigned in a repeating t,h,w cycle. For text all axes carry the same position, so it reduces to
  plain partial RoPE on 32 pairs; the split matters only for images (`R-A-ARCH.md` 268-300).
- No RoPE on the 30 delta-net layers; the 4-tap convolution and the delta state carry order
  (`R-A-ARCH.md` 652-656).
- Hyper-connections: 4 streams of 2048, rank 256, replacing every layer norm and the output norm
  (`R-B-HC.md` 23-100).
- Indexer: 4 query heads of 128 over one shared 128-wide key head, top_k 2048 tokens, compression 4, so 512
  blocks (`R-A-ARCH.md` 313-397; `FACTS.md` 44-46).
- Delta-net state cost: 32 x 128 x 128 floats = 524,288 floats = 2 MiB a layer, 60 MiB for 30, plus
  3 x 8192 floats of conv history a layer (2.8 MiB total). Computed, not measured (`R-A-ARCH.md` 212-214).
- Activation: SwiGLU in the MoE, SiLU in the conv and the gate path; the delta-net output gate is sigmoid
  (section 4). Norm: RMS, eps 1e-6, grouped per stream for the hyper-connections.

## Confirmed against the reference implementations

The model's own config and two independent implementations that accept the same GGUF agree on the
following. Each is a property of the model, not a local choice, and each produces fluent wrong
output if a port gets it wrong.

- Router: softmax over all 256 experts, take the top 8, then divide the eight weights by their sum
  so they add to one. There is no expert bias and no bias term to subtract.
- Shared expert: a separate scalar gate, `sigmoid(ffn_gate_inp_shexp . x)`, multiplies the shared
  expert's output before it joins the routed sum.
- PLE hash: for each head, `mixed` is the 64-bit XOR of `token * multiplier` over the n-gram
  (bigram for heads 0-7, trigram for heads 8-15), and the row is `mixed % head_vocab + head_offset`.
  The arithmetic wraps at 64 bits. The three multipliers and the 16 head ranges are stored in the
  file; the multipliers are 13-digit odd values and must not be truncated to 32 bits. An EOS at t-1
  replaces both t-1 and t-2, so both read as EOS.
- PLE convolution: depthwise, kernel 4 with dilation 3, taps at offsets 0, 3, 6, 9. One RMS norm
  per hyper-connection stream, not one over the joined 8192-wide vector. The block output is the
  gated value plus `silu` of the convolved, normed gated value, `v + silu(norm(conv(v)))`.
- Indexer: keys are mean-pooled over the compression ratio of 4 before RMSNorm and before RoPE, and
  the pooled key is rotated at the block's first position. The score is the unweighted rectified
  sum: per-head dot, ReLU, sum over the 4 heads. Selection keeps the top 512 complete blocks plus
  the trailing partial block. Query and pooled key rotate with the NEOX pairing `(p, p + rotary/2)`,
  not `(2p, 2p+1)`; the engine's extra `1/sqrt(128)` is uniform and cannot reorder a selection.

## Full tensor inventory

Every tensor in the file, grouped by role, with the instance count and the bytes of one instance computed
from the shape and the nominal block size of the type (Q8_0 34 B / 32 values, Q5_K 176 B / 256, Q6_K
210 B / 256, IQ4_XS 136 B / 256, IQ4_NL 18 B / 32, BF16 and F16 2 B, F32 4 B). Bytes are derived, not
read from the shard headers.

| group | tensor | shape | type | count | bytes each |
| --- | --- | --- | --- | ---: | ---: |
| global | `token_embd.weight` | [2048, 248320] | Q5_K | 1 | 349,634,560 |
| global | `output.weight` | [2048, 248320] | Q8_0 | 1 | 540,344,320 |
| global | `output_hc_up.weight` | [256, 8192] | Q8_0 | 1 | 2,228,224 |
| global | `output_hc_down.weight` | [8192, 256] | Q8_0 | 1 | 2,228,224 |
| global | `output_hc_norm.weight` | [8192] | F32 | 1 | 32,768 |
| global | `per_layer_token_embd.weight` | [128, 160003584] | IQ4_NL | 1 | 11,520,258,048 |
| hyper-connection | `hc_attn_norm.weight` | [8192] | F32 | 41 | 32,768 |
| hyper-connection | `hc_attn_up.weight` | [256, 8192] | Q8_0 | 41 | 2,228,224 |
| hyper-connection | `hc_attn_down_inject.weight` | [8192, 260] | Q8_0 | 41 | 2,263,040 |
| hyper-connection | `hc_ffn_norm.weight` | [8192] | F32 | 41 | 32,768 |
| hyper-connection | `hc_ffn_up.weight` | [256, 8192] | Q8_0 | 41 | 2,228,224 |
| hyper-connection | `hc_ffn_down_inject.weight` | [8192, 260] | Q8_0 | 41 | 2,263,040 |
| router | `ffn_gate_inp.weight` | [2048, 256] | F32 | 41 | 2,097,152 |
| router | `ffn_gate_inp_shexp.weight` | [2048] | F32 | 41 | 8,192 |
| experts | `ffn_gate_exps.weight` | [2048, 512, 256] | IQ4_XS | 41 | 142,606,336 |
| experts | `ffn_up_exps.weight` | [2048, 512, 256] | IQ4_XS | 41 | 142,606,336 |
| experts | `ffn_down_exps.weight` | [512, 2048, 256] | Q5_K | 41 | 184,549,376 |
| shared expert | `ffn_gate_shexp.weight` | [2048, 512] | Q8_0 | 41 | 1,114,112 |
| shared expert | `ffn_up_shexp.weight` | [2048, 512] | Q8_0 | 41 | 1,114,112 |
| shared expert | `ffn_down_shexp.weight` | [512, 2048] | Q8_0 | 41 | 1,114,112 |
| delta net | `attn_qkv_gate.weight` | [2048, 12288] | Q8_0 | 30 | 26,738,688 |
| delta net | `ssm_conv1d.weight` | [4, 8192] | F32 | 30 | 131,072 |
| delta net | `ssm_beta_alpha.weight` | [2048, 64] | Q8_0 | 30 | 139,264 |
| delta net | `ssm_a` | [32] | F32 | 30 | 128 |
| delta net | `ssm_dt.bias` | [32] | F32 | 30 | 128 |
| delta net | `ssm_norm.weight` | [128] | F32 | 30 | 512 |
| delta net | `ssm_out.weight` | [4096, 2048] | Q8_0 | 30 | 8,912,896 |
| attention | `attn_q.weight` | [2048, 8192] | Q8_0 | 11 | 17,825,792 |
| attention | `attn_k.weight` | [2048, 512] | Q8_0 | 11 | 1,114,112 |
| attention | `attn_v.weight` | [2048, 512] | Q8_0 | 11 | 1,114,112 |
| attention | `attn_output.weight` | [4096, 2048] | Q8_0 | 11 | 8,912,896 |
| attention | `attn_q_norm.weight` | [256] | F32 | 11 | 1,024 |
| attention | `attn_k_norm.weight` | [256] | F32 | 11 | 1,024 |
| indexer | `indexer.q_proj.weight` | [2048, 512] | BF16 | 11 | 2,097,152 |
| indexer | `indexer.k_proj.weight` | [2048, 128] | BF16 | 11 | 524,288 |
| indexer | `indexer.q_norm.weight` | [128] | F32 | 11 | 512 |
| indexer | `indexer.k_norm.weight` | [128] | F32 | 11 | 512 |
| PLE block 1 | `ple_key.weight` | [2048, 8192] | BF16 | 1 | 33,554,432 |
| PLE block 1 | `ple_value.weight` | [2048, 2048] | BF16 | 1 | 8,388,608 |
| PLE block 1 | `ple_conv1d.weight` | [4, 8192] | F16 | 1 | 65,536 |
| PLE block 1 | `ple_norm_key.weight` | [8192] | F32 | 1 | 32,768 |
| PLE block 1 | `ple_norm_query.weight` | [8192] | F32 | 1 | 32,768 |
| PLE block 1 | `ple_norm_conv.weight` | [8192] | F32 | 1 | 32,768 |
| MTP | `nextn.eh_proj.weight` | [4096, 2048] | Q5_K | 1 | 5,767,168 |
| MTP | `nextn.enorm.weight` | [2048] | F32 | 1 | 8,192 |
| MTP | `nextn.hnorm.weight` | [8192] | F32 | 1 | 32,768 |
| MTP | `nextn.hc_head_up.weight` | [256, 8192] | Q5_K | 1 | 1,441,792 |
| MTP | `nextn.hc_head_down.weight` | [8192, 256] | Q5_K | 1 | 1,441,792 |
| MTP | `nextn.hc_head_norm.weight` | [8192] | F32 | 1 | 32,768 |

49 rows, 912 tensor instances when the counts are summed (6 + 41 x 6 + 41 x 2 + 41 x 5 + 30 x 7 +
11 x 6 + 11 x 4 + 6 + 6).

- The PLE n-gram table tensor is `per_layer_token_embd.weight`, [128, 160003584] IQ4_NL, in shard
  2. 128 values is 4 blocks of 18 bytes, so a row is 72 bytes. 160,003,584 x 72 = 11,520,258,048
  bytes = 10.73 GiB, which is the whole shard minus its 192-byte data start (`FACTS.md` 152-162;
  `R-C-PLE.md` 52-74).
- Row 0 is at file offset 192, not 0. The `offset` field in the shard-2 header is the data-section offset;
  192 + 11,520,258,048 = 11,520,258,240 = the shard size. Reading `row * 72` from the file start decodes
  the header plus shifted rows and still looks like IQ4_NL (`R-C-PLE.md` 42-46).
- Expert tensors at the blk.0 band cost 475,209,728 B a block, 18.15 GiB over 41 blocks. The file's mixed
  bands bring the recorded total to 18.58 GiB (section 5).

## What would silently break a copy from another arch

1. The delta-net output gate is `sigmoid(z)`, not SiLU. `z` is the last 4096 columns of `attn_qkv_gate`.
   The engine undoes the constant `silu(1)` that the shared `gdn_step` applies and then multiplies by
   `sigmoid(z)` (`qwen4.cpp` 577-581; `qwen4_math.hpp`; `R-A-ARCH.md` 167-214). Qwen3.6 uses
   `z * sigmoid(z)`; reusing `gdn_out_kernel` unchanged is wrong by a factor on every value channel.
2. `ssm_a` is already `-exp(A_log)`, a negative decay. It is multiplied by `softplus(alpha + dt_bias)` and
   exponentiated once. Do not exponentiate or negate it again (`qwen4.cpp` 208-209; `R-A-ARCH.md` 151-165;
   converter `conversion/qwen.py` does `-torch.exp(A_log)`).
3. `attn_q.weight` is [q(256) | gate(256)] interleaved per head, not all-query-then-all-gate. Head `h`
   occupies rows `h*512 + 0..255` for q and `h*512 + 256..511` for the gate; the gate is applied as
   `sigmoid` to the attention output before `attn_output`, at stride `2 * head_dim` (`qwen4.cpp` 215, 607,
   631; `R-A-ARCH.md` 234-252). The same layout as Qwen3.6, so a copy from Flint or Inkling breaks it.
4. Every hyper-connection gamma is folded to `1 + w` before the GGUF. The stored F32 value is the
   multiplier and must not have 1 added. Measured on the real file: `blk.0.hc_attn_norm` mean 0.9396, min
   -5.500, max 14.000; `output_hc_norm` mean 3.3672; `blk.40.nextn.hc_head_norm` mean 4.1807. A raw `w`
   would centre on zero with half the values negative (`R-B-HC.md` 145-159, 481-504).
5. The branch input is the mean over four streams, and the write back is `X + b * h` with `b = 2 *
   sigmoid(z / 4)` and the mix scaled by `1/4` on both paths. The collapse is a mean, not a sum, and the
   carry is the identity with no cross-stream matrix. Dropping the `1/4` in the mix was one of three seeded
   llama.cpp bugs and cost top-1 agreement with vLLM 85.1% -> 0-11% (`R-B-HC.md` 41-100; `qwen4.cpp` 635-647).
   There is no `attn_norm`, `post_attention_norm` or `output_norm` in this file; asking for them fails.
6. The indexer key is the mean of the four raw keys of a block, taken before RMSNorm and before RoPE, and
   rotated at the block's first position `4b`. Pooling after norm or after rope, or rotating at the wrong
   position, still produces in-range scores (`R-A-ARCH.md` 334-348; `qwen4.cpp` 680-686 calls
   `qsa_pool_f16` on stored raw keys with `b0` positions, then norms and rotates).
7. The score is the unweighted rectified sum: per head dot, ReLU, sum over 4 heads, times `1/sqrt(128)`.
   There is no learned per-head weight tensor and no indexer output projection. A DeepSeek-DSA copy that
   multiplies by learned weights changes the selection (`R-A-ARCH.md` 354-376, 398-424).
8. Selection is the top 512 complete blocks (2048 tokens at compression 4) plus the trailing incomplete
   block, always. There is no forced sink block and no forced local window; the selection is the causal
   mask itself. Below 2051 positions every block is selected and dense causal attention is exact, which is
   why the dense path is used below 2048 tokens (`R-A-ARCH.md` 378-397, 303-309; `qwen4.cpp` 610-621).
9. The MTP block's `hnorm` is 8192 wide and `eh_proj` output is four streams of 2048, not one vector; the
   draft tail norm is `nextn.hc_head_*`, not `out_norm_`; the LM head is shared with the trunk
   (`R-B-HC.md` 191-219; `R-A-ARCH.md` 667-716).

## Memory arithmetic

Weights by group. Total 32.77 GiB.

| group | bytes | GiB | source |
| --- | ---: | ---: | --- |
| PLE n-gram table (`per_layer_token_embd`) | 11,520,258,048 | 10.73 | `FACTS.md` 152-155 |
| routed experts, 41 blocks x 256 | 19,950,000,000 approx. | 18.58 | `STATUS.md` 68; `ROADMAP.md` 14 |
| everything else | 3,714,328,992 | 3.46 | remainder, derived |
| total | 35,184,587,040 | 32.77 | `FACTS.md` 11 |

The 3.46 GiB remainder decomposes by the shapes and nominal block sizes: hyper-connections 378,376,192 B
(360.8 MiB, `R-B-HC.md` 274-280), token embedding 349,634,560, output head 540,344,320, routers and shared
experts 223,354,880, delta nets 1,077,680,640 (30 x 35,922,688), attention 318,669,824 (11 x
28,969,984), indexer 28,847,104 (11 x 2,622,464), PLE block-1 weights 42,106,880, MTP extra 8,724,480.
That sums to 2,967,738,880 B = 2.76 GiB. The gap to 3.46 GiB is not itemised here; an exact per-tensor byte
sum from the shard headers is PENDING.

Attention caches at 131072 tokens, q4_0:

- One K+V row for the delivery format is `2 * ((2*256)/2 + 2*(256/32)*2)` = 576 bytes a layer a token
  (`qwen4.cpp` 272-277).
- 11 attention layers x 576 = 6336 bytes a token.
- 6336 x 131,072 = 830,472,192 bytes = 792.0 MiB. The host budget in `R-C-PLE.md` 261-263 carries 0.70 GiB
  for the same cache, a rounded figure.
- The indexer cache is f16 in the unit's layout: 128 raw values a token plus one pooled 128-value key per
  4 tokens = 256 + 64 = 320 bytes a token a layer. 320 x 131,072 = 41,943,040 bytes = 40.0 MiB a layer,
  440.0 MiB for the 11 (`qwen4.cpp` 310-321; `ROADMAP.md` 107).
- Delta-net state: 60 MiB plus 2.8 MiB of conv history.
- Cache total: 792 + 440 + 63 = 1,295 MiB, 1.26 GiB.

What fits where:

- 8 GB card, 8192 MiB. Live at load: the trunk's non-expert weights, the hyper-connection mixers, and
  2086 of 10,240 expert slots (20.4%), measured (`STATUS.md` 19). `PERF-EXPERT-CEILING.md` 63-65 puts
  3.5 GiB at about 1,800 experts, 17-18.6%, and records a sibling peak of 65-70% hit rate on this card.
- 32 GB RAM, 29.8 GiB usable (`R-C-PLE.md` 261-270): shard 1 is 22.04 GiB resident, KV 0.79 GiB, indexer
  and delta state 0.5 GiB, prefill and staging about 1 GiB, Windows and the server about 3 GiB, leaving
  about 2.6 GiB free.
- The PLE n-gram table fits neither. It is model weights: 10.73 GiB, 1.4x the card and 36% of
  usable RAM, and it must not be resident in either: owner order is that it streams from NVMe
  (`FACTS.md` 210-211; `R-C-PLE.md` 415-429). The engine opens it, reads rows, and never maps it
  (`qwen4.cpp` 113-163).
- 131072 context is configured and the caches are sized for it. A run at that depth has not been made
  (`STATUS.md` 31-32). A 1M context would need about 11 GiB of KV and indexer cache and is capability,
  not target (`R-A-ARCH.md` 779-787).

## The PLE n-gram table (model weights)

This table is part of the model. No lookup flag reads it or changes it.

- Geometry: 16 heads, because `ple.ngram_size` 3 and `ple.heads_per_ngram` 8 give `(3-1) * 8`. Heads 0-7
  hash the bigram (t, t-1), heads 8-15 the trigram (t, t-1, t-2). Head `h` owns rows
  `head_offsets[h] .. head_offsets[h] + head_vocab_sizes[h] - 1`, and the 16 ranges end at 160,003,086, so
  the last 498 rows of the table are unreachable padding. A check must assert `<=` the row count, never
  `==` (`FACTS.md` 157-162; `R-C-PLE.md` 66-74).
- Hash, exact: `mixed = (uint64)ctx0 * m0 XOR (uint64)ctx1 * m1 XOR (uint64)ctx2 * m2`, the third term only
  for n = 3; `row = mixed % vocab[h] + offset[h]`. Multipliers 23703573157769, 20109073645365,
  8052911324071 must be held in 64 bits. It is XOR, not sum; it is modulo a prime, not a mask; and there
  is no token map (`R-C-PLE.md` 76-112; `FACTS.md` 54).
- EOS 248044 cuts the window and the cut propagates forward: an EOS at t-1 replaces t-1 and t-2. A token's
  own EOS does not cut its own context. Position 0 reads (t, EOS) and (t, EOS, EOS), both real rows, so
  every position reads 16 rows (`R-C-PLE.md` 114-127).
- 16 rows x 72 bytes = 1,152 bytes of useful data a token. The gather is head-slowest into one 2048-wide
  vector (`R-C-PLE.md` 129-146, 172-184).
- Read path: unbuffered `ReadFile` with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED |
  FILE_FLAG_RANDOM_ACCESS` completed through an I/O completion port, on 4096-aligned buffers, one 4 KiB
  page a row and two pages when the row straddles a boundary (1.76% of rows). No mapping anywhere, because
  a live mapping and a direct handle on the same file serialise each other and a 10.7 GiB map competes with
  the weights in RAM (`R-C-PLE.md` 189-236). The unit has its own reader and never names the 10.73 GiB
  table in the loader (`qwen4.cpp` 113-163).
- Measured on this PC, 2026-12-04:
  - Decode reads 43.2-45.1 KiB a token, flat over the run (`STATUS.md` 20). The cold worst case is 16
    pages = 65,536 bytes; page dedupe and cache hits bring the measured figure down.
  - Private bytes over 400 decode steps flat at 8100 MB, i.e. no 10.7 GiB table in the process
    (`STATUS.md` 21).
  - One cold 4 KiB page: median 197.3 us, p95 244.3 us, min 13.8, max 287.0; a second fresh pass gave
    median 187.0 and p95 287.6 (`PERF-HOST-BUDGET.md` 60).
  - A cold 16-row token gather over 8 batches of 16 pages: median 630.8 us, range 484.4-849.6, exactly
    65,536 bytes a token (`PERF-HOST-BUDGET.md` 62-63).
  - Warm hits in the 256 MiB row cache: median 0.3 us, p95 0.5 us, 200 hits (`PERF-HOST-BUDGET.md` 61).
  - Re-reading the same 200 rows a minute later returned median 6.5 us, which is the drive's own cache,
    not the device (`PERF-HOST-BUDGET.md` 65-67).
- The cache is bounded and counted in bytes, and the reader takes raw 72-byte rows, not decoded floats
  (`R-C-PLE.md` 252-285). `STATUS.md` 40 records the shipped bound as 152 MiB; the design default in
  `R-C-PLE.md` 261-262 is 256 MiB. The constant the unit actually opens with is `kPleDefaultCacheBytes`
  in `qwen4_ple.hpp`: 608 MiB.  The set index is mixed and taken modulo the set count, so the budget is
  not rounded; the older mask over the row's low bits both rounded 256 MiB down to 152 MiB of live cache
  and collided a bigram row with its trigram neighbours.  `HYPER_QWEN4_PLE_CACHE_MB` overrides it.
- Multi-sequence batches are refused: the hash uses the two predecessors of one sequence and a token
  shared by two sequences is ambiguous (`R-C-PLE.md` 124-127).
- Cost verdict: the table cannot be on the decode critical path. 66.7 KiB a token is 2.7-6.7 MB/s and
  650-1,600 IOPS at 40-100 t/s, against a drive rated 2-5 GB/s and 40-100k IOPS; the visible cost is one
  round trip, hidden behind block 0 if the read is issued when the token id is known (`R-C-PLE.md`
  351-400). Prefill is the real cost and is IOPS-bound: a 4096-token prompt asks 65,536 rows, about 64,800
  page reads, about 253 MiB, 0.65-1.62 s at 40-100k IOPS (`R-C-PLE.md` 381-400).

## Features

- Context: `qwen4exp.context_length` 1,048,576. The engine ships 131072 and never lowers it
  (`FACTS.md` 19; `ROADMAP.md` 123).
- MTP: present in the file. `qwen4exp.nextn_predict_layers` 1, block 40 carries its own attention, MoE,
  hyper-connections and six `nextn.*` tensors (`FACTS.md` 33, 117-126). The engine turns it on by
  default where the file has block 40. Block 40's attention takes n rows in one pass
  (`Qwen4::block_attend`, dense below 2048 and QSA above), and `--batch-mtp` is no longer refused; the
  engine's batch draft hook still feeds the single-stream nextn input and the GDN trunk has no per-row
  snapshot, so the flag adds no batched guess yet. At `--window 1` a guess is byte-identical to no draft. Above
  window 1 the drafter still writes state the trunk reads and changes the answer, so a run that
  needs to match a no-draft run must pass `--no-draft`; the launcher does that for this family. The
  published acceptance is about 0.89 at depth 1, 0.68 at 2, 0.48-0.51 at 3, quoted from Unsloth in
  `R-A-ARCH.md` 712-716. Locally, one guess was accepted 78% of the time and the default window 52%,
  measured on this rig.
- Vision: absent from the two shards. No `clip.` or `vision.` metadata key; the only vision-adjacent key
  is `ple.image_token_id` 248056, and the vocab holds 248053 vision_start through 248057 video_pad
  (`R-F-VISION.md` 6-13). Upstream publishes a separate `mmproj-BF16.gguf` of 902,822,144 bytes
  (F16 899,283,200, F32 1,786,304,768). Its header: 27 blocks, width 1152, FFN 4304, 16 heads, patch 16,
  spatial merge 2, image 768, projector `qwen3vl_merger`, projection 2048 (`R-F-VISION.md` 19-31). None of
  those files is on this PC. The engine refuses `--mmproj` for this arch and refuses a picture request
  (`R-F-VISION.md` 66-71). An `<|image_pad|>` typed into a prompt is accepted as text and gives a wrong
  answer with no error (`R-F-VISION.md` 70-71).
- Tools: the chat template is in the file (`FACTS.md` 65), and the tokenizer pre is `qwen4`. No tool-call
  grammar, marker set or refusal was read for this page: PENDING.
- Reasoning efforts: not read. The template is in the file; its effort names and values are PENDING.
- Tokenizer: `tokenizer.ggml.model` gpt2, `tokenizer.ggml.pre` qwen4, 248,320 tokens in
  `tokenizer.ggml.tokens` (`FACTS.md` 61-65). The serve layer reads both pre and template from the file, so
  a finetune needs no code change (`STATUS.md` 52-54).
- Modalities: text in, text out today. Images are refused until the mmproj port.

## Benchmarks

No published benchmark set was found in the sources read for this page. The model card
`https://huggingface.co/Qwen/Qwen4-35B-A3B` is the cited identity source (`R-A-ARCH.md` 34) but no score
from it was read here, so no published row is quoted. This is not a claim that none exists.

Measured on this rig, 8 GB card and 32 GB RAM unless stated. These are our numbers, not the publisher's.

| measurement | value | date and source |
| --- | ---: | --- |
| load, both shards, 40 trunk blocks | 7.9 s | 2026-12-04, `STATUS.md` 19 |
| expert slots resident after load | 2086 of 10240 | 2026-12-04, `STATUS.md` 19 |
| PLE read at decode | 43.2-45.1 KiB a token, flat | 2026-12-04, `STATUS.md` 20 |
| private bytes over 400 decode steps | flat at 8100 MB | 2026-12-04, `STATUS.md` 21 |
| sparse vs dense mask, short context | same top-5 ids, max prob delta 0.0140 | 2026-12-04, `STATUS.md` 22 |
| QSA mask kernel vs reference | 1.2e-7 | 2026-12-04, `STATUS.md` 23 |
| 16,012-token run, untuned | prefill 40.9 s, decode 5.4 t/s, coherent | 2026-12-04, `STATUS.md` 24 |
| device block selection | 323 us at 32,768 blocks, about 3.6 ms a token over 11 layers | 2026-12-04, `STATUS.md` 25 |
| CPU expert path, 267 misses | 24.1 / 24.8 / 26.9 GFLOP/s at 4 / 11 / 16 threads (IQ4_XS/Q5_K band) | 2026-12-04, `PERF-HOST-BUDGET.md` 18-24 |
| CPU expert path, Q4_K/Q6_K band | 40.5 / 35.9 / 36.2 GFLOP/s at 4 / 11 / 16 threads, 41.5 / 46.8 / 46.4 ms | 2026-12-04, `PERF-EXPERT-CEILING.md` 10-16 |
| 267 expert misses, one step | 63-70 ms, so about 16 t/s with every other cost at zero | 2026-12-04, `PERF-HOST-BUDGET.md` 74-80 |
| RAM stream, 506.5 MB expert-shaped | 23.2 GB/s read, 12.9 GB/s copy at 8 threads | 2026-12-04, `PERF-HOST-BUDGET.md` 40-44 |
| PLE page, cold | median 197 us, p95 244 us | 2026-12-04, `PERF-HOST-BUDGET.md` 60 |

`STATUS.md` 75-81 also records a 165.8 t/s peak and a 129.2 median from a three-token-a-step panel. The
page does not say which model or binary those came from, and Qwen4's drafter is not shippable, so they
are not quoted as Qwen4 numbers here. PENDING attribution.

No 131072-token run exists yet, so there is no 131072 decode number for this family. The family bar in
`ROADMAP.md` 1-6 is 200 t/s decode; the measured 5.4 t/s is the only 16k decode figure recorded on
this page.

## Prefill budget

The owner bar is 2000 t/s prefill, a hard order, and 2000 t/s is 0.5 ms a token. The measured
prefill is 391 t/s (16,012 tokens in 40.9 s), so the gap is 5.1x, not a few percent. The table
prices each stage against that 0.5 ms budget. It is a budget and a set of measured or derived
costs, not a promise; a share marked PENDING has no honest number yet.

| stage | budget at 2000 t/s | measured or derived cost |
| --- | --- | --- |
| whole prompt, 16,012 tokens | 8.0 s | 40.9 s measured, 391 t/s, 5.1x over |
| mask kernel, prefix scan before the block walk | 0.5 ms a token | 2-13 ms a token at 131072, derived; 101.6 ms at 131072, measured |
| mask kernel, block walk after | 0.5 ms a token | 2.0 ms at 131072, 50.6x and bit-identical, measured; per-token share PENDING |
| host indexer selection, 131072 | the whole budget | 152-610 t/s ceiling by itself: 4.3e10 comparisons and 172 GB copied, 215-860 s derived |
| PLE page gather, cold and serialised | 0.5 ms a token | 630 us a token = 126%; one cold page 197 us = 39%; ceiling 1,587 t/s |
| PLE page gather, one call ahead | 0.5 ms a token | 2-3 ms a call, hidden, expected; not measured |
| GDN sequential chain, no chunked prefill | 0.1-0.3 ms = 20-60% | derived; measured share PENDING |

The mask row is the one measured before-and-after pair at 131072: the block walk removed the prefix scan and left the
result bit-identical. The indexer row is a ceiling, not a share: while selection runs on the host
with a copy and a sync per score group, no other stage can move prefill to 2000 t/s. The PLE cold
figure is one token gather measured at 630.8 us; a whole call issued at once is expected to hide
it, and that expectation is PENDING. GDN is the smallest of the four and is still 20-60% of a token
because it has no chunked prefill. No stage has been re-timed together in one run, and nothing in
this table says the bar is reachable.

## Tuning and engine development notes

Flags and values shipped (`qwen4.cpp`, `STATUS.md` 50-54):

| knob | shipped | why |
| --- | --- | --- |
| context | 131072 | the working context; the file allows 1M |
| KV format | `q4_0` | default; `--kv q8_0` and `--kv fp16` are the only other formats the unit accepts (`qwen4.cpp` 268-277) |
| batch | 1024 | prompt batch; concurrent sequences are refused |
| expert policy | adaptive | the self-tuning cache; the lab writes `--expert-policy adaptive` for this family |
| tail skip | 2 | the shared default |
| window | 8 | the pass ceiling; the measured step is nearly row-independent (1 row 130 ms, 3 rows 113 ms, 8 rows 108 ms, `DECODE-PLAN-2026-12-05.md` 206-207), so a wider window is the decode lever. SUPERSEDED 2026-12-06: the earlier value 3 (owner order 2026-12-04) is replaced by the Qwen3.6 canon |
| MTP | on, two guesses | block 40 is the drafter; one guess measured 84% acceptance and 30.3 t/s against 26.56 no-draft. Two guesses stay; the earlier window 3 pair is SUPERSEDED 2026-12-06. Speed PENDING |
| repeat lookup | on, `--ngram-guesses 7`, `--ngram-match 2` | the Qwen3.6 canon. SUPERSEDED 2026-12-06: the earlier `--ngram off` measured 52% acceptance against 84% off; that older fact stays. Speed PENDING |
| PLE cache | 608 MiB, in bytes | `kPleDefaultCacheBytes`; 2^20 eight-way sets of 76-byte rows. The old 256 MiB default rounded down to 152 MiB of live cache |

The decode default now matches the Qwen3.6 canon: `--window 8 --ngram on --ngram-guesses 7
--ngram-match 2 --mtp on --mtp-guesses 2`, with `--expert-policy adaptive --expert-admit v2`. The
reason is the measured step, which is nearly row-independent: a wider window writes more tokens for
about the same wall time. On Qwen3.6, window 8 with the repeat lookup measures about 150 t/s on
code. That is a Qwen3.6 number, not a Qwen4 number; it is the hypothesis for Qwen4, not a Qwen4
result. Qwen4 decode speed is PENDING. The two A/B arms are: baseline as shipped, against baseline
plus `--ngram=on --ngram-guesses=7 --window=8`, same binary, same prompt and config.

The older owner order of 2026-12-04 set window 3 with the repeat lookup off. That order is
SUPERSEDED 2026-12-06 by the Qwen3.6 canon above. Its measured facts stay: one MTP guess reached
84% acceptance and 30.3 t/s against 26.56 no-draft, and the repeat lookup measured 52% acceptance
against 84% off. The drafter still changes the answer above window 1, so a no-draft match needs
`--no-draft`.

- Rollback environments, both for a same-binary A/B:
  - `HYPER_QWEN4_PLE=0` runs block 1 without the per-layer embedding and leaves the rest of the model
    alone. Any other value, or unset, keeps the table on (`qwen4.cpp` 157-162).
  - `HYPER_QWEN4_QSA=0` never runs the indexer, the dense reference. `=1` is the rule: the sparse mask
    above 2048 tokens. `=2` forces the mask at any length, the short-context equivalence A/B. `=3` runs
    the mask kernel with an empty selection, the numeric A/B of the mask against dense attention. Values
    outside 0..3 fall back to 1 (`qwen4.cpp` 102-111).
- Unit files: `src/hyper/arch/qwen4/model/qwen4.cpp` (855 lines, geometry and the trunk loop),
  with the loader, attention, block and MTP paths split into `model/loader.cpp`, `model/attend.cpp`,
  `model/attend_store.cpp`, `model/block.cpp` and `model/mtp.cpp`; `qwen4.hpp`, `qwen4_hc.cu`
  (4-stream read/write), `ple/qwen4_ple.cpp` with the split reader, block
  and prefetch under `ple/reader/`, `ple/block/` and `ple/prefetch/` (the NVMe reader and the block),
  `attention/qwen4_qsa.cpp` and the split indexer device bodies under `attention/qsa/` (pool, score,
  select, cache, raw store, tier), `qwen4_attend_mask.*` (sparse attention over the selected blocks for q4_0,
  q8_0 and f16), `qwen4_layout.hpp` (the shape check), `qwen4_math.hpp` (delta net and gate helpers)
  (`STATUS.md` 36-48). The engine host is split into `runtime/engine/` (with `experts/` and `load/`
  subsplits) and the command line into `runtime/cli/` (main, serve, session); both are compiled
  sources in `BUILD.txt`.
- Refusals in the loader worth knowing: a trunk that is not 40 blocks, a conv width that is not 8192, block
  40 being a delta net, a KV format outside the three, a PLE table that is absent or in none of the files,
  a head count outside the reader's bound (`qwen4.cpp` 86-91, 117-136, 256-260, 268-277).
- Tests that pin the unit (`STATUS.md` 47): geometry 17, delta-net math 4, hyper-connection math 12, PLE,
  QSA 35, attend mask, registry parity 50. The HC test is the per-layer reference described in
  `R-B-HC.md` 450-478: one synthetic [4, 2048] state through the four `blk.0` tensors, `h0` within 2e-3
  relative and `b` within 1e-4. No test pins multi-sequence refusal or the PLE tail slack: a gap.
- Known gaps: the MTP drafter (block 40), vision, the 131072 run, the official archived-prompt test, the
  expert dispatcher, the indexer's per-token cost in a verify window, and the exact per-tensor byte sum
  (`STATUS.md` 56-64; `PERF-EXPERT-CEILING.md` 82-86).
- The tree also carries inherited Qwen4-family kernels under `include/hyper/` and `src/kernels/` for the
  sibling Flash-Next shape (2560 wide, 160-wide heads, 320,001,536 rows, 90-byte rows). They are compiled
  and called from nowhere in `src/hyper/arch/qwen4/` or `src/hyper/shell/`. Their constants are wrong for this file, and the reader was
  re-parameterised rather than reused (`FACTS.md` 180-204; `R-C-PLE.md` 26-40).
- The speed thesis: experts are 18.58 GiB, the card holds about 20% of the slots, a token routes 8 of 256 a
  layer, and 267 misses cost 63-70 ms on the CPU. So one token a step cannot pass about 16 t/s and speed is
  a residency-and-batching decision, not a kernel problem (`STATUS.md` 66-73; `PERF-EXPERT-CEILING.md`
  67-80). `PERF-EXPERT-CEILING.md` 53-65 gives the decode matrix: at a 50% hit rate and 10 tokens a step
  the arithmetic is 218 t/s today; at 2 tokens a step and no residency it is 50 t/s even at the 71.6
  GFLOP/s DRAM ceiling.

## Status

PROVEN on Windows, compute 86, 8 GB card: the real two-shard file loads in 7.9 s, answers coherently, and
streams the PLE n-gram table from NVMe with no table in RAM (`STATUS.md` 6-32).

- Sample answer, greedy: "The capital of France is Paris. The capital of Germany is Berlin. The capital of
  Italy is Rome." (`STATUS.md` 12-13).
- 2026-12-04: load 7.9 s, 40 trunk blocks, 2086 of 10,240 expert slots on card; 43.2-45.1 KiB of PLE reads
  a token; private bytes flat at 8100 MB over 400 decode steps; QSA mask against reference 1.2e-7; sparse
  and dense masks agree on the top-5 ids with a maximum probability delta of 0.0140 (`STATUS.md` 15-24).
- 2026-12-04: a 16,012-token run is coherent at prefill 40.9 s and decode 5.4 t/s, untuned
  (`STATUS.md` 24).
- Device block selection 323 us at 32,768 blocks, about 3.6 ms a token across 11 layers (`STATUS.md` 25).

Two limits belong in the status, plainly. The MTP drafter produces guesses and is now on by default
with two guesses. It writes shared trunk state and changes the answer, so a run with it on is a
diagnostic arm for exactness, not a lane, and its speed is PENDING. The indexer cache is not yet
part of a saved conversation above 2048 tokens, so a resume would select blocks from uninitialised
pooled keys; a fresh process below 2048 does not show it.

PENDING:

- Decode speed. 5.4 t/s against a 200 t/s target; the host budget says the CPU expert path alone is
  about 16 t/s (`STATUS.md` 62; `PERF-HOST-BUDGET.md` 74-80).
- A run at 131072. Configured and sized, never run (`STATUS.md` 31-32).
- A shippable MTP drafter: guesses and acceptance exist, but the drafter changes the answer, so no
  tokens-a-step lane can be claimed.
- Vision, the archived-prompt test, and the expert dispatcher (`STATUS.md` 56-64).
- The Qwen4 hit rate and routing skew at 3.5 GiB, and whether one indexer selection can serve a whole
  verify window (`PERF-EXPERT-CEILING.md` 82-86).
- The 914 vs 912 tensor count and the exact per-tensor byte sum.

REFUSED by the engine: a trunk that is not 40 blocks; a conv width that is not 8192; block 40 as a delta
net; a KV format other than q4_0, q8_0 or fp16; an absent or unplaceable PLE table; a PLE head count
outside the reader's bound; `--mmproj` for this arch; a picture in a request. A ternary quant is refused by
name at registry level (`STATUS.md` 53-54). Multi-sequence batches are refused by rule
(`R-C-PLE.md` 124-127). `--draft` and a window other than 1 are not refused: they are turned off with a
warning (`qwen4.cpp` 65-71).

## Run it

1. Open `hyper_lab.bat`.
2. On Models, press `O` and scan the folder. The lab adds a file whose arch is `qwen4exp` and shows it as
   35.18 GB summed over both shards (`STATUS.md` 50-54).
3. On Launchers, select the file. The preset is the 128K Qwen4 preset: context 131072, q4_0 KV, batch
   1024, classic expert policy, tail skip 2, window 8, drafter off. Press `Enter`; the lab writes the run
   config and starts the server on port 8080.

The load reads shard 1 and shard 2 headers, opens the PLE n-gram table without reading it, and prints one
`PLE table streamed from ...` line plus one `PLE io:` line per window. A 10.73 GiB table in RAM, or a
progress bar for it, is a defect, not a state (`R-C-PLE.md` 415-447).

To use q8_0 or fp16 KV, pass `--kv` on the engine command; the lab picker does not offer them. The family
never lowers the context. To A/B the PLE or the indexer on one binary, set `HYPER_QWEN4_PLE=0` or
`HYPER_QWEN4_QSA=0..3` as described above.
