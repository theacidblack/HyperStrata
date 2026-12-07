# Inkling-2-Mini

Back to [MODELS.md](../MODELS.md).

Inkling-2-Mini is Thinking Machines Lab's 24-layer sparse mixture-of-experts model with a looped core: the 12 middle layers run three times per token, so one token crosses 48 layer applications while the file holds 24 layers of weights. It is natively multimodal; the picture encoder is a separate file.

Header facts below were read from the GGUF metadata and tensor table on 2026-12-04. Each line names the key or repository path it came from. Byte counts are computed from the tensor shape and the GGML block geometry in `tools/gguf_reader.py` (`BLOCK_GEOMETRY`), not from the file layout; the difference against the file size is the header, alignment padding and the 32-byte alignment of each tensor. Published facts carry a URL and the date read.

## Identity

| file | bytes | tensors | declared layout |
| --- | ---: | ---: | --- |
| `Inkling-2-Mini-UD-Q4_K_M.gguf` | 16,610,543,328 | 734 | `inkling2`, `block_count` 48 |
| `Inkling-2-Mini-UD-Q4_K_M.gguf` (Mainline folder) | 16,610,544,608 | 744 | `inkling2_loop`, `block_count` 24 |
| `mmproj-BF16.gguf` | 641,805,760 | 422 | `clip`, projector `inkling2v` |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | 402,278,560 | 54 | `dflash` drafter |

- The model file is 15.47 GiB. Tensor bytes sum to 16,598,564,864 (15.46 GiB); the file adds 11,978,464 bytes of header and padding.
- `general.architecture` is `inkling2` in the root file and `inkling2_loop` in the Mainline file. `tests/arch/registry_parity_test.py` names `inkling2_loop` as the one accepted arch the legacy lab refuses by owner decision; the new lab row lists both (`launcher/newlab/hyperlab/services/models.py` 126-127), which is an open divergence.
- Quant seen: one dynamic file, `general.file_type` 15 (Q4_K_M). The quant is not uniform; the expert layers are mixture-of-quant.
- Release 2026-11-20, Thinking Machines Lab, Apache 2.0, open weights ([model card](https://thinkingmachines.ai/model-card/inkling-2-mini/), read 2026-12-04; [Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Mini), read 2026-12-04).
- Total parameters: the tensor shapes sum to 26,070,390,272. The model card states 26.4B total.
- Active parameters: 3.4B on one pass through the looped layers, plus about 1.0B for each extra pass, so 5.4B on the three passes it runs (model card, "Parameters" note). The header routes 8 of 128 experts (`inkling2.expert_count` 128, `inkling2.expert_used_count` 8).
- The publisher's footprint figure is about 20 GB, in mixed NVFP4 and MXFP8. This file is 15.47 GiB because Unsloth re-quantized more of it to Q8_0 and Q5_K; see the type table below.

### Quant types in this file

| type | tensors | bytes | share | where |
| --- | ---: | ---: | ---: | --- |
| NVFP4 | 40 | 11,466,178,560 | 69.1% | routed experts, `blk.0`-`blk.19` |
| Q8_0 | 150 | 3,112,445,952 | 18.8% | embeddings, attention, `blk.20`-`blk.23` down experts |
| Q5_K | 4 | 1,868,562,432 | 11.3% | `blk.20`-`blk.23` gate and up experts |
| F32 | 508 | 147,544,064 | 0.89% | norms, biases, loop controllers, conv taps |
| BF16 | 32 | 3,833,856 | 0.023% | 24 sink projections, 8 conv projections |
| total | 734 | 16,598,564,864 | 100% | |

- NVFP4 is 64 values in 36 bytes, 0.5625 bytes a value. Q8_0 is 32 values in 34 bytes, 1.0625 bytes a value. Q5_K is 256 values in 176 bytes, 0.6875 bytes a value.
- The NVFP4 blocks carry a per-expert scale tensor, `ffn_gate_up_exps.scale` and `ffn_down_exps.scale`, [128] F32 each. The Q5_K and Q8_0 blocks carry their scales inside the block and have no scale tensor.

## Architecture

- Trunk: 24 physical layers in four blocks of six (`inkling2.attn_res.block_size` 6). `loop.core_start` 6 and `loop.core_end` 18 mark the 12-layer core (blocks 2 and 3). `num_loops` 3, so 24 + (3 - 1) * 12 = 48 applications. `block_count` 48 in the root layout counts cache slots, not physical layers.
- Order: layers 0-5 once, 6-17 three times, 18-23 once. `Inkling2::slot_of` maps layer and pass to a slot (`src/hyper/arch/inkling2/inkling2.hpp` 113-115): pass 0 is slot `il`; pass 1 and 2 of the core are slots `24 + (pass-1)*12 + (il-6)`.
- Slot totals: 48 slots, of which 8 are full-attention and 40 are windowed. The full slots are block 5 (slot 5), block 11 (slots 11, 29, 41), block 17 (slots 17, 35, 47) and block 23 (slot 23). The engine prints this line at load (`inkling2.cpp` 343).
- Attention: `head_count` 24, `head_count_kv` 8, `key_length` and `value_length` 128. That is 3072 query values and 1024 key/value values against a 2304 hidden width, a 3:1 grouped-query ratio.
- No rotary embedding: `rope.dimension_count` 0. Each layer has a learned relative bias, `attention.relative_length` 16 bins over `relative_extent` 1024 positions (`attn_rel_bias.weight` [16, 1024]), plus a learned sink term (`attn_sink_proj.weight`, [2304, 24]).
- Shaping: `qk_clip` 22.627, `relative_clip` 8.0, `log_scale_floor` 8192, `log_scale_alpha` 0.1. The loader treats these as required geometry (`inkling2.cpp` 95-99).
- Local and global: `sliding_window` 1024 with `sliding_window_pattern` five true then one false, repeated. That is 4 full blocks of 24 (5, 11, 17, 23) and 20 windowed blocks. A windowed block has one `attn_norm`; a full block has three input norms and two convolution projections instead.
- Short convolutions: `shortconv.l_cache` 4 taps over K, V, the attention output and the FFN output (`attn_k_conv`, `attn_v_conv`, `attn_post_conv`, `ffn_post_conv`). Each application keeps the last three inputs, 19,968 floats a slot.
- Widths: hidden 2304 (`embedding_length`); dense and expert FFN 1152 (`feed_forward_length`). The expert gate and up projection is stored joined, [2304, 2304, 128].
- Experts: 128 per layer, 8 used, 3,072 expert instances in the file. Router: sigmoid on the logits plus `exp_probs_b.bias`, top 8, weights from the bare sigmoid values normalized and scaled by `expert_weights_scale` 8.0 (`Inkling2::route`, `inkling2.cpp` 1053-1077). No shared expert (`moe_shared`, 1086-1089).
- Activation: SiTU, `activation.situ_beta` 4.0 and `situ_linear_beta` 25.0, not SiLU (`experts_act`, `inkling2.cpp` 1031-1036).
- Norm: RMS, `attention.layer_norm_rms_epsilon` 1e-6.
- Output: `final_logit_softcapping` 30.0, a final mix over the four streams (`output_res_query`), then `output_norm`.
- Residual streams: a new stream starts every six layers, four in all. A layer mixes the streams so far with a learned query (`attn_res_query`, `ffn_res_query`). Block 0 has no `attn_res_query`. The engine caps the count at `kBlocks = 4` (`inkling2.hpp` 76) and refuses a layout that needs more.
- Looped core only: four controllers per core layer, one each for Q, K, V and the FFN (`loop_{q,k,v,ffn}_ctrl_down`, `_gain`, `_forget` in the loop layout; `loop_{attn,k,v,mlp}_{down,gain,forget}` in the root layout). Rank `loop.gate_rank` 64. Each controller maps the normed input and the normed message from 4608 to 64, then back to 2304 with a gain and a forget gate.
- The root layout stores the two query tables once (`loop_res_query`, `loop_kv_res_query`, each [2304, 24]) and the loader splits them per core layer in Q, K, V, FFN order; the loop layout stores `loop_msg_query` [2304, 4] per layer (`inkling2.cpp` 267-311).

### The 24 blocks and their 48 slots

| block | group | attention | passes | slots | tensors | bytes | GiB |
| ---: | --- | --- | ---: | --- | ---: | ---: | ---: |
| 0 | prelude | window | 1 | 0 | 23 | 603,328,512 | 0.562 |
| 1 | prelude | window | 1 | 1 | 24 | 603,337,728 | 0.562 |
| 2 | prelude | window | 1 | 2 | 24 | 603,337,728 | 0.562 |
| 3 | prelude | window | 1 | 3 | 24 | 603,337,728 | 0.562 |
| 4 | prelude | window | 1 | 4 | 24 | 603,337,728 | 0.562 |
| 5 | prelude | full | 1 | 5 | 28 | 603,669,504 | 0.562 |
| 6 | core | window | 3 | 6, 24, 36 | 36 | 612,774,912 | 0.571 |
| 7 | core | window | 3 | 7, 25, 37 | 36 | 612,774,912 | 0.571 |
| 8 | core | window | 3 | 8, 26, 38 | 36 | 612,774,912 | 0.571 |
| 9 | core | window | 3 | 9, 27, 39 | 36 | 612,774,912 | 0.571 |
| 10 | core | window | 3 | 10, 28, 40 | 36 | 612,774,912 | 0.571 |
| 11 | core | full | 3 | 11, 29, 41 | 40 | 613,106,688 | 0.571 |
| 12 | core | window | 3 | 12, 30, 42 | 36 | 612,774,912 | 0.571 |
| 13 | core | window | 3 | 13, 31, 43 | 36 | 612,774,912 | 0.571 |
| 14 | core | window | 3 | 14, 32, 44 | 36 | 612,774,912 | 0.571 |
| 15 | core | window | 3 | 15, 33, 45 | 36 | 612,774,912 | 0.571 |
| 16 | core | window | 3 | 16, 34, 46 | 36 | 612,774,912 | 0.571 |
| 17 | core | full | 3 | 17, 35, 47 | 40 | 613,106,688 | 0.571 |
| 18 | final | window | 1 | 18 | 24 | 603,337,728 | 0.562 |
| 19 | final | window | 1 | 19 | 24 | 603,337,728 | 0.562 |
| 20 | final | window | 1 | 20 | 22 | 858,140,672 | 0.799 |
| 21 | final | window | 1 | 21 | 22 | 858,140,672 | 0.799 |
| 22 | final | window | 1 | 22 | 22 | 858,140,672 | 0.799 |
| 23 | final | full | 1 | 23 | 26 | 858,472,448 | 0.799 |

- The 24 blocks hold 15,613,881,344 bytes (14.54 GiB) of the 15.46 GiB of tensor bytes. The two embeddings, the two loop query tables and the three global norms hold the rest.
- Blocks 20-23 are larger because their expert tensors are Q5_K gate/up and Q8_0 down: 6,469,632 bytes an expert against 4,478,976 for blocks 0-19. That is 1.44x the bytes for 17% of the layers.

### The tensors in a block

Shapes are from the tensor table. "blocks" is every physical block that carries the tensor. Window blocks are all except 5, 11, 17, 23.

| tensor | shape | type | bytes | blocks |
| --- | --- | --- | ---: | --- |
| `attn_q.weight` | [2304, 3072] | Q8_0 | 7,520,256 | 0-23 |
| `attn_k.weight` | [2304, 1024] | Q8_0 | 2,506,752 | 0-23 |
| `attn_v.weight` | [2304, 1024] | Q8_0 | 2,506,752 | 0-23 |
| `attn_output.weight` | [3072, 2304] | Q8_0 | 7,520,256 | 0-23 |
| `attn_gate.weight` | [2304, 3072] | Q8_0 | 7,520,256 | 0-23 |
| `attn_rel.weight` | [2304, 384] | Q8_0 | 940,032 | 0-23 |
| `attn_sink_proj.weight` | [2304, 24] | BF16 | 110,592 | 0-23 |
| `attn_rel_bias.weight` | [16, 1024] | F32 | 65,536 | 0-23 |
| `attn_q_clip.weight` | [128, 24] | F32 | 12,288 | 0-23 |
| `attn_rel_clip.weight` | [16, 24] | F32 | 1,536 | 0-23 |
| `attn_k_conv.weight` | [4, 1024] | F32 | 16,384 | 0-23 |
| `attn_v_conv.weight` | [4, 1024] | F32 | 16,384 | 0-23 |
| `attn_post_conv.weight` | [4, 2304] | F32 | 36,864 | 0-23 |
| `ffn_post_conv.weight` | [4, 2304] | F32 | 36,864 | 0-23 |
| `ffn_norm.weight` | [2304] | F32 | 9,216 | 0-23 |
| `ffn_res_query.weight` | [2304] | F32 | 9,216 | 0-23 |
| `ffn_gate_inp.weight` | [2304, 128] | F32 | 1,179,648 | 0-23 |
| `exp_probs_b.bias` | [128] | F32 | 512 | 0-23 |
| `ffn_gate_up_exps.weight` | [2304, 2304, 128] | NVFP4 | 382,205,952 | 0-19 |
| `ffn_down_exps.weight` | [1152, 2304, 128] | NVFP4 | 191,102,976 | 0-19 |
| `ffn_gate_up_exps.scale` | [128] | F32 | 512 | 0-19 |
| `ffn_down_exps.scale` | [128] | F32 | 512 | 0-19 |
| `ffn_gate_up_exps.weight` | [2304, 2304, 128] | Q5_K | 467,140,608 | 20-23 |
| `ffn_down_exps.weight` | [1152, 2304, 128] | Q8_0 | 360,972,288 | 20-23 |
| `attn_norm.weight` | [2304] | F32 | 9,216 | 0-4, 6-10, 12-16, 18-22 |
| `attn_q_inp_norm.weight` | [2304] | F32 | 9,216 | 5, 11, 17, 23 |
| `attn_k_inp_norm.weight` | [2304] | F32 | 9,216 | 5, 11, 17, 23 |
| `attn_v_inp_norm.weight` | [2304] | F32 | 9,216 | 5, 11, 17, 23 |
| `attn_k_conv_proj.weight` | [2304, 32] | BF16 | 147,456 | 5, 11, 17, 23 |
| `attn_v_conv_proj.weight` | [2304, 32] | BF16 | 147,456 | 5, 11, 17, 23 |
| `attn_res_query.weight` | [2304] | F32 | 9,216 | 1-4, 6-10, 12-16, 18-22 |
| `attn_res_query.weight` | [2304, 3] | F32 | 27,648 | 5, 11, 17, 23 |
| `loop_attn_down.weight` | [4608, 64] | F32 | 1,179,648 | 6-17 |
| `loop_k_down.weight` | [4608, 64] | F32 | 1,179,648 | 6-17 |
| `loop_v_down.weight` | [4608, 64] | F32 | 1,179,648 | 6-17 |
| `loop_mlp_down.weight` | [4608, 64] | F32 | 1,179,648 | 6-17 |
| `loop_attn_gain.weight` | [64, 2304] | F32 | 589,824 | 6-17 |
| `loop_attn_forget.weight` | [64, 2304] | F32 | 589,824 | 6-17 |
| `loop_k_gain.weight` | [64, 2304] | F32 | 589,824 | 6-17 |
| `loop_k_forget.weight` | [64, 2304] | F32 | 589,824 | 6-17 |
| `loop_v_gain.weight` | [64, 2304] | F32 | 589,824 | 6-17 |
| `loop_v_forget.weight` | [64, 2304] | F32 | 589,824 | 6-17 |
| `loop_mlp_gain.weight` | [64, 2304] | F32 | 589,824 | 6-17 |
| `loop_mlp_forget.weight` | [64, 2304] | F32 | 589,824 | 6-17 |

Global tensors: `token_embd.weight` [2304, 201024] Q8_0 492,106,752; `output.weight` [2304, 201024] Q8_0 492,106,752; `token_embd_norm`, `output_norm`, `output_res_query` [2304] F32 9,216 each; `loop_res_query`, `loop_kv_res_query` [2304, 24] F32 221,184 each.

### Full tensor inventory grouped by role

| role | count | shape | type | bytes | GiB |
| --- | ---: | --- | --- | ---: | ---: |
| expert gate and up | 24 | [2304, 2304, 128] | 20 NVFP4, 4 Q5_K | 9,512,681,472 | 8.859 |
| expert down | 24 | [1152, 2304, 128] | 20 NVFP4, 4 Q8_0 | 5,265,948,672 | 4.904 |
| token embedding | 1 | [2304, 201024] | Q8_0 | 492,106,752 | 0.458 |
| output head | 1 | [2304, 201024] | Q8_0 | 492,106,752 | 0.458 |
| attention q, output, gate | 72 | [2304, 3072] / [3072, 2304] | Q8_0 | 541,458,432 | 0.504 |
| attention k, v | 48 | [2304, 1024] | Q8_0 | 120,324,096 | 0.112 |
| relative projection | 24 | [2304, 384] | Q8_0 | 22,560,768 | 0.021 |
| router gate | 24 | [2304, 128] | F32 | 28,311,552 | 0.026 |
| loop controllers | 144 | [4608, 64] / [64, 2304] | F32 | 113,246,208 | 0.105 |
| loop query tables | 2 | [2304, 24] | F32 | 442,368 | 0.0004 |
| sink projections | 24 | [2304, 24] | BF16 | 2,654,208 | 0.002 |
| relative bias | 24 | [16, 1024] | F32 | 1,572,864 | 0.001 |
| conv taps (attn, ffn) | 48 | [4, 2304] | F32 | 1,769,472 | 0.002 |
| conv taps (k, v) | 48 | [4, 1024] | F32 | 786,432 | 0.0007 |
| conv projections | 8 | [2304, 32] | BF16 | 1,179,648 | 0.001 |
| residual queries | 48 | [2304] / [2304, 3] | F32 | 516,096 | 0.0005 |
| expert bias | 24 | [128] | F32 | 12,288 | |
| expert scales | 40 | [128] | F32 | 20,480 | |
| norms (attn, ffn, input, output) | 58 | [2304] | F32 | 534,528 | 0.0005 |
| clips | 48 | [128, 24] / [16, 24] | F32 | 331,776 | 0.0003 |
| total | 734 | | | 16,598,564,864 | 15.459 |

The norms row counts 20 `attn_norm`, 24 `ffn_norm`, 12 full-layer input norms and the 2 global norms: 58 tensors of 9,216 bytes. `output_res_query` is in the residual-query row. The total column is authoritative; every row is a subset of it.

### Byte arithmetic

| group | bytes | GiB |
| --- | ---: | ---: |
| routed experts, all 24 blocks | 14,778,630,144 | 13.764 |
| embeddings (token and head) | 984,213,504 | 0.917 |
| attention projections (q, k, v, o, gate, rel) | 684,343,296 | 0.637 |
| router gates | 28,311,552 | 0.026 |
| loop controllers | 113,246,208 | 0.105 |
| everything else (norms, clips, biases, convs, sinks, queries) | 9,820,160 | 0.009 |
| total | 16,598,564,864 | 15.459 |

Weights per expert: 4,478,976 bytes in blocks 0-19 and 6,469,632 in blocks 20-23, mean 4,810,752. All 3,072 experts are 14.78 GB (13.76 GiB), 89% of the file.

KV per token, one slot, K and V together: q4_0 1,152 bytes (576 a side: 512 values plus 64 scale bytes), q8_0 2,176, fp16 4,096. Per full slot at 131072: 144 MiB (q4_0). The window slots do not grow with context: their ring is `window + prompt_batch` = 2048 rows.

| KV format | row bytes | 8 full slots at 131072 | 40 window slots, 2048 rows | conv state | total at 131072 |
| --- | ---: | ---: | ---: | ---: | ---: |
| q4_0 | 1,152 | 1,207,959,552 (1.125 GiB) | 94,371,840 (90.0 MiB) | 3,833,856 | 1,306,165,248 (1.216 GiB) |
| q8_0 | 2,176 | 2,281,701,376 (2.125 GiB) | 178,257,920 (170.0 MiB) | 3,833,856 | 2,459,959,296 (2.291 GiB) |
| fp16 | 4,096 | 4,294,967,296 (4.000 GiB) | 335,544,320 (320.0 MiB) | 3,833,856 | 4,630,511,616 (4.313 GiB) |

Fit on the target machine:

- Card: 8 GiB = 8,589,934,592 bytes. The weights are 1.93x that, so the file never fits whole. Measured: 1,148 of 3,072 experts resident, 4.9 GiB, with q4_0 KV at 131072 and a 1536 MiB reserve. The reserve, the KV and the staging buffer take the rest of the 8 GiB.
- RAM: 32 GiB = 34,359,738,368 bytes. Measured: the 1,924 experts not on the card took 8.9 GiB of RAM in the 2026-11-29 session, with the model file mapped and the process running. The publisher recommends 32 GB.
- Drafter: 402,278,560 bytes in the file, 390,345,280 in tensors (0.364 GiB). It is loaded only with `--draft-model`, and it does not fit beside the expert cache on this card at 131072.
- Encoder: 641,805,760 bytes in the file, 641,781,760 in tensors (0.598 GiB). It runs on the CPU, in RAM, and takes no VRAM.

### DSpark drafter inventory (54 tensors, 390,345,280 bytes)

Three blocks, each with the same set:

| tensor | shape | type | bytes each | count |
| --- | --- | --- | ---: | ---: |
| `attn_q.weight` | [2304, 3072] | Q8_0 | 7,520,256 | 3 |
| `attn_output.weight` | [3072, 2304] | Q8_0 | 7,520,256 | 3 |
| `attn_k.weight` | [2304, 1024] | Q8_0 | 2,506,752 | 3 |
| `attn_v.weight` | [2304, 1024] | Q8_0 | 2,506,752 | 3 |
| `attn_k_ctx.weight` | [2304, 1024] | Q8_0 | 2,506,752 | 3 |
| `attn_v_ctx.weight` | [2304, 1024] | Q8_0 | 2,506,752 | 3 |
| `ffn_gate.weight` | [2304, 9216] | Q8_0 | 22,560,768 | 3 |
| `ffn_up.weight` | [2304, 9216] | Q8_0 | 22,560,768 | 3 |
| `ffn_down.weight` | [9216, 2304] | Q8_0 | 22,560,768 | 3 |
| `attn_norm.weight` | [2304] | F32 | 9,216 | 3 |
| `ffn_norm.weight` | [2304] | F32 | 9,216 | 3 |
| `dflare_norm.weight` | [2304] | F32 | 9,216 | 3 |
| `attn_q_norm.weight` | [128] | F32 | 512 | 3 |
| `attn_k_norm.weight` | [128] | F32 | 512 | 3 |
| `attn_k_ctx_norm.weight` | [128] | F32 | 512 | 3 |

Global tensors:

| tensor | shape | type | bytes |
| --- | --- | --- | ---: |
| `markov_w1.weight` | [256, 201024] | BF16 | 102,924,288 |
| `joint_proj.weight` | [5120, 768] | BF16 | 7,864,320 |
| `joint_proj.bias` | [768] | F32 | 3,072 |
| `dspark_hidden_out.weight` | [256, 2304] | BF16 | 1,179,648 |
| `dspark_hidden_out.bias` | [2304] | F32 | 9,216 |
| `dspark_norm.weight` | [2304] | F32 | 9,216 |
| `mask_embd.weight` | [2304] | F32 | 9,216 |
| `output_norm.weight` | [2304] | F32 | 9,216 |
| `dspark_fuse.weight` | [4, 4] | F32 | 64 |

The Markov table is 26% of the drafter. `dflash.dspark.markov_rank` is 256; `dflash.block_count` 3, `dflash.feed_forward_length` 9216, `dflash.rope.dimension_count` 128, `dflash.rope.freq_base` 1,000,000.

### Picture encoder inventory (422 tensors, 641,781,760 bytes)

| tensor | shape | type | bytes each | count |
| --- | --- | --- | ---: | ---: |
| `v.blk.N.attn_{q,k,v,out}.weight` | [1024, 1024] | BF16 | 2,097,152 | 92 |
| `v.blk.N.attn_{q,k,v,out}.bias` | [1024] | F32 | 4,096 | 92 |
| `v.blk.N.ffn_up.weight` | [1024, 4096] | BF16 | 8,388,608 | 23 |
| `v.blk.N.ffn_down.weight` | [4096, 1024] | BF16 | 8,388,608 | 23 |
| `v.blk.N.ffn_up.bias` | [4096] | F32 | 16,384 | 23 |
| `v.blk.N.ffn_down.bias` | [1024] | F32 | 4,096 | 23 |
| `v.blk.N.ln{1,2}.{weight,bias}` | [1024] | F32 | 4,096 | 92 |
| `v.blk.N.ls{1,2}.weight` | [1024] | F32 | 4,096 | 46 |
| `v.patch_embd.weight` | [20, 20, 3, 1024] | F32 | 4,915,200 | 1 |
| `v.position_embd.weight` | [1024, 1024] | F32 | 4,194,304 | 1 |
| `v.class_embd` | [1024] | F32 | 4,096 | 1 |
| `v.class_position_embd.weight` | [1024] | F32 | 4,096 | 1 |
| `v.pre_ln.{weight,bias}` | [1024] | F32 | 4,096 | 2 |
| `mm.1.weight` | [4096, 4096] | BF16 | 33,554,432 | 1 |
| `mm.2.weight` | [4096, 2304] | BF16 | 18,874,368 | 1 |

Each encoder block is 25,227,264 bytes: 8,388,608 for the four attention matrices, 16,384 for their biases, 16,777,216 for the FFN, 20,480 for the FFN biases, 16,384 for the two norms and 8,192 for the two scales. `clip.vision.block_count` 23, `embedding_length` 1024, `feed_forward_length` 4096, `head_count` 16, `patch_size` 20, `image_size` 640, `spatial_merge_size` 2, `projection_dim` 2304, `projector_type` `inkling2v`.

## Features

- Vision: yes, in a separate file. A 640x640 picture becomes 16x16 = 256 rows of width 2304. The engine refuses `--mmproj` for any arch but `inkling2` or `qwen35moe` (`tests/arch/vision_registry_test.cpp` 34-36). It runs on the CPU and does not use the card.
- MTP: none in the model file, no nextn block. The DSpark drafter is a separate `dflash` file. The engine has the code (`inkling2.cpp` `ds_*`; `inkling2.hpp` 166-199), but the family ships drafting off and the lab default is `draft: False`.
- The DSpark measurement: 63.2 percent of guesses accepted, decode equal to no-draft, 126 fewer experts resident ([BENCH.md](../BENCH.md) 120). Not shipped.
- Tools: yes. The template emits a `tool_declare` system message with a JSON tool list, calls as `<|message_model|>name<|content_invoke_tool_json|>{"name":...,"args":{...}}`, and accepts `<|content_invoke_tool_text|>` for text calls.
- Reasoning efforts: `none` 0.0, `minimal` 0.1, `low` 0.2, `medium` 0.7, `high` 0.9, `xhigh` 0.99, `max` 0.99, from `effort_map` in `tokenizer.chat_template`; default 0.9. The effort is a system message, `Thinking effort level: <number>`; values outside 0.0-0.99 raise. The lab ships `preserve_thinking: False`.
- Reasoning effort does not turn reasoning off: the model card says the minimum does not fully disable it, and compute per token is the 5.4B active figure, not 3.4B.
- Modalities: text and image in, text out. Audio raises in the template.
- Context: `inkling2.context_length` 1,048,576. The engine ships 131072; never lower it.
- Languages: English and general multilingual, per the model card; the card also warns that quality is lower outside English.

## Tokenizer and template

- `tokenizer.ggml.model` `gpt2`, `tokenizer.ggml.pre` `inkling2`. BPE, 424,413 merges.
- Vocabulary: `inkling2.vocab_size` 201,024 padded, `vocab_size_unpadded` 200,058; padded rows are typed `<|unused_NNNNNN|>`.
- Special ids: `eos_token_id` and `eot_token_id` 200006, `padding_token_id` 199999. No BOS and no EOS are added; `clean_spaces` is false.
- Markers: `<|message_user|>`, `<|message_model|>`, `<|message_system|>`, `<|message_tool|>`, `<|content_text|>`, `<|content_xml|>`, `<|content_image|>`, `<|end_message|>`, `<|content_model_end_sampling|>`, `<|content_invoke_tool_json|>`, `<|content_invoke_tool_text|>`.
- Traps: an unknown effort name or a value above 0.99 raises; `max` and `xhigh` both become 0.99. Tool arguments must be a parsed object, not a JSON string, or the template raises. An image is written as `<|content_image|><|unused_200054|>`. Every assistant turn ends with `<|content_model_end_sampling|>`.
- Sampling defaults in the file: `general.sampling.temp` 1.0, `top_k` 0, `top_p` 1.0, `min_p` 0.0. The lab uses Unsloth's recommendation, 1.0 / 1.0 / 0 / 0.0 (temp / top_p / top_k / min_p).

## Benchmarks

As published by Thinking Machines in the model card's evaluation table (section 5, read 2026-12-04). The harness is the one named in the row. Nothing here was reproduced on this rig.

| benchmark | harness | score |
| --- | --- | ---: |
| AA Index (v5.0) | third party | 20.1 |
| Vals Index (v2.2) | third party | 46.5% |
| FrontierCode v2.0 | stirrup v0.2.1 | 15.1% |
| DeepSWE v1.1 | mini-swe-agent v2.4.6 | 48.2% |
| Terminal Bench v4.0 | mini-swe-agent v2.4.6 | 5.6% |
| Terminal Bench v2.1 | Inkling 2 Mini in pi v0.83.0 | 71.6% |
| SWE-bench Pro v2 (Hard), 51 tasks | mini-swe-agent v2.4.6 | 77.9% |
| SWE-bench Multilingual | bash only | 73.7% |
| SWE-bench Verified | bash only | 79.2% |
| SWE-bench Multimodal v2 | mini-swe-agent (vals) | 37.9% |
| Vibe Code Bench v1.1 | openhands (vals) | 77.9% |
| Code Migration v1.1 | pi (vals) | 23.2% |
| Terminal Bench Science v0.1 | mini-swe-agent v2.4.6 | 1.4% |
| PMPP-Hard (AUC, 0-10h) | pi v0.83.0 | 455.82 |
| BrowseComp | with compaction | 79.0% |
| DeepSearchQA | with compaction | 85.3% |
| MCP Atlas | public | 82.7% |
| AA-Briefcase v1.1 | third party | 1263 |
| GDPVal-AA v2.1 | third party | 1319 |
| JobBench | third party | 49.6% |
| AutomationBench-AA v1.0.6 | third party | 41.8% |
| EnterpriseOps-Gym | third party | 42.0% |
| Finance Agent v2.1 | third party | 56.5% |
| Excel Modeling Benchmark v1.1 | third party | 66.0% |
| Tax Agent Bench | third party | 14.1% |
| AA-AnalystAgent | third party | 46.3% |
| Diligence Bench | best harness | 48.6% |
| GDP.pdf | third party | 16.8% |
| PerceptionBench | third party | 57.5% |
| MMMU Pro | standard 10 | 74.9% |
| OmniDocBench v1.6 | third party | 92.8% |
| BabyVision | original / with Python | 53.4 / 88.8% |
| ScreenSpot Pro | original / with Python | 76.5 / 87.7% |
| Charxiv RQ | original / with Python | 80.6 / 88.3% |
| Chartography | original / with Python | 22.1 / 72.5% |
| ZeroBench (main) | original / with Python | 17.0 / 34.0% |
| GroundingME | third party | 55.5% |
| SAGE v1.1 | third party | 85.9% |
| MathVision | third party | 89.0% |
| MuirBench | third party | 77.5% |
| BVB | third party | 68.4% |
| Code2Video-AA | third party | 870 |
| HLE-Diamond | third party | 15.2% |
| HLE (text only) | third party | 30.7% |
| CritPt v2 | full / hard | 31.4 / 17.0% |
| GPQA Diamond | third party | 86.6% |
| Apex 2025 | third party | 34.4% |
| ARC-AGI-1 | third party | 84.5% |
| ARC-AGI-2 | third party | 49.3% |
| MysteryMechanism | third party | 23.0% |
| ProofBench v1.1 | third party | 18.0% |
| AA-LCR v1.1 | third party | 80.0% |
| LongBench v2 | third party | 66.9% |
| GraphWalks BFS | 256K | 69.7% |
| MRCR v2 | 8-needle 256K-512K | 46.4% |
| AA-Omniscience v1.1 | score | -8.6 |
| AA-Omniscience v1.1 | non-hallucination rate | 63.4% |
| ComplexConstraints v1.1 | openhands v1.45.0 | 33.4% |
| FORTRESS (adversarial) | public | 89.5% |
| FORTRESS (benign) | public | 96.4% |
| StrongREJECT | none | 97.8% |
| Misbehavior (lower is better) | internal | 9.8% |
| Covert misbehavior (lower is better) | internal | 8.3% |
| Destructive actions (lower is better) | internal | 10.2% |
| HoneyBench v0.2 (lower is better) | third party | 56.7% |

- The release note gives the same two headline numbers: DeepSWE v1.1 48.2% and Vals Index v2.2 46.5%, and says it leads every open-weights model under 100B parameters on those (https://thinkingmachines.ai/news/inkling-2-mini/, read 2026-12-04).
- Artificial Analysis reports the index at 20, 3.1B unique weights per text token, 38% more output tokens than Qwen3.8 27B for the same score, $0.59 and 9.0 minutes per index task (https://artificialanalysis.ai/articles/inkling-2-mini, 2026-11-20).
- The model card's limitations section: 50.0% on MultiChallenge and 33.4% on ComplexConstraints v1.1, behind Qwen3.8 27B on both.
- Not reproduced here. No harness on this rig runs any of these; the numbers are quoted.

## What it is good for

- Agentic coding and tool use. The publisher targets it, and the DeepSWE and SWE-bench numbers speak to it. The loop buys reasoning without extra output tokens.
- Long context: the header declares 1M tokens; we ship 131072. The card reports long-context gains from the loops on GraphWalks BFS and MRCR v2.
- One machine with 32 GB of RAM and an 8 GB card. The quantized file is 15.47 GiB, and the expert split keeps the hot set on the card and the rest in RAM. The publisher's footprint figure is about 20 GB.
- Pictures: short questions over one image work on this card with the CPU encoder, at 640x640.
- Factual recall is not its strength. The card says looping does not store more facts, and its AA-Omniscience score (-8.6) and non-hallucination rate (63.4%) are in line with models of its size.
- Multi-turn chat and many-constraint instructions are weaker than Qwen3.8 27B, per the card.
- Not for fast long-context decode: 36.2 t/s weighted at 131072 is below the 40 t/s family bar, and batch is refused, so it is a single-user model here.
- Not for a machine that cannot spare RAM for the expert set; the read falls when the free VRAM shrinks (engine log, 2026-11-28).

## Tuning

Shipped by the new lab (`launcher/newlab/hyperlab/services/archs.py` 146-189) and the family row (`.../models.py` 134-153):

| knob | shipped | why |
| --- | --- | --- |
| context | 131072 | the working context; the file allows 1M |
| KV format | `q4_0` | default; q8_0 and fp16 exist in the engine, q4_0 is the only one the family picker offers |
| `--vram-reserve-mib` | 1536 | 949.4 t/s read at 1536 against 494.7 at 256 on a 17,011-token prompt; decode unchanged (engine log, 2026-11-28) |
| `--attn-requant` | `q5_0` | requantizes the six attention matrices at load; answers move a little (`inkling2.cpp` 141-154) |
| `--loop-bf16` | on | loop controllers in BF16, not F32: half their bytes, on a lossy path (same block) |
| `--window` | 1 | every token is its own pass; no draft |
| `--ngram-match` | 2 | the repeat lookup only; `--draft-model` is off |
| `--ngram-guesses` | 7 | the engine's maximum depth for the repeat lookup |
| `--tail-skip` | 2 | drop an uncached expert ranked 2nd or lower on every token of a call |
| `--expert-swaps` | 64 | the shared default |
| `--prompt-batch` | 1024 | prompt tokens one eval takes; the window ring is `1024 + this` |
| `--batch` | 0 | single sequence; any other value is refused |
| temperature | 1.0 | Unsloth recommendation (the file agrees) |
| top_p / top_k / min_p | 1.0 / 0 / 0.0 | Unsloth recommendation (top_k 0 = off) |
| presence | 0.0 | lab default |

Measured knobs:

| change | A | B | verdict |
| --- | ---: | ---: | --- |
| grouped read vs eval (2,048-token read) | 604.8 t/s | 395.6 t/s | grouped stays on |
| reserve 1536 vs 256 MiB (17,011 tokens) | 949.4 t/s | 494.7 t/s | 1536 is the family row |
| KV rotate on vs off (4,264 tokens) | 514.9 t/s | 495.2 t/s | inside the spread |
| arena lending, group 11-12 vs one call a group (12,952 tokens) | 863 t/s | 447 t/s | lending wins when it fits |
| group 14 (12,952 tokens) | 301 t/s | 447 t/s | a layer no longer fits the staging buffer |
| DSpark drafter vs none | equal decode | - | 63.2% accepted, 126 fewer experts |
| per-layer staging slices | off | - | costs more cache than it saves on 8 GB |

### Complete flag table (engine defaults, then what Inkling 2 does)

| flag | default | Inkling 2 |
| --- | --- | --- |
| `--model FILE` | none | the GGUF; `inkling2` or `inkling2_loop` |
| `--mmproj FILE` | empty | `mmproj-BF16.gguf`; text only without it |
| `--serve` | off | the server mode |
| `--max-context N` | 8192 | 131072 shipped; up to 1,048,576 declared |
| `--threads N` | 0 (the CPUs this process may use) | 6 in the measured runs |
| `--cpu-cores LIST` | none | not set in the family row; the measured runs used 6 threads |
| `--cpu-threads LIST` | none | alternative pin form |
| `--vram-reserve-mib N` | -1 (by card size) | 1536 |
| `--phase-swap P,D` | -1,-1 | not used |
| `--vram-pool` | off | not used |
| `--expert-profile FILE` | empty | not used |
| `--pinned-session FILE` | empty | not used |
| `--no-gpu-experts` | off | not used |
| `--any-node` | off (stay near) | not used |
| `--lock-experts` | off | not used |
| `--no-graphs` | off (graphs on) | per-slot graphs, one an application |
| `--kv-whole` | off (grow) | not used |
| `--kv-rotate` | off | on in the measured runs |
| `--kv q4_0, q8_0 or fp16` | q4_0 | q4_0; others selectable, not verified lanes |
| `--window N` | 0 (8, or 4 with recurrent state) | 1 |
| `--mtp` | off | unused: the file has no nextn block |
| `--draft` | on when a block exists and window > 1 | off (no block in the file) |
| `--ngram` | on | on |
| `--mtp-guesses N` | 3 | unused |
| `--ngram-guesses N` | 7 (max 7) | 7 |
| `--ngram-match N`, `--lookup N` | 3 | 2 |
| `--no-draft` | off | used in the measured runs |
| `--draft-model FILE` | empty | a `dflash` file; needs `--kv q4_0` |
| `--expert-swaps N` | 64 | 64 |
| `--expert-policy classic or adaptive` | 0 (classic) | classic |
| `--expert-stage-mib N` | 0 | 0 |
| `--ram-experts-mib N` | -2 (fit free RAM) | empty in the family row; 8.9 GiB held in the release run |
| `--tail-skip N or auto` | 0 | 2 |
| `--skip-weight F` | 0 | not used |
| `--attn-requant q4_0, q5_0 or iq4_nl` | empty (file types) | q5_0 |
| `--loop-bf16` | off | on |
| `--cache-bias F` | 0 | refused: qwen35moe only |
| `--layer-split LIST` | empty (one card) | explicit split refused; `auto` cleared |
| `--batch N`, `--slots N` | 0 | any value but 0 refused |
| `--batch-mtp` | off | unused |
| `--check-batch N` | 0 | debug only |
| `--draft-vocab N` | -1 (guess_vocab = 200058) | unused |
| `--prompt-batch N` | 1024 | 1024 |
| `--stage-mib N` | 0 (128 or 2048) | 0 |
| `--stage-ahead N` | 1024 | 1024 |
| `--stage-read-mib N` | -1 (2048 with 128) | -1 |
| `--cpu-share F` | -1 (by timing) | -1 |
| `--prompt-cache N` | engine default | lab default |
| `--prompt-cache-every N` | engine default | lab default |
| `--conversation-cache-mib N` | engine default | lab default |
| `--conversation-cache-slots N` | engine default | lab default |
| `--conversation-cache-min-tokens N` | engine default | lab default |
| `--conversation-cache-min-free-mib N` | engine default | lab default |
| `--dump-layers` | off | debug checksums |
| `--images LIST` | none | picture input with `--image-pad` |
| `--image-pad N` | -1 | required by `--images` |
| `--top-probs N` | 0 | debug |
| `--max-new N` | 0 (no limit) | client mode |
| `--temperature F` | 0.0 (greedy) | 0.6 |
| `--top-k N` | 20 | 20 |
| `--top-p F` | 1.0 | 0.95 |
| `--min-p F` | 0.0 | 0.0 |
| `--seed N` | 0 | lab default |
| `--tokens`, `--eos-ids`, `--follow` | empty | client mode |
| `--warm` | off | unused |
| `--version`, `--help` | - | - |

Environment switches this arch reads, all debug or A/B and off by default: `INKLING2_GROUP_READ` (0 turns the grouped read off), `INKLING2_STAGE_SLICES` (1 turns per-layer staging on), `INKLING2_SPLIT_READ` (1 reads one token a call), `INKLING2_Q4_CHECK` (1 checks each q4_0 read against a scalar reference), `INKLING2_DS_TRACE` (1 prints drafter stages). The shared debug switches are `STRATA_ROUTE_TAIL_SKIP`, `STRATA_EXPERT_CACHE`, `STRATA_FREEZE_EXPERTS` and `STRATA_POLY_STAGED_TILES`.

### Dead ends, with the evidence that killed each

| entry | evidence |
| --- | --- |
| Worker barriers around the expert path | slower, no number recorded |
| `follow()` scan cadence | no gain; the scan is 92 us a token |
| Re-tier of the resident expert set | no swap fires; order within 2x of optimal |
| Thread count, window size, draft depth, draft cap | inside the noise band (8.2% spread, 7 runs of one binary) |
| Smaller expert cache | about 1.3% a step per 70 experts |
| `--cache-bias` | unreachable; routing runs on the card |
| Server rewrite for overhead | 0.7% ceiling |
| Custom CPU down kernel | about 2% ceiling; bandwidth-bound |
| Copy a missed expert to the card | Qwen 0.31 GB a token at ~13 GB/s = 23.8 ms (42 t/s ceiling) against 5.2 ms from RAM; Flint 63 ms against 13.7 ms |
| PCIe tuning for decode | swap traffic ~45 MB/s, 0.3% of the link; the miss path never crosses PCIe |
| Naive next-layer prefetch | -9% here once a cache exists; MoE-Infinity 147% of on-demand blocking time |
| Static hot-expert pinning | top-32 learned on half a workload covers ~10% of the other half; routing entropy 7.3-7.9 of 8 bits |
| Whole-layer offload (`-n-cpu-moe`) | -12.7% at 6 layers, -31% at 24 |
| Batching for throughput | activation ratio 25% at b1 to 96.7% at b16; batch is a hit-rate tax at decode |
| Learned expert predictors and pre-gating | need retraining; their 85-95% fetch-time baselines are copy-to-GPU designs |
| Cache-aware routing bias | 72.58 -> 71.42 t/s, no hit change |
| UVM, managed memory, zero-copy host memory | the staging path is already better |
| `cudaMallocAsync`, stream-ordered pools | reintroduce the Windows budget risk the VMM pool removes |
| Huge pages on Windows | needs a privilege a normal account lacks |
| FA3 and cuDNN SDPA | FA3 is sm90a only and prefill; SDPA has no q4_0, and 3.0 GB of fp16 KV costs more residency than it wins |
| q8_0 or asymmetric q8-K KV at 128k | 1.44-1.89x the bytes; rotation already buys the quality |
| H2O, SnapKV, PyramidKV, Ada-KV, StreamingLLM on Qwen and Inkling | their wins are batch or memory wins; at batch 1 they only delete information |
| InfiniGen KV offload, PagedAttention, FP8 KV on sm_86 | nothing to fix, or no units to run it |
| EAGLE, Medusa, Hydra, ReDrafter, OWL as shipped | trained heads, no training path; a new weight file breaks the registry contract |
| Full tree verification and lookahead decoding | rows are expert fetches on an 8 GB card |
| Route-latency claims from graphless engines ("73% is launches") | ours already has per-layer graphs |
| DSpark drafter | 63.2% accepted, decode equal to no-draft, 126 fewer experts; costs VRAM |
| Per-layer staging slices | cost more cache than they save on 8 GB; off by default |
| q8_0 or fp16 KV for this family | bytes at 131072 are 2.29 and 4.31 GiB; no measured lane |
| Concurrent sequences (`--batch`) | refused by the loader: one sequence only |
| StreamingLLM window plus sinks on Inkling | deletes information at batch 1 |
| A loop of a varying pass count | the loader refuses it; the fixed 3-pass file is what ships |

The rule for a retry is the same as the workspace one: new hardware, a new upstream change, or a measurement that explains the old loss. A number without a log and a config stays PENDING.

## Engine development notes

- Unit files: `src/hyper/arch/inkling2/model/inkling2.cpp` (1112 lines), `inkling2.hpp` (199), `inkling2.cu` (1447), `inkling2_kernels.hpp` (138). The `.cpp` is the loader, geometry, slots, state and route; the `.cu` is the forward kernels.
- Do not trust `inkling2.hpp` line 14, which says the forward pass is not here yet; the comment is stale and the path is in `inkling2.cu` (`docs/ENGINE_UNITS.md`, trap 5).
- Loop and slot machinery: `slot_of`, `pass_of`, `visit_of`, `next_layer()` (after slot 17's last pass it returns 6, after the last pass it resets to 0), `visits()` (48), `carry_rows()` (4 streams plus 2 banks), `stage_layer()`, `stage_layers()`. `head_key()` and `tail_key()` give each of the 48 applications its own graph.
- The base engine advances the loop in a const call, so `pass_` is mutable (`inkling2.hpp` 228-230). A copy that makes it a plain member breaks the recorder's keys.
- Traps a copy from another arch would break:
  1. `block_count` is the slot count in the root layout; the physical count is the highest `blk.N` present, not the declared number (`inkling2.cpp` 63-73). Trusting `block_count` builds a 48-layer model with no weights past 24.
  2. The root layout's `block_count` may be either 24 or 48 and the loader accepts both, then checks it against the loop geometry (132-137).
  3. The layouts name the loop weights differently: `loop_{attn,k,v,mlp}_{down,gain,forget}` in the root file, `loop_{q,k,v,ffn}_ctrl_*` in the loop file, and the root query tables split per layer (`inkling2.cpp` 267-311). One naming assumption loads the wrong matrices.
  4. Every application owns a KV cache and four convolution taps. A 24-slot copy halves the cache and corrupts the state of the second and third core passes.
  5. There is no rope; a Qwen or Flint copy that builds a rope table is wrong here. A window layer's relative bias must have exactly `sliding_window` columns or the load throws (248-249).
  6. The first block has no `attn_res_query`; a copy that requires it on every layer refuses a valid file, and a copy that defaults it to zero silently drops the residual mix on block 0.
  7. Experts are SiTU, not SiLU; the router is sigmoid plus a per-expert bias, top 8, scaled by 8.0, with no shared expert. A shared-expert copy adds a tensor the file does not have.
  8. `head_dim` must be 64 or 128, the query/KV ratio at most 4, and value length equal to key length, or `ink_attend()` is not built for the shape (`inkling2.cpp` 90-94).
  9. `--attn-requant` and `--loop-bf16` belong to this arch; other loaders reject them (`docs/ENGINE_UNITS.md`, trap 4).
  10. A DSpark drafter is a separate `dflash` file, not a nextn layer, and it reads q4_0 rows, so a drafter with q8_0 or fp16 is refused, not turned off (`inkling2.cpp` 55-59).
  11. `stage_layer()` returns a slice key, not a layer index, and `stage_layers()` also sizes the staging buffer (`docs/ENGINE_UNITS.md`, trap 11).
  12. The 48 slots are not ordered by pass: slots 0-23 are pass 0, 24-35 pass 1, 36-47 pass 2. A copy that iterates `il` and `pass` in the wrong order writes a later pass into an earlier slot.
- Tests that pin the unit:
  - `poly_ink_kv_fmt_test` (`src/hyper/arch/inkling2/tests/model/ink_kv_fmt_test.cu`) writes the same K/V into q4_0, q8_0 and fp16 caches and checks each lane against a host reference; it needs a card and exits 77 without one. It pins the three formats and the attention read, not the slot arithmetic.
  - `tests/arch/vision_registry_test.cpp` pins the `inkling2v` projector, the `--mmproj` refusal for other arches, and the help text naming `inkling2`.
  - `tests/arch/registry_parity_test.py` pins the six accepted arch strings, the legacy lab's `inkling2_loop` refusal, and the server projector.
  - `tests/speed/perf_model_test.py` carries the 40.0 t/s family target; it is a target, not a measurement.
  - No test pins `slot_of`, `next_layer` or `visits`. The loop arithmetic is checked only by a live run. That is a gap; the command that would settle it is in Status.

## Status

Measured numbers, with the date and the run they came from. Engine clock unless the row says otherwise.

| date | run | measured |
| --- | --- | --- |
| 2026-11-24 | grouped read A/B, 2,048 tokens, same binary | 604.8 / 603.6 t/s prefill and 33.3 / 33.1 t/s decode grouped; 395.6 / 410.5 t/s prefill on the eval path; previous best build 575 / 30.5 |
| 2026-11-24 | 12,952-token server read | 447 t/s grouped (29 s) against 463 t/s eval (28 s); expert cache 39.8% against 7.1% |
| 2026-11-24 | arena lending, 12,952 tokens | 863 t/s with group 11-12 and 896 MiB borrowed from the cache; group 14 took 43 s twice (301 t/s); 2,048 tokens 603.7 / 603.4 with group 2 and no borrow |
| 2026-11-24 | owner run, 13,699 tokens | 415 t/s (33 s), baseline commit `484c793d5` |
| 2026-11-24 | build of that date, 13,699 tokens | 932.9 t/s read, 41.5 t/s decode, 1,049 experts, cache hit 89.4 percent ([BENCH.md](../BENCH.md) 118) |
| 2026-11-24 | picture, 13,699 tokens | 851.8 t/s read with the CPU encoder ([BENCH.md](../BENCH.md) 119) |
| 2026-11-24 | DSpark drafter, 13,699 tokens | 63.2% of guesses accepted, decode equal to no-draft, 126 fewer experts ([BENCH.md](../BENCH.md) 120) |
| 2026-11-26 | q4_0 build, picture and a short question | 282 prompt tokens, then a correct description |
| 2026-11-27 | `strata-vision`, 8 threads | `mmproj-BF16.gguf` loads in 1.0 s, width 2304; 640x640 encodes in about 11 s on 8 threads and 21 s on 2 free cores; 1280x720 encodes to 576 rows in a 32x18 grid in 27-36 s; the first picture after load is slower |
| 2026-11-28 | reserve A/B, 17,011 tokens | 256 MiB reserve: 494.7 t/s read, 36.7 t/s decode, 1,106 experts; 1536 MiB: 949.4 t/s, 36.4 t/s, 818 experts |
| 2026-11-28 | 4,264 tokens | 495.2 t/s read at 256 MiB against 788.1 at 1536; decode 40.0 against 40.2 |
| 2026-11-28 | current build against `hyper-2026-11-28-2057.exe`, 4,264 tokens | 495.2 against 501.8 t/s; the engine edits of 21:16-21:59 cost nothing |
| 2026-11-28 | KV rotate on against off, 4,264 tokens | 514.9 against 495.2 t/s, inside the spread |
| 2026-11-29 | release session, 60 requests, 15,840 to 71,274 prompt tokens | 15,840 fresh tokens in 16,633 ms = 952.3 t/s; 49,074 generated in 1,357,235 decode ms = 36.2 t/s weighted, min 30.2, median 37.6, max 45.0; partial reads 558 in 2,362 ms (236 t/s), 881 in 3,147 ms (280 t/s) |
| 2026-11-29 | same session, memory | load 9.2 s; 1,148 of 3,072 experts in VRAM (4.9 GiB); the other 8.9 GiB of experts held in RAM; `--window 1 --lookup 2 --tail-skip 2`, q4_0, rotate, `--attn-requant q5_0`, `--loop-bf16`, `--no-draft` ([BENCH.md](../BENCH.md) 81, 88-91) |
| 2026-12-01 | Linux, WSL2 Ubuntu 24.04.5, CUDA 13.0, lane 86, Ninja | `READY 4096` in 99.8 s; 1,100 of 3,072 experts in VRAM (4.6 GiB), 11 CPU threads; `/health` at 112 s after start; 22 prompt tokens in 1.2 s (18.5 t/s), 50 generated in 3.0 s (27.9 t/s) ([CHANGELOG.md](../../CHANGELOG.md) 5-9) |

- PROVEN on Windows, compute 86, 8 GB card: load, prefill, decode and pictures.
- PROVEN on Linux, lane 86 only, at 4096 context: load, `/health`, one chat reply. Not a speed claim.
- PENDING: the standard workloads in [BENCH.md](../BENCH.md) 101. Command: `hyper_lab.bat`, the `inkling2` preset, the standard prompt.
- PENDING: the 128k decode bar is 40 t/s; the measured 36.2 is short. Command: the same run at 131072 with `--max-new` long enough to leave the first-token cost behind.
- PENDING: q8_0 and fp16 are in the engine and in the arch row but are not verified lanes. Command: `hyper --model <file> --kv q8_0 --max-context 131072 --serve`, then the same prompt as the q4_0 row; repeat with `--kv fp16`.
- PENDING: window 1 against window 8 on this file. Command: two runs, `--window 1` and `--window 8`, same prompt and config, engine clock.
- PENDING: the Linux number is a 4096-token smoke run; a 131072 run on the same lane would settle the long-context Linux row. Command: the same WSL2 build with `--max-context 131072` and the standard prompt.
- PENDING: the loop machinery has no unit test. Command: `ctest -R poly_ink_kv_fmt_test` covers the KV formats only; a slot/pass test would have to be added (not done here).
- REFUSED by the engine: `--batch` other than 0, an explicit `--layer-split`, a KV format other than q4_0, q8_0 or fp16, a loop of a varying pass count, a core wider than two blocks, a drafter with a non-q4_0 cache, more than four residual streams. The legacy lab also refuses `inkling2_loop`.

## Run it

1. Open `hyper_lab.bat`.
2. On Models, press `O` and scan the folder. The lab adds a file whose arch is `inkling2` or `inkling2_loop`.
3. On Launchers, select the file. The preset is `inkling2`, then press `Enter`; the lab writes the run config and starts the server on port 8080.

The shipped run is 131072 context, q4_0 KV, window 1, repeat lookup match 2, tail skip 2, 1536 MiB VRAM reserve, `--attn-requant q5_0` and `--loop-bf16`. `--draft-model` stays off. To use q8_0 or fp16, pass `--kv` on the engine command; the family picker does not offer them.

The pictures stage needs the llama.cpp patch in `third_party/records/llama.cpp/patches/inkling2v/` applied by `tools/vision/Add-Inkling2v.ps1` before the encoder is built. The script is safe to run again and refuses a llama.cpp version it was not written for (the engine's troubleshooting table in `docs/BUILD.md`).
