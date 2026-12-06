# Flint 40B-A2.5B

Back to [MODELS.md](../MODELS.md).

Flint is a mixture-of-experts model: 256 experts, 6 routed for each token, plus 2 shared ones. It
is the second family. Its attention is not uniform. 35 of the 49 blocks attend only the last 513
tokens and turn their queries and keys by the position; the other 14 attend every token so far and
carry no position at all. The engine reads it through the `flint` architecture.

The file on this PC is `flint-UD-Q4_K_XL.gguf`, one shard, 25,054,688,704 bytes. Its 779 tensors
total 25,049,218,176 bytes of weights; the rest is header and alignment.

## Identity

| item | value | source |
| --- | --- | --- |
| family | Flint 40B-A2.5B | `dev/docs/REGISTRY.md` |
| GGUF arch string | `flint` | `general.architecture` |
| file on this PC | `flint-UD-Q4_K_XL.gguf`, one shard, no split keys | header |
| size | 25,054,688,704 bytes, 23.33 GiB | file size |
| quant seen here | UD-Q4_K_XL only; `general.file_type` 15 | header |
| self-declared name | Flint Preview; `general.size_label` 256x2.1B | header |
| parameters | 39.8B total, about 2.5B active | `dev/docs/MODELS.md:149` |
| quantizer | Unsloth | `general.quantized_by` |
| calibration | 687 chunks, 531 entries, imatrix `unsloth_calibration_flint-preview.txt` | `quantize.imatrix.*` |
| release date | PENDING, from the model card at `general.repo_url` | not read |
| publisher | PENDING, from the model card at `general.repo_url` | not read |
| licence | PENDING for the terms; `general.license` is `other`, `general.license.name` is `flint-preview` | header |

The header names only the Unsloth organisation (`general.repo_url` is `https://huggingface.co/unsloth`)
and the repo name `flint-preview-GGUF` inside `quantize.imatrix.file`. It names no original
publisher, no date, and no benchmark. None of the three is guessed here.

## Architecture

| part | value | what it means in plain words |
| --- | --- | --- |
| blocks | 49, one attention and one FFN each | one residual stream, no extra block |
| dense FFN blocks | 2, the first two | blocks 0 and 1 use a plain SwiGLU |
| expert FFN blocks | 47 | blocks 2 to 48 route each token |
| experts | 256, 6 routed, width 512 | each token picks 6 small FFNs |
| shared experts | 2, width 1024, ungated | both run for every token, outside the pick |
| router | `ffn_gate_inp`, 2048 to 256, BF16 | one score a layer for each expert |
| embedding | 2048 | one token is 2048 values wide |
| heads | 32 query, 4 KV, 128 wide | 8 query heads share one key and value head |
| window | 513 tokens, 35 of 49 layers | a ring of keys and values, not the full history |
| full attention | 14 layers, no rope | every token so far, with no position at all |
| rope | 128 of 128, base 10000 | the whole head turns |
| norm | RMS, epsilon 1e-6 | one before attention, one before the FFN |
| gate | sigmoid, picks normalised then scaled by 1.0 | not a softmax |
| context | 262144 declared | `flint.context_length` |

`attention.sliding_window_pattern` and `attention.rope_pattern` are lists of 49 flags, and in this
file they are identical. Both are false on blocks 0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45
and 48, and true on the other 35. So every windowed block has a position and every full block has
none. `flint.cpp:99-100` reads the two flags apart, because another Flint file could pair them
differently.

`blk.N.attn_sinks.weight` is 32 floats, one learned logit a head, added to each softmax. It weighs
no value. It is in all 49 blocks, 6,272 bytes in total.

### The tensors every block carries

Shapes are the GGUF shape, innermost first. Types are the ones this file uses; the per-block table
below names the blocks where they differ.

| tensor | shape | type | bytes |
| --- | --- | ---: | ---: |
| `attn_norm.weight` | [2048] | F32 | 8,192 |
| `attn_q.weight` | [2048, 4096] | Q8_0 (42 blocks), Q5_K (7) | 8,912,896 or 5,767,168 |
| `attn_k.weight` | [2048, 512] | Q8_0 (42), Q5_K (7) | 1,114,112 or 720,896 |
| `attn_v.weight` | [2048, 512] | Q8_0 (42), Q5_K (7) | 1,114,112 or 720,896 |
| `attn_output.weight` | [4096, 2048] | Q8_0 (42), Q5_K (7) | 8,912,896 or 5,767,168 |
| `attn_q_norm.weight` | [128] | F32 | 512 |
| `attn_k_norm.weight` | [128] | F32 | 512 |
| `attn_sinks.weight` | [32] | F32 | 128 |
| `ffn_norm.weight` | [2048] | F32 | 8,192 |

Dense blocks 0 and 1 add `ffn_gate.weight` [2048, 6144], `ffn_up.weight` [2048, 6144] and
`ffn_down.weight` [6144, 2048], all Q8_0, 13,369,344 bytes each.

Expert blocks add seven tensors:

| tensor | shape | type in this file |
| --- | --- | --- |
| `ffn_gate_inp.weight` | [2048, 256] | BF16 |
| `ffn_gate_exps.weight` | [2048, 512, 256] | Q5_K, IQ4_XS, Q4_K or IQ3_S |
| `ffn_up_exps.weight` | [2048, 512, 256] | same as the gate of that block |
| `ffn_down_exps.weight` | [512, 2048, 256] | Q5_K, IQ4_XS, Q6_K or Q8_0 |
| `ffn_gate_shexp.weight` | [2048, 1024] | Q8_0, Q5_K or IQ4_XS |
| `ffn_up_shexp.weight` | [2048, 1024] | same as the shared gate |
| `ffn_down_shexp.weight` | [1024, 2048] | same as the shared gate |

`ffn_gate_inp.weight` is 1,048,576 bytes a block, 49,283,072 bytes in total. The three shared
tensors are 2,228,224 bytes each at Q8_0 and 1,441,792 each at Q5_K.

### Per-block table

`attn` is the type of the four q/k/v/o matrices. `exps` is down/gate/up for the routed experts.
`block` is every tensor of that block summed, norms and sinks included.

| block | attn kind | rope | attn | ffn | exps d/g/u | shexp | block MiB |
| ---: | --- | --- | --- | --- | --- | --- | ---: |
| 0 | full | none | Q8_0 | dense | dense | - | 57.4 |
| 1 | full | none | Q8_0 | dense | dense | - | 57.4 |
| 2 | window | rope | Q8_0 | expert | Q5_K/IQ3_S/IQ3_S | Q8_0 | 422.5 |
| 3 | window | rope | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 4 | window | rope | Q8_0 | expert | Q8_0/Q5_K/Q5_K | Q8_0 | 650.5 |
| 5 | full | none | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 6 | window | rope | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 7 | window | rope | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 8 | window | rope | Q8_0 | expert | Q6_K/Q5_K/Q5_K | Q8_0 | 588.5 |
| 9 | full | none | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 10 | window | rope | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 11 | window | rope | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 12 | window | rope | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 13 | full | none | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 14 | window | rope | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 15 | window | rope | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 16 | window | rope | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 17 | full | none | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 18 | window | rope | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 19 | window | rope | Q5_K | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q8_0 | 427.8 |
| 20 | window | rope | Q8_0 | expert | Q5_K/IQ4_XS/IQ4_XS | Q8_0 | 474.5 |
| 21 | full | none | Q8_0 | expert | Q5_K/Q4_K/Q4_K | Q8_0 | 490.5 |
| 22 | window | rope | Q8_0 | expert | Q5_K/Q4_K/Q4_K | Q8_0 | 490.5 |
| 23 | window | rope | Q8_0 | expert | Q5_K/Q4_K/Q4_K | Q8_0 | 490.5 |
| 24 | window | rope | Q8_0 | expert | Q5_K/IQ4_XS/IQ4_XS | Q5_K | 472.3 |
| 25 | full | none | Q8_0 | expert | Q5_K/IQ4_XS/IQ4_XS | Q5_K | 472.3 |
| 26 | window | rope | Q5_K | expert | Q5_K/IQ4_XS/IQ4_XS | Q8_0 | 467.8 |
| 27 | window | rope | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q8_0 | 554.5 |
| 28 | window | rope | Q8_0 | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q5_K | 432.3 |
| 29 | full | none | Q8_0 | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q8_0 | 434.5 |
| 30 | window | rope | Q8_0 | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q8_0 | 434.5 |
| 31 | window | rope | Q8_0 | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q8_0 | 434.5 |
| 32 | window | rope | Q8_0 | expert | Q5_K/Q5_K/Q5_K | Q5_K | 552.3 |
| 33 | full | none | Q8_0 | expert | Q5_K/IQ4_XS/IQ4_XS | Q8_0 | 474.5 |
| 34 | window | rope | Q8_0 | expert | Q5_K/IQ4_XS/IQ4_XS | Q5_K | 472.3 |
| 35 | window | rope | Q5_K | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q5_K | 425.5 |
| 36 | window | rope | Q8_0 | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q8_0 | 434.5 |
| 37 | full | none | Q8_0 | expert | Q5_K/IQ4_XS/IQ4_XS | Q5_K | 472.3 |
| 38 | window | rope | Q8_0 | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q5_K | 432.3 |
| 39 | window | rope | Q5_K | expert | Q5_K/IQ4_XS/IQ4_XS | Q5_K | 465.5 |
| 40 | window | rope | Q8_0 | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q5_K | 432.3 |
| 41 | full | none | Q8_0 | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q8_0 | 434.5 |
| 42 | window | rope | Q8_0 | expert | IQ4_XS/IQ4_XS/IQ4_XS | IQ4_XS | 431.3 |
| 43 | window | rope | Q5_K | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q5_K | 425.5 |
| 44 | window | rope | Q8_0 | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q5_K | 432.3 |
| 45 | full | none | Q5_K | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q8_0 | 427.8 |
| 46 | window | rope | Q5_K | expert | Q5_K/IQ4_XS/IQ4_XS | Q8_0 | 467.8 |
| 47 | window | rope | Q8_0 | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q8_0 | 434.5 |
| 48 | full | none | Q8_0 | expert | IQ4_XS/IQ4_XS/IQ4_XS | Q8_0 | 434.5 |

The 14 full blocks are 0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45 and 48. The seven blocks
with Q5_K attention are 19, 26, 35, 39, 43, 45 and 46. Block 4 is the largest because its down
experts are Q8_0. Block 46 is the one that made the engine turn on its half-sum guard.

### Tensor inventory by role

| role | tensors | shape | types | bytes | GiB |
| --- | ---: | --- | --- | ---: | ---: |
| token embedding | 1 | [2048, 150144] | Q8_0 | 326,713,344 | 0.304 |
| output head | 1 | [2048, 150144] | Q8_0 | 326,713,344 | 0.304 |
| output norm | 1 | [2048] | F32 | 8,192 | 0.000 |
| attention q, k, v, o | 196 | [2048, 4096] and [2048, 512] | Q8_0, Q5_K | 933,101,568 | 0.869 |
| q and k norms | 98 | [128] | F32 | 50,176 | 0.000 |
| attention sinks | 49 | [32] | F32 | 6,272 | 0.000 |
| block norms | 98 | [2048] | F32 | 802,816 | 0.001 |
| dense FFN | 6 | [2048, 6144] and [6144, 2048] | Q8_0 | 80,216,064 | 0.075 |
| router | 47 | [2048, 256] | BF16 | 49,283,072 | 0.046 |
| routed experts | 141 | [2048, 512, 256] and [512, 2048, 256] | Q5_K, IQ4_XS, Q4_K, IQ3_S, Q6_K, Q8_0 | 23,049,797,632 | 21.467 |
| shared experts | 141 | [2048, 1024] and [1024, 2048] | Q8_0, Q5_K, IQ4_XS | 282,525,696 | 0.263 |
| **total** | **779** | | | **25,049,218,176** | **23.328** |

### Byte arithmetic

- One routed expert is three matrices of 1,048,576 values. At Q5_K that is 2,162,688 bytes
  (2.06 MiB); at IQ4_XS 1,671,168 bytes (1.59 MiB); at Q4_K 1,769,472 bytes (1.69 MiB).
- Expert slots: 47 blocks x 256 = 12,032. At Q5_K every slot would be 24.2 GiB; this file mixes
  quants and lands at 21.467 GiB.
- KV is q4_0. One head is 128 values, so a K row of 4 heads is 512 values: 256 bytes of quants
  plus 16 scales of 2 bytes, 288 bytes. K and V make 576 bytes a layer-token.
- Only the 14 full layers grow with depth: 8,064 bytes a token. At 131072 that is 1,008.0 MiB;
  at the file's 262144 it is 2,016.0 MiB.
- The 35 window layers hold a ring of `min(max_context, window + prompt_batch)` rows, 1537 at
  batch 1024 (`flint.cpp:136-137`). That is 35 x 1537 x 576 = 29.6 MiB, whatever the context.
- Total KV at 131072 is about 1,037.6 MiB. For comparison, q8_0 is 1,904.0 MiB and fp16 3,584.0
  MiB over the same 14 layers.
- On an 8 GB card: attention 889.9 MiB, embedding and head 623.1 MiB, KV 1,037.6 MiB. That leaves
  about 5,641 MiB of the reported 8,192 MiB before the driver reserve, and the measured run kept
  4.5 GiB of experts on the card.

## Features

| feature | state | source |
| --- | --- | --- |
| vision | no. No projector tensor and no mmproj key; the server refuses a picture and names `flint` | `tests/arch/vision_registry_test.cpp:44-47`, `MODELS.md:189` |
| MTP | no. 779 tensors, none a nextn or draft block; the engine has no drafter for this arch | header, `REGISTRY.md` MTP row |
| tool calling | yes, by template: `<tool_call>`, `<arg_key>`, `<arg_value>`, `<|observation|>` | `tokenizer.chat_template` |
| reasoning | yes, a `<think>` block; the template strips a typed one out of user text | `tokenizer.chat_template` |
| modalities | text only | header |
| max context | 262144 in the file; we ship 131072 | `flint.context_length`, `LAUNCHERS.md:53` |

## Tokenizer and template

| item | value | source |
| --- | --- | --- |
| vocabulary | 150,144 tokens | `tokenizer.ggml.tokens` length |
| merges | 149,744 | `tokenizer.ggml.merges` length |
| model and pre-tokenizer | `gpt2` BPE, pre `flint` | `tokenizer.ggml.model`, `.pre` |
| BOS | id 150000, and `add_bos_token` is false | `tokenizer.ggml.bos_token_id` |
| EOS | id 150001; padding is the same id | `tokenizer.ggml.eos_token_id` |
| other end ids | 150001, 150003, 150005, 150018 | `tokenizer.ggml.eog_token_ids` |
| template size | 2,328 bytes | `tokenizer.chat_template` length |

Traps:

- Do not prepend BOS. `add_bos_token` is false and 150000 is not in the end-id list.
- The template escapes eight literal markers in printed text, strips NUL and `<think>`, and passes
  everything else unchanged.
- The tool preamble is a synthetic `<|system|>` message, placed before the first non-system
  message, or at the end when every message is a system message.
- 149,744 merges against 150,144 tokens leaves 400 tokens no merge builds; they must arrive as ids.
- The header declares its own sampling, temp 1.0, `top_k` 20, `top_p` 0.95. The shipped launcher row
  now uses the same 1.0 / 0.95 / 20 / 0, which is also Recursive's and Unsloth's recommendation.
- The output head has 150,144 rows, one for each token id. There is no unused tail to mask.

## Benchmarks

No published score was read for this page, and none was reproduced here. The whole published set
is PENDING. What is missing, and the command that settles each row:

| field | value | how to settle it |
| --- | --- | --- |
| release date | PENDING | read the card at `general.repo_url` |
| publisher | PENDING | same card |
| licence terms | PENDING | same card, or its `LICENSE` file |
| every benchmark row the card prints | PENDING | same card |

`huggingface-cli download <org>/flint-preview-GGUF README.md` would fetch the card. The org is
`unsloth` (`general.repo_url`); the repo name is the one inside `quantize.imatrix.file`. Nothing
else on disk carries a published score for this family.

Our own numbers are not a benchmark set. They are single runs, listed in Status below, and the two
release rows in `dev/docs/BENCH.md` (`:80` at 128K and `:100` for the A/B) are still PENDING.

## What it is good for

- Long single conversations. A 114,819-token prompt was read and answered on this rig, so the 100k
  range is a demonstrated depth, not a claim.
- Work where a short local window is enough: 35 of 49 blocks never look past 513 tokens, so the
  cost of depth sits in 14 layers, not 49.
- Machine-readable output. The template carries a tool format, an observation channel and a
  reasoning block, so an agent loop needs no extra wrapper.
- Not for pictures, not for draft-accelerated decoding, and not for a fast first token on a cold
  file: the 23.33 GiB file is read once before decode goes flat.
- Hardware: an 8 GB card and 32 GB of RAM, which is the measured rig. At 131072 the `q4_0` KV is
  about 1.0 GiB, most experts live outside the card, and the process holds 23.07 GB of RAM.

## Tuning

Shipped settings for this family, from the canonical launcher row (`dev/docs/LAUNCHERS.md:51-71`):

| knob | shipped | reason |
| --- | --- | --- |
| `--max-context` | 131072 | the working context; the file declares 262144 |
| `--kv` | `q4_0` | default and target; `q8_0` and `fp16` are opt-in |
| `--kv-rotate` | on | one Hadamard transform a head; needs a 64, 128 or 256 wide head |
| `--prompt-batch` | 1024 | the batch for every family; also sizes the window rings |
| `--window` | 1 | one token a pass; there is no drafter to fill a wider pass |
| `--tail-skip` | 2 | leaves out experts every token ranks low |
| `--expert-swaps` | 64 | experts moved onto the card during an answer |
| `--expert-policy` | adaptive | the default policy |
| `--vram-reserve-mib` | auto | the engine sizes the reserve |
| `--threads` | auto | CPU threads for the experts outside VRAM |
| `--ram-experts-mib` | -1 | holds every expert outside VRAM in RAM |
| `--draft` | off | no draft head exists for this arch |
| `--mtp` | off | no nextn block in the file |
| `--ngram` | on, 7 guesses, match 0 | the repeat lookup, independent of any block |
| sampling | 1.0 / 0.95 / 20 / 0 | the launcher row, `LAUNCHERS.md:72` |

Flag rules that matter here (`dev/docs/LAUNCHERS.md:147-175`):

- `--kv` takes `q4_0`, `q8_0` or `fp16`. `int8` and `int8k` are refused by name.
- Sampling lives in the JSON `sampling` block, not in engine flags.
- `--expert-profile` takes a file of expert use counts; `--cache-bias` is unreachable because
  routing runs on the card.
- The CPU core pin is set in the lab only; it is not a launcher field.

Dead ends, with the number that closed each one (`docs/perf/DEAD_ENDS.md`):

| idea | measurement that killed it | scope |
| --- | --- | --- |
| Copy a missed expert to the card and compute it there | 63 ms a token against 13.7 ms to read the same bytes from RAM | Flint, 2026-12-04 research pass |
| Naive next-layer expert prefetch | -9% once a cache exists | measured here, Qwen file |
| Static hot-expert pinning | top-32 learned on half a workload covers about 10% of the other half; routing entropy 7.3-7.9 of 8 bits | measured here |
| Whole-layer offload (`-n-cpu-moe`) | -12.7% at 6 layers, -31% at 24 | clean sweep |
| Batching for throughput | activation 25% at b1 to 96.7% at b16; batch is a hit-rate tax at decode | measured here |
| `--cache-bias` | 72.58 to 71.42 t/s, no hit change | measured here |
| q8_0 or asymmetric q8-K KV at 128k | 1.44-1.89x the bytes; rotation already buys the quality | measured here |
| Smaller expert cache | about 1.3% a token per 70 experts, below the noise band | measured here |
| Custom CPU down kernel | about 2% ceiling; the path is bandwidth-bound | measured here |
| FA3 / cuDNN SDPA with fp16 KV | FA3 is sm90a only; fp16 KV has no q4_0 and costs 3.0 GB of residency | research pass |
| EAGLE / Medusa / Hydra / ReDrafter / OWL | trained heads, no training path, a new file breaks the registry | research pass |
| H2O / SnapKV / PyramidKV / Ada-KV eviction | batch or memory wins; at batch 1 they only delete information | research pass |

Two more results are specific to this family and are tuning facts, not dead ends: a window above 1
gains nothing without a drafter (`LAUNCHERS.md:78`), and growing the expert cache past the card's
room costs KV, 2,515 to 2,205 slots on the 2026-11-27 run (`docs/memory/runs.md:76`).

## Engine development notes

Files: `dev/src/hyper/flint.hpp` and `dev/src/hyper/flint.cpp`. One `Block` per layer holds the
weight handles, the sink logits and the caches; `blocks_` is indexed by layer number.

What would silently break a copy of another arch:

- **The two per-layer flag lists.** `B.swa` and `B.rope` come from separate metadata arrays. A
  quarter-of-layers rule copied from another arch gives a different model, not a slower one.
- **The full blocks take no rope.** `n_rot` is `B.rope ? head_dim_ : 0` (`flint.cpp:425`). Turning
  a position on those 14 layers moves every score.
- **The sink logit.** `attn_sinks.weight` goes into both attention calls. Dropping it removes a
  term from every softmax and the answer stays fluent.
- **Norm then rope, fused, per head.** `head_norm_rope` reads the 128 values of one head, applies
  the RMS norm, then the rotation, then the optional Hadamard pass (`flint.cpp:427-431`).
- **The gate is a sigmoid and the picks are renormalised.** `expert_gating_func` must be 2 or the
  load throws; `expert_weights_norm` is true and `expert_weights_scale` is 1.0.
- **A window layer's cache is a ring** of `min(max_context, window + rows)` rows, read as runs
  (`flint.cpp:136-137`, `window_runs`). A full-context ring there wastes 35 times the memory.
- **The clamps differ from the other arches.** `clamp_exp_` is infinite because this arch puts no
  limit on a SwiGLU input, and `half_sum_guard_` is on because block 46's down experts sum past a
  half's 65,504 (`flint.cpp:86-90`).
- **The output matrix is its own tensor** at Q8_0, so it is never tied to `token_embd`.

Refusals at load: keys and values of different widths, a head width not a multiple of 4, a head
above 256, a `q4_0` or `q8_0` cache on a head not a multiple of 32, `--kv-rotate` on a head that is
not 64, 128 or 256, a gate function that is not 2, and a `rope.dimension_count` that differs from
`attention.key_length` (`flint.cpp:52-83`).

Tests that pin the arch: `tests/arch/registry_parity_test.py` (the `flint` row in engine, server
and lab, and `vision` false in both), `tests/arch/vision_registry_test.cpp` (the refusal names the
arch, there is no projector, `--help` leaves flint out of the picture list),
`tests/speed/perf_model_test.py` (target 80 t/s) and `tests/prod/docs_contract_test.py`. There is
no dedicated flint unit test; the arch is covered by those shared tests.

Not implemented: a drafter, a picture path, and any file whose gate is not a sigmoid.

## Status

Measured on this PC. Each row names its date and its source.

| item | status | measurement | date, source |
| --- | --- | --- | --- |
| load | PROVEN | 14.6 s; 2,578 of 12,032 expert slots (4.5 GiB) on the card, 17.0 GiB outside VRAM in RAM | 2026-11-27, `runs.md:75` |
| decode, 114,819 tokens | PROVEN | 29.6 t/s, 12,167 generated, expert hit 33.1% | 2026-11-27, `runs.md:77` |
| decode across 90-115k | PROVEN | 28.5-30.6 t/s | 2026-11-27, `runs.md:79` |
| decode near 36k | PROVEN | 42.2-47.4 t/s | 2026-11-27, `runs.md:79` |
| cold read | PROVEN | 622 t/s at 90,485; 1,162 t/s at 32,975; 1,463 t/s at 13,213 | 2026-11-27, `runs.md:78` |
| disk during decode | PROVEN | 23.07 GB read once, then flat; no NVMe reads in decode | 2026-11-27, `runs.md:80` |
| KV growth cost | PROVEN | cache 2,515 to 2,357 to 2,205 slots (3.87 GiB) as the KV grew | 2026-11-27, `runs.md:76` |
| short first run | PROVEN | 11,437 read at about 1,500 t/s; 56-57 t/s decode; cache hit 47.8% | 2026-11-18, `runs.md:104-108` |
| second session | PROVEN | 19,773 prompt from checkpoint, 47.7 t/s, 1,975 tokens in 46 s, cache 38.6% | 2026-11-18, `runs.md:110` |
| memory on that run | PROVEN | RAM 28.9 of 31.2 GB; GPU dedicated 7.2 of 8.0 GB; all experts mapped | 2026-11-18, `runs.md:112` |
| release row, 128K | PENDING | the row in `BENCH.md` is empty | `BENCH.md:80` |
| same-binary A/B | PENDING | none for this arch | `BENCH.md:100` |
| run at 131072 | PENDING | the deepest run had a 114,819-token prompt | `runs.md:77` |
| published benchmarks | PENDING | the model card was not read | this page |
| drafter | PENDING | no such block in the file | header |
| pictures | REFUSED | no projector exists; a request is refused by name | `vision_registry_test.cpp` |
| a gate that is not sigmoid | REFUSED | the load throws | `flint.cpp:70` |

Numbers: [BENCH.md](../BENCH.md). Status matrix: [MODELS.md](../MODELS.md#status). The 2026-11-27
and 2026-11-18 runs are single runs, not same-binary A/B, and the 2026-11-18 machine was busy with
two other sessions.

The measured decode is far under the 80 t/s target in `tests/speed/perf_model_test.py` at 100k,
and near it at short context. Both are recorded as they are.

## Run it

1. Open `hyper_lab.bat`.
2. On Models press `O` and add the folder that holds `flint-UD-Q4_K_XL.gguf`. The lab adds the file
   when the architecture is `flint`.
3. On Launchers select the file and press `Enter`.

The 128K preset sets context 131072, `q4_0`, rotate on, batch 1024, window 1, tail-skip 2, the
repeat lookup on with 7 guesses, draft and MTP off, and `--ram-experts-mib -1`. The first load
reads 23.33 GB from disk; the progress bar is real for this family because every expert is mapped.
