# Qwen3.6-35B-A3B

Back to [MODELS.md](../MODELS.md).

Qwen3.6-35B-A3B is a sparse mixture-of-experts model from Qwen (Alibaba), released April 2026
under Apache-2.0. The engine runs it as arch `qwen35moe`, with aliases `clover_moe` (text-only
sibling) and `tiel36` (the preset Cyber-Tiel ships on). `qwen35moe` is the server default arch:
a request that names no arch resolves here.

Header facts come from the GGUF metadata and tensor table. Published scores come from the model
card, cited in Benchmarks. Anything this page does not measure is marked PENDING.

## Identity

| file | size | tensors | notes |
| --- | ---: | ---: | --- |
| Qwen3.6-35B-A3B UD-Q4_K_M | 21.11 GB | 753 | carries the nextn block |
| Qwen3.6-35B-A3B Q5_K_M | 25.23 GB | - | |
| Qwen3.6-35B-A3B Q6_K | 27.30 GB | 733 | no nextn block |
| mmproj (vision) | 0.57 GB | - | separate file, CPU encoder |
| Cyber-Tiel Q4 | 20.98 GB | - | abliterated fine-tune |
| Cyber-Tiel Q5_K_XL | 25.13 GB | - | abliterated fine-tune |

- `general.architecture` is `qwen35moe`. The card's Transformers tag is `qwen3_5_moe`.
- 35B total parameters, about 3B active per token. The card states both numbers.
- Publisher Qwen (Alibaba), licence Apache-2.0, release April 2026.
- All files here are Unsloth GGUF. No IQ quants are supported or shipped.
- Q4_K_M and Cyber-Tiel Q4 fit the 8 GB card plus 32 GB of RAM. Q5_K_M and Q6_K are not yet
  measured for speed (PENDING, section 9).

### Distill: Cyber-Tiel

Cyber-Tiel is a re-quant of abliterated Ornith-1.5-35B-A3B, shipped on this arch under the
`tiel36` alias, licence MIT. It has no published benchmark set; that stays PENDING.

Two things differ from a stock Qwen file: its chat template, `qwen3.8-froggeric-v22.5.0`, and
its pad token, 248044 against Qwen's 248055. Its Q4 measured 74-77 t/s at 48k context with a
picture attached, on the older tree (2026-11-27).

## Architecture

The card describes the trunk as 10 x (3 x (GatedDeltaNet -> MoE) -> 1 x (GatedAttention -> MoE)),
which is 40 layers with attention at every fourth one. The GGUF file carries 41 blocks: the 40
trunk layers plus one nextn block at index 40.

| field | value |
| --- | --- |
| blocks in file | 41 (0-40) |
| trunk layers | 40 |
| nextn block | 40 |
| GDN blocks | 30 |
| attention blocks | 11 (3, 7, ..., 39, and 40) |
| experts | 256 routed, top 8, plus 1 shared |
| hidden | 2048 |
| expert FFN | 512 |
| shared expert FFN | 512 |
| attention heads | 16 Q, 2 KV |
| attention head width | 256 |
| GDN V heads | 32 |
| GDN QK heads | 16 |
| GDN head width | 128 |
| GDN state | 128 |
| GDN conv | 4 |
| GDN group | 16 |
| GDN time-step rank | 32 |
| GDN inner | 4096 |
| rope | 64 of 256 dims, sections 11/11/10/0, base 1e7 |
| RMS eps | 1e-6 |
| activation | SwiGLU |
| context_length | 262144 |

No block carries both kinds. A block is GDN or full attention, then MoE.

### Per-block table

Block 40 is the nextn block. It is a second attention block and is used for MTP drafting.

| block | type | profile | note |
| ---: | --- | --- | --- |
| 0 | GDN | G | |
| 1 | GDN | G | |
| 2 | GDN | G | |
| 3 | attention | A | |
| 4 | GDN | G | |
| 5 | GDN | G | |
| 6 | GDN | G | |
| 7 | attention | A | |
| 8 | GDN | G | |
| 9 | GDN | G | |
| 10 | GDN | G | |
| 11 | attention | A | |
| 12 | GDN | G | |
| 13 | GDN | G | |
| 14 | GDN | G | |
| 15 | attention | A | |
| 16 | GDN | G | |
| 17 | GDN | G | |
| 18 | GDN | G | |
| 19 | attention | A | |
| 20 | GDN | G | |
| 21 | GDN | G | |
| 22 | GDN | G | |
| 23 | attention | A | |
| 24 | GDN | G | |
| 25 | GDN | G | |
| 26 | GDN | G | |
| 27 | attention | A | |
| 28 | GDN | G | |
| 29 | GDN | G | |
| 30 | GDN | G | |
| 31 | attention | A | |
| 32 | GDN | G | |
| 33 | GDN | G | |
| 34 | GDN | G | |
| 35 | attention | A | |
| 36 | GDN | G | |
| 37 | GDN | G | |
| 38 | GDN | G | |
| 39 | attention | A | |
| 40 | attention | A | nextn block, index shift in the loader |

### Tensor inventory by profile

Shapes are derived from the declared geometry. The exact GGUF key spelling and the quant type
per tensor are PENDING; no tensor dump is on disk. `python gguf-py/gguf/scripts/gguf_dump.py <file>`
run from a llama.cpp checkout settles both.

Profile A, full attention block:

| role | shape | count |
| --- | --- | ---: |
| input norm | 2048 | 1 |
| Q projection | 2048 -> 4096 (16 x 256) | 1 |
| K projection | 2048 -> 512 (2 x 256) | 1 |
| V projection | 2048 -> 512 (2 x 256) | 1 |
| O projection | 4096 -> 2048 | 1 |
| Q head norm | 256 | 1 |
| K head norm | 256 | 1 |
| router | 2048 -> 256 | 1 |
| routed gate | 2048 x 512 | 256 |
| routed up | 2048 x 512 | 256 |
| routed down | 512 x 2048 | 256 |
| shared gate | 2048 x 512 | 1 |
| shared up | 2048 x 512 | 1 |
| shared down | 512 x 2048 | 1 |
| FFN norm | 2048 | 1 |

Profile G, gated delta net block:

| role | shape | count |
| --- | --- | ---: |
| input norm | 2048 | 1 |
| Q, K projection | 2048 -> 2048 (16 x 128) | 1 |
| V projection | 2048 -> 4096 (32 x 128) | 1 |
| output projection | 4096 -> 2048 | 1 |
| convolution | 4 taps over 8192 channels | 1 |
| state decay | 32 | 1 |
| time-step bias | 32 | 1 |
| output norm | 128 | 1 |
| router | 2048 -> 256 | 1 |
| routed gate, up, down | as profile A | 256 each |
| shared gate, up, down | as profile A | 1 each |
| FFN norm | 2048 | 1 |

Unquantized, one block of either profile is 805,306,368 expert parameters plus about 25M
dense parameters.

### Bytes

- KV row: 576 bytes per row per attention layer, 6336 bytes per token over the 11 attention
  blocks (576 x 11).
- KV at 131072: 6336 x 131072 = 830,472,192 bytes, 792 MiB.
- KV at 262144: 1,660,944,384 bytes, 1.55 GiB. Not shipped (section 7).
- One expert: 3 x 512 x 2048 = 3,145,728 weights. At 4.5 bits per weight that is 1,769,472
  bytes, 1.69 MiB. The bit figure is arithmetic, not a read of the file.
- Full expert set: 256 x 3,145,728 = 805,306,368 weights a block, 32.2B over 40 blocks. At 4.5
  bits that is 18.1 GB, which is the bulk of the 21.11 GB file.
- Embedding: 248320 x 2048 = 508,559,360 weights.
- 8 GB card: 8192 MiB. KV at 131072 takes 792 MiB. After a 1024 MiB working reserve, 6376 MiB
  remain, about 3,700 expert slots at 1.69 MiB. The engine's cache is set below that; the
  measured residency is PENDING.

## Features

| feature | state |
| --- | --- |
| vision | separate mmproj, CPU encoder only |
| MTP draft head | yes, in the file, used by this engine |
| tools | yes, server tool format `function` |
| reasoning effort | not in the file; the server adds none/low/medium/high as a system turn |
| modalities | text and image in, text out |
| context | 262144 declared; 131072 shipped |

- The vision file is a clip-style encoder: projector `qwen3vl_merger`, 27 blocks, width 1152,
  patch 16, image 768, merge 2, projection width 2048.
- The encoder runs on the CPU. There is no GPU path for it in this build.
- The engine ignores rope scaling factors carried in GGUF metadata and prints a warning. At
  131072 the shipped context stays inside the declared 262144, so nothing depends on them.
- The card describes context as "262,144 natively and extensible up to 1,010,000" through YaRN.
  This engine does not apply YaRN; the warning above is the whole behaviour.

## Tokenizer and template

| field | value |
| --- | --- |
| type | gpt2 (BPE) |
| vocab slots | 248320 (padded) |
| merges | 247587 |
| pre-tokenizer | `qwen35` |
| eos | 248046 |
| bos | 248044 |
| add_bos | false |
| pad, Qwen | 248055 |
| pad, Cyber-Tiel | 248044 |

- The two families differ on the pad token only. A server config that hardcodes one breaks the
  other. `serve/test_q36_config.py` covers it.
- The card lists both the token embedding and the LM output as 248320 (padded). Padded rows are
  inert; `guess_vocab` in the engine is 131072, half the slot count.
- Cyber-Tiel replaces the template with `qwen3.8-froggeric-v22.5.0`. Markers differ from the
  stock Qwen template; the server selects the template from the pack, not from the arch.
- The stock template thinks by default and writes `<think>...</think>` before the answer. The
  server's effort switch is a system turn, not a template keyword.

## Benchmarks

As published by Qwen, not reproduced here. Source: https://huggingface.co/Qwen/Qwen3.6-35B-A3B,
read 2026-12-04. One column of the card's comparison tables, the Qwen3.6-35B-A3B column. The
card notes an internal agent scaffold for the SWE series and an average of five runs for
Terminal-Bench 2.0.

Language:

| benchmark | score |
| --- | ---: |
| SWE-bench Verified | 73.4 |
| SWE-bench Multilingual | 67.2 |
| SWE-bench Pro | 49.5 |
| Terminal-Bench 2.0 | 51.5 |
| Claw-Eval Avg | 68.7 |
| Claw-Eval Pass^3 | 50.0 |
| SkillsBench Avg5 | 28.7 |
| QwenClawBench | 52.6 |
| NL2Repo | 29.4 |
| QwenWebBench (Elo) | 1397 |
| TAU3-Bench | 67.2 |
| VITA-Bench | 35.6 |
| DeepPlanning | 25.9 |
| Tool Decathlon | 26.9 |
| MCPMark | 37.0 |
| MCP-Atlas | 62.8 |
| WideSearch | 60.1 |
| MMLU-Pro | 85.2 |
| MMLU-Redux | 93.3 |
| SuperGPQA | 64.7 |
| C-Eval | 90.0 |
| GPQA | 86.0 |
| HLE | 21.4 |
| LiveCodeBench v6 | 80.4 |
| HMMT Feb 25 | 90.7 |
| HMMT Nov 25 | 89.1 |
| HMMT Feb 26 | 83.6 |
| IMOAnswerBench | 78.9 |
| AIME26 | 92.7 |

Vision:

| benchmark | score |
| --- | ---: |
| MMMU | 81.7 |
| MMMU-Pro | 75.3 |
| MathVista (mini) | 86.4 |
| ZEROBench_sub | 34.4 |
| RealWorldQA | 85.3 |
| MMBenchEN-DEV-v1.1 | 92.8 |
| SimpleVQA | 58.9 |
| HallusionBench | 69.8 |
| OmniDocBench 1.5 | 89.9 |
| CharXiv (RQ) | 78.0 |
| CC-OCR | 81.9 |
| AI2D_TEST | 92.7 |
| RefCOCO (avg) | 92.0 |
| ODInW13 | 50.8 |
| EmbSpatialBench | 84.3 |
| RefSpatialBench | 64.3 |
| VideoMME (with sub.) | 86.6 |
| VideoMME (without sub.) | 82.5 |
| VideoMMMU | 83.7 |
| MLVU | 86.2 |
| MVBench | 74.6 |
| LVBench | 71.4 |

Not reproduced on this rig. No harness here matches the card's scaffolds, and no score in
either table is a claim about this engine.

## What it is good for

- Agentic coding and tool use. The SWE, Terminal-Bench, MCP and Claw rows are the ones the
  publisher targets, and the shipped tool format is `function`.
- Long context at a usable speed on one 8 GB card: 128 t/s weighted at short context, 131072
  shipped. The weight file stays in RAM and streams to the card.
- Pictures as short questions over one image, through the CPU encoder. A 1280x720 warm encode
  costs 48-49 s, so it is not a throughput path.
- Not for concurrent clients. Batching was measured as no gain (section 7).
- Not for a run below 131072 context. That is the shipped floor, not a target.
- Not for a machine without RAM for the expert set. The file is 21.11 GB at Q4 traversed per
  token, and the read rate depends on the cache (section 9).

## Tuning

Shipped values:

| control | value | why |
| --- | --- | --- |
| context | 131072 | the working context; the file declares 262144 |
| batch | 1024 | prompt batch only |
| KV format | q4_0 | default and the only verified format |
| KV bytes | 576 a row, 6336 a token | 11 attention blocks |
| expert policy | adaptive | residency follows measured use |
| experts in RAM | `--ram-experts-mib -1` on Q4 | let the engine size the pool |
| tail skip | 2 | 46.4 -> 61.9-65.3 t/s at 12k |
| repeat lookup match | 2 shipped, 3 engine default | repeat matching off the draft path |
| repeat lookup window | 8 | |
| mtp guesses | 3 | |
| threads | 6 | |
| CPU cores | `--cpu-cores 2-7` | six physical cores on the reference rig |

- Tail skip 2 is the one row with a measured before and after: 46.4 t/s before, 61.9-65.3 t/s
  after, at 12k context.
- `--ram-experts-mib -1` is the Q4 setting. A positive value pins a pool size and is not
  measured for this family.
- q8_0 and fp16 KV are selectable per model by owner order 2026-11-26. Neither is a verified
  lane for this family, and neither has a speed number.

### Dead ends

Measured and dropped. Do not retry without a new reason and a same-binary A/B.

| attempt | result |
| --- | --- |
| q8_0 or asymmetric q8-K KV at 128k | does not fit the card |
| `--cache-bias` | 72.58 -> 71.42 t/s |
| batching for throughput | no gain on this rig |
| static hot-expert pinning | no gain, loses when traffic drifts |
| whole-layer offload | -12.7% |
| copy-missed-expert | 42 t/s ceiling |
| KV eviction | quality loss, no speed |
| EAGLE or Medusa draft heads | not adopted; the file ships nextn |
| chase a 170 t/s peak | pre-2026-11-29 readings above 130 t/s came from scrambled q4 attention scores |

The last row is history, not a knob. Commit 4229ed819 fixed the q4 selector on 2026-11-29; every
number above 130 t/s before that date was fluent output at the wrong attention. Section 9
counts only numbers after the fix.

## Engine development notes

### Unit

- Loader and route: `src/hyper/arch/qwen35/model/qwen35.cpp`. The unit's headers and helpers are in the
  same folder (`qwen35.hpp`, `q35_scratch_arena.hpp`); it calls the shared attention and GDN
  kernels.
- One registry row per layer: `src/hyper/arch/qwen35/runtime/engine.cpp`,
  `src/hyper/arch/qwen35/vision/vision_registry.hpp`, `serve/archs.py`, the lab arch tables.
- `clover_moe` and `tiel36` share the unit. A change for one must leave the others unchanged.
- Drafter policy, KV format and tuning constants belong to this unit, not to shared code.

### Traps

- Rope is partial: 64 of 256 dims, sections 11/11/10/0. A full-width rope read is wrong.
- `ssm_a` holds `-exp(A_log)` on this arch. `clover_moe` stores raw `A_log`.
  `HYPER_SSM_A_SIGN` overrides the sign when a file disagrees.
- The GDN gate is `z * sigmoid(z)`; the attention gate is plain `sigmoid(z)`. Swapping them
  gives plausible but wrong output.
- The nextn block is stored as layer `n_layer_`, so any layer walk needs the index shift. Q6_K
  ships without it, so a walk that assumes 41 blocks must handle 40.
- The decode kernel accepts head width 128 or 256 only: 256 on attention, 128 on GDN.
- A q4_0 multi-row decode must take `fdec_q4`.
- `guess_vocab` is 131072, half the tokenizer's 248320 slots.
- The pad token differs between Qwen and Cyber-Tiel. A hardcoded pad breaks one of them.

### Tests

C++: `hyper_q35_scratch_arena_test`, `hyper_gdn_mma_state_test`, `hyper_gdn_mma_control_test`,
`hyper_gdn_mma_policy_test`, `hyper_fdec128_test`, `hyper_guesses_test`.

Python: `tests/arch/registry_parity_test.py`, `serve/test_archs.py`, `serve/test_q36_config.py`.

`hyper_fdec128_test` pins the 128-wide decode shape, `hyper_guesses_test` pins the 131072 guess
vocabulary, and `registry_parity_test.py` pins the three accepted arch strings.

## Status

Measured on this build only. Every other item is PENDING.

| item | value | date |
| --- | --- | --- |
| prefill, fresh prompt | 1989 t/s | 2026-11-29 |
| prefill, canon | 2041.9 t/s | 2026-11-29 |
| decode, weighted | 128.1 t/s over 43 requests | 2026-12-04 |
| decode, median | 120.3 t/s | 2026-12-04 |
| decode, range | 62.2-151.1 t/s | 2026-12-04 |
| decode, peak | 165.8 t/s | 2026-12-04 |
| drafts accepted | 17570 / 19354 = 90.8% | 2026-12-04 |
| vision, encoder load | 4.0 s | 2026-11-27 |
| vision, 1280x720 warm encode | 48-49 s | 2026-11-27 |
| Cyber-Tiel Q4, 48k with picture | 74-77 t/s | 2026-11-27 |

- PROVEN on Windows, 8 GB card: load, prefill, decode, tools, MTP drafting, pictures.
- PROVEN: Cyber-Tiel Q4 runs, on the older tree.
- PENDING: 128k context workloads.
- PENDING: Q5_K_M and Q6_K speed.
- PENDING: q8_0 and fp16 KV quality.
- PENDING: the run config behind each row above. The lab writes them to `hyper-lab/run/`, and
  none is quoted here.

## Run it

1. Open `hyper_lab.bat`.
2. On Models, press `O` and scan the folder. The lab adds a file whose arch is `qwen35moe` or
   `clover_moe`.
3. On Launchers, select the file and press `Enter`. The lab writes the run config and starts the
   server on port 8080.

The shipped run is 131072 context, batch 1024, q4_0 KV, adaptive expert policy, tail skip 2,
repeat lookup match 2, window 8, three MTP guesses, six threads on cores 2-7. To use q8_0 or fp16 KV,
pass `--kv` on the engine command; the picker does not offer them.
