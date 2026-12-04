# Models

One engine, `hyper`, runs the files on this page in four model families. It selects the family
from the GGUF architecture. All files are Unsloth GGUF files.

## Where to get a file

Nothing is distributed with this project. Download one file from the model's Hugging Face page.
The tested files are published by **Unsloth** ([huggingface.co/unsloth](https://huggingface.co/unsloth)).

| family | search | file to download | size |
| --- | --- | --- | --- |
| Qwen3.6-35B-A3B | [search](https://huggingface.co/models?search=qwen3.6-35b-a3b%20GGUF) | `...UD-Q4_K_M.gguf` | 21.1 GB |
| Cyber-Tiel Coder | [search](https://huggingface.co/models?search=Cyber-Tiel%20GGUF) | `...MTP-UD-Q4_K_M.gguf` | 21.0 GB |
| Flint 40B-A2.5B | [search](https://huggingface.co/models?search=Flint-40B%20GGUF) | `...UD-Q4_K_XL.gguf` | 23.3 GB |
| Inkling-2-Mini | [search](https://huggingface.co/models?search=Inkling-2-Mini%20GGUF) | `...UD-Q4_K_M.gguf` | 15.5 GB |

A large model can come as several files named `...-00001-of-00002.gguf`, `...-00002-of-00002.gguf`
and so on. Download every part into one folder, and start the launcher whose file name ends in
`-00001-of-...`; the engine finds the rest by name. Keep 25 GB free on that drive. A large file
needs memory too: the 21 GB and 23 GB files want 32 GB of RAM, and the lab asks for confirmation
before it starts a model on a PC with less RAM than the file.

## What loads

The engine accepts a file by the architecture it declares, not by its name. Any fine-tune,
distill, merge or re-quant of a supported architecture loads when it keeps the family's tensors
and hyper-parameters. The lab reads the GGUF header, names the family and the file's own
architecture, and refuses only an architecture that is not one of the four families.

- **Quant types:** the reader sizes every standard GGUF type. The native matrix kernels run Q4_0,
  Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
  IQ3_S, IQ4_NL, IQ4_XS, MXFP4 and NVFP4. Any other type the reader knows (for example IQ1_S or
  Q1_0) is dequantized to BF16 at load: it runs and answers, uses more VRAM and reads slower.
  A type the reader cannot size is refused with its name, never guessed.
- **Sizes:** there is no list of known sizes. Layer count, width, expert count and context come from
  the file. The lab warns when the file does not fit the RAM and VRAM it reads.
- **Tokenizer and template:** both come from the GGUF. The tokenizer pack is built from the file,
  and the chat template is read from `tokenizer.chat_template`; the family fallback is used only
  when the file has no template.
- **KV cache:** `q4_0` is the default for every family. `q8_0` and `fp16` are opt-in per model.

A load that fails names the tensor, the type or the hyper-parameter that stopped it.

## Files

| family | file | size | architecture | KV | MTP | pictures |
| --- | --- | ---: | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | UD-Q4_K_M | 21.1 GB | `qwen35moe` | `q4_0` | own nextn head | mmproj-Q8_0 (qwen3vl) |
| Qwen3.6-35B-A3B | UD-Q5_K_M | 25.2 GB | `qwen35moe` | `q4_0` | own nextn head | mmproj-Q8_0 (qwen3vl) |
| Qwen3.6-35B-A3B | UD-Q6_K | 27.3 GB | `qwen35moe` | `q4_0` | none | mmproj-Q8_0 (qwen3vl) |
| Cyber-Tiel Coder 35B-A3B | MTP-UD-Q4_K_M | 21.0 GB | `qwen35moe` | `q4_0` | own draft block | mmproj-Q8_0 (qwen3vl) |
| Cyber-Tiel Coder 35B-A3B | UD-Q5_K_XL | 25.1 GB | `qwen35moe` | `q4_0` | own draft block | mmproj-Q8_0 (qwen3vl) |
| Flint 40B-A2.5B | UD-Q4_K_XL | 23.3 GB | `flint` | `q4_0` | none | none, text only |
| Inkling-2-Mini | UD-Q4_K_M | 15.5 GB | `inkling2` | `q4_0` default | DSpark, off | mmproj-BF16 (inkling2v) |

Flint is text only. No picture projector exists for its architecture: llama.cpp's mtmd has no Flint
type and there is no mmproj file for it. A request that carries a picture is refused with a 400
that says so; the server never claims Flint reads pictures.

Inkling 2 ships in two GGUF layouts and both load: `inkling2` declares `block_count` as the
cache-slot count (48) and keeps the physical weights at `blk.0..23`; `inkling2_loop` declares the
physical count (24) and the loop keys give the core (layers 6 to 17), the three passes and the gate
rank. Both resolve to the same 24 physical layers and 48 cache slots. A fine-tune of either layout
loads without a list of known file names.

Cyber-Tiel Coder is a Qwen3.6-35B-A3B distill. Other `qwen35moe` distills run through the same
code path.

The Q6_K file has no nextn block: 40 blocks and 733 tensors, against 41 blocks and 753 tensors
for the Q4 and Q5 files. Its row says MTP none, and no draft runs on it.

The engine also reads `clover_moe` files through the Qwen3.5/3.6 path. No Clover file was tested
here.

Qwen4-35B-A3B (`qwen4exp`) is the fourth family in the registry and the primary model. The engine
loads it, answers, streams its 10.73 GiB PLE n-gram table (model weights) from disk instead of
loading it, and uses the
sparse indexer above 2048 tokens. The hyper-connection path, the gated delta net and the dense and
sparse attention paths are implemented; the MTP block and pictures are not yet. Speed is untuned and
PENDING. See `models/qwen4.md`.

## How the lab adds a file

The engine has four families. The lab reads the GGUF header and adds a launcher for a file
whose header names one of them:

| family | header strings |
| --- | --- |
| Qwen3.6 (and its distills) | `qwen35moe`, `clover_moe` |
| Flint | `flint` |
| Inkling 2 | `inkling2`, `inkling2_loop` |

`clover_moe` is a Qwen3.5/3.6 file; `qwen35moe` covers Qwen3.6, Cyber-Tiel and the other
distills. `inkling2` and `inkling2_loop` are the two Inkling 2 layouts, and both load.

A file with another header is counted as skipped and is not listed. The engine never receives a
file it cannot load. The screens name the family; the Architecture page also shows the raw
header string as "file arch".

The scan reads file names and headers only. It does not open the model weights.

## The model owns its tokenizer and template

A distill or fine-tune may keep its family's architecture and change its vocabulary,
pre-tokenizer, special tokens or chat template. Nothing in the server or the engine assumes the
original model's values:

- `tools/strata_tokenizer.py` writes the pack from the file's own
  `tokenizer.ggml.tokens`, `merges`, `token_types`, `tokenizer.ggml.pre` and
  `tokenizer.chat_template`.
- The server reads `tokenizer.chat_template` from the GGUF at load and renders that. The pack's
  `chat_template.jinja` is a cache; a stale copy cannot override the model.
- A pack older than its GGUF is refused with the exact rebuild command, and the lab rebuilds it
  before starting the model.
- Each model gets its own pack directory. Two Qwen3.6 distills no longer share one vocabulary or
  one expert profile.

The family decides engine behaviour (KV, drafter, router, flags). It never decides the tokenizer
or the template.

## Status

Two rules:

1. A status is a measurement from this fork on this PC. A number from another tree is a question,
   not an answer.
2. A file with no run says PENDING. It does not inherit another file's result.

| file | load | prefill | decode | MTP | pictures |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6 UD-Q4_K_M | older tree | older tree | older tree | older tree | measured 2026-11-23; encoder 2026-11-27 |
| Qwen3.6 UD-Q5_K_M | runs | PENDING | PENDING | PENDING | PENDING |
| Qwen3.6 UD-Q6_K | runs | PENDING | PENDING | none: no nextn block | PENDING |
| Cyber-Tiel MTP-UD-Q4_K_M | older tree | older tree | older tree | older tree | measured 2026-11-23; encoder 2026-11-27 |
| Cyber-Tiel UD-Q5_K_XL | runs | PENDING | PENDING | PENDING | PENDING |
| Flint UD-Q4_K_XL | older tree | older tree | older tree | n/a | text only, no projector |
| Inkling-2-Mini UD-Q4_K_M | measured | measured | measured | drafter measured, no gain | measured; encoder 2026-11-27 |

"Older tree" means a run before the engine changes of 2026-11-24. Those rows need one run each on
the current build before they count as current.

The recorded runs and their numbers are in [BENCH.md](BENCH.md).

## Family pages

| family | page | what it is |
| --- | --- | --- |
| Qwen3.6-35B-A3B | [models/qwen36.md](models/qwen36.md) | 35B total, 3B active, 256 experts, top-8 |
| Cyber-Tiel Coder | [models/tiel.md](models/tiel.md) | Qwen3.6 distill for coding agents |
| Flint 40B-A2.5B | [models/flint.md](models/flint.md) | 39.8B total, about 2.5B active, short attention window |
| Inkling-2-Mini | [models/inkling2.md](models/inkling2.md) | looped-attention model with its own KV rule |
| Qwen4-35B-A3B | [models/qwen4.md](models/qwen4.md) | 35.18 GB, 256 experts, hyper-connections, PLE n-gram table (model weights) on disk |

## Memory on this machine

The reference machine has an 8 GB card and 32 GB of RAM. The files above are larger than the
card, so the expert cache decides the speed.

| file | fits the card alone | fits RAM beside the card | result |
| --- | --- | --- | --- |
| Qwen3.6 UD-Q4_K_M | no | yes, with `--ram-experts-mib -1` | measured |
| Qwen3.6 UD-Q5_K_M | no | yes, tight | runs |
| Qwen3.6 UD-Q6_K | no | yes, tight | runs |
| Cyber-Tiel MTP-UD-Q4_K_M | no | yes, with `--ram-experts-mib -1` | measured |
| Cyber-Tiel UD-Q5_K_XL | no | yes, tight | runs |
| Flint UD-Q4_K_XL | no | no, the file is read from disk | measured on the older tree |
| Inkling-2 UD-Q4_K_M | no | yes | measured on the current build |

"Tight" means the file leaves less than 4 GB of RAM for Windows or your desktop and other programs.
A larger card holds more of the model and needs less RAM. The engine's own advice is in
[ENGINE.md](ENGINE.md#memory-placement).

A card below 5 GiB is refused at start, before the engine loads: the dense weights, the `q4_0` KV
cache at 131072 and the scratch need about 3.7 GiB before one expert is placed. A 6 GiB card loads
and holds about a tenth of the experts, and the lab says so once at start. 8 GiB is the target.

## Test matrix

One row per file. Temperature 0, the standard read in [BENCH.md](BENCH.md), `--kv q4_0`, context
131072.

| gate | what passes | how it is read |
| --- | --- | --- |
| load | the file loads and the architecture is chosen from the GGUF metadata | the load line names the architecture and the expert count |
| prefill | first read, no cache | `prompt N tokens ... read in X ms (Y tok/s)` |
| decode | 200 tokens after the read | `generated in X ms (Y tok/s)` |
| KV | `q4_0` on every family | the engine log shows the format |
| MTP | the model's own head, no `--draft-model` | the done line shows drafts accepted |
| memory | the 8 GB card does not spill | `N of M routed experts in VRAM`, no RAM fallback warning |
| pictures | a family with a projector only: Qwen3VL for Qwen3.6/Cyber-Tiel, inkling2v for Inkling 2 | `strata-vision` reports `OK <n_tokens>` for a test picture, and the reply describes it; Flint refuses a picture with a 400 |

## Pending tests

| file | test |
| --- | --- |
| Qwen3.6 UD-Q4_K_M | one run on the current build |
| Qwen3.6 UD-Q5_K_M | prefill and decode |
| Qwen3.6 UD-Q6_K | prefill and decode |
| Cyber-Tiel MTP-UD-Q4_K_M | one run on the current build |
| Cyber-Tiel UD-Q5_K_XL | prefill and decode |
| Flint UD-Q4_K_XL | one run on the current build |
| Inkling-2 UD-Q4_K_M | the standard workloads in [BENCH.md](BENCH.md) |

## Hardware

| architecture | cards | status | measured here |
| --- | --- | --- | --- |
| sm_60 | P100 | PENDING: CUDA 12.x and `-DSTRATA_EXPERIMENTAL_SM60=ON`, value `60` | no |
| sm_61 | GTX 10 | PENDING: CUDA 12.x and `-DSTRATA_EXPERIMENTAL_SM60=ON`, value `61` | no |
| sm_70 | V100 | PENDING: CUDA 12.x and `-DSTRATA_EXPERIMENTAL_SM60=ON`, value `70` | no |
| sm_75 | GTX 16, RTX 20, T4 | PENDING; the normal floor | no |
| sm_80 | A100, A30 | PENDING | no |
| sm_86 | RTX 30, A10, A40 | PROVEN | yes, this PC |
| sm_89 | RTX 40, L4, L40 | PENDING | no |
| sm_90 | H100, H200, H800 | PENDING | no |
| sm_100 | B100, B200, GB200 | PENDING; CUDA 13 | no |
| sm_103 | B300, GB300 | PENDING; CUDA 13 | no |
| sm_120 | RTX 50, RTX PRO Blackwell | PENDING; the build default | no |
| sm_121 | GB10 (DGX Spark) | REFUSED: custom kernels needed; not supported | no |

The status uses the words from the target matrix. PROVEN means a build and a run exist on that
exact target: sm_86 only. COMPILE-VERIFIED means the build and link work there, with no run: Linux
x64 sm_86, sm_90, sm_100 and sm_120 at CUDA 13.0. PENDING means not measured. REFUSED means the
tree does not offer it: sm_121 and macOS. The lab does not offer the two aarch64 Jetson modules,
Xavier (`72`) and Thor (`110`): they have no lane row, this tree has no NEON CPU kernels, and a
card that reports one is refused.
A value below 75 makes the lab add `-DSTRATA_EXPERIMENTAL_SM60=ON` by itself; a value below 60 is always
refused. A compile-only build exists for Linux x64 86, 90, 100 and 120 at CUDA 13.0. No other lane
has a recorded build.

A build with no architecture value targets sm_120 only. A user on a 20, 30 or 40 series card must
name the card's value, or the engine stops at start with `this engine was built for sm_120; the
card is sm_XX, which this build has no code for`, or with `sm_XX is not a lane this engine builds
for`.

CPU floor: AVX2, FMA and F16C. AVX-512 and AVX-VNNI are used when present.

## Not covered

- No automated test runs a model. Every number comes from a manual run.
- Qwen3.6, Cyber-Tiel and Flint were measured before the 2026-11-24 engine changes.
- Q5 and Q6 files run, but no speed is recorded.
- Flint has no picture file and is text only: no projector exists for its architecture.
- Every card except sm_86 is unmeasured here.
- The engine is CUDA only. Windows x64 and Linux x64 are both measured on lane 86.
