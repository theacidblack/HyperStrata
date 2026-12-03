# Inkling-2-Mini

Back to [MODELS.md](../MODELS.md).

Inkling-2-Mini is a mixture-of-experts model with looped attention: 26.4B parameters in total,
about 3.4B active, 24 physical layers in 48 cache slots. The file is smaller than the Qwen and
Flint files, so more of it stays in RAM.

Two GGUF layouts carry the same model and both load. Architecture `inkling2` declares
`block_count` as the cache-slot count (48) and keeps the physical weights at `blk.0..23`.
Architecture `inkling2_loop` declares the physical count (24) and puts the core, the pass count and
the gate rank in the `loop.*` keys. A fine-tune of either layout loads as long as it keeps the
family's tensors and hyper-parameters.

## File

| file | size | RAM beside an 8 GB card | state |
| --- | ---: | --- | --- |
| UD-Q4_K_M | 15.5 GB | fits | measured on the current build |

Source: Unsloth. The model card holds the current download.

## KV cache and context

- `q4_0` is the default KV format for this family, at 576 bytes a row, K and V for one attention
  layer of one token. `q8_0` and `fp16` are selectable; the engine selects `q4_0` when `--kv` is
  absent.
- Context: 131072. Longer contexts fit the KV budget, but the recorded runs use 131072.

Two engine options apply to Inkling only:

| flag | default | effect |
| --- | --- | --- |
| `--attn-requant TYPE` | the file's types | quantize the attention matrices again at load (`q5_0`, `q4_0` or `iq4_nl`) |
| `--loop-bf16` | off | keep the loop controllers in BF16 instead of F32 |

`--attn-requant` changes the answer a little. The lab sets it to `q5_0`. `--loop-bf16` is a lossy
path, and the lab turns it on: without it this family's prefill falls to about 450 t/s.

## DSpark drafter

The model has a DSpark drafter. This fork does not ship it:

- Measured on 2026-11-24: 63.2 percent of guesses accepted, decode equal to no-draft, 126 fewer
  experts in use.
- The drafter costs VRAM and gives no speed at long context on an 8 GB card.

The release runs without the drafter. `--draft-model` is not used for this family.

## Pictures

Supported. `mmproj-BF16.gguf` is a 23-block vision encoder with the `inkling2v` projector.
`strata-vision` encodes a 640x640 picture to 256 rows of width 2304, and the engine places
those rows at the picture's pad tokens.

The pinned llama.cpp has no `inkling2v` projector, so the encoder build applies the delta in
`tools/vision/patch-inkling2v/` to its checkout first (`tools/vision/Add-Inkling2v.ps1`). The
script is safe to run again and refuses a llama.cpp version it was not written for.

The encoder runs on the CPU, in RAM, on the logical processors the model does not hold. A
640x640 picture takes about 11 s on 8 threads and about 21 s on the 2 free cores of an 8-core
machine. The engine's text turns are unchanged: the encoder takes no VRAM, no expert cache and
none of the model's cores.

Measured here on 2026-11-27 with `strata-vision`, 8 threads:

- `mmproj-BF16.gguf` loads in 1.0 s and reports an embedding width of 2304.
- A 1280x720 test picture encodes to 576 rows in a 32x18 grid: 27-36 s. The first picture after
  the load is slower.

These are encoder timings, not a full chat turn.

## Status

Load, prefill and decode were measured on the 2026-11-24 build:

- 13,699-token prompt read at 932.9 tok/s.
- 41.5 tok/s decode.
- 1049 routed experts in VRAM, cache hit 89.4 percent.
- A picture plus a short question: 282 prompt tokens, then a correct description. Measured
  2026-11-26 on the q4_0 build.

The standard workloads in [BENCH.md](../BENCH.md) are PENDING.

## Run it

1. Open `hyper_lab.bat`.
2. On Models, press `O` and scan the folder. The lab adds the file when the architecture is
   `inkling2`. It does not add the 24-layer `inkling2_loop` file.
3. On Launchers, select the file and press `Enter`.

`q4_0` is the default. `q8_0` and `fp16` are selectable for the same reasons as the other
families: the engine selects `q4_0` only when `--kv` is not given. A separate DSpark draft head
reads q4_0 rows, so `--draft` needs `--kv q4_0`.
