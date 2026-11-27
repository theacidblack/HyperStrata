# Flint 40B-A2.5B

Back to [MODELS.md](../MODELS.md).

Flint is a mixture-of-experts model by Recursive, made for coding agents: 39.8B parameters in
total, about 2.5B active for each token. Most of its layers look back only 513 tokens, and 14
layers attend the full context. A long conversation therefore costs little KV VRAM on the short
layers.

The engine reads it through the `flint` architecture. Its licence is Apache 2.0.

## File

| file | size | RAM beside an 8 GB card | state |
| --- | ---: | --- | --- |
| UD-Q4_K_XL | 23.3 GB | does not fit; experts are read from disk | measured on the older tree |

Source: Unsloth. The model card holds the current download.

The file is larger than the free RAM on the reference machine. The engine keeps the expert cache
in VRAM and reads the other experts from the file when a token needs them. That is why decode is
slower than the Qwen files.

## KV cache and context

- KV format: `q4_0`, 576 bytes a row. `q8_0` and `fp16` are opt-in alternatives (`--kv q8_0`,
  `--kv fp16`).
- Context: 131072. The short attention window keeps the 262144 step small, but 262144 was not
  run on this tree.

## MTP

Flint has no draft block. The house launcher always passes `--no-draft`; on this family it is a
no-op, not a requirement.

## Pictures

Flint reads text only. No picture projector exists for its architecture: llama.cpp's mtmd
projector list has no Flint type, and there is no mmproj file for the model. A chat request that
carries a picture is refused with a 400 whose message says the model has no picture projector and
reads text only. A picture a tool returned is replaced with a short note instead, so a client that
resends its history still gets an answer.

## Status

Measured on 2026-11-18 on the tree before the 2026-11-24 changes: 56-57 tok/s decode at
131072, about 1,500 tok/s read on an 11,437-token prompt ([BENCH.md](../BENCH.md), the recorded
run of that date). [RELEASE-v0.1.0.md](../RELEASE-v0.1.0.md) records 1,075 tok/s read on its own
tree at 2026-11-23, with the Flint numbers marked preliminary. One run on the current build is
PENDING.

Numbers: [BENCH.md](../BENCH.md). Status matrix: [MODELS.md](../MODELS.md#status).

## Run it

1. Open `hyper_lab.bat`.
2. On Models, press `O` and scan the folder that holds the file. The lab adds it when the
   architecture is `flint`.
3. On Launchers, select the file and press `Enter`.

Keep `--ram-experts-mib -1` off for this file on a 32 GB PC. The experts do not fit in RAM, and
the engine then spends time copying them in and out. The lab leaves the flag out, so the engine
keeps only the experts that fit in the free RAM and reads the others from the file.
