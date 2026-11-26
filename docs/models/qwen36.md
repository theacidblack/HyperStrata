# Qwen3.6-35B-A3B

Back to [MODELS.md](../MODELS.md).

Qwen3.6-35B-A3B is a mixture-of-experts model: 35B parameters in total, about 3B active for each
token, 256 experts, top-8. It also reads pictures.

The engine reads it through the `qwen35moe` architecture. The same path serves its distills,
including [Cyber-Tiel Coder](tiel.md).

## Files

| file | size | RAM beside an 8 GB card | state |
| --- | ---: | --- | --- |
| UD-Q4_K_M | 21.1 GB | fits with `--ram-experts-mib -1` | measured |
| UD-Q5_K_M | 25.2 GB | tight | runs |
| UD-Q6_K | 27.3 GB | tight | runs |

Source: [Unsloth Qwen3.6-35B-A3B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF).

"Tight" means the file leaves less than 4 GB of RAM for Windows and other programs. Q5 and Q6
keep the budget path for the experts; they do not use `--ram-experts-mib -1`.

## KV cache and context

- KV format: `q4_0`, 576 bytes a row, K and V for one attention layer of one token.
- Context: 131072 in every recorded run. 262144 is available when a task needs it.
- The lab sets both values. Change the context with `C` on Launchers or Models.

## MTP

The file carries its own nextn head. The engine uses it to guess ahead and checks the guesses in
the same pass. No separate draft file is needed.

Measured on this PC: a picture conversation at 85k tokens accepted 163 of 177 drafts and decoded
at 57-62 tok/s (2026-11-23).

## Pictures

Use `mmproj-Q8_0` from the same repository. The lab builds the picture encoder when `pictures` is
on. A model page or a chat request with a picture needs the encoder.

## Status

Load, prefill and decode were measured on the tree before 2026-11-24. One run on the current
build is PENDING. Pictures were measured on 2026-11-23.

Numbers: [BENCH.md](../BENCH.md). Status matrix: [MODELS.md](../MODELS.md#status).

## Run it

1. Open `hyper_lab.bat`.
2. On Models, press `O` and point at the folder that holds the file. The lab adds it when the
   architecture is `qwen35moe`.
3. On Launchers, select the file and press `Enter`.

The first start reads the file into RAM and fills the expert cache. Later starts reuse the expert
profile when one is set.
