# Cyber-Tiel Coder 35B-A3B

Back to [MODELS.md](../MODELS.md).

Cyber-Tiel Coder is a Qwen3.6-35B-A3B distill made for coding agents. It keeps the Qwen
architecture and its multi-token head, so the same engine path serves it.

The engine reads it through the `qwen35moe` architecture.

## Files

| file | size | RAM beside an 8 GB card | state |
| --- | ---: | --- | --- |
| MTP-UD-Q4_K_M | 21.0 GB | fits with `--ram-experts-mib -1` | measured |
| UD-Q5_K_XL | 25.1 GB | tight | runs |

Source: Unsloth. The model card holds the current download.

## KV cache and context

- KV format: `q4_0`, 576 bytes a row, K and V for one attention layer of one token.
- Context: 131072. 262144 is available for tasks that need it.

## MTP

The file carries its own draft block. The engine uses it without `--draft-model`.

Measured on this PC: a picture conversation at 48k tokens accepted 180 of 227 drafts and decoded
at 74-77 tok/s (2026-11-23).

## Pictures

Use `mmproj-Q8_0` from the same repository. The lab builds the picture encoder when `pictures` is
on. It is the Qwen3VL projector, the same one Qwen3.6 uses.

Measured here on 2026-11-27 with `strata-vision`, 8 threads, on this PC:

- `mmproj-Q8_0.gguf` loads in 6.7 s and reports an embedding width of 2048.
- A 1280x720 test picture encodes to 920 image tokens (a 40x23 grid) in 48.5 s once warm.

These are encoder timings, not a full chat turn.

## Status

The Q4 file was measured on the tree before 2026-11-24. One run on the current build is PENDING.
The Q5 file runs; its speed is PENDING.

Numbers: [BENCH.md](../BENCH.md). Status matrix: [MODELS.md](../MODELS.md#status).

## Run it

1. Open `hyper_lab.bat`.
2. On Models, press `O` and scan the folder. The lab adds any `qwen35moe` file.
3. On Launchers, select the file and press `Enter`.

Other Qwen3.6 distills use the same steps and the same code path.
