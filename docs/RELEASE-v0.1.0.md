# HyperStrata v0.1.0

**First release - 2026-11-23**

This page is history. The current state is in [../README.md](../README.md) and
[MODELS.md](MODELS.md).

HyperStrata is a fork of PolyStrata `0.1.45-poly.10`, adding Q4_0 KV-cache support for
long-context inference.

## Changes

### 4-bit KV cache

Added the `--kv q4_0` option.

- Stores the KV cache in 4-bit blocks.
- Uses 288 bytes per row, compared with 544 bytes for the 8-bit format.
- Attention kernels read packed cache values directly.
- Reduces VRAM use, which leaves more memory for model weights and other runtime allocations.

Implemented in two commits:

- `b329b5b19` - 4-bit cache storage for Flint.
- `c08cbacfc` - Direct packed-cache reads in the attention kernel.

Supported and tested model configurations at this release:

- Qwen3.6-35B-A3B.
- Flint 40B-A2.5B.

## Benchmarks

Reference machine: RTX 3070 Ti Laptop, 8 GB VRAM, 32 GB DDR5, 6 CPU threads, Windows, CUDA 13.3,
131072-token context.

| model | decode | prompt read |
| --- | ---: | ---: |
| Qwen3.6-35B-A3B | 98-102 tok/s | 1,519-1,769 tok/s |
| Flint 40B-A2.5B | 56-63 tok/s | 1,075 tok/s |

The numbers come from the engine logs. Qwen3.6 also reached about 80 tok/s average decode over
long sessions. The Flint numbers are preliminary and rest on a small number of runs.

## Requirements

The tested configuration used:

- NVIDIA RTX 3070 Ti Laptop GPU with 8 GB VRAM.
- 32 GB system RAM.
- Windows.
- CUDA Toolkit 13.3.

Build dependencies and instructions are in [BUILD.md](BUILD.md).

No prebuilt binaries were included. The engine had to be built from source.

## Compatibility

This release is based on PolyStrata `0.1.45-poly.10`.

Newer upstream releases were not merged automatically. Configuration files and command-line
options from newer versions may differ and should not be assumed compatible.

## Testing scope

Verified on:

- One RTX 3070 Ti Laptop GPU.
- Qwen3.6-35B-A3B.
- Flint 40B-A2.5B.
- Windows with CUDA 13.3.

Not verified:

- Other GPU models.
- Linux.
- Other model quantizations.
- Configurations below 8 GB VRAM or 32 GB system RAM.

## Credits

HyperStrata is based on [PolyStrata](https://github.com/VecSzn/PolyStrata), built on
[Strata](https://github.com/Niko1221/Strata) by Niko1221.

The upstream projects provide the inference engine and the model support. The Q4_0 KV-cache
implementation and this documentation were added in this fork.
