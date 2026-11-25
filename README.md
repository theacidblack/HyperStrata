# HyperStrata

HyperStrata is a fork of [PolyStrata](https://github.com/VecSzn/PolyStrata) for **8 GB VRAM cards with 32 GB of
system RAM**. It adds a Q4_0 KV-cache format (`--kv q4_0`) so a long context fits on that card, and it is tuned
and measured on models of that size.

The machine this is built for runs a Q4_K_M model whose weights and expert cache fill an 8 GB card, with 32 GB of
RAM for the experts outside it. Every recommendation on this page follows from that one machine: it is the
smallest PC that runs the model well, so what works here works on anything larger.

## What to run

- Unsloth GGUF files. Their Q4_K_M builds are the ones measured here.
- Q4_K_M quantizations. Do not use IQ quants with this engine: the Q4_0 and K-quant kernels are the ones it
  measures and tunes, and the IQ paths are slower here.
- Native MTP variants when the model has them. The engine uses the model's own multi-token head; a separate
  drafter costs VRAM and, on an 8 GB card, measured no gain at long context.

## Build and run: hyper_lab.bat

Double-click `hyper_lab.bat` in this folder. It is the only entry point. It finds your GPU and CPU,
shows the exact cmake commands it will run, builds the engine into `build\hyper.exe`, and starts a
model from the same window.

- **Build** reads the card's compute capability (75, 86, 89 or 120) and the core count, offers the
  RTX-series presets, and shows every setting and the full command line before it runs. The build is
  native; there is no portable option.
- **Models** lists the supported files with the source each one comes from. Pick one, paste the GGUF
  path (and the mmproj path for pictures), change context, KV (`q4_0`, `q8_0`, `f16`), sampling, MTP
  and the engine flags, then run it. The server opens in its own window, so the load and the speeds
  stay visible.
- **Experts** draws a heat map from the expert profile the engine writes, and the live cache hit when
  a model is running.
- **Update** takes a new unpacked engine source dropped beside this folder as `engine-<name>`,
  rebuilds from it, and keeps the previous `hyper.exe` in `backup\` for a one-key rollback.

Logs, run configs, tokenizer packs and engine backups go to a folder beside the source,
`hyper-lab\` (override with `LAB_HOME`); the source tree holds only `models.json` and the ignored
`build\` folder.

The lab is Windows PowerShell. On Linux, build with the cmake commands in [docs/BUILD.md](docs/BUILD.md).

## Tested models

Two tests a file, on the reference machine (one 8 GB NVIDIA card, 32 GB RAM, Windows): a real RTS game build with
the Pi agent at 131072 tokens, and one long read of a real codebase at 131072 and at 262144.

| model | quant | size | RTS build, 131k | long read, 131k | long read, 262k |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | UD-Q4_K_M | 21.1 GB | not yet | not yet | not yet |
| Qwen3.6-35B-A3B | UD-Q5_K_M | 25.2 GB | not yet | not yet | not yet |
| Qwen3.6-35B-A3B | UD-Q6_K | 27.3 GB | not yet | not yet | not yet |
| Cyber-Tiel Coder 35B-A3B | MTP-UD-Q4_K_M | 21.0 GB | not yet | not yet | not yet |
| Cyber-Tiel Coder 35B-A3B | UD-Q5_K_XL | 25.1 GB | not yet | not yet | not yet |
| Flint 40B-A2.5B | UD-Q4_K_XL | 23.3 GB | not yet | not yet | not yet |
| Inkling-2-Mini | UD-Q4_K_M | 15.5 GB | not yet | not yet | not yet |

The numbers and the run rows live in [docs/BENCH.md](docs/BENCH.md). The arch, the KV format and the state of each
family, measured or not, are in [docs/COVERAGE.md](docs/COVERAGE.md).

## Hardware

- NVIDIA, compute capability 7.5 or newer: RTX 20, 30, 40 and 50 series. The floor is checked at build time and at
  start.
- Linux and Windows build from source with the same CMake project. Apple Silicon Macs use the Metal build.
- The CPU runs the experts that do not fit on the card. A release build needs AVX2, FMA and F16C; AVX-512 and
  AVX-VNNI are used when the CPU has them.

The per-card and per-model state of this support, measured or PENDING, is [docs/COVERAGE.md](docs/COVERAGE.md).

## Features

### Q4_0 KV cache

HyperStrata adds the `--kv q4_0` option for 4-bit KV-cache storage.

- 288 bytes per row, compared with 544 bytes for the existing 8-bit format.
- Attention kernels read packed cache values directly.
- Reduces KV-cache memory requirements at long context lengths.

The purpose is to free VRAM for model weights while retaining long-context support.

### Model placement

HyperStrata uses hybrid GPU/CPU memory placement:

- Selected model weights reside in GPU VRAM.
- Remaining weights reside in system RAM.
- Host-resident weights are transferred to the GPU when required.

This allows models larger than available VRAM to run without loading all weights into the GPU simultaneously.

## Benchmarks

<p><sub><em>Reported engine-log measurements - RTX 3070 Ti Laptop - 8 GB VRAM - 32 GB DDR5 - Windows - CUDA 13.3 - 131,072-token context</em></sub></p>

| Model | Decode | Prompt processing |
|---|---:|---:|
| Qwen3.6-35B-A3B | 98-102 t/s | 1,519-1,769 t/s |
| Flint 40B-A2.5B | 56-63 t/s | 1,075 t/s |

Qwen3.6 typically reaches around 100 t/s decode, with reported long-session throughput around 80 t/s.

Flint measurements are based on a smaller number of runs and should be treated as preliminary.

Results depend on model configuration, context length, and hardware.

## Requirements

Tested configuration:

- NVIDIA RTX 3070 Ti Laptop GPU, 8 GB VRAM
- 32 GB system RAM
- Windows
- CUDA Toolkit 13.3

Build dependencies:

- C++ compiler
- CUDA Toolkit 13.x
- CMake 3.24+
- Python 3.10+

Other GPU configurations and operating systems have not been verified.

## Build

The build process is the same as upstream PolyStrata. No separate build system is required.

For the tested RTX 3070 Ti configuration, the CMake commands are:

```bat
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target strata-poly -j 6
```

Set `CMAKE_CUDA_ARCHITECTURES` to match your target GPU:

| GPU generation | Architecture |
|---|---:|
| RTX 20 series | 75 |
| RTX 30 series | 86 |
| RTX 40 series | 89 |
| RTX 50 series | 120 |

These are CUDA compilation targets, not hardware validation claims.

For manual setup and platform-specific instructions, see [docs/BUILD.md](docs/BUILD.md). For launcher configuration, see [docs/LAUNCHERS.md](docs/LAUNCHERS.md).

## Compatibility and limitations

- Based on PolyStrata `0.1.45-poly.10`.
- Tested with two model configurations on one GPU.
- Windows is the tested operating system.
- Other GPU generations, Linux, and additional model configurations are not verified.
- Newer upstream changes are not automatically merged. Individual changes may be ported when needed and tested.

## Credits

HyperStrata is a fork of [PolyStrata](https://github.com/VecSzn/PolyStrata), which builds on
[Strata](https://github.com/Niko1221/Strata) by [Niko1221](https://github.com/Niko1221). Those projects
provide the inference engine, the server and the model support.

It also builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml)
by the ggml authors, both under the MIT licence. The build fetches a pinned llama.cpp commit and compiles its
CUDA kernels; the copied block layouts and codebook grids for the K-quant and Q4_0 formats live in
`third_party/ggml/`, and the MMQ scheduler our prefill path derives from is llama.cpp's. Those two projects are
the reason this engine runs at all on a card this small.

Model files are not distributed with this project. Their licences come from their publishers.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for licensing terms and the full list of third-party components.
