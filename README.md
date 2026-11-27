# HyperStrata

HyperStrata is an experimental CUDA inference engine for one machine. It runs one engine,
`hyper`, for three model families: Qwen3.6 and its distills, Flint and Inkling 2. It is not an
official NVIDIA or Microsoft product.

It descends from the [Strata](https://github.com/Niko1221/Strata) and
[PolyStrata](https://github.com/VecSzn/PolyStrata) projects (MIT); their engines are not part of
this tree. It builds on a pinned ggml, carries no vendored upstream source, and keeps small,
hash-checked deltas where an upstream tool needs a capability it does not have.

## Status: experimental

The engine core is experimental. Treat every build as a candidate, not a product:

- Command-line flags, run-config fields and environment names can change between builds.
- Performance is per build and per arch. A number is real only for the exact binary and prompt
  that produced it; everything else is PENDING.
- Only the three families above are supported. Another GGUF architecture is refused by name.
- The lab keeps your models and its engine backups, but a saved run config may need to be
  re-created after an upgrade.
- "Works" means the verification matrix passes for that arch. It is not a promise about a
  future build.

This release is source only. You build the engine on your PC. Read the source first if you want.
No prebuilt engine is included.

## Supported setup

- One NVIDIA consumer card with 8 GB of VRAM. A larger card works.
- 16 to 32 GB of system RAM. With 16 GB, run the smaller files only.
- 131072-token context and the q4_0 KV cache, which is the default.
- Windows 10 or 11. Linux builds from the same project, but this project measured Windows.

## The engine is unsigned

The engine you build has no publisher signature and no reputation yet. Windows SmartScreen may
warn when you run it; that is expected. The trust model is the source you can read and build
locally, not a binary you must trust.

## First three steps

1. Double-click `hyper_lab.bat`. The lab is the only entry point.
2. On the engine page, press `Enter` to build for this PC.
3. When the build succeeds, point the lab at the folder that holds your `.gguf` files.

The lab writes the launchers and starts the model. The sections below explain each step.

## Start here

You do not compile this by hand. One window does it.

### 1. Install these once

| install | why | note |
| --- | --- | --- |
| NVIDIA driver | runs the card | already on a gaming PC |
| [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 12.x or 13.x | compiles the kernels | 13.0 or newer for RTX 50; 12.x for GTX 10 |
| [CMake](https://cmake.org/download/) 3.24 or newer | configures the build | tick "Add CMake to the system PATH" |
| [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) | the C++ compiler | tick "Desktop development with C++" |
| [Python](https://www.python.org/downloads/windows/) 3.10 or newer | runs the model server | tick "Add python.exe to PATH" |

Keep about 10 GB of disk free. The first build downloads about 36 MB of llama.cpp once.

### 2. Get the files

Download the repository as a ZIP from
[github.com/theacidblack/HyperStrata](https://github.com/theacidblack/HyperStrata), or clone it.
Unzip it to a normal local folder.

### 3. Double-click hyper_lab.bat

The window does the rest:

- It reads your card and chooses the CUDA architecture for you.
- It builds when you press `Enter`. You type no commands.
- When the build succeeds, it asks for the folder that holds your `.gguf` files.
- It lists only the files this engine can run.
- `Enter` on Launchers starts the selected model.

If a page says `STOP`, it names the items that are missing. Install them, close the window, and
open it again.

You need at least one model file. The pages in [docs/models](docs/models) name the source for
every file this engine runs.

The screen-by-screen guide is in [launcher/README.md](launcher/README.md).

HyperStrata keeps a Q4_0 KV cache and the expert cache inside the card and RAM budget, so a 35B
or 40B mixture-of-experts model runs at long context on a small card. The engine selects the
family from the GGUF header.

## Models this engine runs

All files below are Unsloth GGUF files. "Runs" means the engine loads the file and answers on the
reference machine. A speed is listed only where a run was recorded.

| family | architecture | files used here | MTP | pictures |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | `qwen35moe` | UD-Q4_K_M (21.1 GB), UD-Q5_K_M (25.2 GB), UD-Q6_K (27.3 GB) | own nextn head | yes |
| Cyber-Tiel Coder 35B-A3B | `qwen35moe` | MTP-UD-Q4_K_M (21.0 GB), UD-Q5_K_XL (25.1 GB) | own draft block | yes |
| Flint 40B-A2.5B | `flint` | UD-Q4_K_XL (23.3 GB) | none | no file here |
| Inkling-2-Mini | `inkling2` | UD-Q4_K_M (15.5 GB) | DSpark, off in this fork | yes |

Cyber-Tiel Coder is a Qwen3.6-35B-A3B distill. Other `qwen35moe` distills run through the same
code path.

The engine also reads the `clover_moe` architecture through the Qwen3.5/3.6 path. No Clover file
was tested here.

The full file list, sizes, memory needs and status are in [docs/MODELS.md](docs/MODELS.md).
Recorded speeds are in [docs/BENCH.md](docs/BENCH.md).

## The first start, in the window

1. **Welcome** lists the three steps.
2. **Engine** shows this PC's card, CUDA architecture, job count and picture encoder. `Enter`
   builds. `C`, `J` and `V` change arch, jobs and pictures.
3. **Build** shows the live log. The first build fetches llama.cpp, then compiles CUDA for this
   card only.
4. **Model folder** opens by itself after a successful build. `A` adds a folder, `M` types a path,
   `Enter` scans. Files whose architecture this engine cannot run are counted as skipped.
5. **Launchers** starts the selected model with `Enter`. The run bar under the tabs shows whether
   a model runs and which one.

`Esc` skips a step. Every step can be redone later: the engine on Build, the model folders on
Models (`O`), the engine file on Settings (`U` updates from a folder, an engine file or a zip, `F`
builds from a source folder).

The window paints text on the terminal's own background. It does not fill the screen with a
colour.

## Build

The lab detects the card and runs the correct CMake command. To build by hand:

```bat
cmake -S . -B build-hyper -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON ^
  -DGGML_NATIVE=ON ^
  -DSTRATA_PORTABLE=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=86-real
cmake --build build-hyper --config Release --target hyper --parallel 6
```

Copy `build-hyper\Release\hyper.exe` to `build\hyper.exe`; that is the path the lab and the server
use. Change `86` to your card's value:

| Card | Value |
| --- | --- |
| GTX 10 series | `61` |
| GTX 16 / RTX 20 series | `75` |
| A100 / A-series | `80` |
| RTX 30 series | `86` |
| RTX 40 series | `89` |
| RTX 50 series | `120` |
| This card only | `native` |

The engine supports these five consumer lanes: 6.1, 7.5, 8.6, 8.9 and 12.0.

A GTX 10 (Pascal) card needs a CUDA 12.x toolkit. CUDA 13 has no code for it. Add
`-DSTRATA_EXPERIMENTAL_SM60=ON` and write the value as `61`, with no `-real`.

The build and the architecture check are proven for `61` and `86`. No run has been made on 75,
89 or 120 hardware, so no speed number exists for those cards.

A build with no architecture value targets `120` only. The engine then stops at start with
"this engine has no code for <GPU>".

The full procedure, Linux commands and failure cases are in [docs/BUILD.md](docs/BUILD.md).
The engine options, memory placement and KV rules are in [docs/ENGINE.md](docs/ENGINE.md).
How the engine and its three arches are organised is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Features

### Q4_0 KV cache

The fork adds `--kv q4_0` for the K and V attention caches.

- 576 bytes per row, against 1,088 bytes for Q8_0.
- The attention kernels read the packed values directly.
- The launchers and the lab set `q4_0` for every family.
- `q4_0` is the only KV format for Inkling-2. The engine selects it when `--kv` is absent.

`q8_0` and `fp16` are available for Qwen3.6 and Flint, as opt-in choices. The engine, the lab
and every launcher default to `q4_0`, which is the format this fork tests and publishes. Do not
mix formats within one model family when you compare speeds.

### Model placement

The engine keeps part of each mixture-of-experts layer in VRAM and the rest in system RAM.

- The expert cache in VRAM holds the experts used most.
- The other experts stay in RAM and move to the card when a token needs them.
- `--ram-experts-mib -1` keeps every expert in RAM. The Qwen Q4 and Flint Q4 presets use it.
- `--expert-swaps N` moves experts into VRAM while an answer is written.

### MTP and the draft block

Qwen3.6 and Cyber-Tiel carry their own multi-token head. The engine uses that head to guess the
next tokens and checks the guesses in one pass. A separate draft file is not needed and measured
no gain at long context on an 8 GB card.

`--no-draft` turns the guess block off.

### Pictures

A model with an mmproj file reads pictures. The lab builds the picture encoder when the `pictures`
setting is on.

- Qwen3.6 and Cyber-Tiel use `mmproj-Q8_0`.
- Flint has no mmproj file here.
- Inkling-2 uses `mmproj-BF16`. The picture build applies its own projector patch before it
  configures.

### Expert profile

`--expert-profile FILE` saves the expert use counts at the end of a run and reads them at the next
start. The cache becomes better with use. Without the flag, the counts last one run.

### CPU cores

`--cpu-cores N|LIST` keeps the process on chosen physical cores. `--cpu-threads LIST` keeps it on
chosen logical processors. The lab's Settings page writes the list for you. Leave 1 or 2 cores for
the system on a laptop.

## Measured

Engine-log numbers on the reference machine: RTX 3070 Ti Laptop, 8 GB VRAM, 32 GB DDR5, Windows,
CUDA 13.3, 131072-token context, `--kv q4_0`.

| Model | Decode | Prompt read | Date |
| --- | ---: | ---: | --- |
| Qwen3.6-35B-A3B UD-Q4_K_M | 98-102 tok/s | 1,519-1,769 tok/s | 2026-11-23 |
| Flint 40B-A2.5B UD-Q4_K_XL | 56-63 tok/s | about 1,500 tok/s at 11,437 tokens | 2026-11-18 |
| Inkling-2-Mini UD-Q4_K_M | 41.5 tok/s | 933 tok/s at 13,699 tokens | 2026-11-24 |

A speed claim needs a same-binary A/B on the same prompt. Smaller differences are noise.
The rows, the workloads and the open gaps are in [docs/BENCH.md](docs/BENCH.md).

## Requirements

Tested configuration:

- NVIDIA RTX 3070 Ti Laptop GPU, 8 GB VRAM, compute capability 8.6.
- 32 GB system RAM.
- Windows 10 or 11.
- CUDA Toolkit 13.x.

Build dependencies:

- Visual Studio 2022 Build Tools with the C++ workload, or GCC/Clang.
- CUDA Toolkit 13.x, or 12.x for a GTX 10 card. RTX 50 cards need 13.0 or newer.
- CMake 3.24 or newer.
- Python 3.10 or newer for the server and the tokenizer tool.

The CPU floor for a release build is AVX2, FMA and F16C. The engine uses AVX-512 and AVX-VNNI
when the CPU has them. The engine supports compute capability 6.1 and newer. CMake refuses a
value below `60`.

## Compatibility

- Based on PolyStrata `0.1.45-poly.10`.
- CUDA only. There is no Metal, SYCL or HIP backend in this tree.
- Windows is the tested system. Linux builds from the same CMake project.
- One CUDA architecture per build, or a list of them.
- `STRATA_PORTABLE` stays OFF. The build is native to the PC.
- Newer upstream changes are not merged automatically.

## Documentation

| file | what it covers |
| --- | --- |
| [docs/README.md](docs/README.md) | index of every document |
| [docs/ENGINE.md](docs/ENGINE.md) | the engine, its options and its memory rules |
| [docs/MODELS.md](docs/MODELS.md) | every model family and file, and its status |
| [docs/BENCH.md](docs/BENCH.md) | the test workloads and the recorded runs |
| [docs/BUILD.md](docs/BUILD.md) | manual build on Windows and Linux |
| [docs/LAUNCHERS.md](docs/LAUNCHERS.md) | a launcher, a tokenizer pack and the server |
| [launcher/README.md](launcher/README.md) | the lab window, its pages and its keys |
| [AGENTS.md](AGENTS.md) | instructions for an agent that builds this engine for a user |

## Credits

HyperStrata is a fork of [PolyStrata](https://github.com/VecSzn/PolyStrata), which builds on
[Strata](https://github.com/Niko1221/Strata) by Niko1221. Those projects provide the inference
engine, the server and the model support.

It also builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) and
[ggml](https://github.com/ggml-org/ggml) by the ggml authors, both under the MIT licence. The build
fetches a pinned llama.cpp commit and compiles its CUDA kernels; the block layouts and codebook
grids for the K-quant and Q4_0 formats are read from that commit's `ggml/src/ggml-common.h`.

Model files are not distributed with this project. Their licences come from their publishers.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the licence terms and the third-party list.
