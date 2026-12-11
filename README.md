# HyperStrata

Run a 35B-class AI model on your own PC — private, offline, no subscription.

HyperStrata is an open-source engine built for one specific kind of machine:
a midrange PC with an 8 GB NVIDIA card and 32 GB of RAM. Those models do not
fit in 8 GB of VRAM, so the engine streams their experts between RAM and
VRAM while it runs. That is the whole idea, and it works: one program,
`hyper`, serves four model families — Qwen4-35B-A3B, Qwen3.6-35B-A3B and its
distills, Flint 40B-A2.5B, and Inkling-2-Mini — with a 131072-token context,
as chat in your browser and as an API at `127.0.0.1:8080`. Nothing you type
ever leaves your machine.

**Will it run on your PC?** If you have an NVIDIA card with 8 GB of VRAM and
32 GB of RAM, yes — that is exactly the PC it was tuned on. With 16 GB of RAM
it still runs, just more slowly. You will need about 25 GB of free disk per
model.

One honest note before you download anything: this is an experimental
research engine, built by learning how inference works. It is not a finished
product. Speeds are measured per card and per build and recorded in
[docs/BENCH.md](docs/BENCH.md); only RTX 30 cards have a recorded run so far,
and full-128K speed is still being proven (the longest recorded session
reached 71,274 tokens). If that sounds like your kind of project, welcome.

## What you need

To run it:

- One NVIDIA card, compute capability 6.0 or newer ([docs/GPU_LANES.md](docs/GPU_LANES.md))
- A current NVIDIA driver
- Python 3.11 or newer (`winget install Python.Python.3.12` on Windows)
- About 25 GB of disk per model

To build it from source, additionally:

- CUDA toolkit 12.x or 13.x, chosen by card in the lane table
- Visual Studio 2022 Build Tools with the C++ workload (Windows), or gcc (Linux)
- CMake 3.24 or newer; Ninja below compute 7.5 on Windows, always on Linux

That is the full list. There is no Metal backend and no CPU-only mode — if
your PC has no NVIDIA card, this engine is not for you, and it will tell you
so to your face rather than fail mysteriously later.

## Get running (six steps)

1. **Install the prerequisites.** Windows: run `tools\install-prereqs.ps1` from
   an elevated PowerShell in the `dev/` folder (add `-CudaVersion 12.4` for GTX
   10 cards); it installs only what is missing. Linux: `sudo apt install
   python3 python3-venv build-essential cmake ninja-build`, plus the CUDA
   toolkit for your card. A signed prebuilt bundle is planned but not
   published yet, so source is the path today. Details:
   [docs/INSTALL.md](docs/INSTALL.md), [docs/INSTALL-LINUX.md](docs/INSTALL-LINUX.md).
2. **Put the tree somewhere you own** — not `Program Files`, not a read-only
   path. The lab writes `hyper-lab/` beside the tree and builds inside it.
3. **Open the lab:** `hyper_lab.bat` (Windows) or `./hyper_lab.sh` (Linux,
   `chmod +x` once if needed). The first start creates a private Python
   environment (~210 MB, network once, a few minutes; the window can look
   frozen — it is working). If Smart App Control blocks the unsigned lab:
   **More info → Run anyway**.
4. **Build:** press `B` on the Build page. The first build is the full compile
   for your card, parallel on every core; later builds are incremental and
   reuse the compiler cache. The lab names anything missing instead of failing
   silently.
5. **Add your model folder:** Models page → `o` → `a` add folder → `Enter` scan
   → `s` save. The lab reads each GGUF header, groups launchers by engine, and
   refuses files it cannot run with the reason named.
6. **Start:** `Enter` on Launchers. Chat opens at `http://127.0.0.1:8080`;
   stop with `x`. Any OpenAI/Anthropic client can use `http://127.0.0.1:8080/v1`.

## Models

You bring your own GGUF files; nothing is distributed with this project. Start
with a Q4_K file from [Unsloth on Hugging Face](https://huggingface.co/unsloth)
(author `unsloth`, Files tab):

| family | GGUF arch | file | size |
| --- | --- | --- | --- |
| Qwen3.6-35B-A3B | `qwen35moe` | `...UD-Q4_K_M.gguf` | 21.1 GB |
| Cyber-Tiel Coder | `qwen35moe` | `...MTP-UD-Q4_K_M.gguf` | 21.0 GB |
| Flint 40B-A2.5B | `flint` | `...UD-Q4_K_XL.gguf` | 23.3 GB |
| Inkling-2-Mini | `inkling2` | `...UD-Q4_K_M.gguf` | 15.5 GB |
| Qwen4-35B-A3B | `qwen4exp` | see [docs/MODELS.md](docs/MODELS.md) | see MODELS.md |

Split files (`-00001-of-00002.gguf` …) go in one folder; the launcher uses
part 1. Pictures need the paired `mmproj` file; without one the launcher is
text-only (Flint has no picture path). Full list and status:
[docs/MODELS.md](docs/MODELS.md). Common questions: [docs/FAQ.md](docs/FAQ.md).

## Updating (and going back)

Settings → Update is the one place: newer source rebuild, engine swap, dropped
`.zip`, or Migrate from an old lab. Your saved launchers are resolved against
the new engine — your flags are never silently changed: missing core flags are
added at the new defaults (logged), flags the new engine no longer lists are
dropped (logged), your model/context/sampling choices stay byte-for-byte. Up
to three engine builds are kept; going back is picking the older one. Nothing
updates itself. Stop a running model with `x` first (it holds the exe).

## When it stops at start

Refusals name the reason before a model is touched: card newer than the build
(names the newest lane carried; `HYPER_ALLOW_PTX_JIT=1` overrides with a
warning), driver older than the build (prints both versions), card not a
supported lane, or not enough free VRAM (prints both figures). The lab also
warns before starting a model larger than your RAM. Full list:
[FAQ §refusals](docs/FAQ.md#the-engine-stopped-at-start).

## The lab, page by page

Build (compile + install engines) · Models (scan, group by engine) ·
Launchers (start/stop) · Server (log, speed, heat) · Settings (update, shim
command, preferences). Keys live on each screen's hint line; the owner never
edits config files by hand.

## Read next

| page | what it covers |
| --- | --- |
| [docs/FAQ.md](docs/FAQ.md) | the questions everyone asks first, answered |
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | one-page path: install, build, run, stop |
| [docs/INSTALL.md](docs/INSTALL.md) / [INSTALL-LINUX.md](docs/INSTALL-LINUX.md) | click-by-click install per OS |
| [docs/BUILD-WAYS.md](docs/BUILD-WAYS.md) | the three build routes |
| [docs/MODELS.md](docs/MODELS.md) | every model file, size and status |
| [docs/GPU_LANES.md](docs/GPU_LANES.md) | every card lane and its CUDA toolkit |
| [docs/ENGINE.md](docs/ENGINE.md) | engine options, memory, KV rules |
| [docs/BENCH.md](docs/BENCH.md) | recorded runs; unmeasured stays PENDING |
| [launcher/README.md](launcher/README.md) | the lab window, page by page |

## Third parties

HyperStrata was built from PolyStrata (https://github.com/VecSzn/PolyStrata), which was built on Strata (https://github.com/Niko1221/Strata). It carries one engine patch of its own: the
q4_0 KV cache. It exists to maintain that engine, port the four arches to it, and tune the result
for 8 GB of VRAM and 32 GB of RAM. That is why the model list is short. A model is added only when
it runs well on that hardware, and an unmeasured file stays PENDING.

HyperStrata is released under the MIT licence. It builds on llama.cpp and ggml by the ggml
authors (MIT), on the NVIDIA CUDA toolkit, and on Python packages that keep their own licences.

See [LICENSE](LICENSE) for the terms and [NOTICE](NOTICE) for the third-party list.
