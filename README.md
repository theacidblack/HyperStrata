# HyperStrata

HyperStrata is an experimental local-inference engine for one PC, Windows or Linux, with one NVIDIA
card.
It runs one engine, `hyper`, for four model families: Qwen4-35B-A3B (the primary model since
2026-12-04), Qwen3.6-35B-A3B and its distills, Flint 40B-A2.5B, and Inkling-2-Mini. The shipped
context setting is 131072 tokens, and the KV cache is sized for it. A full 128K working set is
unproven: the longest recorded session here reached 71,274 tokens, and every 128K cell in
[BENCH.md](docs/BENCH.md) is PENDING. A PC with 16 GB of RAM
runs it more slowly because the model pages to disk. Before a start, the lab compares the model
size with the PC's RAM and asks before it continues on a PC with less RAM than the model. It is not
a product. Every build is a candidate, and only the workload you measured is a fact.

HyperStrata is a personal research project. A large part of it is the owner learning how inference
works by building it. It is not a competing engine, and it does not try to replace llama.cpp or any
other inference program: it reuses their kernels where that is sound and takes its own path where
the hardware demands it. Every release is an experimental candidate, not a product. The target is
the memory-starved tier, one 8 GB card and 32 GB of RAM, where a 35B or 40B model does not fit in
VRAM. Getting a long context out of that small a card is the research question.


## What this repo is

Four parts, one tree.

| part | what it is |
| --- | --- |
| engine | `hyper`, C++ and CUDA, in `src/hyper/`. Reads GGUF files and runs prefill, decode, attention, routed experts and the KV cache with its own kernels. |
| server | Python, in `serve/`. Starts the engine, applies the chat template, and serves the OpenAI and Anthropic APIs on `127.0.0.1:8080`. |
| lab | the terminal window, in `launcher/newlab/`. `hyper_lab.bat` on Windows and `hyper_lab.sh` on Linux start the same Python lab: it builds the engine, edits models, starts the server and shows speed and heat. `hyper_lab.command` opens the same lab on macOS, but a Mac cannot build or run the engine: it is CUDA only. |
| docs | this page and `docs/`. The engine options, the models, the builds and the records. |

One engine, `hyper.exe` on Windows and `hyper` on Linux, runs all four families. Only CUDA is
supported and tested here: there is no CPU-only engine, and a PC with no NVIDIA card is refused at
start. On CUDA the KV cache is q4_0 by default, the lab sets the context to 131072 and the prompt
batch to 1024. The cache takes three formats only: `q4_0`, `q8_0` and `fp16`. `q8_0` and `fp16` are
opt-in; `int8` and `int8k` stop at load with a sentence.
The engine's own default context is 8192, so a hand-written command must pass `--max-context`.

The engine core is experimental. Flags, run-config fields and environment names can change
between builds. A speed belongs to one binary and one arch; a number from another build is a
question, not an answer. Only the four families below are supported. Any other GGUF architecture
is refused by name, before it loads.

## Get HyperStrata running

One path, six steps. The long version, click by click, is [docs/INSTALL.md](docs/INSTALL.md) on
Windows and [docs/INSTALL-LINUX.md](docs/INSTALL-LINUX.md) on Linux.

1. **Download the release bundle for your GPU.** A bundle carries a source tree and a built engine
   together. Pick by the CUDA major your card needs: `cuda12` covers lanes `60`, `61` and `70` and
   also runs `75` to `90`; `cuda13` covers `75` to `90` and the Blackwell lanes `100`, `103` and
   `120`. Two bundles exist per OS:

   | card | bundle |
   | --- | --- |
   | GTX 10, P100, V100 (lanes `60`, `61`, `70`) | `cuda12` |
   | GTX 16 and RTX 20 through H100 (lanes `75` to `90`) | either; `cuda13` is the newer toolkit |
   | B100, B200, GB200, B300, GB300, RTX 50 (lanes `100`, `103`, `120`) | `cuda13` only |

   So the four downloads are `cuda12` and `cuda13`, each on Windows and on Linux. An RTX 30 card
   (lane `86`) takes either.
2. **Unzip it anywhere you own.** For example `D:\HyperStrata` or `$HOME/HyperStrata`. Keep it out of
   `Program Files` and out of a read-only path: the lab writes `hyper-lab` beside the tree and
   builds inside it.
3. **You need two things: the NVIDIA driver and Python 3.11 or newer.** A prebuilt bundle needs no
   CUDA toolkit and no C++ build tools. Get Python on Windows with
   `winget install Python.Python.3.12`, or from
   [python.org/downloads](https://www.python.org/downloads/) with "Add python.exe to PATH" ticked.
   On Linux: `sudo apt install python3 python3-venv`.
4. **Open `hyper_lab.bat`** on Windows, or `./hyper_lab.sh` on Linux (run `chmod +x hyper_lab.sh`
   once if a copy lost the executable bit). If Windows Smart App Control blocks the unsigned lab,
   press **More info**, then **Run anyway**. The first start makes a private Python environment,
   about 210 MB, and needs network once.
5. **Add your model folder.** Files are named in [docs/MODELS.md](docs/MODELS.md). `Tab` to Models,
   press `o`, then `a` to add a folder (or `t` to type a path, `b` to browse), `Enter` to scan, `s` to
   save.
6. **Press `S` on the Build page**, or `Enter` on Launchers, to start the selected model. The chat
   page opens at `http://127.0.0.1:8080`. Details are in [Start a model](#start-a-model) below.

Bundles are not signed yet, so no public bundle is published today. Until one is, build from source
with the three steps below; the rest of this page is the same program either way.

1. Install the prerequisites with `tools\install-prereqs.ps1` from an elevated PowerShell in the
   `dev` folder (`-CudaVersion 12.4` for a GTX 10 card). The script installs only what is missing.
2. Open `hyper_lab.bat` and press `B` on the Build page. The first build is the full compile for your
   card; later builds reuse what they can.
3. Add a model folder and press `S`, as in steps 5 and 6 above.

A source build also needs the CUDA toolkit, a C++ toolchain, CMake and (below compute 7.5) Ninja. The
lab checks each one and names whatever is missing. The full route, including the agent and the
by-hand ways, is in [docs/BUILD-WAYS.md](docs/BUILD-WAYS.md).

| item | Windows | Linux |
| --- | --- | --- |
| NVIDIA card | one card from the table below | same |
| NVIDIA driver | from [nvidia.com](https://www.nvidia.com/Download/index.aspx) | the distribution driver package |
| Python | [3.11 or newer](https://www.python.org/downloads/windows/), on PATH | `python3` and `python3-venv`, 3.11 or newer |
| memory | 32 GB RAM, 8 GB VRAM; 16 GB runs, more slowly | same |
| disk | about 10 GB for a source build, about 25 GB per model | same |
| CUDA toolkit (source build only) | version by card, the one table is [docs/GPU_LANES.md](docs/GPU_LANES.md) | same |
| C++ toolchain (source build only) | [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with "Desktop development with C++" (MSVC v143 and the Windows SDK) | `build-essential` (GCC) |
| CMake (source build only) | [3.24 or newer](https://cmake.org/download/), on PATH | `cmake`, 3.24 or newer |
| Ninja (source build only) | only for cards below compute 7.5 | `ninja-build`, always |

Checks: `nvidia-smi`, `python --version`, then `nvcc --version` and `cmake --version` for a source
build. On Windows the C++ tools also appear as the Start menu entry "x64 Native Tools Command Prompt
for VS 2022". On Linux, `gcc --version` and `ninja --version` confirm the toolchain.

Git is needed only to fetch branch `dev` yourself. After the tree is on disk nothing reads it, and a
bundle needs no git at all.

## Updating

Settings > Update is the one place. It asks for a newer source and rebuilds it here, or takes a newer
source together with a ready engine. The same screen also takes a dropped `.zip` on the Build page,
builds from a source folder, and imports an old lab's model list and settings with Migrate. Stop the
running model with `x` first: a running engine holds `build\hyper.exe`. Nothing updates itself, and
up to three engine builds are kept beside the current one.

## Where the code comes from

The tree that holds the lab is the development branch, `dev`. The public repository's default
branch is `main`, and its Download ZIP gives an older program with no lab: no `hyper_lab.bat`, no
`launcher/`, and a different server. Until the development branch is published, the only public
source of the program this page describes is branch `dev`, and no signed bundle exists yet. A
collaborator with access checks out `dev`.

A shallow clone is enough. The build fetches one pinned source archive, and nothing in the lab reads
git history.

## Cards and CUDA lanes

The build carries code for the card it names, so the CUDA toolkit depends on the card. The one
toolkit table is [docs/GPU_LANES.md](docs/GPU_LANES.md). In short: lanes `60`, `61` and `70` need
CUDA 12.x, lanes `75` to `90` take CUDA 12.x or 13.x, and lanes `100` and up need CUDA 13.0 or
newer. A prebuilt bundle is chosen by the same rule, in step 1 above.

| card | arch value |
| --- | --- |
| GTX 10 series (Pascal), P100 | `61`, `60` |
| V100 (Volta) | `70` |
| GTX 16 or RTX 20 series (Turing), T4 | `75` |
| A100, A30 | `80` |
| RTX 30 series (Ampere), A10, A40 | `86` |
| RTX 40 series (Ada), L4, L40 | `89` |
| H100, H200 | `90` |
| B100, B200, GB200 | `100` |
| B300, GB300 | `103` |
| RTX 50 series (Blackwell), RTX PRO Blackwell | `120` |
| GB10 (DGX Spark) | `121` |

The lab does not offer the two aarch64 Jetson modules (Xavier `72`, Thor `110`). They need a build
on the device and have never been verified, so a card that reports one is refused with a sentence.
`121` (GB10) is also aarch64: this tree refuses an aarch64 configure until NEON CPU kernels exist,
so `121` is REFUSED.

Only lane `86` (RTX 30) has a run record: a build exists, a model ran, and the numbers were
recorded, on Windows and in WSL. Linux x64 `86`, `90`, `100` and `120` also build in CI at
CUDA 13.0, which is COMPILE-VERIFIED and no more: there is no run on those cards. Every other x64
lane is PENDING; no build and no run is recorded here, so no speed is known for those cards. `121`
and macOS are REFUSED. The lane table, with the toolkit each lane needs, is
[docs/GPU_LANES.md](docs/GPU_LANES.md). Lanes `60`, `61` and `70` need a CUDA 12.x toolkit, and the
lab adds `-DHYPER_EXPERIMENTAL_SM60=ON` by itself when the arch is below 7.5.

On Windows, a card at compute 7.5 or above uses the Visual Studio generator when Visual Studio
carries that toolkit's CUDA customisation; otherwise the lab uses Ninja. A card below it needs the
Ninja generator, the CUDA 12.x compiler pinned by path, and the Visual Studio environment loaded
first. Linux always uses Ninja. The lab picks this by itself.

### First run

The first `hyper_lab.bat` or `./hyper_lab.sh` creates a private Python environment before the lab
window appears. It is about 210 MB, in `hyper-lab\venv` on Windows and `hyper-lab/venv` on Linux,
the folder beside `dev`. It installs about 35 pinned
packages, so it needs network once and usually takes a few minutes. The console prints nothing
while it works; on Windows the window can look frozen. Later starts skip this step.

The first screen is a short checklist with its own keys: `B` starts a build, `e` opens the Build
page without starting, `s` (or `o`) opens Setup, `t` creates a second Python under `hyper-lab`, and
`esc` closes. `Enter` closes the card without doing anything. The normal path does not need `t`. A
prebuilt engine passes the Engine step by itself, so the card never asks for a build it does not
need.

### Start it from any terminal on Windows

By default only `hyper_lab.bat` starts the lab. To also get a `hyperlab` command, open Settings
and press `P`. The lab writes a small shim into a folder you own that is already on PATH,
preferring `%LOCALAPPDATA%\HyperStrata\bin`. It does not edit PATH, and it says so when no
writable folder is on PATH.

Press `P` again to remove it. The lab deletes the shim and leaves the folder and PATH as they were.
No admin rights are used.

If you move or rename the tree, press `P` twice after the move, or run this once:

```powershell
powershell -ExecutionPolicy Bypass -File tools\install-hyperlab.ps1
```

`-Uninstall` removes the shim and the PATH entry that the PowerShell script added. The in-app key
never edits PATH.

### Linux: `hyper_lab.sh`

Linux starts the same lab. `hyper_lab.sh` runs `launcher/newlab.sh`, the Python lab, so the
screens, the keys and the build path are the ones `hyper_lab.bat` opens. The lab needs Python
3.11 or newer and makes its own environment on the first run:

```sh
chmod +x hyper_lab.sh
./hyper_lab.sh
```

If the executable bit was lost in a copy, the `chmod` line is the fix. The `hyperlab` command is
available from Settings `P` on Linux too; it writes `~/.local/bin/hyperlab` and does not edit PATH.

macOS uses `hyper_lab.command`, which opens the same lab through `launcher/newlab.command`. It
cannot build or run the engine: the engine is CUDA only, and a Mac has no NVIDIA card. The Build
page refuses with one sentence: "macOS builds no engine: the engine needs CUDA, and there is no
Metal backend." The macOS entry was never run on a Mac here, so macOS is PENDING.

The lab reads the card, builds the engine, scans a model folder and starts a model. The chat page
opens at `http://127.0.0.1:8080`. The Linux install steps are in
[docs/INSTALL-LINUX.md](docs/INSTALL-LINUX.md).

## Build the engine

There are three ways, each with a Windows page and a Linux page: open the lab, ask an agent, or run
the commands by hand. The order matters, and the detail is in
[BUILD-WAYS.md](docs/BUILD-WAYS.md).

The lab finds the card, the CPU, the toolkit and the generator, then writes the commands. It names
the result as one compatibility profile, for example `sm_86, CUDA 13.3, native`, with one verdict:
`runs here` when the build targets this PC's card, `other card` when it targets a different card,
or `refused` with the reason. `THIS PC` shows the card and its compute capability, the driver's CUDA
version, the CPU, every installed toolkit, and each tool found or missing. You do not need to read a
compiler flag; open `EXACT COMMANDS` only when you want the command itself.


| row | meaning |
| --- | --- |
| arch | the CUDA architecture for this card, as a number or `native`. The lab adds `-real`. |
| toolkit | which installed CUDA builds it. `auto` takes the newest one that lists the arch. |
| generator | `auto` is Visual Studio at 7.5 or above when Visual Studio carries that toolkit, otherwise Ninja; Ninja below it. `G` forces one. |
| jobs | parallel compiler jobs. 6 is the reference choice. |
| folder | where the build lands. Each generator and toolkit pair keeps its own folder. |
| extra | free CMake arguments. Type `-` to clear them. |

The arch is per card because the engine holds machine code only for the values it was built for.
A build for `86` does not run on `120`, and a build with no value at all targets `120` only. If the
binary has no code for the card it finds, the engine stops at start and says so.

On Windows, these are the shape of the commands the page writes for a card at 7.5 or above. It also
adds `-DHYPER_ENABLE_VISION=ON` and a job count taken from this PC:

```
cmake -S <root> -B <root>\build-hyper -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_BUILD_TYPE=Release -DHYPER_ENABLE_CUDA=ON -DGGML_NATIVE=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=<arch>
cmake --build <root>\build-hyper --config Release --target hyper --parallel <jobs>
```

A card below 7.5 gets the Ninja lane instead:

```
call "<vs>\VC\Auxiliary\Build\vcvars64.bat"
cmake -S <root> -B <root>\build-hyper-ninja-12.4 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DHYPER_ENABLE_CUDA=ON -DGGML_NATIVE=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=61 ^
  -DHYPER_EXPERIMENTAL_SM60=ON ^
  -DCMAKE_CUDA_COMPILER="<cuda 12.4>\bin\nvcc.exe" ^
  "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler"
cmake --build <root>\build-hyper-ninja-12.4 --target hyper --parallel <jobs>
```

On Linux the lab writes the same choices with the Ninja generator and forwards slashes; the manual
commands are in [docs/BUILD.md](docs/BUILD.md) section 5.

On Windows the result is copied to `build\hyper.exe`; on Linux it is copied to `build/hyper`. The
first configure downloads a pinned llama.cpp once, about 36 MB. Keep about 10 GB of disk free. The
compile is the long part: the first build compiles the whole engine for your card, and later builds
reuse what they can.

This is not a generic llama.cpp build. The tree fetches a pinned llama.cpp for its kernels, then
builds its own engine around them: one binary that carries four separate, tuned model units, each
with its own loader, routing, KV rules, drafter policy and tests. The KV cache defaults to q4_0,
which keeps the attention caches small enough for a long context. All of it is sized for one 8 GB
card and 32 GB of RAM, where a 35B or 40B mixture-of-experts model does not fit and its experts
stream from system RAM.

Every build is native to the PC that runs it. The CPU code uses this machine's instruction set,
and the binary holds CUDA code only for the architectures you name. There is no portable build and
no switch for one.

The Build page also carries four CPU floors: `avx512`, `avx2`, `avx` and `none`. The default is
auto, which is native to this PC. A floor names a different CPU, and the build targets the oldest
ticked floor so one engine runs on all of them. A floor above this PC's own set is refused: a
binary built that way stops with an illegal instruction here. The empty value is native. The full
table is in [docs/BUILD.md](docs/BUILD.md).

The manual path, the Linux commands and the failure cases are in [docs/BUILD.md](docs/BUILD.md).

## Update the engine, and go back

An update here is a new engine build, kept beside the old ones. Nothing updates itself. There is
no automatic check and no polling: the lab and the engine reach the network only when you press
something, and only for the release check, the download you confirmed, or the pull.

A build is identified by its version and its CUDA lane, such as `0.2.0 cu13`. The version is the
one compiled into the binary; two builds with the same version and lane are the same engine.

**A source on this PC.** On Build press `u`, or on Settings press `u`. The prompt takes a path:
paste it or type it. It may point at a source folder, a source `.zip`, or one built engine file.
A folder is read where it is; a `.zip` is inspected before anything is written. The lab shows the
version, the file count and the size it found, then asks one line:

```
update to 0.2.1 from 0.2.0 (newer); build <root> (812 files, 4.1 MB) y/n
```

`y` unpacks the source into the lab's updates folder and makes it the source the Build screen
builds; `n` writes nothing. `B` on the Build screen builds it, and the present engine is saved
first. A rebuilt version reads `rebuild 0.2.0 from 0.2.0`; an older one reads `install 0.2.0
instead of 0.2.1`, so an old tree is never shown as a new engine. A path dropped into a terminal
arrives as pasted text, so in this prompt "drag and drop" means pasting the path. The Build page
itself also takes a dropped `.zip`.

**The release check.** On Settings, move to `check for update` in the Update group and press
`Enter`. Only then does the lab read the public repository's newest release and compare its
version with the running engine's. It answers `new version 0.2.1, download and update`, `engine
0.2.0 is up to date`, or `update check unavailable` with the reason. `download and update` asks
first, saves the release archive in the lab's updates folder, and does not build, install or
replace the running engine.

**This clone.** On Settings, move to `pull and rebuild` and press `Enter`. The lab prints the
branch, how many commits behind it is and whether the tree is clean, then runs `git pull
--ff-only`. Pressing the row is the confirmation. It refuses, with one sentence, a path that is
not a clone, a tree with uncommitted changes, a detached head, or a branch with no upstream. On
success it says how many commits arrived and names the next step: open the Build tab and press
Enter to build the new engine.

**Three engines kept.** Each build lands in `hyper-lab/engines/<version>-<lane>/`, for example
`0.2.0-cu13`, and holds the binary and the side files a launch reads. `hyper-lab/current.json`
names the build the lab launches. Up to three are kept. A fourth removes the oldest one that is
not current, and says which. The Settings Update group lists them, newest first, with version,
lane and build date, and marks the current one. `Enter` on a kept row makes that build current,
and the next server start uses it. A folder is listed, replaced or deleted only when it holds the
store's marker, `.hyper-engine.json`; a directory the lab did not create is never touched.

**An old engine under a new lab.** An old engine can meet a newer lab, with flags and presets it
was not built for. So the engine carries its own launcher defaults, compiled in, and prints them
on request:

```
hyper --defaults
version=0.2.0        # the engine version this binary was built from
lane=cu13            # the CUDA lane this binary was built for
```

Every row is read from the same parser a run uses. The lab has a reader for this table; wiring it
into the launch path is PENDING.

**Two CUDA lanes.** A build is named for its lane and its version: `hyper-cu12-0.2.0.exe` on a
CUDA 12 toolkit and `hyper-cu13-0.2.0.exe` on a CUDA 13 toolkit. `cu12` serves every card up to
`sm_90` on drivers 525 to 579. `cu13` serves `sm_75` to `sm_120` on driver 580 and newer, and is
the lane that carries Blackwell. The lane is read from the toolkit that compiled the binary,
never chosen by hand. The plain `hyper.exe` the lab launches is a copy of the lane just built.

**What is not proven yet.** No engine build has been made since `--defaults` and the lane-named
binaries landed, so that output and those file names are PENDING. The lab's `--defaults` reader is
tested with a fake only, and the launch path does not call it yet. The update services and their
screens have unit tests, but no recorded lab-suite run and no end-to-end update, download, pull or
engine switch through a live lab exists. The release check has no recorded run against the live
public repository. All PENDING.

## CPU threads and pinning

The engine runs CPU work on a fixed pool: expert compute, the indexer and the reader threads.
Two workers on the two hyperthreads of one physical core fight for the same execution units, and a
process that takes every core on a big machine starves the operating system, the driver and the
server that talks to it. So the default is a policy, not "all cores":

- the **first two physical cores** (four logical processors on a hyperthreading machine) are left to
  the system and are never used by the engine;
- the engine uses the rest, and it puts **one worker on each physical core before it uses any core's
  second hyperthread**, so no two workers share a core while a free core exists;
- on a machine too small for that rule, it reserves one core, and on a two-processor machine it
  reserves nothing. It never leaves itself without a usable CPU.

`--cpu-threads N|LIST` overrides the policy. `N` is a count taken from the processors the process may
use, starting at the lowest one the policy leaves; `LIST` is an explicit set of logical processor
numbers. `--cpu-cores` is the same flag under an old name. A pin only narrows: it never takes a
processor the process was not already allowed to use, so a launcher's own pin, a container quota or
an OS restriction is respected rather than widened.

On Windows, a launcher such as Process Lasso that pins the whole process works too and is honoured: an
already narrowed process mask is operator intent, so the engine leaves it exactly as it is, sizes its
pool from it and prints one line saying so. Pinning the process yourself and then passing a wider
`--cpu-threads` does nothing - the narrower mask wins. The default policy applies only to an unpinned
process, where the engine can see the whole machine.

Pinning is expected for a measured run. An unpinned process is scheduled wherever the OS likes,
including onto the cores the system needs, and a speed figure taken that way is not comparable with
one taken pinned. The engine prints one line at start: how many logical processors it kept, how many
it left, how many physical cores it reserved for the system, and whether it read a real topology or
had to assume one core a processor.

## When the engine stops at start

A card, a driver or a memory plan the engine cannot serve is refused before a model is touched, with
one sentence:

- **The card is newer than the build.** Its major version is above every machine code version in
  the binary. Running the older code from PTX would take fallback paths the launch was not sized
  for, so the engine stops and names the newest architecture it carries. `HYPER_ALLOW_PTX_JIT=1`
  overrides this, with a warning.
- **The driver is older than the build.** It supports an older CUDA than the toolkit the engine was
  built with. The message prints both versions; update the driver.
- **The card is not a lane.** Its compute capability is not one of the twelve in
  [docs/GPU_LANES.md](docs/GPU_LANES.md). The engine lists the lanes and stops; rebuild for the
  card's own lane.
- **It does not fit.** The start needs more VRAM than the card has free. On GB10 it needs more than
  85 percent of the shared pool, because that pool is shared with the CPU. The message prints both
  figures.

## Models

You bring your own GGUF files. Nothing is distributed with this project. The lab reads each
file's header, adds a launcher for a file it can run, and counts every other file as skipped.

### Where to get a file

A model is one file of 15 to 25 GB. The tested files are published by **Unsloth** on
[huggingface.co/unsloth](https://huggingface.co/unsloth). Search the family, open the result whose
author is `unsloth`, open its **Files** tab, and download one file:

| family | search | file to download | size |
| --- | --- | --- | --- |
| Qwen3.6-35B-A3B | [search](https://huggingface.co/models?search=qwen3.6-35b-a3b%20GGUF) | `...UD-Q4_K_M.gguf` | 21.1 GB |
| Cyber-Tiel Coder | [search](https://huggingface.co/models?search=Cyber-Tiel%20GGUF) | `...MTP-UD-Q4_K_M.gguf` | 21.0 GB |
| Flint 40B-A2.5B | [search](https://huggingface.co/models?search=Flint-40B%20GGUF) | `...UD-Q4_K_XL.gguf` | 23.3 GB |
| Inkling-2-Mini | [search](https://huggingface.co/models?search=Inkling-2-Mini%20GGUF) | `...UD-Q4_K_M.gguf` | 15.5 GB |
| Qwen4-35B-A3B | see [MODELS.md](docs/MODELS.md) | see [MODELS.md](docs/MODELS.md) | see [MODELS.md](docs/MODELS.md) |

A large model can come as several files ending `-00001-of-00002.gguf`, `-00002-of-00002.gguf`
and so on. Download every part into one folder, and start the launcher whose file name ends in
`-00001-of-...`. Put the file or the parts in a folder of your own, and keep about 25 GB free on
that drive.


Unsloth GGUF files are the ones this engine was built and measured with. Start with a Q4_K file:
the larger quants run, but they leave less RAM for Windows or your desktop.

| family | GGUF arch | file example | size |
| --- | --- | --- | --- |
| Qwen3.6-35B-A3B | `qwen35moe` | UD-Q4_K_M | 21.1 GB |
| Cyber-Tiel Coder 35B-A3B (a Qwen3.6 distill) | `qwen35moe` | MTP-UD-Q4_K_M | 21.0 GB |
| Flint 40B-A2.5B | `flint` | UD-Q4_K_XL | 23.3 GB |
| Inkling-2-Mini | `inkling2` | UD-Q4_K_M | 15.5 GB |
| Qwen4-35B-A3B | `qwen4exp` | see [MODELS.md](docs/MODELS.md) | see [MODELS.md](docs/MODELS.md) |

A finetune or distill of one of these arches has a good chance: it keeps the family's architecture
and the engine runs it through the same path. A file with another architecture is refused, and the
lab does not list it. `clover_moe` files also run, through the Qwen3.6 path; no Clover file was
tested here.

Qwen4-35B-A3B is the fourth family and the primary model. Its MTP block and its picture path are not
implemented yet, and its speed is untuned and PENDING; the facts are in
[docs/MODELS.md](docs/MODELS.md).

Pictures need a paired `mmproj` file for the same model. Without one, the launcher is text only.
Flint has no picture path at all: its architecture has no projector, and a request with a picture
is refused with a 400 that says so. MTP comes from the model file itself, in Qwen3.6 and
Cyber-Tiel, so no separate file is needed. A separate draft head is optional and is used only when
the file has no MTP block.

The full list, the sizes and the status of each file are in [docs/MODELS.md](docs/MODELS.md).

## Start a model

`Enter` on Launchers starts the selected model and takes the page. The load screen names the
model, shows the phase it is in, one animation, and a bar fed by the engine's own percentage.
On a new GGUF the first phase extracts the tokenizer and the chat template; after that the
weights are read, the experts are warmed into RAM, and the server starts. Nothing on the screen
is a guessed number. Load time is PENDING: no measured load time is published, because it depends
on the file, the disk and the RAM.


When the engine answers its health check the Server page opens by itself and the log follows at
five lines a second. `x` asks to cancel a load. `Esc` leaves the screen; the load keeps going.

A running model is unloaded the same way: `x`, then yes. A short unload screen shows the name
and the stop, and the Server page says when the card is free.

### The API on 8080

The server has a chat page of its own. Press **`o`** on the Server page and it opens in your
browser, or type `http://127.0.0.1:8080/` into any browser.

The API is the same port at `http://127.0.0.1:8080/v1`, for any OpenAI or Anthropic program. A
request may name the loaded model, another installed launcher, or anything else, such as `any` or a
harness's own default: the loaded model answers it. The server does not switch models on a request
unless `switch_on_request` is set in the server config, and the lab never sets it. The server writes
one line the first time a name is not installed, so a typo is visible without failing the request.

## Every screen

`Tab` and `Shift+Tab` move between pages, and the tab bar loops. `a`/`d` and the left/right arrows
also move it, and digits `1` to `9` open a page by number in bar order. `?` opens the key list for
the page you are on. `q` quits. `x` stops the running model (it asks). `Enter` opens, applies or runs
the selected thing; `Space` ticks or toggles it; `Esc` or `Backspace` goes back one level; and
`Delete` removes the selected row (it asks).

**Build.** This PC, the build choice, the cost and the commands it writes. `B` builds, `S` starts the
selected model, `o` runs a tuned build for this card, `t` picks the build target, `p` picks GPU
lanes, `i` picks CPU floors, `c` or `C` sets the CUDA architecture, `k` or `K` cycles the toolkit,
`g` cycles the generator, `j` sets jobs, `e` edits extra arguments, `f` sets the build folder, `F`
builds from a source folder, `v` turns pictures on or off (Windows only), `u` updates the engine,
`l` lists engine versions, `m` migrates an old lab, and `r` restarts the model. `Enter` changes the
selected row. The build setup screen adds `n` for a new build and `x` to clean the build folder (it
asks).

**Models.** The catalog: one row per launchable model. `o` opens Setup; there `a` adds a folder,
`t` types a path, `b` browses, `Enter` scans, `s` saves, `x` removes a folder and `r` rescans.
`n` adds a row, `y` copies the selected row and asks for a name, `p` picks one file, `Enter` edits
it, `c` opens the context picker (131072 and up; the shipped value is never lowered), `k` moves to
the next context value, `t` applies a preset, `v` turns pictures on or off, `g` adds the missing
launcher row for every model file in the folder, `l` adds one for the selected model, and `Delete`
removes the row.

To keep two settings for one file, press `y` on its row, type a name, press `Enter`, then edit the
copy. The context floor is still 131072, so the difference is in the tuning fields, not a smaller
context. The editor also shows a prefill batch field; 1024 is the shipped value and the lab writes
it unless you change it.

In the editor, `mmproj` opens the projector picker. It lists the projector files near the model,
nearest first, as `folder/file.gguf`: the model's own folder, then beside it (the Unsloth layout),
then a named projector folder. The row the model uses now is marked with `*`, and the last row
opens the system file dialog for anything else. A projector belongs to the folder the model sits
in: one projector beside several quants serves them all, and a sibling model's folder is never used.
Pictures turn on when a projector is picked, except for a family that reads text only.

The editor keys: `Ctrl+S` saves, `Esc` or `Backspace` saves and goes back, `f` opens the flag pane,
`x` clears the selected flag, `l` and `h` step a value up and down, `v` turns pictures on or off,
`g` writes the standard tuning, `t` opens presets, `c` copies the row, `r` saves and runs it, and
`Delete` removes it.

**Launchers.** The model list, the live run and the engine panel. `Enter` starts the selected
model, `e` edits it, `c` sets the context, `y` copies it, `n` adds a model, `o` refreshes the list,
and `x` stops the run (it asks).

**Server.** The live model page: one state word, the phase, the last request's read and answer
rates, and the engine log tail. `o` opens the chat page in your browser, `h` checks health, `r`
refreshes, `R` restarts, `Enter` opens the run log, `f` follows the log, `l` opens Logs, and `S`
starts the selected model.

**Architecture.** The selected file's own GGUF header, drawn: family, layers, experts, template,
KV, shape and file facts. `h` and `l` move the model list, and `w`/`s` scroll the report.

**Logs.** Every build and run log, with a preview. `Enter` opens the selected log, `f` follows the
end, `v` cycles the level, `/` searches, `n` and `p` move to the next and previous match, `h` and
`l` change file, `r` reloads, `y` copies, `e` exports, and `c` clears every log (it asks).
`Delete` removes one file (it asks).

**Settings.** The engine file, its backups, the lab data folder and the CPU core pin. `u` updates
the engine, `v` lists engine versions, `B` restores a backup, `i` probes the engine file, `f`
builds from a source folder, `r` resets the lab data (it asks), `z` restores defaults, `e` edits
paths, `Space` turns run logs on or off (on is the default; with them off a run keeps no file),
`t` and `+`/`-` set the refresh rate, `y` picks the theme, `p` installs or removes the
`hyperlab` command, `m` picks cores or threads mode, `c` opens the core picker, `Enter` changes the
selected row, and `Ctrl+S` saves.


## Folders and pictures

The lab reads the GGUF headers, so any folder layout works, but it pairs a picture projector by
folder. This layout gives the least guessing and the fastest scan:

```
models\
  Qwen3.6-35B-A3B\
    Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
    Qwen3.6-35B-A3B-UD-Q5_K_M.gguf
    mmproj-F16.gguf
  Cyber-Tiel-Coder-35B-A3B\
    Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_M.gguf
    Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q5_K_XL.gguf
    mmproj-Q8_0.gguf
  Inkling-2-Mini\
    Inkling-2-Mini-UD-Q4_K_M.gguf
    mmproj-BF16.gguf
  Flint-40B\
    flint-UD-Q4_K_XL.gguf
```

On Linux the same layout works with forward slashes, for example `/models/Qwen3.6-35B-A3B/`.

- One model per folder, with its own projector and all of its quants together. A projector in that
  folder serves every quant in it.
- A finetune gets its own folder and, when it ships one, its own projector. A finetune of the same
  base model can borrow the base's projector because the architecture is the same, but the one that
  came with the finetune is the safer pick.
- The Unsloth layout also works: the model in its own folder, `mmproj-*.gguf` beside that folder.
- Anything stranger still resolves: the model's folder first, then the folder above it, then a
  projector subfolder, then a nearby folder under the same parent, with a name match breaking a tie.
  The editor's `mmproj` field shows the result as `folder/file.gguf` and lets you change it.
- Two models with different architectures in one folder is the case to avoid. If one projector is
  there, it is assigned to both, and the text-only family ignores it; if several are there, the name
  decides. Either way, check the editor once.



The CPU pin is a Settings choice. It is not a launcher field.


The picker draws a map of the physical cores, read from the CPU topology. Turn on the ones the
model may use. In cores mode a count takes cores from the highest number down, so the map fills
from the end. The default picks a small set of later cores: it leaves the first two cores to the
system and takes the last cores, at most eight, so an 8-core PC starts with cores 2 to 7. SMT
siblings are never used in cores mode. Threads mode selects logical processors instead, and cannot
be combined with the core list.

`Enter` applies and saves. The pin applies on the next start, never under a running model. The lab
writes the list into the run config, and the engine keeps its threads on those cores.

The picker caps the choice at 80 percent of the physical cores and leaves at least two cores for
the system. That is why a laptop with 8 cores offers 6. In threads mode it leaves at least four
logical processors alone. A desktop can still pick fewer. On Windows the map has one processor
group, which holds 64 logical processors: a PC above that is reported as unavailable, and the
engine runs unpinned. The map also says the pin is unavailable when the CPU topology cannot be
read.

## MTP and draft heads

They are two different things, and the lab keeps them apart:

- **MTP** is a block inside the model file. Qwen3.6 and Cyber-Tiel carry it; the engine uses it to
  guess tokens and checks the guesses in the same pass. The editor's `MTP on` switch and its
  `lookup`, `draft vocab` and `batch MTP` rows belong to it.
- **A draft head** is a separate small model that proposes tokens. It is used only when the model
  file has no MTP block of its own. The editor's `draft file` row picks it; the picker works like
  the projector picker: it lists the draft GGUFs near the model, best first, as `folder/file.gguf`,
  marks the one in use with `*`, and ends with the system file dialog.

| family | MTP block in the file | separate draft head |
| --- | --- | --- |
| Qwen3.6 / Cyber-Tiel | yes | yes, only for a file that has no block |
| Inkling 2 | no | yes, a dflash file, and only with `q4_0` KV |
| Flint | no | no |
| Qwen4 | not yet | not yet |

A draft file is offered only when its name carries a draft marker (`draft`, `mtp`, `dspark`,
`dflash`), it is under 200 MB and under a quarter of the model file, and its family and vocabulary
match. That check is the lab's: the Qwen loader reads only the block shape, so a wrong family would
otherwise attach and produce wrong text. A candidate that fails is still listed, with the reason.

Applying a draft head raises a window of 1 to 8 and a lookup of 0 to 2, because a window of one
never guesses. Inkling 2 refuses a draft head while the KV cache is `q8_0` or `fp16`; set `q4_0`
first. Flint says it has no draft instead of showing a dead row.

## Heat

Watch the CPU and GPU temperatures during a long run. A 35B or 40B model at long context keeps
both busy for minutes at a time.

The reference machine is tuned for steady, quiet runs: the CPU is capped at 65 °C with UXTU and
the GPU runs at 0.775 V and 1680 MHz with stock memory, an undervolt rather than an overclock. The
published speeds in [BENCH.md](docs/BENCH.md) were read on that setup, so a stock or boosted
machine will read differently, usually faster and hotter.

Thermal control is yours. This project sets no fan curve, no power limit and no temperature cap.
Watch power draw and both temperatures during a long run, and stop when the case or the vents get
hot; prolonged heat can damage a device. Nothing here changes the engine: lower the jobs on Build,
give the model fewer cores on Settings, or stop the run and let the machine cool. A laptop
throttles before it fails, so a sudden drop in speed is usually heat, not a regression.

## When the engine refuses a flag

An old launcher can carry a flag that a newer engine no longer takes. The engine refuses it at
start and names it in one line. The server removes exactly that flag from the run config, starts
the engine again, and leaves a note. The lab reads the note, drops the same flag from the
launcher, and saves the change, so the next start does not repeat it. The user sees one line, and
the launcher is already clean. The server never guesses: an error that names no flag stops the
start as before.

## Stopping

- `x` stops the model. It asks first. Stopping takes the server and the engine down together.
- `q` quits the lab. It asks, and it stops the model the lab started.
- Closing the window without `q` can leave a server running on port 8080. Stop it with `x` first.
- The engine is a child of the server. It does not outlive the server.
- Your files stay: the build, the model folders, the tokenizer packs, the logs and the run
  history are all on disk when the window closes.
- The lab keeps its own data in a folder named `hyper-lab` beside the folder that holds the
  program: logs, run configs, tokenizer packs, engine backups and the model catalog. Set
  `LAB_HOME` to move it.

## Where to read next

| page | what it covers |
| --- | --- |
| [docs/INSTALL.md](docs/INSTALL.md) | the click-by-click path on Windows for a PC that never built anything |
| [docs/INSTALL-LINUX.md](docs/INSTALL-LINUX.md) | the same path on Linux: driver, CUDA apt repo, packages, first run |
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | the one-page path: install, build, add a folder, run, stop |
| [docs/BUILD-WAYS.md](docs/BUILD-WAYS.md) | the three build routes, each with a Windows and a Linux page |
| [docs/README.md](docs/README.md) | the index of every document |
| [docs/ENGINE.md](docs/ENGINE.md) | the engine options, memory placement and KV rules |
| [docs/MODELS.md](docs/MODELS.md) | every file, its size and its status |
| [docs/BENCH.md](docs/BENCH.md) | the recorded runs and the test rules |
| [docs/BUILD.md](docs/BUILD.md) | the manual build on Windows and Linux |
| [docs/GPU_LANES.md](docs/GPU_LANES.md) | every graphics card lane, what it runs and the one CUDA toolkit table |
| [docs/MAINTENANCE.md](docs/MAINTENANCE.md) | update, move, run two copies, uninstall and clean up |
| [docs/SUPPORT.md](docs/SUPPORT.md) | where to report a bug, and the diagnostics to include |
| [tests/README.md](tests/README.md) | the test suite: how to run it and what it protects |
| [docs/LAUNCHERS.md](docs/LAUNCHERS.md) | a launcher, a tokenizer pack and a server config |
| [launcher/README.md](launcher/README.md) | the lab window, page by page |
| [LICENSE](LICENSE) | the MIT terms |

## Third parties

HyperStrata was built from PolyStrata (https://github.com/VecSzn/PolyStrata), which was built on Strata (https://github.com/Niko1221/Strata). It carries one engine patch of its own: the
q4_0 KV cache. It exists to maintain that engine, port the four arches to it, and tune the result
for 8 GB of VRAM and 32 GB of RAM. That is why the model list is short. A model is added only when
it runs well on that hardware, and an unmeasured file stays PENDING.

HyperStrata is released under the MIT licence. It builds on llama.cpp and ggml by the ggml
authors (MIT), on the NVIDIA CUDA toolkit, and on Python packages that keep their own licences.

See [LICENSE](LICENSE) for the terms and [NOTICE](NOTICE) for the third-party list.
