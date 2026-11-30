# HyperStrata

HyperStrata is an experimental local-inference engine for one PC, Windows or Linux, with one NVIDIA
card.
It runs one engine, `hyper`, for three model families: Qwen3.6-35B-A3B and its distills, Flint
40B-A2.5B, and Inkling-2-Mini. It holds a 131072-token context on an 8 GB card with 32 GB of
system RAM. A PC with 16 GB of RAM runs it more slowly, and the lab says so before a model
starts. It is not a product. Every build is a candidate, and only the workload you measured
is a fact.

![The lab, first start](docs/img/lab-boot.png)

## What this repo is

Four parts, one tree.

| part | what it is |
| --- | --- |
| engine | `hyper`, C++ and CUDA, in `src/hyper/`. Reads GGUF files and runs prefill, decode, attention, routed experts and the KV cache with its own kernels. |
| server | Python, in `serve/`. Starts the engine, applies the chat template, and serves the OpenAI and Anthropic APIs on `127.0.0.1:8080`. |
| lab | the terminal window, in `launcher/`. `hyper_lab.bat` on Windows and `hyper_lab.sh` on Linux start the same screens: it builds, edits models, starts the server and shows speed and heat. |
| docs | this page and `docs/`. The engine options, the models, the builds and the records. |

One binary, `hyper.exe`, runs all three families. Only CUDA is supported and tested here: there is
no CPU-only engine, and a PC with no NVIDIA card is refused at start. On CUDA the KV cache is q4_0
by default, the lab sets the context to 131072 and the prompt batch to 1024. The cache takes three
formats only: `q4_0`, `q8_0` and `fp16`. `q8_0` and `fp16` are opt-in; `int8` and `int8k` stop at
load with a sentence.
The engine's own default context is 8192, so a hand-written command must pass `--max-context`.

The engine core is experimental. Flags, run-config fields and environment names can change
between builds. A speed belongs to one binary and one arch; a number from another build is a
question, not an answer. Only the three families below are supported. Any other GGUF architecture
is refused by name, before it loads.

## Before you start

Install these once. The last column is the check. The full click-by-click page, with a link for
every installer, is [docs/INSTALL.md](docs/INSTALL.md).

| item | where to get it | how to check it |
| --- | --- | --- |
| Windows 10 or 11, 64-bit | preinstalled | Settings, System, About: "64-bit operating system" |
| NVIDIA driver | [nvidia.com](https://www.nvidia.com/Download/index.aspx) or the card maker | `nvidia-smi` prints the card and a driver version |
| [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) | the installer, then tick "Desktop development with C++" (MSVC v143 and the Windows SDK) | the Start menu lists "x64 Native Tools Command Prompt for VS 2022" |
| [CMake](https://cmake.org/download/) 3.24 or newer | the installer, tick "Add CMake to the system PATH" | `cmake --version` |
| [Python](https://www.python.org/downloads/windows/) 3.11 or newer | the installer, tick "Add python.exe to PATH" | `python --version` |
| [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) | by card, see the table below | `nvcc --version` |
| free disk | 10 GB for the build, plus 25 GB for one model | Explorer, This PC |

Git is not needed. The build fetches one source archive, not a repository.

On Linux the same lab needs the NVIDIA driver, the CUDA toolkit, CMake 3.24 or newer, Ninja,
Python 3.11 or newer and PowerShell 7. `hyper_lab.sh` names PowerShell 7 if it is missing, and the
Build page names any other tool that is still missing.

Before you double-click `hyper_lab.bat`, install the items above and then open the lab. The Build
page reads this PC and names every item that is still missing. You type no build commands.

The build carries code for the card it names, so the CUDA toolkit depends on the card.

| card | arch value | CUDA toolkit |
| --- | --- | --- |
| GTX 10 series (Pascal), P100 | `61`, `60` | 12.x only. CUDA 13 has no code for this card. |
| V100 (Volta) | `70` | 12.x only; experimental |
| GTX 16 or RTX 20 series (Turing), T4 | `75` | 12.x or 13.x |
| A100, A30 | `80` | 12.x or 13.x |
| RTX 30 series (Ampere), A10, A40 | `86` | 12.x or 13.x |
| RTX 40 series (Ada), L4, L40 | `89` | 12.x or 13.x; 12.4 lists compute_89 |
| H100, H200 | `90` | 12.x or 13.x |
| B100, B200, GB200 | `100` | 13.x |
| B300, GB300 | `103` | 13.x |
| RTX 50 series (Blackwell), RTX PRO Blackwell | `120` | 13.0 or newer |
| GB10 (DGX Spark) | `121` | 13.x, and the build runs on that device |

The lab does not offer the two aarch64 Jetson modules (Xavier `72`, Thor `110`). They need a build
on the device and have never been verified, so a card that reports one is refused with a sentence.

Only `86` (RTX 30) is proven on this rig: a build exists, a model ran, and the numbers were
recorded. The twelve-lane table, with the toolkit each lane needs, is
[docs/GPU_LANES.md](docs/GPU_LANES.md); every other lane builds from the same source, but no run
was measured here, so no speed is known for those cards. The `60`, `61` and `70` builds are
experimental: they need a CUDA 12.x toolkit, and the lab adds `-DSTRATA_EXPERIMENTAL_SM60=ON` by
itself when the arch is below 7.5.

On Windows, a card at compute 7.5 or above uses the Visual Studio generator. A card below it
needs the Ninja generator, the CUDA 12.x compiler pinned by path, and the Visual Studio
environment loaded first. Linux always uses Ninja. The lab picks this by itself.

### Start it from any terminal

By default only `hyper_lab.bat` starts the lab. To also get a `hyperlab` command, open Settings
and press `P`. The lab writes a small shim in your own `%LOCALAPPDATA%\HyperStrata\bin`, adds that
one folder to your user PATH, and says so. Open a new terminal, then type `hyperlab` in any folder.

Press `P` again to remove it. The lab deletes the shim, removes the PATH entry and removes the
empty folder, so nothing it added stays on the PC. The folder is never a system folder, and no
admin rights are used.

If you move or rename the tree, press `P` twice after the move, or run this once:

```powershell
powershell -ExecutionPolicy Bypass -File tools\install-hyperlab.ps1
```

`-Uninstall` does the same removal from a terminal.

### Linux: `hyper_lab.sh`

Linux starts the same lab. `hyper_lab.sh` runs `launcher/legacy/hyper_lab.ps1` through PowerShell 7, so
the screens, the keys and the build path are the ones `hyper_lab.bat` opens. PowerShell 7 is the
one extra item on Linux:

```sh
./hyper_lab.sh
```

The lab reads the card, builds the engine, makes `.venv`, scans a model folder and starts a
model. The chat page opens at `http://127.0.0.1:8080`.

## Build the engine

The lab finds the card, the CPU, the toolkit and the generator, then writes the commands.

![The Build tab](docs/img/lab-build.png)

| row | meaning |
| --- | --- |
| arch | the CUDA architecture for this card, as a number or `native`. The lab adds `-real`. |
| toolkit | which installed CUDA builds it. `auto` takes the newest one that lists the arch. |
| generator | `auto` is Visual Studio at 7.5 or above, Ninja below it. `G` forces one. |
| jobs | parallel compiler jobs. 6 is the reference choice. |
| folder | where the build lands. Each generator and toolkit pair keeps its own folder. |
| extra | free CMake arguments. Type `-` to clear them. |

The arch is per card because `hyper.exe` holds machine code only for the values it was built for.
A build for `86` does not run on `120`, and a build with no value at all targets `120` only. If the
binary has no code for the card it finds, the engine stops at start and says so.

These are the exact commands the page writes for a card at 7.5 or above:

```
cmake -S <root> -B <root>\build-hyper -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DGGML_NATIVE=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=<arch>
cmake --build <root>\build-hyper --config Release --target hyper --parallel <jobs>
```

A card below 7.5 gets the Ninja lane instead:

```
call "<vs>\VC\Auxiliary\Build\vcvars64.bat"
cmake -S <root> -B <root>\build-hyper-ninja-12.4 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DGGML_NATIVE=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=61 ^
  -DSTRATA_EXPERIMENTAL_SM60=ON ^
  -DCMAKE_CUDA_COMPILER="<cuda 12.4>\bin\nvcc.exe" ^
  "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler"
cmake --build <root>\build-hyper-ninja-12.4 --target hyper --parallel <jobs>
```

The result is copied to `build\hyper.exe`. The first configure downloads a pinned llama.cpp once,
about 36 MB. Keep about 10 GB of disk free. The compile is the long part: the first build compiles
the whole engine for your card, and later builds reuse what they can.

This is not a generic llama.cpp build. The tree fetches a pinned llama.cpp for its kernels, then
builds its own engine around them: one binary that carries three separate, tuned model units, each
with its own loader, routing, KV rules, drafter policy and tests. The KV cache defaults to q4_0,
which keeps the attention caches small enough for a long context. All of it is sized for one 8 GB
card and 32 GB of RAM, where a 35B or 40B mixture-of-experts model does not fit and its experts
stream from system RAM.

Every build is native to the PC that runs it. The CPU code uses this machine's instruction set,
and the binary holds CUDA code only for the architectures you name. There is no portable build:
the old `STRATA_PORTABLE` switch is forced off, and passing it does nothing.

The Build page also carries four CPU floors: `avx512`, `avx2`, `avx` and `none`. The default is
auto, which is native to this PC. A floor names a different CPU, and the build targets the oldest
ticked floor so one engine runs on all of them. A floor above this PC's own set is refused: a
binary built that way stops with an illegal instruction here. The empty value is native. The full
table is in [docs/BUILD.md](docs/BUILD.md).

The manual path, the Linux commands and the failure cases are in [docs/BUILD.md](docs/BUILD.md).

## When the engine stops at start

A card, a driver or a memory plan the engine cannot serve is refused before a model is touched, with
one sentence:

- **The card is newer than the build.** Its major version is above every machine code version in
  the binary. Running the older code from PTX would take fallback paths the launch was not sized
  for, so the engine stops and names the newest architecture it carries. `STRATA_ALLOW_PTX_JIT=1`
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

A large model can come as several files ending `-00001-of-00002.gguf`, `-00002-of-00002.gguf`
and so on. Download every part into one folder, and start the launcher whose file name ends in
`-00001-of-...`. Put the file or the parts in a folder of your own, and keep about 25 GB free on
that drive.

![The Models tab](docs/img/lab-models.png)

Unsloth GGUF files are the ones this engine was built and measured with. Start with a Q4_K file:
the larger quants run, but they leave less RAM for Windows.

| family | GGUF arch | file example | size |
| --- | --- | --- | --- |
| Qwen3.6-35B-A3B | `qwen35moe` | UD-Q4_K_M | 21.1 GB |
| Cyber-Tiel Coder 35B-A3B (a Qwen3.6 distill) | `qwen35moe` | MTP-UD-Q4_K_M | 21.0 GB |
| Flint 40B-A2.5B | `flint` | UD-Q4_K_XL | 23.3 GB |
| Inkling-2-Mini | `inkling2` | UD-Q4_K_M | 15.5 GB |

A finetune or distill of one of these arches has a good chance: it keeps the family's architecture
and the engine runs it through the same path. A file with another architecture is refused, and the
lab does not list it. `clover_moe` files also run, through the Qwen3.6 path; no Clover file was
tested here.

Pictures need a paired `mmproj` file for the same model. Without one, the launcher is text only.
Flint has no picture path at all: its architecture has no projector, and a request with a picture
is refused with a 400 that says so. MTP comes from the model file itself, in Qwen3.6 and
Cyber-Tiel; there is no separate draft file to download.

The full list, the sizes and the status of each file are in [docs/MODELS.md](docs/MODELS.md).

## Start a model

`Enter` on Launchers starts the selected model and takes the page. The load screen names the
model, shows the phase it is in, one animation, and a bar fed by the engine's own percentage.
On a new GGUF the first phase extracts the tokenizer and the chat template; after that the
weights are read, the experts are warmed into RAM, and the server starts. Nothing on the screen
is a guessed number.

![The load screen](docs/img/lab-load.png)

When the engine answers its health check the Server page opens by itself and the log follows at
five lines a second. `X` asks to cancel a load. `Esc` leaves the screen; the load keeps going.

A running model is unloaded the same way: `X`, then yes. A short unload screen shows the name
and the stop, and the Server page says when the card is free.

### The API on 8080

The server has a chat page of its own. Press **B** on the Server page and it opens in your
browser, or type `http://127.0.0.1:8080/` into any browser.

The API is the same port at `http://127.0.0.1:8080/v1`, for any OpenAI or Anthropic program. A
request may name the loaded model, another installed launcher (the server switches), or anything
else, such as `any` or a harness's own default: the loaded model answers it. The server writes one
line the first time a name is not installed, so a typo is visible without failing the request.

## Every screen

`Tab` and `Shift+Tab` move between pages, and the tab bar loops. `?` opens the key list for the
page you are on. `Q` quits.

**Build.** This PC, the build choice, the cost and the exact commands. `B` builds, `O` runs a
tuned build for this card, `N` starts a new build, `X` deletes the build folder (it asks), `1` to
`6` pick a CUDA preset, `C` `J` `F` `K` `G` `E` set arch, jobs, folder, toolkit, generator and
extra arguments. `V` turns pictures on or off, `M` sets the Pascal code, `U` updates the engine,
`R` restarts the model, `L` lists engine versions.

**Models.** The catalog: one row per launchable model. `O` scans a folder, `P` picks one file, `N`
adds a row, `Enter` edits it, `C` opens the context picker (131072 and up; the shipped value is
never lowered), `T` applies a preset, `V` turns pictures on or off, `K` moves to the next context
value, `L` writes a launcher, `G` writes one launcher per model, `Delete` removes the row.

In the editor, `mmproj` opens the projector picker. It lists the projector files near the model,
nearest first, as `folder/file.gguf`: the model's own folder, then beside it (the Unsloth layout),
then a named projector folder. The row the model uses now is marked with `*`, and the last row
opens the system file dialog for anything else. A projector belongs to the folder the model sits
in: one projector beside several quants serves them all, and a sibling model's folder is never used.
Pictures turn on when a projector is picked, except for a family that reads text only.

**Launchers.** The model list, the live run and the engine panel. `Enter` starts the selected
model, `E` edits it, `C` sets the context, `N` adds a model, `X` stops the run (it asks), `R`
reloads the catalog.

**Server.** The live model page: one state word, the phase, the last request's read and answer
rates, and the engine log tail. `W`/`S` scroll the log, `PageUp`/`PageDown` a page, `Home`/`End`
the ends and `End` follows again; `Enter` opens the whole log, `R` refreshes, `X` stops.

**Heat Map.** Which experts a run used, layer by layer. Each expert bar is coloured by its share,
the page opens on the busiest layer of the model this PC started last, and `F` changes family.
`W` and `S` move by layer, `H` and `L` by expert, `PageUp` and `PageDown` by a layer page,
`Home` and `End` jump, `R` reloads the profile.

![The Heat Map tab](docs/img/lab-heat.png)

**Architecture.** The selected file's own GGUF header, drawn: family, layers, experts, template,
KV, shape and file facts. `W` and `S` choose the model, `Enter` runs it, `E` edits the launcher.

**Logs.** Every build and run log, with a preview. `H` and `L` change file, `R` reloads, `Enter`
follows the end, `C` clears every log (it asks), `Delete` removes one file (it asks).

**Settings.** The engine file, its backups, the lab data folder and the CPU core pin. `L` turns
run logs on or off; off is the default and keeps no file after a run.
`U` updates the engine from a folder, a file or a zip, `F` builds from a source folder, `1` to `5`
restore a saved engine, `C` or `Enter` opens the core picker, `T` sets the refresh rate, `M`
migrates an old lab, `O` opens the data folder, `V` lists engine versions, `R` resets the lab
data (it asks).

![The Settings tab](docs/img/lab-settings.png)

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

![The core map](docs/img/lab-cores.png)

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

- `X` stops the model. It asks first. Stopping takes the server and the engine down together.
- `Q` quits the lab. It asks, and it stops the model the lab started.
- Closing the window without `Q` can leave a server running on port 8080. Stop it with `X` first.
- The engine is a child of the server. It does not outlive the server.
- Your files stay: the build, the model folders, the tokenizer packs, the logs and the run
  history are all on disk when the window closes.
- The lab keeps its own data in a folder named `hyper-lab` beside the folder that holds the
  program: logs, run configs, tokenizer packs, engine backups and the model catalog. Set
  `LAB_HOME` to move it.

## Notices and origin

This fork descends from [Strata](https://github.com/Niko1221/Strata) and
[PolyStrata](https://github.com/VecSzn/PolyStrata). It carries one engine patch of its own: the
q4_0 KV cache. It exists to maintain that engine, port the three arches to it, and tune the result
for 8 GB of VRAM and 32 GB of RAM. That is why the model list is short. A model is added only when
it runs well on that hardware, and an unmeasured file stays PENDING.

HyperStrata is released under the MIT licence. It builds on llama.cpp and ggml by the ggml
authors (MIT), on the NVIDIA CUDA toolkit, and on Python packages that keep their own licences.

See [LICENSE](LICENSE) for the terms and [NOTICE](NOTICE) for the third-party list.

## Where to read next

| page | what it covers |
| --- | --- |
| [docs/INSTALL.md](docs/INSTALL.md) | the click-by-click path for a PC that never built anything |
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | the one-page path: install, build, add a folder, run, stop |
| [docs/README.md](docs/README.md) | the index of every document |
| [docs/ENGINE.md](docs/ENGINE.md) | the engine options, memory placement and KV rules |
| [docs/MODELS.md](docs/MODELS.md) | every file, its size and its status |
| [docs/BENCH.md](docs/BENCH.md) | the recorded runs and the test rules |
| [docs/BUILD.md](docs/BUILD.md) | the manual build on Windows and Linux |
| [docs/GPU_LANES.md](docs/GPU_LANES.md) | every graphics card lane, what it runs and the toolkit it needs |
| [tests/README.md](tests/README.md) | the test suite: how to run it and what it protects |
| [docs/LAUNCHERS.md](docs/LAUNCHERS.md) | a launcher, a tokenizer pack and a server config |
| [launcher/README.md](launcher/README.md) | the lab window, page by page |
| [LICENSE](LICENSE) | the MIT terms |
