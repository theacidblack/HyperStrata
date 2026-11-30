# hyper_lab

`..\hyper_lab.bat` is the only entry point. This folder holds the launcher and its data.

The window paints text on the terminal's own background. It never fills the
screen with a colour, so a theme, a picture or transparency in your terminal
shows through.

Model families, sizes and status: [../docs/MODELS.md](../docs/MODELS.md). Engine
options: [../docs/ENGINE.md](../docs/ENGINE.md). Recorded speeds:
[../docs/BENCH.md](../docs/BENCH.md).

## Files

| file | what it is |
| --- | --- |
| `hyper_lab.ps1` | entry: paths, console setup, test switches, start |
| `lab\theme.ps1` | palette, colour helpers, text fit, heat ramp |
| `lab\state.ps1` | shared state, toasts, bars, sparkline |
| `lab\frame.ps1` | size, header, tab bar, run bar, diff paint |
| `lab\data.ps1` | catalog, hardware, build settings, server, discovery |
| `lab\live.ps1` | one `/metrics` poll per second |
| `lab\tasks.ps1` | build and model start with streamed output |
| `lab\boot.ps1` | boot show, any key skips |
| `lab\input.ps1` | keys, confirm and input overlays, dispatch |
| `lab\main.ps1` | startup state and the event loop |
| `lab\screens\` | one file per page |

Run-time data lives outside the source tree:

```
<parent of the source>\hyper-lab\
  logs\      engine and server logs, one per model
  run\       the run config written before a start
  packs\     tokenizer packs and expert profiles
  backup\    hyper-<timestamp>.exe and models-<timestamp>.json
  build.json the build choice (arch, jobs, folder, pictures)
```

Set `LAB_HOME` to move that folder. The engine build stays in the source tree's
`build\` folder, which git ignores.

## Before the first build

Install these once, then close and reopen the window:

- NVIDIA driver and the NVIDIA CUDA Toolkit 13.x. A card below compute 7.5
  (Pascal, GTX 10 series) also needs CUDA 12.4: CUDA 13 cannot compile sm_60 or
  sm_61. The lab picks the toolkit by itself.
- CMake 3.24 or newer, with "Add CMake to the system PATH".
- Visual Studio 2022 Build Tools with the "Desktop development with C++" workload.
- Ninja, only for a card below compute 7.5: the 12.x build uses the Ninja
  generator, and the lab calls vcvars64.bat first.
- Python 3.11 or newer, with "Add python.exe to PATH".

The engine page names any that are still missing. You type no build commands.

## First start, in order

1. `hyper_lab.bat` opens a short boot show. A key skips it.
2. The welcome page says what happens next: build the engine, point at the
   model folder, start a model.
3. The private Python step appears only when a package is missing. The lab checks
   the Python on this PC first, once, in a fraction of a second. If `jinja2`,
   `regex` and `Pillow` are all there, it uses that Python and asks nothing.
   Otherwise `Enter` puts the missing packages in a folder inside the lab data,
   next to the system one, so nothing is added to your own Python; the install
   runs here, with no console window. `Esc` uses your own Python instead. That
   folder also carries `cmake` and `ninja` from `requirements.txt`, so the build
   works when those are not installed separately.
4. The engine page shows this PC's card, CUDA arch, toolkit, generator, job
   count and picture encoder. `C`, `J`, `K`, `G` and `V` change them. `Enter`
   builds. The first build fetches about 36 MB of llama.cpp once, then compiles
   CUDA for this card only.
5. When the build succeeds, the model folder step opens by itself. `I` inserts a
   folder, `M` types a path, and `C` creates one. `Enter` scans up to three levels.
6. The scan adds a launcher for each file whose architecture this engine runs.
   Any other `.gguf` file is counted as skipped and is never listed.
7. `Enter` saves. The launcher is selected on the Launchers page; `Enter` starts it.
   The starting screen appears at once and says what it is checking, so a slow
   disk never leaves the launcher list looking frozen.

`Esc` skips the steps. They can be redone later: the engine on Build, the
folders on Models (`O`), the engine binary in Settings.

## Pages

The tab bar carries eight pages, and Settings is pinned to the far right.

| page | what it does |
| --- | --- |
| Build | hardware, the build for this PC, CUDA presets, `B` builds |
| Models | the catalog; pick a file, edit it, remove it |
| Launchers | the model list, the live run, the system panel |
| Server | the run in progress, its rates and its engine log |
| Heat Map | which experts the model used, with a cursor and a detail line |
| Architecture | the selected file's own header, drawn |
| Logs | every run and build log, with a preview |
| Settings | engine file update or source build, backups, CPU cores, lab data |

Under the tabs, one run bar always states whether a model runs and which one,
with its port, rate and context use. A running model is also marked `*` in the
launcher lists and `running` in its row.

On Launchers, `PROFILE` reads the selected model's expert profile: its path,
whether the file exists, its size, its age, and whether the last run's engine
log says it was used. A missing file is normal; the engine writes it after the
first run. The lab never writes or deletes it.

## Keys

One rule on every page:

- `W` / `S` or Up / Down move in the page.
- `Tab` / `Shift+Tab` change page; it loops.
- `?` lists every key.
- `Enter` opens, runs or applies; `Esc` goes back one level.
- `Q` quits; it asks first when a server runs.

Page keys are letters, listed on the last line of the page. `X` stops the
server from every page except Build, where `X` cleans the build folder. On
Server, `B` opens the server's own chat page in the browser; the page is also
at `http://127.0.0.1:8080/`.

A model row shows `missing` when its file has moved or been deleted, and the
detail line under the list prints the path. A file larger than RAM still starts;
experts stream from system RAM, so the answer is slower rather than blocked.

Launchers: `Enter` runs, `C` sets the context, `E` edits, `N` adds a model,
`Y` copies the selected launcher under a new name (the way to keep one file
at two contexts, or a text and a pictures launcher), `X` stops. Models:
`Enter` edits, `C` sets the context, `N` new, `O` scans a
folder, `P` picks a file, `Y` copies, `T` applies a preset, `K` lowers the context,
`V` turns pictures on or off for the selected launcher, `Delete` removes.
One launcher covers one model. The editor's first field is `name`: rename the
launcher there so two launchers of one file are easy to tell apart. The editor:
`-` / `+` step a value, `Enter` edits it, `Ctrl+S` saves, `Esc` saves and goes
back, `G` resets the launcher to its standard preset, `P` picks a file,
`T` presets, `V` pictures, `R` runs, `C` copies, `Delete` removes. A new
launcher leaves the VRAM reserve and the phase swap blank, so the engine sizes
them from the card. In the preset picker (`T`), `E` edits the selected
preset and `Ctrl+S` saves it, `N` saves the launcher's current tuning as a named
preset for its family. Both are stored beside the catalog; the shipped preset
file is not touched. Every change is written at once and the header shows the
save time. The hint line shows only the main keys; `?` lists every key. A field that only one family has is drawn only for that
family: `preserve thinking` (keep an earlier turn's thinking in the prompt) is
a Qwen3.6 launcher row and appears on no Flint or Inkling 2 launcher.

Build: `B` incremental, `O` tuned, `N` new engine, `X` clean, `V` pictures,
`1`..`6` a CUDA preset, `C` / `J` / `F` arch, jobs and folder, `K` toolkit,
`G` generator, `E` extra CMake args (type `-` to clear). `M` sets the
Pascal/Volta code, and shows only when it matters. `Enter` goes on to Launchers
when the engine exists.

The toolkit line defaults to `auto`: the newest installed toolkit that can build
the arch. `K` cycles only the toolkits that can build it. The generator defaults
to `auto`: Visual Studio on a card at compute 7.5 or above, Ninja with an
explicit nvcc on a card below it. `G` forces one, and the page says why a forced
choice cannot build.

Each generator and toolkit pair uses its own folder: a CMake folder keeps the
generator it was configured with.

| lane | folder |
| --- | --- |
| Visual Studio, CUDA 13.x | `build-hyper` |
| Ninja, CUDA 12.4 | `build-hyper-ninja-12.4` |
| Ninja, another 12.x | `build-hyper-ninja-<version>` |
| Ninja, no version resolved | `build-hyper-ninja` |

The folder follows the lane. `F` names one by hand, and that name then wins for
every lane.

Heat Map: `W` / `S` layer, `H` / `L` expert, `PageUp` / `PageDown` a layer page,
`Home` / `End` the first or last expert, `F` family, `R` reload.

## Context presets

`C` on Launchers or Models opens four choices: 128K, 160K, 192K, 256K.
Numbers `1`..`4` pick one at once. The change is saved immediately and applies
on the next start, never under a running model. 128K is the standard.

## Settings

- `U` installs a newer `hyper.exe`. The current engine is copied to `backup\`
  first. Models, presets, tokenizer packs, expert profiles, logs and
  `build.json` are not touched.
- `F` builds an engine from a source folder, after saving the current binary.
- `1`..`5` restore a saved engine, after saving the current binary.
- `C` or `Enter` opens the CPU core map. The map is read from the CPU topology;
  the default leaves the first two cores to the system and takes the last cores
  (at most eight), the picker caps the choice at 80 percent of the physical
  cores, and threads mode leaves at least four logical processors. On Windows a
  machine above 64 logical processors is reported unavailable. The picked cores
  are the list the engine gets; the pin is Settings-only and is not a per-model
  field.
- `M` migrates settings from an old lab; `O` opens the lab data folder.
- `L` turns run logs on or off. Off is the default: a run shows a live log on
  Server and leaves no file behind. On keeps every run under `logs\`, which is
  also what makes the Logs page usable. Turn it on before a run you want to read
  back or measure.

## Editor pickers and the lane note

`mmproj` and `draft file` open pickers of the same shape. Each lists the files
near the model, nearest or best first, as `folder/file.gguf`; the row in use is
marked `*`, and the last row opens the system file dialog. A draft file must
also carry a draft marker, stay under 200 MB and under a quarter of the model,
and match the family and vocabulary; a refused candidate stays in the list with
its reason. A projector pairs by folder and a sibling model's folder is never
used.

The card's lane is a line in the editor and the preset editor, and the same
sentence goes into the run log and so the Server page when a model starts. It is
not a passing toast. It names the lane, its limit and the KV advice for the
chosen format and context; lane 60 warns at 131072 for `q8_0` and `fp16`, lane
61 prefers `q8_0`, and the advice is marked not measured.

## Task screen

Builds, tokenizer packs and model starts run on one task screen with a live log.

| key | action |
| --- | --- |
| `W` / `S` | scroll one line |
| `PageUp` / `PageDown` | scroll one page |
| `Home` / `End` | first line / follow the tail |
| `Esc` | leave it running |
| `X` | cancel after a `y/n` question |
| `Enter` | when done: open the run, or go to Launchers after a build |

A build that succeeds lands on Launchers, ready to start. A model that starts
lands on Server with the live log. `B` returns to the task from any page.

## Resource use

The lab is a terminal program. It does not use CUDA, NVML or VRAM. Live numbers
come from `/metrics` over HTTP at most once a second. Idle repaint is once a
second and only changed rows are written. A key repaints at once. A resize is
detected in the event loop, not at the next idle tick.

## Build

A card at compute 7.5 or above (RTX 20, 30, 40, 50) uses the Visual Studio
generator and the installed CUDA 13.x:

```
cmake -S <root> -B <root>\build-hyper -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DGGML_NATIVE=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=<arch>
cmake --build <root>\build-hyper --config Release --target hyper --parallel <jobs>
```

A card below compute 7.5 (Pascal, GTX 10 series) needs CUDA 12.x and the Ninja
generator. The compiler is pinned by path, the Visual Studio environment is set
in the same shell, and the arch is the bare number: that is the form the CUDA
12.4 build was proven with. The folder is separate from the Visual Studio build.

```
call "<vs>\VC\Auxiliary\Build\vcvars64.bat"
if %ERRORLEVEL% NEQ 0 (
echo [ERROR] vcvars64.bat failed. Install the Visual Studio 2022 C++ tools, then build again.
exit /b 1
)
where ninja >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
echo [ERROR] ninja.exe was not found. Install Ninja (choco install ninja), then build again.
exit /b 1
)
cmake -S <root> -B <root>\build-hyper-ninja-12.4 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DGGML_NATIVE=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=61 ^
  -DSTRATA_EXPERIMENTAL_SM60=ON ^
  -DCMAKE_CUDA_COMPILER="<cuda 12.4>\bin\nvcc.exe" ^
  "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler"
cmake --build <root>\build-hyper-ninja-12.4 --target hyper --parallel <jobs>
```

The result is copied to `build\hyper.exe`.

Non-interactive checks:

```
powershell -File launcher\legacy\hyper_lab.ps1 -SelfTest
powershell -File launcher\legacy\hyper_lab.ps1 -VisionTest
powershell -File launcher\legacy\hyper_lab.ps1 -DraftTest
powershell -File launcher\legacy\hyper_lab.ps1 -FrameTest
powershell -File launcher\legacy\hyper_lab.ps1 -HomeTest
powershell -File launcher\legacy\hyper_lab.ps1 -HomeTest -View "Heat Map" -Width 140 -Height 45
powershell -File launcher\legacy\hyper_lab.ps1 -HomeTest -View "editor" -Width 140 -Height 45
powershell -File launcher\legacy\hyper_lab.ps1 -HomeTest -View "mmproj" -Width 140 -Height 45
```

`-VisionTest` runs 100 cases of the pictures flow on a temp tree: which projector
pairs with a model, what the file can do, and whether pictures may be turned on.
It covers the folder's own projector, several quants in one folder, the Unsloth
layout beside the folder, a sibling model's projector (never adopted), an
ambiguous folder, and a stored projector that is kept. No model is loaded.

`-DraftTest` runs 10 layouts × 3 families of the draft-file flow: pairing by
folder, the name marker, the 200 MB and quarter-of-the-model gate, a full-size
quant rejected as a drafter, a wrong-family drafter listed but refused, the
family that takes no drafter at all, and the apply path (window raised, q4_0 for
Inkling). No model is loaded.

`-FrameTest` renders every page, the onboarding steps and the context picker at
54x14, 80x24, 100x30, 118x32, 140x45, 200x50 and 40x10, and fails if any row is
not exactly the window width.

## Style rules

- The files are pure ASCII and CRLF. PowerShell 5.1 reads them as ANSI without a BOM.
- Box characters, blocks, dots and sparklines are built from code points at run time.
- No absolute paths in code. Paths come from `$PSScriptRoot` and `LAB_HOME`.
- No page fills the background. Only a selected row and the active tab carry a fill.
