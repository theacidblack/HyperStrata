# hyper_lab

`..\hyper_lab.bat` is the only entry point. This folder holds the launcher and its data.

## Files

| file | what it is |
| --- | --- |
| `hyper_lab.ps1` | entry: paths, console setup, test switches, start |
| `lab\theme.ps1` | palette, color helpers, text fit |
| `lab\state.ps1` | shared state, toasts, number format, bars, sparkline |
| `lab\frame.ps1` | terminal size, frame assembly, header, diff paint |
| `lab\data.ps1` | catalog, hardware, build settings, server, discovery, heat |
| `lab\live.ps1` | one `/metrics` poll per second |
| `lab\tasks.ps1` | build and model start with streamed output |
| `lab\boot.ps1` | boot show, any key skips |
| `lab\input.ps1` | keys, confirm and input overlays, dispatch |
| `lab\main.ps1` | startup state and the event loop |
| `lab\screens\` | one file per screen: dashboard, models, editor, build, experts, logs, logview, update, picker, task, setup |
| `models.json` | the supported models and their settings. It seeds the lab's copy, which the lab edits afterwards. |

Everything the lab writes at run time lives outside the source tree:

```
<parent of the source>\hyper-lab\
  logs\      engine and server logs, one per model
  run\       the run config written before a start
  packs\     tokenizer packs and expert profiles
  backup\    hyper-<timestamp>.exe rollback copies
  build.json the build choice (arch, jobs, folder, pictures)
```

Set `LAB_HOME` to move that folder. The build itself stays in the source tree's `build\`
folder, which git ignores.

`models.json` is the list. Each entry carries the GGUF path, the mmproj path, context, KV,
sampling, MTP and the engine flags. A model with no GGUF path shows `no file`.

## Screens

The lab is one framed window with a tab bar. It opens with a short boot show. A key during the show skips it. At the end it waits on `PRESS ANY KEY TO START`.
`Tab` and `Shift+Tab`, `A` and `D`, `[` and `]`, or `F1`..`F6` switch tabs. The left and right
arrows also switch tabs, except on Experts where they move the expert cursor.

| tab | what it does |
| --- | --- |
| Dashboard | engine, pictures and server state; live rates; the model list |
| Models | the catalog; `Enter` opens the editor; `O` scans a model folder |
| Build | hardware, the resolved generator, the installed engine, CUDA presets, settings; `B` builds |
| Experts | the expert heat map and the live rate |
| Logs | one log per model plus every build log, with a scrolling viewer |
| Update | rebuild from an `engine-*` source, or roll back a saved binary |

Common keys:

| key | action |
| --- | --- |
| `W` / `S` | previous / next item (arrows work too) |
| `A` / `D` | previous / next tab |
| `Enter` | confirm, open, run |
| `Esc` | back one level, or Dashboard from a tab |
| `F1`..`F6` | jump to a tab |
| `Q` | quit; asks first if a server is running |

Tab switching puts the focus on the tab bar: `A`/`D`, left/right, `Tab` and `F1`..`F6` only move between
tabs there. `S` or Down enters the content. In the content, `W` or Up at the first item returns to the
tab bar. This keeps a tab move from also moving a list.

Destructive acts ask `y/n`: remove a model, stop the server, delete a build folder, roll back
an engine, or quit with a server running.

Dashboard: `X` stops the server, `N` adds a model, `R` refreshes. Digits `1`..`9` start a model
directly.

Models: `N` new, `Delete` removes, `P` picks a GGUF. Editor: `Enter` edits a field, `P` picks a file,
`V` toggles pictures, `R` runs, `C` copies, `Delete` removes.

Build: the page reads this PC's GPU, compute capability, cores and RAM, and shows a tuned build:
the card's exact architecture with `-real`, and one job per core less one. `O` builds that after a
`y/n` question. `B` builds incrementally, `N` deletes the build folder and builds a new engine, `X`
cleans the build folder, `1`..`6` sets a CUDA preset, `C` / `J` / `F` edits arch, jobs and folder,
`V` toggles the picture encoder. `W` / `S` scroll the page. The page shows each build folder's own
CMake generator, so a Visual Studio engine and a Ninja picture encoder no longer collide.

Update: `Enter` builds the selected source; the current binary is saved to `backup\` first.
`1`..`9` restores a backup after a `y/n` question. `M` migrates settings from an old lab.

## First start

The first start opens a setup screen. It lists only its own `models` folder, Downloads, Desktop and Documents; it never looks in a parent folder.
`B` opens a folder picker, `M` types any folder. `Enter` scans the selected folder for `.gguf` files, up to three levels deep.

The scan pairs each model with its `mmproj` file, in the same folder or in a folder beside it. It then
fills the seven covered launchers by family and quant: Qwen Q4/Q5/Q6, Tiel Q4/Q5, Flint Q4 and Inkling
Q4. A folder with several quants of one model fills several launchers.

`W` / `S` select a launcher, and the line below explains what it is. `P` picks another file, `M` types a
path, `E` opens the full editor, `F` goes back to the folder list. `Enter` saves all of them. `Esc`
skips, and the presets stay. On the Models tab, `O` opens the same folder scan later.

## Migrate from an old lab

On the Update tab, `M` asks for an old engine or lab folder. It looks for `hyper-lab\models.json`, an old
data folder, or `launcher\models.json` beside that path.

It matches old models to this catalog by id, name, title, then GGUF file name. For each match it applies
the old preferences: GGUF and mmproj paths, context, threads, batch, window, tail skip, expert swaps,
sampling, extra flags, RAM experts, VRAM reserve, port, family and arch. KV is always forced to `q4_0`.

Missing tokenizer packs and expert profiles are copied from the old lab. The current catalog is backed
up to `hyper-lab\backup\models-<stamp>.json` first. The Update tab shows what was imported and which old
models are not in this lab.

## Task screen

Builds and model starts run on a task screen. It shows the title, elapsed time, the current stage,
a sliding bar and the last lines of output.

| key | action |
| --- | --- |
| `W` / `S` | scroll the log by one line |
| `PageUp` / `PageDown` | scroll by one page |
| `Home` / `End` | first line / follow the tail |
| `Esc` | cancel after a `y/n` question (work done so far is kept) |
| `Enter` | return when the task is done |

The log follows new lines until you scroll away. `End` resumes follow. Every build also writes
`hyper-lab\logs\build-<stamp>.log`, so the full output stays readable from the Logs tab after the
task closes.

## Resource use

The lab is a terminal program. It does not use CUDA, NVML or VRAM. Live numbers come from the
server's `/metrics` over HTTP, at most once a second. Idle repaint is 12 frames per second and
only changed rows are written. The frame rate stops at 24.

## Build

The lab builds with:

```
cmake -S <root> -B <root>\build-hyper -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DGGML_NATIVE=ON ^
  -DSTRATA_PORTABLE=OFF -DCMAKE_CUDA_ARCHITECTURES=<arch>
cmake --build <root>\build-hyper --config Release --target hyper --parallel <jobs>
```

and then copies the result to `build\hyper.exe`. There is no portable build and no second build
script.

Non-interactive checks:

```
powershell -File launcher\hyper_lab.ps1 -SelfTest
powershell -File launcher\hyper_lab.ps1 -HomeTest
set LAB_MODEL=<a .gguf>
powershell -File launcher\hyper_lab.ps1 -ConfigTest
```

## Style rules

- The files are pure ASCII and CRLF. PowerShell 5.1 reads them as ANSI without a BOM.
- Box characters, blocks and sparklines are built from code points at run time.
- No absolute paths in code. Paths come from `$PSScriptRoot` and `LAB_HOME`.
