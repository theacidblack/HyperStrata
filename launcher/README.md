# The lab

The lab is a terminal window. It builds the engine, edits the model list, starts the server and
shows the card's heat. It is written in Python on Textual, in `newlab/`.

`..\hyper_lab.bat` on Windows, `../hyper_lab.sh` on Linux and `../hyper_lab.command` on macOS are
the only entry points. Each one hands over to the matching `newlab.bat`, `newlab.sh` or
`newlab.command` in this folder, so there is one lab and one launcher per OS.

The window uses the terminal's own background. It never fills the screen with a colour, so a
terminal theme or transparency shows through.

Model families, sizes and status: [../docs/MODELS.md](../docs/MODELS.md). Engine options:
[../docs/ENGINE.md](../docs/ENGINE.md). Recorded speeds: [../docs/BENCH.md](../docs/BENCH.md).

## The one command per OS

| OS | command |
| --- | --- |
| Windows | double-click `hyper_lab.bat` |
| Linux | `./hyper_lab.sh` |
| macOS | double-click `hyper_lab.command`, or run it from a terminal |

The `.sh` and `.command` files keep their executable bit (`chmod +x` if a copy lost it). The
double-click form needs it.

## First run and the venv

The lab needs Python 3.11 or newer. It makes its own Python environment on the first run, outside
the repository:

| OS | venv folder |
| --- | --- |
| Windows | `%LOCALAPPDATA%\HyperStrata\venv` |
| Linux and macOS | `$XDG_DATA_HOME/hyperstrata/venv`, or `~/.local/share/hyperstrata/venv` |

That folder holds the server packages from the repository `requirements.txt` and the UI packages
from `newlab/requirements.txt`. The lab starts `serve/server.py` with this same interpreter, so the
server packages must be there. Nothing is added to the Python already on the PC. A marker file in
the venv stops the install from repeating on every start; its version suffix changes when the
package set changes, and then the install runs once.

On Linux, the launcher raises the locked-memory limit before it starts the lab. The engine needs
that limit to hold its experts in RAM; without it the experts stay in the file cache and a run is
slower.

## The data folder

The lab keeps its own data outside the repository, in a folder named `hyper-lab` beside `dev/`.
Set `LAB_HOME` to move it.

```
hyper-lab\
  models.json     the model catalog the lab edits
  build.json      the last build choices
  settings.json   paths, CPU choice, refresh tick and run logs
  engines.json    the installed engine and its backups
  presets.json    your context and tuning presets
  logs\           run logs, only when LAB_HOME moves them here
  run\            the run config written before each start
  packs\          tokenizer packs
  backup\         engine and catalog copies made before a change
```

The engine binary stays in `dev/build/`, which git ignores. The lab writes into `hyper-lab` and
into the build folder. It does not write into the repository's tracked files.

## Tabs

The bar carries seven tabs. Settings is pinned to the far right. All seven are core pages; none is
optional. The Logs tab shows while run logs are on, which is the default, and hides while they are
off.

| tab | what it does |
| --- | --- |
| Build | the card, the CUDA lane, the installed engine and the build, start and update keys |
| Models | the model list; scan a folder, pick a file, edit it, remove it |
| Launchers | the model list with the live run and the system panel |
| Server | the endpoint, its health, the last run and the live log |
| Architecture | the selected file's own GGUF header, drawn |
| Logs | every run and build log, with a search and a preview |
| Settings | paths, engine update and backups, lab keys, CPU choice, run logs |

The top bar shows the product name and one state word for the page. The status row above the keys
names the scroll position when a page is taller than the window; the hint bar under it names that
page's main keys.

## Keys

One key map drives the bar, the hints and the help screen. `?` lists every key.

Global keys:

| key | what it does |
| --- | --- |
| `w` / `s`, up / down | move inside this screen |
| `a` / `d`, left / right | previous and next tab; at the tab row they move the highlight |
| `PgUp` / `PgDn` | move or scroll by one page |
| `Home` / `End` | first and last item, top and bottom |
| `Tab` / `Shift+Tab` | next and previous tab; it loops |
| `1`-`9` | open a tab by number, in bar order |
| `Enter` | open, apply, run or save the selected thing |
| `Esc` | back one level; closes a question or a screen |
| `y` / `s` | answer yes to a question; `n` answers no |
| `Del` | remove the selected row; always asks first |
| `x` | stop the running model; asks first |
| `b` | back to the page that started the task |
| `q` | quit; offers stop-and-quit when a model runs |
| `Ctrl+C` | copy a selection; with none, stop the model or quit |
| `?` | the key list |

`r` and `t` are page keys, not global ones: each page that uses one names it in the footer and in
`?`. Five pages use one of those letters for their own action: Engine `r` restarts the model,
Models `t` opens the presets, Server `r` refreshes, Logs `r` reloads the log file, and Settings
`t` sets the refresh tick.

Engine (Build): `B` build, `S` start, `o` tuned build, `t` target, `c`/`C` CUDA architecture,
`k`/`K` toolkit, `g` generator, `j` jobs, `e` extra arguments, `f` build folder, `F` build from a
source folder, `u` update, `l` versions, `m` migrate, `r` restart.

Models: `Enter` edit, `o` opens Setup (`a`/`t`/`b` choose a folder, `Enter` scans, `s` saves),
`n` new, `y` copy, `p` pick a file, `t` presets, `k` next context, `c` context, `g` all models,
`l` one model, `v` pictures.

Server: `S` start, `k` unload (asks first; `x` also works from any tab), `o` open the endpoint,
`h` health check, `r` refresh, `R` restart, `Enter` open the run log, `f` follow the feed,
`l` open Logs.

Architecture: `h` previous model, `l` next model.

Logs: `Enter` open, `f` follow, `v` level, `/` search, `n` next match, `p` previous match,
`h` previous file, `l` next file, `r` reload, `y` copy, `e` export, `c` clear (asks), `W` wrap.

Settings: `e` edit paths, `Ctrl+S` save, `u` update the engine, `v` versions, `i` probe the
engine, `t` refresh tick, `l` run logs, `p` the `hyperlab` command, `r` reset the lab data (asks),
`m` CPU mode, `c` CPU picker, `B` restore the newest engine, `z` defaults.

## Themes

`y` on Settings opens the theme picker. Four presets share the same colour roles: `sand`
(Space Sand, the default), `acid` (Acid Green), `violet` (Blue Violet) and `orange`. They use the
same colour roles, so a changed theme never changes what a state word means. Colour never
carries meaning alone: a state also has a word such as `READY`, `FAILED` or `NOT MEASURED`.

## Setup scan

On Models, `o` opens Setup: add the folder with `a`/`t`/`b`, `Enter` scans, and `s` saves. The
scan reads GGUF headers only, not the weights. It finds the three supported families by their
header:

| family | header |
| --- | --- |
| Qwen3.6 and its distills | `qwen35moe`, `clover_moe` |
| Flint | `flint` |
| Inkling 2 | `inkling2` |

A file with another architecture is refused and stays out of the catalog. A refused row says why.
Saving adds only the files the engine runs and never replaces a row that is already in the list.

## Build, update and versions

The Engine page reads this PC and shows the card, the lane and the build cost. It names every tool
that is missing. `B` asks, then builds and opens the Build screen with the live log.

The Build screen holds the settings, the exact commands and the live log:

| key | what it does |
| --- | --- |
| `b` | build only what changed |
| `Enter` or `o` | tuned build: native arch with `-real` and a job count from this PC |
| `n` | new build: delete the build folder, then build from the start |
| `x` | clean the build folder, then offer a build |
| `v` | turn the picture encoder on or off (Windows only) |
| `Esc` | close the screen; a running build keeps going |
| up / down, `PgUp` / `PgDn`, `Home` / `End` | move through the build log |

A build asks before it starts or deletes anything. A failure stops at the stage that failed and
leaves one sentence on the page.

Engine update and versions:

- `u` takes an engine file, a source folder or a `.zip`. The present engine is copied to
  `backup\` first.
- `f` applies a source folder; `B` then builds it.
- `l` opens the versions screen. `1`-`9` pick a saved engine, `Enter` restores it, `Delete`
  removes it and `k` sets how many copies to keep. The present engine is saved first.
- An update or a restore is refused while a model runs. Stop it first with `x`.

## The task surface

The old lab had one task screen for every long job. The new lab keeps the same idea in two places:

- A build runs in the Build screen, with its log in view. `Esc` leaves it running and the Engine
  page keeps the result.
- A model start runs through its stages on the Server page: tokenizer pack, then the server and
  the engine. The page names the stage and streams the log.

`b` returns to the page that started the task. `x` stops the running model, after a question.

## Settings that persist

`settings.json` keeps these:

- the six lab paths;
- the CPU mode, cores and threads;
- the visible refresh tick, 1 to 5 seconds;
- whether a log file is kept for each run.

`build.json` keeps the build choices: arch or lane, toolkit, generator, jobs, build folder, the
picture encoder switch and extra arguments. `models.json` keeps the catalog. A save writes a
temporary file, copies the old file to `.bak`, then replaces it, so a crash never leaves half a
file.

## Logs and run configs

With run logs on, each run writes `logs/<model>.log` beside the code, or under `LAB_HOME` when it is
set, and each start writes `hyper-lab/run/<model>.json` before the server starts. The Run config is
the JSON that [../docs/LAUNCHERS.md](../docs/LAUNCHERS.md) describes. A build log lives in the window
and is not kept on disk. Settings, `Space` turns run logs on or off (on is the default); the Logs
tab follows that switch.

The Server page reads a run log as short rows. Each row starts with one word for its kind: `INFO`,
`LOAD`, `READY`, `CHAT` or `ERROR`. A request is one row, with the prompt size, the read rate, the
answer rate and the accepted drafts. A run's percentage steps and the engine's option list fold into
one row each. The full text stays in the Logs tab.

A start and an unload each open their own view, and the Server page also shows a moving strip: the
stage, the engine's own percentage when it prints one, and how long the step has run. A first load
names its steps: the tokenizer pack, the chat template, the server and the engine. The unload view
says `UNLOADED` once the port is free, then closes by itself.

## What the lab will not do

- Start a build, a model or an engine update without a question first.
- Write into the repository's tracked files. It writes only to `hyper-lab` and to the build
  folder, which git ignores.
- Delete a model file. Removing a row removes the entry, not the GGUF file.
- Stop a process it did not start. A busy port is reported, with the process named, and the lab
  asks before it does anything.
- Promise a speed. A number is shown from the engine's own log, or it stays `PENDING`.

## Troubleshooting

| symptom | cause | action |
| --- | --- | --- |
| `Python 3.11 or newer is required` | no Python, or an older one, on `PATH` | install Python 3.11 or newer; on Windows tick "Add python.exe to PATH" |
| `python3 -m venv failed` | the venv module is missing | Debian/Ubuntu: `sudo apt install python3-venv`; Fedora: `sudo dnf install python3` |
| the venv install fails | no network, or pip is blocked | check the network, then run the printed `pip install -r` command in that venv |
| `CMake 3.24 or newer` is reported | CMake is missing or too old | install CMake 3.24 or newer and reopen the terminal |
| no CUDA toolkit, or `nvcc` not found | the toolkit is missing or not on `PATH` | install the toolkit for the card, then reopen the terminal |
| `port 8080 is in use` | another server holds the port | stop it; the port can stay held for about 60 seconds |
| `could not write` or a save fails | the data folder is read-only | move it with `LAB_HOME`, or fix the folder's permissions |
