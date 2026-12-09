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
| Windows | `hyper-lab\venv` |
| Linux and macOS | `hyper-lab/venv` |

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

The bar carries six tabs. Settings is pinned to the far right. All six are core pages; none is
optional. The Server page hosts the live log surface and Settings keeps the run-logs switch.

| tab | what it does |
| --- | --- |
| Build | the card, the CUDA lane, the installed engine and the build, start and update keys |
| Models | the model list; scan a folder, pick a file, edit it, remove it |
| Launchers | the model list with the live run and the system panel |
| Server | the endpoint, its health, the last run and the live log |
| Architecture | the selected file's own GGUF header, drawn |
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

## Updates and rollback

An update here is a new engine build, kept beside the old ones. Nothing updates itself. There is
no automatic check and no polling: the lab and the engine reach the network only when you press
something, and only for the release check, the download you confirmed, or the pull.

### Three ways to get new code

**A source on this PC.** On Build or Settings press `u`. The prompt takes a path: paste it or type
it. The path may be a source folder, a source `.zip`, or one built engine file. A folder is read
where it is; a `.zip` is inspected before anything is written. The lab shows the version, the file
count and the size it found, then asks one line:

```
update to 0.2.1 from 0.2.0 (newer); build <root> (812 files, 4.1 MB) y/n
```

`y` unpacks the source into the lab's updates folder and makes it the source the Build screen
builds; `n` writes nothing. `B` on the Build screen then builds it, and the present engine is saved
first. A rebuilt version reads `rebuild 0.2.0 from 0.2.0`; an older one reads `install 0.2.0
instead of 0.2.1`, so an old tree is never shown as a new engine.

A file dropped into a terminal arrives as pasted text in that prompt. "Drag and drop" here means
dropping the path into the prompt, not onto a window: the lab is a terminal and has no drop
target.

**The release check.** On Settings, move to `check for update` in the Update group and press
`Enter`. Only then does the lab read the public repository's newest release and compare its
version with the running engine's. It answers one of three things:

| answer | meaning |
| --- | --- |
| `new version 0.2.1, download and update` | a newer release exists; `press download and update to fetch it` |
| `engine 0.2.0 is up to date` | nothing newer was published |
| `update check unavailable: <reason>` | no network, an answer that was not a release, or a bad version |

`download and update` asks before it fetches. It saves the release archive in the lab's updates
folder and does not build, install or replace the running engine. The download message names the
Build tab as the next step.

**This clone.** On Settings, move to `pull and rebuild` in the Update group and press `Enter`.
The lab prints the branch, how many commits behind it is and whether the tree is clean, then runs
`git pull --ff-only`. Pressing the row is the confirmation. It refuses, with one sentence, a path
that is not a clone, a tree with uncommitted changes, a detached head, or a branch with no
upstream. On success it names the commits it pulled and the next step: open the Build tab and
press Enter to build the new engine.

### Three engines kept, and going back

Each build lands in `hyper-lab/engines/<version>-<lane>/`, for example `0.2.0-cu13`, and holds the
binary and the side files a launch reads. `hyper-lab/current.json` names the build the lab
launches. Up to three are kept. A fourth build removes the oldest one that is not current, and
says which.

The Update group lists them, newest first, with version, lane and build date, and marks the
current one. Move to a kept row and press `Enter`: that build becomes current, and the lab says
`restart the server to use it`. The folders do not move.

A folder is listed, replaced or deleted only when it holds the store's own marker,
`.hyper-engine.json`. A directory the lab did not create is never touched: an install that finds a
same-named folder without the marker is refused, and nothing is changed.

### Why an old engine still starts under a new lab

An old engine can meet a newer lab, with flags and presets it was not built for. So the engine
carries its own launcher defaults, compiled in, and prints them on request:

```
hyper --defaults
version=0.2.0        # the engine version this binary was built from
lane=cu13            # the CUDA lane this binary was built for
```

Every row is read from the same parser a run uses, so a printed default cannot drift from the
flag it describes. The lab has a reader for this table; wiring it into the launch path is
PENDING, and until then the lab uses its own table.

### Two CUDA lanes

A build is named for its lane and its version: `hyper-cu12-0.2.0.exe` on a CUDA 12 toolkit and
`hyper-cu13-0.2.0.exe` on a CUDA 13 toolkit.

| lane | machines it serves |
| --- | --- |
| `cu12` | every card up to `sm_90`, on drivers 525 to 579 |
| `cu13` | `sm_75` to `sm_120`, on driver 580 and newer; the lane that carries Blackwell |

The lane is read from the toolkit that compiled the binary; it is never chosen by hand. The plain
`hyper.exe` the lab launches is a copy of the lane that was just built, so both names are the same
file and nothing downstream changes.

### What is not proven yet

- No engine build has been made since `--defaults` and the lane-named binaries landed. That
  output and those file names are PENDING.
- The lab's reader for `--defaults` is tested with a fake only. No launch has read defaults from a
  real binary, and the launch path does not call it yet. PENDING.
- The update services and their screens have unit tests. No recorded lab-suite run and no
  end-to-end update, download, pull or engine switch through a live lab exists. PENDING.
- The release check has no recorded run against the live public repository. PENDING.

### What an update keeps

The editor reads the selected engine's own `--help` and `--defaults`; it never trusts a table of
its own for a flag's name, value or range. That is why an older build still shows its real keys
after a newer lab is installed.

On an update the common values are carried over: context, KV format, quantization, vision, threads,
model path and the rest of the run basics. Special and speed arms are reset to the new binary's
defaults, and a value the new binary no longer names is dropped. Anything a build does not print
does not survive the switch.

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
