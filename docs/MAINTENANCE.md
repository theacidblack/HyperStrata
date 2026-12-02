# Update, move, run two copies, uninstall

This page covers the jobs after the first build. Paths are Windows first, Linux second.

## Update after a new source or binary drop

A source drop is the whole tree, not only the engine: `serve/`, `launcher/`, `src/`, `docs/` and
`requirements.txt`. Two things are separate: the tree and the data folder.

The data folder is `hyper-lab`, beside the folder that holds `hyper_lab.bat` or `hyper_lab.sh`.
It holds the model catalog, settings, presets, run configs, tokenizer packs, logs and engine
backups. It is not inside the tree.

### Replace a source tree

1. Stop the model with `X` and quit the lab with `Q`.
2. Keep the parent folder. Replace the tree inside it, or extract the new tree over the old one.
   Keeping the same parent keeps `hyper-lab` in place, so the catalog, settings, presets and packs
   survive.
3. If `requirements.txt` changed, delete the private Python environment and let the lab rebuild it:
   - Windows: `%LOCALAPPDATA%\HyperStrata\venv`
   - Linux: `${XDG_DATA_HOME:-$HOME/.local/share}/hyperstrata/venv`

   The next start downloads the packages again, about 210 MB, and needs network once.
4. Start the lab. If the model catalog is empty, the tree now sits in a different parent. Copy the
   old `hyper-lab` folder beside the new tree, or set `LAB_HOME` to the old data folder before
   starting.
5. Build the engine again if the engine sources changed.

A new tree in a new folder does not inherit the old `hyper-lab`. The data follows the parent
folder, not the program.

### Install a built engine

Stop the model first. The lab refuses an engine update while the server runs.

- **Build page, `u`.** Accepts an engine file, a source folder, or a `.zip`. A source folder is
  applied as the build source, and `B` then builds it. A zip is unpacked under `hyper-lab/updates/`
  and the engine inside it is installed.
- **Settings, `u`.** Accepts an engine file, or a source folder that already holds a built engine.
  This version does not unpack a `.zip` here: use the Build page for a zip. A zip given to
  Settings is copied as if it were an engine and will not run, so do not do that.
- **Settings, `f`.** Builds from a source folder.

Before the copy, the present engine is saved as `hyper-lab\backup\hyper-<stamp>.exe` on Windows
and `hyper-lab/backup/hyper-<stamp>` on Linux. The copy is hashed, and the new engine is probed with
`--version`.

What survives an engine update: the models, the catalog, the run configs, the settings, the
presets, the tokenizer packs, the logs and the older engine backups. The model files are never
touched.

To go back: Settings `B` restores a saved engine. Settings `v` lists the engine versions. Settings
`i` probes the engine file and shows what it found.

### Check the new engine

1. Settings `v`: the new file is listed with its version, or `no version`.
2. Start a model at a small context first, or use Build `S` for the selected model.
3. The engine start line names the lane. A lane mismatch stops with one sentence, which means the
   binary was built for another card.

If the new engine does not start, restore the previous one with Settings `B` before doing anything
else.

## Move the install to another drive

The two folders that must move together are the tree and `hyper-lab` beside it.

1. Stop the model with `X` and quit with `Q`.
2. Move the folder that holds `hyper_lab.bat` or `hyper_lab.sh`. Move `hyper-lab` with it, into the
   same parent. If you move only the tree, the catalog, settings and packs stay behind and look
   lost.
3. Delete the old private Python environment. It records absolute paths and is not reliable after a
   move.
   - Windows: `%LOCALAPPDATA%\HyperStrata\venv`
   - Linux: `${XDG_DATA_HOME:-$HOME/.local/share}/hyperstrata/venv`
4. Start the lab from the new place. The first start rebuilds the environment, about 210 MB.
5. If you installed the `hyperlab` command, press `P` twice in Settings, or run
   `powershell -ExecutionPolicy Bypass -File tools\install-hyperlab.ps1` on Windows. The shim points
   at the old path until it is rewritten.
6. Model rows keep the model paths. If you moved the model folder too, open Models `o` and scan the
   new folder.

`LAB_HOME` can keep the data folder somewhere else. Set it before the lab starts; then the tree can
move without the data moving.

## Run two copies

Two copies on disk are allowed. Two running labs are not supported.

- Every lab launcher uses port 8080. The lab has no port control, so a second lab cannot start a
  model while the first server runs.
- Both copies share one private Python environment: `%LOCALAPPDATA%\HyperStrata\venv` on Windows,
  `${XDG_DATA_HOME:-$HOME/.local/share}/hyperstrata/venv` on Linux. A package change in one affects
  the other.
- Each parent folder gets its own `hyper-lab`, so two copies in different parents have separate
  catalogs and settings.

To use a second copy, stop the first model and quit the first lab. The no-UI path can start a
server on another port with `--port`, but the lab does not do that for you.

## Uninstall and clean up

Stop the model with `X` and quit with `Q` first. Then remove these, in this order.

### Windows

| what | where | safe to delete? |
| --- | --- | --- |
| the `hyperlab` command | `%LOCALAPPDATA%\HyperStrata\bin\hyperlab.bat` or `hyperlab.cmd`, plus its user PATH entry | yes; Settings `P` twice, or `tools\install-hyperlab.ps1 -Uninstall`, removes it |
| the private Python | `%LOCALAPPDATA%\HyperStrata\venv` | yes, about 210 MB; the next start rebuilds it |
| lab data | `hyper-lab` beside the tree: catalog, settings, presets, run configs, packs, logs, backups, updates | yes, but the catalog and settings are lost |
| build output | `build`, `build-hyper*`, `build-vision` inside the tree | yes; a rebuild recreates them |
| the program | the folder that holds `hyper_lab.bat` | yes |
| your models | the folder you chose | only when you mean to delete the model files |

### Linux

| what | where | safe to delete? |
| --- | --- | --- |
| the `hyperlab` command | `~/.local/bin/hyperlab` | yes; Settings `P` twice removes it |
| the private Python | `${XDG_DATA_HOME:-$HOME/.local/share}/hyperstrata/venv` | yes, about 210 MB; the next start rebuilds it |
| lab data | `hyper-lab` beside the tree | yes, but the catalog and settings are lost |
| build output | `build`, `build-hyper*`, `build-vision` inside the tree | yes; a rebuild recreates them |
| the program | the tree that holds `hyper_lab.sh` | yes |
| your models | the folder you chose | only when you mean to delete the model files |

The in-app `P` key removes the shim only. On Windows the folder and the PATH entry are left as they
were unless the PowerShell script made them; `-Uninstall` removes the script's shim and PATH entry.
No step deletes a model file.

A clean reinstall keeps the model files and only removes the private Python and the build folders.

## Report a bug

GitHub Issues is disabled for this repository. The working channel and the diagnostics to include
are in [SUPPORT.md](SUPPORT.md).
