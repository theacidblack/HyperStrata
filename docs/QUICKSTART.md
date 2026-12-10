# Quick start

One page, from a bare PC to a stopped model. The click-by-click Windows version is
[INSTALL.md](INSTALL.md); the Linux version is [INSTALL-LINUX.md](INSTALL-LINUX.md). The full
detail is in [../README.md](../README.md).

**Get and update.** A prebuilt bundle needs only the NVIDIA driver and Python 3.11 or newer: unzip
it, open `hyper_lab.bat`, add a model folder, press `S`. A source build runs
`tools\install-prereqs.ps1` first, then `B` in the lab. Update from Settings > Update (source and
rebuild, or source and ready engine). The canonical path, with every edge case, is
[INSTALL.md#get-and-update-hyperstrata](INSTALL.md#get-and-update-hyperstrata).

![The lab, first start](img/lab-boot.png)

## 1. Install these once

| item | Windows | Linux |
| --- | --- | --- |
| NVIDIA driver | [nvidia.com](https://www.nvidia.com/Download/index.aspx); check with `nvidia-smi` | the distribution driver package |
| C++ tools | [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/), tick "Desktop development with C++" | `sudo apt install build-essential` |
| [CMake](https://cmake.org/download/) 3.24 or newer | tick "Add CMake to the system PATH" | `sudo apt install cmake` |
| [Python](https://www.python.org/downloads/) 3.11 or newer | tick "Add python.exe to PATH" | `sudo apt install python3 python3-venv` |
| [git](https://git-scm.com/downloads) | needed once, to clone branch `dev` | needed once, to clone branch `dev` |
| Ninja | only for cards below compute 7.5 | `sudo apt install ninja-build` |
| [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads), source build only | version by card, the one table is [GPU_LANES.md](GPU_LANES.md) | the NVIDIA apt repo, see [INSTALL-LINUX.md](INSTALL-LINUX.md) |

A prebuilt bundle skips everything except the NVIDIA driver and Python. A source build needs the
whole table.

Keep about 10 GB of disk free for the build, and 25 GB more for a model. The CUDA toolkit depends on
the card. RTX 30 is `86`, RTX 40 is `89`, RTX 50 is `120` with CUDA 13.0 or newer. RTX 20 is `75`.
GTX 10 is `61` and needs CUDA 12.x only, because CUDA 13 has no code for it. Lanes `100` and up
need CUDA 13.0 or newer.

The tree that holds the lab is the development branch, `dev`. The public repository's default branch
is `main`, and its Download ZIP gives an older program with no lab. Bundles are not signed yet, so
until `dev` is published the source tree on `dev` is the only public download. A shallow clone is
enough, and a published bundle needs no clone at all.

Close and reopen the terminal after installing, so `PATH` is current. Then open the lab.

## 2. Build

From the `dev` tree, double-click `hyper_lab.bat`. On Linux run `chmod +x hyper_lab.sh` once if the
executable bit was lost, then `./hyper_lab.sh`. The first run creates a private Python environment
before the window appears: about 210 MB, in `hyper-lab\venv` on Windows and `hyper-lab/venv` on Linux.
It needs network once and usually
takes a few minutes; the console prints nothing while it works.

The lab opens on a short first-start checklist with its own keys: press `B` to build, `e` for the
Build page, `s` for Setup, or `esc` to close. `Enter` only closes the card. On the Build page, `B`
builds and `S` starts the selected model. The first build downloads about 36 MB of llama.cpp once,
then compiles for this card only. When it finishes, the lab opens the model folder step. Settings
`P` optionally adds a `hyperlab` command; the lab does not edit PATH.

On Linux the CUDA toolkit comes from the NVIDIA apt repo, and `python3-venv` is required. The exact
steps are in [INSTALL-LINUX.md](INSTALL-LINUX.md).

## 3. Get a model file

You bring your own GGUF file. A model is one file, 15 to 25 GB. The tested files are published by
**Unsloth** on [huggingface.co/unsloth](https://huggingface.co/unsloth). Search the family, open
the `unsloth` result, open **Files**, and download one file:

| family | search | file |
| --- | --- | --- |
| Qwen3.6-35B-A3B | [search](https://huggingface.co/models?search=qwen3.6-35b-a3b%20GGUF) | `...UD-Q4_K_M.gguf` |
| Cyber-Tiel Coder | [search](https://huggingface.co/models?search=Cyber-Tiel%20GGUF) | `...MTP-UD-Q4_K_M.gguf` |
| Flint 40B-A2.5B | [search](https://huggingface.co/models?search=Flint-40B%20GGUF) | `...UD-Q4_K_XL.gguf` |
| Inkling-2-Mini | [search](https://huggingface.co/models?search=Inkling-2-Mini%20GGUF) | `...UD-Q4_K_M.gguf` |
| Qwen4-35B-A3B | see [MODELS.md](MODELS.md) | see [MODELS.md](MODELS.md) |

A split model comes as several files named `...-00001-of-00002.gguf`, `...-00002-of-00002.gguf`
and so on. Download every part into one folder, and point the lab at the first one. Put the file
or the parts in a folder of its own.

## 4. Add the folder

1. `Tab` to Models.
2. Press `o` to open Setup.
3. Press `a` to add a folder, `t` to type a path, or `b` to browse.
4. `Enter` scans it. Files the engine cannot run are counted as skipped.
5. `s` saves. Press `o` again to add a second folder.

## 5. Run

`Tab` to Launchers, pick the model, press `Enter`. The first start writes the tokenizer pack and
takes a little longer. The Server page then shows the load. The shipped context setting is 131072
tokens; the longest session measured here reached 71,274 tokens, and a full 128K run is unproven.

## 6. Talk to it

Press `o` on the Server page. The chat page opens in your browser. Or type
`http://127.0.0.1:8080/` yourself.

Any OpenAI or Anthropic client uses the same server at `http://127.0.0.1:8080/v1`.

## 7. Stop

- `x` stops the model. It asks first.
- `q` quits the lab. It asks, and it stops the model the lab started.
- Closing the window without `q` can leave a server on port 8080. Stop it with `x` first.

The build, the model folders, the logs and the settings stay on disk. The lab data folder is
`hyper-lab`, beside the folder that holds the lab; `LAB_HOME` moves it.

## If something is wrong

- The Build page names the missing tool in a sentence: install it, close the window, open it
  again, then press `B` again.
- The engine stops with "no code for" this card: the build arch does not match the card. Rebuild
  on Build with the card's value.
- A model row says `missing`: the file moved. Models, `o` opens Setup; add the new folder and
  scan it again.
- An old launcher carries a flag the engine no longer takes: the server removes it, retries, and
  the lab drops it from the launcher. You see one line and the launcher is saved clean.

Next: [INSTALL.md](INSTALL.md) for every Windows click, [INSTALL-LINUX.md](INSTALL-LINUX.md) for
Linux, [../README.md](../README.md) for every screen, [MODELS.md](MODELS.md) for the files,
[BUILD.md](BUILD.md) for a manual build, and [MAINTENANCE.md](MAINTENANCE.md) for update, move and
uninstall.
