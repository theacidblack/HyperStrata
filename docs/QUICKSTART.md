# Quick start

One page, from a bare PC to a stopped model. The full detail is in [../README.md](../README.md).

![The lab, first start](img/lab-boot.png)

## 1. Install these once

| item | note |
| --- | --- |
| NVIDIA driver | [nvidia.com](https://www.nvidia.com/Download/index.aspx); check with `nvidia-smi` |
| [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) | tick "Desktop development with C++" |
| [CMake](https://cmake.org/download/) 3.24 or newer | tick "Add CMake to the system PATH" |
| [Python](https://www.python.org/downloads/windows/) 3.10 or newer | tick "Add python.exe to PATH" |
| [Git](https://git-scm.com/download/win) | default options |
| [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) | by card, see below |

The CUDA toolkit depends on the card. RTX 30 is `86`, RTX 40 is `89`, RTX 50 is `120` with CUDA
13.0 or newer. RTX 20 is `75`. GTX 10 is `61` and needs CUDA 12.x only, because CUDA 13 has no code
for it.

Close and reopen the terminal after installing, so `PATH` is current. Then open the lab.

## 2. Build

Double-click `hyper_lab.bat`. The lab reads this PC, picks the arch for the card and names any
item that is missing. On the Build page, press `Enter`. The first build downloads about 36 MB
of llama.cpp once, then compiles for this card only. A successful build lands on Launchers.
Settings -> `P` optionally adds a `hyperlab` command, so later starts work from any terminal.

## 3. Add a model folder

You bring your own GGUF files. Unsloth Q4_K files are the measured ones.

1. `Tab` to Models.
2. Press `O` to open the folder setup.
3. Press `i` to add a folder, or `m` to type a path.
4. `Enter` scans it. Files the engine cannot run are counted as skipped.
5. `Enter` saves.

## 4. Run

`Tab` to Launchers, pick the model, press `Enter`. The first start writes the tokenizer pack and
takes a little longer. The Server page then shows the load, and the address
`http://127.0.0.1:8080/v1` for any OpenAI or Anthropic client.

## 5. Stop

- `X` stops the model. It asks first.
- `Q` quits the lab. It asks, and it stops the model the lab started.
- Closing the window without `Q` can leave a server on port 8080. Stop it with `X` first.

The build, the model folders, the logs and the settings stay on disk.

## If something is wrong

- The Build page says `STOP` and names a missing tool: install it, close the window, open it again.
- The engine stops with "no code for" this card: the build arch does not match the card. Rebuild
  on Build with the card's value.
- An old launcher carries a flag the engine no longer takes: the server removes it, retries, and
  the lab drops it from the launcher. You see one line and the launcher is saved clean.

Next: [../README.md](../README.md) for every screen, [MODELS.md](MODELS.md) for the files and
[BUILD.md](BUILD.md) for a manual build.
