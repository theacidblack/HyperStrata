# Quick start

One page, from a bare PC to a stopped model. The click-by-click version, with a link and a
checkbox for every installer, is [INSTALL.md](INSTALL.md). The full detail is in
[../README.md](../README.md).

![The lab, first start](img/lab-boot.png)

## 1. Install these once

| item | note |
| --- | --- |
| NVIDIA driver | [nvidia.com](https://www.nvidia.com/Download/index.aspx); check with `nvidia-smi` |
| [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) | tick "Desktop development with C++" |
| [CMake](https://cmake.org/download/) 3.24 or newer | tick "Add CMake to the system PATH" |
| [Python](https://www.python.org/downloads/windows/) 3.11 or newer | tick "Add python.exe to PATH" |
| [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) | by card, see below |

Git is not needed. Keep about 10 GB of disk free for the build, and 25 GB more for a model.

The CUDA toolkit depends on the card. RTX 30 is `86`, RTX 40 is `89`, RTX 50 is `120` with CUDA
13.0 or newer. RTX 20 is `75`. GTX 10 is `61` and needs CUDA 12.x only, because CUDA 13 has no code
for it.

Close and reopen the terminal after installing, so `PATH` is current. Then open the lab.

## 2. Build

Double-click `hyper_lab.bat` (on Linux, run `./hyper_lab.sh` in a terminal). The lab opens on the
first-start screen, reads this PC, picks the arch for the card and names any item that is missing.
Press `Enter`. If the lab offers to add a few Python packages, press `Enter` there too. Press
`Enter` again on the build step: the first build downloads about 36 MB of llama.cpp once, then
compiles for this card only. When it finishes, press `Enter` and the lab opens the model folder
step. Settings -> `P` optionally adds a `hyperlab` command on Windows, so later starts work from
any terminal.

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

A split model comes as several files named `...-00001-of-00002.gguf`, `...-00002-of-00002.gguf`
and so on. Download every part into one folder, and point the lab at the first one. Put the file
or the parts in a folder of its own.

## 4. Add the folder

1. `Tab` to Models.
2. Press `O` to open the folder setup.
3. Press `i` to add a folder, or `m` to type a path.
4. `Enter` scans it. Files the engine cannot run are counted as skipped.
5. `Enter` saves.

## 5. Run

`Tab` to Launchers, pick the model, press `Enter`. The first start writes the tokenizer pack and
takes a little longer. The Server page then shows the load.

## 6. Talk to it

Press `B` on the Server page. The chat page opens in your browser. Or type
`http://127.0.0.1:8080/` yourself.

Any OpenAI or Anthropic client uses the same server at `http://127.0.0.1:8080/v1`.

## 7. Stop

- `X` stops the model. It asks first.
- `Q` quits the lab. It asks, and it stops the model the lab started.
- Closing the window without `Q` can leave a server on port 8080. Stop it with `X` first.

The build, the model folders, the logs and the settings stay on disk.

## If something is wrong

- The Build page says `STOP` and names a missing tool: install it, close the window, open it again.
- The engine stops with "no code for" this card: the build arch does not match the card. Rebuild
  on Build with the card's value.
- A model row says `missing`: the file moved. Models -> `O`, point at the new folder.
- An old launcher carries a flag the engine no longer takes: the server removes it, retries, and
  the lab drops it from the launcher. You see one line and the launcher is saved clean.

Next: [INSTALL.md](INSTALL.md) for every click, [../README.md](../README.md) for every screen,
[MODELS.md](MODELS.md) for the files and [BUILD.md](BUILD.md) for a manual build.
