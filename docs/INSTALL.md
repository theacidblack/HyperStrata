# Install it on Windows, step by step

This page is for a Windows PC that has never built a program and has never run a language model.
A prebuilt bundle asks for two things, the NVIDIA driver and Python; a source build asks for five.
Either way you download one model file and press keys in one window. The four check commands are
optional; the lab probes the same tools. On Linux use [INSTALL-LINUX.md](INSTALL-LINUX.md); the
screens and keys are the same.

The short path is [QUICKSTART.md](QUICKSTART.md). This page is the same path with every click
named and every download linked.

## Get and update HyperStrata

This is the one path. Every other page points here instead of repeating it, and the Linux page runs
the same steps with `apt` in place of `winget`.

**Just run it, from a prebuilt bundle.** Download the bundle that matches your card (a source tree
and a built engine together), unzip it into a folder you own, and double-click `hyper_lab.bat`.
If Python is missing, either run `tools\install-prereqs.ps1` from an elevated PowerShell, or run
`winget install Python.Python.3.12`. Then add your model folder on Models, and press `S` on the
Build page (or `Enter` on Launchers) to start. A prebuilt bundle needs only the NVIDIA driver and
Python 3.11 or newer: no CUDA toolkit and no C++ build tools. Bundles are not signed yet, so no
public bundle is published today; until one is, use the next path.

**Build it yourself, which is today's public path.** Run `tools\install-prereqs.ps1` from an
elevated PowerShell in the `dev` folder; it installs only what is missing (`-CudaVersion 12.4` for a
GTX 10 card). Then open `hyper_lab.bat` and press `B` on the Build page. The first build is the full
compile for your card; later builds reuse what they can. This path needs the CUDA toolkit.

**Update.** Settings > Update is the one place to update: it can take a newer source and rebuild it
here, or take a newer source together with a ready engine. The Build page also takes a dropped `.zip`
and builds from a source folder, and the update screens copy an old lab's model list and settings
across. Stop the running model with `x` before any of these: a running engine holds `build\hyper.exe`.

The rest of this page installs each item by click, for a PC that has nothing on it yet.

## What the PC needs

| item | minimum | the target |
| --- | --- | --- |
| system | Windows 10 or 11, 64-bit | Windows 11 |
| card | NVIDIA, compute 6.0 or newer (lanes `60`, `61` and `70` are PENDING and need CUDA 12.x; see [GPU_LANES.md](GPU_LANES.md)) | RTX 30 with 8 GB |
| memory | 16 GB RAM | 32 GB RAM |
| disk | about 10 GB for a source build, plus about 25 GB for a model | about 40 GB free |
| network | one 36 MB source download during a source build, plus the pinned Python packages on the first run | |

A PC below 32 GB of RAM still runs, more slowly: the model pages to disk. The lab compares the
model size with the PC's RAM before a start and asks before it continues on a PC with less RAM than
the model.

An AMD or Intel card does not work. This engine is CUDA only.

## Step 1. Install the NVIDIA driver

1. Open [nvidia.com/Download/index.aspx](https://www.nvidia.com/Download/index.aspx).
2. Choose your card, then **Search**, then **Download**.
3. Run the file, choose **NVIDIA Graphics Driver**, then **Express installation**.
4. Restart the PC if the installer asks.

Check: open the Start menu, type `nvidia-smi`, press Enter. A small window lists your card and a
driver version. If the command is not found, the driver is not installed.

## Step 2. Install the C++ build tools

This is the compiler the engine needs. The installer has one trap.

1. Open
   [visualstudio.microsoft.com/visual-cpp-build-tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/).
2. Press **Download Build Tools**, then run the file.
3. Wait for the installer window. It shows a list titled **Workloads**.
4. **Tick "Desktop development with C++".** This is the trap: the install works without it, and
   the engine will not build.
5. Press **Install** and wait.

Check: the Start menu lists **x64 Native Tools Command Prompt for VS 2022**.

## Step 3. Install CMake

1. Open [cmake.org/download](https://cmake.org/download/).
2. Under **Windows x64 Installer**, download the `.msi` file and run it.
3. On the install options screen, choose **Add CMake to the system PATH for all users**.
4. Finish the installer.

Check: open a new terminal and type `cmake --version`. It prints a version of 3.24 or newer.

## Step 4. Install Python

1. Open [python.org/downloads/windows](https://www.python.org/downloads/windows/).
2. Download the newest **Windows installer (64-bit)**, 3.11 or newer, and run it.
3. On the first screen, **tick "Add python.exe to PATH"**.
4. Press **Install Now**.

You do not install any Python packages by hand. The lab makes its own private folder and adds only
what is missing.

Check: open a new terminal and type `python --version`.

## Step 5. Install the CUDA Toolkit

The version depends on the card. There is one full table, in [GPU_LANES.md](GPU_LANES.md). In
short:

- GTX 10 and P100 (`60`, `61`) and V100 (`70`) need CUDA 12.x. CUDA 13 has no code for these
  lanes; 12.9 is the last release that lists them, and 12.4 is the proven one.
- GTX 16, RTX 20 and T4 (`75`) through H100 and H200 (`90`) take CUDA 12.x or 13.x.
- B100, B200 and GB200 (`100`), B300 and GB300 (`103`), RTX 50 (`120`) need
  CUDA 13.0 or newer.

1. Open [developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads).
2. Choose **Windows**, **x86_64**, your Windows version, then **exe (local)**.
3. Download and run the file. Choose **Express**.
4. The download is large, about 3 GB. Wait for it.

Check: open a new terminal and type `nvcc --version`.

The lab reads the installed toolkits and picks one that can build your card. You do not choose a
path.

## Step 6. Get the program

Use the two short paths in [Get and update HyperStrata](#get-and-update-hyperstrata) above: a
release bundle if one is published for your card, otherwise branch `dev` as a source tree.

The tree that holds the lab is the development branch, `dev`. The public repository's default
branch is `main`, and the green **Code** button downloads that branch: an older program with no
`hyper_lab.bat`, no `launcher/` and a different server. Following this page from that ZIP will not
work.

Until the development branch is published, the only public source of the program this page describes
is branch `dev`, and no signed bundle exists yet. A collaborator with access checks out `dev` and
works from that tree. A shallow clone is enough: the build fetches one pinned source archive, and
nothing in the lab reads git history.

If the tree came as a `.zip`, Windows marks every file as downloaded. Right-click the archive, choose
**Properties**, tick **Unblock**, then extract. If a tool or the lab is blocked later, right-click
the file and choose **Unblock**.

When you have the tree, put it in a folder of your own, for example `D:\HyperStrata`. Keep it out of
`Program Files`. The program writes its data in a folder named `hyper-lab` beside the tree, and both
folders need write rights.

## Step 7. Build the engine

Skip this step on a prebuilt bundle: its engine is already in `build\hyper.exe`. For a source tree:

1. Double-click `hyper_lab.bat`.
2. If Windows shows a blue "Windows protected your PC", press **More info**, then **Run anyway**.
   This is normal for a downloaded script.
3. The first run creates a private Python environment before the window opens. It is about 210 MB,
   in `hyper-lab\venv` beside `dev`. It downloads about 35 pinned packages, so it needs network
   once and usually takes a few minutes. The console prints nothing while it works. Later starts
   skip this step.
4. A full-window terminal opens on a short first-start checklist. Its keys are on screen:
   `s` Setup, `e` Build page, `B` build now, `t` a second private Python, `esc` close. `Enter`
   only closes the card.
5. Press `B` to build. The first build compiles the whole engine for your card and downloads one
   36 MB source archive. It is the slow part; later builds reuse what they can. On a prebuilt
   bundle the Engine step is already done and this build is not needed.
6. If a tool is missing, the Build page names it. Install it, close the window, and open the lab
   again.

When the build succeeds, the page says the engine is installed. On the first start the lab then
opens the model folder step itself.

The `t` key is not needed for the normal path. It makes a separate Python for the offline checks,
which the server does not use.

## Step 8. Get a model file

The engine ships with no model. A model is 15 to 28 GB, in GGUF format. It is usually one file; a
large one can come in parts. The families below are the tested ones.

| family | search this | file to download |
| --- | --- | --- |
| Qwen3.6-35B-A3B | [search](https://huggingface.co/models?search=qwen3.6-35b-a3b%20GGUF) | `...UD-Q4_K_M.gguf` |
| Cyber-Tiel Coder | [search](https://huggingface.co/models?search=Cyber-Tiel%20GGUF) | `...MTP-UD-Q4_K_M.gguf` |
| Flint 40B-A2.5B | [search](https://huggingface.co/models?search=Flint-40B%20GGUF) | `...UD-Q4_K_XL.gguf` |
| Inkling-2-Mini | [search](https://huggingface.co/models?search=Inkling-2-Mini%20GGUF) | `...UD-Q4_K_M.gguf` |
| Qwen4-35B-A3B | see [MODELS.md](MODELS.md) | see [MODELS.md](MODELS.md) |

The size of each file is on [MODELS.md](MODELS.md).

The tested files are published by **Unsloth**. Their page is
[huggingface.co/unsloth](https://huggingface.co/unsloth).

How to download one:

1. Open the search link for your family.
2. Open the result whose author is **unsloth** and whose quant is **Q4**.
3. Open the **Files** tab on that model page.
4. Download the file named in the table above.
5. Put it in a folder of its own, for example `D:\Models`.

Some model pages ask you to sign in before a download. An account is free.

A large model can come as several files named `...-00001-of-00002.gguf`, `...-00002-of-00002.gguf`
and so on. Download every part into the same folder. In step 9, add that folder, and choose the
launcher whose file name ends in `-00001-of-...`.

Q4 is the right start. Q5 and Q6 run, but they take more memory and leave less for Windows.

## Step 9. Add the folder

1. Press **Tab** in the lab until the **Models** page is on screen.
2. Press `o` to open Setup.
3. Press `a` to add a folder, or `t` to type a path, and choose `D:\Models`. `b` opens a folder
   browser if you prefer to click.
4. Press **Enter** to scan. The lab reads each file header and lists the files it can run.
5. Press `s` to save.

A file it cannot run is counted as skipped. Nothing breaks. To add a second folder for another
family, press `o` again and repeat steps 3 to 5.

## Step 10. Start the model

1. Press **Tab** to reach **Launchers**.
2. Choose the model with the arrow keys.
3. Press **Enter**.

The load screen shows the model, the phase and a bar. The first start also writes the tokenizer,
so it takes longer once. When the model is ready, the Server page opens by itself.

If the PC has less memory than the file needs, the model still starts: experts stream from system
RAM, so the answer is slower rather than blocked.

## Step 11. Talk to it

The server has a chat page of its own.

- On the **Server** page, press `o`. The page opens in your browser.
- Or type this address in any browser: `http://127.0.0.1:8080/`

Type in the box and press send.

Any OpenAI or Anthropic program can also use the same server at
`http://127.0.0.1:8080/v1`.

## Step 12. Stop

- Press **X** on any page to stop the model. It asks first.
- Press **Q** to leave the lab. It asks first, and it stops the model the lab started.

Close the window only after **X** or **Q**. A server can otherwise stay on port 8080 in the
background.

## Where your files are

| what | where |
| --- | --- |
| the program | the folder that holds `hyper_lab.bat` |
| the engine | `build\hyper.exe` inside that folder |
| the build folders | `build-hyper*` inside that folder |
| your models | the folder you chose in step 9 |
| the private Python | `hyper-lab\venv`, about 210 MB, beside `dev` |
| logs, run configs, tokenizer packs, settings, engine backups | a folder named `hyper-lab` beside the folder that holds `hyper_lab.bat` |

## If something goes wrong

| what you see | what it means | what to do |
| --- | --- | --- |
| "not found; install the NVIDIA display driver" on the first screen | Windows has no driver for the card | install the driver from step 1, then open the lab again |
| "not found; install Visual Studio 2022 Build Tools with the C++ workload" | step 2 was installed without the C++ workload | run the installer again, tick "Desktop development with C++" |
| "not found; install CMake 3.24 or newer" | step 3 was installed without the PATH option | run the CMake installer again and choose the PATH option |
| "not found; install the NVIDIA CUDA Toolkit and open a new terminal" | step 5 was skipped or not finished | install it, then open the lab again |
| the build stops with `C1004` | an environment variable named `CL` is set | close the window, open the lab, and build again |
| the run log says "Windows blocked the engine ... does not let a program that is not signed run" | Smart App Control or an application-control policy blocked the unsigned engine binary | turn Smart App Control off (Windows Security > App & browser control > Smart App Control settings), then start again; for the picture encoder only, run setup with `--vision no` |
| "no kernel image is available" when a model starts | the build was made for another card | Build page, `o` runs a tuned build for this card |
| a model row says "missing" | the file was moved or deleted | Models, `o`, point at the new folder |
| a request with a picture is refused | that family has no picture path | use a text-only model for pictures, or another family |
| port 8080 is in use | an old server is still alive | close its window, or wait about a minute |
| "Windows protected your PC" or "Smart App Control" | the lab and the engine are unsigned | **More info**, then **Run anyway**; for the engine, turn Smart App Control off (Windows Security > App & browser control) |
| `python` is not found, or the lab stops before its window | Python 3.11 or newer is not on PATH | `winget install Python.Python.3.12`, or install from [python.org](https://www.python.org/downloads/) with "Add python.exe to PATH" ticked, then open a new terminal |
| a bundle download needs the CUDA toolkit on a fresh PC | it does not: a prebuilt bundle needs only the driver and Python | install nothing else; only a source build needs the toolkit |
| the engine starts with `this engine was built for sm_120` or `sm_XX is not a lane this engine builds for` | the bundle or build does not match this card | take the other CUDA major for this card (see step 1 of the canonical path), or rebuild with the card's lane |
| `git pull` refuses with "the clone has uncommitted changes; commit or stash them" | the working tree is dirty | commit or stash your edits, or install the newer source as a `.zip` through Settings > Update instead |
| an update says the engine file cannot be replaced | the model is still running and holds `build\hyper.exe` | press `x` to stop the model, then update again |
| antivirus flags a fresh `hyper.exe` | an unsigned, newly written binary | do not disable the antivirus; when a release ships `SHA256SUMS`, compare the file's SHA-256 against it, and otherwise treat it as your own local build |
| Migrate says "no models.json or packs found in that folder" | that folder is not an old lab's data folder | point Migrate at the folder that holds `models.json` or `packs`, usually the old `hyper-lab` |
| the build stops for lack of disk space | a source build needs about 10 GB free | free about 10 GB on the drive that holds the tree, then build again |

## Next

- [INSTALL-LINUX.md](INSTALL-LINUX.md): the Linux install, step by step.
- [QUICKSTART.md](QUICKSTART.md): the one-page path.
- [../README.md](../README.md): every screen and every key.
- [MODELS.md](MODELS.md): every tested file.
- [BUILD.md](BUILD.md): a build by terminal, when the lab is not used.
- [MAINTENANCE.md](MAINTENANCE.md): update, move, run two copies, uninstall.
- [SUPPORT.md](SUPPORT.md): where to report a bug.
