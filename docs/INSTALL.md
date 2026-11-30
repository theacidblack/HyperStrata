# Install it, step by step

This page is for a PC that has never built a program and has never run a language model.
You do not type commands. You install five things, download one model file, and press keys in
one window. On Linux the same lab starts from `hyper_lab.sh`; the steps are in
[BUILD.md](BUILD.md) section 5.

The short path is [QUICKSTART.md](QUICKSTART.md). This page is the same path with every click
named and every download linked.

## What the PC needs

| item | minimum | the target |
| --- | --- | --- |
| system | Windows 10 or 11, 64-bit | Windows 11 |
| card | NVIDIA, compute 6.0 or newer (6.0, 6.1, 7.0 and 7.2 are experimental) | RTX 30 with 8 GB |
| memory | 16 GB RAM | 32 GB RAM |
| disk | 10 GB for the build, plus up to 30 GB for a model (25 GB covers Q4) | 60 GB free |
| network | one 36 MB source download during the build, plus the pinned Python packages on the first run | |

A PC below 32 GB of RAM still runs. Experts stream from system RAM, so it is slower, but no prompt blocks the start.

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

The version depends on the card. Pick one row.

| your card | CUDA Toolkit to install |
| --- | --- |
| GTX 10 series, P100 | 12.4 only. CUDA 13 has no code for this card. |
| V100 | 12.4 only. |
| GTX 16 or RTX 20, T4 | 12.4 or 13.x |
| A100, A30 | 12.4 or 13.x |
| RTX 30, A10, A40 | 12.4 or 13.x |
| RTX 40, L4, L40 | 12.4 or 13.x |
| H100, H200 | 12.4 or 13.x |
| B100, B200, GB200, B300, GB300 | 13.x |
| RTX 50 | 13.0 or newer |

1. Open [developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads).
2. Choose **Windows**, **x86_64**, your Windows version, then **exe (local)**.
3. Download and run the file. Choose **Express**.
4. The download is large, about 3 GB. Wait for it.

Check: open a new terminal and type `nvcc --version`.

The lab reads the installed toolkits and picks one that can build your card. You do not choose a
path.

## Step 6. Get the program

You do not need Git.

1. Open the project page: https://github.com/theacidblack/HyperStrata
2. Press the green **Code** button, then **Download ZIP**.
3. Right-click the downloaded zip, choose **Extract All**, and pick a folder such as
   `D:\HyperStrata`.
4. Open the folder. It holds `hyper_lab.bat`.

Keep the folder out of `Program Files`. The program writes its data in a folder beside the one
that holds `hyper_lab.bat`, and that folder needs write rights.

## Step 7. Build the engine

1. Double-click `hyper_lab.bat`.
2. If Windows shows a blue "Windows protected your PC", press **More info**, then **Run anyway**.
   This is normal for a downloaded script.
3. A full-window terminal opens. The first screen reads the PC and prints the card, the CPU, the
   memory, and every tool that is missing.
4. If a tool is missing, the screen names it. Install it, close the window, and open the lab again.
5. Press **Enter**.
6. If the lab shows a step that adds a few Python packages, press **Enter** there too. It uses its
   own private folder and changes nothing else.
7. The build step appears. Press **Enter** and the build starts.

The first build compiles the whole engine for your card and downloads one 36 MB source archive.
It is the slow part; later builds reuse what they can. Nothing is typed.

When the build succeeds, the task screen says so. Press **Enter**. On the first start the lab then
opens the model folder step itself.

## Step 8. Get a model file

The engine ships with no model. A model is 15 to 28 GB, in GGUF format. It is usually one file; a
large one can come in parts. The families below are the tested ones.

| family | search this | file to download |
| --- | --- | --- |
| Qwen3.6-35B-A3B | [search](https://huggingface.co/models?search=qwen3.6-35b-a3b%20GGUF) | `...UD-Q4_K_M.gguf` |
| Cyber-Tiel Coder | [search](https://huggingface.co/models?search=Cyber-Tiel%20GGUF) | `...MTP-UD-Q4_K_M.gguf` |
| Flint 40B-A2.5B | [search](https://huggingface.co/models?search=Flint-40B%20GGUF) | `...UD-Q4_K_XL.gguf` |
| Inkling-2-Mini | [search](https://huggingface.co/models?search=Inkling-2-Mini%20GGUF) | `...UD-Q4_K_M.gguf` |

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
2. Press **O**, then **i**, and choose `D:\Models`.
3. Press **Enter**. The lab reads each file header and lists the files it can run.
4. Press **Enter** again to save.

A file it cannot run is counted as skipped. Nothing breaks.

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

- On the **Server** page, press **B**. The page opens in your browser.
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
| the program | the folder you extracted |
| the engine | `build\hyper.exe` inside that folder |
| the build folder | `build-hyper` inside that folder |
| your models | the folder you chose in step 9 |
| logs, run configs, tokenizer packs, settings | a folder named `hyper-lab` beside the folder that holds `hyper_lab.bat` |

## If something goes wrong

| what you see | what it means | what to do |
| --- | --- | --- |
| "no NVIDIA driver" on the first screen | Windows has no driver for the card | install the driver from step 1, then open the lab again |
| "Visual Studio C++ tools are missing" | step 2 was installed without the C++ workload | run the installer again, tick "Desktop development with C++" |
| "CMake is not on PATH" | step 3 was installed without the PATH option | run the CMake installer again and choose the PATH option |
| "no CUDA toolkit found" | step 5 was skipped or not finished | install it, then open the lab again |
| the build stops with `C1004` | an environment variable named `CL` is set | close the window, open the lab, and build again |
| "no kernel image is available" when a model starts | the build was made for another card | Build page, new build, run **O** (tuned build for this card) |
| a model row says "missing" | the file was moved or deleted | Models, **O**, point at the new folder |
| a request with a picture is refused | that family has no picture path | use a text-only model for pictures, or another family |
| port 8080 is in use | an old server is still alive | close its window, or wait about a minute |

## Next

- [QUICKSTART.md](QUICKSTART.md): the one-page path.
- [../README.md](../README.md): every screen and every key.
- [MODELS.md](MODELS.md): every tested file.
- [BUILD.md](BUILD.md): a build by terminal, when the lab is not used.
