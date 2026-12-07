# Build the engine, all three ways

There are three ways to get a built engine. Each one has a Windows page and a Linux page below.
Use the first one unless you have a reason not to.

| way | who drives it | when |
| --- | --- | --- |
| 1. the lab | you, in the terminal window | normal path, on either OS |
| 2. an agent | an AI agent in this tree | when you ask an agent to do it |
| 3. by hand | you, at a shell | the lab cannot run, or you want every step |

The lane value (`86` for an RTX 30 card, and so on) is in step 2 of [BUILD.md](BUILD.md). Every
route below needs it. No route may lower the context below 131072; that is a run setting, not a
build setting.

## Which systems, and how they are tested

Windows and Linux are equal products: both run the lab, both build the engine, and both run it.
macOS is not architecturally blocked, but it has no engine today: the engine is CUDA only, so a
Mac runs the lab and the lab refuses build, start, update and migrate with one sentence.

The lab's Windows and Linux branches are tested on either host by injecting the host, so one
machine checks both systems. A real Linux UI run is part of the release gate where a Linux
machine is available: a Linux claim is never made from a Windows-only run. Linux-only helpers
such as CPU-set splitting are covered by their own unit tests.

---

## Way 1 - the lab, on Windows

1. Install Python 3.11 or newer, the NVIDIA driver, and the CUDA toolkit for your card.
2. Double-click `hyper_lab.bat`. The lab creates its Python environment on the first run, about
   210 MB in `hyper-lab\venv` beside `dev`; it needs network once.
3. Go to the Build tab. The facts line shows the card, the lane and the toolkit.
4. Press `B` to build. The log fills with configure and build lines.
5. When it ends, the row says the engine is installed, and `build\hyper.exe` is the file in use.

To build the Linux engine from Windows, move to the `target` row, press `Enter`, pick
`linux (wsl)`, then build. The lab needs WSL2 with a distribution that has a CUDA toolkit; the row
prints the install command when it is missing. The Linux binary lands in
`build\dist\linux-x64\<cuda-family>\hyper`.

## Way 2 - the lab, on Linux

1. Install the NVIDIA driver, the CUDA toolkit for your card, `python3`, `python3-venv`, `cmake`,
   `ninja-build` and a C++ compiler (`sudo apt install build-essential cmake ninja-build python3-venv`).
   The CUDA toolkit comes from the NVIDIA apt repo; the exact commands are in
   [INSTALL-LINUX.md](INSTALL-LINUX.md).
2. Run `./hyper_lab.sh`. If the file is not executable: `chmod +x hyper_lab.sh`.
3. Go to Build. The facts line shows the card, the lane and `nvcc`.
4. Press `B` to build. The log fills.
5. The engine is `build/hyper`.

The lab builds natively on Linux. It does not use WSL when the host is Linux.

## Way 3 - an agent, on Windows

The repository ships `AGENTS.md`. That file is written for an AI agent acting for you: it says what
the engine is, which four model families it runs, how to read the PC, which lane to pick, how to
build, and how to check the result. It is the whole agent route, so this page does not repeat it.

1. Install nothing first. The agent checks and names what is missing.
2. Give the agent the repository folder and this request:

   > Read AGENTS.md and set up HyperStrata on this PC for me. Build the engine for my card, then
   > report the card, the compute capability, the lane, the engine path and the line the build
   > printed.

3. What it does, per `AGENTS.md`: reads the card with `nvidia-smi`, picks the lane and the CUDA
   toolkit, checks the Visual Studio C++ tools and `nvcc`, builds, copies the result to
   `build\hyper.exe`, and checks that one model loads.
4. It reports the same facts the lab shows, and the exact error line if a step fails. When a step
   fails, `AGENTS.md` carries the troubleshooting table: symptom, cause, action. Paste the failing
   line to the agent and it follows that table.

## Way 4 - an agent, on Linux

The same `AGENTS.md` covers both systems. The agent installs `build-essential`, `cmake`,
`ninja-build`, `python3-venv` and the CUDA toolkit when they are missing, configures with Ninja,
builds, and leaves the engine at `build/hyper`. The CUDA apt repo is in
[INSTALL-LINUX.md](INSTALL-LINUX.md).

Use the same request as way 3. Ask for the toolkit version in the report: lanes 60, 61 and 70 need
a CUDA 12 toolkit, and lanes from 100 up need CUDA 13.0 or newer.

## Way 5 - by hand, on Windows

1. Open an **x64 Native Tools Command Prompt for VS 2022**.
2. Clear a stale compiler setting: `set "CL="`.
3. Configure, replacing `86` with your lane:

   ```
   cmake -S . -B build-hyper -G "Visual Studio 17 2022" -A x64 ^
     -DCMAKE_BUILD_TYPE=Release -DHYPER_ENABLE_CUDA=ON -DGGML_NATIVE=ON ^
     -DCMAKE_CUDA_ARCHITECTURES=86
   ```

4. Build: `cmake --build build-hyper --config Release --target hyper --parallel 6`.
5. Copy: `build-hyper\Release\hyper.exe` to `build\hyper.exe`. The build also copies the cuBLAS
   DLLs beside it; keep them together.

The first configure downloads the pinned llama.cpp source. It needs network access once.

## Way 6 - by hand, on Linux

1. Install the tools: `sudo apt install build-essential cmake ninja-build python3-venv`. The CUDA
   toolkit comes from the NVIDIA apt repo; see [INSTALL-LINUX.md](INSTALL-LINUX.md).
2. Configure:

   ```
   cmake -S . -B build-hyper -G Ninja -DCMAKE_BUILD_TYPE=Release \
         -DHYPER_ENABLE_CUDA=ON -DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES=86
   ```

3. Build: `cmake --build build-hyper --target hyper --parallel 16`.
4. Copy: `build-hyper/hyper` to `build/hyper`.
5. Check: `ldd build/hyper` must print no `not found`. The build copies `libcublas.so*` beside the
   binary and sets the runtime path to `$ORIGIN`.

## Which route to use

| you want | use |
| --- | --- |
| the normal path, either OS | way 1 or 2 |
| an agent to do it and report the facts | way 3 or 4 |
| to see every command, or the lab will not start | way 5 or 6 |
| a Linux binary while sitting at Windows | way 1, target `linux (wsl)` |

## When a build fails

Read the failing line first. The table names the usual causes. `AGENTS.md` has the same table in
the agent's words.

| symptom | cause | action |
| --- | --- | --- |
| `nvcc` not found, or `CMAKE_CUDA_COMPILER` missing | no CUDA toolkit, or it is not on PATH | install the toolkit for your card, open a new terminal |
| `C1004`, or a library error, on Windows | a stale `CL` variable | `set "CL="`, configure again |
| `CMAKE_CXX_COMPILER` missing, or no generator | the C++ tools are absent | install VS 2022 Build Tools with the C++ workload |
| the configure refuses lane 60, 61 or 70 | CUDA 13 has no code for Pascal or Volta | use a CUDA 12 toolkit |
| the configure refuses lane 100 or higher | the toolkit is older than 13.0 | use CUDA 13.0 or newer |
| the configure refuses aarch64 | the CPU kernels are x86 only | lane 121 is REFUSED: custom kernels needed; not supported |
| a Linux build fails on a vendor GCC | CUDA 12 supports up to GCC 12 | install the supported GCC for that toolkit |
| `LNK1136` or a broken object | a failed build left a zero-byte object | delete `build-hyper` and rebuild |
| `no kernel image is available` at start | the binary has no code for this card | rebuild with this card's lane |
| the engine stops at start on a 20, 30 or 40 card | the build targeted `120` only | pass the card's own lane |
| `ldd` prints `not found` on Linux | the runtime library is not beside the binary | set `LD_LIBRARY_PATH` to the toolkit `lib64` and report the name |
| port 8080 is in use at server start | an old server is alive | stop it; the port may stay held for about 60 s |
| a CUDA error during a run | the context is broken | stop the server, start it again |

The click-by-click install is in [INSTALL.md](INSTALL.md). The engine options and memory rules are
in [ENGINE.md](ENGINE.md).
