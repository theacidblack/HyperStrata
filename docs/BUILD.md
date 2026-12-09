# Build the engine

The engine is one program, `hyper`. You build it on a PC that has the right toolkit, and you run
it on the PC that has the card. A build carries the whole CUDA lane of its toolkit, so a fresh
configure needs no architecture setting; name one only when you want a single card.

The lab runs these commands for you. Use this page when you build without the lab. For the
click-by-click install on Windows, use [INSTALL.md](INSTALL.md). On Linux, use
[INSTALL-LINUX.md](INSTALL-LINUX.md) for the driver, the CUDA apt repo and the packages.

There are three ways to get a built engine. The order matters.

1. **Open the lab and press build.** This is the normal path. The lab checks the PC, resolves the
   card's lane, runs the build and installs the engine. `hyper_lab.bat` on Windows,
   `hyper_lab.sh` on Linux.
2. **Ask an agent to build it.** The agent reads the repository instructions, runs the same checks
   and reports the engine path, the lane and the build line.
3. **Build it yourself** with the commands on this page. Use this when the lab cannot run, or when
   you want to see every step.

Each way has a Windows page and a Linux page in [BUILD-WAYS.md](BUILD-WAYS.md).

On Windows the lab can also build the Linux engine. Select the other system in the `target` row; it
builds inside WSL and copies the Linux binary back. That is a real Linux build, not a conversion.

## 1. Check the PC

| item | what you need |
| --- | --- |
| system | Windows 10/11 or Linux, x86-64 |
| card | NVIDIA GTX 10, GTX 16, RTX 20, 30, 40 or 50 series, compute capability 6.1 or newer; see step 2 |
| CUDA toolkit | by card; lanes below `75` need 12.x, lanes `100` and up need 13.0 or newer; the one table is [GPU_LANES.md](GPU_LANES.md) |
| C++ compiler | Visual Studio 2022 Build Tools with the C++ workload, or GCC/Clang |
| CMake | 3.24 or newer |
| Python | 3.11 or newer, for the server and the tokenizer tool |
| disk | about 10 GB free for the build |
| network | one download during the first configure step |

## 2. Pick the CUDA architecture

The build makes code for the cards of your lane, or for the cards you name. A build for one card
does not run on another card.
The engine supports these lanes. The CUDA toolkit for each lane is in one table, in
[GPU_LANES.md](GPU_LANES.md); in short, lanes below `75` need CUDA 12.x, lanes `75` to `90` take
CUDA 12.x or 13.x, and lanes `100` and up need CUDA 13.0 or newer.

You normally name no architecture at all. The build makes one binary per CUDA major, and that
binary holds code for every card of its generation:

| lane | binary | toolkit | SASS for | PTX for |
| --- | --- | --- | --- | --- |
| `cu12` | `hyper-cu12-0.2.0.exe` | CUDA 12.x | `75`, `80`, `86`, `89`, `90` | `90` |
| `cu13` | `hyper-cu13-0.2.0.exe` | CUDA 13.x and newer | `75`, `80`, `86`, `89`, `90`, `100`, `103`, `120` | `120` |

A lane never spans two CUDA majors: a binary links one CUDA runtime, and no loader can bridge
two. Each major gets its own binary, and the name carries the lane, so a machine is never handed
a binary its driver cannot load. On a CUDA 12 build with `-DHYPER_EXPERIMENTAL_SM60=ON`, the
Pascal and Volta values `60`, `61` and `70` join the `cu12` list; CUDA 13 cannot build them.

The fat default costs build time and binary size, not run-time speed: each card runs its own
SASS, and only a card newer than the list is served by the PTX. The extra cost is PENDING; it
has not been measured.

| card | compute capability | value |
| --- | --- | --- |
| GTX 10 series (Pascal), P100 | 6.0, 6.1 | `60`, `61` |
| V100 (Volta) | 7.0 | `70` |
| GTX 16 and RTX 20 series (Turing), T4 | 7.5 | `75` |
| A100, A30 | 8.0 | `80` |
| RTX 30 series (Ampere), A10, A40 | 8.6 | `86` |
| RTX 40 series (Ada), L4, L40 | 8.9 | `89` |
| H100, H200, H800 | 9.0 | `90` |
| B100, B200, GB200 | 10.0 | `100` |
| B300, GB300 | 10.3 | `103` |
| RTX 50 series (Blackwell), RTX PRO Blackwell | 12.0 | `120` |
| GB10 (DGX Spark) | 12.1 | `121` | REFUSED: custom kernels needed; not supported |

The lab does not offer the two aarch64 Jetson modules, Xavier (`72`) and Thor (`110`). They have
no lane row, this tree has no NEON CPU kernels, and a card that reports one is refused.

- With no value, the build takes the whole lane above. That is the default.
- `-DHYPER_SINGLE_ARCH=ON` builds for the card in this PC only (`native`): the shortest build and
  the smallest binary, for fast iteration. The result runs on that card alone.
- A value with `-real` builds only the card's own code and no forward-compatible PTX. The lab
  uses `86-real` on the reference machine, its single-card fast path.
- `native` builds for the card that is in the PC.
- A list builds for several cards, as `86;89`.
- An explicit `-DCMAKE_CUDA_ARCHITECTURES` always wins, as given and unchanged.
- RTX 50 code needs CUDA 13.0 or newer. An older toolkit builds code that can fail on long
  prompts.
- CUDA 13 removed `sm_60`, `sm_61` and `sm_70`. A GTX 10 or V100 build needs a CUDA 12.x toolkit.
- A value below `75` makes the lab add `-DHYPER_EXPERIMENTAL_SM60=ON` by itself; there is no
  switch to set. A value below `60`
  is always refused. `60`, `61` and `70` with the flag are the lanes below the floor.
- The status per lane: PROVEN on `86`. COMPILE-VERIFIED on Linux x64 `86`, `90`, `100` and `120`
  at CUDA 13.0 (the CI build). PENDING on every other card. REFUSED on macOS and aarch64.
- `121` (GB10) is REFUSED: custom kernels are needed for this card; the owner will not write them now or later.
- 8 GB of VRAM and 32 GB of RAM are the target; 16 GB runs more slowly. This is not a requirement
  of the build.

What each lane can and cannot do, and why the cache advice differs on Pascal, is in
[GPU_LANES.md](GPU_LANES.md).

## 3. Build for a card other than this one

The build runs on any PC with the right toolkit. It does not need the card it is for. With no
value the output holds the whole lane, every card of that CUDA major; with a value it holds code
only for the card you name. On Windows the file is `hyper-cu13-0.2.0.exe` (or the `cu12` name for
a CUDA 12 build), on Linux `hyper-cu13-0.2.0`. Put that file on the card's PC.

The build and the architecture check are proven for `86`. A compile-only build exists for Linux
x64 `86`, `90`, `100` and `120` at CUDA 13.0 (the CI build). No other lane has a recorded build;
they are PENDING. `121` is REFUSED: custom kernels are needed for this card; the owner will not write them now or later. No run has been made on hardware other than `86`, so no
speed number is known for those cards.

For a GTX 10 (Pascal) card:

- use a CUDA 12.x toolkit;
- add `-DHYPER_EXPERIMENTAL_SM60=ON`;
- write the value as `61`, with no `-real`;
- set `-DCMAKE_CUDA_COMPILER` to the `nvcc` of that 12.x toolkit, so CMake does not take CUDA 13;
- add `-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler`, or nvcc refuses the current MSVC;
- use the Ninja generator, as `-G Ninja`.

## 4. Build on Windows

1. Open **x64 Native Tools Command Prompt for VS 2022** in the repository folder.
2. Clear the `CL` variable. A set `CL` breaks the CUDA compiler:
   ```bat
   set "CL="
   ```
3. Configure the build. Change `86` to your value from step 2:
   ```bat
   cmake -S . -B build-hyper -G "Visual Studio 17 2022" -A x64 ^
         -DCMAKE_BUILD_TYPE=Release ^
         -DHYPER_ENABLE_CUDA=ON ^
         -DGGML_NATIVE=ON ^
         -DCMAKE_CUDA_ARCHITECTURES=86
   ```
4. Build the engine:
   ```bat
   cmake --build build-hyper --config Release --target hyper --parallel 6
   ```
5. The program is `build-hyper\Release\hyper-cu13-0.2.0.exe` (the `cu12` name on a CUDA 12
   build), with `hyper.exe` written beside it as its copy. Copy `hyper.exe` to `build\hyper.exe`;
   the lab and the server use that path. The build also copies `cublas64_*.dll` and
   `cublasLt64_*.dll` from the toolkit beside it, because cuBLAS is loaded at startup. Keep those
   files next to `hyper.exe` when you move it; a machine with only the NVIDIA driver and no CUDA
   toolkit then still runs it.

## 5. Build on Linux

`hyper_lab.sh` is the Linux entry, and it opens the same lab as Windows. Both hand over to the
Python lab in `launcher/newlab/`, and the build uses the same code on both systems.

macOS is not supported. `hyper_lab.command` exists but was never run here. The engine is CUDA
only, so it cannot build or run on a Mac. The Linux steps below do not apply to macOS.

To build by hand:

1. Configure the build. Change `86` to your value from step 2:
   ```sh
   cmake -S . -B build-hyper -G Ninja -DCMAKE_BUILD_TYPE=Release \
         -DHYPER_ENABLE_CUDA=ON \
         -DGGML_NATIVE=ON \
         -DCMAKE_CUDA_ARCHITECTURES=86
   ```
2. Build the engine:
   ```sh
   cmake --build build-hyper --target hyper --parallel "$(nproc)"
   ```
3. The program is `build-hyper/hyper-cu13-0.2.0` (the `cu12` name on a CUDA 12 build), with
   `hyper` written beside it as its copy. Copy `hyper` to `build/hyper`. cuBLAS is a shared library
   on Linux, so the build copies `libcublas.so*` and `libcublasLt.so*` beside `build-hyper/hyper`
   and sets the runtime path to `$ORIGIN`. A manual copy of the program alone leaves those
   libraries behind; copy them beside `build/hyper` too, or keep the toolkit registered with
   `ldconfig` and leave the runtime path to find it there. The CUDA runtime is linked statically.
   Check with `ldd build/hyper`; if any library reads `not found`, set `LD_LIBRARY_PATH` to the
   toolkit's `lib64` for that run and report the missing name.

4. aarch64 is refused. The CPU expert kernels are x86 only, so configure stops with a sentence
   that names the reason. Lane 121 is REFUSED: custom kernels are needed for this card; the owner will not write them now or later.

5. No value is needed: without `CMAKE_CUDA_ARCHITECTURES` the build takes the whole `cu12` or
   `cu13` lane, every card of that major. Pass the value only for one card, or
   `-DHYPER_SINGLE_ARCH=ON` for the card in this PC.

## 6. Keep the build native

A build is native to the PC: it uses the CPU instructions this PC has and the CUDA lane or the
architecture you name. Other cards are covered by the architecture list, never by a portable
build. There is no portable build and no switch for one.

The CUDA default is the lane list; `-DHYPER_SINGLE_ARCH=ON` narrows it to this PC's card for a
fast iteration build, and `-DCMAKE_CUDA_ARCHITECTURES` wins over both.

`GGML_NATIVE=ON` lets the compiler use the CPU's own instruction set. It is the setting the lab
uses by default (`cpu isa   auto`).

A build for another PC names a floor with `-DHYPER_ISA_FLOOR=<floor>`. An empty value is native:
it keeps `GGML_NATIVE` and the build host's own instruction set. The floors the engine can
build for are the standard x86-64 levels, so the same value means the same thing on AMD and Intel:

| floor | level | CPUs |
| --- | --- | --- |
| `avx512` | x86-64-v4 | Intel Xeon Skylake-X 2017+ / AMD Zen 4 2022+ |
| `avx2` | x86-64-v3 | Intel Haswell 2013+ / AMD Zen 2017+ |
| `avx` | AVX, no AVX2 | Intel Sandy/Ivy Bridge 2011-12 / AMD Bulldozer, Piledriver |
| `none` | x86-64-v2 | Intel Nehalem 2008+ / AMD Bulldozer 2011+ (SSE4.2 + POPCNT) |

The Build page lists all four, and `I` opens the checklist. Several ticked floors build for the
oldest, so one engine runs on all of them. An `auto` build uses this PC's own set, which is what
the lab picks by default; a CPU without AVX2 lowers the floor by itself. A `HYPER_ISA_FLOOR` you
type in the build's extra options wins.

The GPU picker owns the CUDA choice for the cards. `K` cycles `auto`, then each installed toolkit,
newest first. `auto` resolves the newest toolkit that lists every ticked arch. A pinned toolkit
greys every lane it cannot build and refuses the tick; switching to an older toolkit drops the
ticks it cannot carry. `sm_100` and newer still need CUDA 13.0 even when an older nvcc lists them,
because that is the support rule the build enforces.

AVX-512 VNNI, VBMI, BF16 and AMX are not build floors: the engine's own kernels use them at run
time, behind a CPUID check, and ggml's native build picks up what the host has. A floor binary
therefore runs on that floor's CPUs and newer.

## 7. Use the lab instead

`hyper_lab.bat` is the Windows entry and `hyper_lab.sh` the Linux entry. Each one starts the Python
lab in `launcher/newlab/`. The lab detects the card and the CPU, writes the same commands, builds,
and then starts a model. Use the manual steps above only when you build without the lab.

macOS is REFUSED. `hyper_lab.command` exists, but the engine is CUDA only, so a Mac cannot build
or run it. No run of that file is recorded here. On any PC the lab stops on the Build page with a
missing-tool sentence when a tool is absent.

The lab also builds the picture encoder when the `pictures` setting is on. That encoder is a
separate program from `tools/vision`.

## 8. Check the build

1. Run `build\hyper.exe --version` on Windows, or `build/hyper --version` on Linux. It prints the
   engine version and the CUDA architectures it was built for.
2. Load a model with a small context:
   ```bat
   build\hyper.exe --model "path\to\model.gguf" --max-context 4096 --serve
   ```
   On Linux:
   ```sh
   build/hyper --model "path/to/model.gguf" --max-context 4096 --serve
   ```
3. The last lines must say `hyper: loaded in ... s; ...` and `READY <context> stop`.
4. Stop the program with Ctrl+C.

The engine holds 8 GB cards together with the expert cache. A small context makes this check
fast; it is not a performance test.

## 9. If the build fails

- **`C1004` or a strange library error:** the `CL` variable is set. Clear it and configure again.
- **`LNK1136` or a broken object file:** delete the `build-hyper` folder and configure again.
- **`no kernel image is available` at run time:** the build has no code for your card. Repeat
  step 2 with the correct value.
- **The program crashes on a long prompt on an RTX 50 card:** use CUDA 13.0 or newer.
- **CMake rejects the value `61`:** CUDA 13 has no `sm_61`. Install a CUDA 12.x toolkit and point
  `CMAKE_CUDA_COMPILER` at its `nvcc`.
- **The linker runs out of memory:** close other programs, or build with fewer jobs (`--parallel
  2`).
- **CMake cannot find `nvcc`:** install the CUDA toolkit and open a new terminal. The toolkit
  must be on `PATH`.

## 10. After the build

- The engine options and memory rules are in [ENGINE.md](ENGINE.md).
- The models it runs are in [MODELS.md](MODELS.md).
- A launcher and the server config are in [LAUNCHERS.md](LAUNCHERS.md).
- The Linux install steps are in [INSTALL-LINUX.md](INSTALL-LINUX.md).
- Updating, moving and removing the install are in [MAINTENANCE.md](MAINTENANCE.md).
