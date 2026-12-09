# Instructions for an agent

You are an AI agent. A user asked you to build, set up or run HyperStrata on their own PC. This
page tells you what to do, in order. Follow it before you change any file.

This page is also the documented agent route for an owner: `README.md` and
[`docs/BUILD-WAYS.md`](docs/BUILD-WAYS.md) tell the owner to hand this repository to an agent, and
that agent reads this page. When a step fails, use the troubleshooting table near the end: it names
the symptom, the cause and the action.

## What you are setting up

HyperStrata is one CUDA host, `hyper`, running four Hyper Engines on one PC:

| engine | model |
| --- | --- |
| Qwen4 | Qwen4-35B-A3B (the primary model since 2026-12-04) |
| Qwen3.6 | Qwen3.6-35B-A3B and its distills, such as Cyber-Tiel Coder |
| Inkling 2 | Inkling-2-Mini |
| Flint | Flint 40B-A2.5B |

Each engine is its own code: its loader, attention, experts, cache, KV, kernels, quant dispatch and
tests live in its own folder, and nothing on that path is a shared model layer. The host is thin.
The four are the only families supported, and each one is experimental.

Say "experimental" when you report status, and keep "works" tied to the verification matrix for
that arch rather than to a feature you saw once.

## Rules

- Use `q4_0` for the KV cache. It is the default and the tested format. Do not run a q8_0 or fp16
  KV experiment unless the user asks for one.
- Keep the context at 131072 unless the user asks for another value. The lab offers presets up to
  262144, but 131072 is the working context.
- Use the GGUF files in [docs/MODELS.md](docs/MODELS.md). Do not add IQ-only files.
- The default build is native to this PC, and there is no portable build and no switch for one.
  A CPU floor names a different CPU, and that binary must not be run on this PC if
  the floor is above it. **Owner order 2026-12-09: no portable build, ever, in any form.** A portable
  binary costs real speed, and every machine this project runs on is built for itself. Do not add a
  portable option, a portable default, a portable document section, or a "shippable binary" path.
  Runtime CPU variant dispatch (`GGML_CPU_ALL_VARIANTS`) is wanted and is a different thing: it keeps
  the native build and picks the machine's own instruction set at run time.
- Do not add a Metal, SYCL or HIP backend. This tree is CUDA only.
- Do not write local paths, model files, logs or build output into the repository.
- Ask before you start a server on a port that another program uses.
- Report a measured number only from the engine's own log line.
- The engine refuses a card whose major is above every compiled SASS major, and a driver older than
  the CUDA runtime the build was made with. `HYPER_ALLOW_PTX_JIT=1` allows the card with a warning.

### Modular layout

Each arch owns a directory, and that directory holds everything the arch needs: its unit, its
kernels, its KV and loader code, its flags and constants. Its tests live under
`tests/engines/<arch>/`, sorted by the fact they protect. It builds as its own
target inside `hyper.exe`. The shared layer holds host, registry, kernels that more than one unit
calls, platform, the GGUF reader, the conversation store, vision and the protocol - nothing else.

- No god files. One responsibility per file; a file that gains a second one is split in the same
  change, not later.
- No arch includes another arch's header, and no shared file names an arch except through the one
  registry row.
- A change in one arch must leave the other three's behaviour and speed untouched. If it cannot,
  the change belongs in the shared layer and is measured on all four.
- Per-arch is allowed to mean per-arch everything: device lanes, quant paths, batch shapes, tuning
  constants, drafter policy. Do not unify two arches for tidiness.
- Duplication is preferred over sharing. A shared file is a blast radius: copy it into the arch that
  needs to change it, let the copies diverge, and leave the shared copy alone for the arches that
  did not. Shared kernels are not sacred.
- The server and the lab carry a row per arch and no per-arch logic.

### Arch isolation

One change belongs to one arch. This is not a style note; it is the support model.

- Each arch owns its container: `src/hyper/arch/qwen35/` (Qwen3.6 and its distills),
  `src/hyper/arch/flint/`, `src/hyper/arch/inkling2/`, and `src/hyper/arch/qwen4/` (its unit,
  `qwen4_hc`, `qwen4_ple`, `qwen4_qsa` and `qwen4_attend_*` files). Each container also carries
  its own `engine.cpp`, `main.cpp` and frame files.
- Each arch has one row in the registry per layer: the family table in its container's
  `engine.cpp`, its `vision_registry.hpp`, `serve/archs.py`, the lab arch tables, and the shell
  dispatch in `src/hyper/shell/dispatch.hpp`.
- Shared code may branch on an arch only through that table. A second `if (name == "...")` on
  shared code is a defect, not a shortcut.
- A change for one arch must pass the other arches' tests without editing those tests, and must
  not change how they run. Same binary, same prompt, other family: unchanged.
- Never fix arch A by changing arch B's files, defaults, sampling or tests.
- Adding or removing an arch touches its own container and its registry rows only. If it needs a
  change inside another arch's unit, the design is wrong.
- Each arch is Hyper-native, not a portable fallback. It owns its loader, routing, KV default,
  flags and kernel choices, tuned for this engine. A generic path that serves two arches by
  slowing one is a defect.
- An optimization belongs to one arch until proven otherwise. Claim it with a same-binary A/B on
  that arch, and show the other arches did not drop. A number measured on one arch is never
  quoted for another. Unmeasured stays PENDING.
- One binary, four engines. `hyper.exe` is a thin host: CLI, config, the chosen unit, the serve
  protocol, logging and metrics. Each arch is a self-contained unit under its own directory with
  its loader, read and decode path, KV rules, drafter policy, tuning constants and tests.
- The shared layer is primitives only: `src/kernels`, `src/platform`, the GGUF reader, the
  conversation store and the protocol. If shared code needs to know which arch is running for
  anything other than the registry lookup, that knowledge belongs in the arch unit.
- No arch unit includes another arch's headers, and no arch unit calls another's internals. They
  meet only at the unit interface and the registry.
- Isolation stops at the primitives. A change inside one arch unit cannot move another arch. A
  change in a shared primitive (kernels, platform, the GGUF reader, the conversation store, the
  protocol) can move all four, so it is measured on all four with a same-binary A/B, not just
  on the one that motivated it. Claim isolation only for the unit; call the shared layer shared
  risk.

## Step 1: read the PC

Run these commands and keep the output.

```powershell
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
nvidia-smi
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 0)
nvcc --version
cmake --version
python --version
```

**You install what is missing.** The owner asked you to set the machine up, not to hand back a
shopping list. Install each missing item, then continue. Stop only when the hardware itself cannot
run the engine.

| missing item | Windows | Linux |
| --- | --- | --- |
| CUDA toolkit | `winget install Nvidia.CUDA` (check the version by card, step 2) | the NVIDIA `cuda-toolkit-<version>` package from the NVIDIA apt repo |
| C++ tools | `winget install Microsoft.VisualStudio.2022.BuildTools --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"` | `sudo apt install build-essential` |
| CMake | `winget install Kitware.CMake` | `sudo apt install cmake` |
| Ninja | `winget install Ninja-build.Ninja` (only for cards below 7.5) | `sudo apt install ninja-build` |
| Python | `winget install Python.Python.3.12` | `sudo apt install python3 python3-venv` |

Open a new terminal after an install so `PATH` is current. Record every install in the final report.

Stop and tell the owner when one of these is true, because no install can fix it:

- There is no NVIDIA card.
- The compute capability is below 6.1, or below 7.5 without `-DHYPER_EXPERIMENTAL_SM60=ON`.
  CMake refuses those values. A 6.1 (Pascal) card is an experimental build and needs a CUDA 12.x
  toolkit; CUDA 13 has no code for it.
- The card reports 72 or 110. Those Jetson modules need a build on the device and were never
  verified. The engine refuses them.

If `nvcc` is missing, install the toolkit for this card: RTX 50 and newer need CUDA 13.0 or newer;
GTX 10 needs CUDA 12.x. If the x64 Native Tools prompt is missing, install the C++ workload above.
If CMake is older than 3.24, install a current one.

## Step 2: choose the CUDA architecture

Use the value from `nvidia-smi`, not the card's marketing name, when it is present.

| compute capability | value |
| --- | --- |
| 6.0 | `60` |
| 6.1 | `61` |
| 7.0 | `70` |
| 7.5 | `75` |
| 8.0 | `80` |
| 8.6 | `86` |
| 8.9 | `89` |
| 9.0 | `90` |
| 10.0 | `100` |
| 10.3 | `103` |
| 11.0 | `110` |
| 12.0 | `120` |
| 12.1 | `121` |

If the driver does not report it, map the card's name: P100 -> 60; GTX 10 -> 61; V100 -> 70;
GTX 16, RTX 20, T4 -> 75; A100, A30 -> 80; RTX 30, A10, A40 -> 86; RTX 40, L4, L40 -> 89;
H100, H200 -> 90; B100, B200, GB200 -> 100; B300, GB300 -> 103;
RTX 50, RTX PRO Blackwell -> 120; GB10, DGX Spark -> 121.

Do not offer the two aarch64 Jetson modules, Xavier (`72`) and Thor (`110`). They need a build on
the device, that build has never been made, and the lab refuses a card that reports one.

The engine builds for every value in the table. The build and a run are proven here for `86`. Every
other value is compile-only on this rig: no run and no speed number exists for it. Do not claim one.

CUDA 13 removed `sm_60`, `sm_61` and `sm_70`. A Pascal or Volta build needs a CUDA 12.x toolkit
(12.4 is proven), the flag `-DHYPER_EXPERIMENTAL_SM60=ON`, and the value with no `-real`.
Every other lane takes CUDA 12.x or 13.x; `100`, `103`, `110` and `121` need CUDA 13.x. A 12.0
build needs CUDA 13.0 or newer; 12.8 crashed on long prompts. `110` and `121` are aarch64
devices, so the build runs on the device itself.

The lab adds `-real` to the value, as `86-real`. `-real` builds only the card's own code.

## Step 3: build

From the repository root, in an x64 Native Tools prompt for VS 2022:

```bat
set "CL="
cmake -S . -B build-hyper -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DHYPER_ENABLE_CUDA=ON ^
  -DGGML_NATIVE=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-hyper --config Release --target hyper --parallel 6
if not exist build mkdir build
copy /Y build-hyper\Release\hyper.exe build\hyper.exe
```

Change `86` to the value from step 2, and `6` to a sensible job count for the PC. The first
configure downloads a pinned copy of llama.cpp. It needs network access one time.

A 6.1 (Pascal) build needs a CUDA 12.x toolkit. Use the Ninja generator, set
`-DCMAKE_CUDA_COMPILER` to that toolkit's `nvcc`, add `-DHYPER_EXPERIMENTAL_SM60=ON` and
`-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler`.

On Linux, drop the generator and the `-A x64` argument, and copy `build-hyper/hyper` to
`build/hyper`.

## Step 4: check the build

1. The engine path is `build\hyper.exe` on Windows and `build/hyper` on Linux. `--help` must print
   the usage and the option list.
2. Load one model with a small context:
   ```
   build\hyper.exe --model "path\to\model.gguf" --max-context 4096 --serve
   ```
   On Linux, the same line with `build/hyper` and forward slashes.
3. The last lines must say `hyper: loaded in ... s; ...` and `READY <context> stop`.
4. Stop the process.

A failure here is a build or a model problem, not a setup problem. See
[docs/BUILD.md](docs/BUILD.md) section 9.

## Step 4b: where things live

Use these paths when you check or report. Do not invent a different one.

| item | Windows | Linux |
| --- | --- | --- |
| engine | `build\hyper.exe` | `build/hyper` |
| build tree | `build-hyper\Release\` | `build-hyper/` |
| lab Python | `hyper-lab\venv` | `hyper-lab/venv` |
| lab data | `hyper-lab\` beside `dev/` | `hyper-lab/` beside `dev/` |
| lab override | `LAB_HOME` environment variable | same |
| tokenizer packs | `hyper-lab\packs\<name>\tokenizer` | `hyper-lab/packs/<name>/tokenizer` |
| build log | `hyper-lab\logs\build.log` | `hyper-lab/logs/build.log` |
| backups | `hyper-lab\backup\` | `hyper-lab/backup/` |
| run configs | `hyper-lab\run\*.json` | `hyper-lab/run/*.json` |

`LAB_HOME` wins over the default data folder on both systems. The venv lives in the package, in
`hyper-lab\venv` or `hyper-lab/venv`, and is never inside the repository.

## Step 5: prepare the lab, and leave it working

The lab is how the owner will use the engine. Your job is that it opens and works, with the owner
typing no command.

1. Run it once yourself: `hyper_lab.bat` on Windows, `./hyper_lab.sh` on Linux.
2. On the Build page, press `Enter` to build.
3. Confirm the facts line names the card, the lane and the toolkit, and that the engine row says
   the engine is installed.
4. Close it. The owner will double-click the same entry later.

To use a `hyper.exe` you built elsewhere, press `Esc` first, move to Settings (pinned to the far
right of the tab bar), and press `U`. `U` updates the engine from a source folder, a built engine
file or a zip. `F` builds from a source folder. Both keys are on the Build tab and in Settings.
The current engine is saved to `backup\` first.

When the user has no interactive desktop, use the manual config in
[docs/LAUNCHERS.md](docs/LAUNCHERS.md) instead.
## Step 6: find the models

Ask the user for the folder that holds their GGUF files. Do not scan the whole disk.

The lab can scan it: Models -> `O`, then add the folder. It reads each GGUF header and adds only
the four supported families:

- Qwen3.6: header `qwen35moe` or `clover_moe` (Cyber-Tiel is a `qwen35moe` distill)
- Flint: header `flint`
- Inkling 2: header `inkling2` or `inkling2_loop`
- Qwen4: header `qwen4exp`

The 24-layer `inkling2_loop` file is the same family in its loop layout; the lab accepts it and
the engine loads it through the Inkling 2 unit. A file with another architecture is skipped.
Never add a file the engine cannot load.
The raw header string is shown on the Architecture page as "file arch"; the list and the screens
name the family.

To check one file without the lab:

```bat
python -c "import sys; sys.path.insert(0, 'tools'); from gguf_reader import GGUFFile; m = GGUFFile(__import__('pathlib').Path(r'MODEL.gguf')).metadata; print(m.get('general.architecture'))"
```

The scan reads headers only. It does not load the weights.

## Step 7: make the tokenizer pack

The server needs a tokenizer folder for each model. The lab builds it on the first start, so do
this only when you run the server by hand:

```
python tools/hyper_tokenizer.py --gguf "path/to/model.gguf" --out "hyper-lab/packs/my-model"
```

On Windows the separators are `\`, on Linux `/`; the tree and the result are the same. The result is
`hyper-lab/packs/my-model/tokenizer`.

## Step 8: run and check

Start the server. Use the config the lab wrote under `hyper-lab/run/`:

```
python serve/server.py --engine hyper --config "hyper-lab/run/<name>.json" --port 8080
```

Then check it from either system:

```
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models
```

Send one short chat request. The answer must arrive, and the server must show the engine's
`prompt ... read in ... generated in ...` line.

Stop the server with Ctrl+C, or close its window. One server at a time on port 8080.

## Step 9: report to the user

State these facts:

- What you installed, and the version of each: toolkit, C++ tools, CMake, Python.
- The card, its compute capability and the chosen architecture.
- The engine path and its build time.
- The lab entry the owner should open, and that it opens on their PC.
- The model file and its architecture, or that no runnable file was found.
- The context and KV format used.
- The engine's own read and decode numbers, or PENDING when no run was made.
- Any step that failed, with the exact error line.

The owner must be able to open the lab and press build and start without a shell. If that is not
true, the setup is not finished.

Do not promise a speed. Do not quote a number you did not see in the log.

## If the user hits a problem

| symptom | cause | action |
| --- | --- | --- |
| `C1004` or a library error during build | `CL` is set | `set "CL="` and configure again |
| `CMAKE_CXX_COMPILER` or no generator | the C++ tools are missing | install VS 2022 Build Tools with the C++ workload |
| `CMAKE_CUDA_COMPILER` or `nvcc` not found | the CUDA toolkit is missing or not on PATH | install CUDA 13.x, or 12.x for a GTX 10 card, and open a new terminal |
| `LNK1136` or a broken object | a failed build left a zero-byte object | delete `build-hyper` and rebuild |
| `no kernel image is available` | the build has no code for this card | rebuild with the correct architecture |
| the engine stops at start on a 20/30/40 card | the build targeted 120 only | give the card's value |
| the engine stops at start on a GTX 10 card | the build used CUDA 13, or the value was not `61` | build with CUDA 12.x, `-DHYPER_EXPERIMENTAL_SM60=ON` and value `61` |
| port 8080 is in use | an old server is alive | stop it; the port can stay held for about 60 s |
| a CUDA error during a run | the context is broken | stop the server and start it again |
| a picture request to Inkling | the projector patch was not applied to the llama.cpp checkout | run `tools\vision\Add-Inkling2v.ps1 -LlamaDir <checkout>`, then rebuild the pictures stage |

## If you change this repository

- Build with `-DHYPER_ENABLE_CUDA=ON -DGGML_NATIVE=ON`.
- Engine tests: `tests/` is part of the tree and `ctest` registers 126 tests. From the build tree,
  run `ctest --output-on-failure`. Without a build, run `tests/run/hyper-tests.ps1` for the fast
  suite or `tests/run/precommit.ps1` for the suite plus the repository checks. The lab has its own
  switches: `-SelfTest`, `-FrameTest`, `-KeyTest`, `-VisionTest`, `-DraftTest` and the rest on
  `hyper_lab.ps1`.
- Server tests: `python -m pytest serve -q`.
- Lab checks: `powershell -File launcher\legacy\hyper_lab.ps1 -SelfTest` and `-FrameTest`.
- Keep the source files pure ASCII with CRLF line endings.
- Tests are source code and ship with the tree: every test lives in `tests/`, sorted by the fact it
  protects, including the hardware tests that skip without a card. A test kept only on one PC is a
  claim nobody else can check.
- Every change ships a test that fails without it, added to the battery: `ctest` for C++,
  `python -m pytest serve` for the server, the lab suite for the lab. No test, no commit.
- The battery has a fast lane and a full lane. Fast lane: no app mounts, no card, budget 180 s.
  Full lane: everything, parallel, budget 480 s. A test that needs a card, a signal or a real
  timeout is marked and never runs in the fast lane. No test sleeps for real time.
- Test cost is part of the test. Baseline 2026-12-02: the lab suite is 744 tests, 380 s under
  `-n 8`. A test that mounts one widget mounts that page, not the whole shell. It fakes the host,
  the sensor and the service. It waits on a condition, not a fixed pause, and never asserts
  wall-clock time. A test that drives the whole shell or a real subprocess is marked `slow`.
  A change that adds more than 2 s to the full lane names the cost in its commit body, or is
  marked, split or fixed in the same change.
- Keep one change per commit. Do not stage files you did not change.
- A speed claim needs a same-binary A/B on the same prompt and config.
