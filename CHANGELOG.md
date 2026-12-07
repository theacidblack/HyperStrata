# HyperStrata 0.2.0

## Unreleased

- 2026-12-01: Linux is proven end to end on one target, and only that target is claimed. On an
  RTX 3070 Ti Laptop (sm_86) under WSL2 with Ubuntu 24.04 and CUDA 13.0, the same source built
  with Ninja, `ldd` reported no missing library, Inkling-2-Mini loaded with `READY 4096` in 99.8 s,
  the server answered `/health` and one chat request (`OK`, 50 tokens, 27.9 tok/s decode), and both
  processes stopped on SIGTERM. The lab's page tests passed there (71). This is not bare metal, it
  is one lane, one model, and it says nothing about lanes 60 to 121 or about speed. Every other
  Linux row stays unproven until a run exists.
- 2026-12-01: Portability fixes, engine and build. Arch validation now runs before CUDA is enabled,
  so a Pascal or Volta lane on CUDA 13 fails with its own sentence instead of nvcc's. Every lane
  from 100 up requires CUDA 13.0 at configure time. An aarch64 host is refused with a reason
  instead of linking a placeholder with no CPU kernels. CUDA runtime linking is one choice per
  compiler family, the FP4 `12Xa` rewrite resolves `native`/`all` instead of dropping tiles
  silently, and a configure with no lane warns that the binary refuses every card below 12.0.
  `enable_testing()` is unconditional, so `ctest` is no longer empty by default. The engine locks
  host memory in 1 GiB chunks on Linux and reports partial progress, opens session files with
  delete sharing on Windows, reads pack paths as UTF-8 on both, ignores SIGPIPE and stops on the
  console control event with the profile still saved, falls back to a buffered read when a volume
  rejects unbuffered IO, and sizes CPU affinity masks above 1024 CPUs.
- 2026-12-01: Portability fixes, server. The Linux-only affinity helper no longer crashes on
  Windows. The engine is pinned after start instead of in a `preexec_fn`. The vision encoder and
  `sd-cli` get the same parent-death containment as the engine, so neither survives a killed
  server. SIGHUP shuts down like SIGTERM. A second Ctrl+C also closes the encoder and the MCP hub.
  A lost port race answers with a sentence instead of a traceback. A config write that an open
  program blocks now says so instead of being swallowed, and answers 409 over HTTP. Stdout is
  UTF-8 on a redirected pipe. Model identity compares with `normcase(realpath)`. A `<config>.lock`
  makes one server per port hold through the probe race.
- 2026-12-01: `docs/BUILD.md` section 5 now matches the build. cuBLAS and cuBLASLt are copied
  beside `hyper` with a `$ORIGIN` runtime path, the CUDA runtime is static, and `ldd` is the check.
  The section states that aarch64 is refused and that an omitted lane means `sm_120`.

- 2026-11-30: The lab is lane-aware. A model's start writes the card's lane sentence into the run
  log, so the Server page keeps it instead of a toast that the next message covered; the editor and
  the preset editor draw the same line. The line carries the lane's limit and the cache advice for
  the chosen format and context: lane 60 warns at 131072 for `q8_0` and `fp16`, lane 61 prefers
  `q8_0`, and both are marked not measured. Lane 100 names the a/f target and the engine's toolkit
  floor. The editor's `batch MTP` row reads `n/a` for Inkling 2, which has no MTP block. A CPU floor
  ticked above this PC's own set is a blocker at plan time, because a binary built that way stops
  with an illegal instruction here. No speed number changed.
- 2026-11-30: The engine refuses what it cannot serve before it loads a model. A card whose major
  version is above every compiled SASS major now stops with a sentence instead of running every
  kernel from PTX; `STRATA_ALLOW_PTX_JIT=1` allows it with a warning. A driver older than the CUDA
  runtime the binary was built against stops with both versions printed. Lane 75's resident blocks
  an SM reads 16 in the engine table, not 32. The MXFP4 image test now accepts only 12.0 and 12.1,
  so 10.0 and 10.3 send an MXFP4 file to the int8 tiles instead of an unbuilt path. No speed number
  changed.
- 2026-11-30: Docs correction, no code change. `docs/GPU_LANES.md` now states the twelve-lane
  required set in a user's words, that only lane 86 has a run record, the FP4 image rule (12.0 and
  12.1 have it, 10.0 and 10.3 take the int8 tiles, and decode is integer math on every lane),
  lane 75's 16 blocks an SM with a note that the lab and build copies may lag until a drift test
  lands, and lane 121's shared-memory row marked under review against the guide's 99 KiB a block
  and 100 KiB an SM. `docs/ENGINE.md` now lists three KV formats with `int8`/`int8k` refused, the
  per-lane cost of `fp16` and `q8_0`, and the four start refusals; `README.md` carries the same
  refusal list.
- 2026-11-30: Draft files are usable from the lab. The editor's `draft model` row is now `draft
  file` and opens a picker that lists the draft GGUFs near the model, best first, as
  `folder/file.gguf`, marks the one in use with `*`, and ends with the system dialog. A file pairs
  only when its name carries a draft marker, it is under 200 MB and under a quarter of the model,
  and its family and vocabulary match; the engine's Qwen loader reads only the block shape, so that
  gate is what stops a wrong family from attaching. A refused candidate is listed with its reason.
  Applying a draft raises a window of 1 and a lookup of 0, and clears `--no-draft`; Inkling 2
  refuses a drafter unless the cache is `q4_0`. Per family: Qwen3.6 has the built-in nextn block
  and takes a file, Inkling 2 takes a dflash file only, Flint has neither and says so. The old
  normalization pass that wiped a stored draft path is gone. `-DraftTest`: 10 layouts × 3 families,
  129 checks.
- 2026-11-30: Build pickers stop offering combinations that cannot work. An ARM host sees no CPU
  floor rows (a floor there turned `GGML_NATIVE` off and dropped the build to armv8-a), and a
  ticked floor on ARM is a blocker. GB10 on an x86 or Windows host is refused at plan time with a
  sentence, as is an x86 lane on an ARM host. The dead 72/87/88/110 lane mappings are gone from
  `buildenv.ps1` and `engines.ps1`, a Jetson card is refused from the resolved plan (not the typed
  "auto"), and the AVX-512 row now names what v4 is (F/CD/BW/DQ/VL) instead of a CPU that lacks
  VNNI. Lane 60 no longer gets the q8_0 advice, and lane 61's is marked not measured.
- 2026-11-30: Long values in the lab are no longer cut mid-word. The projector picker sizes its
  label column to the window and keeps the file name, dropping the folder into a middle ellipsis;
  its foot is two lines (`in use:` and `enter sets:`) instead of one overwritten path. The model
  editor wraps a value that does not fit onto the line under it, so the full model name is readable
  in the split pane, and a path shows its file name and the folder above it rather than
  a long raw prefix. `-HomeTest -View "editor"` and `-View "mmproj"` render those two frames.
- 2026-11-30: The picture projector is paired by folder, with a scored fallback for strange
  trees. The model's own folder wins (1000), then the folder above it (500), then a projector
  subfolder (300), then a nearby folder under the same parent (100), and each name token shared with
  the model adds 50; a tie goes to the file name. The old scan adopted a single projector from the
  model's folder for every file there, walked into any sibling folder and returned the first of
  several by name order without scoring, so a model could run another model's encoder; the score
  now makes the model's own folder decisive. New picker: the editor's `mmproj` field lists the
  files near the model, best first, as `folder/file.gguf`, marks the one in use, and ends with the
  system dialog. A family that reads text only is refused a projector. `-VisionTest` covers 100
  cases of the flow on a temp tree (460 checks): several quants in one folder, the Unsloth layout,
  the holder and its subfolders, sibling folders, a subfolder named after another model, ties, and
  a stored projector that survives a rescan.
- 2026-11-30: `tests/` is a suite with a control panel. Eight folders (gpu, isa, arch, quality,
  speed, overload, edge, prod), sixteen tests, about 30,000 assertions, under four seconds, and none
  of them needs a GPU, a model, a network or a server. `tests/run/hyper-tests.ps1` and
  `hyper-tests.sh` list, filter, page and run them; `precommit.ps1`/`.sh` add the repository checks
  (local paths, binaries, unregistered tests, CRLF diffs) and exit non-zero on anything that would
  let slop through. New laws: lane occupancy per compute capability (163 KiB and 2048 threads on
  8.0 against 99 KiB and 1536 on 8.6), the three written copies of the lane table agreeing, the four
  CPU floors from the CMake switch to the printed string, the three families across engine, server
  and lab, the KV footprint by format and context, q4_0/q8_0 error bounds on a fixed seed, softmax
  stability and half overflow at 128K, the capacity matrix and the refusal path, the Windows
  watchdog budget per lane, corrupt GGUF files, the lab's number parsing under de-DE and fr-FR, the
  docs staying true to the table, and a guard against a compiled test that CMake never builds.
  `tests/AGENTS.md` states the rules, `tests/README.md` the catalogue. Five files that predate the
  registration rule are listed by name so the list can only shrink.
- 2026-11-30: The engine knows its lanes as data, not as scattered `cc ==` tests. A new table
  (`include/strata/core/gpu_lane.hpp`, `src/core/gpu_lane.cpp`) holds each lane's own limits and
  instructions: opt-in shared memory (163 KiB on 8.0, 99 KiB on 8.6 and 12.0, 227 KiB on 9.0/10.0,
  100 KiB on GB10), resident threads, DP4A, the tensor step, `ldmatrix`, `cp.async`, bf16, fp8 and
  fp4, and the toolkit window. A start prints the lane and its note, refuses a card with no lane
  naming every lane it could have been, and judges the memory plan through the table, so GB10 is
  measured against its shared pool and not against a free figure that under-reports. `strata-device`
  prints the same lane line. The lab carries the same table: the run warning reads the card's lane
  instead of the model's GGUF arch (it never matched before), and 6.1 now says that q8_0 is the
  faster cache there. New `docs/GPU_LANES.md`; `gpu_lane_test` covers 48 laws; the lab's arch
  self-test covers all twelve lanes (93 checks). The offered lanes are the twelve in that page:
  Xavier (`72`) and Thor (`110`) are not among them.
- 2026-11-30: Every NVIDIA lane the kernels can run is a build target: `80` (A100, A30), `90`
  (H100, H200), `100` (B100, B200), `103` (B300, GB300), `110` (Jetson Thor) and `121` (GB10,
  DGX Spark), beside `60`, `61`, `70`, `72`, `75`, `86`, `89` and `120`. A compile-only build is
  recorded for `60`, `61`, `70`, `72`, `75`, `80`, `90`, `100`, `103`, `110` and `121`. The lab's Build page
  names the cards for each number. `72`, `110` and `121` are aarch64 devices: build them on the
  device. Orin (`87`) is not advertised.
- 2026-11-30: The lab reads the PC, stages, stops and engine names in the shape of its OS. Card
  from `nvidia-smi`, CPU and RAM from `/proc`; a stage is a batch on Windows and a `/bin/sh` script
  on Linux; the build and private-Python tasks write that shell's lines; a stop reads `/proc` and
  walks the tree, with `ss` or `lsof` naming the port owner. The one TUI is unchanged.
- 2026-11-30: The CPU instruction floor is a setting with every floor the engine can build for,
  not a hidden probe: `avx512` (x86-64-v4: Intel Skylake-X 2017+ / AMD Zen 4 2022+), `avx2`
  (x86-64-v3: Intel Haswell 2013+ / AMD Zen 2017+), `avx` (Intel Sandy Bridge / AMD Bulldozer
  2011) and `none` (x86-64-v2: Intel Nehalem / AMD Bulldozer, SSE4.2 + POPCNT), beside `auto`.
  The Build page lists them under the GPU lanes, `I` opens a two-column checklist, `space` ticks,
  `backspace` unticks, `enter` applies; several ticked floors build for the oldest, so one engine
  runs on all of them. MSVC now drops ggml's `/arch:SSE4.2` for every floor, not only `none`.
  Configure and the CPU stack are proven for all four floors on the 6800H; an AVX-512 run has no
  hardware here, so it is compile-only.
- 2026-11-30: The GPU picker owns the CUDA choice. `K` cycles auto, then each installed toolkit,
  newest first; auto resolves the newest toolkit that lists every ticked arch. A pinned toolkit
  greys every lane it cannot build (`CUDA 13.3 has no sm_60`, `12.4 needs the other version`),
  refuses the tick, drops a tick the new toolkit cannot carry, and keeps the chosen CUDA when a
  lane set is applied. The plan enforces the same rule, so `sm_100` and up need CUDA 13.0 even if
  nvcc lists the arch: a 12.8/12.9 toolkit cannot reach the configure step and fail there.
- 2026-11-30: The lab builds the Pascal and Volta lanes on both OSes. For `60`, `61` and `70` it
  picks a CUDA 12.x toolkit from that toolkit's own `nvcc`, passes
  `-DSTRATA_EXPERIMENTAL_SM60=ON`, and stops with the reason when only CUDA 13 is installed. On
  Linux it reads the toolkits under `/usr/local/cuda*`.

- 2026-11-30: Linux gets the same lab. `hyper_lab.sh` starts the one TUI through PowerShell 7, so
  both OSes see the same screens, keys and build path. PowerShell 7 is the one extra requirement
  on Linux.

- 2026-11-29: The q4_0 attention path reads its halfs correctly again. `q4_h2()` used the wrong
  byte-perm selectors, so every q4 attention score came from scrambled nibbles and Qwen3.6
  answered with token soup at full speed. With the fix, an owner run on the window 8, lookup 2
  arm reached a 125.4 t/s decode average and 139.7 peak at up to 45k context on the 8 GB rig.
- 2026-11-29: The canonical launchers are Qwen3.6 window 8, lookup 2, tail-skip 2; Flint window 1,
  lookup 0, tail-skip 2; Inkling 2 window 1, lookup 2, tail-skip 2 with `q5_0` requant and
  `--loop-bf16`. A launcher created from an arch starts from these.
- 2026-11-29: BENCH and the README state how the reference rig is tuned: CPU capped at 65 °C with
  UXTU, GPU at 0.775 V and 1680 MHz with stock memory. Both pages say thermal control belongs to
  the user and that prolonged heat can damage a device.
- 2026-11-29: The launch RAM warning is removed. A file larger than RAM still starts; experts
  stream from system RAM, so it is slower rather than blocked.
- 2026-11-29: A new launcher is auto-tuned. `New-ModelFlags` no longer writes a fixed
  `--vram-reserve-mib 256` or `--phase-swap 0,0`: both stay blank, so the engine sizes the
  reserve and the swap from the card, and a fresh launcher uses the VRAM it has. A blank
  field now removes its flag from the args instead of keeping the old value, and applying a
  standard preset takes a fixed value an older launcher carried out of the args with it.
- 2026-11-29: Launchers can be renamed and copied from the list. The editor's first field is
  `name`; `Y` on Launchers or Models copies the selected launcher under a new name, so one
  model file can carry a 131k and a 262k launcher, or a text and a pictures launcher, each
  with its own tuning.
- 2026-11-29: A first-time install now has a written path. `docs/INSTALL.md` names every installer
  with a link, every checkbox that must be ticked, the CUDA toolkit for each card, where to
  download a model file, and how to send the first message. The front page, the quick start and
  the model list carry the same download links and drop Git, which the build never uses. The
  server's chat page at `http://127.0.0.1:8080/` is now named in the docs and opens from the
  Server page with `B`.
- 2026-11-29: The lab tells a missing driver apart from a missing card. When Windows shows only a
  basic display adapter, the build page says to install the NVIDIA driver instead of saying no
  NVIDIA card is present. It also asks once before it starts a model whose file needs more RAM
  than the PC has. A successful first build now goes on to the model folder step; before, it
  dropped the user on an empty Launchers page.
- 2026-11-29: The launcher editor is 3.6 times faster: 104 ms a frame down to
  29 ms, measured by `-PerfTest` at 120x40. The args map, the model
  capabilities, the flag values and availability, the row lists and the rendered
  lines are each built once per change, not once per use. `-PerfTest` now times
  the editor and the preset picker, which it never measured before. The preset
  picker gains `E` and `N`: `E` edits the selected preset on its own screen and
  `Ctrl+S` writes it, `N` saves the launcher's current tuning as a named preset.
  Both are stored beside the catalog, and the shipped preset file is not touched.
- 2026-11-29: The launcher editor shows that a change is saved. The header
  carries the save time, `Ctrl+S` writes without leaving the screen, and `Esc`
  writes before it goes back. A failed write says so instead of passing
  silently. `G` resets the launcher to the standard preset for its family, and
  the key line shows only the main keys: `Enter`, `Esc`, `Ctrl+S`, `W/S`, `F`,
  `T`, `G`, `R`, `±` and `?`. Every other key still works; `?` lists them.
- 2026-11-29: Release stabilization. The engine refuses an unknown KV format instead of silently
  allocating an fp16 cache; the NVFP4 global scale is bounds-checked like every other tensor read,
  so a truncated file fails with a message instead of reading past the mapping. A Windows build
  copies `cublas64_*.dll` and `cublasLt64_*.dll` beside `hyper.exe` and registers an install rule,
  so the engine starts without the CUDA `bin` on `PATH`. `-DSTRATA_ENABLE_HIP=ON` now stops at
  configure with one sentence instead of failing on a target that is not here, and
  `strata-vision` says which `-DLLAMA_DIR` to pass instead of defaulting to a missing folder.
  Pillow moves to 13.0.0 (12.3.0 carried reachable decoder advisories), `jsonschema` and its
  dependencies are pinned for `response_format`, and the Python floor is 3.11. Docs now state that
  the engine test list is not in this source tree, that Inkling 2 accepts all three KV formats
  (q4_0 tested), the real context presets, and that `--draft-model` exists.
- 2026-11-29: A Qwen3.6 launcher can keep an earlier turn's thinking in the prompt. The editor's
  left field pane shows `preserve thinking` for that family alone and writes `preserve_thinking`
  into the run config; the arch table decides which family draws it, so Flint and Inkling 2
  launchers never show the row. The switch is off unless the launcher turns it on.
- 2026-11-27: A model owns its tokenizer and chat template. The server reads
  `tokenizer.chat_template` from the GGUF at load and renders that, so a distill or fine-tune with
  its own turns is not served with the original model's template; the pack copy is a cache, and a
  pack older than its GGUF is refused with the rebuild command. Each model gets its own tokenizer
  pack and expert profile instead of sharing one per family.
- 2026-11-27: The screens name the three families (Qwen3.6, Flint, Inkling 2). The GGUF header
  strings (`qwen35moe`, `clover_moe`, `flint`, `inkling2`) are shown as "file arch", not as a
  menu of five arches.
- 2026-11-27: The engine core is documented as experimental in `README.md`, `docs/ARCHITECTURE.md`
  and `AGENTS.md`. Flags, run-config fields and environment names may change between builds; a
  speed number belongs to one binary and one arch; three arches are supported and others are
  refused; "works" means the verification matrix passed for that arch. The lineage from Strata
  and PolyStrata is stated without calling this a maintained fork of either.
- 2026-11-27: `docs/ARCHITECTURE.md` maps the shipped path (`hyper` -> `strata_poly_mmq` ->
  `strata_kernels` -> `strata_core` and `strata_artifact`, plus `strata_spec`, `ggml-cpu` and
  `ggml-base`), the three architectures with their one registry row per layer, and the legacy
  targets the lab does not build. The page states the arch isolation law: each arch owns its
  files and its registry row, shared code branches only through that row, and an optimization is
  claimed per arch with a same-binary A/B.
- 2026-11-27: `tools/check_boundary.py` checks that map. A live file may not use a legacy module
  or name an architecture outside the three, and every source file over 600 lines is listed with
  its line count and whether it is live. The isolation gate fails on any arch name outside its
  own unit or a disagreement between the C++, serve and lab registries. The check exits 1 on a
  violation, 0 when clean, and accepts `--root`.

- 2026-11-27: The Server page is the model's page. `Enter` on Launchers starts the model and
  lands on Server, which shows one state word, the current request, the last request and the
  run's own log at the same time. A launch no longer opens a second task screen, and the
  server scan is reset at launch, so the page does not sit on a 15-second-old "nothing is
  running".
- 2026-11-27: One state model for the run: no model, starting, loading, ready, working,
  stopping, failed. The tab bar, the Launchers line and the Server page read one function
  (`Get-RunStatus`), so they cannot disagree. `A`/`D` move the tab bar on every page; `h`/`l`
  move sideways where a page has that axis.
- 2026-11-27: The Heat Map no longer draws 49 layers by 256 experts as a wall of one colour.
  It lists every layer with a bar of its share, then the selected layer's top experts and one
  expert's use. The page is cached per size and cursor.
- 2026-11-27: Server numbers sit in fixed rows with a fixed label column and right-aligned
  values, so a digit never shifts its neighbour. A cached prompt is named as cached, never
  shown as a read rate. The page was rebuilt at 120x40 and 80x24 for loading, ready and
  working states.
- 2026-11-27: A confirm keeps a key bar that answers it (`y yes   n no   esc cancel`). The
  narrow tab bar lists every tab instead of one name with arrows.
- 2026-11-27: `-FuzzTest` sends seeded key workflows through the real handlers and checks
  every frame: rows, cell width, title, hint and cursor range. 200 workflows and 2,000 keys
  pass. The process actions are stubbed, so no server, build or dialog is started.

## 0.2.0 - 2026-11-26

This is a major usability release. The install and first-run path was
redone, the supported model list was narrowed, and the lab now turns a model folder into complete
launchers.

This release makes one engine serve three model families from a single CUDA build: Qwen3.6 and
its distills, Flint, and Inkling 2. The q4_0 KV cache is now the default on every family, so a
config with no --kv selects q4_0. The picture encoder runs on the CPU in RAM for every family,
and Inkling 2 pictures now work. The lab turns a folder of model files into complete launchers,
a text row and, where a projector exists, a picture row for each file, with every engine flag
written out. Builds cover consumer cards from GTX 10 to RTX 50, and a card below compute 7.5
uses a separate build lane.

## 0.2.0 - 2026-11-26

### Added

- 2026-11-26: The task screen names each stage and the time it took (`configure 1.0 s   build 4 min 38 s   pictures 4.0 s   install 1.0 s`), so a slow build points at the slow part. A running build can be left with Esc and reopened with B, and its clock stops when it ends.
- 2026-11-26: `R` restarts the running model on the engine that is installed now, from a finished build or the Build page. It stops the server and starts the same model with its own config, so a build-to-running-model loop is B, then R.

- 2026-11-26: The lab keeps engine versions. Settings `V` and Build `L` open the list. Each
  row names its version, date, size, hash and the CUDA arch it was built for. Enter activates
  a stored engine with no compile, Del removes one, and `k` sets how many are kept (1 to 20,
  default 5). `engines.json` holds the metadata and is written atomically.
- 2026-11-26: A build for another card is saved as `build\hyper-sm<arch>.exe` and this PC's
  engine is not touched. A build that runs on this card installs to `build\hyper.exe`. The
  Build page says which of the two will happen before the build starts.
- 2026-11-26: The engine states the arch it was built for. `hyper --version` prints `hyper
  0.2.0` and `cuda arch 86`, the start line names the built arch and the card, and a card the
  build has no code for is refused with one sentence that names the arch to rebuild with.
- 2026-11-26: One key contract in the lab. `W`/`S`/arrows move, `A`/`D`/arrows move sideways,
  `PageUp`/`PageDown` page, `Home`/`End` jump, `Enter` opens, `Esc` and `Backspace` go back,
  `Del` removes after a confirm, `y`/`n` answer a confirm, and `?` shows the keys. Tab is the
  only tab key and it loops. Every binding sits in one registry, and the self test fails on a
  duplicate or a reserved key used as an action.
- 2026-11-26: The boot show draws HYPERSTRATA as one word in block letters. Any key skips it,
  and it ends by itself.
- 2026-11-26: A q4_0 flash-attention kernel for the prompt read. The env flag STRATA_FATTN_Q4
  selects it, and the default is on; =0 restores the older batch path.
- 2026-11-26: The Flint 128-wide attention kernel now reads q4_0 and q8_0 KV, under the same
  env flag.
- 2026-11-26: The KV banner prints K and V bytes for one attention layer of one token. It reads
  576 bytes for q4_0 and 1,088 bytes for q8_0.
- 2026-11-26: `--cpu-cores N|LIST` and `--cpu-threads LIST` keep the process on chosen physical
  cores or logical processors. Both are Windows only.
- 2026-11-26: An optional checkpoint at the end of each answer, behind
  STRATA_CACHE_AFTER_ANSWER=1 and off by default. A later turn can go on from the answer without
  reading it again.
- 2026-11-26: An experimental build option for cards below compute 7.5. It compiles Pascal
  sm_60 and sm_61 and Volta sm_70 with a CUDA 12.x toolkit.
- 2026-11-26: A text-free picture encoder. It loads only the mmproj through the clip library, so
  a family that llama.cpp does not know still encodes pictures.
- 2026-11-26: The Inkling 2 picture projector, as a patch set and an applier that the lab calls
  before it configures the picture build.
- 2026-11-26: One lab flag registry of 53 engine flags and 5 environment variables. The self
  test compares it with the engine's own help text.
- 2026-11-26: Auto launchers in the lab. A scanned file gets a complete text launcher, and a
  complete picture launcher when the file has an mmproj and the family has a projector.
- 2026-11-26: New lab pages for the engine, settings, onboarding and context, plus a build lane
  for the CUDA 12.x toolchain.
- 2026-11-26: New pages `docs/ENGINE.md`, `docs/MODELS.md`, `docs/README.md` and
  `docs/models/inkling2.md`.

### Changed

- 2026-11-26: A launcher is one map of engine flags. The flags the engine receives come from
  that map, and the older per-field values only follow it. An edit to a flag now survives a
  save.
- 2026-11-26: A launcher id comes from the full file path. Two model files with the same name
  in different folders both appear, and an id stays the same across runs.
- 2026-11-26: A model file is accepted or dropped by its header, never by its folder name.
- 2026-11-26: The model catalog, the lab settings and the build config are written to a temp
  file, then replaced, with the previous copy kept as `.bak`. A damaged file loads the last
  good copy, and the damaged file is kept aside with a dated name.
- 2026-11-26: The launcher check reads the effective flags: architecture, KV format, numeric
  ranges, MTP rules, the two conflicting pairs and unknown flags. It names the flag in the
  one sentence it reports.
- 2026-11-26: The engine default KV format is q4_0 for `qwen35moe`, `clover_moe`, `flint` and
  Inkling 2. q8_0 and fp16 are opt-in for Qwen3.6 and Flint only.
- 2026-11-26: A run with no `--kv` prints one line that says q4_0 was selected.
- 2026-11-26: The picture encoder is CPU-only on every family. A vision section that says
  `"gpu": true` is ignored with one printed line.
- 2026-11-26: The server pins the encoder to cores the model does not hold, caps its thread
  count to that pin, and drops it to below-normal priority when no core is free.
- 2026-11-26: The lab reads a GGUF header before it adds a file. It keeps `qwen35moe`,
  `clover_moe`, `flint` and `inkling2`, and counts every other file as skipped.
- 2026-11-26: Generated launchers write every flag the family accepts, in a fixed group order.
  A blank value means the engine default, but the field is present.
- 2026-11-26: There is one model preset per family, all at 131072 tokens and q4_0.
- 2026-11-26: The Flint lab preset uses a prompt batch of 1024 and the automatic RAM budget.
  The older bat launchers used 2048 and a fixed -1 budget.
- 2026-11-26: A saved KV row that the family cannot use is corrected on load with one line.
- 2026-11-26: The prompt-cache size note now gives about 63 MiB per checkpoint for Qwen3.6,
  in place of the older 150 MB figure.
- 2026-11-26: The engine, launcher and model pages describe one Qwen3.6 family in place of the
  older separate names.

### Removed

- 2026-11-26: HIP is out of the supported path. The lab, the server and the tested build are CUDA
  only; the ROCm/HIP CMake lane (`Dockerfile.rocm`, `include/strata/*hip_compat`, `tests/hip`)
  stays in the tree for development and is not supported, tested or measured here.
- 2026-11-26: The Metal code path and its build switches.
- 2026-11-26: The 32K and 64K family model presets. The context picker still offers 32K, 64K,
  128K, 200K and 262K.
- 2026-11-26: The lab Update page. Install, source build and backup restore now live in
  Settings.
- 2026-11-26: Thirteen obsolete design pages, the translated model pages and the old media
  files.
- 2026-11-26: The IQ-only parity fixture and the test registration that depended on it.
- 2026-11-26: The DSpark drafter from the release path. The measured gain at long context was
  zero and it costs VRAM.

### Fixed

- 2026-11-26: Ctrl+C ended the lab and left a frozen frame with a hidden cursor. It now opens
  a quit confirm; `n` or Esc closes it and the lab keeps running. The cursor, the alternate
  screen and the console mode are restored on every exit path.
- 2026-11-26: A key handler or a page that throws no longer ends the lab. The error goes to
  `logs\lab-error.log`, one line is shown, and the loop keeps running. A call that takes 1.5 s
  or more writes one line to `logs\lab-slow.log`.
- 2026-11-26: The Models `K` key and the context picker wrote the old `ctx` field, which the
  next save overwrote from the flags. Both now write `--max-context`.
- 2026-11-26: An elastic picture encoder could start before the engine's core pin was readable
  and could then be pinned to the model's own cores. The server now falls back to the pin in
  the run config.
- 2026-11-26: The lab no longer starts the engine with a flag the installed engine does not
  take. It reads the installed engine's help text first.
- 2026-11-26: Flint rejects a rope width that does not match the file, and refuses the two
  Inkling-only options with one line.
- 2026-11-26: A picture request without a running encoder no longer fails. The server replaces
  each picture with a short text note.
- 2026-11-26: The lab reads a model header in memory and polls live metrics off the key loop.
- 2026-11-26: The performance harness prints a failure and no longer treats a normal git
  warning as fatal.
- 2026-11-26: A lab test no longer writes into the real data folder. `-KeyTest`, `-LoopTest` and
  `-FrameTest` run in a temporary copy, so a key press in a test cannot leave a row in the
  model list. Before this, a test pressed `N` and saved a blank row.
- 2026-11-26: Activating a stored engine could destroy the file the user chose. The lab moved
  it into place and checked the saved hash afterwards, then put the old engine back. It now
  hashes first, copies, verifies, and only then swaps by rename; the chosen file is never
  moved, changed or deleted.
- 2026-11-26: A drawn page could stop owning the keys. A task that changed the page under an
  open engine list or core picker left the invisible overlay receiving every key. A page
  change now clears every modal overlay, and the key dispatch order matches the draw order.
- 2026-11-26: Tab did nothing in 17 states (picker, setup, onboarding, context, confirms).
  Tab now closes whatever is open and then moves one tab; a text box closes without applying
  its value. Backspace answers a confirm, and `Q` quits from every state but a text box.
- 2026-11-26: A confirm could act on a stale row after a build replaced the model list. It
  now resolves the saved model id at answer time and removes nothing when that row is gone.
- 2026-11-26: Every section separator drew as blank space, and the editor divider was empty.
  The heat colour table was built with a loop variable named `$b`, which overwrote the shared
  glyph table `$script:B` at load. Both tables are now built in functions, so they cannot
  leak, and a rule is exactly as wide as its layout.
- 2026-11-26: A list label read one row short (`1-3 of 11` with four rows visible).
- 2026-11-26: The file picker and the Setup match list could not scroll: the selected item
  past the first screen was never painted. Both now scroll with a `a-b of N` label.
- 2026-11-26: Help could not scroll and any key closed it; at 54x14 a third of the keys were
  unreachable. It now scrolls with the page keys and closes on Esc, Backspace or `?` only.
- 2026-11-26: One hung `/metrics` reply stopped live polling for the rest of the run, because
  the async call ignored its timeout. A reply is now dropped after 1.5 s, the block says
  `waiting for the engine`, and polling continues.
- 2026-11-26: A dead engine under a live server read `running`, and recovery messages were
  written behind the first frame. The run line now follows `/health` `loaded`, and a repair
  shows a toast plus one lasting line.
- 2026-11-26: Stopping a server ran inside the key press for up to ten seconds. The stop is
  queued (36 ms to return) and finishes in the loop with the same sentences as before.
- 2026-11-26: The setup folder scan ran inside the key handler, so the window stopped
  answering with no progress and no Esc. It now runs in the background with a live count and
  a working cancel.
- 2026-11-26: The too-small message was cut mid-word at 40x12. It is two short centred rows.
- 2026-11-26: A selected row inside a column ran one cell into its divider and ended in a
  clipped `...`; every bar now keeps one cell inside each column edge, and a full-width bar
  has one cell on each side.
- 2026-11-26: The tab bar was flush left with a three-cell gap on the right. It is two cells on
  each side at every size, and the first tab sits on the page gutter.
- 2026-11-26: Two Build labels collided with their values (`this buildsaves...`, `Pascal/Vol`)
  because the label column had no separator. One 12-cell label column and a two-space
  separator now hold every value at one cell.
- 2026-11-26: The last toast disappeared after eight seconds, so a save or a repair note could
  be missed. It stays on the status line until the next key, and the clock keeps its place.
- 2026-11-26: The server log painted 26 rows but paged by 23, because a wrapped log line takes
  more than one row. The page step is now the number of lines actually painted.
- 2026-11-26: The first stop of a session spent 45 ms of its budget on the background pipeline
  itself. That cost is paid once at load, so the first press now takes about 22 ms.
- 2026-11-26: The flag check counted `--version` (added to the engine help) as missing from the
  lab's registry. Options that only print and exit are excluded from that comparison.
- 2026-11-26: The Preset, Context, Onboard, Architecture and Setup pages were up to 86% blank at
  120x40. They show the selected item's own values in that space, with no new instruction text.
- 2026-11-26: The Server page showed a read of 27,536 tok/s when the prompt came from cache, and
  a second, different read figure from the finished request. A read rate is now only the rate the
  engine line carries; a cached prompt shows `new N / cached N` and no read rate.
- 2026-11-26: The engine's progress line now carries the read's own rate, measured from the change
  since the previous line, so a reused prefix cannot inflate it into a full prompt read.
- 2026-11-26: The Server page printed the whole event stream: 202 lines and about 230 rows for a
  35-row pane. Tool-call ticks are now shaped and thinned like thinking ticks, the `done` row that
  the request summary repeats is dropped, the per-request settings lines are dropped, the block
  starts at the current request, and the header counts the rows actually painted.
- 2026-11-26: The lab stalled for 5.4 s inside one tick while a model read a long prompt: the task
  view copied its 2,000-line array once per line, and the 400-line run tail was parsed twice per
  tick. Both now append in place and cache their answer against the tail's line count. A call over
  one second shows `working: <call> <n> s` on the status line instead of freezing.
- 2026-11-26: A file, folder or update dialog could open behind the lab console and leave the TUI
  waiting on a window nobody could see. Each dialog now paints a line first, opens owned and
  topmost, and repaints the page when it closes.
- 2026-11-26: Closing the lab window left the server and the engine running. A console close
  handler now kills the run tree in about 117 ms, and `hyper_lab.bat` restores the console after
  any exit, including a hard kill. The lab also repairs a window left in the alternate screen
  before its first frame.
- 2026-11-26: A loaded model outlived the lab even on a normal quit, so the next lab showed a run
  nobody had started. A ready server is now still this lab's tree: quitting stops it (about 90 ms)
  and asks `stop the model and leave the lab?`. A server that was already running before the lab
  opened has no tree id, is left alone, and the Server page marks it `before this lab`.
- 2026-11-26: A build with no settings change took minutes. Every configure rewrote
  `ggml\src\ggml-version.h`, whose content never changes but whose stamp is new, and every CUDA
  unit includes it: 29 units recompiled for nothing. The configure now runs only when its command
  line changed, and `cmake --build` still regenerates by itself when a CMakeLists changes. Measured
  with the configure skipped: 4.7 s for the engine, 2 s for the picture encoder, 6 s for one
  edited `.cu` plus the link, against 277 s for the same work straight after a configure.
- 2026-11-26: The task toast after a build says `R restarts the model on it` when a model runs,
  so the new engine is one key from serving instead of stop, build, start.
- 2026-11-26: The Build page described its keys by their internals (`incremental, keeps objects`).
  Each key now says what it does, and one line says what the next build will cost: seconds when
  the settings are already configured, about five minutes when the CUDA units must recompile.
- 2026-11-26: A finished task's clock kept counting, so a 4 min 37 s build read as 20 min on a
  screen left open. The clock stops when the task ends and reads `4 min 37 s`.
- 2026-11-27: The Server page and the Launchers RUN block froze at their first paint. The event
  loop called `Read-RunTail` with no path and never called `Update-RunTail`, so the run's log was
  never read and nothing on those pages advanced. They now call `Update-RunTail`, which resolves
  the run's own log. Checked against the owner's log: 164 lines read, phase, read rate and last
  request all current.
- 2026-11-27: A log could be read in three places (a block on Server, a preview on Logs, and a
  full-screen viewer), none of them well. There is one now: the Logs tab. It shows the selected
  file full width, wrapped so no line is cut, follows the end, and `A`/`D` switch files. The
  Server page is a live panel: phase, tokens, rate, and the last request on fixed rows.
- 2026-11-27: Numbers on the Server page came from different sources and disagreed: a read of
  27,536 tok/s made from a position, an instantaneous decode rate, and a finished request's
  rates. Now the newest progress line answers "now" and the request summary answers "last", each
  with its own meaning; no position is ever divided by seconds.

### Docs

- 2026-11-26: `docs/ENGINE.md` now holds the engine options, memory rules and KV table.
- 2026-11-26: `docs/MODELS.md` now holds every file, its size, its memory need and its status.
- 2026-11-26: `docs/BUILD.md`, `docs/LAUNCHERS.md`, `docs/BENCH.md` and `docs/models/*.md` are
  rewritten for the three families and the q4_0 default.
- 2026-11-26: `README.md`, `AGENTS.md`, `launcher/README.md` and `SECURITY.md` follow the new
  first start and the new lab pages.
- 2026-11-26: The monitoring examples and the speed-projection note use the new names.

### Breaking changes and upgrade notes

- The KV default is now q4_0. A saved launcher that has no `--kv` runs q4_0 after this update.
- q8_0 and fp16 remain selectable for Qwen3.6 and Flint. Inkling 2 accepts q4_0 only.
- Older prefill numbers were measured on a different cache unless that run passed `--kv`
  explicitly. Do not compare them with a q4_0 run.
- The 24-layer Inkling file named Mainline is a different model. The lab does not offer it, and
  the engine does not list it as a supported file.
- One Inkling file is offered: the 48-layer Unsloth file with architecture `inkling2`.
- The lab now writes complete launchers. Every flag carries an explicit value, so a later engine
  default does not reach an existing launcher. Use the editor's reset to the family template to
  pick up a new default.
- Pictures never use the GPU on any family. Remove a `"gpu"` key from a vision section; the
  server ignores it and says so once.
- The lab Update page is gone. Use Settings for an engine install, a source build, a backup
  restore and the CPU core pin.

### Known limits

- A Pascal build compiles, and the binary carries only sm_61 code. Runtime on a real Pascal card
  is PENDING.
- The RTX 50 build and the Pascal build need two separate builds. They need different toolkits
  and different CMake generators.
- `ple_parity` is red by design. It needs fixtures that are not in the repository, and it is
  meant to fail loudly.
- The all-CPU variant build is not supported by the current engine link.
- The picture encoder costs about 11 s for a 640x640 picture on 8 threads and about 21 s on the
  two free cores of an 8-core machine.
- The Inkling 2 flash default still needs a same-binary A/B before any comment or default
  changes.
- The Flint bat launchers and the lab preset disagreed on the prompt batch and the RAM budget.
  The lab now uses 1024 and the automatic budget; the older control run used the bat values.
- The standard workloads in `docs/BENCH.md` are PENDING for every file.
- Qwen3.6, Cyber-Tiel and Flint were measured before the engine changes of 2026-11-24. Each
  needs one run on the current build before its row counts as current.
- Every card except compute 8.6 is unmeasured here. Flint has no mmproj file, so it has no
  pictures.

### Trust and scope

- This is an experimental fork with a tight scope: one 8 GB NVIDIA consumer card, 16 to 32 GB of
  RAM, 131072 context and q4_0 KV.
- A larger card works. With 16 GB of RAM, run the smaller files only.
- It is a fork, not an official NVIDIA or Microsoft product.
- This is a source-only release. Build the engine on this PC. No prebuilt engine is included.
- Read the source first if you want. The trust model is unsigned source you can inspect, not a
  binary you must trust.
- The only downloaded build input is the pinned llama.cpp source archive. Its SHA-256 is checked
  at configure time.
- A locally built engine is unsigned, so Windows SmartScreen may warn. That is expected.
- A signed prebuilt engine may be offered in a later release if the project earns a reputation.
  It is not in this release.
- The lab can install an engine file the user built or trusts. That is not the normal path.
- It is not a sandbox. It binds to 127.0.0.1 by default and needs no API key locally. A
  non-loopback bind without a key is refused.

### Verification

| check | result | source |
| --- | --- | --- |
| Test suite after the HIP targets were removed | 62 of 63 pass | handoff 2026-11-26 |
| `poly_fattn_test` | all cases pass | handoff 2026-11-26 |
| `poly_sink_attend_test` | all cases pass | handoff 2026-11-26 |
| q4 flash prompt read | 1,964.5 t/s against 1,889.0 t/s | handoff 2026-11-26 |
| q4 flash difference | 3.9 percent, inside the 8.2 percent noise band | handoff 2026-11-26; `docs/BENCH.md` |
| Attention kernel, 1,024 rows at 30k depth | 14.85 ms against 256.68 ms | handoff 2026-11-26 |
| Inkling picture encode | `OK 256 16 16`, 2,359,316-byte record, 10.65 s on 8 threads | handoff 2026-11-26 |
| Inkling text turn after a picture | 38.6 tok/s | handoff 2026-11-26 |
| Smoke load of the current binary | 9.1 s, `q4_0 KV cache: 576 bytes a row` | handoff 2026-11-26 |
| Inkling prefill and decode | 932.9 t/s at 13,699 tokens, 41.5 tok/s | `docs/models/inkling2.md` |
| Picture time on a small machine | about 11 s on 8 threads, about 21 s on 2 free cores | `docs/models/inkling2.md` |
| Lab flag registry | 53 flags and 5 environment variables, 0 missing, 0 extra | handoff 2026-11-26 |
| Pascal build | 128 of 128 targets, only sm_61 cubins | handoff 2026-11-26 |
| Pascal runtime | PENDING | handoff 2026-11-26 |
| Standard workloads A and B | PENDING | `docs/BENCH.md` |
| Inkling flash default | PENDING, needs an A/B | handoff 2026-11-26 |

### Commit map

A proposed split for the changed tree. This is a plan, not a commit.

1. `engine: make q4_0 the default cache and add the q4 flash path`
   Paths: `src/hyper/`, `src/kernels/`, `include/strata/`, `CMakeLists.txt`,
   `cmake/hip_backend.cmake`.
2. `serve: keep the picture encoder on the CPU and off the model cores`
   Paths: `serve/`.
3. `tools: encode pictures from the projector and add the Inkling projector`
   Paths: `tools/vision/`.
4. `lab: build complete text and picture launchers from a folder`
   Paths: `launcher/`, `hyper_lab.bat`.
5. `docs: rewrite the pages for one engine and three families`
   Paths: `README.md`, `AGENTS.md`, `SECURITY.md`, `docs/`, `data/`.
6. `tools: retire the HIP build path and align the helper scripts`
   Paths: `tools/hip/`, `tools/qwen35/`.
