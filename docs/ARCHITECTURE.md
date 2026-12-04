# Architecture

Two readers use this page.

- The owner: how HyperStrata is organised, and why, without reading the tree.
- An agent: where a change belongs, and where it must not go.

The rules are in the arch registry and in this page; there is no separate policy file. This page
maps them to the tree.

## Status: experimental

The engine core is experimental. The architecture below is the current shape, not a stable
interface.

- Flags, run-config fields and environment names may change between builds. There is no
  compatibility guarantee between builds of this experimental engine.
- Performance belongs to one binary and one arch. It is never carried across a build or another
  family.
- Four arches are supported and named in one registry per layer. Anything else is refused.
- The pages under [ENGINE_UNITS.md](ENGINE_UNITS.md) and [RENAME_PLAN.md](RENAME_PLAN.md) describe
  planned work and say so. Do not read them as current structure.
- The definition of "works" is the verification matrix for that arch, not a feature list.

## What runs

Three programs, one entry point.

- The lab. `hyper_lab.bat` on Windows and `hyper_lab.sh` on Linux both start
  `launcher/legacy/hyper_lab.ps1`, which loads `launcher/legacy/lab/*.ps1`. One set of screens, one build path.
  It is a PowerShell terminal UI: it reads the card, builds the engine, scans models, writes run
  configs, starts the server and shows speed and heat.
- The server. `serve/server.py` is one Python process. It lets a client speak the OpenAI API or
  the Anthropic API on `127.0.0.1`.
- The engine. `src/hyper` builds one C++/CUDA binary, `hyper.exe`. It reads a GGUF file and runs
  prefill, decode, attention, routed experts and the KV cache with its own kernels.

The lab builds one target: `cmake --build ... --target hyper` (`launcher/legacy/lab/buildenv.ps1`).
Nothing else is built for a user.

The engine runs four model arches. Each is a unit with its own files.

The target layout is one directory per arch, and the move is planned in
`RAW/plan/qwen4-2026-12-04/MODULARIZE.md`. Until it lands the units share one directory, and the
isolation rules below are enforced by file ownership and the boundary check.

```
src/hyper/
  arch/qwen35/   arch/flint/   arch/inkling2/   arch/qwen4/
  core/          host, registry, shared kernels, platform, vision, protocol
```

Each arch directory holds its unit, its kernels, its KV and loader code, its flags and constants,
and its tests, and builds as its own target inside `hyper.exe`. Shared files name an arch only in
the registry row. No god files: one responsibility per file, split in the same change that adds the
second one. The server and the lab hold one row per arch and no per-arch logic.

| family | GGUF arch | alias | unit files |
| --- | --- | --- | --- |
| Qwen3.6 | `qwen35moe` | `clover_moe`; family names `qwen36`, `tiel36` | `src/hyper/qwen35.cpp`, `qwen35.hpp` |
| Flint | `flint` | - | `src/hyper/flint.cpp`, `flint.hpp` |
| Inkling 2 | `inkling2` | `inkling2_loop` (the same family's 24-layer loop layout) | `src/hyper/inkling2.cpp`, `inkling2.hpp`, `inkling2.cu`, `inkling2_kernels.hpp` |
| Qwen4 | `qwen4exp` | family name `qwen4` | `src/hyper/qwen4.cpp`, `qwen4.hpp`, `qwen4_hc.cu`, `qwen4_ple.cpp`, `qwen4_qsa.cpp` |

`src/hyper` also holds the host: `main.cpp` (CLI, config, serve loop) and `engine.cpp` /
`engine.hpp` (load, expert cache, KV, staging, decode). The host picks a unit and calls it.

`qwen36` and `tiel36` are family and preset names. The GGUF arch for both is `qwen35moe`.
`inkling2` and `inkling2_loop` are one family in two layouts. The loop layout is an Inkling 2
feature: no other family has a repeated core, and the engine has no general loop mechanism - the
knowledge lives inside the Inkling 2 unit. The engine registers both strings
and maps both to the Inkling 2 unit (`src/hyper/engine.cpp` line 1940), the server maps both to the
`inkling2` family (`serve/archs.py` line 16), and `src/hyper/inkling2.cpp` reads both layouts
(`root_layout_`, line 63). The loop file declares `block_count` as its physical layer count and
carries `loop.start`, `loop.end`, `loop.count` and `loop.gate_rank`; the root file declares
`block_count` as the cache-slot count. A loop core wider than two blocks, a varying pass count or a
`block_count` that disagrees with those keys is refused at load (`inkling2.cpp` lines 127-136). The
legacy lab refuses the `inkling2_loop` string by owner decision
(`launcher/legacy/lab/archs.ps1` line 150); the new lab scans and launches it.

The same rule covers any future family-specific feature. A feature belongs to the family that
declares it in its own GGUF: a fine-tune of that family inherits the feature unchanged, and a
different family that happens to have a similar idea gets its own unit rather than a shared switch.
So a Qwen4 fine-tune that carried a loop would be Qwen4 code, not a reason to generalise the
Inkling 2 loop; and a model family we have no unit for stays refused with a true reason, whatever
its features are. Dense-only families are not supported at all: the four units above are sparse
mixture-of-experts models, and the engine has no dense path.

## The map

| directory | owns | may not | lines (files) |
| --- | --- | --- | ---: |
| `src/hyper` | the host and the four arch units | branch on an arch outside the registry; include another unit's header; keep arch policy in `engine.cpp` | 29,134 (55) |
| `src/kernels` | CUDA (`cuda/`) and CPU (`cpu/`) primitives | know which arch is running | 58,891 (150) |
| `src/core` | device, pinned memory, CUDA graph, weights, layout, and the conversation store (`conversation_memory.cpp`, `conversation_file.cpp`) | hold arch policy | 4,706 (13) |
| `src/spec` | suffix drafter, controller, draft policy | read an arch name | 663 (7) |
| `src/artifact` | a standalone GGUF reader and dequant tool, and the reader tests; the live reader is header-only in `include` | hold arch policy | 310 (3) |
| `src/ngram` | the PLE n-gram table reader (model weights) | know an arch | 1,089 (2) |
| `src/platform` | memory and direct file I/O | know an arch | 684 (3) |
| `src/plan` | one small tool target (`strata-plan`) | link into `hyper` | 71 (1) |
| `src/prefill` | one file, `ggml_cuda_host.cu`: the host symbols llama.cpp's MMQ kernels call | hold model logic | 133 (1) |
| `include` | public headers, including the GGUF reader and kernels | declare arch policy | 15,993 (150) |
| `serve` | the Python server: APIs, chat template, parsers, engine process, vision process | carry an arch list outside `serve/archs.py` | 30,502 (94) |
| `launcher` | the lab: pages, keys, build, model scan, run configs | carry an arch list outside `launcher/legacy/lab/archs.ps1` and `presets.json` | 18,237 (39) |
| `tools` | support tools: tokenizer pack, the vision delta, the boundary check | be linked into the engine | 19,600 (105) |
| `tests` | engine C++ tests not owned by a source folder | run a model | 7,362 (42) |
| `docs` | these pages | - | - |

Counts measured at write time, source files only, with:

```powershell
Get-ChildItem <area> -Recurse -File -Include *.cpp,*.hpp,*.h,*.cu,*.cuh,*.py,*.ps1 |
  Get-Content | Measure-Object -Line
```

`src/hyper` is the engine, but not all of it is a unit. The host files are `main.cpp`,
`engine.cpp` and `engine.hpp`. The four units are the table above. `cpu_experts.cpp`,
`kernels.cu`, `mmq.cu`, `fattn.cu`, `spill.cpp` and `stage_copy.hpp` are shared services and
kernels, not arch files.

The engine's declared sources are in `CMakeLists.txt` under `add_executable(hyper ...)`:
`main.cpp`, `engine.cpp`, `qwen35.cpp`, `flint.cpp`, `inkling2.cpp`, `inkling2.cu`,
`cpu_experts.cpp`, `kernels.cu`, `spill.cpp`, `src/core/conversation_memory.cpp`,
`src/core/conversation_file.cpp`. It links `strata_poly_mmq`, `strata_kernels`, `strata_spec`,
`ggml-cpu` and `ggml-base`.

## The run

A keypress in the lab to a token on the wire.

1. `launcher/legacy/hyper_lab.ps1` runs the UI in `launcher/legacy/lab/`. A key is read and dispatched by
   `Handle-Key` in `launcher/legacy/lab/input.ps1`.
2. `Enter` on the Launchers page calls the start task in `launcher/legacy/lab/tasks.ps1`.
3. `launcher/legacy/lab/runconfig.ps1` writes one run config: engine path, args, cwd, tokenizer pack,
   model, mmproj, arch.
4. If the model has no tokenizer pack, `tools/strata_tokenizer.py` reads the GGUF and writes one.
5. The task starts `python serve/server.py --engine strata --config <run config> --port <port>`.
6. `serve/server.py` reads the config, resolves the arch through `serve/archs.py`, and renders
   the prompt with `serve/frontend.py` and `serve/chat_template.jinja`.
7. `serve/engine_service.py` starts `hyper.exe --serve` with the model, context, threads, batch
   and KV flag. It keeps that one process resident.
8. `src/hyper/main.cpp` parses the flags. `src/hyper/engine.cpp` reads `general.architecture`
   from the GGUF with the reader in `include/strata/artifact/gguf_reader.hpp` (included by
   `src/hyper/runtime.hpp`), finds the family in the registry, and builds that unit.
9. The unit loads its weights and runs read and decode. The shared kernels in `src/kernels` and
   `src/hyper/kernels.cu` do the math. The KV cache is allocated by `engine.cpp`.
10. The engine reads `GEN` lines on stdin and writes `T` token lines on stdout.
11. The server turns tokens into text, thinking and tool calls, and streams them to the client
    over the OpenAI or Anthropic API.

A picture takes one more stage: for a model with an mmproj, the server starts
`strata-vision` (`tools/vision/strata_vision.cpp`) and sends the engine rows of embeddings.

## Why it looks like this

**One binary, four isolated units.** One `hyper.exe` means one build, one clock and one
same-binary A/B for a speed claim. Each arch is a self-contained unit behind one interface. A
change inside one unit cannot move another arch. That isolation is the support model: a bug is
one family's bug, and a fix for one family is not allowed to reach into another.

Isolation stops at the primitives. A unit change is isolated; a change in `src/kernels`,
`src/platform`, the GGUF reader, the conversation store or the serve protocol is shared risk. It
must be measured on all four arches, not only the one that motivated it. Claim isolation for
the unit; treat the shared layer as shared.

**Shared primitives only.** Kernels, platform, the GGUF reader, the conversation store and the
protocol carry no arch branch. If shared code needs to know which arch is running for anything
other than the registry lookup, that knowledge belongs in the unit. The reason is the other
half of the same fact: shared code that branches on an arch makes every family pay for every
other family's special case.

**One registry per layer.** Each arch has exactly one row per layer:

| layer | file | table |
| --- | --- | --- |
| engine (C++) | `src/hyper/engine.cpp` | `Family`, `FamilyDesc kFamilies[]`, `ArchName kArchNames[]`, `find_arch` |
| server (Python) | `serve/archs.py` | `FAMILIES`, `ALIASES`, `resolve()`, `CALL_FORMATS`, `FAMILY_MODEL_NAMES` |
| lab (PowerShell) | `launcher/legacy/lab/archs.ps1` | `$script:ArchTable`, `Get-ArchRow`, `Test-KnownArch` |
| presets | `launcher/presets.json` | four rows: `qwen36`, `flint`, `inkling2`, `qwen4` |

A second `if (name == "...")` on an arch in shared code is a defect. The registry is the only
place shared code learns an arch's name, flags or defaults. The C++ table also carries the KV
formats each family can read: `qwen35moe`, `flint`, `inkling2` and `qwen4exp` allow q4_0, q8_0 and fp16.

The procedure for adding a family, with the row it needs in each registry and the checks that
must pass, is in [PORTING.md](PORTING.md).

The registration points are mapped, not enforced everywhere. The boundary check still reports one
isolation finding, `launcher/legacy/lab/runconfig.ps1:370`, where a sample expert-profile fixture carries
the literal `model-arch flint`. It is test data, not a live branch, but the check cannot tell the
two apart; the unit-split work removes it.

**Copies removed.** The engine used to carry copies of upstream code. The llama.cpp `mtmd`
vision copy, about 13,500 lines, is now a 171-line delta applied by
`tools/vision/Add-Inkling2v.ps1`. The vendored ggml header is gone: `CMakeLists.txt` fetches the
pinned llama.cpp commit (or takes a local checkout) and uses its ggml; there is no copy in this
repository. A copy drifts from the upstream it was taken from. A delta or a fetch does not.

**Legacy removed.** The old `strata` engine (`src/program/generate.cpp`), the separate Qwen3.6
engine (`src/qwen35`), the old prefill lane, the old core engine files, `tools/hip` and
`tools/qwen35` are gone from the tree and from `CMakeLists.txt`. `src/prefill` now holds one
file, `ggml_cuda_host.cu`, which the live `strata_poly_mmq` target compiles; it is the one
allowed exception. `src/core` keeps the device, memory, graph, weights and layout files the
shipped path uses, the conversation store, and their tests; the composed layer of the old
engine is gone. One engine is easier to keep true than two.

**The boundary check.** `tools/check_boundary.py` is a text scan that keeps the live path and
the legacy tree apart. It reads the `hyper` target chain in `CMakeLists.txt` and the include
closure of its sources, so a written dependency is found even when no compiler runs. It is a
gate, not a proof: it finds a written module name or arch name, not a link error.

## Per arch today

"Implemented and tested" means the path exists and a test or a recorded run covers it. Vision is
stated only as the tree supports it.

| capability | Qwen3.6 | Flint | Inkling 2 |
| --- | --- | --- | --- |
| text | yes | yes | yes |
| tools | yes, `<function=...>` format | yes, `glm` call format | yes, `inkling` segment format |
| thinking | yes, `<think>` stream | yes, `<think>` stream | yes, role and thinking tags |
| streaming | yes | yes | yes |
| OpenAI API | yes | yes | yes |
| Anthropic API | yes | yes | yes |
| KV cache | q4_0 default; q8_0 and fp16 opt-in | q4_0 default; q8_0 and fp16 opt-in | q4_0 default; q8_0 and fp16 opt-in |
| MTP / drafter | own nextn head (Cyber-Tiel: own draft block), on | none | DSpark present, off in this fork |
| context | 131072 | 131072 | 131072 |
| pictures | yes, Qwen3VL projector | no projector, text only | yes, `mmproj-BF16` with the `inkling2v` projector |

The tool-call formats are in `serve/archs.py` (`CALL_FORMATS`) and parsed in `serve/frontend.py`.
The KV formats are in the C++ registry. The MTP state is in the C++ unit and the lab row
(`launcher/legacy/lab/archs.ps1`, field `Mtp`). Pictures: the server starts `strata-vision` only when
the run config names an mmproj; Flint's config has none.

Inkling 2 pictures need the projector patched into the llama.cpp checkout first:

```
tools/vision/Add-Inkling2v.ps1 -LlamaDir <checkout>
```

Run it before that build. The pictures build in `launcher/legacy/lab/tasks.ps1` applies it.

## What is checked

| gate | command | what it protects |
| --- | --- | --- |
| server | `python -m pytest serve -q` | the template, the parsers, streaming, tools, pictures, the APIs, the engine process, recovery |
| engine | `ctest --test-dir build-hyper -C Release` (only with the test tree) | kernel parity per family, KV formats, GGUF reading; this source tree ships without `tests/` and `bench/micro`, so the list is empty here |
| lab self-check | `powershell -File launcher/legacy/hyper_lab.ps1 -SelfTest` | the detected card, CPU and RAM, the model catalog, and that the engine file exists |
| lab keys | `... -KeyTest` | the real key handlers leave no stray state |
| lab frames | `... -FrameTest` | 1000 seeded workflows; every frame fits its layout width |
| lab loop | `... -LoopTest` | the real event loop, with a fake key list and a captured console |
| lab heat | `... -HeatTest` | the expert heat map fits its frame |
| lab fuzz | `... -FuzzTest` | 1000 seeded interactions through the real handlers and screens, process actions stubbed |
| boundary | `python tools/check_boundary.py` | live path and legacy tree apart; the three registries agree; files over 600 lines |

The boundary check, read at write time: no live-path violation, one isolation finding (the sample
profile above), 26 warnings off the live path (comments, tests, fixtures), and 71 source files
over 600 lines by its own counter, so the command exits 1. A clean run exits 0; exit 1 is a
live-path or isolation violation; exit 2 means `--root` is not this repository.

The engine `ctest` list is the one in `CMakeLists.txt`: there are 142 `add_test` calls.
`STRATA_BUILD_TESTS` turns that list on only when `tests/CMakeLists.txt` and `bench/micro` are in
the tree, and this source tree ships without either, so a clean configure here registers none of
them and `ctest` runs nothing. Until the test tree is back, an engine change is checked by
loading one model of each family and by `hyper --help` against the lab's flag registry; a speed
claim still needs a same-binary A/B on the same prompt and config. This page does not add a gate.

## What is still planned

These are PLANNED. None is done. The tree today is the shape above.

1. **Unit split, stages 1 to 6.** `docs/ENGINE_UNITS.md` measures the current `engine.cpp` and
   gives six stages: move the cache-bias router rule into `Qwen35`; give `read()` a plan instead
   of an Inkling 2 body; move the block-of-guesses policy into `Qwen35`; move the tuning tables;
   make the physical split into `host/`, `shared/` and `arch/<name>/` with per-arch tests; then
   shrink the base and delete dead surface. Each stage is one complete job with a clean rebuild
   and `ctest`. No stage has started: there are no `host/`, `shared/` or `arch/` directories and
   no `ReadPlan`, `Tuning` or `router_weights` in the engine.
2. **One-name migration.** `docs/RENAME_PLAN.md` holds the plan; no stage of it has started.
   Until it lands, the names are the ones in the registries above.
3. **Server and lab file splits.** `serve/server.py` (4,968 lines), `serve/engine_service.py`
   (1,915) and `serve/frontend.py` (1,629), and the larger lab files, are over the 600-line
   reason line. Splitting them by role is planned; there is no stage list yet.

The measured sizes of the files named here, at write time:

| file | lines |
| --- | ---: |
| `src/hyper/engine.cpp` | 7,180 |
| `src/hyper/engine.hpp` | 1,192 |
| `src/hyper/qwen35.cpp` | 930 |
| `src/hyper/flint.cpp` | 557 |
| `src/hyper/inkling2.cpp` | 1,180 |
| `src/hyper/inkling2.cu` | 1,835 |
| `src/hyper/main.cpp` | 2,077 |
| `serve/server.py` | 4,968 |
| `serve/frontend.py` | 1,629 |
| `serve/archs.py` | 95 |
| `launcher/legacy/lab/archs.ps1` | 277 |

Counted with `(Get-Content <file> | Measure-Object -Line).Lines`.
