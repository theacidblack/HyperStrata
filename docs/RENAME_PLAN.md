# Rename plan: `strata`, `poly`, `PolyStrata` -> `hyper`, `HyperStrata`

Planning only. No source was changed to produce this page.

Measured on branch `dev` at commit `8a33bbdc2`, in `dev/`, with ripgrep 14.1.0 and
PowerShell. Every count below was produced by the command printed beside it.
`--glob '!build*'` drops the four build trees (`build/`, `build-hyper/`, `build-sm61/`,
`build-vision/`); those trees are output and are reconfigured anyway.

The tree is being edited by another session while this page was written, so a few counts move
by one or two. Each row carries the command that produces it; re-run the command before acting
on a number.

Two numbers in the brief do not match this tree, so they are pinned here:

- "414 files" that call themselves `strata`: measured 419 in the C/C++ source extensions
  (`rg -l -i 'strata' --glob '!build*' --glob '*.{c,cc,cpp,cu,cuh,h,hpp,inl}'`), 643 files of
  any kind (`rg -l -i 'strata' --glob '!build*'`).
- "1,904 `STRATA_*` env references": measured 1,905 in code files
  (`rg -o 'STRATA_' --glob '*.{cu,cpp,hpp,h,inl,cuh,py,ps1}'`), 2,275 in the whole tree
  (`rg -o 'STRATA_' --glob '!build*'`). The brief's count is the code-file count; docs and
  CMake add another 370.

## 0. Ground rules

1. One variable per commit. A commit that renames identifiers does not also change a target
   name or a string a parser reads.
2. The tree is dirty: `git status --porcelain | Measure-Object -Line` = 193 entries. The
   rename does not start until that work is committed or backed up, because every step below
   touches hundreds of files and a failed `git checkout --` would lose it.
3. Legacy code (`src/prefill`, `src/program`, `src/qwen35`, `tools/hip`) is renamed like the
   rest, but it is not compiled, so the build and `ctest` do not prove it. That is accepted:
   the alternative is two namespaces in one tree, which is the defect this plan removes.
4. `LICENSE` and `NOTICE` are not touched. `PolyStrata` there is a copyright holder, not a
   product string. See section 6.

## 1. Mapping table

### A. Header directory and includes

| old | new | count | measured by |
| --- | --- | --- | --- |
| `include/strata/` | `include/hyper/` | 150 files | `(Get-ChildItem -Recurse include\strata -File).Count` |
| `#include "strata/...` | `#include "hyper/...` | 600 lines, 282 files | `rg -n '\x22strata/' --glob '!build*'` and `rg -l` |
| `#include <strata/...` | none exist | 0 | `rg -n '<strata/' --glob '!build*'` |

Subdirectories under `include/strata/` that move: `artifact`, `core`, `hip_compat`, `hyper`,
`kernels`, `ngram`, `plan`, `platform`, `prefill`, `program`, `qwen35`, `spec`
(`rg -o '\x22strata/[a-z0-9_]+/' --glob '!build*' | % { ($_ -split ':')[-1] } | Sort-Object -Unique`).

Note: the include root is `include/` (`target_include_directories(... include)`), so
`include/strata/hyper/kernels.hpp` becomes `include/hyper/hyper/kernels.hpp`. That path is
correct but reads badly. Flattening it to `include/hyper/decode_kernels.hpp` is a later
change, not part of the mechanical commit.

### B. Namespaces

| old | new | count | measured by |
| --- | --- | --- | --- |
| `namespace strata` (all definition forms) | `namespace hyper` | 260 lines, 249 files | `rg -n '^\s*namespace\s+strata\b' --glob '!build*'` |
| `namespace strata::X {` | `namespace hyper::X {` | 253 lines | `rg -n '^\s*namespace\s+strata::' --glob '!build*'` |
| `namespace strata {` (block form) | `namespace hyper {` | 7 lines | `rg -n '^\s*namespace\s+strata\s*\{' --glob '!build*'` |
| `strata::X::Y` (3+ deep) | `hyper::X::Y` | 89 lines (e.g. `kernels::cpu`, `prefill::mmq::kq`) | `rg -n 'namespace\s+strata(?:::[A-Za-z0-9_]+){2,}' --glob '!build*'` |
| qualified use `strata::...` | `hyper::...` | 1,450 lines, 401 files | `rg -o '\bstrata::[A-Za-z0-9_:]+' --glob '!build*' \| Measure-Object -Line` |
| `using strata::X;` | `using hyper::X;` | 61 lines | `rg -n 'using\s+strata::' --glob '!build*'` |
| `using namespace strata::X;` | `using namespace hyper::X;` | 29 lines | `rg -n '^\s*using\s+namespace\s+strata' --glob '!build*'` |
| `using namespace strata;` | `using namespace hyper;` | 4 lines | `rg -n 'using namespace strata;' --glob '!build*'` |

Distinct sub-namespaces that change (`rg -o 'namespace\s+strata::[A-Za-z0-9_]+' | ... | Sort-Object -Unique`):
`aux_cpus`, `core`, `hip_compat`, `kernels`, `ngram`, `plan`, `platform`, `poly`, `prefill`,
`program`, `qwen35`, `spec`.

`namespace k = strata::kernels;` appears 41 times. The alias name (`k`, `K`, `cpu`, `mmq`,
`fused`, `o`, `ng`) stays; only the right-hand side changes.

### C. CMake targets and identity

| old | new | count | measured by |
| --- | --- | --- | --- |
| `project(strata VERSION 0.2.0 ...)` | `project(hyper ...)` | 1 | `rg -n 'project\(' CMakeLists.txt` |
| `STRATA_VERSION` macro | `HYPER_VERSION` | 1 definition, 8 uses | `rg -n 'STRATA_VERSION' --glob '!build*'` |
| `strata_warnings` (INTERFACE) | `hyper_warnings` | 1 | `rg -n 'add_library\(strata_' CMakeLists.txt` |
| `strata_artifact` (INTERFACE) | `hyper_artifact` | 1 | same |
| `strata_plan` (INTERFACE) | `hyper_plan` | 1 | same |
| `strata_core` (STATIC) | `hyper_core` | 1 | same |
| `strata_kernels` (STATIC) | `hyper_kernels` | 1 | same |
| `strata_spec` (STATIC) | `hyper_spec` | 1 | same |
| `strata_kernels_cpu` (STATIC) | `hyper_kernels_cpu` | 1 | same |
| `strata_gdn_mma` (STATIC) | `hyper_gdn_mma` | 1 | same |
| `strata_poly_mmq_mxfp4` (OBJECT) | `hyper_poly_mmq_mxfp4` | 1 | same |
| `strata_poly_mmq` (STATIC) | `hyper_poly_mmq` | 1 | same |
| `strata-gguf` (exe) | `hyper-gguf` | 1 | `rg -n 'add_executable\(strata-' CMakeLists.txt` |
| `strata-dequant` (exe) | `hyper-dequant` | 1 | same |
| `strata-plan` (exe) | `hyper-plan` | 1 | same |
| `strata-device` (exe) | `hyper-device` | 1 | same |
| `strata-pack` (documented, no sources yet) | `hyper-pack` | 1 comment | `rg -n 'strata-pack' --glob '!build*'` |
| `_strata_*` CMake variables | `_hyper_*` | 24 distinct names | `rg -o '\b_strata_[A-Za-z0-9_]+' CMakeLists.txt \| Sort-Object -Unique` |

Total `strata_*` token references in CMake: 15 names, 219 occurrences
(`rg -o '\bstrata_[A-Za-z0-9_]+' CMakeLists.txt | Measure-Object -Line`). Total `strata-*` names: 5.

The library `strata_poly_mmq` keeps its `poly` infix as `hyper_poly_mmq`: that `poly` names the
vendored llama.cpp poly-MMQ kernel family, not the retired namespace. Same for
`hyper_poly_mmq_mxfp4`. Everything else that starts `strata_` or `strata-` takes `hyper`.

### D. The `poly` generation

| old | new | count | measured by |
| --- | --- | --- | --- |
| `namespace strata::poly` | `namespace hyper` (segment dropped) | 28 blocks in 35 files | `rg -n '^\s*namespace\s+strata::poly' --glob '!build*'` |
| `strata::poly::X` / `poly::X` | `hyper::X` / `X` | 51 qualifier lines; 29 distinct symbols | `rg -o '\bpoly::[A-Za-z0-9_]+' --glob '!build*'` |
| `using strata::poly::X;` | `using hyper::X;` | part of the 61 `using strata::` lines | `rg -n 'using strata::poly' --glob '!build*'` |
| `using namespace strata::poly;` | `using namespace hyper;` | 7 lines | `rg -n 'using namespace strata::poly' --glob '!build*'` |
| `add_executable(poly_*)` | `add_executable(hyper_*)` | 20 targets | `rg -n 'add_executable\(\s*poly' CMakeLists.txt` |
| `add_test(NAME poly_*)` | `add_test(NAME hyper_*)` | 9 tests | `rg -n 'add_test\(NAME poly' CMakeLists.txt` |
| `target_* (poly_*)` references | `target_* (hyper_*)` | 75 `poly_` references | `rg -o '\bpoly_[A-Za-z0-9_]+' CMakeLists.txt \| Measure-Object -Line` |

The 29 symbols that move from `hyper::` (formerly `strata::poly`) are:
`axpy`, `cache_bias_help`, `CacheOptions`, `Conversations`, `cpu_expert_types_ok`,
`cpu_experts`, `CpuExpert`, `Engine`, `ExpertScales`, `GdnMmaControl`, `Guesses`, `Image`,
`kv_format_help`, `kv_only_q4_help`, `KvFmt`, `Mmq`, `most_likely`, `Options`, `rms_norm`,
`Spill`, `stage_copy_streaming`, `stage_copy_streaming_available`, `Stats`, `store_q8`,
`store_q8_at`, `sum_threads`, `swiglu_clamp`, `swiglu_clamp_rows`, `Workers`.

The 20 test/tool targets:
`poly_attend_test`, `poly_draft_cpu_bench`, `poly_draft_race_test`, `poly_expert_parity`,
`poly_fattn_test`, `poly_gdn_mma_control_test`, `poly_gdn_mma_policy_test`,
`poly_gdn_mma_state_test`, `poly_gdn_mma_test`, `poly_gemm_small_test`, `poly_guesses_test`,
`poly_kv_q8_test`, `poly_mmq_tiles_test`, `poly_mxfp4_test`, `poly_norm_q8_test`,
`poly_q35_scratch_arena_test`, `poly_route_test`, `poly_sink_attend_test`,
`poly_stream_stage_test`, `poly_workers_test`.

Rule for the sed: `\bstrata::poly::` -> `hyper::`, then `\bpoly::` -> `hyper::`,
`namespace strata::poly` -> `namespace hyper`, `using namespace strata::poly;` ->
`using namespace hyper;`. `poly::` is never a local namespace (`rg -n '^\s*namespace\s+poly\b'`
= 0) and never aliased (`rg -n 'namespace\s+poly\s*='` = 0), so the substitution is safe.

### E. Strings, CLI values and log prefixes

| old | new | count | measured by |
| --- | --- | --- | --- |
| `PolyStrata` | `HyperStrata` | 233 occurrences, 57 files | `rg -o 'PolyStrata' --glob '!build*' \| Measure-Object -Line` |
| `strata serve:` | `hyper serve:` | 25 lines, 10 files | `rg -o --fixed-strings 'strata serve' --glob '!build*'` |
| `strata mtp:` | `hyper mtp:` | 5 occurrences | `rg -o --fixed-strings 'strata mtp' --glob '!build*'` |
| other `strata <word>:` log prefixes | `hyper <word>:` | 53 occurrences | `rg -o 'strata [a-z]+:' src serve tools launcher --glob '!build*'` |
| `--engine strata` | `--engine hyper` | 9 lines, 8 files | `rg -n --fixed-strings -- '--engine strata' --glob '!build*'` |
| `choices=["mock", "strata"]` | `choices=["mock", "hyper"]` | 1 | `serve/server.py` argparse block (search `add_argument("--engine"`) |
| `strata-<model>.json` run-config name | `hyper-<model>.json` | 6 code sites | `serve/models.py:109,161`; `serve/proc.py:176`; `serve/runconfig.py:1,7` |
| `strata-vision` binary/tmp prefix | `hyper-vision` | 35 lines | `rg -n 'strata-(vision\|images\|prefix\|glm\|sycl\|device)' serve launcher --glob '!build*'` |

`PolyStrata` is already joined by `HyperStrata` (65 occurrences,
`rg -o 'HyperStrata' --glob '!build*'`), so the substitution is `PolyStrata` -> `HyperStrata`
only. A blanket `Strata` -> `HyperStrata` would produce `HyperHyperStrata` in the 65 places
that already say it.

### F. Environment flags

| form | count | measured by |
| --- | --- | --- |
| `STRATA_*` in code files | 1,905 | `rg -o 'STRATA_' --glob '*.{cu,cpp,hpp,h,inl,cuh,py,ps1}'` |
| `STRATA_*` in all files (no build) | 2,275 | `rg -o 'STRATA_' --glob '!build*'` |
| `STRATA_*` in `CMakeLists.txt` | 258 | `rg -o 'STRATA_' CMakeLists.txt \| Measure-Object -Line` |
| `STRATA_*` in Markdown | 78 | `rg -o 'STRATA_' --glob '*.md'` |
| distinct names in `src/` + `include/` | 383 | `rg -o 'STRATA_[A-Z0-9_]+' src include \| % { ($_ -split ':')[-1] } \| Sort-Object -Unique` |
| `getenv`-style reads of `STRATA_*` | 220 sites in 71 files | `rg -o '(getenv\|getenv_s\|_dupenv_s\|GetEnvironmentVariableA)\s*\(\s*\x22STRATA_' src include` |
| Python reads of `STRATA_*` | 50 | `rg -o '(os\.environ(\.get)?\|os\.getenv\|env\.get)\(' serve tools` filtered to `STRATA_` |
| `option(STRATA_*)` build switches | 14 | `rg -o 'option\(\s*STRATA_[A-Z0-9_]+' CMakeLists.txt \| Sort-Object -Unique` |
| `set(... CACHE ... STRATA_*)` | 10 | `rg -o '(set\|cmake_dependent_option)\(\s*STRATA_' CMakeLists.txt` |
| `target_compile_definitions(... STRATA_*)` | 7 lines | `rg -n 'target_compile_definitions\([^)]*STRATA_' CMakeLists.txt` |
| `STRATA_*` lines in the owner's saved run configs | 808 | `rg -o 'STRATA_[A-Z0-9_]+' ..\hyper-lab` (outside `dev/`, never committed) |

Three different things share the prefix and must not be treated as one:

1. Runtime flags: `getenv("STRATA_...")`. 220 C++ sites, 50 Python sites.
2. Build switches: `-DSTRATA_ENABLE_CUDA`, `-DSTRATA_PORTABLE`, `-DSTRATA_EXPERIMENTAL_SM60`,
   `-DSTRATA_BUILD_TESTS`, `-DSTRATA_GGML_DIR`, ... 14 options and 10 cache variables. These are
   the lab's and the user's build command line, not the engine's environment.
3. Compile definitions the CMake file sets itself: `STRATA_VERSION`, `STRATA_Q6K_EXPERTS`,
   `STRATA_EXPERIMENTAL_SM60`, `STRATA_ISA_FLOOR_*`, `STRATA_NATIVE_EXPERTS`,
   `STRATA_POLY_NVFP4`, `STRATA_POLY_GDN_MMA`, `STRATA_DEQUANT_SELFTEST`. Internal; renamed
   with the targets.

### Decision for runtime flags: (b) rename to `HYPER_*`, read the old name for one release

Justification:

- The owner's saved run configs hold 808 `STRATA_*` lines under `HyperStrata/hyper-lab/`,
  outside this repository. They cannot be rewritten by a commit. A hard rename (c) silently
  turns every saved tuning flag off.
- The lab's flag registry (`launcher/legacy/lab/flags.ps1`) names 5 flags, and the run-config writer
  emits `STRATA_GDN_MMA` (`launcher/legacy/lab/runconfig.ps1`, `launcher/legacy/lab/data.ps1`,
  `launcher/legacy/lab/tasks.ps1`). Configs written before the rename keep the old key; `runconfig.py`
  copies an unknown `env` block verbatim, so the old key survives a Settings save.
- Keeping the names forever (a) leaves `strata` as the documented developer surface after the
  product, the engine, the include root and every target say `hyper`. The goal is one name.
- (b) costs one small compatibility function per process boundary, removed in a later release.
  It does not change what the engine does when only the new name is set.

The exact implementation of (b) is in section 7. Build switches (`-DSTRATA_*`) take the
same treatment in CMake: accept the old cache name when the new one is undefined, and warn.

## 2. Ordered steps

Each step is one commit and leaves the tree buildable. A step is not started until the one
before it is verified.

### Step 0 - clean ground (no rename)

Commit or back up the 193 pending entries. Record the baseline: build, `ctest`, `pytest`,
`check_boundary`, launcher self test. Save the outputs; every later "no change" claim is
compared to them.

### Step 1 - headers and namespaces (lands alone)

One commit:

- `git mv include/strata include/hyper`
- Replace `#include "strata/` -> `#include "hyper/` (600 lines).
- `namespace strata` -> `namespace hyper`, `strata::` -> `hyper::`, `using strata::` ->
  `using hyper::`, `using namespace strata` -> `using namespace hyper`.
- Fold `strata::poly` into `hyper` with the rule in section 1D.
- Update comments in the touched files in the same pass; they are 1,450 `strata::` lines and
  leaving half of them is worse than moving them.

Why it can land alone: no target name, no binary name, no log string, no config key changes.
The compiler sees the whole tree at once, so a missed include or namespace fails the build,
never the runtime. Externally the tree is unchanged.

### Step 2 - CMake identity and target names (must be one commit)

One commit, because a partial target rename breaks `target_link_libraries` and the launcher's
`--target`:

- `project(strata ...)` -> `project(hyper ...)` and `STRATA_VERSION` -> `HYPER_VERSION`
  (`CMakeLists.txt:11-12`) together with the sites in each container's
  `src/hyper/arch/<family>/main.cpp`.
- 10 `strata_*` libraries -> `hyper_*`; 4 `strata-*` executables -> `hyper-*`;
  `strata-pack` in the comment -> `hyper-pack`; `_strata_*` variables -> `_hyper_*`.
- `tools/vision/strata_vision.cpp` output `strata-vision` -> `hyper-vision`.
- Same commit: `launcher/legacy/lab/engines.ps1:291` (`project\s*\(\s*strata\s+VERSION` becomes
  `hyper`), `:341` (accept only `hyper-vision.exe`), `launcher/legacy/hyper_lab.ps1:43`
  (`build\hyper-vision.exe`), and `tools/check_boundary.py` `LEGACY_TARGETS` /
  `LEGACY_MODULES` (see risk 7).
- Reconfigure from scratch. Old build trees keep stale target graphs and `STRATA_*` cache
  entries.

### Step 3 - test target names (lands alone)

One commit: 20 `poly_*` executables -> `hyper_*`, 9 `add_test(NAME poly_*)` -> `hyper_*`, and
the 75 `poly_` references in `CMakeLists.txt`. No source change, no link graph change, so a
`ctest -N` diff is the whole review.

### Step 4 - strings, CLI value, log prefixes (must be one commit)

One commit, because engine, server, launcher and tests parse each other's text:

- `PolyStrata` -> `HyperStrata` everywhere except `LICENSE` and `NOTICE` (233 -> about 4
  remaining, all legal).
- Engine prefix in each container's `src/hyper/arch/<family>/main.cpp` (`"strata serve: prompt ..."`) and every other
  `"strata <word>:"` -> `"hyper <word>:"`.
- `serve/engine_service.py:111` `ENGINE_REQUEST`, the `strata mtp:` reader in
  `serve/server.py`, `serve/server.py` `choices=["mock", "strata"]` and the
  `"--engine strata needs --config"` message.
- `launcher/legacy/lab/live.ps1:175` heat-row regex; `launcher/legacy/lab/tasks.ps1:616` `--engine strata`.
- Tests that hard-code the prefix: `serve/test_server.py`, `serve/test_monitor.py`,
  `serve/test_vram.py`, `tools/test_conversation_cache_disabled.py`,
  `tools/batch_interleave_test.py`, `tools/batch_groups_cache_test.py`.
- Docs that show the command line and the log line (`AGENTS.md`, `docs/ARCHITECTURE.md`,
  `docs/ENGINE.md`, `docs/LAUNCHERS.md`, `README.md`, `docs/BENCH.md`).

### Step 5 - config and temp-file names (must be one commit, dual-read for one release)

One commit:

- `serve/models.py:161` globs `strata-*.json`; `:109` strips `strata-` from the model id.
  Glob both `strata-*.json` and `hyper-*.json` for one release, and strip either prefix.
- `serve/proc.py:176`, `serve/runconfig.py:1,7` text.
- Temp prefixes `strata-images-`, `strata-vision-`, `strata-prefix-end`, and the
  `("hyper", "hyper", "strata-glm")` stem check in `serve/engine_service.py` -> `hyper-*`.
- `launcher/legacy/lab/migrate.ps1` keeps reading the old `PolyStrata-data` / `Strata-data` folders;
  `launcher/legacy/lab/runconfig.ps1` and `data.ps1` write `hyper-<model>.json` files.

### Step 6 - runtime flags (one commit, with the fallback)

Section 7. Rename the primary name to `HYPER_*`, add the two boundary readers, keep
`STRATA_*` as a fallback for one release. Rename the CMake switches with the cache alias in
the same commit, because the lab and docs build with `-DSTRATA_*`.

### Step 7 - tool file names and docs (last)

`tools/strata_bench.py`, `strata_mcp.py`, `strata_pack.py`, `strata_tokenizer.py`,
`tools/vision/strata_vision.cpp`, `tools/polystrata_names.py` and their `test_*` files.
Update every import and the launcher's `tools\strata_tokenizer.py` call
(`launcher/legacy/lab/tasks.ps1:613`). Then sweep docs and `CHANGELOG.md` for the new names, leaving
historical release notes as written.

## 3. Verification recipe

Common configure (fresh directory every step; never reuse `build-hyper`):

```powershell
cmake -S . -B build-rename -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DGGML_NATIVE=ON `
  -DCMAKE_CUDA_ARCHITECTURES=86
```

After step 6 the switches become `-DHYPER_ENABLE_CUDA=ON`; the old spelling must still configure
and print one deprecation line. `STRATA_PORTABLE` is not renamed: it is forced off and stays that
way, so there is nothing to migrate.

| step | gates |
| --- | --- |
| 0 | baseline build, `ctest --test-dir build-hyper -C Release`, `python -m pytest serve -q`, `python tools\check_boundary.py`, `powershell -File launcher\legacy\hyper_lab.ps1 -SelfTest`, `-FrameTest` |
| 1 | configure + `cmake --build build-rename --config Release --target hyper --parallel 6`; full `ctest`; `pytest serve -q`; `check_boundary`; lab `-SelfTest`; residue: `rg -n '\bstrata::' --glob '!build*'` = 0 and `rg -n '\x22strata/' --glob '!build*'` = 0 |
| 2 | fresh configure (the old cache is invalid); build `hyper`, `hyper-gguf`, `hyper-dequant`, `hyper-plan`, `hyper-device`, `hyper-vision`; `ctest`; `check_boundary`; `pytest serve -q`; lab `-SelfTest`; build the engine from the lab once (it invokes `--target hyper`) |
| 3 | `ctest -N` before/after: every `poly_*` name gone, same test count; full `ctest` |
| 4 | `pytest serve -q` (log parsers and engine-name tests); lab `-FrameTest`; one real run: the engine prints `hyper serve: prompt ...` and the lab's heat row fills from it |
| 5 | `pytest serve -q`; start one model from the lab with an old `strata-<model>.json` and one with a new `hyper-<model>.json`; the model list shows both |
| 6 | `pytest serve -q` including the new fallback test; run once with a config `env` of `STRATA_GDN_MMA=1` and once with `HYPER_GDN_MMA=1`; the engine log line that names the flag is identical; `ctest` |
| 7 | `pytest tools -q`; lab model start (the tokenizer task path changed); `check_boundary` |

`check_boundary.py` is part of every step; after step 2 it must still exit 0, which is only
true if its legacy labels were updated in that commit.

## 4. Collision check

| candidate | in the tree today | verdict |
| --- | --- | --- |
| `namespace hyper` | 0 (`rg -n '^\s*namespace\s+hyper\b' --glob '!build*'`) | free |
| `include/hyper/` | absent (`Test-Path include\hyper` = False) | free |
| `hyper_*` CMake target | 0 (`rg -o 'add_(library\|executable)\(\s*hyper_' CMakeLists.txt`) | free |
| `hyper-*` CMake name | 0; `hyper-connection` appears only in comments (`CMakeLists.txt:865,870,965`) | free |
| target named `hyper` | exists (`add_executable(hyper ...)`, `CMakeLists.txt:1595`) | keep; the new names are all `hyper_*`/`hyper-*`, so no clash |
| `hyper::` qualified use | 0 (`rg -n '\bhyper::[A-Za-z_]' --glob '!build*'`) | free |
| `hyper_*` identifiers | 3: `hyper_connection`, `hyper_connection_mixer`, `hyper_lab` | none is a target or namespace; no clash |
| `HYPER_*` environment | 1: `HYPER_MODELS` (`launcher/legacy/lab/data.ps1`) | no `HYPER_<suffix>` matches any `STRATA_<suffix>`; free |
| `HyperStrata` string | 65 occurrences | target of the rename; substitution must be `PolyStrata` only to avoid `HyperHyperStrata` |
| folded `strata::poly` names vs existing `hyper` root | 29 symbols; `rg -n '\b(struct\|class\|enum class)\s+(Stats\|Options\|Dev\|Layer\|Names\|Image\|Engine\|Mmq\|Shards\|Likeliest\|Workers\|Conversations\|Guesses\|Spill\|ExpertScales\|KvFmt\|Rope\|ScaledRows\|Kvq4\|Kvq8)\b' include/strata/artifact include/strata/core` finds none of them | 0 same-scope collisions |
| `poly::attend` vs `kernels::attend` | both exist, different namespaces | after fold: `hyper::attend` vs `hyper::kernels::attend`; no clash |
| `hyper_*_test` vs existing test names | 138 `add_test`, none starts `hyper_` | free |
| `hyper_gdn_mma_test` vs library `hyper_gdn_mma` | library exists | distinct targets; CMake allows both, but the names are one character apart: keep an eye on link lines |
| `include/hyper/hyper/` | created by the mechanical move | no filesystem clash; naming wart, follow-up |
| `PolyStrata` paths (`%APPDATA%\PolyStrata`, `PolyStrata-data`, firewall rule) | runtime identity | not a compile collision; needs the migration in step 5 / risk 6 |

No blocking collision found. Two naming warts to decide outside this plan:
`include/hyper/hyper/` and `hyper_gdn_mma` beside `hyper_gdn_mma_test`.

## 5. Risks

1. **Generated headers.** None: `rg -n 'configure_file' CMakeLists.txt` = 0 and no `*.in`
   template exists. The only injected name is `STRATA_VERSION` via
   `add_compile_definitions` (`CMakeLists.txt:12`), read in each container's
   `src/hyper/arch/<family>/main.cpp`. A stale build tree keeps the old definition; reconfigure
   fresh.
2. **`EXPORT`/`API` macros.** None: `rg -n 'define\s+STRATA_[A-Z_]*(API|EXPORT)'` = 0. No
   visibility macro or `.def` file to rename.
3. **String literals tests assert.** `serve/test_server.py:2106-2108` asserts
   `STRATA_GDN_MMA`; `serve/test_monitor.py`, `serve/test_vram.py`,
   `serve/test_conversation_cache_disabled.py` and two `tools/batch_*` tests assert
   `strata serve:`; `launcher/legacy/lab/live.ps1:175` parses that prefix. Rename the prefix without
   these and about 30 tests fail or the lab's heat row goes blank.
4. **Docs that name `strata`.** 25 Markdown files, 178 occurrences, 78 `STRATA_*`
   (`rg -l -i 'strata' --glob '*.md'`). `CHANGELOG.md`, `docs/RELEASE-v0.1.0.md`,
   `docs/RELEASE-v0.2.0.md` are history: leave them.
5. **The launcher's engine-row parsing.** `launcher/legacy/lab/engines.ps1:291` reads the version
   from `project(strata VERSION ...)`; `:341` accepts `hyper-vision.exe` or `strata-vision.exe`;
   `launcher/legacy/hyper_lab.ps1:43` still points at `build\strata-vision.exe`. All three are in
   step 2/4, not in the mechanical sed.
6. **Anything that writes `STRATA_` into a saved config.** `launcher/legacy/lab/runconfig.ps1` (the
   `$cfg.env = @{ STRATA_GDN_MMA = "1" }` default), `launcher/legacy/lab/data.ps1` (build and run
   config), `launcher/legacy/lab/tasks.ps1:618` (`Env = @{ STRATA_REQUEST_LINES = "1" }`), and
   `serve/runconfig.py:save()` which copies an unknown `env` block verbatim. This is why the
   fallback in step 6 is not optional.
7. **`check_boundary.py` uses "strata" to mean "legacy".** `LEGACY_MODULES` and
   `LEGACY_TARGETS` (`tools/check_boundary.py:50-61`) treat `strata_*` as the retired engine
   and `hyper` as the live one. After the rename that distinction disappears. The path rules
   (`src/prefill`, `src/program`, `src/qwen35`, `tools/hip`) must become the authority and the
   labels must be updated in step 2, or the gate stops meaning anything.
8. **Dirty tree.** Start the rename only after the legacy-removal commit lands. A rename on top
   of an uncommitted 500-file diff is unreviewable and any rollback is dangerous.
9. **CMake cache.** `build`, `build-hyper`, `build-sm61`, `build-vision` hold `STRATA_*` cache
   variables and the old target graph. Delete or reconfigure; do not `cmake --build` in them.
10. **Legacy, unbuilt code.** The removed engine trees (`src/program`, `src/qwen35`,
    `src/prefill` except `ggml_cuda_host.cu`, `tools/hip`) are gone. `include/strata/program` and
    `include/strata/prefill` remain because host and CUDA tests include them; they are renamed
    with those tests, not deleted blindly.
11. **`STRATA_` in the owner's saved configs.** The lab's saved run configs and settings still
    carry `STRATA_*`. They are not in the repository; a commit cannot fix them.
12. **Dockerfiles are already stale.** `Dockerfile:81` calls `setup.cmake_build(... "strata" ...)`
    and `setup.py` no longer exists. The rename must not hide that; either fix or delete the
    Docker path separately.
13. **Stale `__pycache__`.** `tools/__pycache__/strata_*.pyc` survive a file rename and make
    `rg`/glob checks look wrong. Clear caches before the residue greps.

## 6. What stays

| item | why |
| --- | --- |
| `PolyStrata` in `LICENSE:4` and `NOTICE:13-16` | copyright holder and project URL; legal text, not product branding |
| `strata`/`PolyStrata` in `CHANGELOG.md`, `docs/RELEASE-v0.1.0.md`, `docs/RELEASE-v0.2.0.md` | historical record of past releases |
| `hyper_lab.bat`, `launcher/legacy/hyper_lab.ps1`, `HYPER_MODELS` | already correct |
| model architecture names (`qwen35moe`, `flint`, `inkling2`) and the three registry rows | they name model families, not the product |
| `src/hyper/` | already `hyper` |
| the `poly` infix in `hyper_poly_mmq`, `hyper_poly_mmq_mxfp4` | names the vendored llama.cpp poly-MMQ kernel family; dropping it would misdescribe what the library compiles |
| `strata-sycl.sh` / `build-sycl-aot/strata` in `serve/config.py` | path inside a separate SYCL repository; this tree has no SYCL backend |
| third-party and vendored code (`ref/`, `packs/`, llama.cpp checkout) | not ours |
| KV defaults, context size, flags' behaviour | unchanged by this plan |

## 7. Exact implementation of (b)

### 7.1 New file `include/hyper/platform/env_compat.hpp`

```cpp
#pragma once
namespace hyper::env {
/// One release of compatibility: copy every STRATA_* in the environment to HYPER_* when the
/// new name is absent. Call once, first thing in main(), before any getenv().
void mirror_legacy();
}
```

### 7.2 New file `src/platform/env_compat.cpp`

```cpp
#include "hyper/platform/env_compat.hpp"
#include <cstdlib>
#include <cstring>
#include <string>
#ifdef _WIN32
#include <windows.h>
#endif

namespace hyper::env {
namespace {
constexpr char kOld[] = "STRATA_";
constexpr char kNew[] = "HYPER_";

void copy_one(const char* entry) {
    const char* eq = std::strchr(entry, '=');
    if (!eq) return;
    const size_t n = static_cast<size_t>(eq - entry);
    if (n < sizeof(kOld) - 1 || std::strncmp(entry, kOld, sizeof(kOld) - 1) != 0) return;
    std::string key = std::string(kNew) + (entry + sizeof(kOld) - 1);   // HYPER_<suffix>
    if (std::getenv(key.c_str()) != nullptr) return;                    // the new name wins
#ifdef _WIN32
    _putenv_s(key.c_str(), eq + 1);
#else
    setenv(key.c_str(), eq + 1, 0);
#endif
}
}  // namespace

void mirror_legacy() {
#ifdef _WIN32
    char* block = GetEnvironmentStringsA();
    if (!block) return;
    for (const char* p = block; *p; p += std::strlen(p) + 1) copy_one(p);
    FreeEnvironmentStringsA(block);
#else
    extern char** environ;
    for (char** e = environ; e && *e; ++e) copy_one(*e);
#endif
}
}  // namespace hyper::env
```

### 7.3 One call site

each container's `src/hyper/arch/<family>/main.cpp`, first line of `int main(int argc, char** argv)`:

```cpp
hyper::env::mirror_legacy();
```

`CMakeLists.txt`: add `src/platform/env_compat.cpp` to the `hyper_core` source list
(`add_library(hyper_core STATIC ...)`, currently `CMakeLists.txt:330`).

The mirror runs before any `getenv`: every `STRATA_*` read in this tree sits inside a function
(`rg -n '^static.*getenv\|^const.*getenv' src include` finds only function-local
declarations), so there is no static-initialization ordering hazard.

### 7.4 Server side

`serve/config.py:307 child_env`, after the `cfg["env"]` loop:

```python
for k, v in list(env.items()):                  # compat: a saved config still says STRATA_*
    if k.startswith("STRATA_"):
        env.setdefault("HYPER_" + k[len("STRATA_"):], v)
```

`serve/proc.py`, the module that owns `_timeout_env` and `_int_env`, gains one helper:

```python
def env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get("HYPER_" + name)
    return os.environ.get("STRATA_" + name) if v is None else v
```

`_timeout_env`, `_int_env`, and the 8 direct `os.environ.get("STRATA_...")` sites in
`serve/server.py` (`STRATA_MEMORY_DEBUG`, `STRATA_DEBUG` twice, `STRATA_MAX_BODY_MIB`,
`STRATA_HTTP_BACKLOG`, `STRATA_REPLICA_START`, `STRATA_API_KEY`, `STRATA_ALLOWED_HOSTS`) call
it with the suffix only.

### 7.5 Every file (b) touches

Mechanical rename of the read/write name, no logic change:

- C++ (71 files, the `rg -l 'getenv|_dupenv_s|GetEnvironmentVariable' src include` set):
  `include/hyper/core/{coupled_draft,dma_batch,emulate,pinned_ring,sm75_series,spec_prob}.hpp`,
  `include/hyper/hip_compat/cuda_runtime.h`, `src/core/{conversation_file,conversation_file_test,device,pinned}.cpp`,
  the per-container copies under `src/hyper/arch/<family>/` (`engine.cpp`, `main.cpp`,
  `<family>.cpp`, `spill.cpp`), and the root `src/hyper/{gdn_mma_control,gdn_mma_control_test,
  kernels,mmq,mmq_nvfp4_halves}.cpp`,
  `src/kernels/cpu/{expert,expert_layout,iq_avx1,iq_avx2,iq_avx2_parity,iq_avx512,native_expert,nvfp4_avx2,nvfp4_avx512,nvfp4_avx512_parity,pool,q2_avx1,q2_avx2}.cpp`,
  `src/kernels/cuda/{dequant_bf16,fused_gr,gr,iq_kernels,native_bf16,native_mmvq,native_rope,qsa_decode_attn,qsa_prompt_attn,qsa_scores_gfx1100_test,qsa_select,router_top10,s2_expert_grouped,sampler,shared_expert,verify_kernels}.cu`,
  `src/kernels/{expdec_bench,fused_gr_bench,gr_parity,mmvf_rows_parity,mmvq_il_parity,mmvq_multi_parity,native_expert_parity,nvfp4_decode_bench,pdl_parity,ple_parity,qsa_prompt_attn_parity,qsa_rows_bench,qsa_scores_gfx1100_parity,qsa_select_bench,qsa_slots_parity,route_resident_parity,sampler_parity}.cpp`,
  `src/platform/{direct_file,memory}.cpp`.
- Python (7 modules): `serve/config.py`, `serve/server.py`, `serve/proc.py`,
  `serve/cache_drop.py`, `serve/frontend.py`, `serve/mcp.py`, `serve/images.py`,
  `serve/telemetry.py`.
- Launcher (5): `launcher/legacy/lab/flags.ps1`, `launcher/legacy/lab/runconfig.ps1`,
  `launcher/legacy/lab/data.ps1`, `launcher/legacy/lab/tasks.ps1`, `launcher/legacy/lab/archs.ps1` (comment).
- Tests: `serve/test_server.py` (asserts `STRATA_GDN_MMA`), `serve/test_parallel.py`,
  `serve/test_mcp.py`, `serve/test_images.py`, `serve/test_frontend.py`,
  `serve/test_detok.py`, `serve/test_inkling.py`, `serve/test_request_hardening.py`,
  `tools/{batch_groups_cache_test,batch_test,cancel_park_test,early_close_test,mtp_fetch,quant_quality,quantscope,serve_load,session_pressure_test,stop_resend_test,strata_bench,strata_mcp,test_calibrate,test_docker_entrypoint,test_effort_end_args,test_fattn_sync,test_gdn_mma_sync,test_strata_bench,test_strata_mcp,test_strata_tokenizer}.py`.
- CMake: `CMakeLists.txt` (win check for each `option(STRATA_*)` / cache name, the 7
  compile definitions, and the new source).
- New: `include/hyper/platform/env_compat.hpp`, `src/platform/env_compat.cpp`.

CMake alias for build switches (repeat per option, or one helper macro near the top):

```cmake
if(DEFINED STRATA_ENABLE_CUDA AND NOT DEFINED HYPER_ENABLE_CUDA)
  set(HYPER_ENABLE_CUDA "${STRATA_ENABLE_CUDA}" CACHE BOOL "deprecated: use HYPER_ENABLE_CUDA")
  message(DEPRECATION "-DSTRATA_ENABLE_CUDA is now -DHYPER_ENABLE_CUDA")
endif()
option(HYPER_ENABLE_CUDA "..." OFF)
```

### 7.6 Removal

The fallback is deleted in the next release: remove `mirror_legacy()` and its call, the
`setdefault` loop in `child_env`, the `env()` old-name branch, the CMake `if(DEFINED STRATA_*)`
blocks, and the `STRATA_*` rows in `launcher/legacy/lab/flags.ps1`. The deletion is a one-commit
change with no data migration left to do.
