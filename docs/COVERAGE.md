# Coverage

Status of this fork, on this rig, for the models it ships for. Written 2026-11-25.

## One engine

Qwen3.6 (qwen35moe), Flint (flint) and Inkling-2 (inkling2_loop) are served by **one** binary,
`build-poly/Release/hyper.exe`. It is compiled from this tree with `STRATA_PORTABLE=OFF`, `GGML_NATIVE=ON`,
no LTO, and `CMAKE_CUDA_ARCHITECTURES=86-real` on the reference machine. The file used to be called
`strata-poly.exe`; the server accepts both names, and the engine's own log lines still say `strata-poly:`.
A second build directory is not needed: every family switch lives in this binary.

The owner's runs are recorded in [BENCH.md](BENCH.md). This file says what is supported and what has a number;
that file holds the numbers as they arrive.

Two rules for this file:

1. A cell is a number only when this fork ran it here, with the date. Otherwise it says PENDING.
2. Upstream PolyStrata's docs are not evidence for this fork. This tree changed the Inkling engine, the Qwen
   path and the KV cache; a number from another tree is a question, not an answer.

Target machine: 8 GB NVIDIA card, 32 GB RAM. That is the smallest PC that runs a Q4_K_M model well.

## The models this fork covers

The files this fork ships for. All of them are on this rig and all of them run; the table says which also have
a recorded number.

| model | files | arch | q4_0 KV | MTP | pictures | status |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | `UD-Q4_K_M` (21.1 GB) | qwen35moe | yes | nextn | yes | measured, numbers below |
| | `UD-Q5_K_M` (25.2 GB) | qwen35moe | yes | nextn | yes | runs, no number recorded |
| | `UD-Q6_K` (27.3 GB) | qwen35moe | yes | nextn | yes | runs, no number recorded |
| Cyber-Tiel Coder 35B-A3B | `MTP-UD-Q4_K_M` (21.0 GB) | qwen35moe | yes | draft block | yes | measured, numbers below |
| | `UD-Q5_K_XL` (25.1 GB) | qwen35moe | yes | draft block | yes | runs, no number recorded |
| Flint 40B-A2.5B | `UD-Q4_K_XL` (23.3 GB) | flint | yes | none | no file | measured on the older tree |
| Inkling-2-Mini | `UD-Q4_K_M` (15.5 GB) | inkling2_loop | yes, only format | DSpark drafter | yes | measured on the current build |

Pictures come from each model's mmproj file: `mmproj-Q8_0` for Qwen and Cyber-Tiel, `mmproj-BF16` for Inkling.
Flint has no mmproj file here.

`--kv q4_0` is allowed for `qwen35moe`, `clover_moe`, `flint` and `inkling2_loop` only
(`src/poly/engine.cpp:1670-1674`). Anything else runs, but not inside the 8 GB budget.

## What this fork has measured here

| model | date | what ran | result |
| --- | --- | --- | --- |
| Inkling-2-Mini UD-Q4_K_M | 2026-11-24 | no-draft, 13,699-token prompt, q4_0 | prefill 932.9 tok/s, decode 41.5 tok/s, 1049 experts |
| Inkling-2-Mini UD-Q4_K_M | 2026-11-24 | picture + 13k prompt, CPU encoder | read 851.8 tok/s, description correct |
| Inkling-2-Mini UD-Q4_K_M | 2026-11-24 | DSpark drafter | acceptance 63.2%, decode equal to no-draft, 126 fewer experts |
| Qwen3.6 UD-Q4_K_M | 2026-11-24 | q4_0 KV, 131072 context | decode 39 to 41 tok/s, prefill 604 tok/s at 2k and about 760 at 13k |
| Qwen3.6 UD-Q4_K_M, pictures | 2026-11-23 | 85k-token conversation with a picture | decode 57 to 62 tok/s, drafts 163 of 177 accepted |
| Cyber-Tiel UD-Q4_K_M, pictures | 2026-11-23 | 48k-token conversation with a picture | decode 74 to 77 tok/s, drafts 180 of 227 accepted |
| Flint UD-Q4_K_XL | 2026-11-18 | 131072 context, older tree | decode 56 to 57 tok/s; not rerun on this tree |

The Qwen and Flint rows come from this workspace's run records; the Inkling rows are from the runs of
2026-11-24 and are the only ones taken on the current engine.

## Test matrix to close the gaps

One row per model file. One run each, temperature 0, the archived 13k prompt, `--kv q4_0`, context 131072.

| gate | what passes | how it is read |
| --- | --- | --- |
| load | the file loads and the arch is chosen by the GGUF metadata | the load line names the arch and the expert count |
| prefill | first read, 13k tokens, no cache | `prompt N tokens ... read in X ms (Y tok/s)` |
| decode | 200 tokens after the read | `generated in X ms (Y tok/s)` |
| KV | q4_0 only | the engine refuses any other format for these families |
| MTP | the model's own head, no `--draft-model` | the done line shows drafts accepted |
| memory | 8 GB card does not spill | `N of M routed experts in VRAM`, no system-RAM fallback warning |
| pictures | only where an mmproj exists | the reply describes a known test picture |

Status per file against that matrix:

| file | load | prefill | decode | MTP | pictures |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6 UD-Q4_K_M | older tree | older tree | older tree | older tree | measured 2026-11-23 |
| Cyber-Tiel UD-Q4_K_M | older tree | older tree | older tree | older tree | measured 2026-11-23 |
| Flint UD-Q4_K_XL | older tree | older tree | older tree | n/a | n/a, no file |
| Inkling-2-Mini UD-Q4_K_M | measured | measured | measured | drafter measured, no gain | measured |

"Older tree" means a run before the 2026-11-24 engine changes (the picture read path and `sees()`); those files
need one run each on the current build before their row is current.

## Hardware, as this build stands

| arch | cards | in a build | measured by this fork |
| --- | --- | --- | --- |
| sm_75 | RTX 20 | release target, the floor (`CMakeLists.txt:192-197`) | no |
| sm_86 | RTX 30 | release target | yes, this rig |
| sm_89 | RTX 40 | release target | no |
| sm_120 | RTX 50 | release target, and the build default (`CMakeLists.txt:175-177`) | no |
| sm_80, sm_90, sm_100/103 | A100, H100, B200 | sm_80 in the release list; the others not targeted | no |

A build with no flags targets sm_120 only. A user on a 20, 30 or 40 series must pass his own arch, or the engine
stops at start with "this engine has no code for <GPU>" (`src/program/generate.cpp:5394-5398`).

CPU: release floor is AVX2 + FMA + F16C (`src/kernels/cpu/expert_layout.cpp:110-142`); AVX-512 and AVX-VNNI are
used when present. Apple Silicon uses the Metal build in `metal/`; Flint and Inkling are not in its family list,
and q4_0 KV on Metal is unchecked.

## Pending owner tests

One run per file per workload, recorded in [BENCH.md](BENCH.md): the RTS build with the Pi agent at 128k, the
codebase discovery at 128k, and the same discovery at 262k for the files that need it.

| model | files to run |
| --- | --- |
| Qwen3.6-35B-A3B | UD-Q4_K_M, UD-Q5_K_M, UD-Q6_K |
| Cyber-Tiel Coder | MTP-UD-Q4_K_M, UD-Q5_K_XL |
| Flint 40B-A2.5B | UD-Q4_K_XL |
| Inkling-2-Mini | UD-Q4_K_M |

## Not covered, stated plainly

- No automated test runs any of this. Every number above came from a manual run, by the owner or by this
  session, recorded in the workspace run history.
- Qwen3.6, Cyber-Tiel and Flint were measured before the 2026-11-24 engine changes; only Inkling was run on the
  current build.
- Q5_K_M, Q5_K_XL and Q6_K run, but no speed is recorded for them here.
- Flint has no picture file, so the pictures column cannot apply to it.
- sm_75, sm_89, sm_120 and every non-86 card: unmeasured here.
