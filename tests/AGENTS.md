# rules for tests/

This folder is the repository's own safety net.  It answers one question: if this tree is changed
tonight, what breaks tomorrow?  It covers the three engines (`qwen35`, `flint`, `inkling2`), Qwen4,
the three layers that describe them (engine, server, lab), every compute lane a build can target,
and every CPU instruction floor.

**Tests are source code.** They are written, reviewed and shipped with the tree exactly like the
engine, the server and the lab. They are not scratch files, not local notes and not a private
harness. A model unit's test is part of that unit's deliverable, so anyone reading the repo can see
what the engine promises and how that promise is checked. Ship every test to the repo; a test that
only exists on one PC is a claim nobody can verify. Duplication is fine, a hidden test is not.

**Every test lives here.** One home: `tests/`, sorted by the fact it protects (the folder map
below), never left beside the code it exercises and never in a scratch folder. An engine's test
lives under `tests/engines/<engine>/`, beside its siblings, not inside the engine folder: the
engine ships code, this folder ships the proof. A test that needs a card, a driver, a real signal
or a subprocess still lives here; it is marked, labelled `hardware` and returns 77 without its
hardware. It is not exiled for needing hardware.

Read this before adding a file.  Then run `tests/run/hyper-tests.ps1 -List`.

## What a test in this folder is

- **Fast.** Two seconds is the ceiling in the fast lane; most are under 100 ms.  A slow test is
  marked, not moved out of this folder.
- **Machine-free by default.** The fast lane takes no GPU, no model file, no network, no server, no
  driver and no registry.  A test that needs a card is a hardware test: it stays in this folder,
  carries the `hardware` label, names the card it needs and skips with 77 when the card is absent.
- **Deterministic.** A fixed seed, no wall clock, no random ordering, no dependence on the host's
  locale or CPU.  Two runs on two machines must give the same answer.
- **One law per file.** The file name says what it protects: `lane_occupancy_test`,
  `registry_parity_test`, `tdr_budget_test`.  A file with a vague name is split.
- **Self-reporting.** It prints `name: N checks` and exits 0, or prints every `FAIL` line and exits
  1.  Nothing else on stdout matters.
- **Independent.** It reads source files or includes headers; it never runs another test, a build
  or a script that changes state.

## Folder map

| folder | what it protects |
| --- | --- |
| `core/` | the host core's laws: conversation store, KV geometry, batch finish, the dev policy arms |
| `engines/<engine>/` | one engine's own laws, by its own modules: `host/` gates, `kernels/` quant rows and MMQ tiles, `model/` arithmetic. `manual/` and `tools/` hold diagnostics a person runs with a model and a card; they are not suite tests |
| `kernels/` | the shared kernel lanes: CPU pool and expert paths, dequant, the GDN MMA policy, the gfx1100 parity lane |
| `platform/` | memory, partial mapping and UTF-8 path handling |
| `spec/` | the draft policy, the controller and the suffix drafter |
| `ngram/` | the PLE reader |
| `artifact/` | the GGUF reader |
| `shell/` | the host dispatch table |
| `oracle/` | the shared quant and attention oracle the engines are compared against |
| `cuda/` | a shared kernel lane against its reference, and the batch/parity laws that need a card |
| `gpu/` | the lane table: limits per compute capability, occupancy, and the three written copies of the table |
| `isa/` | the four CPU floors, from the CMake switch to the string the engine prints |
| `arch/` | the three model families, row by row, across engine, server and lab |
| `quality/` | cache geometry and numeric correctness: quantisation error, softmax, fp16 range, bf16, denormals |
| `speed/` | the memory arithmetic behind a speed target; never a measured number |
| `overload/` | capacity, the refusal path, and the unified-memory lane |
| `edge/` | malformed input, foreign locale, and the Windows watchdog budget |
| `prod/` | what must never ship: local paths, binaries, dead tests, and the docs drifting from the code |
| `lib/` | the shared harnesses (`check.hpp`, `lane_sim.hpp`, `suite.py`); no tests here |
| `run/` | the control panel and the precommit entry points; no tests here |

## Languages

Use the weakest one that can see the fact.

- **C++** when the test must include a header or compile an engine rule (`gpu_lane.hpp`,
  `device.hpp`).  Link only what the law needs; `src/core/gpu_lane.cpp` is enough for a lane test.
- **Python** when the fact lives in more than one file or is text (registry parity, docs contract,
  a CMake switch, a corrupted GGUF).
- **PowerShell** only for the lab's own functions, dot-sourced from `launcher/legacy/lab/`.

## Simulating a card

A lane test never asks a driver.  `tests/lib/lane_sim.hpp` turns the lane table into the arithmetic a
driver uses: blocks by threads, by registers, by shared memory.  If a law needs a fact the table
does not carry, add the fact to `GpuLane` with a source, then use it.  Do not hardcode a number in a
test that the table should own.

## What must not be asserted here

- A measured speed.  This folder checks that a target is *possible* against bandwidth; the number
  itself comes only from an engine log line.
- A model's answer.  That is a live run with a real file.
- A vendor driver's behaviour.  The lane table records what the documents say; the mirror is
  checked by `lane_matrix_test`, not by running a card.

A hardware test may still assert correctness: a batched kernel against its row-at-a-time reference,
or a device selection against the host oracle, with the same bytes in and out. That is a law of the
engine, not a measurement, so it belongs here with the `hardware` label.

## Adding a test

1. Pick the folder by the fact, not by the file it came from.
2. Name it `<subject>_test.<ext>` so the panel discovers it.
3. Use the shared harness (`tests/lib/check.hpp` or `tests/lib/suite.py`).
4. A compiled test is registered in `CMakeLists.txt` with `hyper_add_suite_test(...)` and added to
   `$compiled` in `tests/run/hyper-tests.ps1` and `compiled=(...)` in `hyper-tests.sh`.
5. Run `tests/run/precommit.ps1`.  It fails on an unregistered test file, a local path, a binary,
   a CRLF diff problem, or a docs drift.
6. Update the catalogue in `README.md` with one line.

## Rules that hold everywhere

- One fact, one owner.  A lane limit lives in `gpu_lane.hpp`; a family lives in the three registry
  rows; a cache size lives in the engine and in `docs/ENGINE.md`.  A test compares copies, never
  creates a fourth.
- The other arches stay untouched.  A test for one family must pass without editing another's rows
  or tests.
- No fixture over 1 KiB.  Synthetic bytes are built in the test, in a temp folder, and removed.
- No path from the author's disk.  A test that needs a file builds it under the session temp folder.
- The suite is part of a change, not an afterthought: a new refusal, a new flag or a new lane lands
  with the test that would have caught its absence.
