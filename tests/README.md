# tests

The repository's own safety net: fast, machine-free checks over the three engines, the three
layers that describe them, every compute lane and every CPU floor.  Nothing here needs a GPU, a
model file, a network or a running server.

Read [AGENTS.md](AGENTS.md) before adding a test.

## Run it

```bat
tests\run\hyper-tests.ps1              the fast suite, one line a test
tests\run\hyper-tests.ps1 -List        the catalogue
tests\run\hyper-tests.ps1 -Filter gpu  one folder or one name
tests\run\hyper-tests.ps1 -Menu        pick a folder
tests\run\hyper-tests.ps1 -Precommit   the suite plus the repository checks
tests\run\hyper-tests.ps1 -Full        build the compiled tests first
```

On Linux or macOS: `tests/run/hyper-tests.sh`, with the same flags (`-l`, `-p`, a folder name).

The precommit entry point is `tests/run/precommit.ps1` (`-Quick` for a tree that is not built) and
`tests/run/precommit.sh`.  It exits non-zero on a failed test, a local path, a staged binary, a
trailing-whitespace diff, or a test file CMake never builds.

A compiled test can also be run by `ctest -C Release -L suite`.

## Catalogue

| test | law |
| --- | --- |
| `gpu/lane_occupancy_test.cpp` | how many blocks of a given size and register count each lane holds; 8.0's 163 KiB and 2048 threads are not 8.6's 99 KiB and 1536 |
| `gpu/lane_matrix_test.py` | the engine, lab and docs tables list the same twelve lanes, cards, families and toolkit windows |
| `quality/kv_footprint_test.cpp` | the attention cache by format and context; 576/1088/2048 bytes a row, 792/1496/2816 MiB at 128K |
| `quality/quant_roundtrip_test.cpp` | q4_0 and q8_0 stay inside their step, a zero block never divides by zero, the clip is where it should be |
| `quality/numerics_test.cpp` | softmax subtracts its max, a half accumulator overflows at 128K, bf16 is exact, a denormal scale survives |
| `overload/capacity_guard_test.cpp` | the fit matrix per card and format, and an overload is refused with the numbers, never a smaller context |
| `edge/tdr_budget_test.cpp` | one launch at the shipped read batch clears the Windows watchdog on every lane, and four times that batch would not on Pascal |
| `edge/config_edge_test.ps1` | the lab reads `0.95` under de-DE and fr-FR, rejects `0,95`, and finds a lane from a compute capability |
| `edge/gguf_corrupt_test.py` | empty, bad magic, v2, truncated and empty-bodied GGUF files are refused by name |
| `isa/isa_floor_test.py` | the four CPU floors, the CMake switch, the define, the probe cap and the reported string agree |
| `arch/registry_parity_test.py` | the three families have one row each in engine, server and lab, with the same arch strings, KV formats and picture support |
| `arch/inkling2_loop_layout_test.py` | `inkling2_loop` is registered, resolved and read as the Inkling 2 loop layout, and ARCHITECTURE.md says so |
| `arch/vision_registry_test.cpp` | which architectures accept `--mmproj`, which refuse it by name, and that no projector leaves every text path unchanged |
| `speed/perf_model_test.py` | a speed target sits under the card's memory ceiling; the q8_0/q4_0 ratio is the level ratio |
| `prod/docs_contract_test.py` | every lane is documented with its toolkit window, and a dropped lane is not offered again |
| `prod/repo_hygiene_test.py` | no local path, no binary blob, no unregistered compiled test, no dead test file |
| `core/qwen4_gdn_math_test.cpp` | Qwen4's gated delta net gate is sigmoid, not Qwen3.6's silu, through the exact composition the unit runs |
| `compiled/gpu_lane_test` | the lane table's own laws (`src/core/gpu_lane_test.cpp`) |
| `compiled/cuda_arch_test` | SASS and PTX compatibility across lanes |

About 30,000 assertions run in under four seconds.

## What is covered, by kind

| kind | where |
| --- | --- |
| correctness | quant round trip, numerics, KV geometry, registry parity |
| quality | quant error bounds, softmax stability, bf16 exactness, denormal handling |
| speed | memory ceiling per lane, cache traffic at 128K, the q8_0/q4_0 ratio |
| bugs / regression | every law above is a bug that was fixed or a trap that was found |
| overload | the capacity matrix, the refusal path, GB10's shared pool |
| edge cases | corrupt GGUF, foreign locale, maximum context, the watchdog budget |
| production | docs drift, dead tests, local paths, staged binaries |

## Adding a test

1. Pick the folder by the fact.
2. Name it `<subject>_test.<ext>`; the panel discovers it.
3. Use `tests/lib/check.hpp` (C++) or `tests/lib/suite.py` (Python).
4. Compiled: register it with `strata_add_suite_test` in `CMakeLists.txt` and list it in
   `tests/run/hyper-tests.ps1` and `tests/run/hyper-tests.sh`.
5. Add one line to the catalogue above.
6. `tests/run/precommit.ps1` must be clean.
