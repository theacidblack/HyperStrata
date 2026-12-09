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

## Where a test lives

Every test is in `tests/`, sorted by the fact it protects. The four engines each own a realm:
`tests/engines/{qwen4,qwen35,inkling2,flint}/` holds that engine's host gates, quant rows, MMQ
tiles and model arithmetic, in the same subfolder names the engine itself uses. A `manual/`
or `tools/` file inside a realm is a diagnostic a person runs with a model and a card: it
is not built and is not part of the suite. The shared lanes keep their own realms: `kernels/`,
`platform/`, `spec/`, `ngram/`, `artifact/`, `shell/` and `oracle/`.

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
| `speed/hold_quota_test.cpp` | the RAM hold asks for the whole outside-VRAM set plus the floor, never the free RAM: about 17.3 GiB on the reference rig, not 5.9 |
| `speed/qwen4_profile_test.cpp` | the Qwen4 prefill profile never arms itself, names every stage, and its report adds the top-level buckets to the device span and never charges a host stall to the card |
| `prod/docs_contract_test.py` | every lane is documented with its toolkit window, and a dropped lane is not offered again |
| `prod/repo_hygiene_test.py` | no local path, no binary blob, no unregistered compiled test, no dead test file |
| `core/qwen4_gdn_math_test.cpp` | Qwen4's gated delta net gate is sigmoid, not Qwen3.6's silu, through the exact composition the unit runs |
| `core/qwen4_gdn_pair_test.cu` | Qwen4's beta|alpha projection from one several-matrix launch equals two native_mmvq launches bit for bit, for Q4_K, Q6_K and Q8_0 at 1, 4, 8 and 16 rows, and refuses a row past the slot list (needs a card, skips 77) |
| `core/qwen4_block_batch_test.cpp` | Qwen4 block 40's batched attention is wired for n rows through one `block_attend()` path, `--batch-mtp` is no longer refused, and no batched guess is advertised before the engine hook can batch one |
| `core/qwen4_block_batch_test.cu` | Qwen4 block 40's attention over 3 rows equals 3 one-row launches at the same positions, row for row, dense and through the sparse mask (needs a card, skips 77) |
| `core/qwen4_ple_block_batch_test.cpp` | Qwen4's PLE block over a chunk equals the one-row-per-call chain bit for bit, and issues 6 launches a chunk, not 6 a row (needs a card, skips 77) |
| `core/qwen4_qsa_score_test.cpp` | Qwen4's indexer score kernel equals the rule's 128-thread tree sum bit for bit and pads past-complete blocks with -INFINITY (needs a card, skips 77) |
| `core/qwen4_window_halves_test.py` | a Qwen4 window goes through the layers together, never in halves: the unit refuses `window_halves()`, the engine asks it before picking a way, and the other three units keep the default |
| `core/qwen4_router_ahead_test.py` | `HYPER_QWEN4_ROUTER_AHEAD` is refused at load by name: layer L's router input is built after L's own attention, so no layer can be scored a step early without changing the routing; the in-order fence and the one scores buffer are unchanged |
| `core/qwen4_tail_fuse_test.py` | Qwen4's layer tail fuses its write-back and the next block's grouped norm into one `hc_combine_norm_q8` launch, the head consumes the fused xh/q8 image, and `HYPER_QWEN4_TAIL_FUSE=0` restores the pair; the fused-equals-unfused bit law at 1 and 8 rows is `qwen4_hc_fused_test.cu` |
| `core/qwen4_idx_fmt_test.py` | the QSA indexer cache storage is selectable and q4_0 by default: the format-aware layout, the three widths, the unit-owned knob and the flag, and the other three units not knowing it |
| `core/qwen4_qsa_rotate_test.py` | the QSA indexer rotates each raw key before its quantiser, un-rotates the pooled mean before the norm, rotates the pooled key after the RoPE and rotates the query once before the score loop, through the one shared Hadamard; `HYPER_QWEN4_IDX_ROTATE=0` is the no-transform control |
| `core/qwen4_kv_rotate_test.py` | Qwen4 stores K, V and Q in the Hadamard basis when `--kv-rotate` is on: K in the fused `head_norm_rope`, V in the fused store, the gate un-rotating the output, and the other arches keeping their own wiring |
| `core/qwen4_ple_prefetch_test.py` | the sampled token's PLE rows are queued before the block's guesses through `Engine::prefetch_token()`, the rest of the verify window through `Engine::prefetch_window()` in `ple_apply()`'s order (a lookup window too), Qwen4 answers both with the table's async pool, and the other three units keep the no-op default |
| `core/qwen4_replay_test.cpp` | which Qwen4 layers have their launches recorded and replayed - GDN and (now) attention, never block 1, never the host-selecting QSA modes - and that the rule is wired to `Layer::fixed` with an attention recording banded by `room()` |
| `core/qwen4_replay_at_test.cu` | every Qwen4 step that reads a position reads it from the card: the indexer's store/pool/query/score/select and the mask and flash attention give the same bytes from `at` as from the host's own (needs a card, skips 77) |
| `core/cpu_pin_list_test.cpp` | `--cpu-threads` and its deprecated alias `--cpu-cores` read a logical processor count, list and ranges, fold duplicates, and refuse an empty value or a processor the process may not use |
| `core/workers_pipeline_test.cpp` | the CPU experts' pool: `post()` returns while its batch is still running, `join()` waits for every task, a chain runs one stage strictly after another, and `run()` still blocks |
| `core/stage_plan_test.cpp` | the expert staging path's host plan: a RAM-pool expert is two host copies with the change on (three in the `HYPER_STAGE_AB=0` arm and for a mapped expert), every copy stays inside its chunk with no overlap, one expert moves its gate, up and down exactly once, the fill is 4 to 8 threads, and a kept round is the same layer's same expert set |
| `core/dev_log_test.cpp` | the developer metrics line (`HYPER_DEV_LOG`) keeps its exact key order and rounding, folds a value that carries a space, and is off for unset/`0`/`false` and on only for `1`/`on`/`true` |
| `core/halves_policy_test.cpp` | `HYPER_WINDOW_HALVES` is read by value (`=0` is off), and an arch that refuses the window's two halves cannot be forced into them |
| `core/dev_steps_test.cpp` | the decode step histogram (`HYPER_DEV_LOG`) keeps its p50/p90/p99, its worst step and its above-twice-the-median count |
| `core/qwen4_prefill_rules_test.cpp` | a Qwen4 prefill call sizes its dense attention row chunk from this call's positions (never below 1 or above the cap) and its QSA score launch from the call's own complete blocks, and the PLE flag reaches the replay rule while the dead GDN scratch is gone |
| `core/read_policy_test.cpp` | a multi-stream prompt read takes the grouped path instead of the two-call host ring, and `HYPER_PREFILL_HOST_RESIDUAL` forces the old path |
| `core/cache_policy_test.cpp` | the conversation cache's answer-end checkpoint defaults on, and only an explicit false value turns it off |
| `core/env_policy_test.cpp` | a default-on arm is on unless the value says off, and the router fence uses it |
| `core/dev_env_test.cpp` | the startup storybook (`DEV_ENV`) keeps its fixed key order, folds a value that carries a space, prints `unknown` for a card or a build stamp it could not read, collects only set `HYPER_*` variables sorted, and obeys the same `HYPER_DEV_LOG` gate |
| `cuda/stage_dma_test.cu` | the same plan through real pinned-to-card copies: a kept round copies nothing, a call's copies stay inside the chunk, and every staged byte is the expert's own gate, up and down (needs a card, skips 77) |
| `compiled/gpu_lane_test` | the lane table's own laws (`tests/core/gpu_lane_test.cpp`) |
| `compiled/cuda_arch_test` | SASS and PTX compatibility across lanes |
| `compiled/qwen4_activation_matrix_test` | the conduction activation wiring: one push a pass, one loop line, the `HYPER_QWEN4_ACTIVATION=0` control arm, and depth seeding on the next request (no card) |
| `compiled/qwen4_layer_complete_test` | the `HYPER_EXPERT_LAYER_COMPLETE` arm admits whole layers only, spare stays below one layer, and shrink never drops a whole layer (no card) |
| `compiled/qwen4_dense_chunk_test` | the dense attention score budget yields 512-row chunks, a 1024-row call is 2 launches not 128, and a forced max-context span stays inside the buffer (no card) |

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
4. Compiled: register it with `hyper_add_suite_test` in `CMakeLists.txt` and list it in
   `tests/run/hyper-tests.ps1` and `tests/run/hyper-tests.sh`.
5. Add one line to the catalogue above.
6. `tests/run/precommit.ps1` must be clean.
