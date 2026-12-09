# FILES

Inventory of `src/hyper/arch/qwen4`, from a listing on 2026-12-09 after the T4
runtime split and the module splits (engine, model, command line, QSA, expert
policy, expert brain, PLE sub-readers, host KV tier, disk tier, net-load, kernel
groups). Every path below exists in this folder; the counts come from that
listing.

Totals: **238 files**. That is 226 code files plus 11 Markdown documents and
`BUILD.txt`.

| kind | count |
| --- | ---: |
| `.cpp` | 78 |
| `.cu` | 23 |
| `.hpp` | 119 |
| `.cuh` | 6 |
| Markdown (`.md`) | 11 |
| `BUILD.txt` | 1 |
| total | 238 |

Of the 226 code files: **101 compiled sources** (78 C++ and 23 CUDA) and **125
headers** (119 `.hpp` and 6 `.cuh`). Every code file is compiled: the former
8-line `attention/qwen4_qsa.cu` pointer was deleted, and the QSA device bodies
live in `attention/qsa/` (`pool.cu`, `score.cu`, `select.cu`, `cache.cu`).

Line counts below are from the same listing. The engine sources are under active
edit by other workers, so a line count is a snapshot, not a contract; byte totals
are not listed because they drift the same way. Each file's own banner carries its
role; this page is the inventory of paths, sizes by line, and module.

## Module map

| module | files | compiled |
| --- | ---: | ---: |
| root (interface, `BUILD.txt`, documents) | 13 | 0 |
| `runtime/` root | 17 | 4 |
| `runtime/cli/` | 7 | 5 |
| `runtime/engine/` | 7 | 7 |
| `runtime/engine/experts/` | 5 | 5 |
| `runtime/engine/load/` | 4 | 4 |
| `runtime/net_load/` | 23 | 11 |
| `model/` | 12 | 7 |
| `hyper_connections/` | 4 | 2 |
| `ple/` | 5 | 2 |
| `ple/reader/`, `ple/block/`, `ple/prefetch/` | 1 each | 1 each |
| `attention/` | 8 | 3 |
| `attention/qsa/` | 8 | 6 |
| `gdn/` | 2 | 1 |
| `experts/` | 9 | 2 |
| `experts/policy/` | 8 | 4 |
| `experts/brain/` | 10 | 5 |
| `drafter/` | 6 | 3 |
| `kernels/misc/` | 11 | 2 |
| `kernels/gdn/` | 5 | 1 |
| `kernels/mmq/` | 5 | 3 |
| `kernels/native/` | 2 | 1 |
| `kernels/iq/` | 2 | 1 |
| `kernels/verify/` | 2 | 1 |
| `cache/` | 4 | 1 |
| `cache/kv_host/` | 16 | 8 |
| `cache/disk/` | 10 | 5 |
| `platform/` | 6 | 3 |
| `vision/` | 4 | 1 |
| `core/` | 15 | 0 (headers) |
| `artifact/` | 3 | 0 (headers) |
| `spec/` | 2 | 0 (headers) |
| `shell/` | 1 | 0 (header) |

There is no `CMakeLists.txt` in this folder: the parent builds the engine as the
`hyper_qwen4` library from the generated wrappers in
`src/hyper/shell/gen/qwen4/`, and `BUILD.txt` is the authoritative source list.

There is no `fattn*` file here. `kernels/mmq/mmq.hpp` is the full MMQ facade, not
a forwarding stub.

## Root (13)

| file | lines |
| --- | ---: |
| `qwen4.hpp` | 378 |
| `BUILD.txt` | 109 |
| `AGENTS.md` | 300 |
| `ARCHITECTURE.md` | 254 |
| `BENCH.md` | 62 |
| `FILES.md` | - |
| `GAP.md` | 74 |
| `ISOLATION.md` | 83 |
| `MODEL.md` | 277 |
| `PROVENANCE.md` | 100 |
| `README.md` | 139 |
| `SUPPORT.md` | 109 |
| `TODO.md` | 535 |

## runtime/ root (17)

| file | lines |
| --- | ---: |
| `engine.cpp` | 527 |
| `engine.hpp` | 1502 |
| `runtime.hpp` | 176 |
| `main_cli_env.hpp` | 86 |
| `cpu_pin_list.hpp` | 136 |
| `env_policy.hpp` | 23 |
| `halves_policy.hpp` | 32 |
| `read_policy.hpp` | 22 |
| `draft_sync.hpp` | 23 |
| `router_ahead.hpp` | 36 |
| `dev_env.cpp` | 450 |
| `dev_env.hpp` | 122 |
| `dev_log.cpp` | 167 |
| `dev_log.hpp` | 126 |
| `dev_steps.cpp` | 41 |
| `dev_steps.hpp` | 20 |
| `subsystem_log.hpp` | 39 |

## runtime/cli/ (7)

The command line, split out of the old `runtime/main.cpp` (T4), then split again
into the run, the serve loop and the session.

| file | lines |
| --- | ---: |
| `main.cpp` | 900 |
| `serve.cpp` | 805 |
| `session.cpp` | 432 |
| `session.hpp` | 467 |
| `args.cpp` | 294 |
| `env.cpp` | 114 |
| `cli.hpp` | 54 |

## runtime/engine/ (7)

The split of the old 9,435-line `runtime/engine.cpp`. The 527-line core in
`runtime/` and these seven files are all compiled; two of them are split again
into `experts/` and `load/` below.

| file | lines |
| --- | ---: |
| `load.cpp` | 1061 |
| `prompt.cpp` | 844 |
| `decode.cpp` | 949 |
| `experts.cpp` | 453 |
| `stage.cpp` | 276 |
| `kv.cpp` | 537 |
| `graphs.cpp` | 623 |

## runtime/engine/experts/ (5)

| file | lines |
| --- | ---: |
| `cache_size.cpp` | 729 |
| `moe.cpp` | 678 |
| `pool.cpp` | 805 |
| `residency.cpp` | 892 |
| `rows.cpp` | 629 |

## runtime/engine/load/ (4)

| file | lines |
| --- | ---: |
| `alloc.cpp` | 726 |
| `experts_fill.cpp` | 587 |
| `profile.cpp` | 454 |
| `weights.cpp` | 779 |

## runtime/net_load/ (23)

The AUTO memory policy, the class table, the balancer, the batch sizes, the
transfer scheduler, the arbiter, the fit/solver/probe/traffic arithmetic and the
report.

| file | lines |
| --- | ---: |
| `classes.cpp` | 244 |
| `classes.hpp` | 145 |
| `policy.cpp` | 186 |
| `policy.hpp` | 56 |
| `balancer.cpp` | 421 |
| `balancer.hpp` | 149 |
| `batch.cpp` | 66 |
| `batch.hpp` | 64 |
| `report.cpp` | 151 |
| `report.hpp` | 27 |
| `schedule.cpp` | 270 |
| `schedule.hpp` | 172 |
| `schedule_glue.hpp` | 22 |
| `arbiter.cpp` | 168 |
| `arbiter.hpp` | 103 |
| `fit.cpp` | 213 |
| `fit.hpp` | 50 |
| `probe.cpp` | 184 |
| `probe.hpp` | 80 |
| `solver.cpp` | 271 |
| `solver.hpp` | 120 |
| `traffic.cpp` | 233 |
| `traffic.hpp` | 135 |

## model/ (12)

The unit itself, now split by path. `qwen4.cpp` keeps the geometry and the trunk
loop; `loader.cpp`, `attend.cpp`, `attend_store.cpp`, `block.cpp` and `mtp.cpp`
carry the named paths.

| file | lines |
| --- | ---: |
| `qwen4.cpp` | 855 |
| `loader.cpp` | 397 |
| `attend.cpp` | 612 |
| `attend_store.cpp` | 350 |
| `block.cpp` | 333 |
| `mtp.cpp` | 153 |
| `qwen4_layout.hpp` | 746 |
| `qwen4_math.hpp` | 47 |
| `qwen4_meta.hpp` | 141 |
| `qwen4_profile.cpp` | 258 |
| `qwen4_profile.hpp` | 354 |
| `qwen4_replay.hpp` | 34 |

## hyper_connections/ (4)

| file | lines |
| --- | ---: |
| `qwen4_hc.cu` | 389 |
| `qwen4_hc.hpp` | 360 |
| `qwen4_hc2.cu` | 276 |
| `qwen4_hc2.hpp` | 44 |

## ple/ (5)

| file | lines |
| --- | ---: |
| `qwen4_ple.cpp` | 85 |
| `qwen4_ple.hpp` | 341 |
| `qwen4_ple_block.cu` | 289 |
| `qwen4_ple_block.hpp` | 171 |
| `qwen4_ple_impl.hpp` | 174 |

## ple/reader/, ple/block/, ple/prefetch/ (1 each)

| file | lines |
| --- | ---: |
| `reader/qwen4_ple_reader.cpp` | 856 |
| `block/qwen4_ple_block.cpp` | 363 |
| `prefetch/qwen4_ple_prefetch.cpp` | 417 |

## attention/ (8)

| file | lines |
| --- | ---: |
| `qwen4_attend_mask.cu` | 166 |
| `qwen4_attend_mask.hpp` | 155 |
| `qwen4_attend_flash.cu` | 3 |
| `qwen4_attend_flash.cuh` | 771 |
| `qwen4_attend_flash.hpp` | 99 |
| `qwen4_qsa.cpp` | 97 |
| `qwen4_qsa.hpp` | 401 |

## attention/qsa/ (8, the QSA device sources)

| file | lines |
| --- | ---: |
| `pool.cu` | 250 |
| `score.cu` | 662 |
| `select.cu` | 756 |
| `cache.cu` | 162 |
| `raw_store.cpp` | 353 |
| `raw_store.hpp` | 132 |
| `tier.cpp` | 89 |
| `tier.hpp` | 68 |

## gdn/ (2)

| file | lines |
| --- | ---: |
| `qwen4_gdn.cu` | 405 |
| `qwen4_gdn.hpp` | 62 |

## experts/ (9)

| file | lines |
| --- | ---: |
| `cpu_experts.cpp` | 472 |
| `cpu_experts.hpp` | 114 |
| `expert_hint.hpp` | 368 |
| `moe_group.hpp` | 85 |
| `qwen4_row_table.hpp` | 41 |
| `qwen4_shexp.cu` | 154 |
| `qwen4_shexp.hpp` | 312 |
| `stage_copy.hpp` | 80 |
| `stage_plan.hpp` | 78 |

## experts/policy/ (8)

| file | lines |
| --- | ---: |
| `value.hpp` | 593 |
| `value.cpp` | 276 |
| `admit.hpp` | 8 |
| `admit.cpp` | 66 |
| `evict.hpp` | 7 |
| `evict.cpp` | 196 |
| `predictors.hpp` | 8 |
| `predictors.cpp` | 217 |

## experts/brain/ (10)

| file | lines |
| --- | ---: |
| `tiers.hpp` | 188 |
| `tiers.cpp` | 572 |
| `heat_map.hpp` | 114 |
| `heat_map.cpp` | 496 |
| `preload.hpp` | 111 |
| `preload.cpp` | 179 |
| `conductor.hpp` | 109 |
| `conductor.cpp` | 198 |
| `activation.hpp` | 124 |
| `activation.cpp` | 168 |

## drafter/ (6)

| file | lines |
| --- | ---: |
| `qwen4_mtp.cu` | 22 |
| `qwen4_mtp.hpp` | 38 |
| `guesses.hpp` | 145 |
| `draft_policy.cpp` | 161 |
| `draft_drain.hpp` | 52 |
| `suffix_drafter.cpp` | 87 |

## kernels/misc/ (11)

| file | lines |
| --- | ---: |
| `kernels.cu` | 2903 |
| `kernels.hpp` | 238 |
| `fwht.cu` | 47 |
| `fwht.hpp` | 64 |
| `dp4a.hpp` | 47 |
| `pdl.hpp` | 87 |
| `gfx_arch.hpp` | 30 |
| `q8_1_il.cuh` | 90 |
| `q8_1_finite.hpp` | 26 |
| `slots.cuh` | 18 |
| `s26_tsum.cuh` | 65 |

## kernels/gdn/ (5)

| file | lines |
| --- | ---: |
| `gdn_mma.cu` | 467 |
| `gdn_mma.cuh` | 37 |
| `gdn_mma_helpers.cuh` | 145 |
| `gdn_mma_policy.hpp` | 30 |
| `gdn_mma.hpp` | 46 |

## kernels/mmq/ (5)

| file | lines |
| --- | ---: |
| `mmq.cu` | 203 |
| `mmq.hpp` | 45 |
| `mmq_tile.hpp` | 47 |
| `mmq_nvfp4.cu` | 36 |
| `mmq_nvfp4_halves.cu` | 312 |

## kernels/native/ (2)

| file | lines |
| --- | ---: |
| `native_mmvq.cu` | 3605 |
| `native_mmvq.hpp` | 189 |

## kernels/iq/ (2)

| file | lines |
| --- | ---: |
| `iq_kernels.cu` | 3116 |
| `iq_kernels.hpp` | 92 |

## kernels/verify/ (2)

| file | lines |
| --- | ---: |
| `verify_kernels.cu` | 1554 |
| `verify_kernels.hpp` | 177 |

## cache/ (4)

| file | lines |
| --- | ---: |
| `conversations.hpp` | 659 |
| `spill.cpp` | 240 |
| `spill.hpp` | 44 |
| `cache_policy.hpp` | 14 |

## cache/kv_host/ (16)

| file | lines |
| --- | ---: |
| `page_table.cpp` | 198 |
| `page_table.hpp` | 111 |
| `arena.cpp` | 73 |
| `arena.hpp` | 64 |
| `kv_tier.cpp` | 211 |
| `kv_tier.hpp` | 103 |
| `prefix.cpp` | 139 |
| `prefix.hpp` | 78 |
| `lru.cpp` | 88 |
| `lru.hpp` | 76 |
| `draft_ring.cpp` | 64 |
| `draft_ring.hpp` | 64 |
| `park_store.cpp` | 611 |
| `park_store.hpp` | 132 |
| `gather.cu` | 108 |
| `gather.hpp` | 50 |

## cache/disk/ (10)

| file | lines |
| --- | ---: |
| `expert_file.cpp` | 312 |
| `expert_file.hpp` | 83 |
| `park.cpp` | 347 |
| `park.hpp` | 79 |
| `queue.cpp` | 43 |
| `queue.hpp` | 60 |
| `bounce.cpp` | 142 |
| `bounce.hpp` | 69 |
| `page_io.cpp` | 283 |
| `page_io.hpp` | 76 |

## platform/ (6)

| file | lines |
| --- | ---: |
| `device.cu` | 210 |
| `gpu_lane.cpp` | 133 |
| `memory.cpp` | 302 |
| `memory.hpp` | 72 |
| `cpu_relax.hpp` | 25 |
| `utf8_path.hpp` | 88 |

## vision/ (4)

| file | lines |
| --- | ---: |
| `vision.cpp` | 274 |
| `vision.hpp` | 40 |
| `vision_registry.hpp` | 54 |
| `qwen4_mrope.hpp` | 45 |

## core/ (15, headers)

| file | lines |
| --- | ---: |
| `batch_finish.hpp` | 20 |
| `batch_rows.hpp` | 29 |
| `device.hpp` | 102 |
| `emulate.hpp` | 32 |
| `expert_policy.hpp` | 17 |
| `expert_prefetch.hpp` | 205 |
| `family_split.hpp` | 16 |
| `geometry.hpp` | 63 |
| `gpu_lane.hpp` | 65 |
| `gpu_tier.hpp` | 98 |
| `hold_quota.hpp` | 48 |
| `logit_guard.hpp` | 32 |
| `sm75_series.hpp` | 38 |
| `tail_policy.hpp` | 56 |
| `window_budget.hpp` | 88 |

## artifact/ (3, headers)

| file | lines |
| --- | ---: |
| `gguf_reader.hpp` | 604 |
| `gguf_split.hpp` | 48 |
| `model_family.hpp` | 12 |

## spec/ (2, headers)

| file | lines |
| --- | ---: |
| `draft_policy.hpp` | 57 |
| `suffix_drafter.hpp` | 48 |

## shell/ (1, header)

| file | lines |
| --- | ---: |
| `prelude.hpp` | 136 |

## The runtime split

`runtime/main.cpp` is gone. It is now `runtime/cli/main.cpp`, `runtime/cli/args.cpp`,
`runtime/cli/env.cpp` and `runtime/cli/cli.hpp`, with the serve loop in
`runtime/cli/serve.cpp` and the session in `runtime/cli/session.cpp`/`session.hpp`.

`runtime/engine.cpp` was 9,435 lines at the start of the split. It is now the
527-line engine core; the paths it carried are in `runtime/engine/`
(`load.cpp`, `prompt.cpp`, `decode.cpp`, `experts.cpp`, `stage.cpp`, `kv.cpp`,
`graphs.cpp`), with `experts.cpp` split again into `runtime/engine/experts/` and
`load.cpp` into `runtime/engine/load/`. The core and every split file are
compiled sources in `BUILD.txt`.

## Tests, benches and tools (23)

The 23 test, bench and tool files live under `tests/engines/qwen4/`. Twenty-one are
registered against this folder in `dev/CMakeLists.txt`; one is a manual tool with
no target (`tools/gdn_mma_state_test.cpp`) and one is a hand-run harness with no
target (`manual/draft_race_test.cpp`).

`tests/engines/qwen4/model/qwen4_attend_mask_test.cu`,
`qwen4_attend_flash_test.cu`, `qwen4_gdn_test.cu`, `qwen4_kv_fmt_test.cu`,
`kv_host_gather_test.cu`, `qwen4_metadata_test.cpp`, `qwen4_moe_group_test.cpp`,
`qwen4_profile_decode_test.cpp`, `qwen4_route_card_test.cpp`,
`qwen4_row_table_test.cpp`, `tests/engines/qwen4/kernels/quant_rows_test.cpp`,
`mmq_tile_test.cpp`, `iq1s_parity_test.cu`, `mmvq_splitk_parity_test.cu`,
`tests/engines/qwen4/host/conversations_test.cpp`, `guesses_test.cpp`,
`stage_copy_test.cpp`, `workers_test.cpp`, `nextn_optional_test.cpp`,
`tests/engines/qwen4/tools/draft_cpu_bench.cpp`, `expert_parity.cpp`.

`tests/engines/qwen4/host/guesses_test.cpp` links `src/spec/draft_policy.cpp`,
which is outside this folder.

The folder's new modules are pinned by further tests under `tests/core/`
(`net_load_*`, `kv_*`, `heat_map_test`, `expert_tiers_test`,
`expert_preload_test`, `expert_conductor_test`, `activation_test`,
`disk_tier_test`, `qwen4_idx_tier_test`); those targets live outside this folder
and are not part of this listing.

## Documents (11)

`AGENTS.md`, `ARCHITECTURE.md`, `BENCH.md`, `FILES.md`, `GAP.md`, `ISOLATION.md`,
`MODEL.md`, `PROVENANCE.md`, `README.md`, `SUPPORT.md`, `TODO.md`.

## Build metadata

`BUILD.txt` lists 101 sources: 78 C++ and 23 CUDA. The parent builds them as the
`hyper_qwen4` library through the generated wrappers; this folder carries no
CMake target of its own.

## Removed in wave 2 (2026-12-07)

18 files, 137,785 bytes, all provably unreachable from the old `BUILD.txt`, from
this folder's include graph, from `dev/CMakeLists.txt` and from the test scripts.
Fourteen were dead test copies and four were headers nothing in the folder
included any more.
