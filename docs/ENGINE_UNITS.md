# Engine units: the shape of `hyper` today, and the split to three self-contained arches

This page measures the current engine, names every
place shared code learns the arch, and gives a staged migration. It does not propose a rewrite.
The three family classes already exist (`Qwen35`, `Flint`, `Inkling2`); the job is to grow them
into complete units and shrink `Engine` to a host plus shared services.

All line counts are from the working tree at the time of writing, counted in file lines.

| file | lines |
| --- | --- |
| `src/hyper/engine.cpp` | 5930 |
| `src/hyper/engine.hpp` | 1066 |
| `src/hyper/qwen35.cpp` / `.hpp` | 845 / 114 |
| `src/hyper/flint.cpp` / `.hpp` | 570 / 77 |
| `src/hyper/inkling2.cpp` / `.hpp` | 1112 / 199 |
| `src/hyper/inkling2.cu` | 1447 |
| `src/hyper/inkling2_kernels.hpp` | 138 |
| `src/hyper/main.cpp` | 1981 |

`engine.cpp` is 5930 of the 10432 lines of poly C++ counted when three units existed (engine, those
three units, their headers and Inkling 2's kernels). A fourth unit, `qwen4.cpp`, has since joined
the tree; its lines are not in these counts. The shared translation unit is larger than the three
units counted here combined.

## 1. Current shape, measured

### 1a. `engine.cpp` by class

Classes: **a** host/plumbing, **b** shared primitive (no arch knowledge), **c** arch-specific
(the registry and the three units), **d** mixed (shared body with an arch condition inside).
Ranges are inclusive and meet at block boundaries, so a boundary line is counted once.

| lines | class | block | reason |
| --- | --- | --- | --- |
| 1-52 | a | includes, namespace, forward declarations | no logic |
| 53-401 | b | `tile_class`, `usable_cpus`, `default_threads`, `stay_near`, `touch_pages`, `page_bytes`, `drop_pages`, `lock_pages`, `drop_images` | OS, CPU and page primitives; a fourth arch reuses them unchanged |
| 402-595 | b | `OnCard`, `Behind` | CUDA device/stream/thread helpers |
| 596-608 | a | `Engine::Swap` out-of-line, `Engine::Engine` | plumbing |
| 609-725 | b | `dmalloc`, `hmalloc`, `hfree`, `zero_vram` | allocation primitives |
| 726-1243 | b | `mind_memory`, `vmm_*`, `vpool_*`, `kv_alloc`, `seq_alloc`, `park_bound`, `take_bound`, `hold`, `bind`, `copy_seq`, `cover`, `kv_rows_for`, `trim_kv`, `trim_card_kv`, `settle_swaps`, `shrink_cache` | VMM, KV growth, sequence binding: mechanics, no arch |
| 1244-1433 | b | `fbuf`, `model_views`, `meta_u`, `tensor`, `meta_in`, `shape_i`, `shape_f`, `load_shape`, `load_moe` | GGUF access and the common MoE layout; names come from a unit's alias table |
| 1434-1493 | c | `Family`, `FamilyDesc`, `kFamilies`, `ArchName`, `kArchNames`, `find_arch`, `family_list` | the one registry row per layer |
| 1494-1586 | a | `Engine::open` | factory and multi-card split loop; host |
| 1587-1705 | b | `home`, `upload`, `global_scale`, `upload_as` | weight upload and NVFP4 scale lookup |
| 1706-2386 | b | `vram_free_mib`, `fill_expert_cache`, `ensure_stage`, `start_swaps`, `resize_cache`, `resize_card_cache`, `mind_vram`, `mind_card_vram`, `widen_stage`, `narrow_stage`, `held_is_budget`, `seq_state`, `seq_buf`, `other_rows`, `grow_cache`, `fill_now`, `plan_ahead`, `follow_loop`, `follow` | expert cache and VRAM budgeting: shared service |
| 2387-2720 | d | `load` | shared load with an Inkling 2 branch (2416-2424) and unit hooks |
| 2721-2921 | b | `load_drafter`, `shared_scratch`, `alloc` | default drafter and arena sizing; calls unit virtuals |
| 2922-3193 | b | `save_profile`, `reset`, `unfreeze_experts`, `refreeze_experts`, `save_state`, `save_last`, `load_state`, `save_rows`, `load_rows`, `lock_outside`, `relock`, `trim`, `read_file` | state, profile, page-cache services |
| 3194-3317 | b | `stats`, `embed`, `images`, `image_at`, `input`, `dbg`, `lin`, `expert_scales`, `lin_raw` | metrics and kernel wrappers |
| 3318-3390 | b | `router_scores`, `experts_act` (default bodies), `batched`, `card_rows`, `moe_router` | defaults a unit may override; tuning constants |
| 3391-3745 | b/d | `pool_*`, `biased` | pool service is shared; `biased()` 3693-3699 is qwen-only (7 lines class d) |
| 3746-3954 | d | `moe` | cache-bias router arithmetic 3786-3795; `block_pass_` branches 3751-3752, 3800-3804 |
| 3955-4019 | b | `moe_add`, `card_moe`, `moe_card`, `stage_join` | shared MoE launches; `experts_act` is virtual |
| 4020-4067 | d | `stage` | `INKLING2_STAGE_INFO` counters 4027-4033 |
| 4069-4479 | d | `moe_rows` | `half_sum_guard_` 4328, NVFP4 halves switch note 4325-4326 |
| 4480-4512 | b | `room`, `room_key`, `record` | read sizing and CUDA graph record |
| 4513-4733 | b | `run` | layer loop; arch work goes through virtuals |
| 4734-5151 | b | `step` (both), `steps_guesses`, `keep_step`, `draft_rows_of`, `draft_many`, `shift_rows`, `pass_rows`, `hand_on`, `eval`, `layer` | batching, handoff and the one-call path |
| 5152-5686 | d | `read` | Inkling 2 group/slice policy 5183-5188, 5222-5344, 5349-5620; `INKLING2_GROUP_MAX` 5405 |
| 5687-5930 | b | `snap_tokens`, `window`, `pick_way`, `took_way`, `keep`, `draft_input`, `draft_rows`, `draft_step`, `guess_block`, `draft` | windowing and the default block drafter; block policy reached via `block_mask()` |

Totals:

| class | lines | share |
| --- | --- | --- |
| a host | 158 | 2.7% |
| b shared primitive | 4167 | 70.3% |
| c registry | 60 | 1.0% |
| d mixed | 1544 | 26.0% |
| total | 5929 | 100% |

The arch-specific class is not in this file. It is the units: 3974 lines of `.cpp`/`.cu` plus
528 lines of headers, 4502 lines total, all reached through the virtual interface below.

### 1b. `engine.hpp`

| lines | class | content |
| --- | --- | --- |
| 1-48 | b | includes, `KvFmt` |
| 51-123 | a | `Options`: host config; contains arch-only fields (83-87, 114-116) |
| 126-204 | b | `Names`, `Dev`, `Layer`, `Stats`, `Image` |
| 205-400 | a | public host API: `open`, `load`, `eval`, `read`, `window`, `step`, `draft`, state save/load |
| 401-551 | c | the virtual contract: 52 `virtual` lines including the destructor |
| 552-700 | b | internal helper declarations, `Mark`, `Row`, `Way`, `Run`, `Pick`, `Refill`, `FileView`, `PoolSize` |
| 701-1066 | b/d | private state: 325 shared lines, 41 arch-owned lines (`visit_` 735, `half_sum_guard_` 738-740, `block_*` 744-749, twins 787-800, `stage_*` 887-899) |

The virtual set, measured exactly:

- 52 `virtual` declarations including `~Engine` (208); 51 methods.
- 16 pure: `load_geometry` (403), `load_layer` (406), `recurrent_floats` (417), `alloc_caches`
  (432), `card_row_bytes` (434), `save_card_rows` (435), `load_card_rows` (436),
  `assign_scratch` (438), `widest` (440), `streams` (442), `layer_head` (444), `layer_tail`
  (446), `output_rows` (448), `route` (452), `moe_shared` (460), `save_layer` (481).
- 30 with an inline shared default body, e.g. `sees` (281), `whole` (288), `begin_pass` (407),
  `check_draft_block` (409), `snaps_spread` (420), `guess_vocab` (423), `block_mask` (426),
  `route_block` (429), `route_card` (455), `finish_logits` (470), `embed_scale` (472),
  `extra_bytes` (475), `load_extra` (476), `carry_rows` (487), `carry_at` (488), `save_run`
  (490), `stage_layer` (494), `stage_layers` (496), `block_attend` (499), `block_rows` (500),
  `head_key` (503), `tail_key` (505), `batch_heads` (509), `reads_by_layer` (512),
  `rows_snaps` (514), `turn` (531), `next_layer` (533), `visits` (535), `tensor_alias` (543),
  `meta_alias` (544).
- 5 declared virtual, defined once in `engine.cpp`: `load_drafter` (2721), `draft_step`
  (5849), `router_scores` (3318), `experts_act` (3320), `shift_rows` (5047).

Overrides per family:

| unit | overrides | notable own hooks |
| --- | --- | --- |
| `Qwen35` (`qwen35.hpp` 15-50) | 30 | `sees` (20), `guess_vocab` 131072 (31), `block_mask`/`route_block` (49-50), `turn`/`rows_snaps`/`batch_heads`, GDN recurrent state |
| `Flint` (`flint.hpp` 14-39) | 22 | `extra_bytes`/`load_extra` for window rings (35-37), `head_key` (38), dense FFN inside `layer_head` |
| `Inkling2` (`inkling2.hpp` 22-72) | 36 | `next_layer`/`visits` (51-52), `reads_by_layer` (55), `carry_rows`/`carry_at` (58-59), `stage_layer`/`stage_layers` (62-65), `load_drafter`/`draft_step` (66-67), `experts_act` (45) |

So the interface is already close to the one the owner asked for. The problem is not missing
virtuals; it is that many of them carry shared policy, and several decisions never became
virtuals at all.

## 2. Coupling: every place shared code learns the arch

IDs are referenced in sections 5 and 6. "Leak" means arch logic in shared code, not a registry
lookup, a metrics label, or a virtual call.

| id | site | mechanism | what it does | verdict |
| --- | --- | --- | --- | --- |
| C1 | `engine.cpp` 1456-1478 `find_arch` | string table | maps GGUF arch strings to a family | legitimate registry lookup |
| C2 | `engine.cpp` 1521-1529 `Engine::open` | `switch (runner->family)` | constructs the unit | legitimate factory |
| C3 | `engine.cpp` 1505-1520 | `FamilyDesc` fields | refuses a `--kv` the family cannot read | legitimate capability gate |
| C4 | `engine.cpp` ~40 sites | virtual call | asks the unit for layer work | legitimate interface |
| C5 | `main.cpp` 874 `arch=%s`; `Engine::stats` 3194 | label string | names the family in a log/metric line | legitimate metrics label |
| C6 | `engine.cpp` 2542 | `recurrent_floats()`, `snaps_spread()` | picks the default window | legitimate unit policy |
| C7 | `engine.hpp` 220-223 `draft_rows` | `guess_vocab()` | limits the guess vocabulary | legitimate unit policy |
| C8 | `engine.cpp` 1258, 1270 | `tensor_alias`, `meta_alias` | alternate GGUF names | legitimate unit-owned naming |
| C9 | `engine.cpp` 733-737 (`rms_eps_`, `gelu_`, `expert_situ_*`, `clamp_exp_`) | data set by the unit | activation shape | legitimate trait data, but placed in shared state |
| C10 | `engine.cpp` 3391 `first_moe_layer` | `Layer::moe` | skips dense layers | legitimate data-driven |
| L1 | `engine.cpp` 2416-2424 | re-reads `general.architecture`, compares `Family::kInkling2` | decides whether to print the q4_0 default line | leak: the unit should answer this (`kv_default_note()`) |
| L2 | `engine.cpp` 3693-3699 `biased`, 3786-3795 `moe` | `Options::cache_bias` plus shared softmax | qwen35moe router arithmetic in shared code | leak: a unit router rule |
| L3 | `engine.cpp` 1446-1447 `FamilyDesc::cache_bias` | table field | gates L2 | leak: the registry should carry capability, not arithmetic |
| L4 | `engine.cpp` 2548-2551, 3751-3752, 3800-3804, 4555, 4696-4698, 5874-5905 | `block_mask()`, `block_pass_`, `block_guess_` | Clover's block-of-guesses policy assembled and branched in shared `load`, `moe`, `run`, `draft` | leak: qwen policy in the host engine |
| L5 | `engine.cpp` 5183-5188, 5349-5620 | `carry_rows()`, `reads_by_layer()` gate | Inkling 2 looped-read grouping, group cap, arena and borrow | leak: the algorithm is arch policy, only the gate is a hook |
| L6 | `engine.cpp` 5222-5344; `engine.hpp` 887-899 | `stage_layer()`, `stage_layers()`, `stage_more_`, `stage_set_*`, `INKLING2_STAGE_INFO` 5282, `INKLING2_STAGE_LOG` 5332 | per-application staging slices and their logging | leak: Inkling 2 state and env names in shared `read` |
| L7 | `engine.hpp` 738-740; `flint.cpp` 85; `engine.cpp` 3297, 4328 | `half_sum_guard_` | Flint turns on a numerical guard consumed by shared `lin_raw` and `moe_rows` | leak: a bool is an arch decision with no owner |
| L8 | `engine.hpp` 83-87, 114-116 | `Options` fields `attn_requant`, `loop_bf16`, `cache_bias` | arch flags in the shared options struct; `main.cpp` 1797-1804 parses them for every arch; other arches reject them in their own loader (`flint.cpp` 36-38) | leak: opaque unit config belongs in the row |
| L9 | `engine.cpp` 2671 | `prefetch_k_ = 8` | CPU-expert prefetch depth for every arch | leak: a tuning constant with no per-arch owner |
| L10 | `engine.cpp` 59-61, 2435-2452 | `kTile`, `kClasses`, `STRATA_POLY_STAGED_TILES` | MMQ staging tile classes for every arch | leak: qwen/Flint staging tuning in shared `moe_rows` |
| L11 | `engine.cpp` 5396, 5420-5426, 5261 | `kGroupCapDefault = 8`, 768 MiB / 60% borrow floor, 256 MiB lend floor | Inkling 2 measurements in shared `read` | leak: arch tuning |
| L12 | `engine.hpp` 49, 239-240, 787-800 | `KvFmt::kInt8/kInt8K`, `int8()`, `int8k()`, `twin_k_`, `twin_v_` | Gemma 4 int8 caches, a fourth arch that `open()` rejects at 1516-1517 | leak (dead): shared state for an arch the engine does not run |

Count: 22 rows, 12 leaks (L1-L12). The leaks cluster in three places: `read` (L5, L6, L11),
`moe`/`moe_rows` (L2, L7, L9, L10), and `load`/`Options` (L1, L3, L4, L8, L12).

A second family registry exists outside the engine and is not the one to grow:
`include/strata/core/family_layout.hpp` (`strata::ModelFamily`, `model_family`,
`check_engine_architecture`) names only `qwen35moe` and `qwen4exp` and is used by
`native_dense`/`native_head` and `tests/core/model_family_test.cpp`. It is not consulted by
`hyper`.

## 3. Target layout

### Directory plan

```
src/hyper/
  host/
    main.cpp            CLI, parse, validation, the run modes
    serve.cpp           the serve loop, request/session protocol, metrics output
    sampling.cpp        sampler, logit filters, token choice
    session.cpp         session files, bind, pin
    open.cpp            Engine::open, the multi-card split loop
  shared/
    runtime.hpp         ck, pad, blk, Shards, names_of, clamp_limits (today's file)
    types.hpp           Dev, Layer, Names, Stats, Image, Options base, Mark, Likeliest
    expert_cache.cpp    fill_expert_cache, follow, pool_*, stage, moe, moe_rows, card_moe
    kv_store.cpp        cover, trim_kv, vmm, kv_alloc, seq_alloc, bind
    weights.cpp         upload, upload_as, lin, lin_raw, global_scale
    state.cpp           save/load state and rows, profile, shift_rows
    window.cpp          snap_tokens, window, keep, pick_way
    draft_base.cpp      load_drafter, draft_step, draft_rows, draft, guess_block defaults
    images.cpp          images, image_at, input
    metrics.cpp         stats aggregation and the one log line shape
  arch/
    unit.hpp            ArchUnit, FamilyDesc, Tuning, ReadPlan, DraftPolicy
    registry.cpp        kFamilies, kArchNames, find_arch, make_unit (the only file that
                        includes all three arch headers)
    qwen36/
      qwen35.cpp qwen35.hpp
      q35_scratch_arena.hpp
      router.cpp        cache-bias weighting (from engine.cpp 3693-3699, 3786-3795)
      block_guess.cpp   Clover block-of-guesses policy (from 2548-2551, 5874-5905)
    flint/
      flint.cpp flint.hpp
    inkling2/
      inkling2.cpp inkling2.hpp inkling2.cu inkling2_kernels.hpp
      read_plan.cpp     looped read groups and staging slices (from read 5183-5344, 5349-5620)
      dspark.cpp        the DSpark drafter half of inkling2.cpp
```

Nothing in `host/` or `shared/` may include `arch/<name>/*.hpp` except
`arch/registry.cpp`. Nothing in `arch/<a>/` may include `arch/<b>/`.

### The unit interface

`ArchUnit` is the existing virtual set, regrouped and named; no new behavior in the first
move. The minimal contract:

| group | methods (today's name) |
| --- | --- |
| identity | `describe()` -> `FamilyDesc` (arch strings, KV formats, notes) |
| load | `load_geometry`, `load_layer`, `begin_pass`, `check_draft_block`, `alloc_caches`, `assign_scratch`, `extra_bytes`, `load_extra`, `save_layer`, `save_run` |
| read/prefill | `reads_by_layer`, `read_plan` (new: slices, group cap, info), `carry_rows`, `carry_at`, `stage_layer`, `stage_layers`, `visits`, `next_layer`, `streams`, `widest` |
| decode step | `layer_head`, `layer_tail`, `output_rows`, `finish_logits`, `route`, `route_card`, `router_scores`, `router_weights` (new, replaces L2), `moe_shared`, `experts_act`, `block_attend`, `block_rows` |
| KV config/budget | `recurrent_floats`, `snaps_spread`, `head_key`, `tail_key`, `turn`, `shift_rows`, `card_row_bytes`, `save_card_rows`, `load_card_rows`, `block_mask` |
| drafter | `load_drafter`, `draft_step`, `guess_vocab`, `guesses_block` (new, replaces L4's assembly) |
| stats | `describe().arch` label, `read_plan().info()` |
| teardown | destructor; release of unit-owned buffers |

`Tuning` is a plain struct per arch (see section 5). The host passes it to the shared services;
no shared service reads an env variable that names an arch.

### What moves behind the interface

Already per-family state stays: `blocks_`, caches, scratch, geometry (`qwen35.hpp` 52-121,
`flint.hpp` 41-83, `inkling2.hpp` 74-201). Newly moved:

- `stage_more_`, `stage_set_`, `stage_set_il_`, `stage_set_ahead_`, `stage_*` counters
  (`engine.hpp` 887-899) into `inkling2/read_plan.cpp`.
- `block_guess_`, `block_pass_`, `h_block_`, `block_n_` (`engine.hpp` 744-749) into
  `qwen36/block_guess.cpp`; the base keeps only `drafts()`/`guesses_at_once()`.
- `half_sum_guard_` (`engine.hpp` 740) into `Flint::Tuning`; the shared kernel wrapper reads
  `tuning().guard_half_sums`.
- `prefetch_k_` (`engine.cpp` 2671), tile classes (59-61), group cap (5396) into `Tuning`.
- `cache_bias` weighting (3693-3699, 3786-3795) into `Qwen35::router_weights`.
- `pass_`, `visit_`, `lo_`, `hi_`, `end_`, `split_` stay in the host frame: they describe a
  card's layer range, not a model family.

### What stays in the host

`Options` parsing and validation (generic fields only), `Engine::open` and the multi-card loop,
the serve loop, sampler, session files, metrics formatting, conversation binding, and the choice
of unit from the registry. The host never asks "which arch" after `open` returns.

## 4. What stays shared, with a size estimate

The test: would a fourth arch reuse it unchanged? If not, it is not a primitive.

| component | today | lines (approx) | verdict |
| --- | --- | --- | --- |
| `src/kernels/` | 53 CUDA sources plus CPU kernels | 61,983 | primitive: dequant, GEMV, MMQ, attention, KV readers, router |
| `src/platform/` | memory, direct file, affinity | 742 | primitive |
| GGUF reader | `include/strata/artifact/gguf_reader.hpp` 834, `gguf_reader.cpp` 67, `gguf_split.hpp` 52 | 953 | primitive |
| conversation store | `src/core/conversation_memory.cpp` 319, `conversation_file.cpp` 1256, `src/hyper/conversations.hpp` 661, `spill.cpp` 247 | 2,483 | primitive; `spill.cpp` is the disk half |
| device, pinned, graph, weights, layout | `src/core/device.cu` 418, `pinned.cu` 958, `graph.cpp` 146, `weights.cpp` 602, `layout.cpp` 173 | 2,297 | primitive services |
| engine runtime helpers | `runtime.hpp` 210, `stage_copy.hpp` 82, `guesses.hpp` 127 | 419 | primitive: `ck`, `pad`, `blk`, `Shards`, `Likeliest`, streaming copy |
| routed-expert CPU path | `cpu_experts.cpp` 264 + `.hpp` 80 | 344 | primitive: a worker pool over arbitrary expert bytes |
| MMQ and flash attention | `mmq.cu` 200, `fattn.cu` 755, headers 112 | 1,067 | primitive; the choice of which to call is the unit's |
| expert cache and staging mechanics | `fill_expert_cache` ... `moe_rows` | ~1,800 | shared service, but its knobs are `Tuning` |
| KV store and sequence | `cover`, `trim_kv`, VMM, `bind` | ~520 | shared service; arch supplies cache pointers and row sizes |
| default drafter | `load_drafter`, `draft_step`, `draft_rows`, `keep` | ~400 | shared service; a unit overrides when it has its own drafter |

Not primitive, so they must not be the shared layer's job: the staged tile classes (L10), the
group cap and borrow floors (L11), the cache-bias weighting (L2), the block-guess policy (L4),
the q4_0 note (L1). A fourth arch would not reuse any of them unchanged.

## 5. Per-arch optimisation ownership

Every row is a knob that changes speed or memory and currently has one value for all arches.
`Owner` is where it belongs after the split.

| knob | today | cite | owner |
| --- | --- | --- | --- |
| staging buffer size | `Options::stage_mib = 0` (128 or 2048) | `engine.hpp` 65-67 | per-arch `Tuning` |
| multi-call staging read | `stage_read_mib = -1` | `engine.hpp` 68-72 | per-arch |
| stage ahead from N tokens | `stage_ahead = 1024` | `engine.hpp` 73-77 | per-arch |
| CPU share of uncached experts | `cpu_share = -1` | `engine.hpp` 78-80 | per-arch |
| expert swaps per answer | `expert_swaps = 64` | `engine.hpp` 81-82 | per-arch |
| router cache bias | `cache_bias = 0`, table field | `engine.hpp` 114-116; `engine.cpp` 1446 | qwen36 only |
| tail skip / skip weight | `tail_skip`, `skip_weight` | `engine.hpp` 108-113 | per-arch (default 0 for all) |
| guess window size | `window = 0` -> 8 or 4 | `engine.hpp` 101-102; `engine.cpp` 2542 | derived per arch, already |
| guess vocabulary | `draft_vocab = -1` -> `guess_vocab()` | `engine.hpp` 104-105 | unit (already) |
| prompt batch | `prompt_batch = 1024` | `engine.hpp` 64 | host default, per-arch override |
| CPU rows per call | `kCpuRows = 8` | `runtime.hpp` 27 | per-arch |
| GPU switch threshold | `kStageRows = 32` | `runtime.hpp` 30 | per-arch |
| rows per sum launch | `kSumRows = 32`, `kSlots = 32` | `runtime.hpp` 24-25 | per-arch |
| MMQ tile classes | `kTile = {32,128}`, `kMaxStagedTiles = 8` | `engine.cpp` 59-61 | per-arch |
| staged tile override | `STRATA_POLY_STAGED_TILES` | `engine.cpp` 2435-2452 | per-arch env |
| streaming stage copy | `STRATA_POLY_STREAM_STAGE` | `engine.cpp` 2408 | shared (platform capability) |
| expert freeze | `STRATA_FREEZE_EXPERTS` | `engine.cpp` 2461 | shared test switch |
| prefetch depth | `prefetch_k_ = 8` | `engine.cpp` 2671 | per-arch |
| half-sum guard | `half_sum_guard_` | `engine.hpp` 740; `flint.cpp` 85 | Flint only |
| group cap and borrow | `kGroupCapDefault = 8`, 768 MiB, 60% | `engine.cpp` 5396, 5420-5426 | inkling2 only |
| staging slices | `stage_layers()`, `INKLING2_STAGE_SLICES` | `inkling2.hpp` 62-65 | inkling2 only |
| read bytes and chunk | `kReadBytes` 512 MiB, `kChunkBytes` 64 MiB | `runtime.hpp` 37-38 | per-arch |
| swap thresholds | `kSwapMin`, `kSwapHalf` | `runtime.hpp` 45-46 | per-arch |
| way timing | `kWayFirst/Again/Most/Weight/Behind` | `runtime.hpp` 52-54 | shared policy, re-measure per arch |
| KV growth | `kKvGrow = 4096`, `kKvAhead = 1024` | `runtime.hpp` 64 | per-arch |
| snapshot places | `kSnapPlaces = 3` | `runtime.hpp` 59 | per-arch with recurrent state |
| attention kernels | `STRATA_FATTN`, `STRATA_FATTN_Q4`, `STRATA_FDEC` | `qwen35.cpp` 291-320 | qwen36 (already unit-owned) |
| GDN MMA | `STRATA_GDN_MMA` | `qwen35.cpp` 272-280 | qwen36 (already) |
| Inkling group read | `INKLING2_GROUP_READ` | `inkling2.cpp` 178-183 | inkling2 (already) |
| Inkling debug checks | `INKLING2_Q4_CHECK`, `INKLING2_DS_TRACE`, `INKLING2_SPLIT_READ` | `inkling2.cpp` 165-193 | inkling2 (already) |

The already-unit-owned env flags are the model to copy. Everything in the first half of the
table is a per-arch decision still parked in shared `Options`, `runtime.hpp` or `engine.cpp`.

## 6. Migration in stages

Each stage is one complete job: clean rebuild, `ctest` (121/122 as the workspace rule states),
and a same-binary A/B per family only when that stage can move a number. "Other arches
untouched" means their unit files and tests are not edited and their outputs are bit-identical.

### Stage 1: move the cache-bias router rule into `Qwen35`

Smallest change that proves the pattern: a shared branch becomes a unit method.

- Add `virtual void router_weights(const float* scores, const int* ids, float* w, int n_used)`
  with a shared default that leaves `w` as the unit's `route()` returned it.
- `Qwen35` overrides it with `biased()` (3693-3699) plus the softmax (3788-3795).
- `moe()` calls the method once (3786) and loses the `FamilyDesc` gate at 1446 and the branch.
- Proof: clean rebuild, `ctest`; same-binary A/B on Qwen3.6 with `--cache-bias 1` and with 0.
  Expected bit-identical logits and no decode change; Flint and Inkling 2 never enter the branch.
- Isolation: only `engine.cpp`, `engine.hpp` and `qwen35.cpp` change.

### Stage 2: give `read()` a plan instead of an Inkling 2 body

- Introduce `ReadPlan` (slices, group cap, borrow floors, info line) and move
  `engine.cpp` 5183-5188, 5222-5344, 5349-5620 behind it.
- Shared `read()` keeps the eval path, the mark logic and the call loop. `Inkling2` supplies
  the looped plan; the default plan returns one call a group and no slices.
- Proof: `INKLING2_GROUP_MAX=1` and default A/B on Inkling 2, bit-identical tokens; Qwen3.6 and
  Flint read numbers unchanged on the same binary.
- Isolation: `inkling2/*` plus the new plan type; the Qwen and Flint paths must keep the exact
  guard at 5187.

### Stage 3: move the block-of-guesses policy into `Qwen35`

- Move the assembly at 2548-2551 and the `block_pass_` branches at 3751-3752, 3800-3804,
  4555, 4696-4698, 5874-5905 into `qwen36/block_guess.cpp` behind `guesses_block()` and
  `block_mask()`.
- Proof: `STRATA_BLOCK_GUESS=1` A/B on Clover; with 0, byte-identical output to before.
  Flint and Inkling 2 never ask for the block.
- Isolation: `qwen35.*`, `engine.*`; no `inkling2` or `flint` file changes.

### Stage 4: move the tuning tables

- Add per-arch `Tuning` (section 5), populated by each unit's `describe()`.
- Shared services read `tuning()` instead of `kTile`, `prefetch_k_`, `kGroupCapDefault`,
  `half_sum_guard_`, `kCpuRows`, `kStageRows`, `kSumRows`, `kSlots`, `kReadBytes`.
- Proof: build plus `ctest`; one decode run per family on the same binary, before and after,
  with the same values, to show no drift. Any changed default needs its own A/B and
  `Perf-record:`.
- Isolation: each unit sets only its own row; the other two rows are literal copies of today's
  shared values.

### Stage 5: physical split and per-arch tests

- Move files into `host/`, `shared/`, `arch/qwen36/`, `arch/flint/`, `arch/inkling2/`.
- `arch/registry.cpp` is the only TU that includes the three unit headers.
- CMake: one object library per unit and a link-time list; add one synthetic test per unit
  (`poly_qwen36_*`, `poly_flint_*`, `poly_inkling2_*`) alongside the existing
  `poly_gdn_mma_state_test`, `poly_q35_scratch_arena_test`, `poly_gdn_mma_control_test`.
- Proof: clean rebuild from an empty build directory; `ctest`; the unit tests build without the
  other units' sources.
- Isolation: mechanical moves only; no logic edits in this stage.

### Stage 6: shrink the base and delete dead surface

- `Engine` becomes `EngineHost` (frame, caches, serve) plus `ArchUnit`. Delete:
  `KvFmt::kInt8/kInt8K`, `int8()`, `int8k()`, `twin_k_`, `twin_v_` (L12); the `int8` refusal at
  1516-1517 goes with them.
- Fold `q35_scratch_arena.hpp` and the unit-owned env parsing into the unit.
- Proof: full `ctest`; a load and one decode per family on the same binary; grep that
  `shared/` and `host/` contain no arch string outside `registry.cpp`.

## 7. Risks and non-goals

### Must not move

- `src/kernels/` and `src/kernels/cuda/`: 61,983 lines of primitives. An arch chooses which to
  call; it does not own the kernel library.
- `src/hyper/kernels.cu` (4163), `mmq.cu` (200), `fattn.cu` (755): kernel bodies shared by all
  three. Moving them per arch would duplicate binaries and break the same-binary A/B rule.
- `src/hyper/cpu_experts.cpp`, `spill.cpp`, `stage_copy.hpp`: services over arbitrary bytes.
- GGUF reader (`include/strata/artifact/gguf_reader.hpp`), conversation store
  (`conversation_memory.cpp`, `conversation_file.cpp`, `conversations.hpp`) and the serve
  protocol in `main.cpp`: the law names them as the shared layer.
- The multi-card split (`Engine::open` 1530-1586) stays in the host. It is not a model family
  property, and `lo_`, `hi_`, `end_`, `split_`, `pass_` are card-frame fields.

### Non-goals

- Do not rewrite `Engine` or the three classes. They already carry the right hooks; stages 1-4
  move policy through them.
- Do not split `engine.cpp` by arch. Split it by role (host, shared service, unit), then move
  the unit part into `arch/`.
- Do not add a fourth arch to prove the design. The test is that removing one of the three
  would touch only its directory and its registry row.
- Do not change KV defaults, context or the test harness in any stage.

### Traps found while reading

1. `load()` runs every `load_layer` twice (2509-2535): pass 0 only sizes the arena, pass 1
   fills it. A unit hook that allocates or launches on pass 0 breaks the load. The `dense_`
   null check inside `upload` is the only signal.
2. `read()` has two algorithms behind one guard (5187-5188). The fallback also depends on
   `mmq_`, `all_cached()` and `stage_ahead`. Moving the group path must preserve the guard
   exactly, or a short prompt changes arithmetic.
3. The staging counters at 4027-4033 are incremented on every `stage()` call even when slicing
   is off and `INKLING2_STAGE_INFO` is unset. That is an instrument that is not gated; it
   contradicts the "instrument is not free" rule and should move behind the flag with L6.
4. `Flint::load_geometry` rejects `--attn-requant` and `--loop-bf16` (`flint.cpp` 36-38) and
   `Qwen35` documents `--cache-bias`, but `main.cpp` parses all three unconditionally
   (1797-1804). Every new arch must repeat the rejection until `Options` is split.
5. `Inkling2`'s header says "the forward pass is not here yet. Both layer runs throw."
   (`inkling2.hpp` 14), but `inkling2.cpp` has the full path. Do not trust the header comment
   when judging what is implemented.
6. `Engine::open` names its canonical string "inkling2" (`kFamilies` 1453) while GGUF files
   declare `inkling2_loop` and `inkling2` (`kArchNames` 1467-1468). A unit's `arch` field is a
   label; the accepted file names are a separate list. Log lines use the label, guards use the
   list.
7. `Engine` carries a second, foreign arch's state: `KvFmt::kInt8/kInt8K`, `int8()`, `int8k()`,
   `twin_k_`, `twin_v_` (engine.hpp 49, 239-240, 787-800). `open()` already refuses int8
   (1516-1517), so this is dead surface that looks like a shared feature.
8. The artifact layer has a second family table (`include/strata/core/family_layout.hpp`,
   `strata::ModelFamily`) used by `native_dense`, `native_head` and `model_family_test`. It
   knows only `qwen35moe` and `qwen4exp` and is not `hyper`'s registry. Do not edit it while
   adding or moving an arch unit.
9. A drafter can be a different architecture from the model: Inkling 2's DSpark drafter is a
   `dflash` file loaded into `ds_*` (`inkling2.hpp` 145-176), and Qwen's block is the last
   layer of the same file. The unit interface must allow a nested drafter; a single global
   "arch" cannot describe both.
10. `block_layer_` and the `n_layer_ + 1` layer count (2511) put the drafter block inside
    `layers_` for all arches. Moving the block policy out must not move that storage, or the
    cache and `Layer` indices shift.
11. `stage_layer()` returns a slice key, not a layer index, and `stage_layers()` also sizes
    `stage_more_` (5241-5245). The two are one decision and must move together.
12. `draft_rows()` (engine.hpp 220-223) multiplies by `guess_vocab()` even when `draft_vocab`
    is set; a unit that returns a vocabulary larger than `n_vocab_` is clamped there, not in
    the unit. Keep the clamp in the host.
