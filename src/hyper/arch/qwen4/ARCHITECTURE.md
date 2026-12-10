# Qwen4 engine internals

The unit's code is in this folder. The host is `runtime/engine.cpp`/`runtime/engine.hpp`,
trimmed here to the Qwen4 family, with the command line in `runtime/cli/`. The engine
host is split into `runtime/engine/{load,prompt,decode,experts,stage,kv,graphs}.cpp`,
with `experts.cpp` and `load.cpp` split again into `runtime/engine/experts/` and
`runtime/engine/load/`; the core `runtime/engine.cpp` (527 lines) and every split file
are compiled sources in `BUILD.txt`. The model is split the same way under `model/`
(`loader`, `attend`, `attend_store`, `block`, `mtp`). The model dossier - file layout, tensor
inventory, per-block table, features - is `docs/models/qwen4.md`; it is not
repeated here. This page is the engine side: what loads, in what order, what sits
where, which kernel runs when, and what the engine refuses.

Every number is from a recorded run in the workspace model records, a repo path,
or a measured record named inline.

## 0. Module boundaries

Each module owns one responsibility, and dependencies run one way: a module may
include a lower module's header, never the reverse.

| module | owns | may include |
| --- | --- | --- |
| `model/` | the unit: shape, loader, trunk, output rows, metadata refusals, replay, profiler; split into `loader`, `attend`, `attend_store`, `block`, `mtp` | every module below, `qwen4.hpp` |
| `attention/`, `ple/`, `gdn/`, `hyper_connections/`, `experts/`, `drafter/` | one subsystem each: QSA and sparse/tiled attention, the PLE reader and block, the fused GDN step, the two hyper-connection passes, the CPU expert path and the shared expert, MTP and the drafters | `kernels/`, `platform/`, `runtime/`, `qwen4.hpp` |
| `attention/qsa/` | the QSA indexer's device bodies: pool, score, select, cache, and the cache-split plan (`tier`) | `attention/`, `kernels/`, `platform/`, `runtime/` |
| `ple/reader/`, `ple/block/`, `ple/prefetch/` | the PLE split: the streaming reader, the table's row maths, the prefetch ring | `ple/`, `kernels/`, `platform/` |
| `experts/policy/` | the adaptive expert-cache policy: value and expected value, admission, eviction, predictors | `experts/expert_policy.hpp`, `platform/` |
| `experts/brain/` | the tiered residency state machine, the preload planner, the conductor, the heat map and the activation matrices | `experts/expert_policy.hpp`, `runtime/net_load/` (glue only) |
| `cache/kv_host/` | the host KV tier: page table, arena, tier conductor, prefix index, LRU, draft ring, park store | `cache/disk/`, `platform/`, `runtime/` |
| `cache/disk/` | the cold stores: the expert file, the parked KV pages, the shared NVMe queue, the bounce buffer | `platform/` |
| `kernels/` | the device primitives and their host facades | `platform/` |
| `cache/`, `platform/`, `vision/`, `artifact/`, `spec/` | the conversation store, device and memory facts, the image encoder, the host policies and shapes, the GGUF reader and the family tag, the draft policy and the cost-aware verify window | each other; no model code |
| `runtime/` | the engine host, the copy-channel schedule and the developer metrics | every module above |
| `runtime/cli/` | the entry point, argv and the environment twins | `runtime/`, `qwen4.hpp` |
| `runtime/engine/` | the split of the engine host: load, prompt, decode, experts, stage, kv, graphs, and the capture-boundary decision `graph_split.hpp` (the `HYPER_QWEN4_GRAPH_SPLIT` arm) | every module above |
| `runtime/net_load/` | the AUTO memory policy, the class table, the balancer, the batch sizes, the transfer scheduler and its report | `runtime/`, `platform/` |
| `shell/` | the shared prelude the generated wrappers include | nothing in this folder |

`core/` was dissolved on 2026-12-09: `geometry.hpp` to `model/`, `device.hpp`, `gpu_lane.hpp`,
`gpu_tier.hpp`, `emulate.hpp` and `sm75_series.hpp` to `platform/`, the `expert_policy.hpp`
umbrella to `experts/`, and `expert_prefetch.hpp`, `tail_policy.hpp`, `hold_quota.hpp`,
`window_budget.hpp`, `batch_rows.hpp`, `family_split.hpp`, `batch_finish.hpp` and
`logit_guard.hpp` to `runtime/`.

`qwen4.hpp` is the unit's one public face: it declares the block table and the
`Qwen4` class, and it is what `runtime/engine.cpp` includes. No module includes
another arch's folder; the only doors out are the `Engine` interface and the one
registry row, both in `runtime/engine.cpp`.

## 1. Entry points and load order

One family row and one constructor:

- `runtime/engine.cpp` `enum class Family { kQwen4 };`
- `runtime/engine.cpp` the family row, arch string `qwen4exp`, q4_0 default, q8_0
  and fp16 opt-in, expert cache on, no cache bias.
- `runtime/engine.cpp` the arch-name row.
- the engine host constructs the unit, `std::make_unique<Qwen4>()`. The host is
  being split into `runtime/engine/` while the rest of the engine lands, so the
  file that holds the constructor moves with that split (`runtime/engine/load/alloc.cpp`
  at the 2026-12-09 listing); the registry table stays in `runtime/engine.cpp`.

From GGUF open to READY:

1. `Engine::load` opens the file set through the split-GGUF reader. Both shards
   are opened; the 10.73 GiB table is located, not read.
2. `Qwen4::load_geometry()` (`model/loader.cpp`) runs `load_shape()` and
   `read_qwen4_shape()` from `model/qwen4_layout.hpp`. The first bad key throws with
   its name and value.
3. Draft state resolves: block 40 is optional. A file with no `nextn.*` block
   loads trunk-only, the drafter is off and one line says so; a file that has the
   block turns the drafter on (`--no-draft` turns it off), then the three drafter
   states are logged.
4. `HYPER_QWEN4_QSA` is read here (mode 0-3, default 1) and logged.
5. The PLE table opens through `PleTable::open` with `kPleDefaultCacheBytes`.
   The shard is mapped read-only; `HYPER_PLE_MMAP=0` selects the unbuffered
   positioned reader instead. A mapped gather queues its pages with one
   `PrefetchVirtualMemory` (Windows) or `MADV_WILLNEED` (Linux);
   `HYPER_PLE_PREFETCH=0` is the control arm. `HYPER_QWEN4_PLE=0` disables
   block 1's PLE after the open.
6. Two load passes: `begin_pass()` sizes `blocks_`; `load_layer(il)` uploads
   each block's tensors, splitting `attn_qkv_gate` into `q|k|v` and `z`, and
   `ssm_beta_alpha` into beta and alpha. Pass 0 sizes the arena, pass 1 fills it.
7. The final mixer loads from block 0's visit (`output_hc_up`, `output_hc_down`);
   the output norm is `output_hc_norm.weight`, four streams wide, and the LM head
   is `output.weight`.
8. `load_drafter()` runs after each pass; `check_draft_block()` refuses a block 40
   that cannot draft.
9. `alloc_caches()` (`model/qwen4.cpp`) sizes the KV cache, the GDN state and the
   indexer cache. The KV format refusal lives here. It is two halves since
   2026-12-10: `derive_caches()` writes the shape once (the sizes, the tier, the
   state layout, one report line a block) and `install_caches()` points every
   `Block` field and the two PLE buffers at the bound sequence's own buffers, in
   the plan's request order (`runtime/cache_plan.hpp`). `HYPER_QWEN4_FAST_BIND=1`
   makes a bind the pointer half only; before that arm every bind re-derives, as
   it always did. A bind runs inside the per-layer, per-row loop of a batched call,
   so the derivation used to be paid rows x layers times a step.
10. `assign_scratch()` (`model/qwen4.cpp`) lays the GDN and attention scratch over
    one arena, then the PLE block scratch and the indexer scratch. The PLE conv
    history and position ring are not scratch: they are `seq_alloc()` buffers
    requested by `derive_caches()`, one pair a sequence.
11. `ple_apply()` (`model/qwen4.cpp`) hashes and convolves `n` rows of one
    sequence (`ple_apply_span`). A call whose rows come from more than one
    sequence - a batched step with `HYPER_QWEN4_BATCH_HEADS=1` - runs that span a
    row at a time, at that row's own sequence, position and token, so every row
    hashes against its own predecessors and keeps its own conv history.
    `HYPER_QWEN4_BATCH_HEADS` no longer refuses when the PLE table is on.
12. `runtime/cli/main.cpp` prints `READY <context> stop` after the engine reports its profile
    line.

## 2. Buffers and workspace

At the shipped 131072 context, bytes derived from the shapes:

| item | size | where |
| --- | ---: | --- |
| attention KV, q4_0 | 6,336 B a token; 792.0 MiB at 131072 | card, `kv_alloc` |
| indexer cache | 40.0 MiB a layer; 440.0 MiB for 11 | card, `seq_alloc` |
| delta-net state | 60 MiB for 30 layers, plus 2.8 MiB conv history | card, `state_` |
| PLE row cache | 608 MiB default (`kPleDefaultCacheBytes`); the measured run used 152 MiB | RAM, bounded |
| PLE block scratch | 256 rows a chunk (`kPleChunkRows`), not the table | card |
| trunk and hyper-connection weights | about 3.46 GiB, everything not experts or PLE | card, dense arena |
| resident expert slots | 2086 of 10240 after load | card |
| expert store | 18.58 GiB | file / RAM |
| n-gram table | 10.73 GiB | NVMe only, read-only mapping |
| shard 1 resident | 22.04 GiB | RAM, mapped by the GGUF reader |

The one-row KV figure is `2 * ((2*256)/2 + 2*(256/32)*2) = 576` bytes a layer a
token, times 11 attention layers: 6,336 bytes, `830,472,192` bytes at 131072.
The indexer cache is separate: 128 raw values a token plus one pooled 128-value
key per 4 tokens, f16, 320 bytes a token a layer, 40.0 MiB a layer, 440 MiB
across 11 QSA layers.

The n-gram table is the only 10.73 GiB object. Its presence in RAM or VRAM is a
defect; see `AGENTS.md` section 3.

## 3. Kernel inventory

| file | function | what it fuses | measured cost |
| --- | --- | --- | --- |
| `attention/qwen4_attend_mask.cu` | `attend_mask_q4`, `attend_mask_q8`, `attend_mask_f16` | dense attention restricted to the selected blocks plus the trailing block, for q4_0, q8_0 and f16; the walk visits each selected block's 4 tokens as an ascending range | 2.0 ms a row at 131072, 13.5x at 32768 and 2.5x at 4096 versus the prefix scan, bit-identical; parity with dense `attend()` better than 1.2e-7 |
| `attention/qwen4_attend_flash.cuh` | `attend_flash_q4/q8/f16` and their `_split` pairs | the tiled tensor-core QSA attention over q4_0, q8_0 and f16, staged to fp16 in shared memory | PENDING |
| `attention/qsa/score.cu`, `select.cu`, `pool.cu`, `cache.cu` | `qsa_store_raw_f16`, `qsa_query_f16`, `qsa_pool_f16`, `qsa_score_f16`, `qsa_select_device` | raw key store, query norm and RoPE, 4-token mean pool, rectified head score, top-512 MSD radix select | select 81 us at 32768 blocks (reported; no written log in this folder); an earlier 323 us is recorded |
| `ple/qwen4_ple_block.cu` | `ple_norm`, `ple_gate`, `ple_conv`, `ple_add`, `ple_postops_normgate` | grouped RMS, gate, 4-tap dilation-3 conv, the add and the ring write in two launches | PENDING; the page read is 197 us cold |
| `experts/qwen4_shexp.cu` | `shexp_fused` | the shared expert in three launches at a decode window, tiled 32 output rows a block | PENDING |
| `hyper_connections/qwen4_hc.cu` | `hc_norm`, `hc_pre`, `hc_mean`, `hc_combine`, `hc_read_fused`, `hc_combine_norm` | four-stream RMS, SiLU, inject, the mean, `X + b*h`; `hc_read_fused` runs as hc_norm plus two launches tiled over their output rows | PENDING |
| `gdn/qwen4_gdn.cu` | `gdn_fused` | conv4 and SiLU, delta rule, `sigmoid(z)` gate in one launch | 2.41 / 2.56 / 1.66 / 1.18 / 1.16 / 0.80 / 0.66x at n = 1, 2, 4, 8, 16, 32, 64; +3.0% decode at ctx 4096 |
| `drafter/qwen4_mtp.cu` | `mtp_pack` | interleaves the normed token embedding and one normed HC stream into `eh_proj`'s rows | PENDING |

`gdn/qwen4_gdn.cu` is live for n = 1..8; the chain runs above that
(`gdn_use_fused(n) = n <= 8`). The indexer has a host oracle (`qsa_select` in
`attention/qwen4_qsa.cpp`) and a device path (`qsa_select_device` in
`attention/qsa/select.cu`);
`qwen4_qsa_gpu_test` asserts they return the same set in the same order. Scoring
is batched; only selection is per row.

## 4. Decode and prefill

Decode, one token:

1. `input()` reads the token embedding row; `layer_head` for block 1 runs
   `ple_apply(n)` first. PLE gathers 16 n-gram rows, decodes them, projects with
   `ple_key` and `ple_value`, gates, convolves over its 9-row history, and adds
   to all four streams.
2. Per trunk block `il` (0..39):
   - `hc_mix` reads the four streams and produces the branch input `h0` and the
     inject `b`.
   - GDN block: `gdn()` runs `conv4_silu`, `gdn_step`, the axpy that removes
     `silu(1)`, `mul_sigmoid` with `z`, then `lin(wo)`.
   - Attention block: `attn_store` writes the KV rows; `idx_run` stores raw
     indexer keys, pools the completed block, scores every complete block and
     selects top 512 plus tail; then the sparse mask for the run's KV format
     (`attend_mask_q4`, `attend_mask_q8` or `attend_mask_f16`, with the tiled
     `attend_flash_q4/q8/f16` arm) above 2048 tokens, else dense `attend`.
     `mul_sigmoid` applies the interleaved query gate, then `lin(attn_output)`.
   - `hc_combine` writes `r_ += b*h`.
   - The second `hc_mix` feeds the MoE: router on the card, 8 of 256 experts,
     shared expert, SwiGLU; `moe_shared` applies its own `sigmoid` gate.
3. `output_rows` keeps the pre-mixer residual in `mtp_h_`, then runs the final
   `hc_mix` with no inject and no write-back.
4. The LM head produces logits; the sampler picks the token.
5. If the drafter is on, `draft_rows`/`draft_step` run block 40 over its own KV
   cache. `block_attend(pos, n)` runs its four-stream read, attention and
   write-back for n rows. Open defect: enabling the drafter changes the trunk
   answer even when no guess joins the window. Until fixed, a run with the
   drafter is a diagnostic arm.

Prefill, batch by batch (`--prompt-batch`, shipped at 1024):

- PLE gathers rows for every position, then dedupes pages; prefill is
  IOPS-bound.
- GDN runs its chunked path over the batch; the indexer pools only the blocks
  that complete inside the call.
- Above 2048 positions the sparse mask runs per query row; below it, dense
  attention is exact.
- The remaining costs are the host-side indexer selection (152-610 t/s ceiling
  at 131072) and PLE rows (630 us a token when serialised).

## 5. Flags and environment

| knob | values | default | effect |
| --- | --- | --- | --- |
| `--kv` | `q4_0`, `q8_0`, `fp16` | `q4_0` | attention cache format; any other value is refused |
| `HYPER_QWEN4_QSA` | 0, 1, 2, 3 | 1 | 0: dense. 1: sparse above 2048. 2: force the mask. 3: mask with an empty selection |
| `HYPER_QWEN4_QSA_SPLIT` | 0, 1, unset | unset | score-kernel arm |
| `HYPER_QWEN4_PLE` | `0` disables | on | runs block 1 without PLE |
| `HYPER_QWEN4_PLE_BATCH` | `0` is the control | on | `0` runs the PLE block one token a call |
| `HYPER_GDN_MMA` | `0` is the control | on | chunked GDN MMA for a no-snapshot prompt call |
| `--mtp` | on/off | on | runs block 40 when the file carries it |
| `--no-draft` | flag | - | turns block 40 and a separate draft head off |
| `--mtp-guesses` | 0..7 | from the window | guesses a round |
| `--window` | 1..8, or 0 | 4 | tokens a window takes; 1 disables guessing |
| `--batch-mtp` | flag | off | accepted; the batch draft hook is not wired, so it adds no batched guess |
| `HYPER_QWEN4_PROFILE` | unset, `1`, `all` | off | one prefill frame per prompt read |
| `HYPER_QWEN4_PROFILE_OUT` | a path | unset | appends the frame to that file |

## 6. Failure modes and refusals

| condition | message |
| --- | --- |
| a shape key is wrong | `qwen4exp: <key> is <got>, this port expects <want>` |
| a shape key is absent or not numeric | `qwen4exp: <key> is missing` / `is not a number` |
| the conv is not 8192 wide | `qwen4exp: ssm.conv_kernel shape is not the 8192-wide GDN convolution this port expects` |
| the trunk is not 40 blocks | `qwen4exp: block_count - nextn_predict_layers is not 40, this port expects 40 trunk blocks` |
| the PLE tensor is absent | `qwen4exp: per_layer_token_embd.weight is missing; this architecture needs its PLE n-gram table` |
| the PLE tensor is in no shard | `qwen4exp: per_layer_token_embd.weight is in none of the model's files` |
| the PLE head count is outside the reader | `qwen4exp: ple.ngram_size * ple.heads_per_ngram declares <n> heads; this reader keeps 1 to 64` |
| the PLE row type is ternary | `qwen4 ple: tensor type <id> (TQ1_0\|TQ2_0) is a ternary block type; the engine refuses ternary rows and cannot serve this table` |
| a PLE row does not fit one page | `qwen4 ple: a row is <n> bytes in <type>, past the 4096-byte page this reader serves` |
| a PLE head range passes the table | `qwen4 ple: head <h> ends at row <n>, past the table's <rows> rows` |
| the KV format is unknown | `Qwen4's KV cache is q4_0 by default; --kv q8_0 or --kv fp16 are the only other formats, and this run asked for neither` |
| block 40 cannot draft | `qwen4exp: this file's block 40 cannot be the MTP drafter: <why>; --no-draft loads the model without it` |
| the indexer selection fails | `qwen4exp: the indexer refused to select for position <n>` |
| the drafter runs without its scratch | `qwen4exp: draft_step was called without the drafter's scratch (--no-draft?)` |
| block 40's batched attention runs without its scratch | `qwen4exp: block_attend was called without the drafter's scratch (--no-draft?)` |
| a state row is out of range | `load_rows: the rows are outside what was saved` / `save_rows: the rows are outside the context` |

`--mmproj` and a picture request are refused by the vision layer, not this unit;
the two shards carry no vision tower.

## 7. Measured numbers

Same rig: 8 GB NVIDIA card, 32 GB RAM, Windows, 2026-12-04.

| what | value |
| --- | --- |
| load, both shards, 40 trunk blocks | 7.9 s |
| load at the 131072 config, short prompt | 9.5-13.8 s |
| expert slots resident | 2086 of 10240 |
| PLE read at decode | 43.2-45.1 KiB a token, flat |
| private bytes over 400 decode steps | flat at 8100 MB |
| sparse vs dense, short context | same top-5 ids, max prob delta 0.0140 |
| mask kernel vs reference | 1.2e-7 |
| decode, short context, untuned | 27.9 t/s first 64; 29.2-30.1 over 400 |
| 4012-token run | prefill 6742 ms, 10.4 t/s |
| 16,012-token run | prefill 40.9 s, 5.4 t/s |
| device block selection | 323 us at 32768 blocks, about 3.6 ms a token over 11 layers |
| device select, later MSD path | 81 us at 32768 blocks (reported) |
| CPU expert, IQ4_XS/Q5_K band | 24.1 / 24.8 / 26.9 GFLOP/s at 4 / 11 / 16 threads |
| CPU expert, Q4_K/Q6_K band | 40.5 / 35.9 / 36.2 GFLOP/s; 41.5 / 46.8 / 46.4 ms |
| 267 expert misses, one step | 63-70 ms, about 16 t/s with everything else free |
| RAM stream, 506.5 MB expert-shaped | 23.2 GB/s read, 12.9 GB/s copy at 8 threads |
| cold PLE 4 KiB page | median 197.3 us, p95 244.3 us |
| mask kernel walk | 131072: 101.6 -> 2.0 ms (50.6x); 32768 13.5x; 4096 2.5x; bit-identical |
| run reproducibility | byte-identical with `HYPER_SPEC_FIXED=1 HYPER_FREEZE_EXPERTS=1`; without both, diverged at token 34 |
| fused GDN | +3.0% decode at ctx 4096, identical ids; wins at n = 1..8 |
| MTP acceptance | 70 of 90 guesses right with one guess (78%); default window 78 of 150 (52%) |
| decode, frozen, ctx 1024 | no-draft 36.89 t/s; one guess 38.02 t/s; default drafter 28.12 t/s |
| prefill, 12 270 tokens, warm file cache | 16.07 s, 763 t/s, 1.31 ms a token |
| prefill, 12 273 tokens, first read after load | 25.27 s, 486 t/s; 8.43 s of PLE page faults |
| expert staging, one 12 270-token read | 16.64 GiB, 1.46 MiB a token, 4.0 GB/s, 0.346 ms a token |
| routed rows found in VRAM | 474,058 cached, 3,287,463 staged: 12.6 percent |
| profile instrument cost | on 716.4 vs off 711.4 t/s warm, inside the 5 percent band |
| prefill after PLE batching | 919-932 t/s, 13.2 s; PLE kernels 4,386 -> 362 ms |
| prefill after QSA score | 1,048-1,056 t/s, 11.6 s; idx_score 1,927 -> 580 ms |

### Prefill profile, one warm read

`HYPER_QWEN4_PROFILE=1`, 12,270 tokens, 16.07 s, in 12 calls of 1024 rows.
Shares of the device span; the 2000 t/s budget is 0.5 ms a token.

| bucket | time | share | ms/token |
| --- | ---: | ---: | ---: |
| PLE per-token kernels | 4,386 ms | 27.2% | 0.358 |
| expert gap (routing, staging, experts) | 4,238 ms | 26.4% | 0.346 |
| QSA indexer (score 1,944 ms of it) | 2,296 ms | 14.3% | 0.187 |
| GDN | 1,986 ms | 12.3% | 0.162 |
| sparse attention | 1,540 ms | 9.6% | 0.126 |
| hyper-connections | 890 ms | 5.5% | 0.073 |
| card idle | 499 ms | 3.1% | 0.041 |
| tail | 89 ms | 0.6% | 0.007 |

PENDING, with no number to quote:

- A run at 131072 tokens: configured and sized, never run.
- Prefill at 131072. The 12,270-token read is measured; the 131072 read is not.
- True kernel-busy time inside the PLE per-token loop (CUPTI or Nsight).
- Per-kernel cost for `hyper_connections/qwen4_hc`, `ple/qwen4_ple_block`,
  `drafter/qwen4_mtp`, and the
  indexer inside a verify window.
- MTP identity: the drafter still changes the trunk answer when enabled.
- PCIe upload, and the gap to the 23.4 ms DRAM floor.
- The archived-prompt official test and the expert dispatcher.

## 8. Pointers

| file | what it answers |
| --- | --- |
| `docs/models/qwen4.md` | the model dossier: file, tensors, per-block table, memory arithmetic |
| `AGENTS.md` here | the rule sheet: scope, traps, streaming invariant, performance protocol |
| `docs/ENGINE.md` | KV formats, context, expert cache, draft blocks |
| the workspace roadmap | phases Q0-Q9, the dispatcher contract |
| the workspace status record | what is true now, what is built, what is missing |
| the model fact table | the real GGUF header and tensor table |
| the host-budget and expert-ceiling records | measured CPU, RAM and NVMe budget, t/s matrix |
