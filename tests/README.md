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
| `core/qwen4_moe_fence_cuts_test.py` | the decode expert fences land only ordering-identical cuts: the doorbell poll exits on the device give-up word into the same event fallback, the fallback's ev_ synchronise is not re-polled, the cpu-pipe and split reuse guards poll instead of blocking, and the split lane drops its same-stream wait; the fence's last-legal placement and the card lane's landed polls are unchanged |
| `core/qwen4_moe_bell_counters_test.py` | the HYPER_MOE_TIME doorbell book: five plain counters in moe.cpp (fences that ran the poll, ready-hit, bound-exhausted fallback, device give-up exit, max poll iterations) incremented only under moe()'s cached timed gate at sites the fence already takes, printed and reset per request on residency.cpp's decode moe line; the poll bound, ready/give-up reads, closing read, event fallback and consumed raise are unchanged and no sync is added |
| `core/qwen4_tail_fuse_test.py` | Qwen4's layer tail fuses its write-back and the next block's grouped norm into one `hc_combine_norm_q8` launch, the head consumes the fused xh/q8 image, and `HYPER_QWEN4_TAIL_FUSE=0` restores the pair; the fused-equals-unfused bit law at 1 and 8 rows is `qwen4_hc_fused_test.cu` |
| `core/qwen4_idx_fmt_test.py` | the QSA indexer cache storage is selectable and q4_0 by default: the format-aware layout, the three widths, the unit-owned knob and the flag, and the other three units not knowing it |
| `core/qwen4_qsa_rotate_test.py` | the QSA indexer rotates each raw key before its quantiser, un-rotates the pooled mean before the norm, rotates the pooled key after the RoPE and rotates the query once before the score loop, through the one shared Hadamard; `HYPER_QWEN4_IDX_ROTATE=0` is the no-transform control |
| `core/qwen4_kv_rotate_test.py` | Qwen4 stores K, V and Q in the Hadamard basis when `--kv-rotate` is on: K in the fused `head_norm_rope`, V in the fused store, the gate un-rotating the output, and the other arches keeping their own wiring |
| `core/qwen4_ple_prefetch_test.py` | the sampled token's PLE rows are queued before the block's guesses through `Engine::prefetch_token()`, the rest of the verify window through `Engine::prefetch_window()` in `ple_apply()`'s order (a lookup window too), Qwen4 answers both with the table's async pool, and the other three units keep the no-op default |
| `core/qwen4_ple_first_chunk_parallel_test.py` | the cold first PLE chunk is claimed in 64-token slices (eight a 512-token chunk) so the pool hashes, faults and warms its slices in parallel instead of one worker touching the whole chunk serially; slices hash with their two copied predecessors, pf_tokens_done lands after touch+warm under pf_m, pool warms claim under pf_m, and the gather's bounded pf_tokens_done wait, its copy and the pf_stop-before-unmap order are unchanged; the table stays a read-only mapping |
| `core/qwen4_ab_test.py` | `tools/qwen4_ab.py` parsing, statistics, verdicts, refusals and dry-run, through a fake runner that starts no subprocess (no card, model or server) |
| `core/qwen4_attn_wiring_test.py` | `Qwen4::attn()` never returns early after a sparse kernel arm: the `mul_sigmoid` gate and the `lin(B.wo_attn, ...)` projection always run, for the q4_0, q8_0 and fp16 arms alike |
| `core/qwen4_auto_profile_test.py` | `HYPER_QWEN4_AUTO_EXPERT_PROFILE` is on by default (exactly `=0` keeps the cold start; unset or any other word loads) and auto-loads the bundled `profiles/qwen4exp-40x256.prof` (executable directory first, then working directory) through `read_profile()` only when no explicit `--expert-profile` was given and the shape is 40 or 41 layers with 256 experts; the bundled path stays a local, never `opt_.profile`, so `save_profile()` cannot overwrite the bundle |
| `core/qwen4_basinkv_gather_test.py` | `HYPER_QWEN4_BASINKV_GATHER` (off unless `1`) puts one fused gather launch at the host KV tier's claim loop, naming its two preconditions (deferred append ring off, page-locked arena); the per-block `kv_place_block()` loop stays and no KV format moves |
| `core/qwen4_kv_resolve_dedup_test.py` | the host KV tier deduplicates a QSA selection in O(1) a block (`PageTable::new_pass`/`first_seen`, `seen_`/`tick_`) at both call sites, so the two quadratic earlier-id scans that ran per layer-row on the host-KV prefill path are gone; the two refused shapes keep their exact counting and the async-ahead work is still named, not claimed |
| `core/qwen4_miss_promote_test.py` | touch-promote: an expert computed on CPU gets its VRAM copy asked at the miss site in the same call (no `recent >= kSwapMin` gate on the miss path, so a first touch promotes); victim least-rated/protected/imminent rules, `worth_swap`/`swap_wins` and the `n_swap_` slot budget stay the thrash bound; `HYPER_QWEN4_MISS_PROMOTE=0` restores the old next-eval ask |
| `core/qwen4_read_setup_guard_test.py` | a prompt read's staging slice table may never form a pointer past `stage_more_`: the queue refuses by name a slot that names an event but no slice, before the copy thread is spawned; `stage_slot_base()` and both `stage_more_[stage_set_-1]` sites are bounded by the slice list; `HYPER_QWEN4_READ_TRACE=1` names every silent step of a read's setup (`phase`..`layer-enter`) and decides no branch |
| `core/qwen4_brain_test.py` | the expert brain arm is ON by owner order (2026-12-10; unset and empty arm it, only exact `0` disarms it, `1` still arms it) with the b25 harm record kept, and `HYPER_QWEN4_BRAIN_STATS` is off, counting once at the request boundary and planning nothing |
| `core/qwen4_brain_half_life_test.py` | the brain's half-life target is 4 x the MEDIAN per-expert reuse gap, not 4 x a hit-weighted mean gap (which is `E/top_k` = 32 tokens in every workload and pinned the half-life at the 128 floor); one 25% step per 256 written tokens, a warm cache (precision >= 0.75) never shrinks, fewer than 8 samples never move it; mirrors `half_life_step`/`median_gap` exactly and keeps the brain the sole writer (`HYPER_BRAIN` default-on and `decay_round` untouched) |
| `core/qwen4_brain_readers_test.py` | `HYPER_QWEN4_BRAIN_READERS=1` alone calls `set_reader_threads(pool_threads_.size())`; unset, the conductor still prices `budget()` at one reader |
| `core/qwen4_brain_evict_room_test.py` | `HYPER_QWEN4_BRAIN_EVICT_ROOM=1` (1/on/yes only, default off) reserves the tick's preload-depth allowance inside `room` (`plan_room = room - evict_room`, trimmed to `room - 1` and zero for a one-action room) so the evict block can append after the preloads fill the planner's room; unset keeps today's arithmetic statement for statement and `HYPER_BRAIN`'s own arm is only checked, never moved by this slice |
| `core/qwen4_brain_wire_test.py` | the prediction's links: `pool.cpp` installs the view's next-layer routing with `Brain::predict()` (the only writer of the Predict tier), `Conductor::step()` emits `adapt()`'s load intent as a Preload for a non-resident key, and a Vram Preload now takes a card slot through the demand miss's own swap economy (`ask_vram`: least-rated victim, `swap_wins`/classic margins, `n_swap_` budget, a demand-first reservation) with the host-pool claim as fallback; an arrived copy is claimed at the predicted layer's tick before its router reads, and a Ram guess still never counts as a VRAM hit |
| `core/qwen4_schedule_admission_test.py` | the net-load scheduler's dropped figure is split by cause (cap, deadline, safety, capacity) in both schedule lines, and a copy already due (`deadline <= now`, the zero-lead demand ask for the layer being computed) is no longer refused as late; the cap reads the engine's own layer time via `set_layer_ms(sched_layer_ms_)`; that layer time is now the derived estimate 0.806 ms (kill1 PROFILE decode wall 32.247 ms/call over 40 trunk blocks, named ESTIMATE) with a bounded EMA feed from the profile frame at the ask seam (`note_layer_sample`), caps 4/2/1, class order, the 0.10/0.05 safety values and the brain default are unchanged |
| `core/qwen4_conv_disk_test.py` | the conversation disk tier: its arm, its plug point and its budget |
| `core/qwen4_device_hits_test.py` | `HYPER_QWEN4_VERIFY_DEVICE_HITS` is opt-in and off: the skip word, the 74,176 B mapped plan ring (1,159 words a group, ent appended at 1031) and the residency word are allocated only while on; one producer launches `resident_plan()` after the card's route kernel, its mapped refusal word falls back to the host plan, parity against the host rule is observe-only, and the host plan stays the path; the planned-down kernel is dead until the slice-3 switch |
| `core/qwen4_dflash2_test.py` | the DFlash2 seam (`HYPER_QWEN4_DFLASH2`, exact `1`, off) falls through to today's block-40 MTP chain with its blocker named and no fake drafter; the missing loader, tap capture, forward and draft-conf gate stay named |
| `core/qwen4_dmtp_tap_test.py` | the DMTP tap capture skeleton (TODO.md R3, slice 2): the arm refuses by name with no target_layer_ids source, one gated tap call sits after `hc_mix` and before the branch split, the FFN twin stays untapped, a read-only copy kernel carries its slot/ring formula, and nothing is allocated device-side |
| `core/qwen4_dmtp_test.py` | the DMTP seam (`HYPER_QWEN4_DMTP`, exact `1`, off) falls through to today's block-40 draft chain, naming the missing separate-file loader, tap capture, block forward and rejection sampler |
| `core/qwen4_draft_sync_test.py` | a guess skips its pre-step stream drain only when `cover()` moved no cache and no read is in flight; the second drain that exposes the guess stays |
| `core/qwen4_fused_pick_test.py` | the decode pick runs fused on the card (`fused_pick_rows`, exact argmax / filtered sampling, ids only cross the bus); `HYPER_QWEN4_FUSED_PICK=0` and the eligibility gates keep the host sampler byte-identical |
| `core/qwen4_gdn_ab_unroll_test.py` | `HYPER_QWEN4_GDN_AB_UNROLL=1` gates `gdn_ab_body`'s `#pragma unroll 8` fast loop on n==2048 at both launch sites, arithmetic equal to the runtime loop kept byte for byte; the gain is PENDING a same-binary A/B |
| `core/qwen4_gdn_step_grid_test.py` | the fused GDN step grid (32 blocks x 1024 threads) and its two-phase split behind `HYPER_QWEN4_GDN_STEP_SPLIT` (exact `1`, default off): a one-launch split stays REFUSED (`GDN_STEP_SPLIT_REFUSED_OUTPUT_RMS`) because the output RMS `os = ((po[0]+po[1])+po[2])+po[3]` is head-wide over `sho[128]`; phase 1 keeps the warp-local reductions and lane maps and writes columns to preallocated scratch, phase 2 forms each `po[g]` with one warp over that scratch and writes the convolution tail after the kernel boundary; pins arm-off identity, snapshot/tail dedup, `sigmoid(z)` and the once-only stored-`a[h]` decay; device 0-ULP `qwen4_gdn_test` gate PENDING owner build |
| `core/qwen4_gemv_group_test.py` | decode expert groups are sized by entries (`rows_ x n_used_`), never clamped back to `rows_`; the persistent lane stays behind `HYPER_QWEN4_MOE_PERSISTENT` with today's sequence as refusals, and the batch-token line is one fd write |
| `core/qwen4_graph_split_test.py` | `HYPER_QWEN4_GRAPH_SPLIT` plans a real two-graph cut for the mixed lane (pre ends at `moe_sum()`, post is `moe_add()`), every refusal keeps today's eager `moe_card()` byte for byte, and graphs.cpp captures the two bodies |
| `core/qwen4_gr_fast_test.py` | `HYPER_QWEN4_GR_FAST` (default on, `=0` disarms) takes the float4 routed sum and hyper-connection tail write with the scalar expression and order; every refusal falls back, and the unported K-quant down stays named |
| `core/qwen4_hc_arm_docs_test.py` | a hyper-connection arm's documented default is the one it runs: `HYPER_QWEN4_HC_FUSED` is on by default (`=0` the control, three launches a read) in both the reader and `qwen4_hc.hpp`, the pinned five-launch plan is named as over-counting the shipped read and the owed flip is recorded, and `HYPER_QWEN4_HC_TWO_LAUNCH` / `HYPER_QWEN4_HC_RPW1` are on by default in code (`env_on`) and in the header, same-binary A/B still owed |
| `core/qwen4_hc_merge_inject_test.py` | `HYPER_QWEN4_HC_MERGE_INJECT` (default on; `=0` is the control) forms `b = 2*sigmoid(raw/4)` in the fused write-back for the pinned shape only; every refusal runs `hc_combine_norm_q8` / `hc_combine` unchanged |
| `core/qwen4_hc_wide_test.py` | the decode-window widening of the small hyper-connection kernels (`hc_pre_q8` 1->8 blocks, `hc_mean_q8` 8->32, folded up 16->32, float4 tail 2->8 at one row) keeps every per-row walk bit-identical and leaves rows past the window at 256 threads; splitting the grouped RMS sum or the fused write-backs is refused by name (pinned 256-partial tree, in-place aliasing) |
| `core/qwen4_kv_snapshot_pack_test.py` | `HYPER_QWEN4_KV_SNAPSHOT_PACK` (off, exact `1`) saves pooled indexer rows at resident-effective density, 7,920 -> 7,326 B/tok at the shipped shape, off byte for byte; the engine's `snapshot_quantum()` is 4 while armed and 1 otherwise, and `park()` ends a packed blob on that boundary instead of refusing; a host simulation proves the round trip and the boundary law |
| `core/qwen4_lin_path_test.py` | `HYPER_QWEN4_LIN_PATH=1` only prints which dense GEMM a prefill takes (mmq-tc, native_mmvq, float) with a cap, read once; it instruments and changes no computation, and off formats nothing |
| `core/qwen4_rows_path_test.py` | `HYPER_QWEN4_ROWS_PATH=1` only prints which launch took an expert down of a prompt's routed rows (a cached class run or a staged round) - its matrices, rows, widest expert and the path (mmq) - capped read once; both down `mmq_->mul` sites are covered, the three other projections are not, and off formats nothing |
| `core/qwen4_lm_head_batch_test.py` | the LM head reads `output.weight` once for a whole verify window (one `lin()` / multi-column `native_mmvq` launch, no per-row form and no batch arm) |
| `core/qwen4_multi_seg_batch_test.py` | `HYPER_QWEN4_MULTI_SEG_BATCH` (off) lands the arm, names the seam and the two blockers once, then runs today's per-row engine calls unchanged; no branch claims a fused slot window |
| `core/qwen4_orphan_arms_test.py` | the dead `HYPER_QWEN4_CAPTURE_MISS` / `HYPER_QWEN4_LAYER_GRAPH` arms stay absent from `runtime/cli`, `--defaults` and `--help`; the graph-split successor keeps its reader and rows |
| `core/qwen4_pick_split_test.py` | `HYPER_QWEN4_PICK_SPLIT=1` splits only the argmax reduction across blocks, ticket-merged in id order (ties to the lowest id); histogram, top-k/top-p and the draw stay in the one block |
| `core/qwen4_ple_cache_rows_test.py` | `HYPER_QWEN4_PLE_CACHE_ROWS` N>0 sets the 8-way row cache's bytes at the loaded table's stride, clamped to `kPleDefaultCacheBytes`; unset, zero or negative is today's budget, and the I/O slab and chunk bounds never move |
| `core/qwen4_ple_early_issue_test.py` | `HYPER_QWEN4_PLE_EARLY_ISSUE=1` moves PLE issue to before the embed in `read()` and `run()` through the one `ple_issue_rows()` builder, still one bounded ahead batch; off keeps layer 0's head |
| `core/qwen4_attend_mask_walk_init_test.py` | `AttendMaskWalk::init()` counts and ascending-checks the selection in one pass (one load an entry, `prev` for the tail test); the two-pass form's second loop and last-entry reload stay gone, the count never breaks on an inversion, and `next()`'s fallback scan is untouched |
| `core/qwen4_ple_guess_prefetch_test.py` | each draft guess's PLE row is queued by `Engine::prefetch_guess()` as it lands (and the verify window by `prefetch_window()`), under the `HYPER_PLE_PREFETCH_DECODE=0` control; the other three units keep the no-op default |
| `core/qwen4_prefill_cpu_share_test.py` | `HYPER_QWEN4_PREFILL_CPU_SHARE` is a thread ceiling on the one CPU pool (unset 32, `=0` the auto-count control, clamped to the machine and the pool's own size), never a second pool |
| `core/qwen4_prefill_share_width_test.py` | the reference engine's expert width at `moe_rows()`: `HYPER_QWEN4_PREFILL_CPU_SHARE_NT` unset / `0` is today's decision, the measured width is 32, and a chunk past 6144 is not the CPU share's |
| `core/qwen4_prompt_event_sync_test.py` | `HYPER_QWEN4_PROMPT_EVENT_SYNC=1` turns only the three provable prompt reuse drains into waits on one lazily created member event; the other true host drains stay, with their reasons in code |
| `core/qwen4_decode_event_sync_test.py` | `HYPER_QWEN4_DECODE_EVENT_SYNC=1` records the keep/keep_step wait on an event and follow() takes it only before handing a slot to the follower, so its host scan overlaps the GPU tail; the draft/window host-read drains stay |
| `core/qwen4_qsa_multi_test.py` | `HYPER_QWEN4_QSA_MULTI` pair (hist/count/emit select, staged score tile) stays off by default; both pipelines are carried and an eager 1..8-row call hands its own positions to the pair at_, while the arm-off, no-position and shape refusals keep today's selection, one radix tie rule in `select.cu`, and `--defaults` / `--help` name it |
| `core/qwen4_serve_emit_test.py` | the per-token serve emit is one hand-formatted fd write (`emit_token_line`), never `printf` + `fflush`; the other stdout writers still flush, and the other three units keep their own emit |
| `core/qwen4_spec_cost_test.py` | `HYPER_QWEN4_SPEC_COST` (on by default; unset and empty stay on, only `=0`/off/no disarm it) chooses the MTP window by per-width round-cost EMA over three context buckets, acceptance-by-probability `a(p)` and `E_j / cost(j+2)`; `=0`/off/no keeps the acceptance-only gate byte for byte |
| `core/qwen4_spec_cost_step_test.py` | both SPEC_COST feeds read the arm once from `spec/cost_window.hpp`: the single-sequence step passes the round's width and the drafts' probabilities, the batched serve step passes probs (only with `HYPER_QWEN4_HEAD_SUBSET` off) and a gated clock, after `keep_step()` |
| `core/qwen4_stage_lookahead_test.py` | the grouped prompt read stages layer L+1's experts while L runs, waiting on that slice's event only at L+1; the second slice comes from free VRAM only, or the read stays sequential |
| `core/qwen4_subset_prob_gate_test.py` | the head-subset prob gate (TODO.md R8, option (c)) |
| `core/qwen4_replay_test.cpp` | which Qwen4 layers have their launches recorded and replayed - GDN and (now) attention, never block 1, mode 2 replayable now its dense() fallback copies from page-locked memory, mode 3 still eager - and that the rule is wired to `Layer::fixed` with an attention recording banded by `room()` |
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
| qwen4 ports (2026-12-10) | `cpu_path_layout_test` CPU expert tile counters a cache line apart, stack store at decode shapes, `cpu_q5k_test` Q5_K 8-row parity, `cpu_silu_test` vector silu error bound and dispatch refusals (2026-12-11), `cpu_quant_test` vector Q8_K quantizer codes bit-identical to ggml's scalar reference and dispatch refusals (2026-12-11), `moe_fused_iq_test`, `moe_persistent_test`, `hc_gr_fused_test`, `hc_plan72_test`, `hc_merge1_test`, `attend_two_cells_test`, `gdn_wide64_test`, `prefill_mmq_down_test`, `qsa_select_radix_test`, `qwen4_seq_state_test` per-sequence sizing and admission, `qwen4_ple_ahead_test`, `qwen4_mapped_tier_test`, `qwen4_video_frames_test` (video frame sampling and its refusals), `fat_build_lanes_test` the two fat-build lane lists |

## Adding a test

1. Pick the folder by the fact.
2. Name it `<subject>_test.<ext>`; the panel discovers it.
3. Use `tests/lib/check.hpp` (C++) or `tests/lib/suite.py` (Python).
4. Compiled: register it with `hyper_add_suite_test` in `CMakeLists.txt` and list it in
   `tests/run/hyper-tests.ps1` and `tests/run/hyper-tests.sh`.
5. Add one line to the catalogue above.
6. `tests/run/precommit.ps1` must be clean.
