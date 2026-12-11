# Qwen4 engine rules

This is the rule sheet for the Qwen4 unit in this folder. The code is here, not
in `src/hyper/`; the parent build compiles it through the generated wrappers in
`src/hyper/shell/gen/qwen4/` into the `hyper_qwen4` library, and this folder
carries no `CMakeLists.txt` of its own.

Qwen4 is the primary model from 2026-12-04 (owner order). Read this page before
touching the unit. Every number below came from a recorded run; none is invented
and none is copied from another arch.

**The model itself is `MODEL.md` beside this page.** It is the architecture of
Qwen4-35B-A3B as its GGUF declares it: every shape key, every tensor and its
bytes, the graph of one block, the GDN, QSA, MoE, hyper-connection and PLE
maths, the KV and indexer arithmetic, and the per-token byte and FLOP totals.
Read it before any optimization: the byte totals, not the FLOP totals, decide
what is fast on this rig. `ARCH.md` beside this page is the digest that comes
first: shapes, byte totals, the 15 arithmetic traps, the lane/OS/CPU-instruction
matrix, and the never-list. `AGENTS.md` (this page) is the rule sheet for the code;
`MODEL.md` is the specification of the model the code must not misread.

## Compatibility resolver

This engine has one compatibility resolver, split by role across `platform/`:

- `platform/gpu_lane.{hpp,cpp}`: the lane table `kLanes` and `gpu_lane(cc)`; one row a
  compute capability, with its `windows` flag and every capability bit it has.
- `platform/gpu_tier.hpp`: the variant registry `kLaneRules`, one rule a lane, mapping
  a lane to the kernel tier it may run and its portable fallback.
- `platform/device.cu`: the `cudaDeviceProp` read, the driver and toolkit report, and
  the `gpu_arch_problem()` / `cuda_arch_problem()` refusals.

The inputs are the card's compute capability, its `cudaDeviceProp` (shared memory,
threads, registers, `luid`), the toolkit and driver, and the lane's `windows` flag. The
OS split itself is compile time, `_WIN32` against `__linux__` (`platform/memory.cpp`,
`platform/utf8_path.hpp`). Subsystems ask the resolver; they never read the card.

Every kernel, cache policy, KV format, graph path and staging path this engine adds
must have an optimized variant for each architecture that needs one and a correct
fallback for every other supported lane and for both Windows and Linux. No code here
may assume the owner's lane (sm_86) or Windows; a hardcoded architecture check outside
`platform/` is a defect. A region that cannot run on a lane is refused by name through
the resolver, never skipped silently.

## 1. Scope

The unit owns:

| piece | files |
| --- | --- |
| unit, geometry, loader, trunk | `model/qwen4.cpp`, `qwen4.hpp` |
| layout and shape refusals | `model/qwen4_layout.hpp` |
| delta-net host rule | `model/qwen4_math.hpp` |
| hyper-connections | `hyper_connections/qwen4_hc.cu`, `hyper_connections/qwen4_hc.hpp`, `hyper_connections/qwen4_hc2.cu`, `hyper_connections/qwen4_hc2.hpp` |
| PLE reader and block | `ple/qwen4_ple.cpp`, `ple/qwen4_ple.hpp`, `ple/qwen4_ple_block.cu`, `ple/qwen4_ple_block.hpp`; split into `ple/reader/`, `ple/block/`, `ple/prefetch/` (2026-12-09) |
| QSA indexer | `attention/qwen4_qsa.cpp`, `attention/qwen4_qsa.hpp`; the device code is `attention/qsa/{pool,score,select,cache}.cu` and the tier plan is `attention/qsa/{tier,raw_store}.cpp` (2026-12-09) |
| attention | `attention/qwen4_attend_mask.cu`, `attention/qwen4_attend_mask.hpp`, `attention/qwen4_attend_flash.cu`, `attention/qwen4_attend_flash.cuh`, `attention/qwen4_attend_flash.hpp` |
| fused GDN step | `gdn/qwen4_gdn.cu`, `gdn/qwen4_gdn.hpp` |
| MTP packaging | `drafter/qwen4_mtp.cu`, `drafter/qwen4_mtp.hpp` |
| shared expert, profiler, replay | `experts/qwen4_shexp.cu`, `experts/qwen4_shexp.hpp`, `model/qwen4_profile.cpp`, `model/qwen4_profile.hpp`, `model/qwen4_replay.hpp` |
| tests | the four `qwen4_*_test.cu` plus the two header-only host tests under `tests/engines/qwen4/model/`, the three quant tests under `tests/engines/qwen4/kernels/`, and the host and tool tests under `tests/engines/qwen4/host/` and `tests/engines/qwen4/tools/` |
| host KV and disk tiers | `cache/kv_host/{page_table,arena,kv_tier,prefix,lru,draft_ring,park_store,gather}`, `cache/disk/{expert_file,park,queue,bounce,page_io}` (2026-12-09) |
| net load | `runtime/net_load/{classes,report,policy,schedule,schedule_glue,balancer,batch,arbiter,traffic,probe,solver,fit}` (2026-12-09) |
| expert brain | `experts/brain/{conductor,tiers,preload,heat_map,activation}`, `experts/policy/{value,admit,evict,predictors}` (2026-12-09) |

Rules:

- It never edits another arch's unit, tests, defaults or registry row.
- It never edits shared code without the shared-change measurement: a change in
  kernels, platform, the GGUF reader, the conversation store or the protocol is
  measured on all four arches with a same-binary A/B.
- Duplication is preferred over sharing. If Qwen4 needs different behaviour,
  copy the code here rather than parameterise a shared file.
- The only doors out are the `Engine` interface and the one registry row.

## 2. Traits that produce fluent wrong text if copied

A copy from another arch that keeps its own version of one of these still loads,
still runs, and still answers, wrongly.

| # | trait | exact fact | where it is pinned |
| --- | --- | --- | --- |
| 1 | GDN output gate | `sigmoid(z)`, never `z * sigmoid(z)` or SiLU. `z` is the last 4096 columns of `attn_qkv_gate`. The unit calls the shared `gdn_step` with a gate of 1, divides out `silu(1) = 0.7310585786300049`, then multiplies by `sigmoid(z)` | `model/qwen4.cpp` (the GDN block); `model/qwen4_math.hpp` (the host rule); `qwen4_gdn_math_test` |
| 2 | state decay | `ssm_a` is already `-exp(A_log)` in the file. Multiply and exponentiate once; do not negate or exponentiate again | `model/qwen4.cpp` (the state decay); `qwen4_gdn_math_test` |
| 3 | attention query | `attn_q.weight` is `[q(256) \| gate(256)]` interleaved per head, 16 heads, 8192 wide. Head `h` is q at `h*512 + 0..255`, gate at `h*512 + 256..511`; the output gate is `sigmoid`, applied at stride 512 | `model/qwen4.cpp` (the query/gate split and its output gate) |
| 4 | hyper-connection gamma | stored folded as `1 + w`. The stored F32 value is the multiplier; do not add 1. `blk.0.hc_attn_norm` mean 0.9396, `output_hc_norm` mean 3.3672 | `hyper_connections/qwen4_hc.hpp` (the folded-gamma note); `qwen4_hc_math_test` |
| 5 | hyper-connection collapse and re-attach | branch input is the mean over the 4 streams, `h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]`; write-back is `X + b*h` with `b = 2*sigmoid(z/4)`, one `b` a stream. The mix is scaled by `1/4` on both paths; the carry is identity with no cross-stream matrix | `hyper_connections/qwen4_hc.hpp` (collapse and re-attach); `qwen4_hc_math_test` |
| 6 | QSA key pooling | a block key is the mean of its 4 raw keys taken BEFORE RMSNorm and BEFORE RoPE, then rotated at the block's first position `4b` | `attention/qwen4_qsa.hpp` (the pooling note); `qwen4_qsa_test` |
| 7 | QSA score | unweighted rectified sum: `(1/sqrt(128)) * sum_h ReLU(q_idx[i,h] . kbar_b)`. No learned head weight, no softmax, no output projection | `attention/qwen4_qsa.hpp` (the score note); `qwen4_qsa_test` |
| 8 | QSA selection | top 512 complete blocks (2048 tokens at ratio 4) plus the trailing incomplete block, always. No sink block, no local window; below 2049 positions every block is selected | `attention/qwen4_qsa.hpp` (`kQsaTopBlocks`, the selection note); `model/attend.cpp` (the selection call, moved there on 2026-12-09); `qwen4_qsa_test` |
| 9 | compression ratio | `compress_ratios = 4` pools indexer keys only. The attention KV stays one K+V row a token | `attention/qwen4_qsa.hpp` (`kQsaRatio`); `model/qwen4.cpp` (the layout read) |
| 10 | block 40 | the MTP block, not a trunk layer. The block is optional: a 40-block file with no nextn block loads trunk-only with the drafter off (`plan_nextn`). When present, `n_layer = block_count - nextn_predict_layers = 40`; block 40 has its own attention, MoE, hyper-connections and six `nextn.*` tensors, and must never enter the trunk loop | `qwen4.hpp` (the block table); `model/qwen4_layout.hpp` (`plan_nextn`); `model/qwen4.cpp` (block 40) |
| 11 | indexer RoPE pairing | the indexer query and pooled block key rotate with qwen4's rope type, pairing value `p` with `p + rotary/2`. An interleaved `(2p, 2p+1)` rotation keeps the same angles, so the error hides below 2049 positions | `attention/qwen4_qsa.hpp` (the RoPE pairing note); `qwen4_qsa_test` |
| 12 | indexer cache lifetime | the indexer cache tracks the attention cache cell for cell: one raw 128-value key a token, one pooled key a block. It is part of a saved conversation | `attention/qwen4_qsa.hpp`; the session save and load paths |
| 13 | block 40 attention | the reference block 40 is a QSA layer with its own indexer, not a dense layer | `model/attend.cpp` (block 40 runs the same selection rule) |
| 14 | KV format and QSA | every KV format has both arms: a tiled flash sparse kernel (sm_80 and up) and a portable mask sparse kernel (every lane). q4_0, q8_0 and fp16 all select the QSA top blocks, split and one-launch arms included. There is no "q8_0 and fp16 have no sparse kernel" refusal: `attend_flash_q8/f16` and `attend_mask_q8/f16` take the selection index (`model/attend.cpp`, "Every KV format has both arms"; the dispatch moved there on 2026-12-09). Corrected 2026-12-08: the old line described a state before the q8/f16 sparse kernels landed | `model/attend.cpp` (the KV dispatch); `attention/qwen4_attend_flash.cuh`, `qwen4_attend_mask.cu` |
| 15 | MTP input and kept rows | block 40's input copy takes the same event guard as the base draft path, and the drafter's row count never exceeds the rows actually kept | `model/qwen4.cpp` (the MTP input guard) |

Two more, easy to miss:

- There is no `attn_norm`, `post_attention_norm` or `output_norm` tensor in this
  file. The final norm is the four-stream `output_hc_norm`.
- The MTP input is the trunk's pre-final-mixer four-stream residual (`mtp_h_`),
  not the final mixer's 2048-wide output.

## 3. Streaming invariant for the n-gram table

The table is `per_layer_token_embd.weight`: 160,003,584 rows x 128 values,
IQ4_NL, 72 bytes a row, 11,520,258,048 bytes = 10.73 GiB, the whole of shard 2.
It is model weights, not a cache that may be dropped.

- Rows come from a read-only mapping of the shard by default: the pages live in
  the OS file cache, are evictable, and are never copied whole into the process.
  `HYPER_PLE_MMAP=0` keeps the positioned path: unbuffered `ReadFile` on
  4096-byte aligned pages, completed through an I/O completion port.
- It is never uploaded to VRAM and never held whole in private RAM.
- A change that makes the table resident in private RAM or VRAM is a defect.
  A read-only mapping is not residency.
- `HYPER_PLE_RAM=1` is the opt-in preload for machines with spare RAM: it advises and touches the
  mapped extent into the OS file cache at open. Unset/off keeps the default NVMe demand path; the
  cached pages stay evictable, and this is not a private or VRAM copy. `HYPER_PLE_MMAP=0` remains the
  unbuffered positioned NVMe control.

Numbers to preserve: 16 rows a token (1,152 bytes of useful rows); measured
decode cost 43.2-45.1 KiB a token, flat; private bytes flat at 8100 MB over 400
decode steps.

## 4. Performance protocol

- The clock is the engine's own: `sum(dec_tok)/sum(dec_ms)` from `TEL reqend`
  when the build prints it, else the engine's per-request line.
- One variable per run, same prompt, same config, same binary. A claim needs a
  same-binary A/B. `tools/qwen4_ab.py` runs the arms and reports median, p10
  and p90 with a 5 percent noise band.
- Unmeasured stays PENDING. A number from another arch is never quoted here.
- Reproducibility first: set `HYPER_SPEC_FIXED=1` and `HYPER_FREEZE_EXPERTS=1`
  for any identity test or A/B. Without both, a repeat diverges.
- `HYPER_QWEN4_PROFILE=1` (`all` arms every call) is off by default and free in
  a same-binary A/B (on 716.4, off 711.4 t/s, warm).
- `HYPER_QWEN4_PLE_EARLY_ISSUE` is on by default (2026-12-10): it issues a call's PLE rows at the top of
  the forward, before the embed and layer 0, instead of at layer 0's head. It moves only WHEN the read
  starts: the layer-1 gather, the reap of the batch and the read-it-myself fallback are unchanged, the
  batch is still one ahead() bounded by `kPlePagesInFlight`, and the rows are hashed by the same builder
  the head used. `=0` is the control: the pre-flip issue point byte for byte. The layer-major prompt read (>= 1024 tokens) and the batched `step()`
  are left where they issue today: `read_ids()` already queues that span before layer 0, and a step's rows
  cross sequences. The per-call A/B is PENDING.
- `HYPER_QWEN4_SPEC_COST` arms the cost-aware MTP verify window (TODO.md N4,
  `spec/cost_window.hpp`): each draft's probability is priced through the measured
  acceptance a(p), each verify width by its own measured round time in one of three
  context buckets (< 6144, < 24576, longer, a round over 3x a width's cost counting
  0.1 of a sample), and the chain goes on only while one or two more drafts could
  still beat the best width seen. It chooses which rows are verified and nothing
  else, so the answer is unchanged. On by default (2026-12-10 speed pass): unset and
  empty stay on, and only 0/off/no disarm it, keeping the acceptance-only gear byte
  for byte. Build and same-binary A/B are PENDING.
- `HYPER_QWEN4_PROFILE=decode` samples a bounded window of 1..8-row calls
  (`HYPER_QWEN4_PROFILE_STEPS`, default 24) and prints one per-stage report with
  count, median, p90 and total, then the top-level sum against the wall per call.
  While the window is armed the engine runs its groups without graph capture,
  because an event inside a capture is illegal. Off by default; the default path
  reads one bool a call and nothing a stage.
- `HYPER_QWEN4_GDN_STEP_SPLIT` (exact `1` only, off by default) runs the fused GDN step as a two-phase
  column split: phase 1 keeps every warp-local reduction and lane map of the row-loop body over global
  scratch, a separate head epilogue forms the output-RMS quarters in today's order (the one-launch split
  that cannot form `os` was refused by name, `tests/core/qwen4_gdn_step_grid_test.py`). Rows 1..8 only;
  capture-time or capacity scratch refusals fall back to today's launch by name. Device 0-ULP gate and
  same-binary A/B are PENDING the owner build.
- `HYPER_QWEN4_LIN_PATH=1` prints one `lin_raw` line a call naming which of the six
  decision classes the dense linear took, capped at 64 lines a process. Off is one cached
  bool read a call. It is an instrument, and an instrument is not free: two same-binary
  runs owe the proof that it costs nothing. Zero t/s expected, because it changes no
  arithmetic. Purpose: prove dense Q8_0 prefill already takes the mmq-tc int8 path, so the
  win is not a new kernel (R14 census,
  `qwen4-upstream/w8a8-prefill-vs-ours.md`). Build and A/B are PENDING.
- `HYPER_QWEN4_ROWS_PATH=1` prints one `ROWSPATH` line a down dispatch of a prompt's routed rows - the site
  (a cached class run or a staged round), the launch's matrices, the rows its activation covers, its widest
  expert and the path taken (mmq today) - capped at 64 lines a process. Both down `mmq_->mul` sites are
  covered and the three other projections are not; off is one cached bool read a dispatch. It is an
  instrument, and an instrument is not free: two same-binary runs owe the proof that it costs nothing.
  Zero t/s expected, because it changes no arithmetic. Purpose: give the fused-down slice (F2) a number
  before its A/B, since the prefill profile's one `experts` bucket mixes routing, staging, gate/up and down
  (`qwen4-upstream/fused-down-f2-design.md` section 4). Build and A/B are PENDING.
- `HYPER_QWEN4_PROMPT_EVENT_SYNC` (`runtime/prompt_event_sync.hpp`) is on by default (2026-12-10): it
  takes three of `runtime/engine/prompt.cpp`'s 17 stream drains to events: the staging stream's last copy
  and the rows stream's copies are recorded and waited on `st_`, so the drain the free path already takes
  proves them, and one drain the file asked for twice is asked for once. The other 14 are host
  dependencies and stay, each named in the code - including the two pinned embed refills, because `h_r_`
  has writers outside a read and so its last copy is not provable from that file. `=0` is the control:
  today's path statement for statement. Identity and the lab A/B are PENDING.
- `HYPER_QWEN4_DECODE_EVENT_SYNC` (`runtime/prompt_event_sync.hpp`, same arm family) is on by default
  (2026-12-11): `keep()`/`keep_step()` record `ev_prompt_` on `st_` instead of draining it, and
  `follow()` waits that event only before handing a slot to the follower (a refill ask or a chosen
  swap's `kAsked` store), so follow()'s claim, decay and victim scan - host work that reads no card
  result - run under the GPU tail the drain used to idle through. The other decode drains stay: the
  draft/window drains guard host reads of the pick and logits right after them. `=0` is the control:
  today's drains statement for statement. Identity and the lab A/B are PENDING; test
  `qwen4_decode_event_sync_test.py`.
- `HYPER_QWEN4_PREFILL_CHUNK` is numeric: 0/unset = the 1024 default (design S2
  A/B, not a flip), >1024..4096 widens `rows_` and wins over prompt-batch and
  chunk-auto, >4096 is refused by name. Control = unset. The gate is token
  parity, not bit-equal logits. Build and same-binary A/B are PENDING;
  test `qwen4_prefill_chunk_test.py`.
- `HYPER_QWEN4_CPU_SILU_VEC` (`experts/cpu_silu.{hpp,cpp}`, audit bc38a312b) is
  exact `1` only and OFF by default: armed, the CPU experts' gate/up epilogue
  buffers the clamped gate/up rows and one AVX2+FMA pass forms
  `silu(g) * u` (degree-9 polynomial exp after ln2 range reduction, reciprocal
  division) instead of a scalar `std::exp` per element. The vector form is not
  bit-identical to the reference; `qwen4_cpu_silu_test` MEASURES and prints
  the max abs/rel error over a swept range (both saturations included) - the
  measured bound is the test's output line, and the owner tolerance call is
  pending, so the default stays off. Unset, any other word, a build without
  the `/arch:AVX2` unit, or a CPU without AVX2+FMA keeps the scalar expression
  byte for byte; GELU and SiTU keep their own expressions either way. Build
  and same-binary A/B are PENDING.
- `HYPER_QWEN4_CPU_QUANT_VEC` (`experts/cpu_quant.{hpp,cpp}`, audit bc38a312b) is
  exact `1` only and OFF by default: armed, the CPU experts' activation rows
  (the gate/up rows from x and the h rows before the down product, in both
  `cpu_experts()` and `cpu_experts_post()`) whose dot type is Q8_K go through
  one AVX2 pass that mirrors ggml's `quantize_row_q8_K_ref` step for step (the
  first element of the largest magnitude carries the sign, `iscale = -127/max`
  by the same scalar division, ggml's magic-add `nearest_int` after one IEEE
  multiply, `min(127, v)` into int8, the per-16 bsums, `d = 1/iscale`, and a
  zero block's `d = 0` with zero qs and bsums unwritten).  `qwen4_cpu_quant_test`
  MEASURES the codes against a scalar transcription of the reference: 47,872
  swept finite codes (all-zero rows, exact .5 ties, first-max sign ties,
  denormals, a 3e38 spike, at widths 256/512/2048) - the codes are
  bit-identical, max abs code diff 0 and whole blocks byte-identical, the same
  under MSVC `/arch:AVX2` and Clang `-mavx2 -mfma` scratch builds (2026-12-11);
  the NaN/Inf rows print 0 differing codes too but are not asserted (the call
  sites' rows are finite).  The default stays off until the owner makes the
  tolerance call.  Unset, any other word, a build without the `/arch:AVX2`
  unit, a CPU without AVX2+FMA, or a non-Q8_K dot type keeps ggml's
  `from_float` byte for byte.  Build and same-binary A/B are PENDING.

- `HYPER_QWEN4_HEAT_EVICT=1` (exact `1` only, DEFAULT OFF - reverted 2026-12-11: same-binary bisect on
  the real 3,987-token RTS prompt = coherent English only with heat+router off, word salad with either
  on; the earlier short-prompt p50/CPU-share "wins" were loop-text draft acceptance): session heat map `heat_use_` zeroed at load, never persisted, incremented at the two existing
  `use_` choke points (moe.cpp classification, rows.cpp prompt fold); pool victim ranking becomes
  expired-lease, then `(heat asc, age desc, rating asc)` - never-used margin-free, flood ask preempts
  coldest warm by name, brain ask keeps warm margins, all exclusions bind. Arm off (control) = today's
  scans verbatim. Test `qwen4_heat_evict_test.py` (82 checks).
- `HYPER_QWEN4_ROUTER_CACHE=1` (exact `1` only, DEFAULT OFF - reverted 2026-12-11: salad bisect, see
  HEAT_EVICT bullet) and arms two follower host-read lanes
  (`runtime/engine/experts.cpp` `follow_loop_lanes()`/`lane_loop()`, `engine.hpp` lane members): a RAM lane
  (`Swap::from >= 0`) and an NVMe lane (mapping or `read_file()`), one pinned buffer a lane allocated in
  `start_swaps()`, read copies the follower dispatches by the ask's own source choice while the follower uploads
  in dispatch (slot-claim) order, so a fast RAM read waits its upload turn instead of finishing first. Prefetch-pool
  (ahead) copies keep today's follower-read path behind that fifo. Ask sites `notify_all` the dispatcher, which
  wakes only the matching lane's cv; pool.cpp's two `notify_one` asks stay (the follower is `swap_cv_`'s only
  waiter in lanes mode). The follower joins its lanes as it exits at the existing destructor stop. Arm off: no
  lane thread or buffer, today's single follower byte for byte. Build and same-binary A/B PENDING; test
  `qwen4_follower_lanes_test.py`.
- Swap-table depth is uncapped (owner law 2026-12-11: no entry depth is a throttle): `swap_` entries
  are cheap host structs acquired grow-on-demand (`swap_acquire()` / `swap_acquire_locked()` in
  `runtime/engine/experts.cpp`: CAS `kFree -> kReserved`, publish `kAsked`, `claim_swap()` returns the
  entry to the free list), so an ask refuses only for a physical reason at its own site (no victim slot,
  a margin, recording), never for entry shortage.  `--expert-swaps N` is a preallocation floor only
  (default `-1`: the derived `kSwapPins` entries; `0`: the seed entry - it no longer freezes the cache);
  the table grows past every floor, and load refuses only a value below `-1`.  Build and same-binary
  A/B are PENDING; test `qwen4_swap_table_test.py`.
- `HYPER_QWEN4_CPU_SHARE_CAP` (`runtime/engine/experts/cpu_share.hpp`, owner order 2026-12-11: CPU share
  LOCKED SMALL) is a hard ceiling on the share `moe_rows()` picks for the CPU, adaptive buckets and a
  fixed `--cpu-share` alike: the picked share is clamped where it is read and the update's own ceiling
  is `min(0.95, cap)`.  Unset or refused (junk, negative, above 1, NaN/Inf) the cap is 0.10 while the
  router cache is armed (read in `moe.cpp`'s mirrored shape) and 0.95 - today's split byte for byte -
  while it is not; an explicit float in [0, 1] is the cap as written.  Picks above the cap are not
  dropped: they stay off `on_cpu_` and take the staged GPU groups, as a share below 1 has always left
  its residual there.  This is not `HYPER_QWEN4_PREFILL_CPU_SHARE` (the worker-pool ceiling) and not
  `HYPER_QWEN4_CPU_QUOTA` (the decode compensation arm, default off: quota + tail-skip 2 rotted output
  within 200 tokens, owner rig A/B - that arm drops experts to the tail rule, this cap changes only
  which lane computes them in the prompt path).  `--defaults`/`--help` rows are owed with the cli
  change; build and same-binary A/B are PENDING; tests `qwen4_cpu_share_cap_test.py`, `qwen4_cpu_share_test`.
- `HYPER_QWEN4_CPU_PREWARM` (`runtime/engine/experts.cpp`, owner idea 2026-12-11: CPU + PCIe + NVMe
  overlap) is exact `1` only and OFF by default (rides the router-cache verdict, reverted 2026-12-11):
  `router_cache_ask` (pool.cpp) enqueues a read-only
  page touch for a mapped NVMe copy (`from < 0 && mapped` - a RAM copy faults no mapping page, and an
  unmapped copy streams through `read_file()` whose pages stay out of the working set) BEFORE its
  `kAsked` store and wakeup, on dedicated thread(s) (`HYPER_QWEN4_CPU_PREWARM_THREADS`, default 1;
  junk/trailing/<=0 keep 1, clamp 4 then a quarter-of-hardware spare floor 1; queue
  `kCpuPrewarmQueueCap` 64 refuse-new, dedup `prewarm_state_` beside `coming_`, counters
  `prewarm_enqueued_/done_/refused_full_/dedup_skipped_`).  The follower and its lanes are unchanged:
  the NVMe lane's `mapped || !read_file(...)` memcpy finds the faults already paid.  The miss-promote
  ask in moe.cpp enqueues nothing (same handover fields, site outside this slice - router only by
  name).  `--help`/`--defaults` and launcher rows are owed by the orchestrator; build and same-binary
  A/B are PENDING; test `qwen4_cpu_prewarm_test.py`.
Prefill is a separate bar: 2000 t/s or better (owner order, 2026-12-04). Measured
warm prefill is 1,056 t/s at 12,252 tokens, up from 763. At 2000 t/s a token
must cost 0.5 ms. Recorded stage costs: mask walk 2.0 ms a row at 131072; PLE
rows 0.69 ms a token cold; PLE per-token kernels 0.358 ms; expert staging
0.346 ms; GDN 0.162 ms a token. The cold first read after a load is 8.3 s of
serial page faults, a prefetch problem, not steady state.

The QSA score stride is the call's own complete-block count on the eager prompt
path (`qsa_score_stride`), so a short call scores no block it cannot finish; a
recorded graph keeps `room()`'s count because its grid was baked for the whole
position band. `room()` doubles only at a power of two, so a call ending just
past one used to score up to 1.33x the blocks it can complete, about 1.30x over
a 16k read. One variable feeds the score kernel's stride, its block bound and
the selector, never two. Pinned by `qwen4_qsa_test`.

Host budget: CPU expert path 24.1 / 24.8 / 26.9 GFLOP/s at 4 / 11 / 16 threads
(IQ4_XS/Q5_K band); 267 expert misses 63-70 ms a step, about 16 t/s with
everything else free. A six-thread expert-path measurement is PENDING.

## 5. Tests that pin the traits

- `qwen4_geometry_test`: the `qwen4exp` shape and every refusal.
- `qwen4_gdn_math_test`: the host rule, pins trait 1.
- `qwen4_gdn_test`: the fused GDN step against the four-call sequence.
- `qwen4_hc_math_test`: folded gamma, the mean over four streams, pins 4 and 5.
- `qwen4_ple_test`: the 64-bit hash, nine row formats, the ternary refusal, the
  bounded streaming read.
- `qwen4_ple_block_batch_test`: a chunk equals one call each, bit for bit, and
  the block issues 6 launches a chunk. Needs a card, skips 77.
- `qwen4_qsa_test`: pool before norm before RoPE, the rectified score, top-512
  with ties. Pins 6, 7, 8 and 9.
- `qwen4_qsa_gpu_test`: device selection equals the host oracle.
- `qwen4_attend_mask_test`: sparse against dense with an empty selection;
  agrees to 1.2e-7.
- `qwen4_attend_mask_walk_test`: the selected-block walk equals the prefix scan
  over 149,218 host checks; pins the prefill mask.
- `qwen4_kv_formats_test`: q4_0, q8_0 and fp16 row and token bytes, and the
  refusal of an unknown format by name.
- `qwen4_block_batch_test`: block 40's batched attention through one
  `block_attend()`; needs a card, skips 77.
- `tests/arch/registry_parity_test.py`: the family rows agree.

## 6. Forbidden

- No constant from the 2560-wide Flash-Next sibling: no 2560 embedding,
  160-wide PLE head, 320,001,536 rows, 90-byte rows, or 48 blocks.
- No borrowed sibling kernels. The inherited `ple_reader`, `idx_pool_kernel`,
  `gr.cu` and the Flash-Next MTP code are not this model.
  (Both lines name a sibling because a copy of its constants loads, runs and
  answers wrongly; the origin is recorded in `PROVENANCE.md`.)
- No edit to another arch's unit, defaults, tests or registry row.
- No lowering of the context. 131072 is the shipped run; 1M is capability, not
  target, on this 8 GB card.
- No q4_0 KV change without an owner order. q8_0 and fp16 are opt-in.
- No new resident copy of the n-gram table, in RAM or VRAM.
- No silent fallback that changes the model. A KV format without the sparse
  kernel is refused by name, and a missing tensor fails the load.
- No adding a `CMakeLists.txt` to this folder. The parent builds it from
  `BUILD.txt` through the generated wrappers; a second target list would drift.

## 7. Definition of done

A change is done when:

1. The engine builds and the fast lane passes; a GPU change also passes its
   hardware test.
2. The change ships a test that fails when reverted, and no other arch's test
   was edited.
3. A speed claim has a same-binary A/B with the engine clock and one variable.
4. The docs that state the fact are updated in the same session: this page,
   `ARCHITECTURE.md`, or the model page.

Status lives in the workspace status record; phases and the dispatcher contract
in the roadmap; the file's numbers in the model fact table; measured speed in
the host-budget and expert-ceiling records. Do not invent a number that is not
in one of those.
## 8. Ecosystem coverage (owner order 2026-12-07)

This engine is the engine for Qwen4-35B-A3B, https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF.
Users download that model's published files, not our reference quant, so the
engine must run every GGUF published for it, on every supported lane.

- Quant types are never removed and never narrowed. A type another arch keeps is
  compiled here too; NVFP4 stays on every arch.
- Before claiming coverage, list the model's published files (the Unsloth repo plus
  the third-party authors users actually pick) and mark each NATIVE, CONVERTED or
  REFUSED. A 35B file converted at load does not fit the rig, so for the user it is
  REFUSED; say so rather than calling it supported.
- The same survey covers the non-weight assets: chat template, tokenizer, mmproj,
  draft/MTP head, generation config. Each one is read correctly or refused by name.
  Silently ignoring one is a defect.
- A gap goes into `TODO.md` under W11, ranked by how many published files hit it.
- The GGUF is the source of truth. The tokenizer, merges, special tokens, chat
  template, generation hints, heads and projector are read from the file at load,
  once, and run natively. No per-model template in code, no required side file.
  A missing key falls back to a named default printed once, or refuses by name
  with the missing key; never another model's template.
- Memory is the user's, not the rig's. Never refuse a file because it does not fit
  this 8 GB / 32 GB machine: print the resident estimate and let the machine
  decide. A 24 GB card with 96 GB RAM running a Q8_0 or BF16 set at full size is a
  normal case, and a full-precision file must load when it fits.
- Coverage is not claimed from a dispatch table. It needs a load record per type on
  a real lane, and a parity check before the type is called working.

### Wide-compatibility order (2026-12-08, binding)

The engine is a wide-compatibility engine for `qwen4exp`, not a single-file runner.
It must serve every published quant, every finetune, and a frankenstein (per-tensor
mixed types) if the loader can run each type; the quant dispatch is never narrowed.
It must also run custom draft/MTP heads (separate file), and an mmproj vision
encoder loaded in host RAM and run on CPU, fast enough to be usable. It serves on
port 8080 as an OpenAI-compatible endpoint for any agentic harness, at any context
up to what the file declares (131072 shipped, up to 1M). The default preset must
already be the fast point on the target hardware; flags exist to adjust, never to
make it fast in the first place.

- A frankenstein is supported when every tensor's type is in the native table; the
  loader reads per-tensor types, not one trunk type. A type it cannot run is named
  and refused, never silently converted except the documented BF16 host fallback.
- Do not bake a value a finetune or frankenstein may legally vary: keep `n_expert`,
  `n_used`, MTP present/absent, and the per-tensor types read from the GGUF. Bake
  only the shape this family pins (hidden 2048, 16/2 heads, head_dim 256, conv 8192).
- Vision is a real feature, not a refusal: the mmproj encoder runs on CPU in RAM,
  and the picture-row path must be wired so `--images` answers, at speed.
- The default lab preset carries no memory flags: the auto plan is the fast point.


## 9. Model profile

This engine runs one model shape. It is not generic, and a shape change is a new
port, not a flag.

| fact | value | source |
| --- | --- | --- |
| trunk blocks / MTP | 40 trunk + block 40 (MTP), never in the trunk loop | `model/qwen4_layout.hpp` (the 40-block check); `model/qwen4.cpp` (the block loop) |
| hidden width | 2048 | `model/qwen4_layout.hpp` (`Qwen4Shape`) |
| attention | 16 Q heads, head/value 256, rot 64, rope base 1e7, sections 11/11/10/0 | `model/qwen4_layout.hpp` (the remaining shape keys) |
| QSA indexer | MQA, 128-wide, top-k 2048 tokens (512 blocks at ratio 4) | `model/qwen4_layout.hpp` (the indexer keys); `attention/qwen4_qsa.hpp` (the geometry constants) |
| MoE | 256 experts, 8 routed + 1 shared | `model/qwen4_layout.hpp` (the expert keys) |
| GDN | 32 V heads, 16 QK, head 128; gate is `sigmoid(z)` | `model/qwen4.cpp` (the GDN block); `model/qwen4_math.hpp` |
| hyper-connections | 4 streams, low rank 256 | `model/qwen4_layout.hpp` (the hc keys) |
| PLE table | 160,003,584 rows x 128, 11,520,258,048 bytes | `model/qwen4_layout.hpp` (`kPleTableRows`); `model/qwen4.cpp` (the tensor lookup); `qwen4.hpp` (the block table) |
| KV default | q4_0; q8_0 and fp16 opt-in only | `model/qwen4.cpp` (the KV default) |
| context | 1,048,576 in the file; 131072 is the shipped run | `model/qwen4_layout.hpp` (`context_length`); `ARCHITECTURE.md` section 2 |
| MTP count | 0 or 1 nextn block; absent loads trunk-only with the drafter off | `model/qwen4_layout.hpp` (`plan_nextn`) |

Do not break: the GDN gate, the folded hyper-connection gamma, QSA pool-before-norm,
block 40 outside the trunk, and the PLE streaming rule. They are section 2 and
section 3.

## 10. Quant support

`SUPPORT.md` is the claim of record. Its native table, its requant/refusal table and
its published-file survey are the only places a type is declared supported.

- A type change edits `SUPPORT.md` in the same change. Code without the row is not
  support; a row without a lane load record is a claim, not support (`SUPPORT.md`,
  the evidence rule).
- Types are never narrowed (`SUPPORT.md`, the rule list). Every type another arch
  keeps is compiled here, and NVFP4 stays on every arch for RTX 50 users
  (`SUPPORT.md`, the native table).
- A 35B file that must be requantized to BF16 at load is REFUSED for the user, not
  "converted" (`SUPPORT.md`, the requant/refusal table). Say so; do not count it as
  coverage.
- Dispatch rows and byte sizes are proven by `tests/engines/qwen4/kernels/quant_rows_test.cpp`;
  arithmetic parity is PENDING (`SUPPORT.md`).

## 11. Docs duty

Update these in the same session as the change:

| change | file |
| --- | --- |
| a supported or refused type, an asset, a lane claim | `SUPPORT.md` |
| a quant dispatch gap | `TODO.md` W9 |
| a lane state or matrix change | `TODO.md` W10 |
| an ecosystem gap or published-file finding | `TODO.md` W11 |
| a measured number, or its loss | `BENCH.md` |
| a model shape, a tensor, a quant map, a per-token byte or FLOP total | `MODEL.md` |
| a shape, byte total, trap, lane/OS rule or measured stage cost a worker reads first | `ARCH.md` (the digest) and `MODEL.md` (the specification) |
| structure, a moved file, a new module | `ARCHITECTURE.md`, `MODEL.md`, `docs/models/qwen4.md` |
| a new flag, environment arm or default | `--help` in `runtime/cli/main.cpp`, the row in `runtime/cli/defaults.hpp`, and the owner requirement in `../AGENTS.md` |
| a rule in this page | `AGENTS.md` section 8, 9 or 11 |

A promise in a doc that the code does not keep is a defect, not a doc bug. `SUPPORT.md`
already names one: the vision row in `vision/vision_registry.hpp` accepts
`--mmproj` while `GAP.md` P1-2 says the build is not wired.

## 12. Compatibility

Windows and Linux are both supported (`docs/GPU_LANES.md`). Twelve GPU lanes exist:
60, 61, 70, 75, 80, 86, 89, 90, 100, 103, 120, 121 (`docs/GPU_LANES.md`).

- A lane is upgraded only by a run record on that card and that OS. Compile-only and
  PENDING stay PENDING (`docs/GPU_LANES.md`). Lane 86 Windows is the owner rig.
- Linux aarch64 (121) and macOS are REFUSED today (`docs/GPU_LANES.md`).
- CPU fallback is a first-class path, not a crash: expert misses run on the host
  (`experts/cpu_experts.cpp`), and a dense type with no GPU row is requantized to
  BF16 and read by the host gemv (`TODO.md` W9; `runtime/engine.cpp`, the host gemv
  fallback).
- CPU instruction sets are a second matrix (`ARCH.md`, "CPU instruction sets"):
  x86-64 SSE2 and ARM64 NEON are the correct-answer baseline, AVX2+FMA+F16C is the fast
  x86 tier for the 8-row K-quant kernels, AVX-512 is optional with its own guard and the
  same arithmetic. An ISA kernel is compiled in its own translation unit, checks the CPU
  at run time, and returns false so the caller keeps ggml's portable `vec_dot` byte for
  byte. Never gate correctness on an ISA; the scalar reference must agree with every SIMD
  form and the parity test runs it too.
- An unsupported architecture or a type with no path is refused by name, never
  `exit(1)` or a silent wrong answer (`AGENTS.md` section 6).
- A change here must not move another engine's behaviour or speed
  (`../AGENTS.md:8`); if it does, it is a shared change and the shared measurement
  applies.

## 13. Code quality and structure

- Keep the module names in `../README.md`: `model/`, `attention/`, `cache/`,
  `experts/`, `drafter/`, `ple/`, `gdn/`, `hyper_connections/`, `vision/`, `runtime/`,
  `platform/`, `kernels/`.
- One responsibility per file. A file over 800 lines that is not a single table gets
  split (`../AGENTS.md:6`). The two god files were split on 2026-12-09: `runtime/engine.cpp`
  is 527 lines with `runtime/engine/{load,prompt,decode,experts,stage,kv,graphs}.cpp` and
  their `load/` and `experts/` subsplits, and `runtime/main.cpp` became
  `runtime/cli/{main,args,env,serve,session}.cpp`. Only `runtime/engine/load.cpp` (1,061)
  is still over the cap, and it is documented in that file.
- No cross-engine include or link. Gate 1 of the strip is PASS for all 35 compiled
  sources; a new escape is a defect (`TODO.md`, Gate 1).
- Duplicate rather than share. Copying a proven module here and tailoring it is
  allowed; linking another engine in is not (`AGENTS.md:21-23`).
- Comments say why, not what. A fix ships a test that fails when reverted
  (`AGENTS.md`, definition of done; `../AGENTS.md:13`).

## 14. Performance protocol, this engine's own clock

- Bars: prefill 2000 t/s or better (mandatory, owner order 2026-12-04) and decode
  100 t/s now, 200 next (`AGENTS.md` section 4; `TODO.md` W8; workspace bars table).
- The clock is `sum(dec_tok)/sum(dec_ms)` from `TEL reqend`, else the engine's own
  per-request line (`AGENTS.md:90`). Never quote another arch's number.
- One variable per run, same binary, same prompt, same config. A claim needs a
  same-binary A/B with median, p10 and p90 (`AGENTS.md:91-95`).
- Prompt: `the rts-v1 prompt set`. Config: a lab
  config from `hyper-lab/run/`. Set `HYPER_SPEC_FIXED=1` and
  `HYPER_FREEZE_EXPERTS=1` for any identity or A/B run (`AGENTS.md:96`).
- Numbers live in `BENCH.md`. Everything unmeasured is PENDING. Current recorded
  state is prefill 1,056 t/s against a 2,000 bar and decode 48.6 t/s against 100,
  both pre-refactor (`TODO.md` W3).
- Optimization starts only after the engine is wired, stripped and baseline-recorded
  (`TODO.md`, the Program section). Prefill is first: 2,000 t/s means 0.5 ms a token
  (`AGENTS.md` section 4).

## Work list

`TODO.md` beside this file is this engine's open work and is not committed. Read it
before starting, and update it when a task is accepted or finished. This folder uses
the container skeleton in `../README.md`: keep the module names.
