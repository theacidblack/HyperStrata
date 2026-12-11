# Expert streaming design — no residency, worst-first replacement (owner design, 2026-12-12)

Status: DESIGN. Nothing here flips a default. Acceptance bar: beat the
170 t/s floor (modified Poly fork's peak — see TODO W19) on the same
prompt/config with the engine's own clock (`sum(dec_tok)/sum(dec_ms)`),
one variable per run.

## 1. The model in one paragraph

VRAM slots are not a cache that defends its residents. They are transient
homes: a slot holds whichever expert most recently landed there, and the
moment the router picks something else, the coldest/least-used resident's
home is overwritten. Nothing "survives" in VRAM by right — survival is
just not-yet-replaced. The router's pick is the demand signal: picked
experts are loaded just-in-time over the combined PCIe + NVMe lanes and
computed on the GPU. The heat map does not decide *whether* to load; it
decides replacement *order* — worst (coldest, least used) first — because
some expert must occupy the slot until its replacement lands.

## 2. Flow of one token (decode, rows = 1)

1. Router picks 8 experts/layer (scores host-readable after the router
   fence — already true in `moe()`).
2. Pick-time pre-pass asks for every distinct non-resident pick
   (`router_cache_ask`, `engine.cpp:4262`), before any hit launches, so
   copies overlap this layer's compute.
3. Each ask takes the coldest eligible resident of the same trade size
   (same layer first; widen only when the layer has none — bounded scan).
   The victim's slot pointer is nulled at ask time; the incoming copy's
   target is that slot. The slot is free to the.stream the instant the
   ask is stored: no lease, no TTL, no protection window.
4. Source by residency at ask time: a RAM-pool copy rides the RAM lane,
   an NVMe-only copy rides the NVMe lane. Both lanes feed their own
   uploads; the dispatcher never waits on a read or an upload
   (`follow_loop_lanes` discipline).
5. At the expert's point of use, `moe()` waits on that copy's event on
   the compute stream and claims the slot (`wait_and_claim` ->
   `claim_swap`): slot pointer published, heat/age reset, `coming_`
   cleared, pool entry released exactly once.
6. Experts that have not landed by their point of use are CPU-served
   this token (today's path) and still finish under the existing
   `moe_add` join. The copy continues for the *next* pick. A miss is
   never a stall; it is overflow that the stream did not absorb.

## 3. No in-flight cap — the bound is derived, not fixed

`--expert-swaps = 64` (loader refuses >64, `engine_load.cpp:418`) is
deleted as a concept. The in-flight bound is the number of VRAM slots
(`cached_`): every slot can be in flight at once, because a slot being
overwritten is by definition not yet usable — bounding in-flight copies
below the slot count only adds queueing delay in front of a pipe that
has headroom.

Demand vs capacity (1.75 MiB/expert at Q4_K class, lanes ~24 GB/s
combined => ~13,700 experts/s streamable):

| hit rate | copies/token | at 100 t/s | at 170 t/s | lane verdict |
| --- | --- | --- | --- | --- |
| 90% | 32 | 3,200/s (5.6 GB/s) | 5,440/s | fits easily |
| 70% | 96 | 9,600/s (16.8 GB/s) | 16,320/s | fits at 100, saturated at 170 |
| 50% | 160 | 16,000/s (28 GB/s) | 27,200/s | exceeds lanes — CPU absorbs overflow |
| 10% | 288 | 28,800/s | — | stream is a warmer, CPU is the path |

So the stream never *blocks* supply; bandwidth is the only wall, and
whatever the lanes cannot absorb, the CPU computes this token. That is
the graceful-degradation rule: saturation shows up as CPU-served experts
in the stats, never as a queue stall. Hit rate then climbs at the pace
demand naturally reuses landed experts — no admission policy decides,
the router's own reuse does.

## 4. Heat map: replacement order only

- One counter per (layer, expert), zeroed at load (fresh counters —
  law 3), incremented at the two existing `use_` choke points.
- Victim ranking: expired-lease first (none in this design — no leases),
  then coldest: `(heat asc, age desc, rating asc)`. `heat_.colder()`
  already exists; the victim scan becomes argmin over heat, not a
  clock-hand.
- Heat decides order only. It never vetoes an ask: if the coldest
  resident is merely lukewarm, it still dies — the router picked, the
  stream loads. (A never-used expert has heat 0 and is the first victim
  for the *next* ask; that is correct in this model — it was loaded for
  a pick that has not recurred, and the slot is worth more to the
  current pick.)

## 5. RAM experts: start on CPU, finish under GPU

Three tiers per pick, decided at classify time:

- **VRAM-resident** — GPU computes now.
- **RAM-resident (pool_)** — CPU starts computing immediately (no copy
  latency on the critical path); the RAM-lane copy to VRAM proceeds in
  parallel so the *next* pick is a GPU hit. This token's product joins
  via `moe_add` exactly as a CPU-miss product does today.
- **NVMe-only** — lane copy asked at pick time; if it has not landed by
  point of use, the mapped-file CPU path serves this token (pages
  faulted by the prewarm touch / lane read).

No expert's single product is split across CPU and GPU; "start on CPU,
finish on GPU" is at the token level: CPU products and GPU products of
the same layer sum in `moe_add` while the stream keeps landing experts
for the picks that follow.

## 6. Bookkeeping that makes uncapped safe (the mines)

Raising the bound from 64 to all slots is only safe with O(1) indexes.
The current linear scans become quadratic at slot scale — these are the
mines, each with its fix:

1. **Free-slot scan** (`engine_follow.cpp:609`, `546` in follow()):
   linear over n_swap_ per ask. Fix: rotating cursor (amortized O(1));
   at saturation the full scan is the backpressure probe, paid once.
2. **`in_flight_swap` scan** (`engine_follow.cpp:249`): called per
   victim candidate (up to 256/ask) + once per ask. At 2048 slots that
   is ~500k atomic loads/ask. Fix: `swap_of_[layer*n_expert+e] -> Swap*`
   direct index, set at every `coming_=1` ask site, cleared in
   `claim_swap` beside the `coming_=0` site (mirrors coming_'s lifecycle
   exactly). `in_flight_swap` becomes an index load.
3. **Follower kAsked scan** (`engine_follow.cpp:93`, `:114`): linear per
   wakeup on the follower thread. Fix: cursor start; lanes dispatcher
   tolerates it (own thread), single-follower path keeps cursor too.
4. **Slot overwrite vs in-flight kernel**: a victim slot nulled at ask
   time may still be read by kernels queued earlier. The lanes path
   records `ev_swap_guard_` on `st_` at dispatch; every lane upload
   waits it. The single-follower path must do the same (round-1 cut
   added exactly this wait).
5. **Double claim**: `claim_swap` transitions kSent -> kFree under the
   state check; a second call is a no-op. Keep the single state word
   authoritative; the index is a hint, `at` is the truth.
6. **`coming_` leak on abort/cancel**: a cancelled turn must clear
   `coming_` + `swap_of_` for its in-flight asks, or those experts are
   permanently unaskable. Cancel path sweeps in-flight swaps at the
   request boundary (the lazy-fold pattern from W17).
7. **CUDA event per slot at load**: `cudaEventCreate` per Swap at
   `start_swaps()` — ~2,000 slots is a load-time cost of milliseconds,
   acceptable; but events must be created for the allocated bound, not
   lazily (a lazy create on the ask path would be a per-token driver
   call — the thing rounds 1-4 removed).
8. **Pinned-buffer rotation hazard** (single-follower path): `kSwapPins`
   rotating buffers are reused while a prior upload may still read them;
   the buffer's event wait (`swap_pin_ev_`) is the guard. Lanes path has
   one pinned buffer per lane + its own last-upload event — same rule.
9. **Heat starvation/thrash**: at low hit rate the stream replaces
   constantly; an expert evicted before its second pick never builds
   heat. That is accepted in this model (bandwidth decides), but the
   stats must show it: `swapped_experts` vs actual re-pick hits, so
   thrash is visible as a number, not a feeling.
10. **Saturation honesty**: when asks return false (no free slot), the
    pick is CPU-served and counted. A rising `ask_refused` counter at
    high slot counts means lanes, not slots, are the wall — the
    counters must distinguish the two refusals.

## 7. What already exists vs what this design changes

Exists today (keep): pick-time ask pre-pass + dedup; coldest-same-trade
victim scan (same-layer-first); slot handover discipline; two-lane
follower with dispatch guard event; point-of-use event wait + single
claim path; RAM/NVMe source choice at ask time; CPU-serve fallback and
`moe_add` join; heat counters behind `HYPER_QWEN35_HEAT_EVICT`.

Changes (this design): delete the 64 cap (bound = `cached_`, derived at
`start_swaps`); `swap_of_` O(1) index + free-slot cursor (mines 1-3);
victim ranking = heat argmin by default (heat arm no longer opt-in —
gated on the long agentic run, W14); cancel-path sweep of in-flight
bookkeeping (mine 6); lane MiB/s + ask-refusal counters (mine 10) so
saturation is measured, not inferred.

## 8. Audit findings (2026-12-12, code-read, this tree)

Defaults verified in-tree (correcting stale session notes): router cache
ON (`engine.hpp:1370`, exact `0` disarms), lanes ON under it
(`engine.hpp:1379`), heat-evict ON (`experts/session_heat.hpp:25`).
`kLanePins = 4` (`engine.hpp:1165`), single-follower `kSwapPins = 2`.

Blockers, in the order they bite when the bound rises from 64 to all slots:

1. **`in_flight_swap` linear scan** (`engine_follow.cpp:249-255`) —
   called once per ask AND once per victim candidate in
   `router_cache_ask`'s scan (up to 256/ask, `engine_follow.cpp:637`).
   Cost per ask goes 16k atomic loads (64 slots) -> 512k (2048 slots).
   Fix: `swap_of_` direct index (mine 2 above). `coming_` already covers
   ask->claim dedup; the index serves the kSent find.
2. **`follow()` claim sweep** (`engine_follow.cpp:316-325`) — per token,
   scans all n_swap_ and `cudaEventQuery`s every kSent slot. At 2048
   slots with ~hundreds in flight: ~2,000 atomic loads + hundreds of
   event queries per token on the engine thread. Fix: track the kSent
   set (the indexes in mine 2 give it: iterate only slots whose index
   entry is non-null — maintain a small in-flight list, or cursor the
   sweep so each slot is queried once per copy-latency window).
3. **Free-slot scans** (`engine_follow.cpp:546`, `:609-610`) — linear
   per ask. Fix: rotating cursor (mine 1).
4. **Dispatcher kAsked scans** (`engine_follow.cpp:93`, `:114`) —
   follower-thread only; cursor fixes wakeup cost. Tolerable either way.
5. **Derived bound vs resize**: `start_swaps` no-ops once `swap_` exists
   (`engine.cpp:2306`); `resize_card_cache` resets states but never grows
   the array (`engine_vram.cpp:178`, `:196`). A cache that grows past the
   first allocation silently re-caps. Fix: resize grows the Swap array
   (events created between requests, never on the ask path).
6. **Classifiy point-of-use wait**: `wait_and_claim` on kSent makes the
   compute stream wait in-stream (correct, no host spin); kAsked (lane
   hasn't reached it) falls through to CPU serve (correct). No change
   needed — but note the asymmetry is load-bearing: if lanes fall behind,
   tokens CPU-serve and the stream warms, never stalls. GOOD.
7. **`settle_swaps` spin** (`engine.cpp:1471`) — request-boundary only,
   fine at any size.
8. **`swap_wins` admission veto** (`engine_follow.cpp:511`) — classic
   follow() path only; router path bypasses it. In the streaming model
   the classic path's trades are *also* demand-driven (written-token
   routing), so no veto change needed; follow() asks remain rating-gated
   by design (they are the cache-following-warmer, not the pick stream).
9. **Cancel path**: no in-flight sweep exists today. `coming_`/
   `swap_of_` entries for a cancelled turn's asks would leak until the
   copies land and claim. With claim-driven clearing this is
   self-healing for `coming_`; the sweep matters only for the index —
   clear-at-claim covers it if the copy still lands. A quit-time reset
   already exists (resize path clears all). Named, bounded risk.

## 9. Rollout order (each step same-binary A/B vs the 170 floor)

1. Counters only: lane MiB/s, ask refused (no slot / no victim),
   re-pick hits after a swap. Proves the pipe's real bandwidth.
2. Indexes (mines 1-3) at cap 64: must be bit-identical behaviour,
   cost only removable. Then raise the bound to `cached_` behind the
   existing `--expert-swaps` knob (refusal widened by name to the
   derived bound, never silent).
3. Heat-argmin victim as the default ranking (arm becomes the control).
4. Long agentic run (multi-turn + tool calls + cancel + resume) as the
   gate for any default flip — the salad bisect already proved
   short-prompt wins can lie (W14/W16 history).

## 9. Non-goals

- No admission policy (no "is this expert worth a slot" decision — the
  router already decided by picking it).
- No residency protection, leases, or TTLs.
- No change to tail-skip (`tail_skip=2` default stays; dropped tail
  misses are not asked at all — the stream serves picks the router
  actually weighted, tail-skip remains the quality/speed dial on top).
- No default flip without the step-1 counters and step-4 run.
