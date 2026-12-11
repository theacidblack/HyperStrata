# Qwen4 brain tuning behind HYPER_QWEN4_BRAIN_TUNED (off by default)
Digest: this run never exercised the brain (0 brain lines in either log).
The tuned values below therefore mirror the adaptive policy run that did run.
adapt_every 256 -> 64: the run's own flag and tuning line (engine:1,46).
prec_hi 0.80 -> 0.70: the run's hit target is 70 (engine:46,125).
schedule_safety_fraction 0.10 -> 0.05: dropped 4140, late 0 (engine:2013).
Off (unset/empty/0/off/no) restores every old value below, field for field.
Phase-swap rows, margins and caps are left alone: reasons in Left alone.
Brain preload depth, precision and miss-by-layer are silent in both logs.
Unmeasured stays PENDING: no A/B is claimed for any tuned value here.

Sources: `hyper-lab/logs/qwen4-7e8e494b.log` (server, cited `srv:`),
`hyper-lab/logs/qwen4-7e8e494b.engine.log` (engine, cited `engine:`), and the
second sample `*.previous.log` / `*.engine.previous.log` (cited `prev:`).
Derived aggregates are computed from the 41 `DEV req=` engine lines and the
41 server `drafts ... experts` lines; they are labelled derived, not quoted.

## Tuned constants

| Constant | Old (arm off) | Tuned (arm on) | Log line | Expected change |
| --- | --- | --- | --- | --- |
| `Weights::adapt_every` (`adapt_every`, tiers.hpp) | 256 | 64 | engine:1 `--expert-adapt-every 64`; engine:46 `adapt every 64 tokens`; engine:125 `expert_adapt_every=64` | The brain adapt pass runs every 64 written tokens instead of 256. Derived weighted decode is 52.1 t/s (25744 gen / 493848 dec_ms over the DEV lines), so the cadence shortens from about 4.9 s to about 1.2 s, and short answers that never reached 256 tokens (engine:277 gen=93; engine:482 gen=112; 5 of 41 gens below 256, derived) get a pass at all. |
| Conductor live-depth rise threshold `prec_hi` (conductor.cpp, `update_live_depth`) | 0.8f | 0.7f | engine:46 `hit target set`; engine:125 `expert_hit_target=70.0` | Live preload depth may rise when precision is in the 0.70 to 0.80 band, i.e. at the run's own hit target instead of strictly above it. Below 0.70 and above 0.80 nothing changes (one move a layer, as today). Caveat: brain precision itself is silent in these logs (see below); this aligns the threshold with the target the run was actually configured with. |
| `Scheduler::safety_fraction_` (`schedule_safety_fraction`, runtime/net_load/schedule.hpp) | 0.10 | 0.05 | engine:2013 `issued 2499, dropped 4140, late 0, exposed 8364.707 ms`; prev engine:202 `issued 243, dropped 353, late 0` | Fewer Guess copies dropped by the plan safety reserve (schedule.cpp Guess branch only: a copy taking over 95% of its window still drops, over 90% now issues). No effect on add_checked cap/late drops or on Mandatory exposed, which the log does not split out. `late 0` on all 42 schedule lines (derived) is the evidence the 0.10 reserve never bought a visible late copy. |

## Wiring and limits

- One struct, `BrainTunedValues` in `brain_tuned.hpp`, read once per process
  (`HYPER_QWEN4_BRAIN_TUNED`, compiled default OFF). Sites read one field
  each and never re-test the arm: Weights default, live-depth threshold, and
  the Scheduler member default.
- Explicit caller settings still win where they already existed: an engine
  cadence passed to `set_layer_cadence`, and `set_safety_fraction()` after
  construction, override the tuned defaults. Those call sites are outside
  the allowed edit paths for this change and are not edited here.
- This run does not measure any tuned value: the brain was off in it (see
  Left alone), so every expected change above is PENDING a same-binary A/B.

## Left alone (what the data does not support)

- Brain, conductor, tiers, preload, heat map, activation, expert predictor
  and tier plan: zero lines in both primary logs and both previous logs
  (derived grep count 0). No preload depth, precision, miss-by-layer,
  queue or fence timing for the brain exists in either sample. Nothing in
  those modules is tuned except the three fields above, each tied to a
  policy/scheduler number the run did print.
- `half_min` 128, `half_max` 4096 and the half-life step 0.25: engine:46
  prints exactly `half 128..4096, step 0.25`. No contradiction.
- Half-life initial 256: engine:269 prints `expert half-life 256 tokens`
  (prev engine:203 the same, hit 83%). It matches; left alone.
- Evict `margin` 1.25: engine:46 prints `evict margin 1.25`. Matches.
  Requests with swaps decode slower (derived: swaps>0 median tg 42.8 in
  19 requests, swaps=0 median tg 74.1 in 22), but swap requests are also
  the large-prompt requests, so the margin is confounded and left alone.
- `probation` 256: no log line prints a prediction probation or stage
  window number. The 64 in engine:46 sets the adapt cadence only.
- `c_hi` 0.66, `c_lo` 0.20, `stage_grace` 0.70, `explore_share` 0.05,
  `ucb_c` 1.0, decay cadence 32 and half-life 32: no brain line prints any
  of them. Server experts% (derived median 58, range 30-84, 18 of 41 at
  or over the 70 target) is a per-request policy outcome, not a brain
  tier input, and does not separate these constants.
- Preload depth (copy/layer times, the +1 slack, cap 4) and
  `kResidentDiscount` 0.25: no depth line in either log. The engine
  supplies measured copy and layer times at runtime; those measurements
  are not printed in this sample.
- Scheduler caps (Mandatory 4, Warm 2, Guess 1), bandwidth default,
  layer_ms default 0.2 and retune cadence: engine:2013 prints only the
  totals (issued/dropped/late/exposed). The dropped split by cap, late
  and Guess-safety is silent, so caps and retune are left alone; only the
  safety reserve, the one drop the `late 0` totals speak to, is tuned.
- Net-load reserve, batches and RAM margin: reserve 192 matches the log
  (engine:70, engine:129); prompt batch 1024 matches engine:1. RAM
  rebalance ran at margin 512 with +256 MiB steps (engine:272, engine:831)
  from a caller-selected margin, so the balancer defaults are not
  contradicted. Expert prefetch depth is never printed.
- Heat map cap 10240 against 10496 routed experts (engine:51, engine:110,
  engine:111): noted, but no heat-map line exists in either log and the
  cap may be a file-size policy. Left alone.
- Phase swap: taken 5 times (engine:136, engine:284, engine:624,
  engine:791, engine:1411), each moving 947-1024 MiB and cutting resident
  experts to 714/573/467/396/326; skipped 36 times below 8192 rows
  (engine:270). The 8192-row constant and the swap itself live in
  runtime/engine, outside the allowed paths here, and are not tuned.
- Resident count over time (1194 at load, engine:51; 1125, then 1008-1011,
  904-907, 869, 871-877, and 767 at engine:2009) tracks KV growth at
  ctx 262144 (engine:1, srv:6) against a fixed expert budget (engine:70).
  No brain constant in the allowed paths spends that budget differently
  on this evidence, so none is changed for it.
- Refusals and warnings are not brain tunings: 797 engine lines of
  `moe: il=40 >= 40, refusing` (first at engine:157, the block-40 path),
  41 server temperature-0 warnings (srv:9), the malformed tool call at
  srv:48, the unknown-tool endings from srv:356, and the repeated reply
  at srv:612. None names a constant in the allowed paths.

## Later evidence, 2026-12-11 (the drop split and the due-now rule)

The safety-reserve row above was a guess about which rule produced the dropped
count. The scheduler now splits it, and the existing logs already contradict the guess:

- Every all-drop window (`issued 0, dropped 579` at f2dd-control4:90 and `0/2321` at
  :99; `0/27`, `0/147`, `0/158` at f2dd-final2:107-141) has the shape only the
  deadline rule can make. The cap cannot refuse every ask in a window: the window's
  `base` is the smallest layer asked, so its nearest copy has zero layers of lead and
  no class cap is below one. Capacity cannot either at 64 swap entries against 4096
  slots.
- The zero-lead demand ask is `deadline_of(now, 0)`, which is `now`; `add_checked()`
  modelled completion as `now + duration`, always past `now`, so every miss of every
  layer was refused as late while the follower copied it anyway.
- Fixed in `runtime/net_load/schedule.cpp`: the deadline refusal now applies only
  while the deadline is still ahead of `now`; a copy already due joins the window and
  is counted issued (Mandatory as exposed). The cap also read layers in the
  scheduler's 0.2 ms default while deadlines used the engine's 0.25 ms; the engine
  now hands `set_layer_ms(sched_layer_ms_)` at the ask seam.
- Both schedule lines print the split: `drop N (cap A, late B, safety C, full D)`.
  The next owner run names the cause from the log; no tuned value here is claimed to
  fix it. `qwen4_schedule_admission_test.py` pins the split and the rule.

