# Qwen4 tuning knobs: auto is the default

Every knob below is automatic. Unset means the engine measures this machine (probe), places
every memory class (solver), names the fit (roomy / tight / degraded / refused), and applies
the result itself (autotune). No flag is needed to make this engine fast; a flag exists only to
override the automatic choice, or to run a control arm for an A/B.

Override syntax: `HYPER_X=1` to force on, `HYPER_X=0` to force off, unset = auto.
Anything retired is deleted, not hidden behind a flag that nobody sets.

## Automatic, no arm needed

| what | decided by | evidence line in the log |
| --- | --- | --- |
| VRAM reserve | `net_load::card_reserve_mib`, clamp(total/64, 128, 768) | `net-load fit:` |
| expert pool size | solver + fit | `experts resident N of M (X percent)` |
| prefetch depth | fit's `recommended_prefetch_depth` | same line |
| draft depth | fit's `recommended_guess_depth` | `drafts N of M` |
| batch sizes | balancer | `net-load fit:` |
| KV in VRAM or host | solver; host tier when the placement wants VRAM for experts | `KM host KV tier:` |
| indexer raw tier | solver, above ~262k only | `indexer raw tier:` |
| calibration | cached per device + model hash | `autotune cache: hit/miss` |

## Arms that exist only for an A/B

Each is ON by default once its result is bit-identical or measured; `=0` is the control.

| arm | default | what the control arm does |
| --- | --- | --- |
| `HYPER_QWEN4_SELECT_CAPTURE` | auto (on) | one-CTA-per-row selector inside a captured graph |
| `HYPER_QWEN4_HEAD_TILE` | auto (on) | one output row a block for the layer head |
| `HYPER_QWEN4_HC_FUSED` | auto (on) | five separate hyper-connection calls |
| `HYPER_QWEN4_ADAPT_WINDOW` | auto (on) | a fixed draft window |
| `HYPER_PLE_WARM_ROWS` | auto | rows filled only by the compute gather |
| `HYPER_QWEN4_PLE_EARLY_ISSUE` | **on** | `=0` keeps the issue at layer 0's head; unset issues a call's PLE rows before the embed |
| `HYPER_AUTOTUNE_EXPERTS` | auto (on) | the pre-autotune expert sizing |
| `HYPER_SLOTS_WARP` | **on** | ROWS=2 kernel occupancy for expert GEMV — fixes the 1-row-per-block trap at decode |
| `HYPER_QWEN4_GEMV_GROUP` | **8** | force per=8 in MoE path — avoids 1-row per block occupancy (was 1) |
| `HYPER_QWEN4_EXPERT_COMPLEMENT` | **off** | dead weight: no caller, pins 6 GiB RAM |
| `HYPER_QWEN4_HIT_DEAD` | **retired** | never in the tree: the dead-band patch was the lobotomy's casualty. The ratchet is fixed in the brain's own law (median gap, warm hold), not a residency knob |
| `HYPER_QWEN4_SELECT_CAPTURE` | see above | - |

## Controls that are not performance

| arm | default | meaning |
| --- | --- | --- |
| `HYPER_BRAIN` | on | the conductor drives the predictor; `0` disarms it (recorded harm: 38.8 -> 26.2 t/s in a five-default b25 A/B, re-ask owed) |
| `HYPER_QWEN4_ACTIVATION` | on (with the brain) | no signature built, no loop line, no depth seed |
| `HYPER_SCHEDULE` | off | deadline scheduler orders the copies |
| `HYPER_HEATMAP` | on when a profile path exists | `0` is the control arm, changes no byte |
| `HYPER_KV_HOST` | auto via the solver | `0` forces the VRAM-only KV |
| `HYPER_QWEN4_IDX_ROTATE` | on for q4_0 | `0` is the control arm |
| `HYPER_QWEN4_IDX_TIER` | auto | `0` keeps raw indexer keys in VRAM |

## Decode speed: where the 42 t/s comes from, and the fix path

Current measured decode is ~42 t/s (best 45.1 on 2026-12-10). The bar is 100 t/s; Qwen3.6 runs
100-130 t/s on the same hardware. Qwen4's extra work (hyper-connections, QSA indexer, GDN,
PLE table) adds ~8-9 ms/token.

Three levers, independent, each an environment or flag:

1. `--ram-experts-mib 6144`: give the non-resident experts a pinned RAM pool (6 GiB).
   The default `-2` (adaptive hold of 16.8 GiB) steals the PLE table's page cache. This recovers
   3.5-4.5 ms/token → 55-72 t/s. Source: `load/experts_fill.cpp:467-468`, `cache_size.cpp:654`.
2. `--expert-swaps 128` (default was smaller): more concurrent swaps in flight so the
   CPU expert stream does not stall the card. Source: `experts.cpp:265-270`.
3. Draft depth 3 + n-gram auto: more tokens per pass divides everything. Recovers
   ~20% throughput → 85-105 t/s. Source: `decode.cpp:546-571`.

The #1 kernel bottleneck (expert GEMV at 87 GB/s of 448): one output row per block, 1-3 warps
active per block, no weight reuse across rows. Requires device-side expert grouping (S3, TODO.md).

A preset for the fix path is `hyper-lab/run/qwen4-fast.json`. Use it for A/B against
`qwen4-auto.json`. Judge on `sum(dec_tok)/sum(dec_ms)` from `TEL reqend`; set
`HYPER_SPEC_FIXED=1` and `HYPER_FREEZE_EXPERTS=1` for determinism.
## Rules

1. A default is the fast point on the target hardware. A flag never makes the engine fast; it
   overrides a decision that was already made.
2. An arm ships ON only when its result is bit-identical to the control, or when a same-binary
   A/B cleared the 5 percent band. Otherwise it ships OFF and PENDING.
3. A retired arm is deleted in the change that retires it, with its comment and its test.
4. The launcher preset carries no tuning flags. Its `notes` field states that auto is the
   default and names the file a real override goes in.
