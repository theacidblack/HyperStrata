# qwen35 bench pin

## Best three

The best three measured commits are kept, and the full history is never pruned.

| rank | commit | date | decode | prefill | cause | tag |
| --- | --- | --- | --- | --- | --- | --- |
| - | PENDING | - | PENDING | PENDING | no record yet | - |

## Dec 11 per-token audit (host sampler path)

Measured on this machine, Clang -O2, scratch microbench (not the engine clock):
the penalty window count over the serving default's 4,096 tokens cost
198.100 us median (p90 369.800 us) per token in an `unordered_map`; the dense
stamp/count form costs 15.700 us median (p90 22.800 us) for the same counts.
A 248,320-float logits copy costs 15.466 us/call. `most_likely` is now one
8-lane pass instead of `largest()` + `std::find`'s second scan; equivalence
checked against the old form on 39,000 cases (ties, NaN, +/-inf, n=0..248320):
0 mismatches. Engine-clock decode/prefill A/B is still PENDING - no model run
has been recorded for this change, and the pinned bars below stay PENDING.

Follow-up same day: `HYPER_WIN_CHECK` env read cached in a static (was a
`getenv` per token via `win_check` in `eval`/`keep`), `dbg()` guarded at its
two hot call sites (`opt_.dump` bool inline instead of a call+branch ×40
layers/token), standalone penalty defaults wired (`penalty_last_n` default
4096; `--presence-penalty`/`--frequency-penalty`/`--repeat-penalty`/
`--penalty-last-n` CLI flags added — previously no standalone way to arm
penalties). Semantics unchanged; `logit_guard_test` and `sampler_parity`
green. Engine-clock A/B still PENDING.

## Dec 9 changes

- **native_mmvq.cu:3277-3287**: `native_mmvq_slots_wide()` ON by default for CUDA. ROWS=2 kernel replaces 1-row-per-block trap at decode (87 GB/s → expected 200+ GB/s expert GEMV). HYPER_SLOTS_WARP=0 is the control arm.
- **engine.cpp:6389-6393**: `per_eff` clamp to `rows_` in MoE loop. At decode `rows_=1`, `per=1` would overflow `xq_` if unclamped. The ROWS=2 occupancy win applies even at per_eff=1.
- **server.py:3370-3389**: `reasoning_close_retry` — changed from `continue` + re-prefill to `break`. The old path re-prefilled the entire prompt including thinking content, causing the model to re-generate the same text and double-read context. The new path breaks after yielding `</think>`, letting the engine generate from its own state.
- **qwen36-fast.json**: created with `--expert-hit-target 70`, `--expert-policy adaptive`, `--expert-admit v2`, `--expert-stage-mib 128`, `--expert-swaps 128`, `--ram-experts-mib 6144`. Compares against the old `qwen36-c6f136d6.json` (classic policy, 64 swaps, -1 RAM). HYPER_SLOTS_WARP=1 in env.

The best three are pinned as tags; a tag is never moved or deleted; if a better build arrives, it becomes a new tag and the oldest of the four loses its place but keeps its tag.

## What is pinned

The decoded-token clock is the engine's own: `sum(dec_tok)/sum(dec_ms)` from `TEL reqend`, else the engine's per-request line.

```ini
arch = qwen35
tolerance_pct = 5
```

## Sealed

Tuned means sealed: faster is allowed and recorded, slower is refused until someone unseals it on the record.

```ini
sealed = no
seal_date = -
seal_binary = -
seal_binary_mtime = -
unseal_date = -
unseal_reason = -
unseal_by = -
```

## The prompt

```ini
prompt = rts-v1
```

`rts-v1` is the archived fixed prompt `PROMPTS-2026-10-18-rts-v1.md`; the guard resolves it from the workspace.

## The config

```ini
context = 131072
batch = 1024
kv_format = q4_0
max_new = 256
seed = 1234
samples = 1
flags = 
```

## The binary and date

```ini
binary = PENDING
binary_mtime = PENDING
date = PENDING
```

## The metrics table

| metric | pinned | unit | source |
| --- | --- | --- | --- |
| decode_tps | PENDING | tok/s | engine |
| prefill_tps | PENDING | tok/s | engine |
| tokens_step | PENDING | tok/step | engine |
| acceptance | PENDING | % | engine |
| hit_rate | PENDING | % | engine |

## PENDING until measured

PENDING until measured: decode_tps, prefill_tps, tokens_step, acceptance, hit_rate.

## History

Append-only.  A row never leaves this table, including a slower run that lost its place.

| date | commit | binary mtime | prompt | config | decode | prefill | tok/step | accept | hit | cause | tag | best |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Seal log

| date | action | by | reason |
| --- | --- | --- | --- |

