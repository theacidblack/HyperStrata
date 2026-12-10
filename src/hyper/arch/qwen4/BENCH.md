# qwen4 bench pin

## Targets (owner order 2026-12-09)

Decode **200 t/s** eventually; the intermediate bar is the sibling engine's proven number.
Qwen3.6-35B-A3B (same class, about 3B active) runs **100-130 t/s decode and 2150 t/s prefill**
on this 8 GB rig today, so those numbers are demonstrated on the hardware, not aspirational.
Qwen4-35B-A3B measures 41-55 t/s decode and 1,056-1,532 t/s prefill. The gap is Qwen4's own
per-token work (PLE stream, QSA indexer, hyper-connections, GDN), not bandwidth: the ms hunt
under `qwen4-ms-hunt/` prices it stage by stage.

## Changes 2026-12-10 (pending rebuild)

| change | where | what it does | expected |
|---|---|---|---|
| `HYPER_SLOTS_WARP` on by default | `native_mmvq.cu:3425-3434` | ROWS=2 kernel occupancy for expert GEMV | 1-row→2 rows a block, 87→~200+ GB/s |
| `HYPER_QWEN4_GEMV_GROUP=8` | `moe.cpp:903-910` | force per=8 entries per expert GEMV launch | decode: 1-row→8-row per group |
| `kQsaSelCtas`/`kQsaSelectSlicesCap` 32→64 | `select.cu:22`, `qwen4_qsa.hpp:85` | QSA selector slices spread more CTA work | 32→64 slices, rows=1 was 348 us |
| Expert complement OFF | `experts_fill.cpp:703` | remove dead weight (no caller, pins 6 Gib RAM) | file cache freed for PLE table |
| Brain half-life law (audit #2) | `experts/brain/tiers.cpp` (`move_half_life`), `tiers.hpp` (`half_life_step`, `median_gap`) | target = 4 x median per-expert reuse gap, one 25% step per 256 written tokens, a warm cache (precision >= 0.75) never shrinks | steady hits stop pinning the half-life at the 128 floor |
| `--ram-experts-mib 6144` + `--expert-swaps 128` | `qwen4-fast.json` | RAM pool for misses, more swaps | 12.5%→~20%+ resident |
| Draft depth 3 + ngram auto | `qwen4-fast.json` | more tokens per pass | +20% throughput |

All changes are local code edits + a new lab preset. The owner rebuilds and tests.

A target is not a claim. Nothing here is measured until a same-binary A/B records it below.

## Best three

The best three measured commits are kept, and the full history is never pruned.

| rank | commit | date | decode | prefill | cause | tag |
| --- | --- | --- | --- | --- | --- | --- |
| - | PENDING | - | PENDING | PENDING | no record yet | - |

The best three are pinned as tags; a tag is never moved or deleted; if a better build arrives, it becomes a new tag and the oldest of the four loses its place but keeps its tag.

## What is pinned

The decoded-token clock is the engine's own: `sum(dec_tok)/sum(dec_ms)` from `TEL reqend`, else the engine's per-request line.

```ini
arch = qwen4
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

