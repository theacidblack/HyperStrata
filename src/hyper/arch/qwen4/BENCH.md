# qwen4 bench pin

## Targets (owner order 2026-12-09)

Decode **200 t/s** eventually; the intermediate bar is the sibling engine's proven number.
Qwen3.6-35B-A3B (same class, about 3B active) runs **100-130 t/s decode and 2150 t/s prefill**
on this 8 GB rig today, so those numbers are demonstrated on the hardware, not aspirational.
Qwen4-35B-A3B measures 45-55 t/s decode and 1,056-1,532 t/s prefill. The gap is Qwen4's own
per-token work (PLE stream, QSA indexer, hyper-connections, GDN), not bandwidth: the ms hunt
under `RAW/arch/qwen4/research/qwen4-ms-hunt-2026-12-09/` prices it stage by stage.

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

