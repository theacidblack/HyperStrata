# inkling2 bench pin

## Best three

The best three measured commits are kept, and the full history is never pruned.

| rank | commit | date | decode | prefill | cause | tag |
| --- | --- | --- | --- | --- | --- | --- |
| - | PENDING | - | PENDING | PENDING | no record yet | - |

The best three are pinned as tags; a tag is never moved or deleted; if a better build arrives, it becomes a new tag and the oldest of the four loses its place but keeps its tag.

## What is pinned

The decoded-token clock is the engine's own: `sum(dec_tok)/sum(dec_ms)` from `TEL reqend`, else the engine's per-request line.

```ini
arch = inkling2
# the 24-layer loop layout (`inkling2_loop`, same header family) loads through this same unit;
# a run on either file is recorded under this arch line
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

`rts-v1` is the archived fixed prompt `PROMPTS-2026-10-18-rts-v1.md`, resolved by
the guard `dev/tools/arch_guard.py` as
`<workspace>/livetesting/prompts/archive/PROMPTS-2026-10-18-rts-v1.md`
(`arch_guard.py:57-58`). The guard reads this file's config, runs the binary and
compares live against pinned.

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

