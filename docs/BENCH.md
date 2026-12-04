# Bench runs

Every number in this project comes from the engine log of one run on the reference machine.

Reference machine: RTX 3070 Ti Laptop, 8 GB VRAM, 32 GB DDR5, Windows, CUDA 13.3.

The files and their status are in [MODELS.md](MODELS.md). The flags used to read a number are in
[ENGINE.md](ENGINE.md).

## How the reference rig is tuned

Every number in this file was read on a rig set up for steady, quiet long runs, not for a peak
score. These settings belong to the numbers:

| part | setting | what it does |
| --- | --- | --- |
| CPU | capped at 65 °C with UXTU | the package holds one temperature instead of boosting to its limit |
| GPU | 0.775 V at 1680 MHz, memory stock | no overclock; lower volts and clocks for the same work |
| cooling | the owner's own fan curves and room | not part of this project |

These are power-efficiency choices, not overclocks. An unlocked CPU and a stock-voltage GPU will
usually read faster and run hotter. They also make the machine louder and push more heat through
it.

**Thermal control is yours.** This project sets no fan curve, no power limit and no temperature
cap. A 35B or 40B model at long context keeps the CPU and GPU busy for minutes at a time. Watch
power draw and both temperatures while you run, especially on a laptop, and stop when the case or
the vents get hot. Prolonged heat can wear or damage a device. The owner of this project is not
responsible for how your machine is cooled.

## Rules

- One row per run. A row carries a date, a file and a context.
- Read the numbers from the engine's own line:
  `prompt N tokens = R reused + K read in X ms (Y tok/s), M generated in Z ms (T tok/s), drafts accepted A of B`.
- Decode is `sum(dec_tok) / sum(dec_ms)`. Do not average per-token rates.
- The expert count comes from the load line: `N of M routed experts in VRAM`.
- A speed claim needs a same-binary A/B on the same prompt and config.
- Seven runs of one binary spanned 8.2 percent on 2026-11-02. Treat a smaller difference as noise.
- A run that is not in this file has not been made. Do not quote a remembered number.
- If a run looks wrong, state what was wrong. Do not hide it.

## Standard workloads

| id | workload | what it exercises |
| --- | --- | --- |
| A | RTS game build with the Pi agent | long agentic session: many tool calls, a growing prompt, a 131072-token working set |
| B | Codebase discovery | one large read of a real tree at 131072, then the same at 262144; full-context prefill |

One picture is added to workload B at 131072 and marked `+pic`. Pictures are not a third
workload.

## Standard results

This table is the published view. A cell says `PENDING` until its run exists.

The shipped context setting is 131072 tokens, but no standard 128K workload has been recorded
here. The longest recorded session in this file reached 71,274 tokens. A 128K cell below is
PENDING until its own run exists; the setting is not a measured capability.

### Release run settings, 2026-11-29

The three shipping files are measured with the canonical launchers:

| model | file | window | repeat lookup | tail-skip | other |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen3.6-35B-A3B | UD-Q4_K_M | 8 | 2 | 2 | q4_0, rotate, MTP from the file |
| Flint 40B-A2.5B | UD-Q4_K_XL | 1 | 0 | 2 | q4_0, rotate, no draft |
| Inkling-2-Mini | UD-Q4_K_M | 1 | 2 | 2 | q4_0, rotate, `attn-requant q5_0`, `loop-bf16` |

The clock is the engine's own per-request line. Decode is `sum(output) / sum(decode_ms)` over the
session; it is never a per-request average. A number is only published once its run is in this
file.

### Release results, 2026-11-29

| model | file | fresh read | decode | drafts | context | note |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.6-35B-A3B | UD-Q4_K_M | 1,989 t/s | 128.1 t/s | 90.8% | 47,936 | 43 requests, 24,482 tokens, cache 68-76% |
| Flint 40B-A2.5B | UD-Q4_K_XL | PENDING | PENDING | PENDING | PENDING | |
| Inkling-2-Mini | UD-Q4_K_M | 952 t/s | 36.2 t/s | none | 71,274 | 60 requests, 49,074 tokens, 1,148 of 3,072 experts in VRAM |

The Qwen3.6 row is one agent session on the Pi playground. Its fresh read is the 14,259-token
open of that session. The rest of the session reused the cache, so its read column is not a
repeated full read. Decode ranged 62-151 t/s, median 120.3. Heat and power were not recorded for this
run; the rig settings behind every number on this page are in "How the reference rig is tuned".

The Inkling 2 row is one agent session too, on the same playground. Fresh read 15,840 tokens in
16,633 ms. Decode ranged 30.2-45.0 t/s, median 37.6, over 60 requests to 71,274 tokens. It ships
no draft head, so the drafts column is `none` rather than a percentage, and `--window 1` means
every token is its own pass.

| model | file | A, 128K | B, 128K | B, 262K |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | UD-Q4_K_M | PENDING | PENDING | PENDING |
| Qwen3.6-35B-A3B | UD-Q5_K_M | PENDING | PENDING | PENDING |
| Qwen3.6-35B-A3B | UD-Q6_K | PENDING | PENDING | PENDING |
| Cyber-Tiel Coder | MTP-UD-Q4_K_M | PENDING | PENDING | PENDING |
| Cyber-Tiel Coder | UD-Q5_K_XL | PENDING | PENDING | PENDING |
| Flint 40B-A2.5B | UD-Q4_K_XL | PENDING | PENDING | PENDING |
| Inkling-2-Mini | UD-Q4_K_M | PENDING | PENDING | PENDING |

## Recorded runs

These runs used other prompts. They do not fill a cell above, and they do not compare with each
other unless the prompt and the config match.

| date | tree | model | ctx | prompt | read | decode | drafts | experts | note |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 2026-11-29 | current | Qwen3.6 UD-Q4_K_M | 131072 | 14,259 | 1,989 t/s | 128.1 tok/s | 17,570 of 19,354 | 2184 | release session: 43 requests to 47,936 tokens, window 8, repeat lookup 2, tail 2 |
| 2026-11-29 | current | Qwen3.6 UD-Q4_K_M | 131072 | 14,259 | 2,011 t/s | 73.1 tok/s | 8,553 of 8,926 | 2254 | same launcher, shorter 33k session, decode lower than the release session |
| 2026-11-23 | current at the time | Qwen3.6 UD-Q4_K_M | 131072 | - | 1,519-1,769 tok/s | 98-102 tok/s | - | - | the published Qwen row |
| 2026-11-24 | current | Qwen3.6 UD-Q4_K_M | 131072 | 2k and 13k | 604 tok/s at 2k, about 760 at 13k | 39-41 tok/s | - | - | short-prompt run, lower than the row above; cause not recorded |
| 2026-11-23 | older | Qwen3.6 UD-Q4_K_M + picture | 85000 | - | - | 57-62 tok/s | 163 of 177 | - | picture in an 85k conversation |
| 2026-11-23 | older | Cyber-Tiel MTP-UD-Q4_K_M + picture | 48000 | - | - | 74-77 tok/s | 180 of 227 | - | picture in a 48k conversation |
| 2026-11-18 | older | Flint UD-Q4_K_XL | 131072 | 11,437 | about 1,500 tok/s | 56-57 tok/s | n/a | - | cache hit 47.8 percent |
| 2026-11-29 | current | Inkling-2-Mini UD-Q4_K_M | 131072 | 15,840 | 952 t/s | 36.2 tok/s | none | 1148 | release session: 60 requests to 71,274 tokens, window 1, repeat lookup 2, tail 2, q5_0 requant, loop-bf16 |
| 2026-11-24 | current | Inkling-2-Mini UD-Q4_K_M | 131072 | 13,699 | 932.9 tok/s | 41.5 tok/s | none | 1049 | cache hit 89.4 percent |
| 2026-11-24 | current | Inkling-2-Mini + picture | 131072 | 13,699 | 851.8 tok/s | - | none | - | CPU encoder; not available on the 2026-11-26 build |
| 2026-11-24 | current | Inkling-2-Mini + DSpark | 131072 | 13,699 | - | equal to no-draft | 63.2 percent accepted | - | 126 fewer experts; not shipped |

"Older" means before the engine changes of 2026-11-24. "Current" means the build of that date.

## What each number decides

- **Prefill at 128K** says whether the read path is healthy. A drop to a third of the last number
  means cold expert data, not a regression. Read the same prompt twice and record both.
- **Decode** says whether the expert cache and the KV fit. A large drop against the 48K runs means
  the card is spilling.
- **Drafts** say whether the model's own head reads right. A collapse to about one in four is a
  failure this fork has produced before.
- **Experts** say whether the 8 GB card is used. The same file at the same context should give the
  same count on the same build.

## Recording a run

1. Check that run logs are on (they are on by default): Settings, `Space` toggles them. A run with
   them off leaves no file to read.
2. Start the model from the lab.
3. Copy the engine line from the Server page.
4. Add one row to "Recorded runs" with the date and the tree.
5. When the run is one of the standard workloads, also replace `PENDING` in "Standard results".

The lab keeps the engine log under its data folder. The line is also in the server window.
