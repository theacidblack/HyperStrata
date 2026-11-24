# Bench runs

Tested models and their numbers on the reference machine: one 8 GB NVIDIA card, 32 GB of RAM, Windows. One row per
run, filled from the server window and the engine log. A run that is not in this file has not been made.

## Tested models

Two tests a file:

- **RTS build**: a real agentic session with the Pi client, building an RTS game. Many tool calls, a growing
  conversation, 131072-token working set.
- **Long read**: one large read of a real codebase at 131072 tokens, then the same at 262144 where the task needs
  it. This is the full-context prefill test.

| model | quant | size | RTS build, 131k | long read, 131k | long read, 262k |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | UD-Q4_K_M | 21.1 GB | not yet | not yet | not yet |
| Qwen3.6-35B-A3B | UD-Q5_K_M | 25.2 GB | not yet | not yet | not yet |
| Qwen3.6-35B-A3B | UD-Q6_K | 27.3 GB | not yet | not yet | not yet |
| Cyber-Tiel Coder 35B-A3B | MTP-UD-Q4_K_M | 21.0 GB | not yet | not yet | not yet |
| Cyber-Tiel Coder 35B-A3B | UD-Q5_K_XL | 25.1 GB | not yet | not yet | not yet |
| Flint 40B-A2.5B | UD-Q4_K_XL | 23.3 GB | not yet | not yet | not yet |
| Inkling-2-Mini | UD-Q4_K_M | 15.5 GB | not yet | not yet | not yet |

Each cell becomes a number and a date once the run is made. Pictures are not a third test: one picture is added to
the long read at 131k and marked `+pic`.

## Recording a run

## Rules

- One row per run. No row without a date, a file and a context.
- Numbers come from the engine's own lines, not from memory:
  `prompt N tokens = R reused + K read in X ms (Y tok/s), M generated in Z ms (T tok/s), drafts accepted A of B`.
- The expert count comes from the load line: `N of 3072 routed experts in VRAM`.
- If a run looks wrong, say what was wrong in the last column instead of hiding it.
- 128k is the working context. 262k is used only when a task needs it, and is marked as such.

## Workloads

| id | workload | what it exercises |
| --- | --- | --- |
| A | RTS game build with the Pi agent | long agentic session: many tool calls, growing context, repeated prefixes, 128k working set |
| B | Codebase discovery: find architectural violations | one large read of a real tree at 128k, then the same at 262k; tests full-context prefill and answer quality |

## Files under test

| model | files | KV |
| --- | --- | --- |
| Qwen3.6-35B-A3B | UD-Q4_K_M, UD-Q5_K_M, UD-Q6_K | q4_0 |
| Cyber-Tiel Coder 35B-A3B | MTP-UD-Q4_K_M, UD-Q5_K_XL | q4_0 |
| Flint 40B-A2.5B | UD-Q4_K_XL | q4_0 |
| Inkling-2-Mini | UD-Q4_K_M | q4_0 |

## Runs

| date | build | model | quant | ctx | workload | prompt tok | prefill tok/s | decode tok/s | drafts | experts | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  |  |  |  |  |

Fill the table above, oldest first. `build` is the commit the engine was built from (`git -C dev rev-parse --short
HEAD`), not the date of the file.

## Filling the table

The top table is the published view: one cell per file and test. The run rows below are the detail behind a cell.
A cell reads `not yet` until its run exists, and then carries the prefill and decode numbers with the date.

## What each number decides

- **Prefill at 128k** says whether the read path is healthy. A drop to a third of the last number means cold expert
  data, not a regression: read the same prompt twice and record both.
- **Decode** says whether the expert cache and the KV fit. A large drop against the 48k numbers means the card is
  spilling.
- **Drafts** say whether the model's own MTP head reads right. A collapse to about one in four is the failure mode
  this fork has produced before.
- **Experts** say whether the 8 GB card is being used. The same file at the same context should give the same count
  on the same build.
