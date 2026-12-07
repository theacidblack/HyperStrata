# Qwen3.6 support record

Model: Qwen3.6-35B-A3B-MTP. Published files: https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF
Engine folder: `src/hyper/arch/qwen35`. Rule: `AGENTS.md` section 8.

This file is the engine's claim of what it can run. A row is only as good as its
evidence column. Unmeasured stays PENDING; a dispatch table alone is not support.

## Rule

- Quant types are never removed or narrowed, in this engine or any other.
- A 35B file requantized to BF16 at load does not fit the rig, so for the user it
  is REFUSED, not "converted".
- Every claim needs: a native row, a parity check, a load record on a real lane.

## Native quant types

Full GPU path, router + `iq_mmvq`/`slots` + `iq_row_bytes` + `dq` as the type
requires. NVFP4 stays compiled on every arch (RTX 50-series users).

| type | id | family |
| --- | --- | --- |
| Q4_0 | 2 | classic |
| Q4_1 | 3 | classic |
| Q5_0 | 6 | classic |
| Q5_1 | 7 | classic |
| Q8_0 | 8 | classic |
| Q2_K | 10 | K |
| Q3_K | 11 | K |
| Q4_K | 12 | K |
| Q5_K | 13 | K |
| Q6_K | 14 | K |
| IQ2_XXS | 16 | IQ |
| IQ2_XS | 17 | IQ |
| IQ3_XXS | 18 | IQ |
| IQ4_NL | 20 | IQ |
| IQ3_S | 21 | IQ |
| IQ2_S | 22 | IQ |
| IQ4_XS | 23 | IQ |
| IQ1_M | 29 | IQ |
| MXFP4 | 39 | FP4 |
| NVFP4 | 40 | FP4 |
| Q2_0 | 42 | low-bit |

Parity: PENDING. The table test (`tests/kernels/quant_rows_test.cpp`) proves
dispatch and byte sizes, not arithmetic.

## Requantized or refused

| type | id | what happens | verdict |
| --- | --- | --- | --- |
| F32 | 0 | dense requantized to BF16 | REFUSED at 35B (does not fit) |
| F16 | 1 | dense requantized to BF16 | REFUSED at 35B |
| Q8_K | 15 | not selected | REFUSED |
| IQ1_S | 19 | not selected | REFUSED |
| BF16 | 30 | gemv/gemm host path | NATIVE for embed, not a quant of record |
| TQ1_0 | 34 | not selected | REFUSED (BitNet only) |
| TQ2_0 | 35 | not selected | REFUSED (BitNet only) |
| Q1_0 | 41 | not selected | REFUSED |

## Published files (survey)

PENDING. The Unsloth repo file list and the third-party authors users pick, each
file marked NATIVE / CONVERTED / REFUSED with its size. Filled by the W11 survey.
This repo is the MTP build: the draft head is part of the support claim.

## Non-weight assets

| asset | read today | notes |
| --- | --- | --- |
| chat template | PENDING | |
| tokenizer | PENDING | |
| mmproj | PENDING | Qwen3.6 row reads pictures (vision registry) |
| draft / MTP head | PENDING | the repo is an MTP build |
| generation config | PENDING | |

## Lane coverage

PENDING. See `TODO.md` W10. Lanes are those in `docs/os/MATRIX.md`; a lane is
upgraded only by a run record.

## Gaps

PENDING. Ranked by how many published files hit each gap.
