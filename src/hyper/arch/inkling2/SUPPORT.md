# Inkling 2 support record

Model: Inkling-2-Mini. Published files: https://huggingface.co/unsloth/Inkling-2-Mini-GGUF
Engine folder: `src/hyper/arch/inkling2`. Rule: `AGENTS.md` section 8.

This file is the engine's claim of what it can run. A row is only as good as its
evidence column. Unmeasured stays PENDING; a dispatch table alone is not support.

## Rule

- Quant types are never removed or narrowed, in this engine or any other.
- A file requantized to BF16 at load may not fit the rig, so say so rather than
  calling it supported.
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

Parity: PENDING. `dq_q6_k` is newly instantiated in the default build and needs a
numeric check; `tests/kernels/quant_rows_test.cpp` proves dispatch, not values.

## Requantized or refused

| type | id | what happens | verdict |
| --- | --- | --- | --- |
| F32 | 0 | dense requantized to BF16 | REFUSED if it does not fit |
| F16 | 1 | dense requantized to BF16 | REFUSED if it does not fit |
| Q8_K | 15 | not selected | REFUSED |
| IQ1_S | 19 | dense converted to BF16 at load, experts on the CPU lane | CONVERTED: loads, but slow and memory-hungry; 3 of 30 published files, including the smallest (7.76 GB) |
| BF16 | 30 | gemv/gemm host path | NATIVE for embed, not a quant of record |
| TQ1_0 | 34 | not selected | REFUSED (BitNet only) |
| TQ2_0 | 35 | not selected | REFUSED (BitNet only) |
| Q1_0 | 41 | not selected | REFUSED |

## Published files (survey)

PENDING. The Unsloth repo file list and the third-party authors users pick, each
file marked NATIVE / CONVERTED / REFUSED with its size. Filled by the W11 survey.

## Non-weight assets

| asset | read today | notes |
| --- | --- | --- |
| chat template | PENDING | |
| tokenizer | PENDING | |
| mmproj | PENDING | this is the arch that reads pictures; layout matters |
| draft / MTP head | PENDING | |
| generation config | PENDING | |

## Lane coverage

Audit: `TODO.md` W10. Lanes are those in `docs/os/MATRIX.md:12-27`; a lane is
upgraded only by a run record (`docs/os/MATRIX.md:44`).

- PROVEN: 86 (`docs/os/MATRIX.md:33,36`). COMPILE-VERIFIED (Linux only): 90, 100,
  120 (`:35`). PENDING: 60, 61, 70, 75, 80, 89, 103, and Windows rows above 86.
  REFUSED: 121 (`CMakeLists.txt:52-56`) and macOS (`:59-61`).

Top three risks:

1. Lanes 60/61/70 are listed in MATRIX but the release build refuses below 7.5
   (`dev/CMakeLists.txt:208-216`, `platform/device.cu:385`); they need the
   experimental build and CUDA 12.x, and none has a run.
2. Lane 121 is named in `docs/os/MATRIX.md:27` and `platform/gpu_lane.cpp:39-40`
   but absent from `include/strata/core/gpu_tier.hpp:41-53`, so a future build
   would silently give it the portable tier instead of refusing.
3. `Mmq::mul` (`kernels/mmq.cu:147-199`) does not re-check `Mmq::fits` before
   `mul_mat_q_case` (`:177,185`); the upstream switch aborts (`:66-67`). The two
   engine call sites gate (`runtime/engine.cpp:4467,5508`), a direct caller does
   not.

## Gaps

PENDING. Ranked by how many published files hit each gap.
