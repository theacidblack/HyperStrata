# Inkling 2 support record

Model: Inkling-2-Mini. Published files: https://huggingface.co/unsloth/Inkling-2-Mini-GGUF
Engine folder: `src/hyper/arch/inkling2`. Rule: `AGENTS.md` section 8.

This file is the engine's claim of what it can run. A row is only as good as its
evidence column. Unmeasured stays PENDING; a dispatch table alone is not support.

## Rule

- Quant types are never removed or narrowed, in this engine or any other.
- Conversion is a choice, not a default. A file loads at its shipped precision when
  the machine holds it; a BF16 requantize happens only on request, and the estimate
  is printed first. Never refuse a file for size, and never widen or narrow it
  silently.
- Every claim needs: a native row, a parity check, a load record on a real lane.

## Recommended setting

8 GB VRAM and 32 GB RAM at **Q4_K_M** is the design target: the engine exists to
run a strong model there, fast. Some files also fit at Q5_K or Q6_K on the same
8/32 rig; that is measured per file, not assumed.

The whole quant range is supported at its shipped size, because users have other
hardware: Q5_K/Q6_K on 12-16 GB, Q8_0 and UD mixes on 24 GB with 32-64 GB RAM,
BF16/full precision on 24 GB with 96 GB RAM. That is coverage, not the design
point. Nothing is refused for size; the estimate is printed and the machine
decides.

## Native quant types

Full GPU path, router + `iq_mmvq`/`slots` + `iq_row_bytes` + `dq` as the type
requires. NVFP4 stays compiled on every arch (RTX 50-series users).

The router keeps one list per role in `kernels/quant_sets.hpp` since 2026-12-07
(native matvec, iq matvec, grouped gate/up, grouped down, dequantizer, MMQ). A
type outside every list is refused by name (`iq_row_bytes_unknown`,
`dq_type_unknown`, the `native_mmvq` / `iq_mmvq` throws), never dequantized to
zeros. The sets themselves are unchanged.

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
| IQ1_S | 19 | IQ |
| IQ4_NL | 20 | IQ |
| IQ3_S | 21 | IQ |
| IQ2_S | 22 | IQ |
| IQ4_XS | 23 | IQ |
| IQ1_M | 29 | IQ |
| MXFP4 | 39 | FP4 |
| NVFP4 | 40 | FP4 |
| Q2_0 | 42 | low-bit |

Parity: PENDING. `dq_q6_k` is newly instantiated in the default build and needs a
numeric check; `tests/engines/inkling2/kernels/quant_rows_test.cpp` proves dispatch, not values.
IQ1_S (19): the dot and dequantizer are transcribed from llama.cpp
`vec_dot_iq1_s_q8_1` / `dequantize_iq1_s` and `tests/engines/inkling2/kernels/iq1_s_parity_test.cu`
cross-checks them against a host dot. The test is registered as
`inkling2_iq1_s_parity_test` (`dev/CMakeLists.txt:2326-2341`) and has not been
run on a card, so the row stays PENDING, not proven. Down projections: IQ1_S is
not in the grouped down list, because this model's expert FF is 1152
(`docs/models/inkling2.md:50`) and 1152 is not a multiple of 19's 256-value block;
gate/up (2304 = 9 x 256) is native. The reason is recorded in `TODO.md` W9.

## Requantized or refused

| type | id | what happens | verdict |
| --- | --- | --- | --- |
| F32 | 0 | loads at F32 when the machine holds it; today requantized to BF16 at load | PENDING: keep shipped precision; no size refusal |
| F16 | 1 | loads at F16 when the machine holds it; today requantized to BF16 at load | PENDING: keep shipped precision; no size refusal |
| Q8_K | 15 | not selected | REFUSED |
| BF16 | 30 | gemv/gemm host path | NATIVE for embed, not a quant of record |
| TQ1_0 | 34 | not selected | REFUSED (BitNet only) |
| TQ2_0 | 35 | not selected | REFUSED (BitNet only) |
| Q1_0 | 41 | not selected | REFUSED |

## Published files (survey)

PENDING. The Unsloth repo file list and the third-party authors users pick, each
file marked NATIVE / CONVERTED / REFUSED with its size. Filled by the W11 survey.

## Non-weight assets

Audit: `TODO.md` W12. "Engine" means `hyper.exe`; "server" means `serve/`.

| asset | read today | notes |
| --- | --- | --- |
| chat template (`tokenizer.chat_template`) | **not by the engine.** Server reads it from the GGUF and it wins over the pack (`serve/native_template.py:14-26`, `serve/server.py:5537-5546`); Inkling 2 requires a native template (`serve/archs.py:90,97`) | A raw `--tokens` run has no template. A distil with a custom template is correct through the server and absent through the engine. |
| tokenizer (`tokenizer.ggml.tokens/merges/token_type/pre`) | **not by the engine.** Only `eos`/`eot`/`eom` ids (`runtime/main.cpp:2630-2631`); the pack is built by `tools/hyper_tokenizer.py`, stale packs refused (`serve/server.py:1646-1648,5511-5526`) | The engine takes ids via `--tokens`; it has no vocabulary to encode or decode text. |
| mmproj | engine: `clip.vision.projection_dim` (`vision/vision.cpp:197`), projector type via clip (`:186-191`), image layout via clip (`:40-52,206-208`) | Must be an `inkling2v` projector with projection_dim 2304. **Needs the llama.cpp patch** (`tools/vision/Add-Inkling2v.ps1:3-7`); without it clip reports no encoder or an unknown projector and the engine throws (`vision.cpp:183-191`). Unrecognised/mismatched projector: refuse by name. |
| draft / MTP head | DSpark `dflash` file only, `--draft-model`, q4_0 cache required (`model/inkling2.cpp:55-59`); mainline drafter layout refused (`TODO.md` W11) | No `nextn` block in the model file; `nextn_predict_layers > 1` is refused (`runtime/engine.cpp:1845-1848`). |
| generation config | **not read.** `general.file_type`, `general.sampling.*` and `<arch>.context_length` are ignored by the engine (`TODO.md` W12) | Sampling and context come from the CLI/server; the file's hints do not apply. |

Since 2026-12-07 the keys that change the arithmetic are required: a GGUF without
`<arch>.expert_weights_scale`, `.final_logit_softcapping`, `.vocab_size_unpadded`,
or without any of `tokenizer.ggml.eos/eot/eom_token_id` (and no `--eos-ids`) is
refused by name (`model/inkling2.cpp:111-123`, `runtime/main.cpp:2630-2634`,
helper `model/meta_defaults.hpp`). `<arch>.vocab_size` absent still uses the token
table's width, and prints that once. Test: `inkling2_meta_test`
(`tests/engines/inkling2/host/meta_required_test.cpp`, registered at `dev/CMakeLists.txt:2369`; no
run yet).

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
   but absent from `include/hyper/core/gpu_tier.hpp:41-53`, so a future build
   would silently give it the portable tier instead of refusing.
3. CLOSED 2026-12-07: `Mmq::mul` (`kernels/mmq.cu:153-199`) now re-checks
   `Mmq::fits` before `mul_mat_q_case` (`:164-175`): a shape with no tile falls
   back to `native_mmvq`, or refuses by name, instead of reaching the upstream
   switch's `GGML_ABORT` (`:66-67`). The two engine call sites gate as well
   (`runtime/engine.cpp:4467,5520`).

## Gaps

PENDING. Ranked by how many published files hit each gap.
