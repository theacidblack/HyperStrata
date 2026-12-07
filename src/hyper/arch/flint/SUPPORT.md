# Flint support record

Model: Flint 40B-A2.5B. Published files: https://huggingface.co/unsloth/flint-GGUF
Engine folder: `src/hyper/arch/flint`. Rule: `AGENTS.md` section 8.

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
| IQ1_S | 19 | IQ |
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

## Dispatch roles

One list per role lives in `kernels/quant_roles.hpp`, and every dispatch, size and slots
function reads its own list. `tests/engines/flint/kernels/quant_rows_test.cpp` proves each entry point
against it. Before this change there were seven hand-kept lists plus a `dq_dispatch`
default that wrote nothing.

| role | list | types |
| --- | --- | --- |
| native matvec (own kernels + iq handoff) | `HYPER_NATIVE_FMTS` | 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39, 40, 42 |
| own matvec kernels | `HYPER_OWN_FMTS` | 2, 6, 8, 10, 11, 12, 13, 14, 20, 23, 39, 42 |
| iq handoff to `iq_mmvq` | `HYPER_IQ_FMTS` | 3, 7, 16, 17, 18, 19, 21, 22, 29, 40 |
| `iq_mmvq` / slots | `HYPER_MMVQ_FMTS` | 2, 3, 6, 7, 8, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42 |
| grouped gate/up | `HYPER_GU_FMTS` | 2, 3, 6, 8, 12, 13, 16, 17, 18, 19, 21, 22, 23, 29, 40, 42 (+14 with `HYPER_Q6K_EXPERTS`) |
| grouped down | `HYPER_D_FMTS` | 2, 3, 6, 7, 8, 13, 19, 20, 23, 40, 42 (+14 with `HYPER_Q6K_EXPERTS`) |
| dequantizer | `HYPER_DQ_ROWS` | 2, 3, 6, 7, 8, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42 |
| row size only | `HYPER_ROW_ONLY_FMTS` | 10 (native, no dequantizer), 30 (BF16 float), 39 (native, no dequantizer) |
| prompt MMQ | `HYPER_MMQ_FMTS` | 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 39 (40 takes `mmq_nvfp4*.cu` under `HYPER_NVFP4`) |

Q2_K (10) and MXFP4 (39) have a native matvec kernel and a row size but no dequantizer:
`iq_kernels.cu` has no `dq_q2_K` / `dq_mxfp4`, so `is_iq()` is false for both and
`dq_dispatch` has no row. The row test makes that a static assertion, so adding one without
its kernel cannot compile.

A type outside a role list is refused at the host entry by name: `iq_mmvq` and `iq_mmvq_slots`
throw `std::runtime_error` with the type id, the four dequant entries throw with the type,
`native_expert_grouped` names the gate/up or down type, and `slots_kind` returns 0 (no
kernel) for a non-native type instead of aborting. `dq_dispatch`'s device default traps; it
is unreachable because every host entry gates on `is_iq()` / `embed_type_supported()`.

Parity: PENDING. The table test (`tests/engines/flint/kernels/quant_rows_test.cpp`) proves
dispatch and byte sizes, not arithmetic. IQ1_S (19) adds
`tests/engines/flint/kernels/iq1s_parity_test.cpp`: every block value against a host reference
built from `block_iq1_s` / `iq1s_grid` / `IQ1S_DELTA`, and one dot against the
dequantized values. Result PENDING until it runs on a lane.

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

Survey recorded in `TODO.md` W11 section A, read from each GGUF header, not from
a run: the subject repo's 12 weight files are NATIVE at the tensor-type level (the
three UD files that used to convert their IQ1_S 19 tensors are native since 19
joined the table), 0 CONVERTED and 0 REFUSED; the wider ecosystem (47 GGUF repos,
334 weight files) is in section C. No load record exists for any of them, so no
verdict here is a support claim.

## Non-weight assets

Audit 2026-12-07 (W12). "Engine" is this container; `serve/` is cited, not owned here.

| asset | engine today | where it actually comes from | verdict |
| --- | --- | --- | --- |
| chat template (`tokenizer.chat_template`) | **not read** | serve reads it from the GGUF (`serve/native_template.py:1-30`, `server.py:5531-5545`); flint refuses a GGUF and pack that both lack it (`serve/archs.py:90-100`) | works through serve; engine-direct has no template |
| named templates (`tokenizer.chat_template.<name>`) | not read | nobody | a GGUF with only named sets is refused by serve for flint |
| tokenizer vocabulary (`tokenizer.ggml.model/tokens/merges/scores/token_type/pre`) | **not read** | tools/hyper_tokenizer.py writes a pack; serve tokenizes | the engine cannot tokenize text; callers pass token ids |
| stop ids (`tokenizer.ggml.eos/eot/eom_token_id`) | read; all absent refused by name, present taken and printed once (`runtime/meta_policy.hpp`, `main.cpp`) | the GGUF only | enforced 2026-12-07 |
| `tokenizer.ggml.add_bos_token` | read; `true` refused by name, false/absent printed once (`meta_policy.hpp`, `flint.cpp`) | the pack writes false (tools/hyper_tokenizer.py:637) | enforced 2026-12-07; the engine never adds a BOS |
| `tokenizer.ggml.bos/unk/pad` ids, `add_eos_token` | not read | bos: serve/server.py:1418 (template token); unk/pad/add_eos: nobody | not part of the prompt path |
| generation config (`general.sampling.*`) | not read | per-family table in `serve/archs.py:180-183` | ignored in the file; the table decides |
| mmproj / `clip.*` | refused before any encoder (`runtime/engine.cpp`, `Engine::load` calls `mmproj_refusal`; `vision/vision_registry.hpp` row) | none | correct: the flint row has no picture path |
| draft / MTP head (`flint.nextn_predict_layers`) | read; `> 1` refused, absent = 0 (`runtime/engine.cpp`, `Engine::load`) | `--draft-model` needs a `blk.N.nextn.eh_proj.weight`, else refused by name (`runtime/engine.cpp`, `Engine::load`) | a DFlash2 GGUF (`general.architecture = dflash`) is refused; `--draft-model` without `--draft` is silently ignored |
| rope scaling (`flint.rope.scaling.*`) | refused by name unless `type = none` or absent (`meta_policy.hpp`, `flint.cpp`) | unscaled load would change every score | enforced 2026-12-07; no silent unscaled run |
| context (`flint.context_length`) | `--max-context` above it refused, both numbers named; absent printed as unchecked (`meta_policy.hpp`, `flint.cpp`) | `--max-context` still decides within the file's bound | enforced 2026-12-07 |

Full key table and ranked gaps: `TODO.md` W12.

## Lane coverage

PENDING. `TODO.md` W10 lists the path each lane takes and its tier. Every Flint
row there is COMPILE-ONLY, UNKNOWN, or UNSUPPORTED; no Flint run exists on any
lane, so no lane is PROVEN for this engine.

## Gaps

Ranked by how many published files hit each gap: `TODO.md` W11 section D. Open
items are IQ1_S 19 (native, parity run still PENDING), the ROCmFPX/ROCMFP4/PXQN4
fork types, the DFlash2 draft head, and files larger than the rig holds.
