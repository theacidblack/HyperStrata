# Qwen3.6 support record

Model: Qwen3.6-35B-A3B-MTP. Published files: https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF
Engine folder: `src/hyper/arch/qwen35`. Rule: `AGENTS.md` section 8.

This file is the engine's claim of what it can run. A row is only as good as its
evidence column. Unmeasured stays PENDING; a dispatch table alone is not support.

## Rule

- Quant types are never removed or narrowed, in this engine or any other.
- A type with no native matrix-vector path is converted to BF16 or F32 at load
  (`upload_as()` keeps a dense matrix in its GGUF type only when
  `native_mmvq_supported(type)` is true). The row below says which types take
  that path; nothing is widened or narrowed silently.
- Never refuse a file for size: the estimate is printed and the machine decides.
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

### What the lists promise

Each role is one list in `kernels/quant_roles.hpp`, and the function that dispatches
that role consumes it. The table walks the lists, not a copy of them; a type is in a
list only when its kernel exists in this build.

| role | list | ids |
| --- | --- | --- |
| native matvec (router) | `HYPER_NATIVE_FMTS` | 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39, 40, 42 |
| `iq_mmvq` / slots | `HYPER_MMVQ_FMTS` | 2, 3, 6, 7, 8, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42 |
| grouped expert gate/up | `HYPER_GU_FMTS` | 2, 3, 6, 8, 12, 13, 16, 17, 18, 19, 21, 22, 23, 29, 40, 42 (+14 with `HYPER_Q6K_EXPERTS`) |
| grouped expert down | `HYPER_D_FMTS` | 2, 3, 6, 7, 8, 13, 19, 20, 23, 42, 40 (+14 with `HYPER_Q6K_EXPERTS`) |
| dequant (`is_iq`) | `HYPER_DQ_FMTS` | 2, 3, 6, 7, 8, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42 |
| MMQ prompt tiles | `HYPER_MMQ_FMTS` | 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 39; NVFP4 (40) through its own tile path when `HYPER_NVFP4` is on |

Q2_K (10) and MXFP4 (39) are native and on the MMQ list, but have no dequantizer, so
they are deliberately absent from `is_iq()`/`HYPER_DQ_FMTS`: there is no `dq_q2_k` or
`dq_mxfp4`, and listing them would make the dequant entry points accept a type whose
dispatch writes nothing. Their decode is `native_mmvq`'s own kernel, not `iq_mmvq`.
IQ1_S (19) is on every list, including the grouped expert gate/up and down sets since
2026-12-07; a load record on a real lane is still PENDING.

`tests/engines/qwen35/kernels/quant_rows_test.cpp` walks every list: each native type's
`iq_row_bytes` equals `native_mmvq_weight_bytes`, every `is_iq` type has a row, every
grouped type has a row and is in `is_iq`, every MMQ type is admitted by `Mmq::built`
(the card-independent half of `Mmq::fits`), and the set of sized types (except BF16)
is exactly the native set.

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

Parity: PENDING. The table test (`tests/engines/qwen35/kernels/quant_rows_test.cpp`) proves
dispatch and byte sizes, not arithmetic.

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

Measured 2026-12-07 from the repo's GGUF headers; the full table is `TODO.md`
W11 A. 29 files: 23 weight GGUFs, 3 mmproj, 1 imatrix, 2 text. Verdict:
26 NATIVE (23 weights + 3 mmproj), 0 CONVERTED, 0 REFUSED; the imatrix is not a
model. Five weight files do not fit this rig (8 GB VRAM / 32 GB RAM) at their
shipped size, which is a size refusal, not a support refusal; three more are
marginal. This repo is the MTP build: the draft head is part of the support claim.

## Non-weight assets

Audited 2026-12-07 (TODO.md W11 B). "Engine" is the binary in this folder; "server" is
`serve/`, which owns its half and is not this folder's to change.

| asset | read today | by whom | notes |
| --- | --- | --- | --- |
| chat template | yes, `tokenizer.chat_template` | server: `serve/native_template.py:14-29` | the engine reads none. A missing or unparseable template falls back to the bundled `serve/chat_template.jinja` for this family (`serve/archs.py:90-101`), silently. Not yet "no per-model template in code". |
| tokenizer | ids only: `eos`/`eot`/`eom` (`runtime/main.cpp:2623`), `mask` for Clover (`model/qwen35.cpp:108`) | engine | vocabulary, merges and `pre` are not read by the engine; text becomes ids through a pack built by `dev/tools/hyper_tokenizer.py:258-267`. A side file is required today. All of `eos`/`eot`/`eom` absent (and no `--eos-ids`) is now refused by name before generation; ids present are printed once (`model/metadata_gates.hpp` `gate_stops`). |
| mmproj | `clip.vision.projection_dim`; the rest through llama.cpp's `clip_init` | engine, `vision/vision.cpp:177`, `:195` | `--mmproj FILE` is the projector, encoded on the CPU. The projector type comes from the vision registry, not from the file. |
| draft / MTP head | `nextn_predict_layers` plus four `nextn.*` tensors in block `block_count-1` | engine, `runtime/engine.cpp` `load_shape`, `:4384-4391` | on by default where the block is present; absent prints "draft is off: `nextn_predict_layers` is absent" once at load, and `--draft-model`/`--batch-mtp` are refused by name (`gate_draft`). A separate head file works through `--draft-model`. A standalone draft/MTP GGUF (nextn tensors, no `blk.0.*` trunk) is recognised by shape: as `--model` it is refused by name ("this GGUF is a draft/MTP head, not a model ... load it with `--draft-model <file>`"); as `--draft-model` it is accepted when `nextn.eh_proj`/`.enorm`/`.hnorm` are present and refused naming the first that is missing (`gate_draft_file`, `tests/engines/qwen35/host/draft_file_gate_test.cpp`). |
| generation config | `general.sampling.top_k`/`top_p`/`temp`: no; `context_length`: yes, at load | nobody for sampling; engine for `context_length` | sampling is the CLI's. `context_length` is now a ceiling on `--max-context`: a larger request is refused with both numbers, a smaller one is taken and the effective context is printed once (`model/metadata_gates.hpp` `gate_context`, `runtime/engine.cpp:1841`). |

## Lane coverage

PENDING. See `TODO.md` W10. Lanes are those in `docs/os/MATRIX.md`; a lane is
upgraded only by a run record.

## Gaps

PENDING. Ranked by how many published files hit each gap.
