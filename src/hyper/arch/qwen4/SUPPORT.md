# Qwen4 support record

Model: Qwen4-35B-A3B. Published files: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
Engine folder: `src/hyper/arch/qwen4`. Rule: `AGENTS.md` section 8.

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

Parity: PENDING. The table test (`tests/engines/qwen4/kernels/quant_rows_test.cpp`) proves
dispatch and byte sizes, not arithmetic.

The roles read one list each, so the coverage is exact and a drifted list fails the
table test:

| role | types |
| --- | --- |
| router (`native_mmvq_supported`) and `slots_kind` | the 22 above |
| `iq_row_bytes` | the 22 above, plus BF16 30 (the token embedding) |
| `dq_dispatch` | the 22 above minus Q2_K 10 and MXFP4 39, plus BF16 30 for the embedding |
| `is_iq` (the host gate on the dequant entry points) | the `dq_dispatch` list without BF16 30; `embed_type_supported` adds 30 for the embedding |
| grouped expert gate/up and down (`HYPER_FMT_FMTS`) | every `is_iq` type (all of them) |

Q3_K (11) has a dequantizer and a dot product (`vec_dot_q3_K_q8_1`, VDR 1), so it has both
the grouped expert gate/up and down rows and the `iq_mmvq` row; it is fully dispatched
through this file, with `iq_row_bytes` 110 bytes per 256 values. Q2_K (10) and MXFP4 (39) are
native and have their own mmvq and slots kernels but no dot-product row either, so neither
has a grouped row. A native type's `iq_row_bytes` must equal `native_mmvq_weight_bytes`, and
every native type must have a `slots_kind` row; the table test asserts both for all 22.

Q3_K arithmetic parity against the dequantize-then-dot reference is PENDING; the table test
proves the dispatch row and the byte size, not the arithmetic.

## Requantized or refused

| type | id | what happens | verdict |
| --- | --- | --- | --- |
| F32 | 0 | loads at F32 when the machine holds it; today requantized to BF16 at load | PENDING: keep shipped precision; no size refusal |
| F16 | 1 | loads at F16 when the machine holds it; today requantized to BF16 at load | PENDING: keep shipped precision; no size refusal |
| Q8_K | 15 | not selected | REFUSED |
| BF16 | 30 | gemv/gemm host path | NATIVE for embed, not a quant of record. An all-BF16 set: resident dense weights are read by the host gemv/gemm path and reported as `bf16_bytes`; BF16 expert stacks have no grouped-MMQ row, are read host-side and reported as `bf16_expert_bytes` (not card-resident). The load estimate prints both terms. Arithmetic parity PENDING |
| TQ1_0 | 34 | not selected | REFUSED (BitNet only) |
| TQ2_0 | 35 | not selected | REFUSED (BitNet only) |
| Q1_0 | 41 | not selected | REFUSED |

## Published files (survey)

PENDING. The Unsloth repo file list and the third-party authors users pick, each
file marked NATIVE / CONVERTED / REFUSED with its size. Filled by the W11 survey.

## Non-weight assets

Audited 2026-12-07 (W12). The engine is not the component that reads most of these:
the tokenizer comes from a Python-built pack and the chat template from the server.

| asset | read today | notes |
| --- | --- | --- |
| chat template | server only, from the GGUF | `serve/native_template.py:26` reads `tokenizer.chat_template` and it wins over the pack; `serve/server.py:5537-5547` renders it. The C++ engine never reads it. Absent: pack file, then the bundled Qwen template (`serve/archs.py:90` allows it for Qwen4). A named-set array is not handled: `serve/frontend.py:47` expects a string |
| tokenizer | side pack, not the engine | `tools/hyper_tokenizer.py:254-269` reads `tokenizer.ggml.model/tokens/merges/token_type/pre` and every `*_token_id` into `hyper-lab/packs/<name>/tokenizer`; the server refuses to start without it (`serve/server.py:5926-5932`). The C++ reader keeps every element of an array (`artifact/gguf_reader.hpp`, the `MetaType::ARRAY` case), but no engine code builds a vocabulary from it. The engine reads only the eos, eot and eom ids (`runtime/main.cpp`, the stop-id resolution); all three absent refuses the file by name, a present one is printed once |
| mmproj | declared, build not wired | `vision/vision_registry.hpp:23` maps `qwen4exp` to `qwen3vl_merger`; `vision/vision.cpp:177` calls `clip_init` and `:195` checks `clip.vision.projection_dim`. `GAP.md` P1-2 records that no picture run is recorded |
| draft / MTP head | block 40 inside the weight file, when present | `model/qwen4.cpp` (the `nextn.*` tensors); optional: `model/qwen4_layout.hpp:plan_nextn`. A 40-block file with no nextn key loads trunk-only with the drafter off and one printed line; a partial block or a `--draft-model` that finds no block is refused by name. The separate `MTP/mtp-*.gguf` file loads through `--draft-model` |
| generation config | server only, stop ids | `serve/archs.py:123-124` reads `generation_config.eos_token_id` / `qwen4exp.generation_config.eos_token_id`; `serve/archs.py:106-108` adds 248044 and 248046. No sampling hint is read by anyone; the engine sampler is greedy by default (`runtime/main.cpp`, `Sampling`) |

Owner requirement (W12): a loaded GGUF supplies its own tokenizer and chat template and the
engine runs them natively. Not met: text reaches the engine as token ids, and the template is
rendered by the Python server. Full key table and ranked gaps in `TODO.md` W12.

Metadata that decides arithmetic, positional encoding or the stop condition is resolved in
`model/qwen4_meta.hpp` and never replaced silently: `rope.scaling.type` / `factor` /
`original_context_length`, a `--max-context` above the file's `context_length`, and a file with none
of `tokenizer.ggml.eos_token_id` / `eot_token_id` / `eom_token_id` are REFUSED by name. The nextn/MTP
block is optional: a file with no `nextn_predict_layers` (or 0) loads trunk-only, the drafter is off
and one line says why; a file with some nextn tensors but no usable block is refused naming the
tensor, and `--draft-model` that finds no block is refused naming the flag
(`model/qwen4_layout.hpp:plan_nextn`). `vocab_size`, `expert_shared_feed_forward_length` and
`split.count` keep their declared default and print one line naming the key and the assumed value at
load. The unknown `tokenizer.ggml.pre` default is `tools/hyper_tokenizer.py:211`, outside this
folder, and stays OPEN in `TODO.md` W12.

## Lane coverage

PENDING. See the engine-local task notes W10. Lanes are those in `docs/GPU_LANES.md`; a lane is
upgraded only by a run record.

## Gaps

PENDING. Ranked by how many published files hit each gap.
