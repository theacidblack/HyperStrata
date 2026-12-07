# Provenance - Inkling 2 engine

What this engine contains, where each upstream-derived part came from, and what we
changed. Licence: MIT for every llama.cpp/ggml-derived file; the upstream text is
`dev/third_party/licenses/llama.cpp-MIT.txt`.

## Upstream-derived files

| file | upstream | commit | our changes |
| --- | --- | --- | --- |
| `kernels/mmq.cu`, `kernels/mmq_nvfp4.cu`, `kernels/mmq_nvfp4_halves.cu` | llama.cpp `ggml-cuda/mmq.cuh`, `quantize.cuh`, `common.cuh` | `3cf03257f219afbe7334045ff7c6a06ac68c627d` | host facade; this folder keeps the original `INKLING2_NVFP4_HALVES` switch name. |
| `kernels/kernels.cu` | arithmetic follows ggml graphs; the code is ours | `3cf03257...` | 8 comment lines differ from the root copy (Flint references removed); no functional change. |
| `fattn.cu` (not carried here) | our launcher | - | 2 comment lines differed; this engine does not call `fattn_*` or `fdec_*`, so the fork drops it. |
| `model/inkling2.cu` | math reference is llama.cpp's inkling2 graph | `3cf03257...` | written here: `ink_*`, `situ_rows`, DSpark `ds_*`, the 48-slot caches. Not a copy. |

`kernels/gdn_mma.cu` is carried and compiled, and `kernels/kernels.cu` includes its
facade, but `gdn_mma_step`, its only caller-shaped user, is never called here; GDN
is Qwen3.6's delta-net state, which this model does not have. It is inherited
frame, recorded in `TODO.md` W6.

## Inherited engine frame

`runtime/engine.cpp`, `runtime/engine.hpp`, `runtime/main.cpp`, `runtime/runtime.hpp`,
`experts/cpu_experts.*`, `runtime/dev_*`, `cache/spill.*`,
`vision/vision.*` and the policy headers are copies of the old flat tree, trimmed to Inkling 2.
They keep their `// src/hyper/<name>` banners and are the P2 rewrite targets. The
shared tests copied in beside them are listed in `FILES.md` section 5.

## Engine-only surface

This engine alone reads `--attn-requant` and `--loop-bf16`, and the environment names
`INKLING2_STAGE_INFO`, `INKLING2_STAGE_LOG`, `INKLING2_GROUP_MAX`, `INKLING2_SPLIT_READ`,
`INKLING2_GROUP_READ`, `INKLING2_Q4_CHECK`, `INKLING2_DS_TRACE`, `INKLING2_ATTN_SPLIT`,
`INKLING2_FLASH_V2` and `INKLING2_NVFP4_HALVES`. Today the last one is read inside the
shared `kernels/mmq_nvfp4_halves.cu`; it moves with the fork.

## What was removed, and why it is not a provenance loss

- 41 files of the other three families went in the trim; `FILES.md` section 7 lists
  them.
- 19 unreachable files went in wave 2 (2026-12-07): three orphan headers and 16
  test copies whose definitions or facts live on elsewhere. `FILES.md` section 8
  gives each one's twin and evidence. No upstream code left with them: the orphan
  headers are copies of headers in `include/hyper/`, and the test copies are
  identical to registered root tests.

## Known boundary exception (until P2)

Same as every engine: `SessionHasher`, `SessionIdentityBuilder`, `session_error_name`
and `available_host_bytes` come from the shell-compiled conversation store. Recorded as
debt.

## Tests

The engine target `hyper_inkling2` compiles the 24 sources in `BUILD.txt`. Five
test targets compile one file from this folder and are registered with `add_test`:
`hyper_ink_kv_fmt_test`, `inkling2_quant_rows_test`,
`inkling2_iq1_s_parity_test`, `inkling2_mmq_fallback_test` and
`inkling2_meta_test`. The four `tests/host` copies and the three `tests/tools`
programs have no registered target here (`FILES.md` section 5). A fork must add a
test that fails on revert.
