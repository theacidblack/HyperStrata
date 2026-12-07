# Provenance - Inkling 2 engine

What this engine contains, where each upstream-derived part came from, and what we
changed. Licence: MIT for every llama.cpp/ggml-derived file; the upstream text is in
`third_party/licenses/llama.cpp-MIT.txt`.

## Upstream-derived files

| file | upstream | commit | our changes |
| --- | --- | --- | --- |
| `kernels/mmq.cu`, `kernels/mmq_nvfp4.cu`, `kernels/mmq_nvfp4_halves.cu` | llama.cpp `ggml-cuda/mmq.cuh`, `quantize.cuh`, `common.cuh` | `3cf03257f219afbe7334045ff7c6a06ac68c627d` | host facade; this folder keeps the original `INKLING2_NVFP4_HALVES` switch name. |
| `kernels/kernels.cu` | arithmetic follows ggml graphs; the code is ours | `3cf03257...` | 8 comment lines differ from the root copy (Flint references removed); no functional change. |
| `fattn.cu` (not carried here) | our launcher | - | 2 comment lines differed; this engine does not call `fattn_*` or `fdec_*`, so the fork drops it. |
| `model/inkling2.cu` | math reference is llama.cpp's inkling2 graph | `3cf03257...` | written here: `ink_*`, `situ_rows`, DSpark `ds_*`, the 48-slot caches. Not a copy. |

`gdn_mma` is not called by this engine.

## Inherited engine frame

`runtime/engine.cpp`, `runtime/engine.hpp`, `runtime/main.cpp`, `runtime/runtime.hpp`,
`experts/cpu_experts.*`, `runtime/dev_*`, `cache/spill.*`,
`vision/vision.*` and the policy headers are copies of the old flat tree, trimmed to Inkling 2.
They keep their `// src/hyper/<name>` banners and are the P2 rewrite targets.

## Engine-only surface

This engine alone reads `--attn-requant` and `--loop-bf16`, and the environment names
`INKLING2_STAGE_INFO`, `INKLING2_STAGE_LOG`, `INKLING2_GROUP_MAX`, `INKLING2_SPLIT_READ`,
`INKLING2_GROUP_READ`, `INKLING2_Q4_CHECK`, `INKLING2_DS_TRACE`, `INKLING2_ATTN_SPLIT`,
`INKLING2_FLASH_V2` and `INKLING2_NVFP4_HALVES`. Today the last one is read inside the
shared `kernels/mmq_nvfp4_halves.cu`; it moves with the fork.

## Known boundary exception (until P2)

Same as every engine: `SessionHasher`, `SessionIdentityBuilder`, `session_error_name`
and `available_host_bytes` come from the shell-compiled conversation store. Recorded as
debt.

## Tests

`hyper_ink_kv_fmt_test` is the only target that compiles any file from this folder. The
rest of the coverage is text scans. The fork must add a test that fails on revert.
