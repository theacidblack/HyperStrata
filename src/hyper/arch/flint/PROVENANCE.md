# Provenance - Flint engine

What this engine contains, where each upstream-derived part came from, and what we
changed. Licence: MIT for every llama.cpp/ggml-derived file; the upstream text is in
`third_party/licenses/llama.cpp-MIT.txt`.

## Upstream-derived files

| file | upstream | commit | our changes |
| --- | --- | --- | --- |
| `kernels/mmq.cu`, `kernels/mmq_nvfp4.cu`, `kernels/mmq_nvfp4_halves.cu` | llama.cpp `ggml-cuda/mmq.cuh`, `quantize.cuh`, `common.cuh` | `3cf03257f219afbe7334045ff7c6a06ac68c627d` | host facade and NVFP4 selection. The `kernels/mmq_nvfp4_halves.cu` copy renames `INKLING2_NVFP4_HALVES` to `HYPER_NVFP4_HALVES`; that rename is a real behaviour difference from the root copy and must be settled when the fork lands. |
| `kernels/kernels.cu`, `kernels/fwht.cu` | arithmetic follows ggml graphs; the code is ours | `3cf03257...` | byte-identical to the root copy at the audit date. |
| `model/flint.cpp`, `flint.hpp` | math reference is llama.cpp's `src/models/flint.cpp` (`a37cc46104`) | - | written here: geometry, layer path, routing, KV ring. |

This engine does not call `fattn_*` or `fdec_*`. `fattn.cu` and `fattn_mma.cuh` are
present in the folder only as part of the flat-tree copy and are not compiled; the fork
should not carry them.

`gdn_mma` is not called by this engine.

## Inherited engine frame

`runtime/engine.cpp`, `runtime/engine.hpp`, `runtime/main.cpp`, `runtime/runtime.hpp`,
`experts/cpu_experts.*`, `runtime/dev_*`, `cache/spill.*`,
`vision/vision.*` and the policy headers are copies of the old flat tree, trimmed to Flint (one
`Family` row, one arch row, one factory case; the Qwen4 PLE path removed from `runtime/main.cpp`).
`runtime/engine.cpp` differs from the Qwen4 copy by 16 inserted and 20 deleted lines. These are
the P2 rewrite targets and keep their `// src/hyper/<name>` banners until rewritten.

## Known boundary exception (until P2)

Same as every engine: `SessionHasher`, `SessionIdentityBuilder`, `session_error_name`
and `available_host_bytes` come from `src/hyper/host/conversation_file.cpp` and
`src/hyper/host/conversation_memory.cpp`, compiled into the shell. Recorded as debt.

## Tests

No target compiles or links this engine today. Registry checks read `runtime/engine.cpp` as text;
kernel tests use root copies. The fork must give this engine a test that fails if its
behaviour is reverted.
