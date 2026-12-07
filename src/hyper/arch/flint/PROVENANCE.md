# Provenance - Flint engine

What this engine contains, where each upstream-derived part came from, and what we
changed. Licence: MIT for every llama.cpp/ggml-derived file; the upstream text is in
`third_party/licenses/llama.cpp-MIT.txt`.

The frame was copied from the Qwen4 container's trim of the old flat tree; that
engine is named because the copy came from it and someone comparing the two needs
to know which file is the parent of this one.

## Upstream-derived files

| file | upstream | commit | our changes |
| --- | --- | --- | --- |
| `kernels/mmq.cu`, `kernels/mmq_nvfp4.cu`, `kernels/mmq_nvfp4_halves.cu` | llama.cpp `ggml-cuda/mmq.cuh`, `quantize.cuh`, `common.cuh` | `3cf03257f219afbe7334045ff7c6a06ac68c627d` | host facade and NVFP4 selection. The `kernels/mmq_nvfp4_halves.cu` copy reads this engine's own `HYPER_NVFP4_HALVES` switch; the root copy's switch name is not used here. |
| `kernels/kernels.cu`, `kernels/fwht.cu` | arithmetic follows ggml graphs; the code is ours | `3cf03257...` | forked from the root copy; the two have diverged since (file banner and local edits), so the root copy is not a reference for this one. |
| `model/flint.cpp`, `flint.hpp` | math reference is llama.cpp's `src/models/flint.cpp` (`a37cc46104`) | - | written here: geometry, layer path, routing, KV ring. |

This engine does not call `fattn_*` or `fdec_*`. No attention or decoder file
from the flat tree is in this folder, and no source here includes one. The
attention this engine runs is `attend`/`attend_batch` in `kernels/kernels.cu`.

`gdn_mma` is not called by this engine. The five `kernels/gdn_mma*` files stay
because `kernels/kernels.cu` includes `kernels/gdn_mma.hpp` under `HYPER_GDN_MMA`
and the kernel library expects the symbols; nothing in `model/flint.cpp` reaches them.

## Inherited engine frame

`runtime/engine.cpp`, `runtime/engine.hpp`, `runtime/main.cpp`, `runtime/runtime.hpp`,
`experts/cpu_experts.*`, `runtime/dev_*`, `cache/spill.*`,
`vision/vision.*` and the policy headers are copies of the old flat tree, trimmed to Flint (one
`Family` row, one arch row, one factory case; the Qwen4 PLE path removed from `runtime/main.cpp`).
`runtime/engine.cpp` differs from the Qwen4 copy by 174 inserted and 162 deleted lines
(measured 2026-12-07, P3; the number moves with each wave). These are
the P2 rewrite targets and keep their `// src/hyper/<name>` banners until rewritten.

## Known boundary exception (until P2)

Same as every engine: `SessionHasher`, `SessionIdentityBuilder`, `session_error_name`
and `available_host_bytes` come from `src/hyper/host/conversation_file.cpp` and
`src/hyper/host/conversation_memory.cpp`, compiled into the shell. Recorded as debt.

## Tests

Five test sources under `tests/engines/flint/` are named by root `CMakeLists.txt`
targets that compile them against this folder's own kernels; no manual tool exists
for this engine. The tests prove the metadata rules, the resident gate, the quant
rows, the MMQ tile fallback and IQ1_S parity. There is still no test that would
fail if this unit's attention, routing or KV ring were reverted; that remains the
first test job for this container.
