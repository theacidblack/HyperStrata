# Provenance - Qwen3.6 engine

What this engine contains, where each upstream-derived part came from, and what we
changed. Licence: MIT for every llama.cpp/ggml-derived file; the upstream text is in
`third_party/licenses/llama.cpp-MIT.txt`.

## Upstream-derived files

| file | upstream | commit | our changes |
| --- | --- | --- | --- |
| `fattn_mma.cuh` | `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | `3cf03257f219afbe7334045ff7c6a06ac68c627d` | three marked changes: a computed causal mask, per-tile softmax max/sum output, and the tile receiving that output. Recorded in `third_party/records/llama.cpp/patches/fattn-mma.patch`. Upstream SHA256 `39f766ffc260595f1483adbf4c5b3741c43a84691edba703d2cac6fa80a97a32`. |
| `fattn.cu` | our launcher around the kernel above | - | replaces llama.cpp's `launch_fattn()`; adds the `fdec_*` decode kernels. |
| `mmq.cu`, `mmq_nvfp4.cu`, `mmq_nvfp4_halves.cu` | llama.cpp `ggml-cuda/mmq.cuh`, `quantize.cuh`, `common.cuh` | `3cf03257...` | host facade, tile dispatch, NVFP4 W4A8 selection. The template instantiations are compiled from the pinned checkout, not copied. |
| `kernels.cu`, `fwht.cu` | arithmetic follows ggml graphs; the code is ours | `3cf03257...` | written here, with the ggml reference named in the file banner. |

`gdn_mma` is reached from this engine but lives in the shared kernel surface today
(`src/kernels/cuda/gdn_mma.*`, adapted from llama.cpp `7182ef71e6d5dd0c8ea76486fac134fcd25025d4`).

## Inherited engine frame

`engine.cpp`, `engine.hpp`, `main.cpp`, `runtime.hpp`, `cpu_experts.*`, `dev_*`, `spill.*`,
`vision.*` and the policy headers are copies of the old flat `src/hyper` tree, trimmed to
this family (one `Family` row, one arch row, one factory case). They are the largest
inherited surface in the engine and the first rewrite target in P2. Each keeps its
`// src/hyper/<name>` banner until rewritten.

## Known boundary exception (until P2)

The engine calls `hyper::core::SessionHasher`, `SessionIdentityBuilder`,
`session_error_name` and `available_host_bytes`, defined in
`src/hyper/host/conversation_file.cpp` and `src/hyper/host/conversation_memory.cpp`, which the
`hyper` executable compiles. Conversation storage is a shell/server responsibility, so
this call is recorded as debt, not as engine ownership.

## Files this engine does not use

`fattn.cu` and `fattn_mma.cuh` are used here. `mmq` is used here. The engine does not
call the Qwen4-specific `qwen4_*` kernels; those live in the Qwen4 engine only.
