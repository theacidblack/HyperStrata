# Provenance - Qwen4 engine

What this engine contains, where each upstream-derived part came from, and what we
changed. Licence: MIT for every llama.cpp/ggml-derived file; the upstream text is in
`third_party/licenses/llama.cpp-MIT.txt`.

## Upstream-derived files

| file | upstream | commit | our changes |
| --- | --- | --- | --- |
| `fattn_mma.cuh` | `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | `3cf03257f219afbe7334045ff7c6a06ac68c627d` | three marked changes: a computed causal mask, per-tile softmax max/sum output, and the tile receiving that output. Recorded in `third_party/records/llama.cpp/patches/fattn-mma.patch`. Upstream SHA256 `39f766ffc260595f1483adbf4c5b3741c43a84691edba703d2cac6fa80a97a32`. |
| `fattn.cu` | our launcher around the kernel above | - | replaces llama.cpp's `launch_fattn()`; adds the `fdec_*` decode kernels. |
| `kernels/mmq.cu` | llama.cpp `ggml-cuda/mmq.cuh`, `quantize.cuh`, `common.cuh` | `3cf03257...` | host facade and tile dispatch. The template instantiations are compiled from the pinned checkout, not copied. |
| `kernels/mmq_nvfp4.cu` | llama.cpp NVFP4 tiles | `3cf03257...` | W4A8 tile selection. |
| `kernels/mmq_nvfp4_halves.cu` | upstream `mmq_own.cu` `gemm_iq_f16_grouped_kernel` (WG_BM 64, WG_BN 128) | not recorded in-file | NVFP4 as fp16 tensor-core halves. Two local changes: three comment lines and the `INKLING2_NVFP4_HALVES` to `HYPER_NVFP4_HALVES` env name. **Attribution debt: no licence line and no commit in the file.** |
| `attention/qwen4_attend_flash.cuh` | merge arithmetic from `fattn_mma.cuh` and `fattn-common.cuh` | `3cf03257...` | QSA attention over q4_0/q8_0/fp16 KV, plus the split arm. The file names the source but carries no licence line. |
| `kernels/kernels.cu`, `kernels/fwht.cu` | arithmetic follows ggml graphs; the code is ours | `3cf03257...` | written here, with the ggml reference named in the file banner. |

`gdn_mma` is reached from this engine but lives in the shared kernel surface today
(`src/kernels/cuda/gdn_mma.*`, adapted from llama.cpp `7182ef71e6d5dd0c8ea76486fac134fcd25025d4`).

## Ours

`model/qwen4.cpp` and the root `qwen4.hpp`, `model/qwen4_layout.hpp`,
`model/qwen4_math.hpp`, `model/qwen4_replay.hpp`, the
`hyper_connections/qwen4_hc*`, `ple/qwen4_ple*`, `attention/qwen4_qsa*`,
`gdn/qwen4_gdn*`, `drafter/qwen4_mtp*`, `experts/qwen4_shexp*`,
`attention/qwen4_attend_*`, `model/qwen4_profile.*`, `vision/vision.*`,
`vision/vision_registry.hpp`, `experts/cpu_experts.*`, `runtime/dev_*`,
`cache/spill.*`, `runtime/runtime.hpp`, the policy headers,
`runtime/subsystem_log.hpp`, `experts/expert_hint.hpp`,
`cache/conversations.hpp`, `drafter/guesses.hpp`, `runtime/cpu_pin_list.hpp`,
`runtime/main_cli_env.hpp`.

Some of these are copied from the old flat `src/hyper` tree and still carry a
`// src/hyper/<name>` banner: `runtime/engine.cpp/.hpp`, `runtime/main.cpp`,
`experts/cpu_experts.*`, `cache/spill.*`, `vision/vision.*`, `runtime/dev_*`,
`experts/expert_hint.hpp`, `cache/conversations.hpp`, `drafter/guesses.hpp`,
`experts/stage_*`, the `*_policy.hpp` files, `runtime/cpu_pin_list.hpp`,
`runtime/main_cli_env.hpp`, `runtime/runtime.hpp`, `runtime/subsystem_log.hpp`,
`kernels/gdn_mma_control.hpp`.
`runtime/engine.cpp` is 8574 lines and `runtime/main.cpp` 2684; they are the
largest inherited surface in the engine and the first P2 rewrite target. The
banner stays until rewritten.

## Qwen4-only surface

- Vision: `vision/vision_registry.hpp` holds the one row `qwen4exp` -> projector
  `qwen3vl_merger`.
- 28 environment names, used here and by no other engine: `HYPER_HC_FUSED`,
  `HYPER_HC_MEAN_Q8`, `HYPER_SHEXP_FUSED`, the `HYPER_PLE_*` set, and the
  `HYPER_QWEN4_*` set (`FLASH`, `FLASH_SPLIT`, `GDN`, `GDN_FUSED`, `HC_FAST`,
  `HC2`, `MTP_QSA`, `PLE`, `PLE_BATCH`, `PLE_CACHE_MB`, `PLE_FAULT`,
  `PLE_PREFAULT_INLINE`, `PROFILE`, `PROFILE_OUT`, `QSA`, `QSA_PACK`, `QSA_ROWS`,
  `QSA_ROWSCORE`, `QSA_SELECT`, `QSA_SPLIT`, `QSA_TOP`, `REPLAY`).
- `HYPER_ARCH_QWEN4` appears in this engine's sources; no live target defines it.

## Known boundary exception (until P2)

The engine calls `hyper::core::SessionHasher`, `SessionIdentityBuilder`,
`session_error_name`, `conversation_memory_admit` and `available_host_bytes`, defined
in `src/hyper/host/conversation_file.cpp` and `src/hyper/host/conversation_memory.cpp`, which the
shell compiles. Conversation storage is a shell/server responsibility, so this call is
recorded as debt, not as engine ownership.

## Tests

26 targets compile a file from this folder. `cache/conversations.hpp` and
`drafter/guesses.hpp` are not part of the container; only their tests build them. Two tests are known failing at
the audit date and stay tracked, not silenced: `qwen4_attend_mask_test` and
`qwen4_attend_flash_test` (0.03-0.06 over the 2e-2 room). A number of test files in
this folder are unused copies of root test sources; the root copies are what the
targets build, so the folder copies are dead and go with the fork.
