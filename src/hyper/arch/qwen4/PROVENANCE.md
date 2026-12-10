# Provenance - Qwen4 engine

What this engine contains, where each upstream-derived part came from, and what we
changed. Licence: MIT for every llama.cpp/ggml-derived file; the upstream text is in
`third_party/licenses/llama.cpp-MIT.txt`.

There is no `fattn_mma.cuh` and no `fattn.cu` in this folder. Their arithmetic
reaches this engine only through `attention/qwen4_attend_flash.cuh`, below.

## Upstream-derived files

| file | upstream | commit | our changes |
| --- | --- | --- | --- |
| `kernels/native/native_mmvq.cu` | `ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}` and `ggml/src/ggml-common.h` | `3cf03257f219afbe7334045ff7c6a06ac68c627d` | the native quantized matvec for this engine's lanes; MIT notice kept in the file banner. |
| `kernels/iq/iq_kernels.cu` | `ggml/src/ggml-cuda/{vecdotq.cuh,dequantize.cuh,quantize.cu}` | the pinned commit named in the file; no SHA in the banner | the `vec_dot_*_q8_1` dot products, the dequantizers and the q8_1 quantizer, transcribed; block structs and codebook grids from the same tree's `ggml-common.h`. |
| `kernels/verify/verify_kernels.cu` | the single-token originals of the same tree (`fused_gdn.cu`, `elementwise.cu`) | the same pinned commit | the verify window's per-token arithmetic, same operation order, so a window reproduces plain decode bit for bit. |
| `kernels/mmq/mmq.cu` | llama.cpp `ggml-cuda/mmq.cuh`, `quantize.cuh`, `common.cuh` | `3cf03257...` | host facade and tile dispatch. The template instantiations are compiled from the pinned checkout, not copied. |
| `kernels/mmq/mmq_nvfp4.cu` | llama.cpp NVFP4 tiles | `3cf03257...` | W4A8 tile selection. |
| `kernels/mmq/mmq_nvfp4_halves.cu` | upstream `mmq_own.cu` `gemm_iq_f16_grouped_kernel` (WG_BM 64, WG_BN 128) | not recorded in-file | NVFP4 as fp16 tensor-core halves. Two local changes: three comment lines and the `INKLING2_NVFP4_HALVES` to `HYPER_NVFP4_HALVES` env name. **Attribution debt: no licence line and no commit in the file.** |
| `kernels/gdn/gdn_mma.cu`, `kernels/gdn/gdn_mma.cuh`, `kernels/gdn/gdn_mma_helpers.cuh` | llama.cpp GDN MMA kernel, PR #29353 | `7182ef71e6d5dd0c8ea76486fac134fcd25025d4` | the copy now lives here, not in `src/kernels/cuda/`; the banner names the commit and the licence. |
| `attention/qwen4_attend_flash.cuh` | merge arithmetic from `fattn_mma.cuh` and `fattn-common.cuh` | `3cf03257...` | QSA attention over q4_0/q8_0/fp16 KV, plus the split arm. The file names the source but carries no licence line. |
| `kernels/misc/kernels.cu`, `kernels/misc/fwht.cu` | arithmetic follows ggml graphs; the code is ours | `3cf03257...` | written here, with the ggml reference named in the file banner. |

The GDN MMA family was inherited through the shared kernel surface
(`src/kernels/cuda/gdn_mma.*`). This engine now carries its own copy, and nothing
here includes that shared path.

## Ours

`model/qwen4.cpp` and the root `qwen4.hpp`, `model/qwen4_layout.hpp`,
`model/qwen4_math.hpp`, `model/qwen4_meta.hpp`, `model/qwen4_replay.hpp`, the
`hyper_connections/qwen4_hc*`, `ple/qwen4_ple*`, `attention/qwen4_qsa*`,
`gdn/qwen4_gdn*`, `drafter/qwen4_mtp*`, `experts/qwen4_shexp*`,
`attention/qwen4_attend_*`, `model/qwen4_profile.*`, `vision/vision.*`,
`vision/vision_registry.hpp`, `experts/cpu_experts.*`, `runtime/dev_*`,
`cache/spill.*`, `runtime/runtime.hpp`, the policy headers,
`runtime/subsystem_log.hpp`, `experts/expert_hint.hpp`,
`cache/conversations.hpp`, `drafter/guesses.hpp`, `runtime/cpu_pin_list.hpp`,
`runtime/main_cli_env.hpp`, `platform/cpu_relax.hpp`, `platform/utf8_path.hpp`,
and the `artifact/` reader.

Written here, split out of the files above with no upstream text: the command
line under `runtime/cli/` (main, serve, session, args, env); the engine host's
split under `runtime/engine/`; the model's path split under `model/` (loader,
attend, attend_store, block, mtp); the AUTO memory and transfer modules under
`runtime/net_load/`; the QSA device bodies under `attention/qsa/`; the adaptive
expert-cache policy under
`experts/policy/`; the tiered expert brain under `experts/brain/`; the PLE
reader, block and prefetch split under `ple/reader/`, `ple/block/` and
`ple/prefetch/`; the host KV tier under `cache/kv_host/`; and the cold stores
under `cache/disk/`.

Some of these are copied from the old flat `src/hyper` tree and still carry a
`// src/hyper/<name>` banner: `runtime/engine.cpp/.hpp`, `runtime/cli/main.cpp`,
`experts/cpu_experts.*`, `cache/spill.*`, `vision/vision.*`, `runtime/dev_*`,
`experts/expert_hint.hpp`, `cache/conversations.hpp`, `drafter/guesses.hpp`,
`experts/stage_*`, the `*_policy.hpp` files, `runtime/cpu_pin_list.hpp`,
`runtime/main_cli_env.hpp`, `runtime/runtime.hpp`, `runtime/subsystem_log.hpp`.

`runtime/engine.cpp` was 9,435 lines; it is now the 527-line engine core, and the
paths it carried are in `runtime/engine/{load,prompt,decode,experts,stage,kv,graphs}.cpp`,
with `experts.cpp` and `load.cpp` split again into `runtime/engine/experts/` and
`runtime/engine/load/`. All of them are compiled sources in `BUILD.txt`. The command
line is `runtime/cli/main.cpp` (900 lines), with the serve loop and the session beside
it. They are the largest inherited surface in the engine and the first P2 rewrite
target. The banner stays until rewritten.

## Qwen4-only surface

- Vision: `vision/vision_registry.hpp` holds the one row `qwen4exp` -> projector
  `qwen3vl_merger`.
- The environment names this engine reads: `HYPER_HC_FUSED`, `HYPER_HC_MEAN_Q8`,
  `HYPER_SHEXP_FUSED`, the `HYPER_PLE_*` set (`MMAP`, `PREFAULT`, `PREFETCH`,
  `PREFETCH_DECODE`), and the 23 `HYPER_QWEN4_*` names (`FLASH`, `FLASH_SPLIT`,
  `GDN`, `GDN_FUSED`, `HC_FAST`, `HC2`, `IDX_KV`, `MTP_QSA`, `PLE`, `PLE_BATCH`,
  `PLE_CACHE_MB`, `PLE_FAULT`, `PLE_PREFAULT_INLINE`, `PROFILE`, `PROFILE_OUT`,
  `QSA`, `QSA_PACK`, `QSA_ROWS`, `QSA_ROWSCORE`, `QSA_SELECT`, `QSA_SPLIT`,
  `QSA_TOP`, `REPLAY`). Outside this folder only the shell's `qwen4` entry names
  them; no other engine's files do.
- `HYPER_ARCH_QWEN4` appears in no source here.

## Other-arch files removed from this folder

This list lives here, and not in `README.md`, because it names three other
engines and the reason each file belonged to one of them. Removing them is what
makes this folder one engine.

| file | belonged to | reason |
| --- | --- | --- |
| `qwen35.cpp`, `qwen35.hpp` | Qwen3.6 | that engine's unit; `qwen4.cpp`/`qwen4.hpp` are this one's |
| `q35_scratch_arena.hpp`, `q35_scratch_arena_test.cpp` | Qwen3.6 | its scratch arena, not this model's |
| `flint.cpp`, `flint.hpp` | Flint | that engine's unit |
| `inkling2.cpp`, `inkling2.cu`, `inkling2.hpp`, `inkling2_kernels.hpp` | Inkling 2 | that engine's unit and kernels |
| `ink_kv_fmt_test.cu` | Inkling 2 | that engine's KV format test |

Their registry rows, vision rows and CLI wiring went with them: `engine.cpp`
holds one `Family` value (`kQwen4`) and one family row, `vision_registry.hpp`
holds only the `qwen4exp` row, and `runtime/cli/main.cpp` opens as a Qwen4 engine.

## Cross-engine note

`kernels/mmq/mmq_nvfp4_halves.cu` still carries one inherited name: the
`INKLING2_NVFP4_HALVES` environment variable was renamed to
`HYPER_NVFP4_HALVES` here. The note exists because the rename is the only trace
of the Inkling 2 engine in this folder's source, and a reader who greps for the
old name needs to know why it is gone. No code path, default or test is shared
with that engine.

## Known boundary exception (until P2)

The engine calls `hyper::core::SessionHasher`, `SessionIdentityBuilder`,
`session_error_name`, `conversation_memory_admit` and `available_host_bytes`, defined
in `src/hyper/host/conversation_file.cpp` and `src/hyper/host/conversation_memory.cpp`, which the
shell compiles. Conversation storage is a shell/server responsibility, so this call is
recorded as debt, not as engine ownership.

## Tests

Targets in `dev/CMakeLists.txt` build the test, bench and tool files from this
folder; the file list is in `FILES.md`, and the target list is in that file.
`cache/conversations.hpp` and `drafter/guesses.hpp` are not part of the container; only their
tests build them. The two attention tests that were recorded as failing at the audit date
(`qwen4_attend_mask_test`, `qwen4_attend_flash_test`, 0.03-0.06 over the 2e-2 room) were
re-run on 2026-12-10 and both pass with the tolerance untouched. The defect they recorded
was the value blend reading the key block scales, fixed in `2b80db474`; the note here
predated that fix.

Wave 2 removed the 14 unused copies of the root test sources that used to sit
here; the root copies, which the targets build, were never touched.

## Mechanisms learned from reference engines

Code names the mechanism, never its origin. The origins removed from code
comments and identifiers in 2026-12-10 are recorded here, one line a mechanism:

- `hyper_connections/qwen4_hc_plan72.*` (fused hyper-connection read, hc_fused form): learned from Basalt `RAW/ref/basalt-src/src/models/qwen4exp/kernels/hc_fused.cu`, built at shape by `hc_fused_a3b.cu`.
- `attention/qwen4_qsa_select_radix.*` (warp score plus register radix top-k select): learned from Basalt `RAW/ref/basalt-src/src/models/qwen4exp/kernels/qsa_select.cu` (`block_scores_kernel`, `block_topk_reg_kernel`, `choose_topk_digit`, `block_excl_scan`, `order_key`).
- `kernels/moe/moe_fused_iq.*` (grouped fused IQ gate/up/down pair): learned from Strata's grouped shape (one launch a group for gate+up+SwiGLU+Q8_1, one for down); its tensor-core staging was not copied.
- `kernels/moe/moe_persistent.*` (persistent one-launch MoE layer, k_fused ticket/spin/reset): learned from Strata `q4lite/q4_moe.cu` `k_fused` (lines 296-416; ticket 326-330, arrival 353-357, spin 364-372, activation 373-387, reset 406-415); the bundle measurement x1.137 (RTX 5090) / x1.045 (RTX 4090) is that bundle's, not this engine's.
- `kernels/prefill/prefill_mmq_down.*` (staged-tile prefill down projection): learned from Strata `engine/src/prefill/moe_fused_iq.cu` `native_kernel` staged instances (512-thread 128-row staging at line 213, measured on an RTX A4000; the %256 down rule at lines 136 and 1118).
- `hyper_connections/qwen4_hc_merge.*` (one-launch merge+inject): learned from Strata `q4lite/q4_glue.hpp:37-40` (`moe_merge_inject`).
- `attention/qwen4_attend_two.*` (two-cell decode attention, reduce12 scatter): learned from Strata `engine/src/kernels/cuda/qsa_decode_attn.cu` (`attn_chunk_pre75_body`, NC = 2); that kernel's reference measurement was 83 -> 55 us a layer at 4K (commit 9d2c4871de) on another card, PENDING here.
- `runtime/engine/experts/mapped_tier.*` (mapped CPU-tier result buffer, publish/poll/fence): learned from Basalt `src/models/qwen4exp/kernels/dec_moe_host.cuh:109-117` (publish rows to mapped memory, one fence, doorbell word) and `dec_moe.cuh:192-201` (poll with `__nanosleep(32)`, then one `__threadfence_system`).
- `ple/prefetch/ple_ahead.*` (PLE issue/collect split): learned from Strata `q4lite/q4_engine.cu:1604-1615` (issues rows at the top of forward) and `:1931-1934` (collects just before the PLE layer).
- `hyper_connections/qwen4_hc_gr.*` (fused GR read with the norm folded in): learned from the reference fused GR form (`fused_gr.cu` `gr_down_kernel` / `gr_up_kernel`); the v3 rs-on-partials form was not taken.
