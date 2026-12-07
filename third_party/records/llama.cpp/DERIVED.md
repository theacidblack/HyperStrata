# llama.cpp / ggml: files derived from it

Pinned llama.cpp commit: `3cf03257f219afbe7334045ff7c6a06ac68c627d`, licence MIT
(`third_party/licenses/llama.cpp-MIT.txt`). GDN MMA is adapted from
`7182ef71e6d5dd0c8ea76486fac134fcd25025d4`.

These are our files: each one is adapted, specialised and tested here. They are listed so
the upstream origin of every derived line is on record in one place. The third-party
source itself is never copied into this tree; the build imports the pinned checkout
(see `PINNED.md`).

A file whose header names llama.cpp or ggml must be listed here;
`tests/prod/third_party_provenance_test.py` enforces it.

## shared kernels and adapters

- `src/kernels/bf16_bits_test.cpp`
- `src/kernels/cpu/native_expert.cpp`
- `src/kernels/cuda/dequant_bf16.cu`
- `src/kernels/cuda/gdn_mma.cu`
- `src/kernels/cuda/gdn_mma.cuh`
- `src/kernels/cuda/gdn_mma_helpers.cuh`
- `src/kernels/cuda/iq_kernels.cu`
- `src/kernels/cuda/native_flash_attn.cu`
- `src/kernels/cuda/native_gdn.cu`
- `src/kernels/cuda/native_gdn_preprocess.cu`
- `src/kernels/cuda/native_gr_norm.cu`
- `src/kernels/cuda/native_gr_postops.cu`
- `src/kernels/cuda/native_mmvq.cu`
- `src/kernels/cuda/native_ple_postops.cu`
- `src/kernels/cuda/native_qsa.cu`
- `src/kernels/cuda/native_qsa_indexer.cu`
- `src/kernels/cuda/native_qsa_score.cu`
- `src/kernels/cuda/native_router.cu`
- `src/kernels/cuda/sampler.cu`
- `src/kernels/iq_parity.cpp`
- `src/kernels/router_top10_parity.cpp`

## prefill adapters

- `third_party/records/llama.cpp/glue/ggml_cuda_host.cu`

## qwen4

- `src/hyper/arch/qwen4/experts/cpu_experts.hpp`
- `src/hyper/arch/qwen4/hyper_connections/qwen4_hc.hpp`
- `src/hyper/arch/qwen4/kernels/iq_kernels.cu`
- `src/hyper/arch/qwen4/kernels/kernels.cu`
- `src/hyper/arch/flint/kernels/mmq.cu`
- `src/hyper/arch/qwen4/kernels/mmq.cu`
- `src/hyper/arch/qwen4/kernels/mmq.hpp`
- `src/hyper/arch/qwen4/kernels/mmq_nvfp4.cu`
- `src/hyper/arch/qwen4/kernels/mmq_tile.hpp`
- `src/hyper/arch/qwen4/kernels/native_mmvq.cu`
- `src/hyper/arch/qwen4/model/qwen4_math.hpp`
- `src/hyper/arch/qwen4/ple/qwen4_ple_block.hpp`
- `src/hyper/arch/qwen4/qwen4.hpp`
- `src/hyper/arch/qwen4/tests/kernels/fattn_test.cu`
- `src/hyper/arch/qwen4/tests/kernels/iq1s_parity_test.cu`
- `src/hyper/arch/qwen4/tests/kernels/mmq_tiles_test.cu`
- `src/hyper/arch/qwen4/tests/kernels/sink_attend_test.cu`
- `src/hyper/arch/qwen4/vision/vision.cpp`
- `src/hyper/arch/qwen4/vision/vision.hpp`
- `src/hyper/arch/qwen4/vision/vision_registry.hpp`

## qwen35

- `src/hyper/arch/qwen35/attention/fattn.cu`
- `src/hyper/arch/qwen35/attention/fattn.hpp`
- `src/hyper/arch/qwen35/attention/fattn_mma.cuh`
- `src/hyper/arch/qwen35/experts/cpu_experts.hpp`
- `src/hyper/arch/qwen35/kernels/iq_kernels.cu`
- `src/hyper/arch/qwen35/kernels/kernels.cu`
- `src/hyper/arch/qwen35/kernels/mmq.cu`
- `src/hyper/arch/qwen35/kernels/mmq.hpp`
- `src/hyper/arch/qwen35/kernels/mmq_gate.hpp`
- `src/hyper/arch/qwen35/kernels/mmq_nvfp4.cu`
- `src/hyper/arch/qwen35/kernels/native_mmvq.cu`
- `src/hyper/arch/qwen35/model/qwen35.cpp`
- `src/hyper/arch/qwen35/qwen35.hpp`
- `src/hyper/arch/qwen35/tests/attention/fattn_test.cu`
- `src/hyper/arch/qwen35/tests/attention/sink_attend_test.cu`
- `src/hyper/arch/qwen35/tests/kernels/mmq_gate_test.cpp`
- `src/hyper/arch/qwen35/tests/kernels/mmq_tiles_test.cu`
- `src/hyper/arch/qwen35/vision/vision.cpp`
- `src/hyper/arch/qwen35/vision/vision.hpp`
- `src/hyper/arch/qwen35/vision/vision_registry.hpp`

## inkling2

- `src/hyper/arch/inkling2/experts/cpu_experts.hpp`
- `src/hyper/arch/inkling2/inkling2.hpp`
- `src/hyper/arch/inkling2/kernels/iq_kernels.cu`
- `src/hyper/arch/inkling2/kernels/kernels.cu`
- `src/hyper/arch/inkling2/kernels/mmq.cu`
- `src/hyper/arch/inkling2/kernels/mmq.hpp`
- `src/hyper/arch/inkling2/kernels/mmq_nvfp4.cu`
- `src/hyper/arch/inkling2/kernels/native_mmvq.cu`
- `src/hyper/arch/inkling2/model/inkling2.cpp`
- `src/hyper/arch/inkling2/model/inkling2.cu`
- `src/hyper/arch/inkling2/tests/kernels/fattn_test.cu`
- `src/hyper/arch/inkling2/tests/kernels/iq1_s_parity_test.cu`
- `src/hyper/arch/inkling2/tests/kernels/mmq_tiles_test.cu`
- `src/hyper/arch/inkling2/tests/kernels/sink_attend_test.cu`
- `src/hyper/arch/inkling2/vision/vision.cpp`
- `src/hyper/arch/inkling2/vision/vision.hpp`
- `src/hyper/arch/inkling2/vision/vision_registry.hpp`

## flint

- `src/hyper/arch/flint/experts/cpu_experts.hpp`
- `src/hyper/arch/flint/kernels/iq_kernels.cu`
- `src/hyper/arch/flint/kernels/native_mmvq.cu`
- `src/hyper/arch/flint/tests/kernels/fattn_test.cu`
- `src/hyper/arch/flint/tests/kernels/iq1s_parity_test.cpp`
- `src/hyper/arch/flint/tests/kernels/mmq_tile_test.cpp`
- `src/hyper/arch/flint/tests/kernels/mmq_tiles_test.cu`
- `src/hyper/arch/flint/tests/kernels/sink_attend_test.cu`
- `src/hyper/arch/flint/vision/vision.cpp`
- `src/hyper/arch/flint/vision/vision.hpp`
- `src/hyper/arch/flint/vision/vision_registry.hpp`

## other

- `include/hyper/hyper/kernels.hpp`
- `include/hyper/kernels/cpu/native_expert.hpp`
- `include/hyper/kernels/cvec.hpp`
- `include/hyper/kernels/dequant_bf16.hpp`
- `include/hyper/kernels/dp4a.hpp`
- `include/hyper/kernels/fused_gdn.hpp`
- `include/hyper/kernels/iq_kernels.hpp`
- `include/hyper/kernels/mrope.hpp`
- `include/hyper/kernels/native_gr_norm.hpp`
- `include/hyper/kernels/native_gr_postops.hpp`
- `include/hyper/kernels/native_mmvq.hpp`
- `include/hyper/kernels/native_qsa.hpp`
- `include/hyper/kernels/pdl.hpp`
- `include/hyper/kernels/q8_1_finite.hpp`
- `include/hyper/kernels/rope_scaling.hpp`
- `include/hyper/kernels/sampler.hpp`
- `include/hyper/platform/hip_compat/hyper_hip.h`
- `include/hyper/prefill/gemm.hpp`
- `include/hyper/prefill/moe_fused_iq.hpp`
- `include/hyper/prefill/moe_mmq.hpp`
- `include/hyper/spec/draft_policy.hpp`
- `src/artifact/gguf_reader_test.cpp`
- `src/hyper/fattn.cu`
- `src/hyper/fattn.hpp`
- `src/hyper/fattn_mma.cuh`
- `src/hyper/fattn_test.cu`
- `src/hyper/kernels.cu`
- `src/hyper/mmq.cu`
- `src/hyper/mmq.hpp`
- `src/hyper/mmq_nvfp4.cu`
- `src/hyper/mmq_tiles_test.cu`
- `src/hyper/shell/prelude.hpp`
- `src/hyper/sink_attend_test.cu`
- `tests/arch/vision_registry_test.cpp`
- `tests/core/qwen4_hc_math_test.cpp`
- `tests/core/qwen4_mtp_test.cpp`
- `tools/vision/hyper_vision.cpp`

## engine copies of recorded headers (S2, 2026-12-07)

Each engine owns its own copy of the shared header closure. These copies keep the recorded
upstream origin of their shared header byte for byte; they are listed again so the record
names every path a derived line compiles from.

- `src/hyper/arch/qwen4/kernels/dp4a.hpp`
- `src/hyper/arch/qwen4/kernels/iq_kernels.hpp`
- `src/hyper/arch/qwen4/kernels/kernels.hpp`
- `src/hyper/arch/qwen4/kernels/native_mmvq.hpp`
- `src/hyper/arch/qwen4/kernels/pdl.hpp`
- `src/hyper/arch/qwen35/kernels/dp4a.hpp`
- `src/hyper/arch/qwen35/kernels/iq_kernels.hpp`
- `src/hyper/arch/qwen35/kernels/kernels.hpp`
- `src/hyper/arch/qwen35/kernels/native_mmvq.hpp`
- `src/hyper/arch/qwen35/kernels/pdl.hpp`
- `src/hyper/arch/inkling2/kernels/dp4a.hpp`
- `src/hyper/arch/inkling2/kernels/iq_kernels.hpp`
- `src/hyper/arch/inkling2/kernels/kernels.hpp`
- `src/hyper/arch/inkling2/kernels/native_mmvq.hpp`
- `src/hyper/arch/inkling2/kernels/pdl.hpp`
- `src/hyper/arch/flint/kernels/dp4a.hpp`
- `src/hyper/arch/flint/kernels/iq_kernels.hpp`
- `src/hyper/arch/flint/kernels/kernels.hpp`
- `src/hyper/arch/flint/kernels/native_mmvq.hpp`
- `src/hyper/arch/flint/kernels/pdl.hpp`
- `src/hyper/arch/qwen4/kernels/q8_1_finite.hpp`
- `src/hyper/arch/qwen4/shell/prelude.hpp`
- `src/hyper/arch/qwen4/spec/draft_policy.hpp`
- `src/hyper/arch/qwen35/kernels/q8_1_finite.hpp`
- `src/hyper/arch/qwen35/shell/prelude.hpp`
- `src/hyper/arch/qwen35/spec/draft_policy.hpp`
- `src/hyper/arch/inkling2/kernels/q8_1_finite.hpp`
- `src/hyper/arch/inkling2/shell/prelude.hpp`
- `src/hyper/arch/inkling2/spec/draft_policy.hpp`
- `src/hyper/arch/flint/kernels/q8_1_finite.hpp`
- `src/hyper/arch/flint/shell/prelude.hpp`
- `src/hyper/arch/flint/spec/draft_policy.hpp`

## gdn mma, one copy per engine (S3, 2026-12-07)

Each engine compiles its own copy of the GDN MMA kernel and helpers.

- `src/hyper/arch/qwen4/kernels/gdn_mma.cu`
- `src/hyper/arch/qwen4/kernels/gdn_mma.cuh`
- `src/hyper/arch/qwen4/kernels/gdn_mma_helpers.cuh`
- `src/hyper/arch/qwen35/kernels/gdn_mma.cu`
- `src/hyper/arch/qwen35/kernels/gdn_mma.cuh`
- `src/hyper/arch/qwen35/kernels/gdn_mma_helpers.cuh`
- `src/hyper/arch/inkling2/kernels/gdn_mma.cu`
- `src/hyper/arch/inkling2/kernels/gdn_mma.cuh`
- `src/hyper/arch/inkling2/kernels/gdn_mma_helpers.cuh`
- `src/hyper/arch/flint/kernels/gdn_mma.cu`
- `src/hyper/arch/flint/kernels/gdn_mma.cuh`
- `src/hyper/arch/flint/kernels/gdn_mma_helpers.cuh`
