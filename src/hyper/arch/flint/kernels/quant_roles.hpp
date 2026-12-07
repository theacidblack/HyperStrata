// src/hyper/arch/flint/kernels/quant_roles.hpp - one list per quant role, by ggml type id.
//
// Each macro is the single source of truth for one role: a type is in a list only when a kernel for
// that role exists in this engine build. The functions that dispatch or size a type consume the list
// instead of repeating it, so a type cannot be in one switch and missing from another.
//
// Roles:
//   HYPER_NATIVE_FMTS   native_mmvq_supported(): the types upload_as() keeps in their GGUF type.
//   HYPER_OWN_FMTS      native_mmvq.cu's own matvec kernels (slots_kind kind 1).
//   HYPER_IQ_FMTS       native_mmvq.cu's handoff to iq_mmvq (slots_kind kind 2).
//   HYPER_MMVQ_FMTS     iq_mmvq() and the slots launches (iq_mmvq_slots / iq_mmvq_ids).
//   HYPER_FMT_FMTS      the Fmt<> dot table: HYPER_MMVQ_FMTS plus Q6_K 14, which only the grouped
//                       kernels instantiate.
//   HYPER_GU_FMTS       native_expert_grouped() gate/up kernels.
//   HYPER_D_FMTS        native_expert_grouped() down kernels.
//   HYPER_DQ_ROWS       dq_dispatch() as (id, function); therefore is_iq() and the dequant entries.
//   HYPER_ROW_ONLY_FMTS iq_row_bytes() rows with no dequantizer (Q2_K, BF16, MXFP4).
//   HYPER_MMQ_FMTS      Mmq::fits() / tile_J() / mul() as (id, ggml name). NVFP4 is admitted through
//                       its own path in mmq.cu when HYPER_NVFP4 is on, so it is not in this list.
//
// HYPER_NATIVE_FMTS is exactly HYPER_OWN_FMTS plus HYPER_IQ_FMTS; the row test proves it, so the
// split and the union cannot drift.
#pragma once

// The native matvec set: the router's own kernels plus every type native_mmvq() forwards to iq_mmvq().
#define HYPER_NATIVE_FMTS(X)                                                                       \
    X(2) X(3) X(6) X(7) X(8) X(10) X(11) X(12) X(13) X(14) X(16) X(17) X(18) X(19) X(20) X(21)    \
    X(22) X(23) X(29) X(39) X(40) X(42)

// Q4_0 Q5_0 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K IQ4_NL IQ4_XS MXFP4 Q2_0: native_mmvq.cu multiplies
// these itself.
#define HYPER_OWN_FMTS(X) X(2) X(6) X(8) X(10) X(11) X(12) X(13) X(14) X(20) X(23) X(39) X(42)

// Q4_1 Q5_1 IQ2_XXS IQ2_XS IQ3_XXS IQ1_S IQ3_S IQ2_S IQ1_M NVFP4: native_mmvq.cu hands these to
// iq_mmvq(), which is why they need a HYPER_MMVQ_FMTS row too.
#define HYPER_IQ_FMTS(X) X(3) X(7) X(16) X(17) X(18) X(19) X(21) X(22) X(29) X(40)

// Every type iq_kernels.cu launches a dot kernel for (one Fmt<> instance each).
#define HYPER_MMVQ_FMTS(X)                                                                         \
    X(2) X(3) X(6) X(7) X(8) X(12) X(13) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29)    \
    X(40) X(42)

// The Fmt<> table: the iq_mmvq set plus Q6_K 14, whose Fmt<> only the grouped kernels instantiate.
#define HYPER_FMT_FMTS(X)                                                                          \
    X(2) X(3) X(6) X(7) X(8) X(12) X(13) X(14) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23)     \
    X(29) X(40) X(42)

// The grouped-expert gate/up set. Q6_K (14) is opt-in (-DHYPER_Q6K_EXPERTS=ON): one more kernel
// instance per CUDA architecture, so a default build leaves it out. IQ1_S (19) is here because
// Unsloth's UD-IQ1_M/IQ2_XXS/Q2_K_XL put it in the routed experts.
#ifdef HYPER_Q6K_EXPERTS
#define HYPER_GU_FMTS(X)                                                                           \
    X(2) X(3) X(6) X(8) X(12) X(13) X(14) X(16) X(17) X(18) X(19) X(21) X(22) X(23) X(29) X(40)    \
    X(42)
#else
#define HYPER_GU_FMTS(X)                                                                           \
    X(2) X(3) X(6) X(8) X(12) X(13) X(16) X(17) X(18) X(19) X(21) X(22) X(23) X(29) X(40) X(42)
#endif

// The grouped-expert down set. Q5_K / Q6_K downs: Qwen3.6-35B-A3B (FF 512, whole 256-blocks per
// row); Flash-Next's FF 640 never selects them. Q6_K (14) is opt-in, as above.
#ifdef HYPER_Q6K_EXPERTS
#define HYPER_D_FMTS(X) X(2) X(3) X(6) X(7) X(8) X(13) X(14) X(19) X(20) X(23) X(40) X(42)
#else
#define HYPER_D_FMTS(X) X(2) X(3) X(6) X(7) X(8) X(13) X(19) X(20) X(23) X(40) X(42)
#endif

// The dequantizers dq_dispatch() has: id and device function. is_iq() answers from this list.
// Q2_K (10) and MXFP4 (39) are absent on purpose: there is no dq_q2_K / dq_mxfp4 kernel, so a row
// would make the entry guards accept a type whose dispatch writes nothing. Both are multiplied by
// native_mmvq.cu's own kernels and both keep a row size (HYPER_ROW_ONLY_FMTS).
#define HYPER_DQ_ROWS(X)                                                                           \
    X(2, dq_q4_0) X(3, dq_q4_1) X(6, dq_q5_0) X(7, dq_q5_1) X(8, dq_q8_0) X(11, dq_q3_k)          \
    X(12, dq_q4_k) X(13, dq_q5_k) X(14, dq_q6_k) X(16, dq_iq2_xxs) X(17, dq_iq2_xs)                \
    X(18, dq_iq3_xxs) X(19, dq_iq1_s) X(20, dq_iq4_nl) X(21, dq_iq3_s) X(22, dq_iq2_s)             \
    X(23, dq_iq4_xs) X(29, dq_iq1_m) X(40, dq_nvfp4) X(42, dq_q2_0)

// iq_row_bytes rows with no dequantizer: Q2_K and MXFP4 have native matvec kernels only, BF16 (30)
// is a float type on the host gemv path.
#define HYPER_ROW_ONLY_FMTS(X) X(10) X(30) X(39)

// The MMQ prompt set: ggml type id and name, the same order CMakeLists.txt builds instances in.
#define HYPER_MMQ_FMTS(X)                                                                          \
    X(2, Q4_0) X(3, Q4_1) X(6, Q5_0) X(7, Q5_1) X(8, Q8_0) X(10, Q2_K) X(11, Q3_K) X(12, Q4_K)    \
    X(13, Q5_K) X(14, Q6_K) X(19, IQ1_S) X(16, IQ2_XXS) X(17, IQ2_XS) X(22, IQ2_S)                \
    X(18, IQ3_XXS) X(21, IQ3_S) X(20, IQ4_NL) X(23, IQ4_XS) X(39, MXFP4)
