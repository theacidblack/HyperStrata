// src/hyper/arch/qwen35/kernels/quant_roles.hpp - one list per quant role.
//
// Each macro is the single source of truth for one role: a type is in a list only when a kernel
// for that role exists in this engine build.  The functions that dispatch or size a type consume
// the list instead of repeating it, so a type cannot be in one switch and missing from another.
//
// Roles:
//   HYPER_NATIVE_FMTS  native_mmvq_supported(): the types upload_as() keeps in their GGUF type.
//                      These are the only types that reach the quant dispatch at all; the loader
//                      requants every other dense matrix to BF16/F32 (runtime/engine.cpp).
//   HYPER_MMVQ_FMTS    iq_mmvq() and the slots launches (iq_mmvq_slots / iq_mmvq_ids).
//   HYPER_GU_FMTS      native_expert_grouped() gate/up kernels.
//   HYPER_D_FMTS       native_expert_grouped() down kernels.
//   HYPER_DQ_FMTS      dq_dispatch(), therefore is_iq() and the dequant entry points.
//   HYPER_MMQ_FMTS     Mmq::fits() and Mmq::mul() (name plus id).  NVFP4 is admitted through its
//                      own path in mmq.cu when HYPER_NVFP4 is on, so it is not in this list.
//
// A type in a grouped list (GU / D) must also be in HYPER_DQ_FMTS: native_expert_supported()
// asks is_iq() for both types.  tests/engines/qwen35/kernels/quant_rows_test.cpp pins that and the row sizes.
#pragma once

// The native matvec set.  It is the router's own kernels (2, 6, 8, 10, 11, 12, 13, 14, 20, 23,
// 39, 42) plus every type native_mmvq() forwards to iq_mmvq() (HYPER_MMVQ_FMTS).  Q2_K (10) and
// MXFP4 (39) have an mmvq kernel here but no dequantizer, so they are native yet not is_iq().
#define HYPER_NATIVE_FMTS(X)                                                                       \
    X(2) X(3) X(6) X(7) X(8) X(10) X(11) X(12) X(13) X(14) X(16) X(17) X(18) X(19) X(20) X(21)    \
    X(22) X(23) X(29) X(39) X(40) X(42)

// The types iq_mmvq() has a Fmt<> row for.
#define HYPER_MMVQ_FMTS(X)                                                                         \
    X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(29) X(19) X(42) X(12) X(13) X(7) X(6) X(2) X(3)   \
    X(8) X(40)

// The grouped-expert gate/up set.  Q6_K (14) is opt-in (-DHYPER_Q6K_EXPERTS=ON): one more kernel
// instance per CUDA architecture, so a default build leaves it out.
// IQ1_S (19) shares Fmt<19> with iq_mmvq and takes the generic native_gu_kernel: qk 256, ipb 8,
// step 1, the same block layout the row_dot path reads for IQ1_M (29).
#ifdef HYPER_Q6K_EXPERTS
#define HYPER_GU_FMTS(X)                                                                           \
    X(16) X(17) X(18) X(21) X(22) X(23) X(29) X(19) X(42) X(12) X(13) X(14) X(6) X(2) X(3) X(8)  \
    X(40)
#else
#define HYPER_GU_FMTS(X)                                                                           \
    X(16) X(17) X(18) X(21) X(22) X(23) X(29) X(19) X(42) X(12) X(13) X(6) X(2) X(3) X(8) X(40)
#endif

// Q5_K / Q6_K downs: Qwen3.6-35B-A3B (FF 512, whole 256-blocks per row); Flash-Next's FF 640
// never selects them.
#ifdef HYPER_Q6K_EXPERTS
#define HYPER_D_FMTS(X)                                                                            \
    X(20) X(23) X(42) X(7) X(6) X(2) X(3) X(8) X(13) X(19) X(14) X(40)
#else
#define HYPER_D_FMTS(X)                                                                            \
    X(20) X(23) X(42) X(7) X(6) X(2) X(3) X(8) X(13) X(19) X(40)
#endif

// The types dq_dispatch() dequantizes.  Q2_K (10) and MXFP4 (39) are absent on purpose: there is
// no dq_q2_k / dq_mxfp4 kernel, so adding them would make the entry guards accept a type whose
// dispatch falls to `default: break` and writes nothing.
#define HYPER_DQ_FMTS(X)                                                                           \
    X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(29) X(19) X(42) X(11) X(12) X(13) X(14) X(7)      \
    X(6) X(2) X(3) X(8) X(40)

// The MMQ prompt set, as (id, ggml name).  The ids are what quant_rows_test.cpp walks; the names
// are what mmq.cu's switch needs.  CMakeLists.txt builds one template instance per name in the
// same order (mmq-instance-<name>.cu).
#define HYPER_MMQ_FMTS(X)                                                                          \
    X(2, Q4_0) X(3, Q4_1) X(6, Q5_0) X(7, Q5_1) X(8, Q8_0) X(10, Q2_K) X(11, Q3_K) X(12, Q4_K)    \
    X(13, Q5_K) X(14, Q6_K) X(19, IQ1_S) X(16, IQ2_XXS) X(17, IQ2_XS) X(22, IQ2_S)                \
    X(18, IQ3_XXS) X(21, IQ3_S) X(20, IQ4_NL) X(23, IQ4_XS) X(39, MXFP4)
