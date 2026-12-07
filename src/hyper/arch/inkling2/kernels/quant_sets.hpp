// src/hyper/arch/inkling2/kernels/quant_sets.hpp - the quant sets of this engine, one list per role.
//
// A GGML type's fate is decided by several tables: the load gate (native_mmvq_supported), the launch
// switch, slots_kind, the row arithmetic (iq_row_bytes), the routed-expert lists (gate/up, down), the
// templated iq matvec set (iq_mmvq), is_iq (the dequantizer gate, which dq_dispatch follows) and Mmq's
// tile list.  Each table used to keep its own copy of the same ids, so a type present in one and
// missing from another was a silent wrong read or an abort.  The sets live here once; every table
// expands these macros, and the relationships between roles are pinned by static_assert below plus
// hyper_ink_quant_rows_test at run time.
//
// Roles:
//   native matvec  a dense matvec kernel exists: native_mmvq(), the slots launch, the row bytes
//   iq mmvq        the templated iq_kernels.cu matvec instance (iq_mmvq, iq_mmvq_slots/ids)
//   grouped gu     the routed-expert gate/up kernel
//   grouped down   the routed-expert down kernel
//   dequant        dq_dispatch has a dequantizer (is_iq / iq_supported)
//   mmq            Mmq::mul has a tile
//
// Every type kept here has a kernel today.  Nothing is listed ahead of one: a type with no kernel is a
// loader conversion or a CPU-lane type, not a dispatch row.
#pragma once

// ---------------------------------------------------------------- native matvec (22)
// id, the launcher native_mmvq() calls, the slots kind (1: a kernel in native_mmvq.cu, 2: iq_kernels.cu),
// the GGML block struct and its values per block.  The block columns feed iq_row_bytes and the shape
// checks, so the row arithmetic and the launch cannot disagree about a block size.
#define HYPER_NATIVE_MMVQ_FMTS(X)          \
    X(2, native_q4_0_mmvq, 1, block_q4_0, 32)     \
    X(3, mmvq_iq<3>, 2, block_q4_1, 32)           \
    X(6, native_q5_0_mmvq, 1, block_q5_0, 32)     \
    X(7, mmvq_iq<7>, 2, block_q5_1, 32)           \
    X(8, native_q8_0_mmvq, 1, block_q8_0, 32)     \
    X(10, native_q2_k_mmvq, 1, block_q2_K, 256)   \
    X(11, native_q3_k_mmvq, 1, block_q3_K, 256)   \
    X(12, native_q4_k_mmvq, 1, block_q4_K, 256)   \
    X(13, native_q5_k_mmvq, 1, block_q5_K, 256)   \
    X(14, native_q6_k_mmvq, 1, block_q6_K, 256)   \
    X(16, mmvq_iq<16>, 2, block_iq2_xxs, 256)     \
    X(17, mmvq_iq<17>, 2, block_iq2_xs, 256)      \
    X(18, mmvq_iq<18>, 2, block_iq3_xxs, 256)     \
    X(19, mmvq_iq<19>, 2, block_iq1_s, 256)       \
    X(20, native_iq4_nl_mmvq, 1, block_iq4_nl, 32) \
    X(21, mmvq_iq<21>, 2, block_iq3_s, 256)       \
    X(22, mmvq_iq<22>, 2, block_iq2_s, 256)       \
    X(23, native_iq4_xs_mmvq, 1, block_iq4_xs, 256) \
    X(29, mmvq_iq<29>, 2, block_iq1_m, 256)       \
    X(39, native_mxfp4_mmvq, 1, block_mxfp4, 32)  \
    X(40, mmvq_iq<40>, 2, block_nvfp4, 64)        \
    X(42, native_q2_0_mmvq, 1, block_q2_0, 64)

// ---------------------------------------------------------------- iq matvec (18)
// The types the templated iq_kernels.cu matvec instance exists for.  A subset of the native set: the
// types native owns (10 Q2_K, 11 Q3_K, 14 Q6_K, 39 MXFP4) are not here.
#define HYPER_MMVQ_FMTS(X)                                                                     \
    X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(12) X(13) X(7) X(6) X(2) X(3) X(8) X(40)

// ---------------------------------------------------------------- grouped experts
// Q6_K (14) is one more kernel instance per launch, loaded at start: opt-in builds only.
#ifdef HYPER_Q6K_EXPERTS
#define HYPER_GU_FMTS(X) X(16) X(17) X(18) X(19) X(21) X(22) X(23) X(29) X(42) X(12) X(13) X(14) X(6) X(2) X(3) X(8) X(40)
#else
#define HYPER_GU_FMTS(X) X(16) X(17) X(18) X(19) X(21) X(22) X(23) X(29) X(42) X(12) X(13) X(6) X(2) X(3) X(8) X(40)
#endif
// Q5_K / Q6_K downs: a row that is a whole number of 256-value blocks; a row that is half a block never selects them
#ifdef HYPER_Q6K_EXPERTS
#define HYPER_D_FMTS(X) X(20) X(23) X(42) X(7) X(6) X(2) X(3) X(8) X(13) X(14) X(40)
#else
#define HYPER_D_FMTS(X) X(20) X(23) X(42) X(7) X(6) X(2) X(3) X(8) X(13) X(40)
#endif

// ---------------------------------------------------------------- dequantizer (20)
// id, the dq_dispatch case.  BF16 (30) is not here: it is a dense embedding type with its own gate
// (embed_type_supported), and dq_dispatch carries it as an explicit case.
#define HYPER_DEQUANT_FMTS(X)                     \
    X(16, dq_iq2_xxs) X(17, dq_iq2_xs)            \
    X(18, dq_iq3_xxs) X(19, dq_iq1_s)             \
    X(20, dq_iq4_nl) X(21, dq_iq3_s)              \
    X(22, dq_iq2_s) X(29, dq_iq1_m)               \
    X(23, dq_iq4_xs) X(11, dq_q3_k)               \
    X(42, dq_q2_0) X(12, dq_q4_k)                 \
    X(13, dq_q5_k) X(14, dq_q6_k)                 \
    X(7, dq_q5_1) X(6, dq_q5_0)                   \
    X(2, dq_q4_0) X(3, dq_q4_1)                   \
    X(40, dq_nvfp4) X(8, dq_q8_0)

// ---------------------------------------------------------------- MMQ (19, plus NVFP4's own arm)
// id, the ggml name.  NVFP4 (40) is not here: Mmq::mul carries it as its own case, because its tile
// depends on the card and the build flag.  Every id here must also be in the native set: Mmq::mul's
// non-tile fallback calls native_mmvq, and a type it does not take would throw there.
#define HYPER_MMQ_TYPES(X)                                                                        \
    X(2, Q4_0) X(3, Q4_1) X(6, Q5_0) X(7, Q5_1) X(8, Q8_0) X(10, Q2_K) X(11, Q3_K) X(12, Q4_K)    \
    X(13, Q5_K) X(14, Q6_K) X(16, IQ2_XXS) X(17, IQ2_XS) X(18, IQ3_XXS) X(19, IQ1_S) X(20, IQ4_NL) \
    X(21, IQ3_S) X(22, IQ2_S) X(23, IQ4_XS) X(39, MXFP4)

namespace hyper::kernels {

// ---------------------------------------------------------------- the sets, as the tests read them
struct NativeMmvqType {
    int id;
    int block_elems;
    int slot_kind;
};

inline constexpr NativeMmvqType kNativeMmvq[] = {
#define HYPER_SET_ROW(T, F, K, B, E) {T, E, K},
    HYPER_NATIVE_MMVQ_FMTS(HYPER_SET_ROW)
#undef HYPER_SET_ROW
};

inline constexpr int kNativeMmvqIds[] = {
#define HYPER_SET_ID(T, F, K, B, E) T,
    HYPER_NATIVE_MMVQ_FMTS(HYPER_SET_ID)
#undef HYPER_SET_ID
};

inline constexpr int kIqMmvq[] = {
#define HYPER_SET_1(T) T,
    HYPER_MMVQ_FMTS(HYPER_SET_1)
#undef HYPER_SET_1
};

inline constexpr int kGroupedGu[] = {
#define HYPER_SET_1(T) T,
    HYPER_GU_FMTS(HYPER_SET_1)
#undef HYPER_SET_1
};

inline constexpr int kGroupedDown[] = {
#define HYPER_SET_1(T) T,
    HYPER_D_FMTS(HYPER_SET_1)
#undef HYPER_SET_1
};

inline constexpr int kDequant[] = {
#define HYPER_SET_DQ(T, F) T,
    HYPER_DEQUANT_FMTS(HYPER_SET_DQ)
#undef HYPER_SET_DQ
};

inline constexpr int kMmq[] = {
#define HYPER_SET_MMQ(T, N) T,
    HYPER_MMQ_TYPES(HYPER_SET_MMQ)
#undef HYPER_SET_MMQ
};

// ---------------------------------------------------------------- lookups
constexpr const NativeMmvqType* native_mmvq_row(int t) noexcept {
    for (const NativeMmvqType& r : kNativeMmvq)
        if (r.id == t) return &r;
    return nullptr;
}

constexpr int native_mmvq_block_elems(int t) noexcept {
    const NativeMmvqType* r = native_mmvq_row(t);
    return r ? r->block_elems : 0;
}

constexpr int native_mmvq_slot_kind(int t) noexcept {
    const NativeMmvqType* r = native_mmvq_row(t);
    return r ? r->slot_kind : 0;
}

template<int N>
constexpr bool in_set(const int (&set)[N], int t) noexcept {
    for (int i = 0; i < N; ++i)
        if (set[i] == t) return true;
    return false;
}

template<int N, int M>
constexpr bool is_subset(const int (&a)[N], const int (&b)[M]) noexcept {
    for (int i = 0; i < N; ++i)
        if (!in_set(b, a[i])) return false;
    return true;
}

// ---------------------------------------------------------------- role relationships
// A type in one role and missing from the role its kernel falls back to is a crash on a real file.
static_assert(is_subset(kIqMmvq, kNativeMmvqIds),
              "an iq matvec type has no native matvec row");
static_assert(is_subset(kGroupedGu, kNativeMmvqIds),
              "a grouped gate/up type has no native matvec row");
static_assert(is_subset(kGroupedDown, kNativeMmvqIds),
              "a grouped down type has no native matvec row");
static_assert(is_subset(kDequant, kNativeMmvqIds),
              "a dequantizer type has no native matvec row");
static_assert(is_subset(kMmq, kNativeMmvqIds),
              "an Mmq tile type has no native matvec fallback");

}  // namespace hyper::kernels
