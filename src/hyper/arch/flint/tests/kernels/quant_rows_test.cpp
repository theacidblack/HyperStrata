// src/hyper/arch/flint/tests/kernels/quant_rows_test.cpp
// The quant dispatch table of this container, walked by type. Host only: no model, no card, no CUDA call.
//
// Every list here comes from kernels/quant_roles.hpp, the same lists the kernels dispatch from, so this
// test is not a second table: it proves the entry points against their own role list.
//   - every native matvec type has a row size, a slots kind and a byte count;
//   - every type handed to iq_mmvq is in is_iq and has a row;
//   - every grouped gate/up and down type has an Fmt<> dot function (compile-time subset);
//   - every prompt MMQ type has a row, for the fall-through path;
//   - Q2_K (10) and MXFP4 (39) have a row but no dequantizer, and the reason is a static assertion;
//   - the types the loader converts or refuses stay out of every surface.
//
// Exit 0 prints "quant_rows_test: PASS"; any failed check names the type and exits 1.
#include "kernels/iq_kernels.hpp"
#include "kernels/native_mmvq.hpp"
#include "kernels/quant_roles.hpp"

#include <cstddef>
#include <cstdio>

namespace {

int g_fails = 0;

void need(bool ok, const char* what, int type) {
    if (!ok) {
        std::fprintf(stderr, "quant_rows_test: %s (ggml type %d)\n", what, type);
        ++g_fails;
    }
}

// The role lists, expanded once from kernels/quant_roles.hpp.
constexpr int kNativeOwn[] = {
#define HYPER_ID(T) T,
    HYPER_OWN_FMTS(HYPER_ID)
#undef HYPER_ID
};
constexpr int kIqHandoff[] = {
#define HYPER_ID(T) T,
    HYPER_IQ_FMTS(HYPER_ID)
#undef HYPER_ID
};
constexpr int kNativeAll[] = {
#define HYPER_ID(T) T,
    HYPER_NATIVE_FMTS(HYPER_ID)
#undef HYPER_ID
};
constexpr int kMmvq[] = {
#define HYPER_ID(T) T,
    HYPER_MMVQ_FMTS(HYPER_ID)
#undef HYPER_ID
};
constexpr int kDot[] = {
#define HYPER_ID(T) T,
    HYPER_FMT_FMTS(HYPER_ID)
#undef HYPER_ID
};
constexpr int kGu[] = {
#define HYPER_ID(T) T,
    HYPER_GU_FMTS(HYPER_ID)
#undef HYPER_ID
};
constexpr int kDown[] = {
#define HYPER_ID(T) T,
    HYPER_D_FMTS(HYPER_ID)
#undef HYPER_ID
};
constexpr int kDq[] = {
#define HYPER_ROW(T, FN) T,
    HYPER_DQ_ROWS(HYPER_ROW)
#undef HYPER_ROW
};
constexpr int kRowOnly[] = {
#define HYPER_ID(T) T,
    HYPER_ROW_ONLY_FMTS(HYPER_ID)
#undef HYPER_ID
};
constexpr int kMmq[] = {
#define HYPER_ROW(ID, NAME) ID,
    HYPER_MMQ_FMTS(HYPER_ROW)
#undef HYPER_ROW
};
// Quant types with no GPU surface: the loader converts them to BF16 or refuses them. They must stay routed away.
constexpr int kRoutedAway[] = {15, 34, 35, 41};

template <std::size_t N>
constexpr bool in_set(const int (&a)[N], int t) {
    for (std::size_t i = 0; i < N; ++i)
        if (a[i] == t) return true;
    return false;
}

// a is a subset of b: every entry of a is an entry of b.
template <std::size_t A, std::size_t B>
constexpr bool subset(const int (&a)[A], const int (&b)[B]) {
    for (std::size_t i = 0; i < A; ++i)
        if (!in_set(b, a[i])) return false;
    return true;
}

// c is exactly a plus b, with no duplicate and no missing entry.
template <std::size_t A, std::size_t B, std::size_t C>
constexpr bool union_equals(const int (&a)[A], const int (&b)[B], const int (&c)[C]) {
    for (std::size_t i = 0; i < A; ++i)
        if (!in_set(c, a[i])) return false;
    for (std::size_t i = 0; i < B; ++i)
        if (!in_set(c, b[i])) return false;
    for (std::size_t i = 0; i < C; ++i)
        if (!in_set(a, c[i]) && !in_set(b, c[i])) return false;
    return true;
}

// The split and the union cannot drift: a native type has a kernel on one side of native_mmvq.cu.
static_assert(union_equals(kNativeOwn, kIqHandoff, kNativeAll),
              "HYPER_NATIVE_FMTS is not exactly HYPER_OWN_FMTS plus HYPER_IQ_FMTS");
// native_mmvq() hands its iq types to iq_mmvq(), so each needs a dot kernel there.
static_assert(subset(kIqHandoff, kMmvq), "an iq handoff type has no iq_mmvq kernel");
// A grouped kernel instantiates Fmt<T>; a type without a dot function cannot be in the list.
static_assert(subset(kMmvq, kDot), "an iq_mmvq type has no Fmt<> dot kernel in iq_kernels.cu");
static_assert(subset(kGu, kDot), "a grouped gate/up type has no Fmt<> dot kernel in iq_kernels.cu");
static_assert(subset(kDown, kDot), "a grouped down type has no Fmt<> dot kernel in iq_kernels.cu");
// The loader keeps a type native only when a matvec kernel exists, so every dispatch list is native.
static_assert(subset(kDq, kNativeAll), "a dequant type is not in the native matvec set");
static_assert(subset(kMmq, kNativeAll), "a prompt MMQ type is not in the native matvec set");

// Q2_K (10) and MXFP4 (39): no dequantizer, only a row size and a native kernel. iq_kernels.cu has no dq_q2_K /
// dq_mxfp4, so dq_dispatch() has no row for either and is_iq() must not claim them. Add the kernel and the
// HYPER_DQ_ROWS row together, then delete this assertion.
static_assert(!in_set(kDq, 10) && !in_set(kDq, 39),
              "Q2_K (10) and MXFP4 (39) must have a dequantizer (dq_q2_K / dq_mxfp4) before they join dq_dispatch");
static_assert(in_set(kRowOnly, 10) && in_set(kRowOnly, 39),
              "iq_row_bytes must still carry a row for a native type with no dequantizer");

}  // namespace

int main() {
    // The router's accepted set: every type with a native kernel on either side of native_mmvq.cu.
    for (int t : kNativeAll) {
        need(hyper::kernels::native_mmvq_supported(t), "native_mmvq_supported dropped a type with a native kernel", t);
        need(hyper::kernels::iq_row_bytes(t, 256) > 0, "iq_row_bytes returned 0 for a native type", t);
        need(hyper::kernels::native_mmvq_ids_supported(t), "slots_kind has no row for a native type", t);
        need(hyper::kernels::native_mmvq_weight_bytes(t, 256, 1) > 0, "native_mmvq_weight_bytes returned 0", t);
    }
    for (int t : kIqHandoff) {
        need(hyper::kernels::iq_supported(t), "a type handed to iq_mmvq has no is_iq row", t);
    }
    for (int t : kMmvq) {
        need(hyper::kernels::iq_row_bytes(t, 256) > 0, "iq_row_bytes returned 0 for an iq_mmvq kernel type", t);
    }

    for (int t : kDq) {
        need(hyper::kernels::iq_supported(t), "is_iq dropped a type with a dq row", t);
        need(hyper::kernels::iq_row_bytes(t, 256) > 0, "iq_row_bytes returned 0 for a dequant type", t);
    }

    for (int t : kMmq) {
        need(hyper::kernels::iq_row_bytes(t, 256) > 0, "iq_row_bytes returned 0 for a prompt MMQ type", t);
    }

    for (int t : kRowOnly) {
        need(hyper::kernels::iq_row_bytes(t, 256) > 0, "iq_row_bytes returned 0 for a row-only type", t);
    }
    // 10 and 39 are native matvec types with a row and no dequantizer; 30 is BF16, a float type on the host path.
    need(hyper::kernels::native_mmvq_supported(10), "Q2_K is not native", 10);
    need(hyper::kernels::native_mmvq_supported(39), "MXFP4 is not native", 39);
    need(!hyper::kernels::iq_supported(10), "Q2_K is claimed by is_iq but has no dequantizer", 10);
    need(!hyper::kernels::iq_supported(39), "MXFP4 is claimed by is_iq but has no dequantizer", 39);
    need(!hyper::kernels::native_mmvq_supported(30), "BF16 is claimed as a native quant", 30);

    for (int t : kRoutedAway) {
        need(!hyper::kernels::native_mmvq_supported(t), "a routed-away type is claimed as native", t);
        need(!hyper::kernels::iq_supported(t), "a routed-away type is claimed by is_iq", t);
    }

    // Q2_K (10) and MXFP4 (39): 256/256*84 and 256/32*17 bytes. These were the two router types that returned 0.
    need(hyper::kernels::iq_row_bytes(10, 256) == 84, "Q2_K row size is not 84 bytes per 256", 10);
    need(hyper::kernels::iq_row_bytes(39, 256) == 136, "MXFP4 row size is not 136 bytes per 256", 39);

    // Q4_1 (3): 32 values, 20 bytes. Native, so it is neither requantized to BF16 nor missing a slots row.
    need(hyper::kernels::iq_row_bytes(3, 256) == 160, "Q4_1 row size is not 160 bytes per 256", 3);
    need(hyper::kernels::native_mmvq_supported(3), "Q4_1 is not native", 3);

    // Q6_K (14): iq_row_bytes, is_iq and dq_dispatch must agree in both build modes (flag on and off).
    need(hyper::kernels::iq_row_bytes(14, 256) > 0, "Q6_K row size is missing", 14);
    need(hyper::kernels::iq_supported(14), "Q6_K is missing from is_iq", 14);

    // IQ1_S (19): 256 values in 50 bytes (ggml_half d + QK_K/8 qs + QK_K/32 uint16 qh; ggml-common.h's
    // static_assert).  Native since W9; Unsloth's UD-IQ1_M/IQ2_XXS/Q2_K_XL carry it in the routed experts.
    need(hyper::kernels::iq_row_bytes(19, 256) == 50, "IQ1_S row size is not 50 bytes per 256", 19);
    need(hyper::kernels::iq_row_bytes(19, 2048) == 400, "IQ1_S row size is not 400 bytes per 2048", 19);
    need(hyper::kernels::native_mmvq_weight_bytes(19, 256, 1) == 50, "IQ1_S weight bytes disagree", 19);
    need(hyper::kernels::iq_supported(19), "IQ1_S is missing from is_iq", 19);
    need(!hyper::kernels::embed_type_supported(0), "F32 is an embedding type", 0);
    need(hyper::kernels::embed_type_supported(19), "IQ1_S is not an embedding type", 19);

    // F32, F16 and BF16 are not native and take gemv/gemm or ggml's host read; BF16 alone has a row here.
    need(!hyper::kernels::native_mmvq_supported(0) && !hyper::kernels::native_mmvq_supported(1) &&
             !hyper::kernels::native_mmvq_supported(30),
         "a float type was claimed as native", 0);
    need(hyper::kernels::iq_row_bytes(30, 256) == 512, "BF16 row size is not 2 bytes per value", 30);
    need(hyper::kernels::embed_type_supported(30), "BF16 is not an embedding type", 30);

    if (g_fails != 0) {
        std::fprintf(stderr, "quant_rows_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("quant_rows_test: PASS\n");
    return 0;
}
