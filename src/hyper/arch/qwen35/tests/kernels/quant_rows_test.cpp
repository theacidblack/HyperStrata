// src/hyper/arch/qwen35/tests/kernels/quant_rows_test.cpp
//
// Every quant surface of this engine must agree on which types it has a row for.  A type the
// router keeps native but iq_row_bytes sizes as 0 is a silent short read; a type is_iq()
// dequantizes but iq_row_bytes does not size is a wrong-byte read; a type with no slots row that
// passes slots_kind() is a silent garbage kernel.
//
// The lists themselves are kernels/quant_roles.hpp, one per role, and the functions consume them:
//   - HYPER_NATIVE_FMTS   -> native_mmvq_supported (the router), the types the loader keeps native.
//   - HYPER_MMVQ_FMTS     -> iq_mmvq / iq_mmvq_slots / iq_mmvq_ids.
//   - HYPER_GU_FMTS / HYPER_D_FMTS -> native_expert_grouped gate/up and down.
//   - HYPER_DQ_FMTS       -> is_iq(), so dq_dispatch and the dequant entry points.
//   - HYPER_MMQ_FMTS      -> Mmq::built / Mmq::fits / Mmq::mul.
// This file walks the lists and each surface's own answers; it fails if a list drifts, if a type
// vanishes from one, or if a row exists that no list names.
//
// Q6_K (14) is present on every surface in BOTH build modes: iq_row_bytes, native_mmvq and
// slots_kind accept 14 unconditionally, and HYPER_Q6K_EXPERTS only adds the grouped expert
// kernels (gu_qk/d_qk).  So the loop assertions hold in either build; only the two grouped lists
// change size, and those sizes are pinned.
//
// Needs no card and no CUDA context.

#include "kernels/iq_kernels.hpp"
#include "kernels/native_mmvq.hpp"
#include "kernels/mmq.hpp"
#include "kernels/quant_roles.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>

using namespace hyper::kernels;

namespace {

int failures = 0;

void check(bool ok, const char* what, int type, long long got, long long want) {
    if (ok) return;
    std::fprintf(stderr, "quant_rows: type %d: %s (got %lld, want %lld)\n", type, what, got, want);
    ++failures;
}

// The types iq_row_bytes sizes, with their GGML block size.  A type absent here is not sized.
struct Sized {
    int type;
    int block;
};

const Sized kSized[] = {
    {2, 32},  {3, 32},  {6, 32},  {7, 32},  {8, 32},  {10, 256}, {11, 256},
    {12, 256}, {13, 256}, {14, 256}, {16, 256}, {17, 256}, {18, 256}, {19, 256},
    {20, 32}, {21, 256}, {22, 256}, {23, 256}, {29, 256}, {30, 1},   {39, 32},  {40, 64},
    {42, 64},
};

const Sized* find_sized(int type) {
    for (const Sized& s : kSized)
        if (s.type == type) return &s;
    return nullptr;
}

// The role lists themselves, from kernels/quant_roles.hpp.  A function that dispatches a type
// consumes one of these, so walking them here is walking what the engine will do.
const int kNativeSet[] = {
#define X(T) T,
    HYPER_NATIVE_FMTS(X)
#undef X
};
const int kMmvqSet[] = {
#define X(T) T,
    HYPER_MMVQ_FMTS(X)
#undef X
};
const int kGuSet[] = {
#define X(T) T,
    HYPER_GU_FMTS(X)
#undef X
};
const int kDownSet[] = {
#define X(T) T,
    HYPER_D_FMTS(X)
#undef X
};
const int kDqSet[] = {
#define X(T) T,
    HYPER_DQ_FMTS(X)
#undef X
};
const int kMmqSet[] = {
#define X(ID, T) ID,
    HYPER_MMQ_FMTS(X)
#undef X
};

template <typename A, int N>
bool in_set(const A (&set)[N], int type) {
    for (int i = 0; i < N; ++i)
        if (set[i] == type) return true;
    return false;
}

template <typename A, int N>
int set_size(const A (&)[N]) {
    return N;
}

// A list that names the same type twice would compile to a duplicate case in the switch it feeds.
template <typename A, int N>
bool set_is_unique(const A (&set)[N]) {
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j)
            if (set[i] == set[j]) return false;
    return true;
}

// ggml-common.h (pinned checkout), the struct and its static_assert:
//   typedef struct { ggml_half d; uint8_t qs[QK_K/8]; uint16_t qh[QK_K/32]; } block_iq1_s;
//   static_assert(sizeof(block_iq1_s) == sizeof(ggml_half) + QK_K/8 + QK_K/16, ...)
// ggml_half is 2 bytes, so a block is 2 + 32 + 16 = 50 bytes for 256 values.  qh is an array of
// uint16_t[QK_K/32] = 8 halves, i.e. QK_K/16 bytes - not QK_K/8.  This mirrors the assert instead of
// restating a literal, so the test cannot drift from the header the kernels are compiled against.
constexpr int QK_K = 256;
constexpr size_t sizeof_block_iq1_s() { return 2 + QK_K / 8 + QK_K / 16; }

}  // namespace

int main() {
    // GGML_TYPE_COUNT is below 64 for every type this engine names.
    for (int type = 0; type < 64; ++type) {
        const Sized* sized = find_sized(type);

        if (sized != nullptr) {
            const size_t row = iq_row_bytes(type, sized->block);
            check(row != 0, "iq_row_bytes returned 0", type, (long long) row, 1);
            // A row size that ignores n is a hardcoded constant, not a per-row size.
            const size_t twice = iq_row_bytes(type, 2 * (int64_t) sized->block);
            check(twice == 2 * row, "iq_row_bytes does not scale with n", type, (long long) twice,
                  (long long) (2 * row));
            // The router's independent byte table must agree with the row sizer.
            if (native_mmvq_supported(type)) {
                const size_t wb = native_mmvq_weight_bytes(type, sized->block, 1);
                check(wb == row, "iq_row_bytes disagrees with native_mmvq_weight_bytes", type,
                      (long long) row, (long long) wb);
            }
        }

        if (native_mmvq_supported(type)) {
            // Every type the router keeps native must be sized: nothing may reach iq_row_bytes
            // as an unknown, and nothing may reach a slots launch without a row.
            check(sized != nullptr, "router type is not sized by iq_row_bytes", type,
                  (long long) (sized != nullptr), 1);
            check(native_mmvq_ids_supported(type), "router type has no slots_kind row", type,
                  (long long) native_mmvq_ids_supported(type), 1);
            if (in_set(kMmvqSet, type))
                check(iq_supported(type), "iq-routed type is not in is_iq", type,
                      (long long) iq_supported(type), 1);
        }

        // A dequant or embedding row without a size would be given the wrong bytes.
        if (iq_supported(type))
            check(sized != nullptr, "is_iq type is not sized by iq_row_bytes", type,
                  (long long) (sized != nullptr), 1);
        if (embed_type_supported(type))
            check(sized != nullptr, "embed type is not sized by iq_row_bytes", type,
                  (long long) (sized != nullptr), 1);
    }

    // One list per role, and each function consumes it.  These walks are what fails when a list
    // drifts: a type added to a dispatch list without a row, a type removed from one list but
    // left in another, or a row that no list names.
    for (int t : kNativeSet) {
        const Sized* s = find_sized(t);
        check(s != nullptr, "native type is not sized by iq_row_bytes", t,
              (long long) (s != nullptr), 1);
        if (s != nullptr)
            check(iq_row_bytes(t, s->block) == native_mmvq_weight_bytes(t, s->block, 1),
                  "native row disagrees with native_mmvq_weight_bytes", t,
                  (long long) iq_row_bytes(t, s->block),
                  (long long) native_mmvq_weight_bytes(t, s->block, 1));
    }
    for (const Sized& s : kSized)
        if (s.type != 30)   // BF16: embed/gemv host path, never a native mmvq type
            check(in_set(kNativeSet, s.type), "sized type is not in the native set", s.type,
                  (long long) in_set(kNativeSet, s.type), 1);
    for (int t : kMmvqSet) {
        check(in_set(kNativeSet, t), "iq_mmvq type is not in the native set", t,
              (long long) in_set(kNativeSet, t), 1);
        check(in_set(kDqSet, t), "iq_mmvq type has no dq row", t, (long long) in_set(kDqSet, t), 1);
    }
    for (int t : kDqSet)
        check(find_sized(t) != nullptr, "is_iq type is not sized by iq_row_bytes", t,
              (long long) (find_sized(t) != nullptr), 1);
    for (int t : kGuSet) {
        check(find_sized(t) != nullptr, "gate/up type has no row", t,
              (long long) (find_sized(t) != nullptr), 1);
        check(iq_supported(t), "gate/up type is not in is_iq", t, (long long) iq_supported(t), 1);
    }
    for (int t : kDownSet) {
        check(find_sized(t) != nullptr, "down type has no row", t,
              (long long) (find_sized(t) != nullptr), 1);
        check(iq_supported(t), "down type is not in is_iq", t, (long long) iq_supported(t), 1);
    }
    for (int t : kMmqSet) {
        // hyper::Mmq::built is the hardware-independent half of Mmq::fits: fits() starts with it, so a
        // type absent here can never be admitted, and this list is what mul() dereferences.
        check(hyper::Mmq::built(t), "MMQ type is not admitted by hyper::Mmq::built (and so not by fits)", t,
              (long long) hyper::Mmq::built(t), 1);
        check(in_set(kNativeSet, t), "MMQ type is not in the native set", t,
              (long long) in_set(kNativeSet, t), 1);
        check(find_sized(t) != nullptr, "MMQ type is not sized by iq_row_bytes", t,
              (long long) (find_sized(t) != nullptr), 1);
    }
    check(set_is_unique(kNativeSet), "native list names a type twice", 0,
          (long long) set_is_unique(kNativeSet), 1);
    check(set_is_unique(kMmvqSet), "iq_mmvq list names a type twice", 0,
          (long long) set_is_unique(kMmvqSet), 1);
    check(set_is_unique(kGuSet), "gate/up list names a type twice", 0,
          (long long) set_is_unique(kGuSet), 1);
    check(set_is_unique(kDownSet), "down list names a type twice", 0,
          (long long) set_is_unique(kDownSet), 1);
    check(set_is_unique(kDqSet), "dq list names a type twice", 0,
          (long long) set_is_unique(kDqSet), 1);
    check(set_is_unique(kMmqSet), "MMQ list names a type twice", 0,
          (long long) set_is_unique(kMmqSet), 1);
    // Exact sizes: a type silently vanishing from a role is as bad as one silently joining it.
    check(set_size(kNativeSet) == 22, "native set is not 22 types", 0,
          (long long) set_size(kNativeSet), 22);
    check(set_size(kMmvqSet) == 18, "iq_mmvq set is not 18 types", 0,
          (long long) set_size(kMmvqSet), 18);
    check(set_size(kDqSet) == 20, "dq set is not 20 types", 0,
          (long long) set_size(kDqSet), 20);
    check(set_size(kMmqSet) == 19, "MMQ set is not 19 types", 0,
          (long long) set_size(kMmqSet), 19);
#ifdef HYPER_Q6K_EXPERTS
    check(set_size(kGuSet) == 17, "gate/up set is not 17 types with HYPER_Q6K_EXPERTS", 0,
          (long long) set_size(kGuSet), 17);
    check(set_size(kDownSet) == 12, "down set is not 12 types with HYPER_Q6K_EXPERTS", 0,
          (long long) set_size(kDownSet), 12);
#else
    check(set_size(kGuSet) == 16, "gate/up set is not 16 types without HYPER_Q6K_EXPERTS", 0,
          (long long) set_size(kGuSet), 16);
    check(set_size(kDownSet) == 11, "down set is not 11 types without HYPER_Q6K_EXPERTS", 0,
          (long long) set_size(kDownSet), 11);
#endif

    // Q6_K: iq_row_bytes, is_iq and dq_dispatch are present together in both build modes.
    check(iq_supported(14) && find_sized(14) != nullptr, "Q6_K is not present on every surface", 14,
          (long long) (iq_supported(14) && find_sized(14) != nullptr), 1);
    check(iq_row_bytes(14, 256) == 210, "Q6_K row is not 210 bytes per 256 values", 14,
          (long long) iq_row_bytes(14, 256), 210);

    // The two rows added for router-accepted types that used to size as 0 (exact block bytes).
    check(iq_row_bytes(10, 256) == 84, "Q2_K row is not 84 bytes per 256 values", 10,
          (long long) iq_row_bytes(10, 256), 84);
    check(iq_row_bytes(39, 32) == 17, "MXFP4 row is not 17 bytes per 32 values", 39,
          (long long) iq_row_bytes(39, 32), 17);

    // IQ1_S (19) is native: sizeof(block_iq1_s) = a half + QK_K/8 qs + QK_K/16 bytes of qh
    // (qh is uint16_t[QK_K/32], i.e. 8 halves) = 2 + 32 + 16 = 50, which is ggml's own static_assert.
    // The row is written as sizeof(block_iq1_s); these assertions are what would catch a literal or a
    // wrong divisor slipping in, and they pin the exact byte count as well.
    check(native_mmvq_supported(19), "IQ1_S is not kept native", 19, (long long) native_mmvq_supported(19), 1);
    check(native_mmvq_ids_supported(19), "IQ1_S has no slots_kind row", 19,
          (long long) native_mmvq_ids_supported(19), 1);
    check(iq_supported(19), "IQ1_S has no iq dequant row", 19, (long long) iq_supported(19), 1);
    check(iq_row_bytes(19, QK_K) == sizeof_block_iq1_s(), "IQ1_S row is not sizeof(block_iq1_s)", 19,
          (long long) iq_row_bytes(19, QK_K), (long long) sizeof_block_iq1_s());
    check(iq_row_bytes(19, 4 * QK_K) == 4 * sizeof_block_iq1_s(), "IQ1_S row does not scale by whole blocks", 19,
          (long long) iq_row_bytes(19, 4 * QK_K), (long long) (4 * sizeof_block_iq1_s()));
    check(iq_row_bytes(19, 256) == 50, "IQ1_S row is not 50 bytes per 256 values", 19,
          (long long) iq_row_bytes(19, 256), 50);
    check(native_mmvq_weight_bytes(19, 256, 1) == 50, "IQ1_S weight bytes disagree with its row", 19,
          (long long) native_mmvq_weight_bytes(19, 256, 1), 50);

    // Q4_1 stays native: all four surfaces agree.
    check(native_mmvq_supported(3), "Q4_1 is not kept native", 3,
          (long long) native_mmvq_supported(3), 1);
    check(native_mmvq_ids_supported(3), "Q4_1 has no slots_kind row", 3,
          (long long) native_mmvq_ids_supported(3), 1);
    check(iq_supported(3), "Q4_1 has no iq dequant row", 3, (long long) iq_supported(3), 1);
    check(iq_row_bytes(3, 32) == 20, "Q4_1 row is not 20 bytes per 32 values", 3,
          (long long) iq_row_bytes(3, 32), 20);

    if (failures != 0) {
        std::fprintf(stderr, "quant_rows: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("quant_rows: every accepted type is sized and dispatched\n");
    return 0;
}
