// tests/engines/qwen4/kernels/quant_rows_test.cpp
//
// Every quant surface of this engine must agree on which types it has a row for.  A type the
// router keeps native but iq_row_bytes sizes as 0 is a silent short read; a type is_iq()
// dequantizes but iq_row_bytes does not size is a wrong-byte read; a type with no slots row that
// passes slots_kind() is a silent garbage kernel.
//
// The sets below are the engine's contracts, each generated from one list in the kernel source:
//   - HYPER_FMT_FMTS in iq_kernels.cu is every type with an Fmt<> row.  HYPER_MMVQ_FMTS,
//     HYPER_GU_FMTS and HYPER_D_FMTS are that list, so iq_mmvq, the grouped gate/up and the
//     grouped down have the same types; iq_gu_qk() and iq_down_qk() report it.
//   - HYPER_DQ_FMTS is every type dq_dispatch() dequantizes, and is_iq() is generated from it.
//     Q3_K (11) is in both lists: a dequantizer and a vec_dot row.
//   - iq_row_bytes sizes every type either list names (plus 10, 39 for the router's byte table and
//     30 for the BF16 embedding).
//   - HYPER_NATIVE_FMTS / HYPER_SLOTS_* in native_mmvq.cu are the router's set and slots_kind()'s.
//
// Everything else is not reachable from these surfaces: the loader requants it to BF16 or refuses
// it by name, so it is provably routed away rather than silently mis-sized.
//
// Build it with the same HYPER_Q6K_EXPERTS setting as the engine library, because type 14's
// dequantizer and dot-product rows are gated by it (its row size is present in every build).
// Needs no card and no CUDA context.

#include "kernels/iq/iq_kernels.hpp"
#include "kernels/native/native_mmvq.hpp"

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
    {2, 32},   {3, 32},   {6, 32},   {7, 32},   {8, 32},   {10, 256}, {11, 256},
    {12, 256}, {13, 256}, {14, 256},
    {16, 256}, {17, 256}, {18, 256}, {19, 256}, {20, 32},  {21, 256}, {22, 256}, {23, 256},
    {29, 256}, {30, 1},   {39, 32},  {40, 64},  {42, 64},
};

const Sized* find_sized(int type) {
    for (const Sized& s : kSized)
        if (s.type == type) return &s;
    return nullptr;
}

// The types native_mmvq() forwards to iq_mmvq(); their iq_mmvq row is MMVQ_FMTS in iq_kernels.cu.
bool iq_routed(int type) {
    return type == 7 || type == 16 || type == 17 || type == 18 || type == 19 || type == 21 ||
           type == 22 || type == 29 || type == 40;
}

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
        }

        if (native_mmvq_supported(type)) {
            // A router type must have a decode and a slots kernel, or be routed to iq.
#if !defined(HYPER_HIP_GFX906)
            check(native_mmvq_ids_supported(type), "router type has no slots_kind row", type,
                  (long long) native_mmvq_ids_supported(type), 1);
#endif
            // The router's independent byte table must agree with the row sizer on every native
            // type.  This is the pair that disagrees silently, as a short read.
            if (sized == nullptr) {
                check(false, "router type is not sized by iq_row_bytes", type, 0, 1);
            } else {
                const size_t row = iq_row_bytes(type, sized->block);
                const size_t wb = native_mmvq_weight_bytes(type, sized->block, 1);
                check(wb == row, "iq_row_bytes disagrees with native_mmvq_weight_bytes", type,
                      (long long) row, (long long) wb);
            }
            if (sized == nullptr)
                check(!iq_supported(type), "unsized router type claims an iq dequant row", type,
                      (long long) iq_supported(type), 0);
            if (iq_routed(type))
                check(iq_supported(type), "iq-routed type is not in is_iq", type,
                      (long long) iq_supported(type), 1);
        }

        // The grouped gate/up and down roles read HYPER_FMT_FMTS: both cover the same types, every
        // one of them is sized and dequantizable, and every one is a type the router keeps native.
        const bool gu = iq_gu_qk(type) > 0, down = iq_down_qk(type) > 0;
        check(gu == down, "the gate/up and down roles disagree on a type", type, (long long) gu,
              (long long) down);
        if (gu) {
            check(sized != nullptr, "grouped expert type is not sized by iq_row_bytes", type, 0, 1);
            check(iq_supported(type), "grouped expert type is not in is_iq", type,
                  (long long) iq_supported(type), 1);
            check(native_mmvq_supported(type), "grouped expert type is not native", type,
                  (long long) native_mmvq_supported(type), 1);
        }

        // A dequant or embedding row without a size would be given the wrong bytes.
        if (iq_supported(type))
            check(sized != nullptr, "is_iq type is not sized by iq_row_bytes", type,
                  (long long) (sized != nullptr), 1);
        if (embed_type_supported(type))
            check(sized != nullptr, "embed type is not sized by iq_row_bytes", type,
                  (long long) (sized != nullptr), 1);

        // Every is_iq type must have both grouped rows (the same HYPER_FMT_FMTS list).  Q3_K (11)
        // used to be the exception; it now has a vec_dot row, so there is no exception.
        if (iq_supported(type))
            check(gu, "an is_iq type has no grouped expert row", type, (long long) gu, 1);
    }

    // Q6_K: the row size is present in every build (the router keeps it native in every build); the
    // dequantizer, is_iq and the grouped rows are present together only with HYPER_Q6K_EXPERTS.
#ifdef HYPER_Q6K_EXPERTS
    check(iq_supported(14) && find_sized(14) != nullptr, "Q6_K flag is on but type 14 has no iq row",
          14, (long long) (iq_supported(14) && find_sized(14) != nullptr), 1);
    check(iq_gu_qk(14) > 0 && iq_down_qk(14) > 0, "Q6_K flag is on but type 14 has no grouped row",
          14, (long long) (iq_gu_qk(14) > 0 && iq_down_qk(14) > 0), 1);
#else
    check(!iq_supported(14) && find_sized(14) != nullptr, "Q6_K flag is off but type 14 is unsized", 14,
          (long long) (!iq_supported(14) && find_sized(14) != nullptr), 1);
    check(iq_gu_qk(14) == 0 && iq_down_qk(14) == 0, "Q6_K flag is off but type 14 has a grouped row",
          14, (long long) (iq_gu_qk(14) == 0 && iq_down_qk(14) == 0), 1);
#endif
    check(native_mmvq_supported(14) && iq_row_bytes(14, 256) == native_mmvq_weight_bytes(14, 256, 1),
          "Q6_K is native but iq_row_bytes disagrees with native_mmvq_weight_bytes", 14,
          (long long) iq_row_bytes(14, 256), (long long) native_mmvq_weight_bytes(14, 256, 1));

    // Q3_K: sized, dequantized, and now dotted (vec_dot_q3_K_q8_1).  The grouped gate/up and down rows
    // are a table lookup: iq_gu_qk / iq_down_qk read the same HYPER_FMT_FMTS list the kernels use.
    check(iq_supported(11) && find_sized(11) != nullptr, "Q3_K is not sized and dequantized", 11,
          (long long) (iq_supported(11) && find_sized(11) != nullptr), 1);
    check(iq_gu_qk(11) == 256 && iq_down_qk(11) == 256, "Q3_K has no grouped expert dot row", 11,
          (long long) iq_gu_qk(11), 256);
    check(iq_row_bytes(11, 256) == 110, "Q3_K row is not 110 bytes per 256 values", 11,
          (long long) iq_row_bytes(11, 256), 110);

    // The rows added to close the W9 grouped-expert gaps: one row each side for every is_iq type.
    // Listed explicitly so the intent survives a change to the loop above.
    const int grouped[] = {2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42};
    for (int t : grouped) {
        const bool ok = iq_gu_qk(t) > 0 && iq_down_qk(t) > 0;
        check(ok, "a grouped expert row is missing", t, (long long) ok, 1);
    }

    // The two rows added for router-accepted types that used to size as 0 (exact block bytes).
    check(iq_row_bytes(10, 256) == 84, "Q2_K row is not 84 bytes per 256 values", 10,
          (long long) iq_row_bytes(10, 256), 84);
    check(iq_row_bytes(39, 32) == 17, "MXFP4 row is not 17 bytes per 32 values", 39,
          (long long) iq_row_bytes(39, 32), 17);
    // IQ1_S: ggml_half d (2) + QK_K/8 qs (32) + QK_K/16 qh (16) = 50 bytes per 256 values
    // (ggml-common.h:425-430, sizeof(block_iq1_s)).
    check(iq_row_bytes(19, 256) == 50, "IQ1_S row is not 50 bytes per 256 values", 19,
          (long long) iq_row_bytes(19, 256), 50);
    check(native_mmvq_supported(19), "IQ1_S is not kept native", 19,
          (long long) native_mmvq_supported(19), 1);
#if !defined(HYPER_HIP_GFX906)
    check(native_mmvq_ids_supported(19), "IQ1_S has no slots_kind row", 19,
          (long long) native_mmvq_ids_supported(19), 1);
#endif
    check(iq_supported(19), "IQ1_S has no iq dequant row", 19, (long long) iq_supported(19), 1);

    // Q4_1 stays native: all four surfaces agree.
    check(native_mmvq_supported(3), "Q4_1 is not kept native", 3,
          (long long) native_mmvq_supported(3), 1);
    check(native_mmvq_ids_supported(3), "Q4_1 has no slots_kind row", 3,
          (long long) native_mmvq_ids_supported(3), 1);
    check(iq_supported(3), "Q4_1 has no iq dequant row", 3, (long long) iq_supported(3), 1);
    check(iq_row_bytes(3, 32) == 20, "Q4_1 row is not 20 bytes per 32 values", 3,
          (long long) iq_row_bytes(3, 32), 20);
    check(iq_gu_qk(3) > 0 && iq_down_qk(3) > 0, "Q4_1 has no grouped expert row", 3,
          (long long) (iq_gu_qk(3) > 0 && iq_down_qk(3) > 0), 1);

    if (failures != 0) {
        std::fprintf(stderr, "quant_rows: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("quant_rows: every accepted type is sized and dispatched\n");
    return 0;
}
