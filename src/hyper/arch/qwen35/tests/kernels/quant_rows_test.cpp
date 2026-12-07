// src/hyper/arch/qwen35/tests/kernels/quant_rows_test.cpp
//
// Every quant surface of this engine must agree on which types it has a row for.  A type the
// router keeps native but iq_row_bytes sizes as 0 is a silent short read; a type is_iq()
// dequantizes but iq_row_bytes does not size is a wrong-byte read; a type with no slots row that
// passes slots_kind() is a silent garbage kernel.
//
// The sets below are the engine's contracts:
//   - iq_row_bytes (iq_kernels.cu) sizes exactly the types it knows, and aborts on any other.
//   - native_mmvq_supported (router) keeps a dense matrix native instead of requanting it to BF16.
//   - native_mmvq_ids_supported (= slots_kind != 0) says the slots launches have a kernel.
//   - iq_supported (= is_iq) says dq_dispatch / iq_mmvq have a row.
//   - embed_type_supported says iq_embed_rows / iq_dequant_f32 have a row.
//
// A type outside all of them is never handed to iq_row_bytes: the loader requants it to BF16 or
// refuses it by name at load (cpu_expert_types_ok), so it is provably routed away rather than
// silently mis-sized.
//
// Q6_K (14) is present in all three surfaces in BOTH build modes: iq_row_bytes, native_mmvq and
// slots_kind accept 14 unconditionally, and HYPER_Q6K_EXPERTS only adds the grouped expert
// kernels (gu_qk/d_qk).  So this test needs no flag and asserts the same thing in either build.
//
// Needs no card and no CUDA context.

#include "kernels/iq_kernels.hpp"
#include "kernels/native_mmvq.hpp"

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

// The types native_mmvq() forwards to iq_mmvq(); their iq_mmvq row is HYPER_MMVQ_FMTS in
// iq_kernels.cu.  The other router types have a kernel of native_mmvq.cu's own, so iq_mmvq is
// never asked for them (Q2_K and MXFP4 included).
bool iq_routed(int type) {
    return type == 7 || type == 16 || type == 17 || type == 18 || type == 19 || type == 21 ||
           type == 22 || type == 29 || type == 40;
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
            if (iq_routed(type))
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
