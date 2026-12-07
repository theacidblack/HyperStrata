// src/hyper/arch/inkling2/tests/kernels/quant_rows_test.cpp - the quant router's rows are complete and agree.
//
// The engine has five tables that decide what a GGUF type may do: native_mmvq_supported (the load gate),
// the native_mmvq() switch, slots_kind / native_mmvq_ids_supported (the grouped-expert lane), is_iq (the
// iq_kernels dequant gates) and iq_row_bytes (the host-side row arithmetic).  A type accepted by one and
// missing from iq_row_bytes used to get 0 bytes, and a slots type missing from the launch switch got a
// Q2_0 kernel over foreign bytes; both are silent wrong reads, not errors.  This test walks every id the
// router can accept and checks the invariants that keep those defects from coming back:
//
//   1. every native_mmvq_supported type has a non-zero iq_row_bytes row and a slots row
//      (native_mmvq_ids_supported), so the grouped-expert lane can launch it;
//   2. every is_iq / embed_type_supported type has a non-zero iq_row_bytes row;
//   3. the accepted sets are exactly the reviewed ones, so dropping 3 Q4_1, 10 Q2_K, 14 Q6_K or 39 MXFP4
//      from any table fails here even though no model file is needed.
//
// Q6_K (14) is asserted present in is_iq and embed_type_supported in BOTH build modes: iq_row_bytes always
// had its 210-byte row, dq_q6_k compiles unconditionally, and the HYPER_Q6K_EXPERTS split only added an
// mmvq instance.  A type with a row size and a dequantizer is not "unsupported".
//
// No model file and no card.  Exit 0 prints "hyper_ink_quant_rows_test: PASS"; exit 1 names the type and the
// invariant it broke.
#include "kernels/iq_kernels.hpp"
#include "kernels/native_mmvq.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kMaxType = 63;   // GGML_TYPE_COUNT is below this; walk past it so a new id is seen

int fails = 0;

void fail(int t, const char* what) {
    std::fprintf(stderr, "hyper_ink_quant_rows_test: type %d: %s\n", t, what);
    ++fails;
}

}  // namespace

int main() {
    // The reviewed accept lists.  A change here is a router change and must be reviewed on purpose.
    const int native_want[] = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39, 40, 42};
    const int iq_want[] = {2, 3, 6, 7, 8, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42};

    auto in = [](const int* list, int n, int t) {
        for (int i = 0; i < n; ++i)
            if (list[i] == t) return true;
        return false;
    };

    // 1 + 2: walk every id, and check the two accept gates against the row tables.
    for (int t = 0; t < kMaxType; ++t) {
        const bool native = hyper::kernels::native_mmvq_supported(t);
        const bool iq = hyper::kernels::iq_supported(t);
        const bool embed = hyper::kernels::embed_type_supported(t);
        const bool slots = hyper::kernels::native_mmvq_ids_supported(t);

        if (native != in(native_want, (int) (sizeof(native_want) / sizeof(native_want[0])), t))
            fail(t, native ? "accepted by native_mmvq_supported but not in the reviewed list"
                           : "missing from native_mmvq_supported");
        if (iq != in(iq_want, (int) (sizeof(iq_want) / sizeof(iq_want[0])), t))
            fail(t, iq ? "accepted by is_iq but not in the reviewed list" : "missing from is_iq");
        if (embed != (iq || t == 30)) fail(t, "embed_type_supported disagrees with is_iq / BF16");

        if (native && !slots) fail(t, "native_mmvq_supported but no slots row (native_mmvq_ids_supported)");
        if (slots && !native) fail(t, "slots row without a native_mmvq_supported accept");
        if (native || iq || embed) {
            const size_t row = hyper::kernels::iq_row_bytes(t, 256);
            if (row == 0) fail(t, "accepted but iq_row_bytes returned 0");
        }
    }

    // 3: the row sizes a wrong block count would hide.  256 values cover every block size here (32/64/256).
    struct Row { int type; size_t bytes; };
    const Row pinned[] = {
        {10, 84},    // Q2_K:   256 values, 84 bytes a block
        {19, 50},    // IQ1_S:  256 values, 50 bytes a block (ggml block_iq1_s: 2 + 32 + 16)
        {39, 136},   // MXFP4:  256 values, 8 blocks of 32 values, 17 bytes each
        {14, 210},   // Q6_K:   256 values, 210 bytes
        {3, 160},    // Q4_1:   256 values, 8 blocks of 32 values, 20 bytes each
        {42, 72},    // Q2_0:   256 values, 4 blocks of 64 values, 18 bytes each
    };
    for (const Row& r : pinned) {
        const size_t got = hyper::kernels::iq_row_bytes(r.type, 256);
        if (got != r.bytes) {
            std::fprintf(stderr, "hyper_ink_quant_rows_test: type %d: iq_row_bytes(256) = %zu, expected %zu\n", r.type,
                         got, r.bytes);
            ++fails;
        }
    }

    if (fails) {
        std::fprintf(stderr, "hyper_ink_quant_rows_test: FAIL: %d assertion(s)\n", fails);
        return 1;
    }
    std::printf("hyper_ink_quant_rows_test: PASS\n");
    return 0;
}
