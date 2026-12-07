// src/hyper/arch/inkling2/tests/kernels/quant_rows_test.cpp - the quant router's rows are complete and agree.
//
// A GGML type's fate is decided by several tables: the load gate (native_mmvq_supported), the launch switch,
// slots_kind / native_mmvq_ids_supported, the row arithmetic (iq_row_bytes), the iq matvec set (iq_mmvq /
// HYPER_MMVQ_FMTS), the dequant gate (is_iq / iq_supported), the routed-expert gate/up and down lists, and
// Mmq's tile list.  They share one source of truth now (kernels/quant_sets.hpp), and this test holds the
// reviewed ids itself: an edit to the header that is not reviewed here fails, so a list cannot drift.
//
// The assertions:
//
//   1. every native matvec type has a non-zero iq_row_bytes row and a slots row, and the two agree:
//      iq_row_bytes(t, 256) == native_mmvq_weight_bytes(t, 256, 1) for every type in the set;
//   2. every is_iq type has a row (iq_row_bytes aborts on a missing one, naming the type);
//   3. each grouped list is a subset of the native set and of what its kernel handles:
//      native_expert_supported(gu, d, ...) is true for every gate/up x down pair;
//   4. the MMQ set is a subset of the native matvec set, because Mmq::mul's non-tile fallback calls
//      native_mmvq and a type it does not take would throw there.
//
// Q6_K (14) is present in the grouped lists and in is_iq in BOTH build modes of this file's own rules: the
// lists in quant_sets.hpp are #ifdef HYPER_Q6K_EXPERTS and the reviewed lists below mirror them, so the build
// that is actually running decides, and a mode that drops a type still has to be reviewed here.
//
// No model file and no card.  Exit 0 prints "hyper_ink_quant_rows_test: PASS"; exit 1 names the type and the
// invariant it broke.
#include "kernels/iq_kernels.hpp"
#include "kernels/native_mmvq.hpp"
#include "kernels/quant_sets.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kMaxType = 63;   // GGML_TYPE_COUNT is below this; walk past it so a new id is seen

int fails = 0;

void fail(int t, const char* what) {
    std::fprintf(stderr, "hyper_ink_quant_rows_test: type %d: %s\n", t, what);
    ++fails;
}

bool in(const int* list, int n, int t) {
    for (int i = 0; i < n; ++i)
        if (list[i] == t) return true;
    return false;
}

#define COUNT(L) ((int) (sizeof(L) / sizeof((L)[0])))

// The reviewed ids, the same set quant_sets.hpp must hold.  A change here is a router change and must be
// reviewed on purpose.
const int native_want[] = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39, 40, 42};
const int iq_want[] = {2, 3, 6, 7, 8, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42};
#ifdef HYPER_Q6K_EXPERTS
const int gu_want[] = {16, 17, 18, 19, 21, 22, 23, 29, 42, 12, 13, 14, 6, 2, 3, 8, 40};
const int d_want[] = {20, 23, 42, 7, 6, 2, 3, 8, 13, 14, 40};
#else
const int gu_want[] = {16, 17, 18, 19, 21, 22, 23, 29, 42, 12, 13, 6, 2, 3, 8, 40};
const int d_want[] = {20, 23, 42, 7, 6, 2, 3, 8, 13, 40};
#endif
const int dq_want[] = {2, 3, 6, 7, 8, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42};   // dequantizers: the iq set plus Q3_K and Q6_K
const int mmq_want[] = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 39};

// The header set equals the reviewed one: same ids, no extra, no missing.
template<int N>
void check_set(const char* name, const int* want, int wn, const int (&got)[N]) {
    for (int i = 0; i < (int) N; ++i)
        if (!in(want, wn, got[i])) {
            std::fprintf(stderr, "hyper_ink_quant_rows_test: %s: quant_sets holds %d, reviewed list does not\n", name, got[i]);
            ++fails;
        }
    for (int i = 0; i < wn; ++i)
        if (!in(got, (int) N, want[i])) {
            std::fprintf(stderr, "hyper_ink_quant_rows_test: %s: reviewed list holds %d, quant_sets does not\n", name, want[i]);
            ++fails;
        }
}

}  // namespace

int main() {
    // The four role lists in quant_sets.hpp against the reviewed ids.
    check_set("native matvec", native_want, COUNT(native_want), hyper::kernels::kNativeMmvqIds);
    check_set("iq matvec", iq_want, COUNT(iq_want), hyper::kernels::kIqMmvq);
    check_set("grouped gate/up", gu_want, COUNT(gu_want), hyper::kernels::kGroupedGu);
    check_set("grouped down", d_want, COUNT(d_want), hyper::kernels::kGroupedDown);
    check_set("dequant", dq_want, COUNT(dq_want), hyper::kernels::kDequant);
    check_set("mmq", mmq_want, COUNT(mmq_want), hyper::kernels::kMmq);

    // 1 + 2: walk every id and check the gates against the row tables.
    for (int t = 0; t < kMaxType; ++t) {
        const bool native = hyper::kernels::native_mmvq_supported(t);
        const bool iq = hyper::kernels::iq_supported(t);
        const bool embed = hyper::kernels::embed_type_supported(t);
        const bool slots = hyper::kernels::native_mmvq_ids_supported(t);

        if (native != in(native_want, COUNT(native_want), t))
            fail(t, native ? "accepted by native_mmvq_supported but not in the reviewed list"
                           : "missing from native_mmvq_supported");
        if (iq != in(dq_want, COUNT(dq_want), t))
            fail(t, iq ? "accepted by is_iq but not in the reviewed list" : "missing from is_iq");
        if (embed != (iq || t == 30)) fail(t, "embed_type_supported disagrees with is_iq / BF16");

        if (native && !slots) fail(t, "native_mmvq_supported but no slots row (native_mmvq_ids_supported)");
        if (slots && !native) fail(t, "slots row without a native_mmvq_supported accept");
        if (native || iq || embed) {
            const size_t row = hyper::kernels::iq_row_bytes(t, 256);
            if (row == 0) fail(t, "accepted but iq_row_bytes returned 0");
        }
        if (native) {
            // 1: the row arithmetic the launch uses and the byte count the loader uses are one table.
            const size_t row = hyper::kernels::iq_row_bytes(t, 256);
            const size_t bytes = hyper::kernels::native_mmvq_weight_bytes(t, 256, 1);
            if (row != bytes) {
                std::fprintf(stderr,
                             "hyper_ink_quant_rows_test: type %d: iq_row_bytes(256) = %zu, native_mmvq_weight_bytes = %zu\n",
                             t, row, bytes);
                ++fails;
            }
            if (hyper::kernels::native_mmvq_block_elems(t) != 0 && 256 % hyper::kernels::native_mmvq_block_elems(t) != 0)
                fail(t, "native block size does not divide the 256-value probe row");
        }
    }

    // 3: every gate/up type pairs with every down type at a whole number of blocks a row: the grouped
    // kernels exist for the pair, which is what the lists claim.
    for (int gu : hyper::kernels::kGroupedGu)
        for (int d : hyper::kernels::kGroupedDown)
            if (!hyper::kernels::native_expert_supported(gu, d, 1024, 1024)) {
                std::fprintf(stderr, "hyper_ink_quant_rows_test: grouped pair %d / %d: native_expert_supported is false\n",
                             gu, d);
                ++fails;
            }

    // 4: Mmq's fallback is native_mmvq, so no tile type may sit outside the native set.
    if (!hyper::kernels::is_subset(hyper::kernels::kMmq, hyper::kernels::kNativeMmvqIds)) {
        std::fprintf(stderr, "hyper_ink_quant_rows_test: the MMQ set is not a subset of the native matvec set\n");
        ++fails;
    }

    // 5: the row sizes a wrong block count would hide.  256 values cover every block size here (32/64/256).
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
