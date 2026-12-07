// src/hyper/arch/flint/tests/kernels/quant_rows_test.cpp
// The quant dispatch table of this container, walked by type. Host only: no model, no card, no CUDA call.
//
// For every ggml type the router can keep native (native_mmvq_supported), the row size must be known and the
// slots path must have a kernel; for every type handed to iq_mmvq, is_iq/dq must know it; for every type the
// loader refuses or converts (BF16/F32 aside), neither surface may claim it. A type that is accepted anywhere
// but has no row is the silent wrong-byte read these checks exist to catch.
//
// Exit 0 prints "quant_rows_test: PASS"; any failed check names the type and exits 1.
#include "kernels/iq_kernels.hpp"
#include "kernels/native_mmvq.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

int g_fails = 0;

void need(bool ok, const char* what, int type) {
    if (!ok) {
        std::fprintf(stderr, "quant_rows_test: %s (ggml type %d)\n", what, type);
        ++g_fails;
    }
}

// The router's accepted set: native_mmvq_supported is the loader's gate for keeping a tensor native.
const int kRouter[] = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39, 40, 42};
// The types native_mmvq hands to iq_mmvq (the rest have a kernel of their own in native_mmvq.cu).
const int kIqRouted[] = {3, 7, 16, 17, 18, 19, 21, 22, 29, 40};
// Exactly is_iq(): every type dq_dispatch has a row for (Q6_K included in both build modes, IQ1_S in every role list).
const int kDequant[] = {2, 3, 6, 7, 8, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42};
// Quant types with no GPU surface: the loader converts them to BF16 or refuses them. They must stay routed away.
const int kRoutedAway[] = {15, 34, 35, 41};

}  // namespace

int main() {
    for (int t : kRouter) {
        need(hyper::kernels::native_mmvq_supported(t), "router accepted set disagrees with native_mmvq_supported", t);
        need(hyper::kernels::iq_row_bytes(t, 256) > 0, "iq_row_bytes returned 0 for a native type", t);
        need(hyper::kernels::native_mmvq_ids_supported(t), "slots_kind has no row for a native type", t);
        need(hyper::kernels::native_mmvq_weight_bytes(t, 256, 1) > 0, "native_mmvq_weight_bytes returned 0", t);
    }

    for (int t : kIqRouted) {
        need(hyper::kernels::iq_supported(t), "a type routed to iq_mmvq has no is_iq row", t);
    }

    for (int t : kDequant) {
        need(hyper::kernels::iq_supported(t), "is_iq dropped a type with a dq row", t);
        need(hyper::kernels::iq_row_bytes(t, 256) > 0, "iq_row_bytes returned 0 for a dequant type", t);
    }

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
