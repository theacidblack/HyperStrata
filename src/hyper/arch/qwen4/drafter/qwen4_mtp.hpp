// src/hyper/arch/qwen4/drafter/qwen4_mtp.hpp - the one packing step block 40 needs and the base has no kernel for.
//
// Block 40's input projection (nextn.eh_proj, [4096, 2048]) takes the concatenation of the normed token
// embedding and one normed hyper-connection stream, per stream.  The two halves are produced by rms_norm and
// hc_norm into separate buffers, so one small kernel interleaves them into the rows lin() reads.  This is the
// unit's own file (owner decision 2026-12-04); it is not the inherited Flash-Next PLE or MTP code.
#pragma once

namespace strata::poly::qwen4 {

#if defined(__CUDACC__)
#define QWEN4_MTP_HD __host__ __device__
#else
#define QWEN4_MTP_HD
#endif

/// How many floats the pack writes for `rows` tokens: rows*hc rows of 2e each, never more.
QWEN4_MTP_HD inline long long mtp_pack_total(int e, int hc, int rows) {
    return (long long) rows * hc * 2LL * e;
}

/// One float of the pack.  Row (t*hc + s) is [enorm(embedding t) ; hnorm(stream s of token t)]: the first
/// e lanes read the token embedding (the same for every stream), the next e read that stream's residual.
QWEN4_MTP_HD inline float mtp_pack_value(const float* en, const float* hn, long long row, int lane, int e,
                                         int hc) {
    if (lane < e) return en[(row / hc) * e + lane];
    return hn[row * e + (lane - e)];
}

/// cat[(t*hc + s) * 2e + i] = i < e ? en[t*e + i] : hn[(t*hc + s)*e + (i - e)], for rows tokens.
void mtp_pack(const float* en, const float* hn, float* cat, int e, int hc, int rows, void* stream);

#ifndef __CUDACC__
/// A host reference over explicit arrays, for the numeric test.  Not used by the engine.
inline void mtp_pack_ref(const float* en, const float* hn, float* cat, int e, int hc, int rows) {
    const long long total = mtp_pack_total(e, hc, rows);
    for (long long i = 0; i < total; ++i) {
        const long long row = i / (2LL * e);
        const int lane = (int) (i - row * 2LL * e);
        cat[i] = mtp_pack_value(en, hn, row, lane, e, hc);
    }
}
#endif

}  // namespace strata::poly::qwen4
