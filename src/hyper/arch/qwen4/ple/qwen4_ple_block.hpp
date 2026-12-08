// src/hyper/arch/qwen4/ple/qwen4_ple_block.hpp - Qwen4's per-layer embedding block on the card, inside the Qwen4 unit.
//
// The math is RAW/plan/qwen4-2026-12-04/R-C-PLE.md section 1.4 and llama.cpp qwen4exp.cpp build_ple:
//
//   key   = ple_key   @ emb            [2048, 8192]  -> 8192
//   value = ple_value @ emb            [2048, 2048]  -> 2048
//   key   = grouped_rms(key,   ple_norm_key)       4 streams of 2048, own RMS each
//   query = grouped_rms(hidden, ple_norm_query)    hidden is the 4-stream residual (8192)
//   s[c]  = dot(key[c], query[c]) / sqrt(2048)
//   gate[c] = sigmoid(sign(s[c]) * sqrt(max(|s[c]|, 1e-6)))
//   gated = repeat(value, 4 streams) * gate        8192
//   norm  = grouped_rms(gated, ple_norm_conv)      the conv input, not gated
//   conv[c,t] = sum(k=0..3) w[k, c] * norm[c, t - (3-k)*3]     dilation 3, history 9
//   result = hidden + gated + silu(conv)           added to all four streams
//
// The projection matrices and the grouped norms are this unit's own kernels; nothing here calls the
// inherited 2560-wide PLE kernel (owner decision 2026-12-04).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hyper::qwen4 {

#if defined(__CUDACC__)
#define QWEN4_PLE_HD __host__ __device__
#else
#define QWEN4_PLE_HD
#endif

/// The per-stream gate from the indexer dot: sigmoid(sign(s) * sqrt(max(|s|, 1e-6))).
QWEN4_PLE_HD inline float ple_gate_of(float s) {
    const float a = sqrtf(fmaxf(fabsf(s), 1e-6f));
    return 1.f / (1.f + expf(-(s < 0.f ? -a : a)));
}

/// The conv's weight offset: ple_conv1d.weight is [taps, e] with the tap fastest, so channel i's tap k is
/// w[i*taps + k], not w[k*e + i].
QWEN4_PLE_HD inline int ple_conv_weight_index(int channel, int tap, int taps) { return channel * taps + tap; }

/// The conv's source row in the [history | current] buffer: tap 0 is the oldest, tap taps-1 the newest.
QWEN4_PLE_HD inline int ple_conv_source_row(int hist_rows, int row, int tap, int taps, int dil) {
    return hist_rows + row - (taps - 1 - tap) * dil;
}

// The fused post-op's host reference.  Its shape follows the reference engines' native_ple_postops
// idea, reimplemented here; no code was copied.  It is the sequence the two fused launches run, one
// row at a time, so the device path is checked against written-down arithmetic and not against itself.

/// The grouped RMS norm of one stream on the host.  The kernel sums in a tree, so the last bits can
/// differ from this serial sum; the host test compares the two sequences to 1e-5, not bit for bit.
inline void ple_norm_stream_ref(const float* x, const float* g, float* out, int e, float eps) {
    float ss = 0.f;
    for (int i = 0; i < e; ++i) ss += x[i] * x[i];
    const float inv = 1.f / std::sqrt(ss / (float) e + eps);
    for (int i = 0; i < e; ++i) out[i] = x[i] * inv * g[i];
}

/// The fused post-op's conv and residual add for one row: the taps sum oldest first, as ple_conv_kernel
/// does, and none is skipped except a row before the sequence's start, which is a zero row.
inline void ple_postops_conv_add_row(float* r_row, const float* gated_row, const float* normbuf,
                                     const float* w, int hc, int e, int taps, int dil, int row,
                                     int hist_rows) {
    for (int c = 0; c < hc; ++c) {
        for (int i = 0; i < e; ++i) {
            const size_t ci = (size_t) c * (size_t) e + (size_t) i;
            float acc = 0.f;
            for (int k = 0; k < taps; ++k) {
                const int src = ple_conv_source_row(hist_rows, row, k, taps, dil);
                if (src < 0) continue;  // before the sequence's start is a zero row
                acc += w[ple_conv_weight_index(i, k, taps)] *
                       normbuf[((size_t) src * (size_t) hc) * (size_t) e + ci];
            }
            const float silu = acc / (1.f + expf(-acc));
            r_row[ci] += gated_row[ci] + silu;
        }
    }
}

/// The host reference for ple_postops over `rows` rows.  `key` and `query` are the projections' raw
/// outputs, `value` is the shared row, and `ring` is the position ring: read for the positions before
/// pos0, written for the chunk's positions, both by slot = position % ring_rows, which is the modulo
/// the kernels compute.  `keyn`, `qn`, `gated` and `normbuf` are the same scratch the device path uses
/// (normbuf holds hist_rows rows, then the chunk's rows), so a caller can compare all four.
inline void ple_postops_ref(const float* key, const float* query, const float* value,
                            const float* gamma_key, const float* gamma_query, const float* gamma_conv,
                            const float* w, float* keyn, float* qn_scratch, float* gated, float* normbuf,
                            float* ring, int ring_rows, int64_t pos0, float* r, int hc, int e, int taps,
                            int dil, int rows, int hist_rows, float eps) {
    const size_t hce = (size_t) hc * (size_t) e;
    // The conv's history rows come from the ring by position, in one gather, before the chunk's rows
    // overwrite their slots.
    for (int i = 0; i < hist_rows; ++i) {
        float* dst = normbuf + (size_t) i * hce;
        const int64_t p = pos0 - hist_rows + i;
        if (p < 0) {
            for (size_t j = 0; j < hce; ++j) dst[j] = 0.f;
            continue;
        }
        const float* src = ring + (size_t) (p % ring_rows) * hce;
        for (size_t j = 0; j < hce; ++j) dst[j] = src[j];
    }
    // norm(key), norm(query), the per-stream gate, the value broadcast, then norm(gated).
    for (int row = 0; row < rows; ++row) {
        const size_t rb = (size_t) row * hce;
        for (int c = 0; c < hc; ++c) {
            const size_t off = rb + (size_t) c * (size_t) e;
            const size_t co = (size_t) c * (size_t) e;
            ple_norm_stream_ref(key + off, gamma_key + co, keyn + off, e, eps);
            ple_norm_stream_ref(query + off, gamma_query + co, qn_scratch + off, e, eps);
            float dot = 0.f;
            for (int i = 0; i < e; ++i) dot += keyn[off + (size_t) i] * qn_scratch[off + (size_t) i];
            const float g = ple_gate_of(dot / std::sqrt((float) e));
            for (int i = 0; i < e; ++i) gated[off + (size_t) i] = value[(size_t) row * (size_t) e + (size_t) i] * g;
        }
        for (int c = 0; c < hc; ++c) {
            const size_t off = rb + (size_t) c * (size_t) e;
            const size_t co = (size_t) c * (size_t) e;
            ple_norm_stream_ref(gated + off, gamma_conv + co,
                                normbuf + (size_t) (hist_rows + row) * hce + co, e, eps);
        }
    }
    for (int row = 0; row < rows; ++row) {
        const size_t rb = (size_t) row * hce;
        ple_postops_conv_add_row(r + rb, gated + rb, normbuf, w, hc, e, taps, dil, row, hist_rows);
    }
    for (int row = 0; row < rows; ++row) {
        const float* src = normbuf + (size_t) (hist_rows + row) * hce;
        float* dst = ring + (size_t) ((pos0 + row) % ring_rows) * hce;
        for (size_t j = 0; j < hce; ++j) dst[j] = src[j];
    }
}


/// out[s*e + i] = x[s*e + i] * (1/RMS(x[s, :])) * gamma[s*e + i], one RMS a stream.
void ple_norm(const float* x, const float* gamma, float* out, int hc, int e, int rows, float eps, void* stream);

/// The per-stream gate and the 4-way repeat of `value`, into gated (hc*e a row).  s[c] and the gate are
/// computed internally; key and query are the already-normed 8192-wide streams.
void ple_gate(const float* key, const float* query, const float* value, float* gated, int hc, int e, int rows,
              void* stream);

/// The dilated convolution over `hist_rows` history rows and `rows` current rows of `norm`, where `norm` is
/// (hist_rows + rows) rows of e values.  out is the same shape as the current rows.  w is [taps, e], tap-fast
/// as the file stores it: w[k*e + i].  The newest tap is k = taps-1, which reads row hist_rows + r.
void ple_conv(const float* norm, const float* w, float* out, int hc, int e, int taps, int dil, int rows,
              int hist_rows, void* stream);

/// r[s,i] = r[s,i] + gated[s,i] + silu(conv[s,i]) over hc*e values a row.
void ple_add(float* r, const float* gated, const float* conv, int hc, int e, int rows, void* stream);

/// The fused post-op's norm and gate half for `rows` rows in one launch: norm(key), norm(query), the
/// per-stream gate and the value broadcast, into keyn, qn and gated.  It leaves the conv to the caller,
/// for a path that keeps the split conv.  The shape follows the reference engines' native_ple_postops
/// idea, reimplemented; no code was copied.
void ple_postops_normgate(const float* key, const float* query, const float* value, const float* gamma_key,
                          const float* gamma_query, float* keyn, float* qn, float* gated, int hc, int e,
                          int rows, float eps, void* stream);

/// The conv+add pass's launch shape, a host constant the kernel and its test share.  One thread an
/// output value and 128 threads a block, so a one-row decode (hc * e = 8192 values) fills 64 blocks
/// on the 46-SM rig instead of 32.  Each value is its own (row, stream, channel): the four taps read
/// the same channel of older rows, so a finer block changes no sum and no order.  The norm+gate half
/// stays one block a (row, stream) because its RMS sum spans the whole e-wide stream.
inline constexpr int kPlePostopsThreads = 128;
inline constexpr int ple_postops_conv_blocks(int rows, int hc, int e) {
    const long long total = (long long) rows * (long long) hc * (long long) e;
    return total <= 0 ? 0 : (int) ((total + kPlePostopsThreads - 1) / kPlePostopsThreads);
}

/// The whole post-GEMM chain for `rows` rows in two launches: the norm+gate half, the norm of `gated`
/// with gamma_conv, the history gather from `ring`, the dilated conv, silu, the add into `r` and the
/// ring write.  The ring is read and written by position inside the kernels (slot = p % ring_rows), so
/// the host issues no per-row copy.  `normbuf` holds hist_rows rows of history, then the chunk's rows.
/// The ring must already hold the positions the history asks for: the kernel reads a slot by position
/// and cannot see the host-side tags, so the caller seeds the ring first, as ple_apply does.  Guarding
/// is the wrappers': a null scratch or ring pointer leaves that half unrun, as ple_norm and ple_gate
/// leave a zero row count unrun.
void ple_postops(const float* key, const float* query, const float* value, const float* gamma_key,
                 const float* gamma_query, const float* gamma_conv, const float* w, float* keyn, float* qn,
                 float* gated, float* normbuf, float* ring, int ring_rows, int64_t pos0, float* r, int hc,
                 int e, int taps, int dil, int rows, int hist_rows, float eps, void* stream);

/// A host-side count of the launches this block has issued since the last reset.  It is a test and report
/// seam: batching the block makes it a function of the chunks, not of the rows.  It never touches the
/// device path and adds no kernel.
int ple_launch_count();
void ple_launch_reset();

}  // namespace hyper::qwen4
