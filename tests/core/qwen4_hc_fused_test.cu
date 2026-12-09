// tests/core/qwen4_hc_fused_test.cu - the two Q8_1-fused hyper-connection launches against the calls they replace.
//
// The decode read is launch-bound, so hc_mean_q8 folds the gated mean and h0's Q8_1 image into one launch, and
// hc_combine_norm_q8 folds the write-back, the next grouped RMS and xh's Q8_1 image into one.  The law here is
// total: every byte of every output must be the composed old calls' byte, not merely close.  A near-equal h0 or
// xh would hide a real defect, and a Q8_1 image that differs in one scale goes unnoticed until the GEMV reads it.
//
// So each case runs both sides on the same deterministic inputs and compares with memcmp:
//   hc_mean_q8              vs  hc_mean + native_quantize_q8_1(h0, n = e*rows)
//   hc_combine_norm_q8      vs  hc_combine + hc_norm + native_quantize_q8_1(xh, n = e*rows*hc)
// and it checks r, xh and h0 as well as the images.  The big-magnitude values in the inputs push one block's fp16
// sum past 65504, so the q8_1_finite clamp is exercised on both sides, not just the ordinary path.
//
// Needs a card; prints SKIP and returns 0 without one.  No model file, no driver beyond the CUDA runtime.
#include "hyper_connections/qwen4_hc.hpp"
#include "hyper/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

namespace q4 = hyper::qwen4;

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    std::printf("  %-92s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

/// A deterministic stream in the same style as tests/core/qwen4_hc_math_test.cpp: sine and cosine of the index,
/// no clock and no <random> distribution that could differ between standard libraries.  Every fourth element is a
/// large spike so a block's raw sum can pass the fp16 clamp, which is where a copied quantizer most often drifts.
float value_at(int i, float scale, float phase) {
    if ((i & 31) == 7) return 3.0e6f * scale;
    if ((i & 31) == 19) return -3.0e6f * scale;
    return scale * (0.5f * std::sin(0.37f * (float) i + phase) + 0.5f * std::cos(0.11f * (float) i - phase));
}

#define CUDA_TRY(what)                                                                                       \
    do {                                                                                                     \
        const cudaError_t e_ = cudaGetLastError();                                                           \
        if (e_ != cudaSuccess) {                                                                             \
            std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e_));                                     \
            return 1;                                                                                        \
        }                                                                                                    \
    } while (0)

bool same_bytes(const void* a, const void* b, std::size_t n) { return std::memcmp(a, b, n) == 0; }

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 0;
    }

    const int hc = 4, e = 2048, lr = 256;
    (void) lr;   // these two launches do not touch the rank; the shape is named because it is the decode shape
    const float eps = 1e-6f;
    const int q8_row = 36;   // one Q8_1 block: fp16 scale, fp16 sum, 32 int8 codes

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::printf("SKIP: no CUDA stream\n");
        return 0;
    }

    const int row_cases[] = {1, 2, 3, 8};
    for (const int rows : row_cases) {
        const int d = hc * e;
        const std::size_t n_act = (std::size_t) rows * d;
        const std::size_t n_h0 = (std::size_t) rows * e;
        const std::size_t q8_h0 = n_h0 / 32 * q8_row;
        const std::size_t q8_xh = n_act / 32 * q8_row;

        // Deterministic inputs, generated once and reused by both sides of every comparison.
        std::vector<float> gate(n_act), xh_in(n_act), h((std::size_t) rows * e), b((std::size_t) rows * hc),
            gamma(d);
        std::vector<float> r0(n_act), h0_old(n_h0), h0_new(n_h0);
        std::vector<unsigned char> q_h0_old(q8_h0), q_h0_new(q8_h0);
        std::vector<float> r_old(n_act), r_new(n_act), xh_old(n_act), xh_new(n_act);
        std::vector<unsigned char> q_xh_old(q8_xh), q_xh_new(q8_xh);

        for (std::size_t i = 0; i < n_act; ++i) {
            gate[i] = value_at((int) i, 1.3f, 0.2f);
            xh_in[i] = value_at((int) i, 1.1f, 1.7f);
            r0[i] = value_at((int) i, 0.9f, -0.4f);
        }
        for (std::size_t i = 0; i < h.size(); ++i) h[i] = value_at((int) i, 2.5f, 0.9f);
        for (std::size_t i = 0; i < b.size(); ++i) b[i] = value_at((int) i, 1.5f, -1.3f);
        for (int i = 0; i < d; ++i) gamma[i] = 1.f + 0.25f * std::sin(0.05f * (float) i);

        // ---- device buffers, one set for the composed path and one for the fused call -------------------
        float *gate_d = nullptr, *xh_in_d = nullptr, *h_d = nullptr, *b_d = nullptr, *gamma_d = nullptr;
        float *h0_old_d = nullptr, *h0_new_d = nullptr, *r_old_d = nullptr, *r_new_d = nullptr;
        float *xh_old_d = nullptr, *xh_new_d = nullptr;
        unsigned char *q_h0_old_d = nullptr, *q_h0_new_d = nullptr, *q_xh_old_d = nullptr, *q_xh_new_d = nullptr;

        cudaMalloc(&gate_d, n_act * sizeof(float));
        cudaMalloc(&xh_in_d, n_act * sizeof(float));
        cudaMalloc(&h_d, h.size() * sizeof(float));
        cudaMalloc(&b_d, b.size() * sizeof(float));
        cudaMalloc(&gamma_d, d * sizeof(float));
        cudaMalloc(&h0_old_d, n_h0 * sizeof(float));
        cudaMalloc(&h0_new_d, n_h0 * sizeof(float));
        cudaMalloc(&r_old_d, n_act * sizeof(float));
        cudaMalloc(&r_new_d, n_act * sizeof(float));
        cudaMalloc(&xh_old_d, n_act * sizeof(float));
        cudaMalloc(&xh_new_d, n_act * sizeof(float));
        cudaMalloc(&q_h0_old_d, q8_h0);
        cudaMalloc(&q_h0_new_d, q8_h0);
        cudaMalloc(&q_xh_old_d, q8_xh);
        cudaMalloc(&q_xh_new_d, q8_xh);
        CUDA_TRY("cudaMalloc");

        cudaMemcpyAsync(gate_d, gate.data(), n_act * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(xh_in_d, xh_in.data(), n_act * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(h_d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(b_d, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(gamma_d, gamma.data(), d * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(r_old_d, r0.data(), n_act * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(r_new_d, r0.data(), n_act * sizeof(float), cudaMemcpyHostToDevice, stream);
        CUDA_TRY("cudaMemcpyAsync");

        // Composed old path for hc_mean_q8: the mean, then a separate quantization of h0.
        q4::hc_mean(gate_d, xh_in_d, h0_old_d, hc, e, rows, (void*) stream);
        hyper::kernels::native_quantize_q8_1(h0_old_d, q_h0_old_d, e * rows, 1, (void*) stream);
        // Fused call under test.
        q4::hc_mean_q8(gate_d, xh_in_d, h0_new_d, q_h0_new_d, hc, e, rows, (void*) stream);
        CUDA_TRY("hc_mean_q8 launches");

        // Composed old path for hc_combine_norm_q8: write-back, norm, then a separate quantization of xh.
        q4::hc_combine(r_old_d, h_d, b_d, hc, e, rows, (void*) stream);
        q4::hc_norm(r_old_d, gamma_d, xh_old_d, hc, e, rows, eps, (void*) stream);
        hyper::kernels::native_quantize_q8_1(xh_old_d, q_xh_old_d, e * rows * hc, 1, (void*) stream);
        // Fused call under test.
        const bool launched = q4::hc_combine_norm_q8(r_new_d, h_d, b_d, gamma_d, xh_new_d, q_xh_new_d, hc, e, rows,
                                                     eps, (void*) stream);
        CUDA_TRY("hc_combine_norm_q8 launches");

        cudaMemcpyAsync(h0_old.data(), h0_old_d, n_h0 * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h0_new.data(), h0_new_d, n_h0 * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(r_old.data(), r_old_d, n_act * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(r_new.data(), r_new_d, n_act * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(xh_old.data(), xh_old_d, n_act * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(xh_new.data(), xh_new_d, n_act * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(q_h0_old.data(), q_h0_old_d, q8_h0, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(q_h0_new.data(), q_h0_new_d, q8_h0, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(q_xh_old.data(), q_xh_old_d, q8_xh, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(q_xh_new.data(), q_xh_new_d, q8_xh, cudaMemcpyDeviceToHost, stream);
        CUDA_TRY("cudaMemcpyAsync back");

        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            std::printf("FAIL: rows=%d: %s\n", rows, cudaGetErrorString(cudaGetLastError()));
            return 1;
        }

        char label[160];
        std::snprintf(label, sizeof(label), "rows=%d hc_mean_q8: h0 is hc_mean's bytes", rows);
        check(same_bytes(h0_old.data(), h0_new.data(), n_h0 * sizeof(float)), label);
        std::snprintf(label, sizeof(label), "rows=%d hc_mean_q8: h0 Q8_1 image is native_quantize_q8_1's bytes", rows);
        check(same_bytes(q_h0_old.data(), q_h0_new.data(), q8_h0), label);

        std::snprintf(label, sizeof(label), "rows=%d hc_combine_norm_q8: returns true", rows);
        check(launched, label);
        std::snprintf(label, sizeof(label), "rows=%d hc_combine_norm_q8: r is hc_combine's bytes", rows);
        check(same_bytes(r_old.data(), r_new.data(), n_act * sizeof(float)), label);
        std::snprintf(label, sizeof(label), "rows=%d hc_combine_norm_q8: xh is hc_norm's bytes", rows);
        check(same_bytes(xh_old.data(), xh_new.data(), n_act * sizeof(float)), label);
        std::snprintf(label, sizeof(label), "rows=%d hc_combine_norm_q8: xh Q8_1 image is native_quantize_q8_1's bytes",
                      rows);
        check(same_bytes(q_xh_old.data(), q_xh_new.data(), q8_xh), label);

        cudaFree(gate_d);
        cudaFree(xh_in_d);
        cudaFree(h_d);
        cudaFree(b_d);
        cudaFree(gamma_d);
        cudaFree(h0_old_d);
        cudaFree(h0_new_d);
        cudaFree(r_old_d);
        cudaFree(r_new_d);
        cudaFree(xh_old_d);
        cudaFree(xh_new_d);
        cudaFree(q_h0_old_d);
        cudaFree(q_h0_new_d);
        cudaFree(q_xh_old_d);
        cudaFree(q_xh_new_d);
        CUDA_TRY("cudaFree");
    }

    cudaStreamDestroy(stream);

    // ---- the fused read's own phases, on the card, at 1 row and at 8 rows --------------------------------------
    // hc_read_fused runs the grouped norm, the down GEMV, the epilogues, the up GEMV folded into the gated mean
    // and h0's Q8_1 image in three launches.  The two Q8_0 GEMVs are the engine's lin() arithmetic, which this
    // test does not link; tests/core/qwen4_hc_math_test.cpp holds the whole read to the chain through the
    // header's host twin.  What needs a card is the part unique to this launch: its xh must be hc_norm_q8's bytes
    // (the same 256-thread tree), and with zero Q8_0 weights every gate is sigmoid(0) = 0.5, so h0 must be the
    // MEAN of the four streams (0.5 * xh), not their sum -- and the Q8_1 image the up kernel writes must decode
    // back to that same h0.
    {
        const int fhc = 4, fe = 2048, flr = 256, flrs = flr + fhc, fd = fhc * fe;
        const float feps = 1e-6f;
        const std::size_t q8_blk = 36;
        const std::size_t q_h0 = (std::size_t) fe / 32 * q8_blk;
        const std::size_t q_xh = (std::size_t) fd / 32 * q8_blk;
        const std::size_t down_bytes = (std::size_t) flrs * (fd / 32) * 34;
        const std::size_t up_bytes = (std::size_t) fd * (flr / 32) * 34;

        const int sizes[2] = {1, 8};
        for (int si = 0; si < 2; ++si) {
            const int R = sizes[si];
            const std::size_t n_act = (std::size_t) R * fd;
            const std::size_t n_h0 = (std::size_t) R * fe;

            std::vector<float> resid(n_act), gamma(fd);
            for (std::size_t i = 0; i < n_act; ++i) resid[i] = value_at((int) i, 1.f, 0.2f);
            for (int i = 0; i < fd; ++i) gamma[i] = 1.f + 0.25f * std::sin(0.05f * (float) i);

            float *x_d = nullptr, *g_d = nullptr, *xh_f_d = nullptr, *lo_f_d = nullptr, *b_f_d = nullptr,
                *h0_f_d = nullptr, *xh_c_d = nullptr;
            unsigned char *qh0_f_d = nullptr, *qx_c_d = nullptr, *down_d = nullptr, *up_d = nullptr;
            cudaMalloc(&x_d, n_act * sizeof(float));
            cudaMalloc(&g_d, fd * sizeof(float));
            cudaMalloc(&xh_f_d, n_act * sizeof(float));
            cudaMalloc(&lo_f_d, (std::size_t) R * flr * sizeof(float));
            cudaMalloc(&b_f_d, (std::size_t) R * fhc * sizeof(float));
            cudaMalloc(&h0_f_d, n_h0 * sizeof(float));
            cudaMalloc(&xh_c_d, n_act * sizeof(float));
            cudaMalloc(&qh0_f_d, (std::size_t) R * q_h0);
            cudaMalloc(&qx_c_d, (std::size_t) R * q_xh);
            cudaMalloc(&down_d, down_bytes);
            cudaMalloc(&up_d, up_bytes);
            CUDA_TRY("fused-vs-chain cudaMalloc");

            cudaMemcpyAsync(x_d, resid.data(), n_act * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(g_d, gamma.data(), fd * sizeof(float), cudaMemcpyHostToDevice, stream);
            // Zero Q8_0 bytes: every block's fp16 scale is 0, so every dot is 0 and every gate is sigmoid(0) = 0.5.
            cudaMemsetAsync(down_d, 0, down_bytes, stream);
            cudaMemsetAsync(up_d, 0, up_bytes, stream);

            // The chain's own norm, which hc_read_fused must reproduce bit for bit.
            q4::hc_norm_q8(x_d, g_d, xh_c_d, qx_c_d, fhc, fe, R, feps, stream);
            // The fused read under test.
            q4::hc_read_fused(x_d, g_d, down_d, up_d, xh_f_d, lo_f_d, b_f_d, h0_f_d, qh0_f_d, fhc, fe, flrs, R,
                              feps, stream);
            CUDA_TRY("hc_read_fused launches");

            std::vector<float> xh_f(n_act), xh_c(n_act), h0_f(n_h0);
            std::vector<unsigned char> qh0_f((std::size_t) R * q_h0);
            cudaMemcpyAsync(xh_f.data(), xh_f_d, n_act * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(xh_c.data(), xh_c_d, n_act * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h0_f.data(), h0_f_d, n_h0 * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(qh0_f.data(), qh0_f_d, qh0_f.size(), cudaMemcpyDeviceToHost, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                std::printf("FAIL: rows=%d fused-vs-chain: %s\n", R, cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            char label[160];
            std::snprintf(label, sizeof(label), "rows=%d hc_read_fused: xh is hc_norm_q8's bytes", R);
            check(same_bytes(xh_c.data(), xh_f.data(), n_act * sizeof(float)), label);

            // Zero up weights: every gate is 0.5, so h0 = (1/4) * sum_s 0.5 * xh[s].  A sum instead of a mean
            // would double it, and a collapse to stream 0 would miss the other three.
            float mean_err = 0.f, mean_peak = 0.f;
            for (int t = 0; t < R; ++t)
                for (int i = 0; i < fe; ++i) {
                    float sum = 0.f;
                    for (int s = 0; s < fhc; ++s) sum += xh_f[(std::size_t) t * fd + s * fe + i];
                    const float want = 0.125f * sum;   // (1/4) * sigmoid(0) = 0.125, over the four streams
                    mean_err = std::fmax(mean_err, std::fabs(h0_f[(std::size_t) t * fe + i] - want));
                    mean_peak = std::fmax(mean_peak, std::fabs(want));
                }
            std::snprintf(label, sizeof(label),
                          "rows=%d hc_read_fused: zero gates give the mean over four (not the sum)", R);
            check(mean_err <= 1e-6f * (1.f + mean_peak), label);

            // The image is the warp quantizer applied to the h0 the same launch wrote, so decoding it through the
            // header's twin must give h0 back to within that block's own step.
            std::vector<float> h0_dec(n_h0, 0.f);
            q4::hc_q8_1_decode_ref(qh0_f.data(), (int) n_h0, h0_dec.data());
            float img_err = 0.f, img_peak = 0.f;
            for (std::size_t i = 0; i < n_h0; ++i) {
                img_err = std::fmax(img_err, std::fabs(h0_dec[i] - h0_f[i]));
                img_peak = std::fmax(img_peak, std::fabs(h0_f[i]));
            }
            std::snprintf(label, sizeof(label),
                          "rows=%d hc_read_fused: the h0 image decodes to the h0 it wrote", R);
            check(img_err <= 0.01f * (1.f + img_peak), label);

            cudaFree(x_d);
            cudaFree(g_d);
            cudaFree(xh_f_d);
            cudaFree(lo_f_d);
            cudaFree(b_f_d);
            cudaFree(h0_f_d);
            cudaFree(xh_c_d);
            cudaFree(qh0_f_d);
            cudaFree(qx_c_d);
            cudaFree(down_d);
            cudaFree(up_d);
            CUDA_TRY("fused-vs-chain cudaFree");
        }
    }

    // The prefill shape: many rows, each group a 256-channel block.  This is the case the ownership defect broke:
    // the kernel used to quantize from its group's base to the end of the row, so a block read channels that
    // another block had not written.  On this shape the wrong writes land after the owner's, so the image differs.
    {
        const int hc = 4, e = 4096, rows = 1024;
        const std::size_t n_act = (std::size_t) rows * hc * e;
        const std::size_t n_h0 = (std::size_t) rows * e;
        const std::size_t q8_h0 = n_h0 / 32 * 36;

        cudaStream_t s = nullptr;
        if (cudaStreamCreate(&s) != cudaSuccess) {
            std::printf("FAIL: prefill-shape case: no stream\n");
            return 1;
        }
        float *gate_d = nullptr, *xh_d = nullptr, *h0_old_d = nullptr, *h0_new_d = nullptr;
        unsigned char *q_old_d = nullptr, *q_new_d = nullptr;
        cudaMalloc(&gate_d, n_act * sizeof(float));
        cudaMalloc(&xh_d, n_act * sizeof(float));
        cudaMalloc(&h0_old_d, n_h0 * sizeof(float));
        cudaMalloc(&h0_new_d, n_h0 * sizeof(float));
        cudaMalloc(&q_old_d, q8_h0);
        cudaMalloc(&q_new_d, q8_h0);
        if (cudaGetLastError() != cudaSuccess) {
            std::printf("FAIL: prefill-shape case: cudaMalloc: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }

        // A small deterministic host buffer, copied to the device in slices; the full set would be 128 MiB of host
        // vectors for no extra coverage.
        std::vector<float> chunk((std::size_t) 1 << 20);
        for (std::size_t i = 0; i < chunk.size(); ++i) chunk[i] = value_at((int) (i & 0xFFFFu), 1.f, 0.3f);
        for (std::size_t off = 0; off < n_act; off += chunk.size()) {
            const std::size_t n = std::min(chunk.size(), n_act - off);
            cudaMemcpyAsync(gate_d + off, chunk.data(), n * sizeof(float), cudaMemcpyHostToDevice, s);
            for (std::size_t i = 0; i < n; ++i) chunk[i] = value_at((int) ((off + i) & 0xFFFFu), 1.4f, 2.1f);
            cudaMemcpyAsync(xh_d + off, chunk.data(), n * sizeof(float), cudaMemcpyHostToDevice, s);
        }

        q4::hc_mean(gate_d, xh_d, h0_old_d, hc, e, rows, (void*) s);
        hyper::kernels::native_quantize_q8_1(h0_old_d, q_old_d, e * rows, 1, (void*) s);
        q4::hc_mean_q8(gate_d, xh_d, h0_new_d, q_new_d, hc, e, rows, (void*) s);

        std::vector<float> h0_old(std::size_t(1) << 22), h0_new(std::size_t(1) << 22);
        std::vector<unsigned char> q_old(q8_h0), q_new(q8_h0);
        cudaMemcpyAsync(h0_old.data(), h0_old_d, n_h0 * sizeof(float), cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(h0_new.data(), h0_new_d, n_h0 * sizeof(float), cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(q_old.data(), q_old_d, q8_h0, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(q_new.data(), q_new_d, q8_h0, cudaMemcpyDeviceToHost, s);
        const cudaError_t e_ = cudaStreamSynchronize(s);
        if (e_ != cudaSuccess) {
            std::printf("FAIL: prefill-shape case: %s\n", cudaGetErrorString(e_));
            return 1;
        }
        check(same_bytes(h0_old.data(), h0_new.data(), n_h0 * sizeof(float)),
              "prefill shape rows=1024 e=4096 hc_mean_q8: h0 is hc_mean's bytes");
        check(same_bytes(q_old.data(), q_new.data(), q8_h0),
              "prefill shape rows=1024 e=4096 hc_mean_q8: image is native_quantize_q8_1's bytes");
        cudaFree(gate_d);
        cudaFree(xh_d);
        cudaFree(h0_old_d);
        cudaFree(h0_new_d);
        cudaFree(q_old_d);
        cudaFree(q_new_d);
        cudaStreamDestroy(s);
    }

    std::printf("qwen4_hc_fused_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
