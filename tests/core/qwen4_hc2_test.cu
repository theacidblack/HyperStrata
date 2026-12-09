// tests/core/qwen4_hc2_test.cu - Qwen4's two-launch hyper-connection read against the five-call path.
//
// This file owns one law: hc_read_fused2 (Launch A: norm, down GEMV, epilogues; Launch B: up GEMV, gated
// mean, optional write-back) produces exactly the bytes the five-call chain does, with and without the
// folded hc_combine.  The five-call chain is built here from the unit's own kernels plus a reference dot
// that transcribes native_mmvq's Q8_0 reduction order for one row (thread tid / 4 accumulates blocks
// tid / 4 + 32 i, warps 1..3 add to warp 0 in order, then the XOR butterfly).  That is the order the unit's
// lin() uses at decode, so the reference is the production arithmetic, not a plain sequential dot.
//
// The reference dot is validated twice before it is trusted: against a host double dot over the same
// dequantised Q8_0 weights and the same Q8_1 activation bytes, and (with the norm) against hc_read_fused,
// the older fused read, whose norm is the same 256-thread tree (xh must match bit for bit) and whose dot is
// a plain float dot (h0 must match only numerically).
//
// Standalone main(); no CMake registration.  Build and run on a CUDA machine, from dev/:
//   nvcc -std=c++17 -O2 -arch=sm_86 -I src/hyper tests/core/qwen4_hc2_test.cu \
//        src/hyper/arch/qwen4/hyper_connections/qwen4_hc2.cu src/hyper/arch/qwen4/hyper_connections/qwen4_hc.cu -o qwen4_hc2_test
//   ./qwen4_hc2_test
// Without a card it prints SKIP: no CUDA device and exits 0.
#include "hyper_connections/qwen4_hc2.hpp"
#include "hyper_connections/qwen4_hc.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace q4 = hyper::qwen4;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    std::printf("  %-72s %s\n", what, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

// ------------------------------------------------------------------ device buffers and host copies
template <class T>
struct DBuf {
    T* p = nullptr;
    explicit DBuf(size_t n) { cudaMalloc((void**) &p, n * sizeof(T)); }
    ~DBuf() { if (p) cudaFree(p); }
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
};

template <class T>
void to_dev(T* dst, const std::vector<T>& src) {
    cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice);
}
template <class T>
std::vector<T> to_host(const T* src, size_t n) {
    std::vector<T> v(n);
    cudaMemcpy(v.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
}

// ------------------------------------------------------------------ exact fp16 <-> f32 on the host
unsigned short f2h(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::uint32_t exp32 = (x >> 23) & 0xFFu;
    std::uint32_t mant = x & 0x7FFFFFu;
    if (exp32 == 0xFFu) return (unsigned short) (sign | 0x7C00u | (mant ? 0x200u : 0u));
    const int e = (int) exp32 - 127 + 15;
    if (e >= 31) return (unsigned short) (sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (unsigned short) sign;
        mant |= 0x800000u;
        const int shift = 14 - e;
        std::uint32_t h = mant >> shift;
        const std::uint32_t rem = mant & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (h & 1u))) ++h;
        return (unsigned short) (sign | h);
    }
    std::uint32_t h = ((std::uint32_t) e << 10) | (mant >> 13);
    const std::uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (unsigned short) (sign | h);
}

float h2f(unsigned short h) {
    const std::uint32_t sign = (std::uint32_t) (h & 0x8000u) << 16;
    const std::uint32_t ex = (h >> 10) & 0x1Fu;
    const std::uint32_t man = h & 0x3FFu;
    std::uint32_t out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            std::uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++s; }
            out = sign | ((std::uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

// ------------------------------------------------------------------ deterministic Q8_0 bytes
float rnd(std::uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return (float) ((s >> 8) & 0xFFFFFFu) / 16777216.f * 2.f - 1.f;
}

void quant_q8_0(const std::vector<float>& w, std::vector<unsigned char>& out) {
    const int blocks = (int) w.size() / 32;
    out.assign((size_t) blocks * 34, 0);
    for (int b = 0; b < blocks; ++b) {
        float mx = 0.f;
        for (int j = 0; j < 32; ++j) mx = std::fmax(mx, std::fabs(w[(size_t) b * 32 + j]));
        const float d = mx / 127.f;
        const unsigned short h = f2h(d);
        out[(size_t) b * 34] = (unsigned char) (h & 0xFFu);
        out[(size_t) b * 34 + 1] = (unsigned char) (h >> 8);
        for (int j = 0; j < 32; ++j) {
            int q = d > 0.f ? (int) std::lround(w[(size_t) b * 32 + j] / d) : 0;
            q = q > 127 ? 127 : q < -127 ? -127 : q;
            out[(size_t) b * 34 + 2 + j] = (unsigned char) (signed char) q;
        }
    }
}

// ------------------------------------------------------------------ the reference dot, native_mmvq order
__device__ __forceinline__ int t_load_int_b2(const void* ptr, int i32) {
    const unsigned short* x = (const unsigned short*) ptr;
    int v = x[2 * i32];
    v |= x[2 * i32 + 1] << 16;
    return v;
}
__device__ __forceinline__ int t_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int s = c;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        s += (int) (signed char) ((a >> (8 * j)) & 0xFF) * (int) (signed char) ((b >> (8 * j)) & 0xFF);
    return s;
#endif
}
__device__ __forceinline__ float t_block_dot(const unsigned char* row, const unsigned char* act, int kqs) {
    const int v0 = t_load_int_b2(row + 2, kqs + 0);
    const int v1 = t_load_int_b2(row + 2, kqs + 1);
    const int u0 = reinterpret_cast<const int*>(act + 4)[kqs + 0];
    const int u1 = reinterpret_cast<const int*>(act + 4)[kqs + 1];
    int sumi = 0;
    sumi = t_dp4a(v0, u0, sumi);
    sumi = t_dp4a(v1, u1, sumi);
    const float d0 = __half2float(*(const __half*) row);
    const float d1 = __low2float(*(const __half2*) act);
    return d0 * d1 * (float) sumi;
}

/// One output row of a Q8_0 matrix against one Q8_1 activation image, native_mmvq's
/// native_small_mmvq_kernel<Q80Block, 8, false> for a single column: 128 threads, 32 blocks in a stride.
__global__ void ref_dot_kernel(const unsigned char* __restrict__ w, const unsigned char* __restrict__ xq,
                               float* __restrict__ y, int n_in, int n_out) {
    const int row = blockIdx.x;
    const int tid = (int) threadIdx.x;                 // 0..127
    const int blocks_per_row = n_in >> 5;
    const int p = tid >> 2;
    const int kqs = 2 * (tid & 3);
    const unsigned char* wr = w + (size_t) row * blocks_per_row * 34;
    float acc = 0.f;
    for (int kbx = p; kbx < blocks_per_row; kbx += 32)
        acc += t_block_dot(wr + (size_t) kbx * 34, xq + (size_t) kbx * 36, kqs);

    __shared__ float partial[3][32];
    const int warp = tid >> 5, lane = tid & 31;
    if (warp > 0) partial[warp - 1][lane] = acc;
    __syncthreads();
    if (warp > 0) return;
    float v = acc;
    for (int l = 0; l < 3; ++l) v += partial[l][lane];
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0 && row < n_out) y[row] = v;
}

// ------------------------------------------------------------------ byte comparison
bool same_bytes(const std::vector<float>& a, const std::vector<float>& b, const char* what) {
    if (a.size() != b.size()) {
        std::printf("  %-72s FAIL (size %zu vs %zu)\n", what, a.size(), b.size());
        ++g_checks;
        ++g_fail;
        return false;
    }
    const unsigned char* pa = (const unsigned char*) a.data();
    const unsigned char* pb = (const unsigned char*) b.data();
    if (std::memcmp(pa, pb, a.size() * 4) == 0) {
        ++g_checks;
        std::printf("  %-72s PASS\n", what);
        return true;
    }
    size_t at = 0;
    while (at < a.size() * 4 && pa[at] == pb[at]) ++at;
    std::printf("  %-72s FAIL (first byte %zu of %zu: %.9g vs %.9g)\n", what, at, a.size() * 4,
                a[at / 4], b[at / 4]);
    ++g_checks;
    ++g_fail;
    return false;
}

bool near_vec(const std::vector<float>& a, const std::vector<float>& b, float tol) {
    if (a.size() != b.size()) return false;
    float err = 0.f, peak = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        err = std::fmax(err, std::fabs(a[i] - b[i]));
        peak = std::fmax(peak, std::fabs(b[i]));
    }
    return err <= tol * (1.f + peak);
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 0;
    }

    const int hc = 4, e = 2048, lr = 256, lr_stored = lr + hc;
    const int d = hc * e;
    const float eps = 1e-6f;
    const size_t down_vals = (size_t) lr_stored * d;
    const size_t up_vals = (size_t) d * lr;

    // Weights: deterministic, then the Q8_0 bytes the kernel reads and the same bytes dequantised on the host.
    std::vector<float> wdown(down_vals), wup(up_vals);
    std::uint32_t seed = 12345u;
    for (size_t i = 0; i < down_vals; ++i) wdown[i] = 0.05f * rnd(seed);
    for (size_t i = 0; i < up_vals; ++i) wup[i] = 0.05f * rnd(seed);
    std::vector<unsigned char> down_bytes, up_bytes;
    quant_q8_0(wdown, down_bytes);
    quant_q8_0(wup, up_bytes);

    std::vector<float> gamma((size_t) d);
    for (int s = 0; s < hc; ++s)
        for (int i = 0; i < e; ++i) gamma[(size_t) s * e + i] = 0.9f + 0.2f * rnd(seed);

    DBuf<unsigned char> d_down(down_bytes.size()), d_up(up_bytes.size());
    to_dev(d_down.p, down_bytes);
    to_dev(d_up.p, up_bytes);
    DBuf<float> d_gamma((size_t) d);
    to_dev(d_gamma.p, gamma);

    // ---- capability: only the pinned shape is served; everything else must fall back.
    std::printf("capability:\n");
    check(q4::hc2_matches(4, 2048, 256), "hc2_matches accepts hc 4, e 2048, lr 256");
    check(!q4::hc2_matches(4, 1024, 256), "hc2_matches refuses e != 2048");
    check(!q4::hc2_matches(8, 2048, 256), "hc2_matches refuses hc != 4");
    check(!q4::hc2_matches(4, 2048, 128), "hc2_matches refuses lr != 256");
    check(!q4::hc_read_fused2(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 4, 1024,
                              1028, 1, eps, nullptr, nullptr, nullptr, nullptr),
          "hc_read_fused2 refuses a shape it cannot serve without touching an output");

    const int sizes[4] = {1, 2, 3, 8};
    for (int si = 0; si < 4; ++si) {
        const int R = sizes[si];
        std::printf("rows %d:\n", R);

        std::vector<float> x((size_t) R * d);
        for (int t = 0; t < R; ++t)
            for (int s = 0; s < hc; ++s)
                for (int i = 0; i < e; ++i)
                    x[(size_t) t * d + s * e + i] = 0.5f * rnd(seed);
        DBuf<float> d_x((size_t) R * d);
        to_dev(d_x.p, x);

        const size_t qx_blocks = (size_t) d / 32, lq_blocks = (size_t) lr / 32;
        DBuf<float> d_xh_ref((size_t) R * d), d_lo_ref((size_t) R * lr), d_b_ref((size_t) R * hc);
        DBuf<float> d_u((size_t) R * lr_stored), d_gate((size_t) R * d), d_h0_ref((size_t) R * e);
        DBuf<unsigned char> d_qx((size_t) R * qx_blocks * 36), d_lq((size_t) R * lq_blocks * 36);

        // The five-call path: hc_norm_q8, the Q8_0 down dot, hc_pre_q8, the Q8_0 up dot, hc_mean.
        q4::hc_norm_q8(d_x.p, d_gamma.p, d_xh_ref.p, d_qx.p, hc, e, R, eps, nullptr);
        for (int t = 0; t < R; ++t)
            ref_dot_kernel<<<lr_stored, 128>>>(d_down.p, d_qx.p + (size_t) t * qx_blocks * 36,
                                               d_u.p + (size_t) t * lr_stored, d, lr_stored);
        q4::hc_pre_q8(d_u.p, d_lo_ref.p, d_b_ref.p, d_lq.p, hc, lr, lr_stored, R, nullptr);
        for (int t = 0; t < R; ++t)
            ref_dot_kernel<<<d, 128>>>(d_up.p, d_lq.p + (size_t) t * lq_blocks * 36,
                                       d_gate.p + (size_t) t * d, lr, d);
        q4::hc_mean(d_gate.p, d_xh_ref.p, d_h0_ref.p, hc, e, R, nullptr);
        cudaDeviceSynchronize();

        // ---- without apply: every output is the five-call path's bytes.
        DBuf<float> d_xh2((size_t) R * d), d_lo2((size_t) R * lr), d_b2((size_t) R * hc), d_h02((size_t) R * e);
        const bool ran = q4::hc_read_fused2(d_x.p, d_gamma.p, d_down.p, d_up.p, d_xh2.p, d_lo2.p, d_b2.p,
                                            d_h02.p, hc, e, lr_stored, R, eps, nullptr, nullptr, nullptr,
                                            nullptr);
        cudaDeviceSynchronize();
        char label[128];
        std::snprintf(label, sizeof label, "rows %d: fused2 ran", R);
        check(ran, label);
        {
            // hc_read_fused is the older fused read: the same norm (xh bit for bit), a plain float dot (h0 only
            // numerically).  This is the reference dots' sanity check; it is not the equality law above.
            DBuf<float> d_xhf((size_t) R * d), d_lof((size_t) R * lr), d_bf((size_t) R * hc),
                d_h0f((size_t) R * e);
            q4::hc_read_fused(d_x.p, d_gamma.p, d_down.p, d_up.p, d_xhf.p, d_lof.p, d_bf.p, d_h0f.p, nullptr, hc, e,
                              lr_stored, R, eps, nullptr);
            cudaDeviceSynchronize();
            const bool norm_ok = same_bytes(to_host(d_xhf.p, (size_t) R * d), to_host(d_xh_ref.p, (size_t) R * d),
                                            "oracle: hc_read_fused's norm equals the reference norm");
            const bool h0_ok = near_vec(to_host(d_h0f.p, (size_t) R * e), to_host(d_h0_ref.p, (size_t) R * e),
                                        5e-2f);
            std::snprintf(label, sizeof label, "oracle: hc_read_fused h0 is the reference h0 within 5e-2");
            check(norm_ok && h0_ok, label);
        }
        {
            std::snprintf(label, sizeof label, "rows %d: xh is the five-call path's bytes", R);
            same_bytes(to_host(d_xh2.p, (size_t) R * d), to_host(d_xh_ref.p, (size_t) R * d), label);
            std::snprintf(label, sizeof label, "rows %d: lo is the five-call path's bytes", R);
            same_bytes(to_host(d_lo2.p, (size_t) R * lr), to_host(d_lo_ref.p, (size_t) R * lr), label);
            std::snprintf(label, sizeof label, "rows %d: b is the five-call path's bytes", R);
            same_bytes(to_host(d_b2.p, (size_t) R * hc), to_host(d_b_ref.p, (size_t) R * hc), label);
            std::snprintf(label, sizeof label, "rows %d: h0 is the five-call path's bytes", R);
            same_bytes(to_host(d_h02.p, (size_t) R * e), to_host(d_h0_ref.p, (size_t) R * e), label);
        }

        // ---- with apply: the same read plus hc_combine's write-back, folded into Launch B.
        std::vector<float> r0((size_t) R * d), hprev((size_t) R * e), bprev((size_t) R * hc);
        for (size_t i = 0; i < r0.size(); ++i) r0[i] = 0.2f * rnd(seed);
        for (size_t i = 0; i < hprev.size(); ++i) hprev[i] = 0.1f * rnd(seed);
        for (size_t i = 0; i < bprev.size(); ++i) bprev[i] = 1.f + 0.3f * rnd(seed);
        DBuf<float> d_r_ref((size_t) R * d), d_hprev((size_t) R * e), d_bprev((size_t) R * hc);
        to_dev(d_r_ref.p, r0);
        to_dev(d_hprev.p, hprev);
        to_dev(d_bprev.p, bprev);
        q4::hc_combine(d_r_ref.p, d_hprev.p, d_bprev.p, hc, e, R, nullptr);
        cudaDeviceSynchronize();

        DBuf<float> d_xh3((size_t) R * d), d_lo3((size_t) R * lr), d_b3((size_t) R * hc), d_h03((size_t) R * e);
        DBuf<float> d_r2((size_t) R * d);
        cudaMemcpy(d_r2.p, r0.data(), r0.size() * sizeof(float), cudaMemcpyHostToDevice);
        q4::hc_read_fused2(d_x.p, d_gamma.p, d_down.p, d_up.p, d_xh3.p, d_lo3.p, d_b3.p, d_h03.p, hc, e,
                           lr_stored, R, eps, nullptr, d_r2.p, d_hprev.p, d_bprev.p);
        cudaDeviceSynchronize();
        std::snprintf(label, sizeof label, "rows %d apply: r is hc_combine's bytes", R);
        same_bytes(to_host(d_r2.p, (size_t) R * d), to_host(d_r_ref.p, (size_t) R * d), label);
        std::snprintf(label, sizeof label, "rows %d apply: h0 is the five-call path's bytes", R);
        same_bytes(to_host(d_h03.p, (size_t) R * e), to_host(d_h0_ref.p, (size_t) R * e), label);
    }

    // ---- the reference dot itself, against a host double dot over the same bytes (row 0 of the down matrix).
    {
        const int R = 1;
        std::vector<float> x((size_t) d);
        for (int i = 0; i < d; ++i) x[(size_t) i] = 0.5f * rnd(seed);
        DBuf<float> d_x((size_t) d), d_xh((size_t) d), d_u((size_t) lr_stored);
        const size_t qx_blocks = (size_t) d / 32;
        DBuf<unsigned char> d_qx(qx_blocks * 36);
        to_dev(d_x.p, x);
        q4::hc_norm_q8(d_x.p, d_gamma.p, d_xh.p, d_qx.p, hc, e, R, eps, nullptr);
        ref_dot_kernel<<<lr_stored, 128>>>(d_down.p, d_qx.p, d_u.p, d, lr_stored);
        cudaDeviceSynchronize();
        const std::vector<float> u = to_host(d_u.p, (size_t) lr_stored);
        const std::vector<unsigned char> qx = to_host(d_qx.p, qx_blocks * 36);
        bool ok = true;
        float peak = 0.f;
        for (int k = 0; k < lr_stored && ok; ++k) {
            double sum = 0.0;
            for (int b = 0; b < (int) qx_blocks; ++b) {
                const unsigned char* wb = down_bytes.data() + ((size_t) k * qx_blocks + b) * 34;
                const float dw = h2f((unsigned short) (wb[0] | (unsigned short) (wb[1] << 8)));
                const unsigned char* ab = qx.data() + (size_t) b * 36;
                const float da = h2f((unsigned short) (ab[0] | (unsigned short) (ab[1] << 8)));
                for (int j = 0; j < 32; ++j) {
                    const float wv = (float) (signed char) wb[2 + j] * dw;
                    const float av = (float) (signed char) ab[4 + j] * da;
                    sum += (double) wv * (double) av;
                }
            }
            peak = std::fmax(peak, (float) std::fabs(sum));
            if (std::fabs((double) u[k] - sum) > 1e-4 * (1.0 + std::fabs(sum))) ok = false;
        }
        (void) peak;
        check(ok, "oracle: the reference dot equals a host double dot over the same Q8_0/Q8_1 bytes");
    }

    std::printf("qwen4_hc2_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
