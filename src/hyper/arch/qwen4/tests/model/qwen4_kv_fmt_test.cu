// src/hyper/arch/qwen4/tests/model/qwen4_kv_fmt_test.cu - Qwen4's three KV cache lanes are real: the same K/V written with the
// engine's own stores into q4_0, q8_0 and fp16, then read back through attend() the way Qwen4::attn() calls it
// (16 heads of 256 values on 2 key heads, scale 1/16).
//
//   1. round trip: the bytes each store wrote are dequantized on the host with the documented layouts, and
//      attend() runs on each format.  Every lane is compared with the host reference of its own cache's bytes,
//      so a lane that silently read q4_0 while the cache held q8_0 or fp16 fails by an order 1 margin, not a
//      tolerance.  The cache round trip's max absolute (and relative) error per format is printed.
//   2. same output over a 2048-token synthetic context (Qwen4 stays on the dense path up to 2048): the last
//      token's attention output in all three formats
//      is put through one double softmax; the top-1 choice must agree and the largest probability delta is
//      reported.
//
// Needs a card; exits 77 without one, as the other card tests do.  Not in the fast lane.

#include "strata/hyper/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qwen4_kv_fmt_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, sizeof(T) * (n ? n : 1)), "cudaMalloc");
    ck(cudaMemset(p, 0, sizeof(T) * (n ? n : 1)), "cudaMemset");
    return p;
}

// IEEE half -> float on the host, from the bits: the test must not depend on a half type in host code.
float h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu, bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            int shift = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++shift;
            }
            m &= 0x3ffu;
            bits = s | ((uint32_t) (113 - shift) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e - 15u + 127u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

int fails = 0;

void report(const char* fmt, const char* what, double worst, double tol) {
    const bool ok = worst <= tol;
    std::printf("  %-5s %-38s worst |diff| %9.3e  tol %8.1e  %s\n", fmt, what, worst, tol, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

std::vector<double> deq_f16(const uint16_t* c, int rows, int width) {
    std::vector<double> out((size_t) rows * width);
    for (size_t i = 0; i < out.size(); ++i) out[i] = (double) h2f(c[i]);
    return out;
}

std::vector<double> deq_q8(const int8_t* codes, const uint16_t* scales, int rows, int width) {
    std::vector<double> out((size_t) rows * width);
    const int nb = width / 32;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < width; ++i)
            out[(size_t) r * width + i] =
                (double) codes[(size_t) r * width + i] * (double) h2f(scales[(size_t) r * nb + i / 32]);
    return out;
}

std::vector<double> deq_q4(const uint8_t* quants, const uint16_t* scales, int rows, int width) {
    std::vector<double> out((size_t) rows * width);
    const int nb = width / 32, half = width / 2;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < width; ++i) {
            const int b = i / 32;
            const uint8_t byte = quants[(size_t) r * half + (size_t) b * 16 + (size_t) (i & 15)];
            const int nib = (i & 16) ? (byte >> 4) : (byte & 15);
            out[(size_t) r * width + i] = (double) (nib - 8) * (double) h2f(scales[(size_t) r * nb + b]);
        }
    return out;
}

double worst_abs(const std::vector<double>& a, const std::vector<double>& b) {
    double w = 0.0;
    for (size_t i = 0; i < a.size(); ++i) w = std::max(w, std::fabs(a[i] - b[i]));
    return w;
}

// RMS error over the RMS of the source values: one stable relative figure, not dominated by near-zero entries.
double rms_rel(const std::vector<double>& a, const std::vector<double>& b) {
    double e = 0.0, s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        e += d * d;
        s += a[i] * a[i];
    }
    return s > 0.0 ? std::sqrt(e / s) : 0.0;
}

std::vector<double> widen(const std::vector<float>& x) { return std::vector<double>(x.begin(), x.end()); }

// One causal attention in double over the cache's dequantized bytes.  q: rows * n_head * dim.
std::vector<double> ref_attend(const std::vector<float>& q, const std::vector<double>& k,
                               const std::vector<double>& v, int64_t pos, int rows, int dim, int n_head, int n_kv,
                               float scale) {
    const int per = n_head / n_kv, width = n_kv * dim;
    std::vector<double> out((size_t) rows * n_head * dim);
    for (int t = 0; t < rows; ++t) {
        const int64_t p = pos + t;
        for (int h = 0; h < n_head; ++h) {
            const int g = h / per;
            const float* qh = q.data() + ((size_t) t * n_head + h) * dim;
            std::vector<double> s((size_t) p + 1);
            double mx = 0.0;
            for (int64_t key = 0; key <= p; ++key) {
                double d = 0.0;
                const double* kh = k.data() + (size_t) key * width + (size_t) g * dim;
                for (int i = 0; i < dim; ++i) d += (double) qh[i] * (double) scale * kh[i];
                s[(size_t) key] = d;
                mx = std::max(mx, d);
            }
            double denom = 0.0;
            for (int64_t key = 0; key <= p; ++key) denom += std::exp(s[(size_t) key] - mx);
            double* oh = out.data() + ((size_t) t * n_head + h) * dim;
            for (int64_t key = 0; key <= p; ++key) {
                const double w = std::exp(s[(size_t) key] - mx) / denom;
                const double* vh = v.data() + (size_t) key * width + (size_t) g * dim;
                for (int i = 0; i < dim; ++i) oh[i] += w * vh[i];
            }
        }
    }
    return out;
}

struct Caches {
    uint16_t* kf16 = nullptr;
    uint16_t* vf16 = nullptr;
    int8_t* kq8 = nullptr;
    int8_t* vq8 = nullptr;
    uint16_t* kq8s = nullptr;
    uint16_t* vq8s = nullptr;
    uint8_t* kq4 = nullptr;
    uint8_t* vq4 = nullptr;
    uint16_t* kq4s = nullptr;
    uint16_t* vq4s = nullptr;
};

// Allocate each format's cache for `rows` rows of `width` values and fill it with the engine's stores.
Caches make_caches(const float* dk, const float* dv, int rows, int width) {
    const int nb = width / 32;
    Caches c;
    c.kf16 = dev<uint16_t>((size_t) rows * width);
    c.vf16 = dev<uint16_t>((size_t) rows * width);
    store_f16(dk, c.kf16, width, 0, rows, nullptr);
    store_f16(dv, c.vf16, width, 0, rows, nullptr);

    c.kq8 = dev<int8_t>((size_t) rows * width);
    c.vq8 = dev<int8_t>((size_t) rows * width);
    c.kq8s = dev<uint16_t>((size_t) rows * nb);
    c.vq8s = dev<uint16_t>((size_t) rows * nb);
    store_q8(dk, c.kq8, c.kq8s, width, 0, rows, nullptr);
    store_q8(dv, c.vq8, c.vq8s, width, 0, rows, nullptr);

    c.kq4 = dev<uint8_t>((size_t) rows * width / 2);
    c.vq4 = dev<uint8_t>((size_t) rows * width / 2);
    c.kq4s = dev<uint16_t>((size_t) rows * nb);
    c.vq4s = dev<uint16_t>((size_t) rows * nb);
    store_q4(dk, c.kq4, c.kq4s, width, 0, rows, nullptr);
    store_q4(dv, c.vq4, c.vq4s, width, 0, rows, nullptr);
    ck(cudaDeviceSynchronize(), "stores");
    return c;
}

void free_caches(Caches& c) {
    cudaFree(c.kf16);
    cudaFree(c.vf16);
    cudaFree(c.kq8);
    cudaFree(c.vq8);
    cudaFree(c.kq8s);
    cudaFree(c.vq8s);
    cudaFree(c.kq4);
    cudaFree(c.vq4);
    cudaFree(c.kq4s);
    cudaFree(c.vq4s);
    c = {};
}

// Download the three caches' bytes and dequantize them with the documented layouts.
void read_back(const Caches& c, int rows, int width, std::vector<double>& k16, std::vector<double>& v16,
               std::vector<double>& k8, std::vector<double>& v8, std::vector<double>& k4, std::vector<double>& v4) {
    const int nb = width / 32;
    std::vector<uint16_t> hf16((size_t) rows * width), hvf16((size_t) rows * width);
    std::vector<int8_t> hq8((size_t) rows * width), hvq8((size_t) rows * width);
    std::vector<uint16_t> hq8s((size_t) rows * nb), hvq8s((size_t) rows * nb);
    std::vector<uint8_t> hq4((size_t) rows * width / 2), hvq4((size_t) rows * width / 2);
    std::vector<uint16_t> hq4s((size_t) rows * nb), hvq4s((size_t) rows * nb);
    ck(cudaMemcpy(hf16.data(), c.kf16, sizeof(uint16_t) * hf16.size(), cudaMemcpyDeviceToHost), "kf16");
    ck(cudaMemcpy(hvf16.data(), c.vf16, sizeof(uint16_t) * hvf16.size(), cudaMemcpyDeviceToHost), "vf16");
    ck(cudaMemcpy(hq8.data(), c.kq8, sizeof(int8_t) * hq8.size(), cudaMemcpyDeviceToHost), "kq8");
    ck(cudaMemcpy(hvq8.data(), c.vq8, sizeof(int8_t) * hvq8.size(), cudaMemcpyDeviceToHost), "vq8");
    ck(cudaMemcpy(hq8s.data(), c.kq8s, sizeof(uint16_t) * hq8s.size(), cudaMemcpyDeviceToHost), "kq8s");
    ck(cudaMemcpy(hvq8s.data(), c.vq8s, sizeof(uint16_t) * hvq8s.size(), cudaMemcpyDeviceToHost), "vq8s");
    ck(cudaMemcpy(hq4.data(), c.kq4, sizeof(uint8_t) * hq4.size(), cudaMemcpyDeviceToHost), "kq4");
    ck(cudaMemcpy(hvq4.data(), c.vq4, sizeof(uint8_t) * hvq4.size(), cudaMemcpyDeviceToHost), "vq4");
    ck(cudaMemcpy(hq4s.data(), c.kq4s, sizeof(uint16_t) * hq4s.size(), cudaMemcpyDeviceToHost), "kq4s");
    ck(cudaMemcpy(hvq4s.data(), c.vq4s, sizeof(uint16_t) * hvq4s.size(), cudaMemcpyDeviceToHost), "vq4s");
    k16 = deq_f16(hf16.data(), rows, width);
    v16 = deq_f16(hvf16.data(), rows, width);
    k8 = deq_q8(hq8.data(), hq8s.data(), rows, width);
    v8 = deq_q8(hvq8.data(), hvq8s.data(), rows, width);
    k4 = deq_q4(hq4.data(), hq4s.data(), rows, width);
    v4 = deq_q4(hvq4.data(), hvq4s.data(), rows, width);
}

// attend() on one format: the pointers Qwen4::attn() hands it for that kv_format.
std::vector<float> run_lane(const Caches& c, const float* dq, int64_t pos, int rows, float* dscore, float* dout,
                            int dim, int n_head, int n_kv, float scale, int which) {
    if (which == 0) {
        attend(dq, c.kf16, c.vf16, pos, rows, dscore, 1, dout, dim, n_head, n_kv, scale, nullptr);
    } else if (which == 1) {
        attend(dq, nullptr, nullptr, pos, rows, dscore, 1, dout, dim, n_head, n_kv, scale, nullptr, 0, 0, false,
               nullptr, 0, 0, Kvq8{c.kq8, c.kq8s}, Kvq8{c.vq8, c.vq8s});
    } else {
        attend(dq, nullptr, nullptr, pos, rows, dscore, 1, dout, dim, n_head, n_kv, scale, nullptr, 0, 0, false,
               nullptr, 0, 0, Kvq8{}, Kvq8{}, nullptr, 0, Kvq4{c.kq4, c.kq4s}, Kvq4{c.vq4, c.vq4s});
    }
    ck(cudaGetLastError(), "attend");
    ck(cudaDeviceSynchronize(), "attend");
    std::vector<float> ho((size_t) rows * n_head * dim);
    ck(cudaMemcpy(ho.data(), dout, sizeof(float) * ho.size(), cudaMemcpyDeviceToHost), "out");
    return ho;
}

// A double softmax over the output, and its top choice and probabilities.
void softmax_top(const std::vector<float>& out, int& top, std::vector<double>& p) {
    double mx = -1e300;
    for (float x : out) mx = std::max(mx, (double) x);
    p.assign(out.size(), 0.0);
    double denom = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        p[i] = std::exp((double) out[i] - mx);
        denom += p[i];
    }
    top = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        p[i] /= denom;
        if (out[i] > out[(size_t) top]) top = (int) i;
    }
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("qwen4_kv_fmt_test: no CUDA device, skipped\n");
        return 77;
    }

    // Qwen4's attention: 16 heads of 256 values on 2 KV heads, scale 1/16 (qwen4.cpp's attn_scale_).
    const int dim = 256, n_head = 16, n_kv = 2;
    const int width = n_kv * dim;
    const float scale = 1.0f / 16.0f;
    std::printf("qwen4_kv_fmt_test: %d heads of %d on %d KV heads, scale %.4f\n", n_head, dim, n_kv, (double) scale);

    std::mt19937 g(20261204u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // ---- 1. Round trip on 64 keys: store, dequantize the bytes, attend, compare with each cache's own reference.
    {
        const int keys = 64, rows = 1;
        const int64_t pos = keys - rows;
        std::vector<float> q((size_t) rows * n_head * dim), ksrc((size_t) keys * width), vsrc((size_t) keys * width);
        for (auto& x : q) x = nd(g);
        for (auto& x : ksrc) x = nd(g);
        for (auto& x : vsrc) x = nd(g);

        float* dq = dev<float>(q.size());
        float* dk = dev<float>(ksrc.size());
        float* dv = dev<float>(vsrc.size());
        float* dscore = dev<float>((size_t) rows * n_head * (pos + rows));
        float* dout = dev<float>((size_t) rows * n_head * dim);
        ck(cudaMemcpy(dq, q.data(), sizeof(float) * q.size(), cudaMemcpyHostToDevice), "q");
        ck(cudaMemcpy(dk, ksrc.data(), sizeof(float) * ksrc.size(), cudaMemcpyHostToDevice), "K");
        ck(cudaMemcpy(dv, vsrc.data(), sizeof(float) * vsrc.size(), cudaMemcpyHostToDevice), "V");

        Caches c = make_caches(dk, dv, keys, width);
        std::vector<double> k16, v16, k8, v8, k4, v4;
        read_back(c, keys, width, k16, v16, k8, v8, k4, v4);

        const auto src_k = widen(ksrc), src_v = widen(vsrc);
        const auto abs3 = [&](const std::vector<double>& a, const std::vector<double>& b) {
            return std::max(worst_abs(a, src_k), worst_abs(b, src_v));
        };
        const auto rel3 = [&](const std::vector<double>& a, const std::vector<double>& b) {
            return std::max(rms_rel(a, src_k), rms_rel(b, src_v));
        };
        std::printf("  cache round trip, K+V over %d keys:\n", keys);
        std::printf("    fp16  max abs %.3e  rms rel %.3e\n", abs3(k16, v16), rel3(k16, v16));
        std::printf("    q8_0  max abs %.3e  rms rel %.3e\n", abs3(k8, v8), rel3(k8, v8));
        std::printf("    q4_0  max abs %.3e  rms rel %.3e\n", abs3(k4, v4), rel3(k4, v4));
        std::printf("    values: K and V; relative is sqrt(mean err^2 / mean x^2)\n");

        const auto r16 = ref_attend(q, k16, v16, pos, rows, dim, n_head, n_kv, scale);
        const auto r8 = ref_attend(q, k8, v8, pos, rows, dim, n_head, n_kv, scale);
        const auto r4 = ref_attend(q, k4, v4, pos, rows, dim, n_head, n_kv, scale);
        const auto o16 = run_lane(c, dq, pos, rows, dscore, dout, dim, n_head, n_kv, scale, 0);
        const auto o8 = run_lane(c, dq, pos, rows, dscore, dout, dim, n_head, n_kv, scale, 1);
        const auto o4 = run_lane(c, dq, pos, rows, dscore, dout, dim, n_head, n_kv, scale, 2);

        report("fp16", "lane vs host ref of its own bytes", worst_abs(widen(o16), r16), 1e-3);
        report("q8_0", "lane vs host ref of its own bytes", worst_abs(widen(o8), r8), 1e-3);
        report("q4_0", "lane vs host ref of its own bytes", worst_abs(widen(o4), r4), 2e-3);

        // The quantized lanes against fp16: the bound is the host spread of the caches plus the kernel's float error.
        report("q8_0", "lane vs fp16 lane (ref spread + 2e-3)", worst_abs(widen(o8), widen(o16)),
               std::max(worst_abs(k8, k16), worst_abs(v8, v16)) + 2e-3);
        report("q4_0", "lane vs fp16 lane (ref spread + 2e-3)", worst_abs(widen(o4), widen(o16)),
               std::max(worst_abs(k4, k16), worst_abs(v4, v16)) + 2e-3);

        cudaFree(dq);
        cudaFree(dk);
        cudaFree(dv);
        cudaFree(dscore);
        cudaFree(dout);
        free_caches(c);
    }

    // ---- 2. Same output over a 2048-token context: one softmax, top-1 must agree across the three formats.
    {
        const int keys = 2048, rows = 1;
        const int64_t pos = keys - rows;
        std::vector<float> q((size_t) rows * n_head * dim), ksrc((size_t) keys * width), vsrc((size_t) keys * width);
        for (auto& x : q) x = 2.0f * nd(g);
        for (auto& x : ksrc) x = nd(g);
        for (auto& x : vsrc) x = nd(g);

        float* dq = dev<float>(q.size());
        float* dk = dev<float>(ksrc.size());
        float* dv = dev<float>(vsrc.size());
        float* dscore = dev<float>((size_t) rows * n_head * (pos + rows));
        float* dout = dev<float>((size_t) rows * n_head * dim);
        ck(cudaMemcpy(dq, q.data(), sizeof(float) * q.size(), cudaMemcpyHostToDevice), "q");
        ck(cudaMemcpy(dk, ksrc.data(), sizeof(float) * ksrc.size(), cudaMemcpyHostToDevice), "K");
        ck(cudaMemcpy(dv, vsrc.data(), sizeof(float) * vsrc.size(), cudaMemcpyHostToDevice), "V");

        Caches c = make_caches(dk, dv, keys, width);
        const auto o16 = run_lane(c, dq, pos, rows, dscore, dout, dim, n_head, n_kv, scale, 0);
        const auto o8 = run_lane(c, dq, pos, rows, dscore, dout, dim, n_head, n_kv, scale, 1);
        const auto o4 = run_lane(c, dq, pos, rows, dscore, dout, dim, n_head, n_kv, scale, 2);

        int t16 = 0, t8 = 0, t4 = 0;
        std::vector<double> p16, p8, p4;
        softmax_top(o16, t16, p16);
        softmax_top(o8, t8, p8);
        softmax_top(o4, t4, p4);
        double delta = 0.0;
        for (size_t i = 0; i < p16.size(); ++i)
            delta = std::max({delta, std::fabs(p16[i] - p8[i]), std::fabs(p8[i] - p4[i]),
                              std::fabs(p16[i] - p4[i])});
        const bool same = t16 == t8 && t8 == t4;
        std::printf("  %d-token context: top-1 fp16 %d, q8_0 %d, q4_0 %d; max probability delta %.3e  %s\n", keys,
                    t16, t8, t4, delta, same ? "ok" : "FAIL");
        if (!same) ++fails;
        if (delta > 2e-2) {
            std::printf("  FAIL: probability delta %.3e exceeds 2e-2\n", delta);
            ++fails;
        }

        cudaFree(dq);
        cudaFree(dk);
        cudaFree(dv);
        cudaFree(dscore);
        cudaFree(dout);
        free_caches(c);
    }

    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::printf("qwen4_kv_fmt_test: CUDA: %s\n", cudaGetErrorString(e));
        return 1;
    }
    if (fails) {
        std::printf("qwen4_kv_fmt_test: FAIL: %d check(s)\n", fails);
        return 1;
    }
    std::printf("qwen4_kv_fmt_test: PASS\n");
    return 0;
}
