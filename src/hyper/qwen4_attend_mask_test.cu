// src/hyper/qwen4_attend_mask_test.cu - Qwen4's sparse attention kernel against attend() on the same q4_0 cache,
// with an empty selection (the kernel's dense mode), and against the arithmetic in doubles.  Needs a card.
//
// usage: qwen4_attend_mask_test   (exit 0: every case within kRoom of attend() and the doubles)
#include "qwen4_attend_mask.hpp"
#include "strata/hyper/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using namespace strata::poly;

constexpr int kD = 256, kKv = 2, kWidth = kKv * kD, kHeads = 16, kRows = 64, kMaxN = 4;
constexpr size_t kScore = size_t(1) << 22;
constexpr float kRoom = 2e-2f;

double uniform(std::mt19937& rng) { return (rng() + 0.5) / 4294967296.0; }
float draw(std::mt19937& rng) {
    const double u = uniform(rng), v = uniform(rng);
    return (float) (std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
}

template <typename T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(T));
    cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

std::vector<float> download(const float* d, size_t n) {
    std::vector<float> v(n);
    cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
    return v;
}

struct Cache {
    std::vector<uint8_t> quants;
    std::vector<uint16_t> scales;
    float at(size_t row, int i) const {
        const uint8_t b = quants[row * (kWidth / 2) + (i / 32) * 16 + (i % 16)];
        const int nib = (i % 32) < 16 ? (b & 0xF) : (b >> 4);
        return (float) (nib - 8) * __half2float(__ushort_as_half(scales[row * (kWidth / 32) + i / 32]));
    }
};

Cache make_q4(std::mt19937& rng) {
    Cache c;
    c.quants.resize(size_t(kRows) * (kWidth / 2));
    c.scales.resize(size_t(kRows) * (kWidth / 32));
    for (auto& x : c.quants) x = (uint8_t) (rng() & 0xFFu);
    for (auto& x : c.scales) x = __half_as_ushort(__float2half((float) (0.5 + uniform(rng)) / 40.f));
    return c;
}

std::vector<double> exact(const Cache& K, const Cache& V, const float* qh, int g, long long keys, float scale) {
    std::vector<double> w(keys), o(kD, 0.0);
    double top = -1e300, z = 0;
    for (long long r = 0; r < keys; ++r) {
        double s = 0;
        for (int i = 0; i < kD; ++i) s += (double) qh[i] * K.at(r, g * kD + i);
        top = std::max(top, w[r] = s * scale);
    }
    for (auto& x : w) z += x = std::exp(x - top);
    for (long long r = 0; r < keys; ++r)
        for (int i = 0; i < kD; ++i) o[i] += w[r] * V.at(r, g * kD + i);
    for (double& x : o) x /= z;
    return o;
}

int run() {
    std::setbuf(stdout, nullptr);
    std::mt19937 rng(29);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q(size_t(kMaxN) * kHeads * kD);
    for (float& x : q) x = 2.f * nd(rng);
    // The keys and values correlate with position so a wrong offset shows as a large difference.
    Cache K, V;
    K.quants.resize(size_t(kRows) * (kWidth / 2));
    K.scales.resize(size_t(kRows) * (kWidth / 32));
    V.quants.resize(size_t(kRows) * (kWidth / 2));
    V.scales.resize(size_t(kRows) * (kWidth / 32));
    std::mt19937 krng(31);
    for (size_t i = 0; i < K.quants.size(); ++i) K.quants[i] = (uint8_t) (krng() & 0xFFu);
    for (size_t i = 0; i < K.scales.size(); ++i) K.scales[i] = __half_as_ushort(__float2half(0.05f + 0.001f * (float) (i % 7)));
    std::mt19937 vrng(37);
    for (size_t i = 0; i < V.quants.size(); ++i) V.quants[i] = (uint8_t) (vrng() & 0xFFu);
    for (size_t i = 0; i < V.scales.size(); ++i) V.scales[i] = __half_as_ushort(__float2half(0.05f + 0.001f * (float) (i % 11)));

    float* dq = upload(q);
    uint8_t* kq = upload(K.quants);
    uint16_t* ks = upload(K.scales);
    uint8_t* vq = upload(V.quants);
    uint16_t* vs = upload(V.scales);
    const Kvq4 KQ4{kq, ks}, VQ4{vq, vs};
    float *score, *out;
    cudaMalloc(&score, kScore * sizeof(float));
    cudaMalloc(&out, size_t(kMaxN) * kHeads * kD * sizeof(float));
    std::vector<int32_t> neg(size_t(kMaxN) * 512, -1), tail(size_t(kMaxN) * 2, -1);
    for (int r = 0; r < kMaxN; ++r) tail[(size_t) r * 2] = 0;
    int32_t *dsel = upload(neg), *dtail = upload(tail);
    const float scale = 1.f / 16.f;
    int bad = 0;
    struct Case { long long pos; int n; };
    const Case cases[] = {{0, 1}, {0, 4}, {3, 3}, {17, 2}, {31, 4}, {60, 1}};
    for (const Case& c : cases) {
        const size_t cells = size_t(c.n) * kHeads * kD;
        const int chunk = (int) std::min<size_t>(4, kScore / (size_t(kHeads) * (c.pos + c.n)));
        attend(dq, nullptr, nullptr, c.pos, c.n, score, chunk, out, kD, kHeads, kKv, scale, nullptr, 0, 0, false,
               nullptr, 0, 0, Kvq8{}, Kvq8{}, nullptr, 0, KQ4, VQ4);
        const std::vector<float> ref = download(out, cells);
        cudaMemset(out, 0, cells * sizeof(float));
        strata::poly::qwen4::attend_mask_q4(dq, kq, ks, vq, vs, c.pos, c.n, kD, kHeads, kKv, scale, dsel, 512, dtail,
                                            out, nullptr);
        if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
            std::printf("FAIL pos %lld rows %d: CUDA %s\n", c.pos, c.n, cudaGetErrorString(e));
            return 1;
        }
        const std::vector<float> got = download(out, cells);
        float most = 0.f, big = 0.f, most_ex = 0.f;
        for (size_t i = 0; i < cells; ++i) {
            const float d = std::fabs(got[i] - ref[i]);
            most = std::max(most, std::isnan(d) ? INFINITY : d);
            big = std::max(big, std::fabs(ref[i]));
        }
        for (int h : {0, kHeads - 1}) {
            const std::vector<double> o = exact(K, V, q.data() + size_t(c.n - 1) * kHeads * kD + size_t(h) * kD,
                                                h / (kHeads / kKv), c.pos + c.n, scale);
            for (int i = 0; i < kD; ++i)
                most_ex = std::max(most_ex,
                                   (float) std::fabs(got[size_t(c.n - 1) * kHeads * kD + size_t(h) * kD + i] - o[i]));
        }
        const float room = std::max(1.f, big);
        const bool ok = most <= kRoom * room && most_ex <= kRoom * room;
        bad += !ok;
        std::printf("%s pos %3lld rows %d: %.3e from attend() (up to %.2f); %.3e against doubles\n",
                    ok ? "ok  " : "FAIL", c.pos, c.n, most, big, most_ex);
        if (!ok) {
            std::printf("     got[last,h0,0..3]:");
            for (int i = 0; i < 4; ++i)
                std::printf(" %.5f", got[size_t(c.n - 1) * kHeads * kD + i]);
            std::printf("  attend:");
            for (int i = 0; i < 4; ++i)
                std::printf(" %.5f", ref[size_t(c.n - 1) * kHeads * kD + i]);
            const long long last = c.pos + c.n - 1;
            std::printf("  V[%lld,kv0,0..3]:", last);
            for (int i = 0; i < 4; ++i) std::printf(" %.5f", V.at((size_t) last, i));
            std::printf("  l-ratio: %.5f\n", got[size_t(c.n - 1) * kHeads * kD] / V.at((size_t) last, 0));
        }
    }
    cudaFree(dq);
    cudaFree(kq);
    cudaFree(ks);
    cudaFree(vq);
    cudaFree(vs);
    cudaFree(score);
    cudaFree(out);
    cudaFree(dsel);
    cudaFree(dtail);
    std::printf(bad ? "%d failed\n" : "all passed\n", bad);
    return bad ? 1 : 0;
}

}  // namespace

int main() { return run(); }
