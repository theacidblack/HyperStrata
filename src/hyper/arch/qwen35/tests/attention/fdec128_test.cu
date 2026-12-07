// src/hyper/arch/qwen35/tests/attention/fdec128_test.cu - the decode kernel at a 128-value head (Qwen3.6): fdec_q4(), fdec_q8() and
// fdec_f16() against attend() on the same cache, and both against the arithmetic in doubles.
//
// The kernel was written for a 256-value head (Flint, Inkling 2): four warps, each a 64-value slice, and a
// 64-key tile.  A 128-value head takes two warps and a 32-key tile.  fdec_fits(128, ...) was false before the
// port, so every Qwen3.6 step fell back to attend(); this test fails when the 128 lane falls back again.  The
// data is drawn from mt19937's raw output, as in fattn_test.cu, so every platform tests the same numbers.
//
// usage: hyper_fdec128_test   (exit 0: every case within kRoom of attend() and the doubles)
#include "attention/fattn.hpp"
#include "kernels/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using namespace hyper;

constexpr int kD = 128, kKv = 2, kWidth = kKv * kD, kHeads = 16, kRows = 4096, kMaxN = 4;
constexpr size_t kScore = size_t(1) << 20;
constexpr float kRoom = 1e-2f;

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
    std::vector<int8_t> codes;
    std::vector<uint16_t> scales;
    std::vector<uint16_t> halves;
    std::vector<uint8_t> quants;
    std::vector<uint16_t> qscales;
    float at(size_t row, int i) const {
        if (!quants.empty()) {
            const uint8_t b = quants[row * (kWidth / 2) + (i / 32) * 16 + (i % 16)];
            const int nib = (i % 32) < 16 ? (b & 0xF) : (b >> 4);
            return (float) (nib - 8) * __half2float(__ushort_as_half(qscales[row * (kWidth / 32) + i / 32]));
        }
        if (!halves.empty()) return __half2float(__ushort_as_half(halves[row * kWidth + i]));
        return (float) codes[row * kWidth + i] * __half2float(__ushort_as_half(scales[row * (kWidth / 32) + i / 32]));
    }
};

Cache make_q8(std::mt19937& rng) {
    Cache c;
    c.codes.resize(size_t(kRows) * kWidth);
    c.scales.resize(size_t(kRows) * (kWidth / 32));
    for (auto& x : c.codes) x = (int8_t) std::clamp(std::lround(40.f * draw(rng)), -127L, 127L);
    for (auto& x : c.scales) x = __half_as_ushort(__float2half((float) (0.5 + uniform(rng)) / 40.f));
    return c;
}

Cache make_q4(std::mt19937& rng) {
    Cache c;
    c.quants.resize(size_t(kRows) * (kWidth / 2));
    c.qscales.resize(size_t(kRows) * (kWidth / 32));
    for (auto& x : c.quants) x = (uint8_t) (rng() & 0xFFu);
    for (auto& x : c.qscales) x = __half_as_ushort(__float2half((float) (0.5 + uniform(rng)) / 40.f));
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

int fdec128_check() {
    std::setbuf(stdout, nullptr);
    if (!fdec_fits(kD, kHeads, kKv, kRows, kScore)) {
        std::printf("skip: this card has no 128-value decode kernel\n");
        return 77;
    }
    if (fdec_fits(64, kHeads, kKv, 1024, kScore) || fdec_fits(kD, 24, kKv, 1024, kScore)) {
        std::printf("FAIL: fdec_fits() accepted a shape the kernel does not build\n");
        return 1;
    }
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q(size_t(kMaxN) * kHeads * kD);
    for (float& x : q) x = 2.f * nd(rng);
    Cache K = make_q8(rng), V = make_q8(rng);
    Cache K4 = make_q4(rng), V4 = make_q4(rng);
    std::vector<uint16_t> kf(K.codes.size()), vf(V.codes.size());
    for (size_t i = 0; i < kf.size(); ++i) {
        kf[i] = __half_as_ushort(__float2half(K.at(i / kWidth, int(i % kWidth))));
        vf[i] = __half_as_ushort(__float2half(V.at(i / kWidth, int(i % kWidth))));
    }
    int8_t *kc = upload(K.codes), *vc = upload(V.codes);
    uint16_t *ks = upload(K.scales), *vs = upload(V.scales);
    uint16_t *kh = upload(kf), *vh = upload(vf);
    uint8_t *kq4 = upload(K4.quants), *vq4 = upload(V4.quants);
    uint16_t *kq4s = upload(K4.qscales), *vq4s = upload(V4.qscales);
    const Kvq8 KQ8{kc, ks}, VQ8{vc, vs};
    const Kvq4 KQ4{kq4, kq4s}, VQ4{vq4, vq4s};
    float* dq = upload(q);
    float *score, *out;
    long long* at;
    cudaMalloc(&score, kScore * sizeof(float));
    cudaMalloc(&out, size_t(kMaxN) * kHeads * kD * sizeof(float));
    cudaMalloc(&at, sizeof(long long));
    const float scale = 1.f / 16.f;
    int bad = 0;
    struct Case { long long pos; int n; };
    const Case cases[] = {{0, 1}, {0, 4}, {3, 3}, {1022, 2}, {1024, 1}, {1025, 4}, {3000, 2}, {4094, 1}};
    for (const int mode : {2, 0, 1}) {   // q4_0 first: it is Qwen3.6's default
        const Cache& KC = mode == 2 ? K4 : K;
        const Cache& VC = mode == 2 ? V4 : V;
        auto reference = [&](long long pos, int n) {
            const int chunk = (int) std::min<size_t>(4, kScore / (size_t(kHeads) * (pos + n)));
            attend(dq, mode == 1 ? kh : nullptr, mode == 1 ? vh : nullptr, pos, n, score, chunk, out, kD, kHeads, kKv,
                   scale, nullptr, 0, 0, false, nullptr, 0, 0, mode == 0 ? KQ8 : Kvq8{}, mode == 0 ? VQ8 : Kvq8{},
                   nullptr, 0, mode == 2 ? KQ4 : Kvq4{}, mode == 2 ? VQ4 : Kvq4{});
        };
        auto dec = [&](long long pos, int n, const long long* a, int room) {
            return mode == 2 ? fdec_q4(dq, KQ4, VQ4, pos, n, a, room, out, kD, kHeads, kKv, scale, score, kScore, nullptr)
                 : mode == 1 ? fdec_f16(dq, kh, vh, pos, n, a, room, out, kD, kHeads, kKv, scale, score, kScore, nullptr)
                             : fdec_q8(dq, KQ8, VQ8, pos, n, a, room, out, kD, kHeads, kKv, scale, score, kScore, nullptr);
        };
        for (const Case& c : cases) {
            const size_t cells = size_t(c.n) * kHeads * kD;
            reference(c.pos, c.n);
            const std::vector<float> ref = download(out, cells);
            cudaMemset(out, 0, cells * sizeof(float));
            if (!dec(c.pos, c.n, nullptr, (int) (c.pos + c.n))) {
                std::printf("FAIL %s pos %4lld rows %d: refused\n", mode == 2 ? "q4 " : mode == 1 ? "f16" : "q8 ",
                            c.pos, c.n);
                ++bad;
                continue;
            }
            const std::vector<float> fd = download(out, cells);
            // the position from the card, and each token alone at its own position: the same bits
            cudaMemcpy(at, &c.pos, sizeof c.pos, cudaMemcpyHostToDevice);
            cudaMemset(out, 0, cells * sizeof(float));
            dec(c.pos, c.n, at, kRows);
            const std::vector<float> fd_at = download(out, cells);
            bool same = fd_at == fd;
            for (int t = 0; t < c.n; ++t) {
                cudaMemcpy(dq, q.data() + size_t(t) * kHeads * kD, size_t(kHeads) * kD * sizeof(float),
                           cudaMemcpyHostToDevice);
                long long p = c.pos + t;
                cudaMemcpy(at, &p, sizeof p, cudaMemcpyHostToDevice);
                dec(p, 1, at, kRows);
                const std::vector<float> one = download(out, size_t(kHeads) * kD);
                same = same && std::equal(one.begin(), one.end(), fd.begin() + size_t(t) * kHeads * kD);
            }
            cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
            if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
                std::printf("FAIL pos %4lld rows %d: CUDA %s\n", c.pos, c.n, cudaGetErrorString(e));
                return 1;
            }
            float most = 0.f, big = 0.f, most_fd = 0.f;
            for (size_t i = 0; i < cells; ++i) {
                const float d = std::fabs(fd[i] - ref[i]);
                most = std::max(most, std::isnan(d) ? INFINITY : d);
                big = std::max(big, std::fabs(ref[i]));
            }
            for (int h : {0, kHeads - 1}) {
                const std::vector<double> o =
                    exact(KC, VC, q.data() + size_t(c.n - 1) * kHeads * kD + size_t(h) * kD, h / (kHeads / kKv),
                          c.pos + c.n, scale);
                for (int i = 0; i < kD; ++i)
                    most_fd = std::max(most_fd, (float) std::fabs(fd[size_t(c.n - 1) * kHeads * kD + size_t(h) * kD + i] - o[i]));
            }
            const float room = std::max(1.f, big);
            const bool ok = same && most <= kRoom * room && most_fd <= kRoom * room;
            bad += !ok;
            std::printf("%s %s pos %4lld rows %d: %.2e from attend() (up to %.2f); %.2e against doubles; %s\n",
                        ok ? "ok  " : "FAIL", mode == 2 ? "q4 " : mode == 1 ? "f16" : "q8 ", c.pos, c.n, most, big,
                        most_fd, same ? "same bits alone and on the card" : "BITS DIFFER");
        }
    }
    std::printf(bad ? "%d failed\n" : "all passed\n", bad);
    return bad ? 1 : 0;
}

}  // namespace

int main() { return fdec128_check(); }
