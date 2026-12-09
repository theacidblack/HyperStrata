// tests/engines/qwen4/model/qwen4_attend_mask_test.cu - Qwen4's sparse attention kernel against attend() on the same q4_0 cache,
// with an empty selection (the kernel's dense mode), against the arithmetic in doubles, and - for the sparse
// path - against a host reference over the same visible set.  It also pins the one scale the blend may use (a
// value block is dequantised with the value cache's own scale) on a hand-built cache, and times the new
// selection walk against the pre-walk per-position scan at 4096, 32768 and 131072 positions a row.  Needs a card.
//
// usage: qwen4_attend_mask_test   (exit 0: every case within kRoom of attend(), the doubles and the mask
// reference; 77: no card)
#include "attention/qwen4_attend_mask.hpp"
#include "kernels/misc/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace hyper;
using hyper::qwen4::attend_mask_block_selected;

constexpr int kD = 256, kKv = 2, kWidth = kKv * kD, kHeads = 16, kRows = 64, kMaxN = 4;
constexpr int kSparseRows = 1024;
constexpr int kTimeRows = 131088;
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

Cache make_q4(std::mt19937& rng, int rows) {
    Cache c;
    c.quants.resize(size_t(rows) * (kWidth / 2));
    c.scales.resize(size_t(rows) * (kWidth / 32));
    for (auto& x : c.quants) x = (uint8_t) (rng() & 0xFFu);
    for (auto& x : c.scales) x = __half_as_ushort(__float2half((float) (0.5 + uniform(rng)) / 40.f));
    return c;
}

// The old rule, as a host reference: scan every position and binary-search the selection.
std::vector<int64_t> visible(const std::vector<int32_t>& sel, int stride, int64_t here, int64_t tail_first,
                             int64_t tail_last) {
    int n_sel = 0;
    while (n_sel < stride && sel[(size_t) n_sel] >= 0) ++n_sel;
    const bool dense = n_sel == 0;
    std::vector<int64_t> out;
    for (int64_t p = 0; p <= here; ++p) {
        const bool take = dense || (p >= tail_first && p <= tail_last) ||
                          attend_mask_block_selected(sel.data(), n_sel, (int32_t) (p >> 2));
        if (take) out.push_back(p);
    }
    return out;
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

// The same softmax over an explicit visible set.
std::vector<double> exact_visible(const Cache& K, const Cache& V, const float* qh, int g,
                                  const std::vector<int64_t>& vis, float scale) {
    std::vector<double> w(vis.size()), o(kD, 0.0);
    double top = -1e300, z = 0;
    for (size_t r = 0; r < vis.size(); ++r) {
        double s = 0;
        for (int i = 0; i < kD; ++i) s += (double) qh[i] * K.at((size_t) vis[r], g * kD + i);
        top = std::max(top, w[r] = s * scale);
    }
    for (auto& x : w) z += x = std::exp(x - top);
    for (size_t r = 0; r < vis.size(); ++r)
        for (int i = 0; i < kD; ++i) o[i] += w[r] * V.at((size_t) vis[r], g * kD + i);
    for (double& x : o) x /= z;
    return o;
}

int dense_check(float* dq, uint8_t* kq, uint16_t* ks, uint8_t* vq, uint16_t* vs, const Cache& K, const Cache& V,
                const std::vector<float>& q, float* score, float* out) {
    const Kvq4 KQ4{kq, ks}, VQ4{vq, vs};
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
        hyper::qwen4::attend_mask_q4(dq, kq, ks, vq, vs, c.pos, c.n, kD, kHeads, kKv, scale, dsel, 512, dtail,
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
    cudaFree(dsel);
    cudaFree(dtail);
    return bad;
}

// The sparse path: a random q4_0 cache, a random per-row selection, and the fused kernel against the double
// reference over exactly the old rule's visible set.
int sparse_check(float* dq, uint8_t* kq, uint16_t* ks, uint8_t* vq, uint16_t* vs, const Cache& K, const Cache& V,
                 float* out) {
    const float scale = 1.f / 16.f;
    std::mt19937 rng(20261205u);
    const int ns[] = {1, 3, 5, 64, 300};
    std::vector<int32_t> hsel, htail;
    std::vector<float> q(size_t(300) * kHeads * kD);
    for (float& x : q) x = 2.f * (float) ((rng() + 0.5) / 4294967296.0 * 2.0 - 1.0);
    cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    int32_t *dsel = nullptr, *dtail = nullptr;
    cudaMalloc(&dsel, size_t(300) * 512 * sizeof(int32_t));
    cudaMalloc(&dtail, size_t(300) * 2 * sizeof(int32_t));
    int bad = 0, checks = 0;
    for (int n : ns) {
        const int64_t pos = (n == 300) ? 400 : (n == 64 ? 500 : 600);
        for (int trial = 0; trial < 40; ++trial) {
            hsel.assign(size_t(n) * 512, -1);
            htail.assign(size_t(n) * 2, -1);
            for (int r = 0; r < n; ++r) {
                const int64_t here = pos + r;
                const int64_t complete = (here + 1) / 4;
                std::vector<int32_t> blocks;
                const int want = (int) (rng() % 13);
                for (int i = 0; i < std::min<int64_t>(complete, want); ++i) {
                    const int32_t b = (int32_t) (rng() % (uint32_t) std::max<int64_t>(complete, 1));
                    if (std::find(blocks.begin(), blocks.end(), b) == blocks.end()) blocks.push_back(b);
                }
                std::sort(blocks.begin(), blocks.end());
                for (size_t i = 0; i < blocks.size(); ++i) hsel[size_t(r) * 512 + i] = blocks[i];
                int64_t tf = complete * 4, tl = here;
                if (rng() % 8 == 0) tl = here + 5;  // tail past here, still clamped by the causal position
                htail[size_t(r) * 2] = (int32_t) tf;
                htail[size_t(r) * 2 + 1] = (int32_t) tl;
            }
            cudaMemcpy(dsel, hsel.data(), hsel.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(dtail, htail.data(), htail.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemset(out, 0, size_t(n) * kHeads * kD * sizeof(float));
            hyper::qwen4::attend_mask_q4(dq, kq, ks, vq, vs, pos, n, kD, kHeads, kKv, scale, dsel, 512, dtail,
                                                out, nullptr);
            if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
                std::printf("FAIL sparse n %d trial %d: CUDA %s\n", n, trial, cudaGetErrorString(e));
                return bad + 1;
            }
            const std::vector<float> got = download(out, size_t(n) * kHeads * kD);
            for (int r : {0, n - 1}) {
                const std::vector<int32_t> sel(hsel.begin() + (size_t) r * 512,
                                               hsel.begin() + (size_t) (r + 1) * 512);
                const std::vector<int64_t> vis = visible(sel, 512, pos + r, htail[size_t(r) * 2],
                                                         htail[size_t(r) * 2 + 1]);
                for (int h : {0, kHeads - 1}) {
                    const std::vector<double> o =
                        exact_visible(K, V, q.data() + size_t(r) * kHeads * kD + size_t(h) * kD,
                                      h / (kHeads / kKv), vis, scale);
                    ++checks;
                    float most = 0.f, big = 1.f;
                    for (int i = 0; i < kD; ++i) {
                        const float d = (float) std::fabs(got[size_t(r) * kHeads * kD + size_t(h) * kD + i] - o[i]);
                        most = std::max(most, d);
                        big = std::max(big, (float) std::fabs(o[i]));
                    }
                    if (most > kRoom * big) {
                        ++bad;
                        if (bad <= 5)
                            std::printf("FAIL sparse n %d trial %d row %d head %d: %.3e (up to %.2f)\n", n, trial, r, h,
                                        most, big);
                    }
                }
            }
        }
    }
    std::printf("%s sparse: %d head-rows within %.1e of the host reference\n", bad ? "FAIL" : "ok  ", checks,
                (double) kRoom);
    cudaFree(dsel);
    cudaFree(dtail);
    return bad;
}

// ---- the pin: a value block is dequantised with the VALUE cache's per-block scale, never the key's ----
// Both caches here are written by hand, so the truth is closed form.  Byte m of a 32-value block carries value m
// as its low nibble and value 15 - m as its high one, so value j of a head is
//     ((j & 31) < 16 ? (j & 15) : 15 - (j & 15)) - 8, times that cache's block scale.
// The key cache's blocks are scaled 0.5 and the value cache's 0.25, a factor of two apart.  With one visible
// position the softmax is the value alone (weight 1, sum 1), so a kernel that decodes the blend with the key's
// scales answers twice the truth.  That was the failure this file reported as 0.03-0.06 against its 2e-2 room:
// the value row was dequantised with the key row's scales (acc[i] += w * mask_key<FMT>(vb, sb, j)).  This case
// makes it 1.0 wide instead of a tolerance question, and the second case pins a real softmax over two
// positions, where the two rows' scales and nibble orders differ.
float hand_value(int j, float scale, bool swap) {
    const int m = j & 15;
    const int low = swap ? 15 - m : m, high = swap ? m : 15 - m;
    return (float) (((j & 31) < 16 ? low : high) - 8) * scale;
}

Cache pin_cache(int rows, float scale, bool swap) {
    Cache c;
    c.quants.resize(size_t(rows) * (kWidth / 2));
    c.scales.resize(size_t(rows) * (kWidth / 32));
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < kWidth / 32; ++b)
            for (int m = 0; m < 16; ++m) {
                const int low = swap ? 15 - m : m, high = swap ? m : 15 - m;
                c.quants[size_t(r) * (kWidth / 2) + size_t(b) * 16 + m] = (uint8_t) (low | (high << 4));
            }
        for (int i = 0; i < kWidth / 32; ++i)
            c.scales[size_t(r) * (kWidth / 32) + i] = __half_as_ushort(__float2half(scale));
    }
    return c;
}

int scale_pin() {
    const float scale = 1.f / 16.f;
    int bad = 0;

    // One position: the answer is the value row itself, exactly, per head and per value.
    {
        const Cache K = pin_cache(1, 0.5f, false), V = pin_cache(1, 0.25f, false);
        const std::vector<float> q(size_t(kHeads) * kD, 1.f);
        float* dq = upload(q);
        uint8_t* kq = upload(K.quants);
        uint16_t* ks = upload(K.scales);
        uint8_t* vq = upload(V.quants);
        uint16_t* vs = upload(V.scales);
        std::vector<int32_t> neg(512, -1), tail = {0, -1};
        int32_t* dsel = upload(neg);
        int32_t* dtail = upload(tail);
        float* out = nullptr;
        cudaMalloc(&out, q.size() * sizeof(float));
        cudaMemset(out, 0, q.size() * sizeof(float));
        hyper::qwen4::attend_mask_q4(dq, kq, ks, vq, vs, 0, 1, kD, kHeads, kKv, scale, dsel, 512, dtail, out,
                                     nullptr);
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::printf("FAIL scale pin: CUDA %s\n", cudaGetErrorString(e));
            return 1;
        }
        const std::vector<float> got = download(out, q.size());
        float most = 0.f;
        for (int h = 0; h < kHeads; ++h)
            for (int j = 0; j < kD; ++j)
                most = std::max(most, std::fabs(got[size_t(h) * kD + j] - hand_value(j, 0.25f, false)));
        const bool ok = most <= 1e-7f;
        bad += !ok;
        std::printf("%s scale pin one position: %.3e against the hand value row (1.0e-07 room; the key's 0.5\n"
                    "     scale instead of the value's 0.25 would answer 1.0 wide)\n",
                    ok ? "ok  " : "FAIL", (double) most);
        cudaFree(dq);
        cudaFree(kq);
        cudaFree(ks);
        cudaFree(vq);
        cudaFree(vs);
        cudaFree(dsel);
        cudaFree(dtail);
        cudaFree(out);
    }

    // Two positions, so a real softmax runs: row 1 is the swapped nibble pattern and its key blocks are scaled
    // 0.25 against row 0's 0.5, so the two key sums differ and the two value rows differ; no position can
    // average the other out, and the weights are asymmetric (e^-2 against 1).
    {
        Cache K = pin_cache(2, 0.5f, false), V = pin_cache(2, 0.25f, false);
        for (int b = 0; b < kWidth / 32; ++b)
            for (int m = 0; m < 16; ++m) {
                K.quants[size_t(kWidth / 2) + size_t(b) * 16 + m] = (uint8_t) ((15 - m) | (m << 4));
                V.quants[size_t(kWidth / 2) + size_t(b) * 16 + m] = (uint8_t) ((15 - m) | (m << 4));
            }
        for (int i = 0; i < kWidth / 32; ++i)
            K.scales[size_t(kWidth / 32) + i] = __half_as_ushort(__float2half(0.25f));
        const std::vector<float> q(size_t(kHeads) * kD, 1.f);
        float* dq = upload(q);
        uint8_t* kq = upload(K.quants);
        uint16_t* ks = upload(K.scales);
        uint8_t* vq = upload(V.quants);
        uint16_t* vs = upload(V.scales);
        std::vector<int32_t> neg(512, -1), tail = {0, -1};
        int32_t* dsel = upload(neg);
        int32_t* dtail = upload(tail);
        float* out = nullptr;
        cudaMalloc(&out, q.size() * sizeof(float));
        cudaMemset(out, 0, q.size() * sizeof(float));
        hyper::qwen4::attend_mask_q4(dq, kq, ks, vq, vs, 1, 1, kD, kHeads, kKv, scale, dsel, 512, dtail, out,
                                     nullptr);
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::printf("FAIL scale pin two positions: CUDA %s\n", cudaGetErrorString(e));
            return bad + 1;
        }
        const std::vector<float> got = download(out, q.size());
        // The hand reference: both key sums in doubles, the same softmax, the exact value rows.
        double s[2] = {0.0, 0.0};
        for (int p = 0; p < 2; ++p)
            for (int j = 0; j < kD; ++j) s[p] += (double) hand_value(j, p == 0 ? 0.5f : 0.25f, p == 1);
        const double m = std::max(s[0], s[1]) * scale;
        const double w0 = std::exp(s[0] * scale - m), w1 = std::exp(s[1] * scale - m);
        float most = 0.f;
        for (int h = 0; h < kHeads; ++h)
            for (int j = 0; j < kD; ++j) {
                const double v0 = hand_value(j, 0.25f, false), v1 = hand_value(j, 0.25f, true);
                const double want = (w0 * v0 + w1 * v1) / (w0 + w1);
                most = std::max(most, (float) std::fabs(got[size_t(h) * kD + j] - want));
            }
        // 1e-6, not 1e-7: the kernel's weights come from __expf (about 2.4e-7 relative) in fp32, and the
        // value span here is 4 wide, so the fp32 exp alone spends about 1e-6 of the room.
        const bool ok = most <= 1e-6f;
        bad += !ok;
        std::printf("%s scale pin two positions: %.3e against the hand softmax (1.0e-06 room, fp32 __expf)\n",
                    ok ? "ok  " : "FAIL", (double) most);
        cudaFree(dq);
        cudaFree(kq);
        cudaFree(ks);
        cudaFree(vq);
        cudaFree(vs);
        cudaFree(dsel);
        cudaFree(dtail);
        cudaFree(out);
    }
    return bad;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float scale_at(const uint16_t* s) { return __half2float(__ushort_as_half(*s)); }

// The pre-walk kernel, kept only as the timing control arm in this test: scan every position 0..here.
template <int D>
__global__ void legacy_mask_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kq,
                                   const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vq,
                                   const uint16_t* __restrict__ vs, int64_t pos, int rows, int n_head, int n_kv,
                                   float scale, const int32_t* __restrict__ sel_block, int sel_stride,
                                   const int32_t* __restrict__ sel_tail, float* __restrict__ out) {
    constexpr int kPer = D / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int who = blockIdx.x * (blockDim.x >> 5) + warp;
    if (who >= rows * n_head) return;
    const int row = who / n_head, h = who % n_head;
    const int kvh = h / (n_head / n_kv);
    const float* base = q + ((size_t) row * (size_t) n_head + (size_t) h) * (size_t) D;
    const int64_t here = pos + row;
    const int32_t* sel = sel_block + (size_t) row * (size_t) sel_stride;
    int n_sel = 0;
    while (n_sel < sel_stride && sel[n_sel] >= 0) ++n_sel;
    const bool dense = n_sel == 0;
    const int64_t t_first = sel_tail[2 * (size_t) row], t_last = sel_tail[2 * (size_t) row + 1];
    const size_t krow = (size_t) (n_kv * D / 2);
    const size_t srow = (size_t) (n_kv * D / 32);
    const size_t kstride = (size_t) kvh * (size_t) (D / 2);
    const size_t sstride = (size_t) kvh * (size_t) (D / 32);
    float m = -INFINITY, l = 0.f;
    float acc[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) acc[i] = 0.f;
    for (int64_t p = 0; p <= here; ++p) {
        const bool take = dense || (p >= t_first && p <= t_last) ||
                          attend_mask_block_selected(sel, n_sel, (int32_t) (p >> 2));
        if (!take) continue;
        const size_t kb = (size_t) p * krow + kstride;
        const size_t sb = (size_t) p * srow + sstride;
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int j = lane + 32 * i;
            const int within = j & 31;
            const uint8_t byte = kq[kb + (size_t) ((j >> 5) * 16 + (within & 15))];
            const int code = (within < 16) ? (byte & 0x0F) : (byte >> 4);
            dot += base[j] * ((float) (code - 8) * scale_at(ks + sb + (j >> 5)));
        }
        dot = warp_sum(dot);
        dot = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
        if (dot > m) {
            const float e = __expf(m - dot);
            l *= e;
#pragma unroll
            for (int i = 0; i < kPer; ++i) acc[i] *= e;
            m = dot;
        }
        const float w = __expf(dot - m);
        l += w;
        const size_t vb = (size_t) p * krow + kstride;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int j = lane + 32 * i;
            const int within = j & 31;
            const uint8_t byte = vq[vb + (size_t) ((j >> 5) * 16 + (within & 15))];
            const int code = (within < 16) ? (byte & 0x0F) : (byte >> 4);
            acc[i] += w * ((float) (code - 8) * scale_at(vs + sb + (j >> 5)));
        }
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int j = lane + 32 * i;
        out[((size_t) row * (size_t) n_head + (size_t) h) * (size_t) D + (size_t) j] = acc[i] * inv;
    }
}

float time_kernel(bool legacy, int rows, int n_head, int64_t pos, float* dq, uint8_t* kq, uint16_t* ks,
                  uint8_t* vq, uint16_t* vs, const int32_t* dsel, const int32_t* dtail, float* out) {
    const int warps = 8;
    const int blocks = (rows * n_head + warps - 1) / warps;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    float best = INFINITY;
    for (int t = 0; t < 5; ++t) {
        cudaEventRecord(a);
        if (legacy) {
            legacy_mask_kernel<kD><<<blocks, 32 * warps>>>(dq, kq, ks, vq, vs, pos, rows, n_head, kKv, 1.f / 16.f,
                                                           dsel, 512, dtail, out);
        } else {
            hyper::qwen4::attend_mask_q4(dq, kq, ks, vq, vs, pos, rows, kD, n_head, kKv, 1.f / 16.f, dsel, 512,
                                                dtail, out, nullptr);
        }
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, ms);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best;
}

int timing_check() {
    std::mt19937 rng(20261206u);
    Cache K = make_q4(rng, kTimeRows), V = make_q4(rng, kTimeRows);
    uint8_t* kq = upload(K.quants);
    uint16_t* ks = upload(K.scales);
    uint8_t* vq = upload(V.quants);
    uint16_t* vs = upload(V.scales);
    const int rows = 8, n_head = kHeads;
    std::vector<float> q(size_t(rows) * n_head * kD, 1.f);
    float* dq = upload(q);
    float* out = nullptr;
    cudaMalloc(&out, q.size() * sizeof(float));
    std::vector<int32_t> hsel(size_t(rows) * 512, -1), htail(size_t(rows) * 2, -1);
    int32_t *dsel = nullptr, *dtail = nullptr;
    cudaMalloc(&dsel, hsel.size() * sizeof(int32_t));
    cudaMalloc(&dtail, htail.size() * sizeof(int32_t));
    int failed = 0;
    for (int n_pos : {4096, 32768, 131072}) {
        const int64_t pos = (int64_t) n_pos - 1;
        const int64_t complete = (pos + 1) / 4;
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < 512; ++i) {
                hsel[(size_t) r * 512 + i] = (int32_t) ((int64_t) i * complete / 512);
            }
            htail[(size_t) r * 2] = (int32_t) (complete * 4);
            htail[(size_t) r * 2 + 1] = (int32_t) pos;  // empty: first > pos
        }
        cudaMemcpy(dsel, hsel.data(), hsel.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dtail, htail.data(), htail.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        // The direct proof: the walk kernel's bytes against the pre-walk scan's bytes, same launch and selection.
        legacy_mask_kernel<kD><<<(rows * n_head + 7) / 8, 32 * 8>>>(dq, kq, ks, vq, vs, pos, rows, n_head, kKv,
                                                                  1.f / 16.f, dsel, 512, dtail, out);
        const std::vector<float> old_bits = download(out, q.size());
        hyper::qwen4::attend_mask_q4(dq, kq, ks, vq, vs, pos, rows, kD, n_head, kKv, 1.f / 16.f, dsel, 512,
                                            dtail, out, nullptr);
        const std::vector<float> new_bits = download(out, q.size());
        const bool same = std::memcmp(old_bits.data(), new_bits.data(), old_bits.size() * sizeof(float)) == 0;
        const float old_ms = time_kernel(true, rows, n_head, pos, dq, kq, ks, vq, vs, dsel, dtail, out);
        const float new_ms = time_kernel(false, rows, n_head, pos, dq, kq, ks, vq, vs, dsel, dtail, out);
        std::printf("time %6d positions a row, %d rows x %d heads: scan %.3f ms, walk %.3f ms, %.1fx, %s\n", n_pos,
                    rows, n_head, old_ms, new_ms, old_ms / new_ms, same ? "bit-identical" : "DIFFERENT");
        if (!same || !(new_ms < old_ms)) ++failed;
    }
    cudaFree(kq);
    cudaFree(ks);
    cudaFree(vq);
    cudaFree(vs);
    cudaFree(dq);
    cudaFree(out);
    cudaFree(dsel);
    cudaFree(dtail);
    return failed;
}

int run() {
    std::setbuf(stdout, nullptr);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device\n");
        return 77;
    }
    std::mt19937 rng(29);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q(size_t(kMaxN) * kHeads * kD);
    for (float& x : q) x = 2.f * nd(rng);
    Cache K, V;
    K.quants.resize(size_t(kRows) * (kWidth / 2));
    K.scales.resize(size_t(kRows) * (kWidth / 32));
    V.quants.resize(size_t(kRows) * (kWidth / 2));
    V.scales.resize(size_t(kRows) * (kWidth / 32));
    // K and V block scales are drawn independently here, as a real cache's are: a value block's scale is
    // its own, never the key block's.  The empty-selection case in dense_check() is the one the historical
    // failure lived in (sparse vs dense with no selection, 0.03-0.06 against a 2e-2 room).  With the old
    // near-equal 0.05 +- 0.001 patterns the two caches' scales differ by only ~4-20%, so decoding V with K's
    // scales hid under that bound and this case guarded nothing.  Independent scales in [0.5, 1.5]/40 make the
    // same swap a whole-value error, so the empty-selection comparison now fails loudly if it returns.
    std::mt19937 krng(31);
    for (size_t i = 0; i < K.quants.size(); ++i) K.quants[i] = (uint8_t) (krng() & 0xFFu);
    for (size_t i = 0; i < K.scales.size(); ++i) K.scales[i] = __half_as_ushort(__float2half((float) (0.5 + uniform(krng)) / 40.f));
    std::mt19937 vrng(37);
    for (size_t i = 0; i < V.quants.size(); ++i) V.quants[i] = (uint8_t) (vrng() & 0xFFu);
    for (size_t i = 0; i < V.scales.size(); ++i) V.scales[i] = __half_as_ushort(__float2half((float) (0.5 + uniform(vrng)) / 40.f));

    float* dq = upload(q);
    uint8_t* kq = upload(K.quants);
    uint16_t* ks = upload(K.scales);
    uint8_t* vq = upload(V.quants);
    uint16_t* vs = upload(V.scales);
    float *score, *out;
    cudaMalloc(&score, kScore * sizeof(float));
    cudaMalloc(&out, size_t(kMaxN) * kHeads * kD * sizeof(float));
    int bad = dense_check(dq, kq, ks, vq, vs, K, V, q, score, out);
    bad += scale_pin();
    cudaFree(dq);
    cudaFree(kq);
    cudaFree(ks);
    cudaFree(vq);
    cudaFree(vs);
    cudaFree(score);
    cudaFree(out);

    // The sparse path on its own, larger random cache.
    Cache SK = make_q4(rng, kSparseRows), SV = make_q4(rng, kSparseRows);
    std::vector<float> sq(size_t(300) * kHeads * kD);
    for (float& x : sq) x = 2.f * nd(rng);
    float* sdq = upload(sq);
    uint8_t* skq = upload(SK.quants);
    uint16_t* sks = upload(SK.scales);
    uint8_t* svq = upload(SV.quants);
    uint16_t* svs = upload(SV.scales);
    float* sout = nullptr;
    cudaMalloc(&sout, sq.size() * sizeof(float));
    bad += sparse_check(sdq, skq, sks, svq, svs, SK, SV, sout);
    cudaFree(sdq);
    cudaFree(skq);
    cudaFree(sks);
    cudaFree(svq);
    cudaFree(svs);
    cudaFree(sout);

    bad += timing_check();
    std::printf(bad ? "%d failed\n" : "all passed\n", bad);
    return bad ? 1 : 0;
}

}  // namespace

int main() { return run(); }
