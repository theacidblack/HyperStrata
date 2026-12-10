// tests/engines/qwen4/model/qwen4_attend_flash_test.cu - the tiled QSA attention kernel against attend_mask_q4 (the fp32 oracle)
// on the same synthetic q4_0 cache and the same per-row selection, a hand-built cache that pins which cache's
// block scale the staged values are dequantised with, the tile cut against the walk it is cut from, the MMA
// fragment layout against a host matrix product, and the kernel's time against the oracle's on a scattered
// 131072-position selection.  Needs a card; skips with 77 without one.
//
// usage: qwen4_attend_flash_test  (exit 0: every check passed; 1: a check failed; 77: no card)
#include "attention/qwen4_attend_flash.cuh"
#include "attention/qwen4_attend_mask.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace hyper;
using hyper::qwen4::attend_flash_q4;
using hyper::qwen4::attend_flash_q4_supported;
using hyper::qwen4::attend_mask_q4;
using hyper::qwen4::kFlashTile;

constexpr int kD = 256, kKv = 2, kWidth = kKv * kD, kHeads = 16;
constexpr float kRoom = 2e-2f;   // fp16 rounding of the tiles against the fp32 oracle

double uniform(std::mt19937& rng) { return (rng() + 0.5) / 4294967296.0; }

template <typename T>
T* upload(const std::vector<T>& v) {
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
};

Cache make_q4(std::mt19937& rng, int rows) {
    Cache c;
    c.quants.resize(size_t(rows) * (kWidth / 2));
    c.scales.resize(size_t(rows) * (kWidth / 32));
    for (auto& x : c.quants) x = (uint8_t) (rng() & 0xFFu);
    for (auto& x : c.scales) x = __half_as_ushort(__float2half((float) (0.5 + uniform(rng)) / 40.f));
    return c;
}

// ---- the tile cut: no drop, no duplicate, ascending, and every position the walk yields ----
int tile_cut_check() {
    std::mt19937 rng(20261207u);
    int bad = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const int64_t here = 4 + (int64_t) (rng() % 4096);
        const int64_t complete = (here + 1) / 4;
        std::vector<int32_t> sel(512, -1);
        const int want = (trial % 11 == 0) ? 0 : (int) (rng() % 40);
        std::vector<int32_t> blocks;
        for (int i = 0; i < want && complete > 0; ++i) {
            const int32_t b = (int32_t) (rng() % (uint32_t) complete);
            if (std::find(blocks.begin(), blocks.end(), b) == blocks.end()) blocks.push_back(b);
        }
        std::sort(blocks.begin(), blocks.end());
        for (size_t i = 0; i < blocks.size(); ++i) sel[i] = blocks[i];
        int64_t tf = complete * 4, tl = here;
        if (trial % 7 == 0 && tl < here + 6) tl = here + 6;   // a tail past here, clamped by the walk
        if (trial % 13 == 0) tf = complete * 4, tl = complete * 4 - 1;   // no tail: ends on a block boundary

        // The walk's own sequence, then the tile cut's concatenation.
        hyper::qwen4::AttendMaskWalk walk;
        walk.init(sel.data(), (int) sel.size(), here, tf, tl);
        std::vector<int64_t> plain;
        int64_t p = 0;
        while (walk.next(p)) plain.push_back(p);

        hyper::qwen4::AttendFlashTiles tiles;
        tiles.init(sel.data(), (int) sel.size(), here, tf, tl);
        std::vector<int64_t> cut;
        int64_t at[kFlashTile];
        std::vector<int> sizes;
        for (;;) {
            const int n = tiles.take(at, kFlashTile);
            if (n == 0) break;
            if (n < 1 || n > kFlashTile) {
                std::printf("FAIL tile %d: length %d\n", trial, n);
                ++bad;
            }
            sizes.push_back(n);
            for (int i = 0; i < n; ++i) cut.push_back(at[i]);
        }
        bool ok = plain == cut;   // same positions, same order, same count: no drop and no duplicate
        for (size_t i = 1; i < cut.size() && ok; ++i) ok = cut[i] > cut[i - 1];   // strictly ascending
        if (!ok) {
            std::printf("FAIL tile %d: cut %zu positions, walk %zu\n", trial, cut.size(), plain.size());
            ++bad;
        }
        for (size_t i = 0; i < sizes.size(); ++i) {
            if (sizes[i] < kFlashTile && i + 1 != sizes.size()) {
                std::printf("FAIL tile %d: short tile %zu is not the last\n", trial, i);
                ++bad;
            }
        }
    }
    std::printf("%s tile cut: 400 selections, every one the walk's positions once, last tile short\n",
                bad ? "FAIL" : "ok  ");
    return bad;
}

// ---- the MMA fragment layout against a host product ----
__global__ void mma_selftest_kernel(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C) {
    __shared__ __align__(16) half sA[16 * 16];
    __shared__ __align__(16) half sB[8 * 16];
    for (int i = threadIdx.x; i < 16 * 16; i += blockDim.x) sA[i] = A[i];
    for (int i = threadIdx.x; i < 8 * 16; i += blockDim.x) sB[i] = B[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    uint32_t a[4], b0, b1;
    hyper::qwen4::flash_detail::ld_a(a, sA, 16, g, 0, t);
    hyper::qwen4::flash_detail::ld_b(b0, b1, sB, 16, g, 0, t);
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    hyper::qwen4::flash_detail::flash_mma(c, a, b0, b1);
    C[g * 8 + 2 * t] = c[0];
    C[g * 8 + 2 * t + 1] = c[1];
    C[(g + 8) * 8 + 2 * t] = c[2];
    C[(g + 8) * 8 + 2 * t + 1] = c[3];
}

int mma_selftest() {
    std::mt19937 rng(11);
    std::vector<half> A(16 * 16), B(8 * 16);
    std::vector<float> Af(16 * 16), Bf(8 * 16);   // Bf[n][k], column-major B is B[n*16+k]
    for (size_t i = 0; i < A.size(); ++i) {
        Af[i] = (float) ((int) (rng() % 2001) - 1000) / 500.f;
        A[i] = __float2half(Af[i]);
        Af[i] = __half2float(A[i]);
    }
    for (size_t i = 0; i < B.size(); ++i) {
        Bf[i] = (float) ((int) (rng() % 2001) - 1000) / 500.f;
        B[i] = __float2half(Bf[i]);
        Bf[i] = __half2float(B[i]);
    }
    half* dA = upload(A);
    half* dB = upload(B);
    float* dC = nullptr;
    cudaMalloc(&dC, 16 * 8 * sizeof(float));
    mma_selftest_kernel<<<1, 32>>>(dA, dB, dC);
    const std::vector<float> C = download(dC, 16 * 8);
    float most = 0.f, big = 1.f;
    for (int r = 0; r < 16; ++r)
        for (int n = 0; n < 8; ++n) {
            double s = 0;
            for (int k = 0; k < 16; ++k) s += (double) Af[r * 16 + k] * Bf[n * 16 + k];
            most = std::max(most, (float) std::fabs(C[r * 8 + n] - s));
            big = std::max(big, (float) std::fabs(s));
        }
    const bool ok = most <= 1e-3f * big;
    std::printf("%s mma m16n8k16 fragment: %.3e against the host product\n", ok ? "ok  " : "FAIL", most);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return ok ? 0 : 1;
}

// ---- the kernel against the fp32 oracle ----
int flash_check(uint8_t* kq, uint16_t* ks, uint8_t* vq, uint16_t* vs, int cache_rows) {
    const float scale = 1.f / 16.f;
    std::mt19937 rng(20261208u);
    std::vector<int32_t> hsel;
    std::vector<int32_t> htail;
    std::vector<float> q;
    int32_t *dsel = nullptr, *dtail = nullptr;
    float *dq = nullptr, *aout = nullptr, *fout = nullptr;
    cudaMalloc(&dsel, size_t(256) * 512 * sizeof(int32_t));
    cudaMalloc(&dtail, size_t(256) * 2 * sizeof(int32_t));
    int bad = 0, checks = 0;

    const int ns[] = {1, 2, 7, 33, 64, 200};
    for (int n : ns) {
        const int64_t pos = (int64_t) cache_rows - n - 4;
        q.assign(size_t(n) * kHeads * kD, 0.f);
        for (float& x : q) x = 2.f * (float) ((rng() + 0.5) / 4294967296.0 * 2.0 - 1.0);
        cudaMalloc(&dq, q.size() * sizeof(float));
        cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMalloc(&aout, q.size() * sizeof(float));
        cudaMalloc(&fout, q.size() * sizeof(float));

        for (int trial = 0; trial < 12; ++trial) {
            const bool dense = trial == 0;
            hsel.assign(size_t(n) * 512, -1);
            htail.assign(size_t(n) * 2, -1);
            for (int r = 0; r < n; ++r) {
                const int64_t here = pos + r;
                const int64_t complete = (here + 1) / 4;
                if (!dense) {
                    std::vector<int32_t> blocks;
                    const int want = 1 + (int) (rng() % 24);
                    for (int i = 0; i < want && complete > 0; ++i) {
                        const int32_t b = (int32_t) (rng() % (uint32_t) complete);
                        if (std::find(blocks.begin(), blocks.end(), b) == blocks.end()) blocks.push_back(b);
                    }
                    std::sort(blocks.begin(), blocks.end());
                    if (trial == 1) std::reverse(blocks.begin(), blocks.end());   // the walk's fallback scan
                    for (size_t i = 0; i < blocks.size(); ++i) hsel[size_t(r) * 512 + i] = blocks[i];
                }
                int64_t tf = complete * 4, tl = here;
                if (!dense && rng() % 6 == 0) tl = here + 7;   // a tail past here, clamped by both kernels
                htail[size_t(r) * 2] = (int32_t) tf;
                htail[size_t(r) * 2 + 1] = (int32_t) tl;
            }
            cudaMemcpy(dsel, hsel.data(), hsel.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(dtail, htail.data(), htail.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

            cudaMemset(aout, 0, q.size() * sizeof(float));
            cudaMemset(fout, 0, q.size() * sizeof(float));
            attend_mask_q4(dq, kq, ks, vq, vs, pos, n, kD, kHeads, kKv, scale, dsel, 512, dtail, aout, nullptr);
            attend_flash_q4(dq, kq, ks, vq, vs, pos, n, kD, kHeads, kKv, scale, dsel, 512, dtail, fout, nullptr);
            if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
                std::printf("FAIL n %d trial %d: CUDA %s\n", n, trial, cudaGetErrorString(e));
                ++bad;
                continue;
            }
            const std::vector<float> ref = download(aout, q.size());
            const std::vector<float> got = download(fout, q.size());
            float most = 0.f, big = 1.f;
            for (size_t i = 0; i < ref.size(); ++i) {
                most = std::max(most, std::fabs(got[i] - ref[i]));
                big = std::max(big, std::fabs(ref[i]));
            }
            ++checks;
            if (most > kRoom * big) {
                ++bad;
                if (bad <= 6)
                    std::printf("FAIL n %d trial %d%s: %.3e against the oracle (up to %.3f)\n", n, trial,
                                dense ? " dense" : "", most, big);
            }
        }
        cudaFree(dq);
        cudaFree(aout);
        cudaFree(fout);
        dq = nullptr;
        aout = fout = nullptr;
    }
    std::printf("%s kernel vs attend_mask_q4: %d cases within %.1e (relative to the oracle's largest value)\n",
                bad ? "FAIL" : "ok  ", checks, (double) kRoom);
    cudaFree(dsel);
    cudaFree(dtail);
    return bad;
}

float time_one(bool flash, int rows, int64_t pos, float* dq, uint8_t* kq, uint16_t* ks, uint8_t* vq, uint16_t* vs,
               const int32_t* dsel, const int32_t* dtail, float* out) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    float best = INFINITY;
    for (int t = 0; t < 5; ++t) {
        cudaEventRecord(a);
        if (flash) {
            attend_flash_q4(dq, kq, ks, vq, vs, pos, rows, kD, kHeads, kKv, 1.f / 16.f, dsel, 512, dtail, out, nullptr);
        } else {
            attend_mask_q4(dq, kq, ks, vq, vs, pos, rows, kD, kHeads, kKv, 1.f / 16.f, dsel, 512, dtail, out, nullptr);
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

// The gather the audit names: 512 selected blocks scattered over a 131072-position row.  8 rows is the mask test's
// occupancy floor; 64 rows is the shape the prompt actually runs.  These are synthetic-cache kernel times, not a
// model measurement.
int timing_check() {
    std::mt19937 rng(20261209u);
    const int cache_rows = 131088;
    Cache K = make_q4(rng, cache_rows), V = make_q4(rng, cache_rows);
    uint8_t* kq = upload(K.quants);
    uint16_t* ks = upload(K.scales);
    uint8_t* vq = upload(V.quants);
    uint16_t* vs = upload(V.scales);
    int failed = 0;
    for (int rows : {8, 64, 256}) {
        std::vector<float> q(size_t(rows) * kHeads * kD, 0.f);
        for (int r = 0; r < rows; ++r)
            for (int h = 0; h < kHeads; ++h)
                for (int i = 0; i < kD; ++i) q[(size_t(r) * kHeads + h) * kD + i] = 2.f * (float) uniform(rng) - 1.f;
        float* dq = upload(q);
        float* out = nullptr;
        cudaMalloc(&out, q.size() * sizeof(float));
        std::vector<int32_t> hsel(size_t(rows) * 512, -1), htail(size_t(rows) * 2, -1);
        int32_t *dsel = nullptr, *dtail = nullptr;
        cudaMalloc(&dsel, hsel.size() * sizeof(int32_t));
        cudaMalloc(&dtail, htail.size() * sizeof(int32_t));
        const int64_t pos = cache_rows - rows - 1;
        const int64_t complete = (pos + 1) / 4;
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < 512; ++i) hsel[size_t(r) * 512 + i] = (int32_t) ((int64_t) i * complete / 512);
            htail[size_t(r) * 2] = (int32_t) (complete * 4);
            htail[size_t(r) * 2 + 1] = (int32_t) pos;
        }
        cudaMemcpy(dsel, hsel.data(), hsel.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dtail, htail.data(), htail.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        // The same selection, both kernels: the times only mean something if the answers agree.
        cudaMemset(out, 0, q.size() * sizeof(float));
        attend_mask_q4(dq, kq, ks, vq, vs, pos, rows, kD, kHeads, kKv, 1.f / 16.f, dsel, 512, dtail, out, nullptr);
        const std::vector<float> ref = download(out, q.size());
        cudaMemset(out, 0, q.size() * sizeof(float));
        attend_flash_q4(dq, kq, ks, vq, vs, pos, rows, kD, kHeads, kKv, 1.f / 16.f, dsel, 512, dtail, out, nullptr);
        const std::vector<float> got = download(out, q.size());
        float most = 0.f, big = 1.f;
        for (size_t i = 0; i < ref.size(); ++i) {
            most = std::max(most, std::fabs(got[i] - ref[i]));
            big = std::max(big, std::fabs(ref[i]));
        }
        if (most > kRoom * big) {
            std::printf("FAIL %d-row 131072 selection: %.3e against the oracle\n", rows, most);
            ++failed;
        }
        const float scan_ms = time_one(false, rows, pos, dq, kq, ks, vq, vs, dsel, dtail, out);
        const float flash_ms = time_one(true, rows, pos, dq, kq, ks, vq, vs, dsel, dtail, out);
        std::printf("time 131072 positions a row, %d rows x %d heads, 512 scattered blocks: mask %.3f ms, flash "
                    "%.3f ms, %.2fx, %.3f against the oracle (synthetic cache, gather included, not a model "
                    "measurement)\n",
                    rows, kHeads, scan_ms, flash_ms, scan_ms / flash_ms, most);
        cudaFree(dq);
        cudaFree(out);
        cudaFree(dsel);
        cudaFree(dtail);
    }
    cudaFree(kq);
    cudaFree(ks);
    cudaFree(vq);
    cudaFree(vs);
    return failed;
}

// ---- the split arm against the control arm and the oracle ----
// For rows = 1 and 4 and selections of 1, 8 and 512 blocks, the same inputs go through the fp32 oracle, the
// current one-launch kernel and the new split pair.  A small selection fits one non-empty chunk, so the pair must
// be bit-for-bit equal to the control (the seam merge adds exact zeros and an exact exp(0)); a 512-block
// selection is cut across chunks, so the pair must stay within kSplitTight of the control (the seam re-associates
// the softmax rescale) and within the oracle's fp16 room kRoom.  The selected-block set is checked to be exactly
// the ascending distinct blocks the case intended.
constexpr float kSplitTight = 1e-4f;   // split vs control: fp32 seam-merge rounding, measured about 1e-6

int split_check(uint8_t* kq, uint16_t* ks, uint8_t* vq, uint16_t* vs, int cache_rows) {
    using hyper::qwen4::attend_flash_q4_split;
    using hyper::qwen4::attend_flash_q4_split_chunks;
    using hyper::qwen4::attend_flash_q4_split_scratch;
    const float scale = 1.f / 16.f;
    std::mt19937 rng(20261211u);
    int bad = 0, cases = 0;
    const int nss[] = {1, 8, 512};
    for (int rows : {1, 4}) {
        const int64_t pos = (int64_t) cache_rows - rows - 1;
        const int chunks = attend_flash_q4_split_chunks(rows, kKv);
        for (int nsel : nss) {
            std::vector<float> q(size_t(rows) * kHeads * kD);
            for (float& x : q) x = 2.f * (float) uniform(rng) - 1.f;
            std::vector<int32_t> hsel(size_t(rows) * 512, -1), htail(size_t(rows) * 2, -1);
            bool set_bad = false;
            for (int r = 0; r < rows; ++r) {
                const int64_t here = pos + r;
                const int64_t complete = (here + 1) / 4;
                std::vector<int32_t> blocks;
                for (int i = 0; i < nsel; ++i) {
                    int32_t b = (int32_t) ((int64_t) i * (complete - 1) / (nsel > 1 ? nsel - 1 : 1));
                    if (!blocks.empty() && b <= blocks.back()) b = blocks.back() + 1;
                    if (b < 0 || (int64_t) b >= complete) set_bad = true;
                    blocks.push_back(b);
                }
                std::sort(blocks.begin(), blocks.end());
                for (size_t i = 0; i < blocks.size(); ++i) hsel[size_t(r) * 512 + i] = blocks[i];
                for (int i = 0; i < nsel; ++i) {   // the exact set: distinct, ascending, complete
                    const int32_t b = hsel[size_t(r) * 512 + i];
                    if (b < 0 || (int64_t) b >= complete) set_bad = true;
                    if (i && b <= hsel[size_t(r) * 512 + i - 1]) set_bad = true;
                }
                if (nsel < 512 && hsel[size_t(r) * 512 + nsel] != -1) set_bad = true;
                htail[size_t(r) * 2] = (int32_t) (complete * 4);
                htail[size_t(r) * 2 + 1] = (int32_t) here;
            }

            float* dq = upload(q);
            int32_t* dsel = upload(hsel);
            int32_t* dtail = upload(htail);
            float* oref = nullptr;
            float* oc = nullptr;
            float* os = nullptr;
            cudaMalloc(&oref, q.size() * sizeof(float));
            cudaMalloc(&oc, q.size() * sizeof(float));
            cudaMalloc(&os, q.size() * sizeof(float));
            void* dscratch = nullptr;
            const size_t sbytes = attend_flash_q4_split_scratch(rows, kHeads, kKv, kD);
            cudaMalloc(&dscratch, sbytes);
            cudaMemset(oref, 0, q.size() * sizeof(float));
            cudaMemset(oc, 0, q.size() * sizeof(float));
            cudaMemset(os, 0, q.size() * sizeof(float));

            attend_mask_q4(dq, kq, ks, vq, vs, pos, rows, kD, kHeads, kKv, scale, dsel, 512, dtail, oref, nullptr);
            attend_flash_q4(dq, kq, ks, vq, vs, pos, rows, kD, kHeads, kKv, scale, dsel, 512, dtail, oc, nullptr);
            attend_flash_q4_split(dq, kq, ks, vq, vs, pos, rows, kD, kHeads, kKv, scale, dsel, 512, dtail, os,
                                  dscratch, nullptr);
            const cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) {
                std::printf("FAIL split rows %d sel %d: CUDA %s\n", rows, nsel, cudaGetErrorString(e));
                ++bad;
                cudaFree(dq); cudaFree(dsel); cudaFree(dtail); cudaFree(oref); cudaFree(oc); cudaFree(os);
                cudaFree(dscratch);
                continue;
            }
            const std::vector<float> ref = download(oref, q.size());
            const std::vector<float> got_c = download(oc, q.size());
            const std::vector<float> got_s = download(os, q.size());
            float big = 1.f, most_c = 0.f, most_s = 0.f, big_c = 1.f, dif_sc = 0.f;
            bool exact = true;
            for (size_t i = 0; i < ref.size(); ++i) {
                big = std::max(big, std::fabs(ref[i]));
                most_c = std::max(most_c, std::fabs(got_c[i] - ref[i]));
                most_s = std::max(most_s, std::fabs(got_s[i] - ref[i]));
                big_c = std::max(big_c, std::fabs(got_c[i]));
                dif_sc = std::max(dif_sc, std::fabs(got_s[i] - got_c[i]));
                if (got_s[i] != got_c[i]) exact = false;
            }
            const bool single_chunk = nsel <= 8;   // fits one chunk: the pair must match the control exactly
            const bool ok_ref = most_s <= kRoom * big && most_c <= kRoom * big;
            const bool ok_pair = single_chunk ? exact : (dif_sc <= kSplitTight * big_c);
            const bool ok = ok_ref && ok_pair && !set_bad;
            ++cases;
            if (!ok) ++bad;
            std::printf("%s split rows=%d sel=%3d: grid %d vs %d blocks, chunks %d, vs oracle %.2e (<= %.1e), "
                        "vs control %.2e (%s), selected set %s\n",
                        ok ? "ok  " : "FAIL", rows, nsel, chunks * rows * kKv, rows * kKv, chunks,
                        (double) most_s, (double) kRoom, (double) dif_sc,
                        single_chunk ? (exact ? "bit-identical" : "NOT identical") : "tight bound",
                        set_bad ? "WRONG" : "exact");
            cudaFree(dq);
            cudaFree(dsel);
            cudaFree(dtail);
            cudaFree(oref);
            cudaFree(oc);
            cudaFree(os);
            cudaFree(dscratch);
        }
    }
    std::printf("%s split arm vs control arm: %d cases\n", bad ? "FAIL" : "ok  ", cases);
    return bad;
}

// ---- the pin: the staged value row is dequantised with the VALUE cache's block scale, never the key's ----
// The same hand pattern qwen4_attend_mask_test uses: byte m of a 32-value block carries value m in its low
// nibble and value 15 - m in its high one, so value j is ((j & 31) < 16 ? low : high) - 8, times that block's
// scale.  The key blocks are scaled 0.5 and the value blocks 0.25, so one visible position must answer the
// value row itself.  Every value here is a multiple of 0.25 up to 2, exact in fp16, so the tile's staging costs
// nothing and the check is a real 1e-7 one: a kernel that reads V with the key's scales answers 1.0 wide, and
// one that dequantises V from the key cache's bytes answers a different row's values.
float hand_value(int j, float scale, bool swap) {
    const int m = j & 15;
    const int low = swap ? 15 - m : m, high = swap ? m : 15 - m;
    return (float) (((j & 31) < 16 ? low : high) - 8) * scale;
}

int scale_pin() {
    const float scale = 1.f / 16.f;
    constexpr int rows = 1;
    Cache K, V;
    K.quants.assign(size_t(rows) * (kWidth / 2), 0);
    K.scales.assign(size_t(rows) * (kWidth / 32), 0);
    V.quants.assign(size_t(rows) * (kWidth / 2), 0);
    V.scales.assign(size_t(rows) * (kWidth / 32), 0);
    for (int b = 0; b < kWidth / 32; ++b)
        for (int m = 0; m < 16; ++m) {
            K.quants[size_t(b) * 16 + m] = (uint8_t) (m | ((15 - m) << 4));
            // V uses the other nibble order, so a kernel that reads the key cache's bytes for V is caught too.
            V.quants[size_t(b) * 16 + m] = (uint8_t) ((15 - m) | (m << 4));
        }
    for (int i = 0; i < kWidth / 32; ++i) {
        K.scales[size_t(i)] = __half_as_ushort(__float2half(0.5f));
        V.scales[size_t(i)] = __half_as_ushort(__float2half(0.25f));
    }
    const std::vector<float> q(size_t(kHeads) * kD, 1.f);
    float* dq = upload(q);
    uint8_t* kq = upload(K.quants);
    uint16_t* ks = upload(K.scales);
    uint8_t* vq = upload(V.quants);
    uint16_t* vs = upload(V.scales);
    std::vector<int32_t> neg(512, -1), tail = {0, -1};
    int32_t* dsel = upload(neg);
    int32_t* dtail = upload(tail);
    float* aout = nullptr;
    float* fout = nullptr;
    cudaMalloc(&aout, q.size() * sizeof(float));
    cudaMalloc(&fout, q.size() * sizeof(float));
    cudaMemset(aout, 0, q.size() * sizeof(float));
    cudaMemset(fout, 0, q.size() * sizeof(float));
    attend_mask_q4(dq, kq, ks, vq, vs, 0, 1, kD, kHeads, kKv, scale, dsel, 512, dtail, aout, nullptr);
    attend_flash_q4(dq, kq, ks, vq, vs, 0, 1, kD, kHeads, kKv, scale, dsel, 512, dtail, fout, nullptr);
    int bad = 0;
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL scale pin: CUDA %s\n", cudaGetErrorString(e));
        bad = 1;
    } else {
        const std::vector<float> oracle = download(aout, q.size());
        const std::vector<float> got = download(fout, q.size());
        float most = 0.f, most_o = 0.f;
        for (int h = 0; h < kHeads; ++h)
            for (int j = 0; j < kD; ++j) {
                const float want = hand_value(j, 0.25f, true);
                most = std::max(most, std::fabs(got[size_t(h) * kD + j] - want));
                most_o = std::max(most_o, std::fabs(oracle[size_t(h) * kD + j] - want));
            }
        const bool ok = most <= 1e-7f && most_o <= 1e-7f;
        bad += !ok;
        std::printf("%s scale pin one position: tiled %.3e, mask %.3e against the hand value row (1.0e-07\n"
                    "     room; the key's 0.5 scale instead of the value's 0.25 would answer 1.0 wide)\n",
                    ok ? "ok  " : "FAIL", (double) most, (double) most_o);
    }
    cudaFree(dq);
    cudaFree(kq);
    cudaFree(ks);
    cudaFree(vq);
    cudaFree(vs);
    cudaFree(dsel);
    cudaFree(dtail);
    cudaFree(aout);
    cudaFree(fout);
    return bad;
}

// ---- S4d slice D1: the row table's word1 is the row's place ----
//
// The design (RAW/ref/qwen4-upstream-2026-12-10/s4d-attention-device-read-design.md section 4) names this check as
// the slice's identity gate: the same words passed as `d_rows` must give today's answer bit for bit when the
// places are the consecutive run `pos + row`, and a non-consecutive list - which the old expression cannot
// express - must equal one launch a row at that row's own position.  Both q4_0 arms are measured: the one-launch
// kernel and the split pair's slice kernel.  A revert that drops the word1 read fails the non-consecutive case; a
// revert that drops the null fallback fails the consecutive case.
int row_table_check(uint8_t* kq, uint16_t* ks, uint8_t* vq, uint16_t* vs) {
    using hyper::qwen4::attend_flash_q4_split;
    using hyper::qwen4::attend_flash_q4_split_scratch;
    using hyper::qwen4::RowTabWord;
    static_assert(sizeof(RowTabWord) == 32, "S4d row word is the S4a table's 32B/row");
    static_assert(offsetof(RowTabWord, pos) == 8, "S4d pos is word1 of the row word");

    const float scale = 1.f / 16.f;
    const int rows = 8;
    // Not consecutive: 100, 105, 111 repeat positions the old `pos + row` cannot express.
    const int64_t places[rows] = {100, 105, 111, 100, 105, 111, 112, 120};
    const int64_t pos = places[0];
    std::mt19937 rng(20261211u);

    std::vector<float> hq(size_t(rows) * kHeads * kD);
    for (float& x : hq) x = 2.f * (float) (uniform(rng) * 2.0 - 1.0);
    std::vector<int32_t> hsel(size_t(rows) * 512, -1);
    std::vector<int32_t> htail(size_t(rows) * 2, -1);
    for (int r = 0; r < rows; ++r) {
        const int64_t here = places[r];
        const int64_t complete = (here + 1) / 4;
        std::vector<int32_t> blocks;
        const int want = 1 + (int) (rng() % 16);
        for (int i = 0; i < want && complete > 0; ++i) {
            const int32_t b = (int32_t) (rng() % (uint32_t) complete);
            if (std::find(blocks.begin(), blocks.end(), b) == blocks.end()) blocks.push_back(b);
        }
        std::sort(blocks.begin(), blocks.end());
        for (size_t i = 0; i < blocks.size(); ++i) hsel[size_t(r) * 512 + i] = blocks[i];
        htail[size_t(r) * 2] = (int32_t) (complete * 4);
        htail[size_t(r) * 2 + 1] = (int32_t) here;
    }

    std::vector<RowTabWord> hwords(rows);
    for (int r = 0; r < rows; ++r) hwords[r].pos = (uint64_t) places[r];
    float* dq = upload(hq);
    int32_t* dsel = upload(hsel);
    int32_t* dtail = upload(htail);
    RowTabWord* drows = upload(hwords);
    float* tab = nullptr;
    float* one = nullptr;   // one launch a row, at that row's own place: the reference for non-consecutive rows
    float* nul = nullptr;   // nullptr table: today's expression
    const size_t out_bytes = hq.size() * sizeof(float);
    cudaMalloc(&tab, out_bytes);
    cudaMalloc(&one, out_bytes);
    cudaMalloc(&nul, out_bytes);
    int bad = 0;

    // (a) the table, one launch over all 8 rows.
    cudaMemset(tab, 0, out_bytes);
    attend_flash_q4(dq, kq, ks, vq, vs, pos, rows, kD, kHeads, kKv, scale, dsel, 512, dtail, tab, nullptr, nullptr,
                    nullptr, drows);
    // (b) the same 8 places as 8 one-row launches: here = that row's own pos.
    cudaMemset(one, 0, out_bytes);
    for (int r = 0; r < rows; ++r) {
        const size_t rowoff = size_t(r) * size_t(kHeads) * size_t(kD);
        attend_flash_q4(dq + rowoff, kq, ks, vq, vs, places[r], 1, kD, kHeads, kKv, scale, dsel + size_t(r) * 512,
                        512, dtail + size_t(r) * 2, one + rowoff, nullptr);
    }
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL row table: CUDA %s\n", cudaGetErrorString(e));
        ++bad;
    } else {
        const std::vector<float> a = download(tab, hq.size());
        const std::vector<float> b = download(one, hq.size());
        const bool same = std::memcmp(a.data(), b.data(), out_bytes) == 0;
        if (!same) ++bad;
        std::printf("%s row table word1: 8 non-consecutive places, one launch equals one launch a row (bit-identical)\n",
                    same ? "ok  " : "FAIL");
    }

    // (c) consecutive places: the table must reproduce today's `pos + row` byte for byte, in both arms.
    std::vector<RowTabWord> hrun(rows);
    for (int r = 0; r < rows; ++r) hrun[r].pos = (uint64_t) (pos + r);
    RowTabWord* drun = upload(hrun);
    cudaMemset(tab, 0, out_bytes);
    cudaMemset(nul, 0, out_bytes);
    attend_flash_q4(dq, kq, ks, vq, vs, pos, rows, kD, kHeads, kKv, scale, dsel, 512, dtail, tab, nullptr, nullptr,
                    nullptr, drun);
    attend_flash_q4(dq, kq, ks, vq, vs, pos, rows, kD, kHeads, kKv, scale, dsel, 512, dtail, nul, nullptr);
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL row table consecutive: CUDA %s\n", cudaGetErrorString(e));
        ++bad;
    } else {
        const std::vector<float> a = download(tab, hq.size());
        const std::vector<float> b = download(nul, hq.size());
        const bool same = std::memcmp(a.data(), b.data(), out_bytes) == 0;
        if (!same) ++bad;
        std::printf("%s row table consecutive: table and today's pos + row bit-identical (one launch)\n",
                    same ? "ok  " : "FAIL");
    }

    // (d) the split pair's slice kernel, same two arms.
    const size_t sbytes = attend_flash_q4_split_scratch(rows, kHeads, kKv, kD);
    float* scratch = nullptr;
    cudaMalloc(&scratch, sbytes);
    cudaMemset(tab, 0, out_bytes);
    cudaMemset(nul, 0, out_bytes);
    attend_flash_q4_split(dq, kq, ks, vq, vs, pos, rows, kD, kHeads, kKv, scale, dsel, 512, dtail, tab, scratch,
                          nullptr, nullptr, nullptr, drun);
    attend_flash_q4_split(dq, kq, ks, vq, vs, pos, rows, kD, kHeads, kKv, scale, dsel, 512, dtail, nul, scratch,
                          nullptr);
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL row table split: CUDA %s\n", cudaGetErrorString(e));
        ++bad;
    } else {
        const std::vector<float> a = download(tab, hq.size());
        const std::vector<float> b = download(nul, hq.size());
        const bool same = std::memcmp(a.data(), b.data(), out_bytes) == 0;
        if (!same) ++bad;
        std::printf("%s row table split slice: table and today's pos + row bit-identical (split pair)\n",
                    same ? "ok  " : "FAIL");
    }

    cudaFree(scratch);
    cudaFree(drun);
    cudaFree(tab);
    cudaFree(one);
    cudaFree(nul);
    cudaFree(drows);
    cudaFree(dsel);
    cudaFree(dtail);
    cudaFree(dq);
    return bad;
}

int run() {
    std::setbuf(stdout, nullptr);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    int cc_major = 0, cc_minor = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, 0);
    if (!attend_flash_q4_supported(kD, kHeads, kKv)) {
        std::printf("no m16n8k16 MMA on this card (compute %d.%d); skipped\n", cc_major, cc_minor);
        return 77;
    }
    int bad = 0;
    bad += tile_cut_check();
    bad += mma_selftest();
    bad += scale_pin();

    std::mt19937 rng(20261210u);
    const int cache_rows = 4096;
    Cache K = make_q4(rng, cache_rows), V = make_q4(rng, cache_rows);
    uint8_t* kq = upload(K.quants);
    uint16_t* ks = upload(K.scales);
    uint8_t* vq = upload(V.quants);
    uint16_t* vs = upload(V.scales);
    bad += flash_check(kq, ks, vq, vs, cache_rows);
    bad += split_check(kq, ks, vq, vs, cache_rows);
    bad += row_table_check(kq, ks, vq, vs);
    cudaFree(kq);
    cudaFree(ks);
    cudaFree(vq);
    cudaFree(vs);

    bad += timing_check();
    std::printf(bad ? "%d failed\n" : "all passed\n", bad);
    return bad ? 1 : 0;
}

}  // namespace

int main() { return run(); }
