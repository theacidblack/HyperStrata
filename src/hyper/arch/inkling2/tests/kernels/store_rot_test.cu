// src/hyper/arch/inkling2/tests/kernels/store_rot_test.cu - the fused --kv-rotate paths against the plain ones.
//
// Every fused form must give the same bytes as its unfused form, because the rotation is a change of
// basis, not of the numbers: the store's fused rotation is fwht_rows() followed by the plain store,
// and the gate's fused un-rotate is fwht_rows() followed by the plain gate.  Three formats (fp16,
// q8_0, q4_0), both row sources (`pos` and the recorded `at`), head widths 64, 128 and 256, and the
// q4_0 block rule's signed extreme are all checked.  Needs a card.

#include "kernels/fwht.hpp"
#include "kernels/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace hyper;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "store_rot_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* dev(int n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, sizeof(T) * (size_t) std::max(n, 1)), "cudaMalloc");
    ck(cudaMemset(p, 0, sizeof(T) * (size_t) std::max(n, 1)), "cudaMemset");
    return p;
}

// A head's values with a deliberate outlier, so the quantizer's scale and its signed extreme matter.
std::vector<float> make_rows(int rows, int cols, int width, unsigned seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v((size_t) rows * cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) v[(size_t) r * cols + c] = d(g);
    for (int r = 0; r < rows; ++r)   // one wild value a head, the case the rotation exists for
        for (int h = 0; h * width < cols; ++h) v[(size_t) r * cols + h * width] *= 60.0f;
    return v;
}

int fails = 0;

void report(const char* what, int width, int rows, size_t n, double worst, bool ok) {
    std::printf("  %-22s W=%3d rows=%2d %7zu values, worst |diff| %g %s\n", what, width, rows, n, worst,
                ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

// compares two device buffers byte for byte
template <typename T>
void same(const char* what, int width, int rows, const T* a, const T* b, int count) {
    std::vector<T> ha((size_t) count), hb((size_t) count);
    ck(cudaMemcpy(ha.data(), a, sizeof(T) * (size_t) count, cudaMemcpyDeviceToHost), "copy a");
    ck(cudaMemcpy(hb.data(), b, sizeof(T) * (size_t) count, cudaMemcpyDeviceToHost), "copy b");
    size_t bad = 0;
    for (int i = 0; i < count; ++i)
        if (std::memcmp(&ha[i], &hb[i], sizeof(T)) != 0) ++bad;
    report(what, width, rows, (size_t) count, (double) bad, bad == 0);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("store_rot_test: no CUDA device, skipped\n");
        return 77;
    }
    const int widths[] = {64, 128, 256};
    const int heads[] = {4, 3, 2};
    const int rows = 3;
    for (int wi = 0; wi < 3; ++wi) {
        const int W = widths[wi], n_kv = heads[wi], cols = W * n_kv;
        for (int fmt = 0; fmt < 3; ++fmt) {
            const auto host = make_rows(rows, cols, W, 1234u + (unsigned) wi);
            float* x = dev<float>(rows * cols);
            ck(cudaMemcpy(x, host.data(), sizeof(float) * host.size(), cudaMemcpyHostToDevice), "upload");
            // the plain lane: rotate, then store as before
            float* xp = dev<float>(rows * cols);
            ck(cudaMemcpy(xp, host.data(), sizeof(float) * host.size(), cudaMemcpyHostToDevice), "upload plain");
            fwht_rows(xp, rows * n_kv, W, nullptr);
            if (fmt == 0) {
                uint16_t *a = dev<uint16_t>(rows * cols), *b = dev<uint16_t>(rows * cols);
                store_f16_at(x, a, cols, nullptr, rows, 0, nullptr, W);
                store_f16(xp, b, cols, 0, rows, nullptr);
                same("f16 at fused=plain", W, rows, a, b, rows * cols);
                ck(cudaMemset(a, 0, sizeof(uint16_t) * (size_t) rows * cols), "clear");
                store_f16(x, a, cols, 0, rows, nullptr, W);
                same("f16 pos fused=plain", W, rows, a, b, rows * cols);
                ck(cudaFree(a), "free");
                ck(cudaFree(b), "free");
            } else if (fmt == 1) {
                const int nb = cols / 32;
                int8_t *ca = dev<int8_t>(rows * cols), *cb = dev<int8_t>(rows * cols);
                uint16_t *sa = dev<uint16_t>(rows * nb), *sb = dev<uint16_t>(rows * nb);
                store_q8_at(x, ca, sa, cols, nullptr, rows, 0, nullptr, W);
                store_q8(xp, cb, sb, cols, 0, rows, nullptr);
                same("q8 at fused=plain", W, rows, ca, cb, rows * cols);
                same("q8 at scales", W, rows, sa, sb, rows * nb);
                ck(cudaMemset(ca, 0, (size_t) rows * cols), "clear");
                ck(cudaMemset(sa, 0, sizeof(uint16_t) * (size_t) rows * nb), "clear");
                store_q8(x, ca, sa, cols, 0, rows, nullptr, W);
                same("q8 pos fused=plain", W, rows, ca, cb, rows * cols);
                same("q8 pos scales", W, rows, sa, sb, rows * nb);
                ck(cudaFree(ca), "free");
                ck(cudaFree(cb), "free");
                ck(cudaFree(sa), "free");
                ck(cudaFree(sb), "free");
            } else {
                const int nb = cols / 32;
                uint8_t *qa = dev<uint8_t>(rows * cols / 2), *qb = dev<uint8_t>(rows * cols / 2);
                uint16_t *sa = dev<uint16_t>(rows * nb), *sb = dev<uint16_t>(rows * nb);
                store_q4_at(x, qa, sa, cols, nullptr, rows, 0, nullptr, W);
                store_q4(xp, qb, sb, cols, 0, rows, nullptr);
                same("q4 at fused=plain", W, rows, qa, qb, rows * cols / 2);
                same("q4 at scales", W, rows, sa, sb, rows * nb);
                ck(cudaMemset(qa, 0, (size_t) rows * cols / 2), "clear");
                ck(cudaMemset(sa, 0, sizeof(uint16_t) * (size_t) rows * nb), "clear");
                store_q4(x, qa, sa, cols, 0, rows, nullptr, W);
                same("q4 pos fused=plain", W, rows, qa, qb, rows * cols / 2);
                same("q4 pos scales", W, rows, sa, sb, rows * nb);
                ck(cudaFree(qa), "free");
                ck(cudaFree(qb), "free");
                ck(cudaFree(sa), "free");
                ck(cudaFree(sb), "free");
            }
            // the gate: fused un-rotate + gate against fwht_rows then the plain gate
            {
                const int groups = rows * 3;
                std::vector<float> acc((size_t) groups * W), g((size_t) groups * W);
                for (size_t i = 0; i < acc.size(); ++i) acc[i] = host[i % host.size()];
                std::mt19937 rng(99);
                std::normal_distribution<float> d(0.0f, 1.0f);
                for (auto& v : g) v = d(rng) * 3.0f;
                float *da = dev<float>(groups * W), *db = dev<float>(groups * W), *dg = dev<float>(groups * W);
                ck(cudaMemcpy(da, acc.data(), sizeof(float) * acc.size(), cudaMemcpyHostToDevice), "acc");
                ck(cudaMemcpy(db, acc.data(), sizeof(float) * acc.size(), cudaMemcpyHostToDevice), "acc2");
                ck(cudaMemcpy(dg, g.data(), sizeof(float) * g.size(), cudaMemcpyHostToDevice), "gate");
                mul_sigmoid(da, dg, W, groups, W, false, nullptr, true);
                fwht_rows(db, groups, W, nullptr);
                mul_sigmoid(db, dg, W, groups, W, false, nullptr);
                std::vector<float> ha((size_t) groups * W), hb((size_t) groups * W);
                ck(cudaMemcpy(ha.data(), da, sizeof(float) * ha.size(), cudaMemcpyDeviceToHost), "a");
                ck(cudaMemcpy(hb.data(), db, sizeof(float) * hb.size(), cudaMemcpyDeviceToHost), "b");
                double worst = 0.0;
                for (size_t i = 0; i < ha.size(); ++i) worst = std::max(worst, (double) std::fabs(ha[i] - hb[i]));
                report("gate fused=plain", W, rows, ha.size(), worst, worst < 1e-5);
                ck(cudaFree(da), "free");
                ck(cudaFree(db), "free");
                ck(cudaFree(dg), "free");
            }
            ck(cudaFree(x), "free");
            ck(cudaFree(xp), "free");
        }
    }
    // the recorded-row source: `at` and the ring must place the fused store where the plain one does
    {
        const int W = 128, n_kv = 2, cols = W * n_kv, rows = 2, ring = 5;
        const auto host = make_rows(rows, cols, W, 77u);
        float *x = dev<float>(rows * cols), *xp = dev<float>(rows * cols);
        ck(cudaMemcpy(x, host.data(), sizeof(float) * host.size(), cudaMemcpyHostToDevice), "x");
        ck(cudaMemcpy(xp, host.data(), sizeof(float) * host.size(), cudaMemcpyHostToDevice), "xp");
        fwht_rows(xp, rows * n_kv, W, nullptr);
        const long long at_host = 3;   // rows 3 and 4 of a 5-row ring
        long long* at = dev<long long>(1);
        ck(cudaMemcpy(at, &at_host, sizeof(long long), cudaMemcpyHostToDevice), "at");
        const int nb = cols / 32, cache_rows = ring + 2;
        uint8_t *qa = dev<uint8_t>(cache_rows * cols / 2), *qb = dev<uint8_t>(cache_rows * cols / 2);
        uint16_t *sa = dev<uint16_t>(cache_rows * nb), *sb = dev<uint16_t>(cache_rows * nb);
        store_q4_at(x, qa, sa, cols, at, rows, ring, nullptr, W);
        for (int r = 0; r < rows; ++r)   // the plain lane, one row at a time into the same ring places
            store_q4(xp + (size_t) r * cols, qb, sb, cols, (3 + r) % ring, 1, nullptr);
        same("q4 ring fused=plain", W, rows, qa, qb, cache_rows * cols / 2);
        same("q4 ring scales", W, rows, sa, sb, cache_rows * nb);
        ck(cudaFree(qa), "free");
        ck(cudaFree(qb), "free");
        ck(cudaFree(sa), "free");
        ck(cudaFree(sb), "free");
        ck(cudaFree(x), "free");
        ck(cudaFree(xp), "free");
        ck(cudaFree(at), "free");
    }
    if (fails) {
        std::printf("FAIL: %d checks\n", fails);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
