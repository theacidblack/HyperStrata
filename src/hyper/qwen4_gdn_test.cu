// src/hyper/qwen4_gdn_test.cu - Qwen4's fused GDN step against the sequence the unit uses today: conv4_silu(),
// gdn_step() with a gate of one, axpy() to undo silu(1), mul_sigmoid() for sigmoid(z).  Same inputs, four token
// counts, and the time of each path per GDN block.  Needs a card.
//
// usage: qwen4_gdn_test   (exit 0: every value within 1e-5 relative; exit 77: no card)
#include "qwen4_gdn.hpp"
#include "qwen4_math.hpp"
#include "strata/hyper/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using namespace strata::poly;
namespace q4 = strata::poly::qwen4;

constexpr int kDim = 128, kHead = 32, kKvHead = 16;   // Qwen4's GDN shape
constexpr int kInner = kHead * kDim, kConv = (2 * kKvHead + kHead) * kDim;
constexpr float kEps = 1e-6f, kRoom = 1e-5f;

float draw(std::mt19937& rng, float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    return nd(rng);
}

template <typename T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    if (cudaMalloc(&d, v.size() * sizeof(T)) != cudaSuccess) return nullptr;
    cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

std::vector<float> download(const float* d, size_t n) {
    std::vector<float> v(n);
    cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
    return v;
}

struct Diff {
    float rel, abs;
    bool nan;
};

Diff compare(const std::vector<float>& got, const std::vector<float>& ref) {
    Diff d{0.0f, 0.0f, false};
    for (size_t i = 0; i < ref.size(); ++i) {
        const float a = std::fabs(got[i] - ref[i]);
        if (std::isnan(a)) {
            d.nan = true;
            continue;
        }
        d.abs = std::max(d.abs, a);
        d.rel = std::max(d.rel, a / std::max(std::fabs(ref[i]), 1e-6f));
    }
    return d;
}

struct Case {
    int rows;
    // Host inputs, one device copy per path so both start from the same values.
    std::vector<float> proj, past, convw, alpha, beta, dt, a, s, z, onorm, ones;
};

Case make_case(int rows, unsigned seed) {
    std::mt19937 rng(seed);
    Case c;
    c.rows = rows;
    c.proj.resize(size_t(rows) * kConv);
    for (float& x : c.proj) x = draw(rng, 1.0f);
    c.past.resize(3 * kConv);
    for (float& x : c.past) x = draw(rng, 0.5f);
    c.convw.resize(4 * kConv);
    for (float& x : c.convw) x = draw(rng, 0.25f);
    c.alpha.resize(size_t(rows) * kHead);
    for (float& x : c.alpha) x = draw(rng, 0.5f);
    c.beta.resize(size_t(rows) * kHead);
    for (float& x : c.beta) x = draw(rng, 1.0f);
    c.dt.resize(kHead);
    for (float& x : c.dt) x = draw(rng, 0.1f);
    // ssm_a is already -exp(A_log): negative, as the file's tensor holds it.
    c.a.resize(kHead);
    for (float& x : c.a) x = -std::exp(draw(rng, 0.5f));
    c.s.resize(size_t(kHead) * kDim * kDim);
    for (float& x : c.s) x = draw(rng, 0.25f);
    c.z.resize(size_t(rows) * kInner);
    for (float& x : c.z) x = draw(rng, 1.0f);
    c.onorm.resize(kDim);
    for (float& x : c.onorm) x = 1.0f + draw(rng, 0.1f);
    c.ones.assign(size_t(rows) * kInner, 1.0f);
    return c;
}

// The unit's current sequence: conv, delta step with a gate of one, undo silu(1), apply sigmoid(z).
void run_ref(const Case& c, float* proj, float* past, float* convw, float* alpha, float* beta, float* dt, float* a,
             float* s, float* z, float* onorm, float* ones, float* qkv, float* gated, void* stream) {
    conv4_silu(proj, past, convw, qkv, kConv, c.rows, stream);
    gdn_step(qkv, alpha, beta, dt, a, s, ones, onorm, gated, kDim, kHead, kKvHead, c.rows, kEps, stream);
    axpy(gated, 1.0f / q4::kSiluOne, gated, c.rows * kInner, false, stream);
    mul_sigmoid(gated, z, kInner, c.rows, kInner, false, stream);
}

struct Paths {
    // One device allocation per input of each path, so both start from the same values.
    float *proj[2], *past[2], *convw[2], *alpha[2], *beta[2], *dt[2], *a[2], *s[2], *z[2], *onorm[2], *ones;
    float *qkv, *gated, *out;
};

bool alloc_paths(const Case& c, Paths& p) {
    for (int i = 0; i < 2; ++i) {
        p.proj[i] = upload(c.proj);
        p.past[i] = upload(c.past);
        p.convw[i] = upload(c.convw);
        p.alpha[i] = upload(c.alpha);
        p.beta[i] = upload(c.beta);
        p.dt[i] = upload(c.dt);
        p.a[i] = upload(c.a);
        p.s[i] = upload(c.s);
        p.z[i] = upload(c.z);
        p.onorm[i] = upload(c.onorm);
        if (!p.proj[i] || !p.past[i] || !p.convw[i] || !p.alpha[i] || !p.beta[i] || !p.dt[i] || !p.a[i] ||
            !p.s[i] || !p.z[i] || !p.onorm[i])
            return false;
    }
    p.ones = upload(c.ones);
    const size_t outn = size_t(c.rows) * kInner;
    cudaMalloc(&p.qkv, size_t(c.rows) * kConv * sizeof(float));
    cudaMalloc(&p.gated, outn * sizeof(float));
    cudaMalloc(&p.out, outn * sizeof(float));
    return p.ones && p.qkv && p.gated && p.out;
}

void free_paths(Paths& p) {
    for (int i = 0; i < 2; ++i) {
        cudaFree(p.proj[i]);
        cudaFree(p.past[i]);
        cudaFree(p.convw[i]);
        cudaFree(p.alpha[i]);
        cudaFree(p.beta[i]);
        cudaFree(p.dt[i]);
        cudaFree(p.a[i]);
        cudaFree(p.s[i]);
        cudaFree(p.z[i]);
        cudaFree(p.onorm[i]);
    }
    cudaFree(p.ones);
    cudaFree(p.qkv);
    cudaFree(p.gated);
    cudaFree(p.out);
}

bool check_shape(int rows, bool exact = false) {
    const Case c = make_case(rows, 91u + (unsigned) rows);
    Paths p{};
    if (!alloc_paths(c, p)) {
        std::printf("FAIL n=%d: allocation\n", rows);
        free_paths(p);
        return false;
    }
    run_ref(c, p.proj[0], p.past[0], p.convw[0], p.alpha[0], p.beta[0], p.dt[0], p.a[0], p.s[0], p.z[0], p.onorm[0],
            p.ones, p.qkv, p.gated, nullptr);
    q4::gdn_fused(p.proj[1], p.past[1], p.convw[1], p.alpha[1], p.beta[1], p.dt[1], p.a[1], p.s[1], p.z[1],
                  p.onorm[1], p.out, kDim, kHead, kKvHead, rows, kEps, nullptr);
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL n=%d: CUDA %s\n", rows, cudaGetErrorString(e));
        free_paths(p);
        return false;
    }
    // out is the whole GDN block's result; s and past are the states the next call would start from.
    const Diff od = compare(download(p.out, size_t(rows) * kInner), download(p.gated, size_t(rows) * kInner));
    const Diff sd = compare(download(p.s[1], c.s.size()), download(p.s[0], c.s.size()));
    const Diff pd = compare(download(p.past[1], c.past.size()), download(p.past[0], c.past.size()));
    const float room = exact ? 0.f : kRoom;
    const bool ok = !od.nan && !sd.nan && !pd.nan && od.rel <= room && sd.rel <= room && pd.rel <= room;
    std::printf("%s n=%3d: out rel %.3e abs %.3e; state rel %.3e abs %.3e; conv rel %.3e (limit %.0e)\n",
                ok ? "ok  " : "FAIL", rows, od.rel, od.abs, sd.rel, sd.abs, pd.rel, room);
    free_paths(p);
    return ok;
}

// Snapshot parity: rows 1 and 3 of four recorded, the conv state and the delta state as they were after each.
bool check_snaps() {
    constexpr int rows = 4;
    const unsigned snaps = 0xAu;
    const size_t stride = size_t(kHead) * kDim * kDim + 64;   // one token's whole state slot
    const Case c = make_case(rows, 97u);
    Paths p{};
    if (!alloc_paths(c, p)) {
        std::printf("FAIL snaps: allocation\n");
        free_paths(p);
        return false;
    }
    float *cs[2], *ss[2];
    bool ok = true;
    for (int i = 0; i < 2; ++i) {
        ok = ok && cudaMalloc(&cs[i], rows * stride * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&ss[i], rows * stride * sizeof(float)) == cudaSuccess;
        if (!ok) break;
        cudaMemset(cs[i], 0, rows * stride * sizeof(float));
        cudaMemset(ss[i], 0, rows * stride * sizeof(float));
    }
    if (!ok) {
        std::printf("FAIL snaps: allocation\n");
        free_paths(p);
        return false;
    }
    const int slots[] = {0, 2};   // rows 1 and 3, in token order
    conv4_silu(p.proj[0], p.past[0], p.convw[0], p.qkv, kConv, rows, nullptr, cs[0], stride, snaps);
    gdn_step(p.qkv, p.alpha[0], p.beta[0], p.dt[0], p.a[0], p.s[0], p.ones, p.onorm[0], p.gated, kDim, kHead, kKvHead,
             rows, kEps, nullptr, ss[0], stride, snaps);
    q4::gdn_fused(p.proj[1], p.past[1], p.convw[1], p.alpha[1], p.beta[1], p.dt[1], p.a[1], p.s[1], p.z[1],
                  p.onorm[1], p.out, kDim, kHead, kKvHead, rows, kEps, nullptr, cs[1], ss[1], stride, snaps);
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL snaps: CUDA %s\n", cudaGetErrorString(e));
        ok = false;
    }
    const size_t conv_n = size_t(3) * kConv, state_n = size_t(kHead) * kDim * kDim;
    for (int slot : slots) {
        const Diff cd = compare(download(cs[1] + size_t(slot) * stride, conv_n),
                                download(cs[0] + size_t(slot) * stride, conv_n));
        const Diff sd = compare(download(ss[1] + size_t(slot) * stride, state_n),
                                download(ss[0] + size_t(slot) * stride, state_n));
        const bool here = !cd.nan && !sd.nan && cd.rel <= kRoom && sd.rel <= kRoom;
        ok = ok && here;
        std::printf("%s snaps token %d: conv rel %.3e; state rel %.3e\n", here ? "ok  " : "FAIL", slot, cd.rel,
                    sd.rel);
    }
    for (int i = 0; i < 2; ++i) {
        cudaFree(cs[i]);
        cudaFree(ss[i]);
    }
    free_paths(p);
    return ok;
}

// Milliseconds a path takes per call, with the two buffers it mutates reset before each timed call.
template <typename F>
float bench(const Case& c, Paths& p, int path, int iters, F&& call) {
    for (int i = 0; i < 20; ++i) {   // warm up
        cudaMemcpy(p.past[path], c.past.data(), c.past.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(p.s[path], c.s.data(), c.s.size() * sizeof(float), cudaMemcpyHostToDevice);
        call();
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    float total = 0.0f;
    for (int i = 0; i < iters; ++i) {
        cudaMemcpy(p.past[path], c.past.data(), c.past.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(p.s[path], c.s.data(), c.s.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaEventRecord(a);
        call();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        total += ms;
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return total / float(iters);
}

bool check_time(int rows) {
    const Case c = make_case(rows, 91u + (unsigned) rows);
    Paths p{};
    if (!alloc_paths(c, p)) {
        std::printf("FAIL time n=%d: allocation\n", rows);
        free_paths(p);
        return false;
    }
    // gdn_step overwrites alpha and beta, so the reference path's reset restores them too; conv4_silu writes all
    // of qkv before gdn_step reads it, so that buffer needs no reset.
    auto ref = [&] {
        cudaMemcpy(p.alpha[0], c.alpha.data(), c.alpha.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(p.beta[0], c.beta.data(), c.beta.size() * sizeof(float), cudaMemcpyHostToDevice);
        run_ref(c, p.proj[0], p.past[0], p.convw[0], p.alpha[0], p.beta[0], p.dt[0], p.a[0], p.s[0], p.z[0],
                p.onorm[0], p.ones, p.qkv, p.gated, nullptr);
    };
    auto fused = [&] {
        q4::gdn_fused(p.proj[1], p.past[1], p.convw[1], p.alpha[1], p.beta[1], p.dt[1], p.a[1], p.s[1], p.z[1],
                      p.onorm[1], p.out, kDim, kHead, kKvHead, rows, kEps, nullptr);
    };
    const int iters = rows <= 4 ? 300 : 100;
    const float tr = bench(c, p, 0, iters, ref);
    const float tf = bench(c, p, 1, iters, fused);
    std::printf("time n=%3d: current sequence %.3f us; fused %.3f us; %.2fx\n", rows, tr * 1e3f, tf * 1e3f,
                tr / tf);
    free_paths(p);
    return true;
}

// The row-count rule and the table it was chosen from.  `ratio` is the fused/chain time, the median of three
// runs of check_time() on the reference rig (RTX 3070 Ti Laptop); `fused` is the rule's verdict, which claims
// the fused path only where it led by a clear margin.  A change to the break-even must change this table.
struct RuleRow {
    int rows;
    float ratio;
    bool fused;
};
const RuleRow kRuleTable[] = {
    {1, 2.41f, true},  {2, 2.56f, true},  {4, 1.66f, true}, {8, 1.18f, true},
    {16, 1.16f, false}, {32, 0.80f, false}, {64, 0.66f, false},
};

bool check_rule() {
    bool ok = true;
    for (const RuleRow& r : kRuleTable) {
        const bool got = q4::gdn_use_fused(r.rows);
        const bool here = got == r.fused;
        ok = ok && here;
        std::printf("%s rule n=%2d: fused/chain %.2fx, rule says %s\n", here ? "ok  " : "FAIL", r.rows,
                    (double) r.ratio, got ? "fused" : "chain");
    }
    // No call with no rows ever takes the fused path.
    if (q4::gdn_use_fused(0) || q4::gdn_use_fused(-1)) {
        std::printf("FAIL rule: zero or negative rows must not take the fused path\n");
        ok = false;
    }
    // The crossover itself (8, the last fused row) and one row past it (16, the first chain row) must agree
    // bitwise, so the branch cannot change a token while claiming the same arithmetic.
    ok = check_shape(q4::kGdnFusedMaxRows, true) && ok;
    ok = check_shape(q4::kGdnFusedMaxRows + 8, true) && ok;
    return ok;
}

int run() {
    std::setbuf(stdout, nullptr);
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 1) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("%s\n", prop.name);

    bool ok = true;
    for (int rows : {1, 4, 64, 256}) ok = check_shape(rows) && ok;
    ok = check_snaps() && ok;
    ok = check_rule() && ok;
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::printf("FAIL: CUDA %s\n", cudaGetErrorString(e));
        return 1;
    }
    for (int rows : {1, 2, 4, 8, 16, 32, 64}) check_time(rows);
    std::printf(ok ? "all passed\n" : "failed\n");
    return ok ? 0 : 1;
}

}  // namespace

int main() { return run(); }
