// tests/engines/qwen4/model/qwen4_gdn_test.cu - Qwen4's fused GDN step against the sequence the unit uses today: conv4_silu(),
// gdn_step() with a gate of one, axpy() to undo silu(1), mul_sigmoid() for sigmoid(z).  Same inputs, four token
// counts, and the time of each path per GDN block.  The fused step has two bodies, a row-loop kernel and a
// one-row kernel for a decode call; a sequence of twelve single-row steps holds them to the same numbers bit for
// bit, because the state a step writes is the state the next step reads.  On a card the GDN MMA policy lists it
// also runs the chunked prefill the unit takes at 64 rows or more: the schedule must be offered and its values
// must match the chain.  Needs a card.
//
// usage: qwen4_gdn_test   (exit 0: every value within its path's tolerance; exit 77: no card)
#include "gdn/qwen4_gdn.hpp"
#include "model/qwen4_math.hpp"
#include "kernels/misc/kernels.hpp"
#ifdef HYPER_GDN_MMA_KERNELS
#include "kernels/gdn/gdn_mma.hpp"
#include "kernels/gdn/gdn_mma_policy.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace hyper;
namespace q4 = hyper::qwen4;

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

#ifdef HYPER_GDN_MMA_KERNELS
// The shared GDN MMA test's room (src/hyper/gdn_mma_test.cu): the chunked path is bf16 with a residual,
// so it is judged by an L2 norm and a point maximum, not by the chain's exact-word rule.
struct L2 {
    double rel, max;
    bool nan;
};

L2 l2(const std::vector<float>& got, const std::vector<float>& ref) {
    L2 d{0.0, 0.0, false};
    double err = 0.0, base = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = double(got[i]) - double(ref[i]);
        if (!std::isfinite(e)) {
            d.nan = true;
            continue;
        }
        err += e * e;
        base += double(ref[i]) * double(ref[i]);
        d.max = std::max(d.max, std::fabs(e));
    }
    d.rel = std::sqrt(err / std::max(base, 1e-30));
    return d;
}
#endif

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

// A sequence of one-row calls, which is what a decode step is: the state a step writes is the state the next step
// reads, and the convolution's three tails carry the token from step to step.  The one-row body against the
// row-loop body it replaces, bit for bit, at every step: the output, the delta state and the convolution state.
// A tolerance would hide exactly the bug this pins, a body that computes the same formula a different way.
bool check_steps(int steps) {
    if (!q4::gdn_use_one_row(1)) {
        std::printf("skip steps: HYPER_QWEN4_GDN_FUSED is 0, so rows=1 takes the row-loop body\n");
        return true;
    }
    constexpr int rows = 1;
    const Case c = make_case(steps, 311u + (unsigned) steps);   // one host row a step
    Paths p{};
    if (!alloc_paths(c, p)) {
        std::printf("FAIL steps: allocation\n");
        free_paths(p);
        return false;
    }
    bool ok = true;
    for (int k = 0; k < steps; ++k) {
        const float* proj = p.proj[1] + size_t(k) * kConv;
        const float* alpha = p.alpha[1] + size_t(k) * kHead;
        const float* beta = p.beta[1] + size_t(k) * kHead;
        const float* z = p.z[1] + size_t(k) * kInner;
        q4::gdn_fused_generic(proj, p.past[0], p.convw[0], alpha, beta, p.dt[0], p.a[0], p.s[0], z, p.onorm[0],
                              p.gated, kDim, kHead, kKvHead, rows, kEps, nullptr);
        q4::gdn_fused(proj, p.past[1], p.convw[0], alpha, beta, p.dt[0], p.a[0], p.s[1], z, p.onorm[0], p.out, kDim,
                      kHead, kKvHead, rows, kEps, nullptr);
        if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
            std::printf("FAIL steps: CUDA %s\n", cudaGetErrorString(e));
            ok = false;
            break;
        }
        const Diff od = compare(download(p.out, size_t(kInner)), download(p.gated, size_t(kInner)));
        const Diff sd = compare(download(p.s[1], c.s.size()), download(p.s[0], c.s.size()));
        const Diff pd = compare(download(p.past[1], c.past.size()), download(p.past[0], c.past.size()));
        const bool here = !od.nan && !sd.nan && !pd.nan && od.rel == 0.0f && sd.rel == 0.0f && pd.rel == 0.0f;
        ok = ok && here;
        if (!here) {
            std::printf("FAIL steps step %d: out rel %.3e; state rel %.3e; conv rel %.3e (must be exactly 0)\n", k,
                        od.rel, sd.rel, pd.rel);
            break;
        }
    }
    if (ok)
        std::printf("ok   steps %d: one-row and row-loop bodies identical, out, state and conv, every step\n", steps);
    free_paths(p);
    return ok;
}

// The one-row body is the default, and it claims a single-row call only.  HYPER_QWEN4_GDN_FUSED=0 turns it off
// for an A/B; when that switch is set, the default is not asserted here.
bool check_one_row_rule() {
    bool ok = true;
    const bool dflt = std::getenv("HYPER_QWEN4_GDN_FUSED") == nullptr;
    if (dflt && !q4::gdn_use_one_row(1)) {
        std::printf("FAIL one-row: rows=1 must take the one-row body by default\n");
        ok = false;
    }
    for (int rows : {0, -1, 2, 3, 4, 8}) {
        if (q4::gdn_use_one_row(rows)) {
            std::printf("FAIL one-row: rows=%d must not take the one-row body\n", rows);
            ok = false;
        }
    }
    if (ok) std::printf("ok   one-row: rows=1 only; the switch is %s\n", dflt ? "unset, so on" : "set, so off");
    return ok;
}

#ifdef HYPER_GDN_MMA_KERNELS
// The chunked prefill the unit takes for a prompt call: 64 rows or more, no snapshot.  Two laws.
//
// First, an eligible card and the Qwen4 shape must reach it.  gdn_mma_available() is where the picked
// schedule's shared-memory image is measured against the card's opt-in ceiling, so a schedule that no
// longer fits this card turns this into a FAIL instead of a silent return to the row-at-a-time chain --
// the failure this check exists for.  Second, its values must match the chain within the room the shared
// GDN MMA test uses (output L2 5e-4 and max 3e-3, state L2 5e-4 and max 1e-3).  A card the policy does not
// list skips here; a short call or any call with a snapshot is the chain's job and is refused below.
bool check_mma(const cudaDeviceProp& prop) {
    if (!hyper::kernels::gdn_mma_arch(prop.major, prop.minor)) {
        std::printf("skip MMA: %d.%d is not a lane the GDN MMA policy lists\n", prop.major, prop.minor);
        return true;
    }
    if (!gdn_mma_available(kDim, kHead, kKvHead)) {
        std::printf("FAIL MMA: %s (%d SMs, %zu B opt-in) refuses the Qwen4 shape; the chosen schedule's image is too big\n",
                    prop.name, prop.multiProcessorCount, (size_t) prop.sharedMemPerBlockOptin);
        return false;
    }
    bool ok = true;
    for (int rows : {64, 256}) {
        const Case c = make_case(rows, 131u + (unsigned) rows);
        Paths p{};
        if (!alloc_paths(c, p)) {
            std::printf("FAIL MMA n=%d: allocation\n", rows);
            free_paths(p);
            return false;
        }
        run_ref(c, p.proj[0], p.past[0], p.convw[0], p.alpha[0], p.beta[0], p.dt[0], p.a[0], p.s[0], p.z[0],
                p.onorm[0], p.ones, p.qkv, p.gated, nullptr);
        // The unit's prefill branch: the convolution with no snapshot bit, the chunked delta step, then its
        // epilogue (undo the constant silu(1), apply sigmoid(z)) on the way to the output projection.
        conv4_silu(p.proj[1], p.past[1], p.convw[1], p.qkv, kConv, rows, nullptr);
        const bool used = gdn_mma_step(p.qkv, p.alpha[1], p.beta[1], p.dt[1], p.a[1], p.s[1], p.ones, p.onorm[1],
                                       p.out, kDim, kHead, kKvHead, rows, kEps, nullptr, false);
        if (!used) {
            std::printf("FAIL MMA n=%d: offered on this card, then fell back to the chain\n", rows);
            free_paths(p);
            return false;
        }
        axpy(p.out, 1.f / q4::kSiluOne, p.out, rows * kInner, false, nullptr);
        mul_sigmoid(p.out, p.z[1], kInner, rows, kInner, false, nullptr);
        if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
            std::printf("FAIL MMA n=%d: CUDA %s\n", rows, cudaGetErrorString(e));
            free_paths(p);
            return false;
        }
        const L2 od = l2(download(p.out, size_t(rows) * kInner), download(p.gated, size_t(rows) * kInner));
        const L2 sd = l2(download(p.s[1], c.s.size()), download(p.s[0], c.s.size()));
        const bool here = !od.nan && !sd.nan && od.rel <= 5e-4 && od.max <= 3e-3 && sd.rel <= 5e-4 && sd.max <= 1e-3;
        ok = ok && here;
        std::printf("%s MMA n=%3d: out L2 %.3e max %.3e; state L2 %.3e max %.3e\n", here ? "ok  " : "FAIL", rows,
                    od.rel, od.max, sd.rel, sd.max);
        if (rows == 64) {
            // Decode and a guess window keep the chain: the chunked step must refuse a snapshot, and it must
            // refuse a call shorter than its first eligible row count, before it touches anything.
            if (gdn_mma_step(p.qkv, p.alpha[1], p.beta[1], p.dt[1], p.a[1], p.s[1], p.ones, p.onorm[1], p.out, kDim,
                             kHead, kKvHead, rows, kEps, nullptr, true)) {
                std::printf("FAIL MMA: took a call that needs a snapshot\n");
                ok = false;
            }
            if (gdn_mma_step(p.qkv, p.alpha[1], p.beta[1], p.dt[1], p.a[1], p.s[1], p.ones, p.onorm[1], p.out, kDim,
                             kHead, kKvHead, 32, kEps, nullptr, false)) {
                std::printf("FAIL MMA: took a 32-row decode call\n");
                ok = false;
            }
        }
        free_paths(p);
    }
    return ok;
}

// The prompt chunk width is a decision, not a knob.  C=32 halves the serial chain (64 -> 32 steps a
// 1024-row call) but the whole-head image the 32-head/46-SM schedule picks needs 147456 B, over the
// 101376 B floor of the listed lanes, so it cannot launch at that schedule's 1-CTA/SM occupancy.  This
// pins the width and the step count; a bare bump to 32 fails here (and at the kernel's static_assert)
// before it can ship a chain half as long with no occupancy left to run it.
bool check_chunk_width() {
    constexpr int want = 16;
    const bool ok = hyper::kernels::kGdnChunkTokens == want;
    const int steps = 1024 / hyper::kernels::kGdnChunkTokens;
    std::printf("%s chunk: %d tokens a serial step, %d steps a 1024-row call (C=32 would be %d; the "
                "whole-head image grows to 147456 B over the %d B opt-in floor)\n",
                ok ? "ok  " : "FAIL", hyper::kernels::kGdnChunkTokens, steps, 1024 / 32,
                hyper::kernels::kGdnOptinSharedBytesFloor);
    return ok;
}
#endif

// The two input products over one activation in one launch (qwen4_gdn.hpp, gdn_project_qkv_z).  The several-matrix
// form beta|alpha takes carries one n_out for all of its slots, so q|k|v (12288 rows) and z (4096) cannot use it;
// this entry is the layer head's one-row tiling over both matrices instead.  Three laws:
//   n=1: the fused launch equals the unit's two launches - q8_0_head_tile at both of its tiles (8 and 4), which is
//        what lin_head calls for a one-column call - bit for bit, on both outputs.
//   n>1: the entry declines (native_mmvq's multi-column launches have no two-width form), so the arm is a no-op
//        there: the two launches give the same bits in both arms.
//   HYPER_QWEN4_GDN_SLOTS=0: the entry declines, and gdn_slots_on() says off.
bool check_qkv_z() {
    constexpr int n_in = 256, n_qkv = 96, n_z = 32;
    constexpr int bpr = n_in / 32;
    std::mt19937 rng(909u);
    std::vector<uint8_t> wa(size_t(n_qkv) * bpr * 34), wb(size_t(n_z) * bpr * 34), xq(size_t(bpr) * 36);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::uniform_int_distribution<int> qi(-127, 127);
    auto fill = [&](std::vector<uint8_t>& w, int rows) {
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < bpr; ++b) {
                uint8_t* p = w.data() + (size_t(r) * bpr + b) * 34;
                const half d = __float2half(nd(rng) + 0.06f);
                std::memcpy(p, &d, 2);
                for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t) (int8_t) qi(rng);
            }
    };
    fill(wa, n_qkv);
    fill(wb, n_z);
    for (int b = 0; b < bpr; ++b) {
        uint8_t* p = xq.data() + size_t(b) * 36;
        const half2 ds = __floats2half2_rn(0.02f, 0.0f);
        std::memcpy(p, &ds, 4);
        for (int j = 0; j < 32; ++j) p[4 + j] = (uint8_t) (int8_t) qi(rng);
    }
    float *dwa = nullptr, *dwb = nullptr, *dxq = nullptr;
    float *q1 = nullptr, *z1 = nullptr, *q2 = nullptr, *z2 = nullptr;
    void* pw_a = nullptr; void* pw_b = nullptr; void* pxq = nullptr;
    bool ok = true;
    auto fail = [&](const char* what) {
        std::printf("FAIL qkv_z: %s\n", what);
        ok = false;
    };
    if (cudaMalloc(&pw_a, wa.size()) != cudaSuccess || cudaMalloc(&pw_b, wb.size()) != cudaSuccess ||
        cudaMalloc(&pxq, xq.size()) != cudaSuccess)
        fail("allocation");
    else if (cudaMemcpy(pw_a, wa.data(), wa.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
             cudaMemcpy(pw_b, wb.data(), wb.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
             cudaMemcpy(pxq, xq.data(), xq.size(), cudaMemcpyHostToDevice) != cudaSuccess)
        fail("upload");
    else if (cudaMalloc(&q1, size_t(n_qkv) * sizeof(float)) != cudaSuccess ||
             cudaMalloc(&z1, size_t(n_z) * sizeof(float)) != cudaSuccess ||
             cudaMalloc(&q2, size_t(n_qkv) * sizeof(float)) != cudaSuccess ||
             cudaMalloc(&z2, size_t(n_z) * sizeof(float)) != cudaSuccess)
        fail("output allocation");
    else {
        // The arm.  HYPER_QWEN4_GDN_SLOTS=0 must make the entry decline, and the two launches then stand.
        const bool arm_off = std::getenv("HYPER_QWEN4_GDN_SLOTS") != nullptr &&
                             std::atoi(std::getenv("HYPER_QWEN4_GDN_SLOTS")) == 0;
        if (arm_off != !q4::gdn_slots_on()) fail("gdn_slots_on() disagrees with HYPER_QWEN4_GDN_SLOTS");

        // n=1, the unit's two launches: lin_head's tile at 8 rows, then at 4.
        for (int tile : {8, 4}) {
            if (!q8_0_head_tile(pw_a, pxq, q1, n_in, n_qkv, tile, nullptr) ||
                !q8_0_head_tile(pw_b, pxq, z1, n_in, n_z, tile, nullptr))
                { fail("q8_0_head_tile refused the test's shape"); break; }
            cudaMemset(q2, 0, size_t(n_qkv) * sizeof(float));
            cudaMemset(z2, 0, size_t(n_z) * sizeof(float));
            const bool fused = q4::gdn_project_qkv_z(8, pw_a, pw_b, pxq, q2, z2, 1, n_in, n_qkv, n_z, nullptr);
            if (arm_off) {
                if (fused) { fail("the entry launched with HYPER_QWEN4_GDN_SLOTS=0"); continue; }
                std::printf("ok   qkv_z n=1 tile %d: arm off, the entry declined and the two launches stand\n", tile);
                continue;
            }
            if (!fused) { fail("the entry declined a one-row Q8_0 call"); continue; }
            const auto a1 = download(q1, size_t(n_qkv)), a2 = download(q2, size_t(n_qkv));
            const auto b1 = download(z1, size_t(n_z)), b2 = download(z2, size_t(n_z));
            bool same = true;
            for (size_t i = 0; i < a1.size(); ++i) same = same && a1[i] == a2[i];
            for (size_t i = 0; i < b1.size(); ++i) same = same && b1[i] == b2[i];
            if (!same) { fail("one launch differs from the two launches on the one-row call"); continue; }
            std::printf("ok   qkv_z n=1 tile %d: one launch == q|k|v and z launches, both outputs, bit for bit\n", tile);
        }

        // n=8: the entry must decline, and the two launches it leaves alone are the whole arm.
        if (q4::gdn_project_qkv_z(8, pw_a, pw_b, pxq, q2, z2, 8, n_in, n_qkv, n_z, nullptr))
            fail("the entry took an eight-row call it has no two-width multi-column form for");
        else
            std::printf("ok   qkv_z n=8: the entry declined, so the two launches are the arm at every row count\n");

        // A shape or type outside the tiling is refused, never half-run.
        if (q4::gdn_project_qkv_z(2, pw_a, pw_b, pxq, q2, z2, 1, n_in, n_qkv, n_z, nullptr))
            fail("the entry took Q4_0 (its tiling is Q8_0 only)");
        if (q4::gdn_project_qkv_z(8, pw_a, pw_b, pxq, q2, z2, 1, n_in + 1, n_qkv, n_z, nullptr))
            fail("the entry took an n_in that is not a multiple of 32");
    }
    cudaFree(pw_a); cudaFree(pw_b); cudaFree(pxq);
    cudaFree(q1); cudaFree(z1); cudaFree(q2); cudaFree(z2);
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
    ok = check_one_row_rule() && ok;
    ok = check_steps(12) && ok;
    ok = check_qkv_z() && ok;
#ifdef HYPER_GDN_MMA_KERNELS
    ok = check_mma(prop) && ok;
    ok = check_chunk_width() && ok;
#endif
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
