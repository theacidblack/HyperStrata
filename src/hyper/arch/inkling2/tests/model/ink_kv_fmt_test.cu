// src/hyper/arch/inkling2/tests/model/ink_kv_fmt_test.cu - Inkling 2's attention reads the same numbers whatever the KV format is.
//
// One small attention is built by hand: 8 heads of 128 values on 2 key heads, 3 tokens over 24 keys, 4 relative
// values, a bias ramp, a small sink.  The same K/V values are written into three caches with the engine's own
// stores - q4_0, q8_0 and fp16 - and ink_attend() runs on each with its format set.  The host dequantizes each
// cache from the bytes the store wrote, runs the same attention in double over those bytes, and every lane is
// compared with the reference of its own cache.  So a lane that silently read q4_0 bytes while the cache held q8_0
// or fp16 fails its own reference by a wide margin, not by a tolerance.
//
// Then the quantized lanes are compared with the fp16 lane, with a bound measured on the host: how far apart the
// two host references are (the quantization error of the same inputs) plus the float error of one kernel.  No
// rotation is used (InkAttn.rotate false, stores without rotate_width), and no gate: the numbers are raw.
//
// Needs a card; exits 77 without one, as the other card tests do.

#include "model/inkling2_kernels.hpp"
#include "kernels/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace hyper;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ink_kv_fmt_test: %s: %s\n", what, cudaGetErrorString(e));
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
        } else {   // subnormal: m * 2^-24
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
    std::printf("  %-5s %-34s worst |diff| %9.3e  tol %8.1e  %s\n", fmt, what, worst, tol, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

// The same attention in double: the q, r, bias and sink the kernel gets, and K/V as the cache's bytes dequantize.
// out[(t * n_head + h) * dim + i].
std::vector<double> ref_attend(const std::vector<float>& q, const std::vector<float>& r,
                               const std::vector<float>& sink, const std::vector<float>& rel_bias,
                               const std::vector<double>& k, const std::vector<double>& v, float scale, int n_head,
                               int n_kv, int dim, int n_rel, int extent, int64_t pos, int rows) {
    const int per = n_head / n_kv, width = n_kv * dim;
    std::vector<double> out((size_t) rows * n_head * dim);
    for (int t = 0; t < rows; ++t) {
        const int64_t p = pos + t;
        for (int h = 0; h < n_head; ++h) {
            const int g = h / per;
            const float* qh = q.data() + ((size_t) t * n_head + h) * dim;
            const float* rh = r.data() + ((size_t) t * n_head + h) * n_rel;
            const float sk = sink[(size_t) t * n_head + h];
            std::vector<double> s((size_t) p + 1);
            double mx = 0.0;   // the softmax's extra term of score 0
            for (int64_t key = 0; key <= p; ++key) {
                double d = 0.0;
                const double* kh = k.data() + (size_t) key * width + (size_t) g * dim;
                for (int i = 0; i < dim; ++i) d += (double) qh[i] * (double) scale * kh[i];
                const int64_t dist = p - key;
                if (dist < extent)
                    for (int j = 0; j < n_rel; ++j) d += (double) rh[j] * (double) rel_bias[(size_t) dist * n_rel + j];
                d -= (double) sk;
                s[(size_t) key] = d;
                mx = std::max(mx, d);
            }
            double denom = std::exp(-mx);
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

// A cache's K or V as floats, read back from the bytes the store wrote (the layouts of kernels.hpp's Kvq4).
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

std::vector<double> widen(const std::vector<float>& x) { return std::vector<double>(x.begin(), x.end()); }

// A checkpoint taken inside a read (a mark) is written one application at a time, when that application has run
// every token before the mark.  A looped core applies its layers again and again over the same positions, so each
// application must write exactly its own slot: writing the layer's other applications there copies a pass that
// has already run past the mark into it (its rows and its convolution state, at the read's end), and the
// checkpoint restores a sequence the model never read.  This is the shape and visit order of Inkling 2 Mini's core
// (24 layers in 48 slots, the 12 core layers applied 3 times).  It runs before any card is asked for, so the check
// fails even where the rest of this test would be skipped.
//
// A read is split into calls at its marks, and the calls are walked a group at a time: the group's layers, pass
// after pass.  Each mark is written on the visit of every application, at that application's own turn.  The check
// therefore repeats the walk for each mark, and for a second read that resumes from an earlier mark (a repeated
// compaction): a slot may be written once per mark, never twice, and never by another application's turn.
int checkpoint_slots_check() {
    const int n_layer = 24, core_start = 12, core_end = 24, passes = 3;
    const int core = core_end - core_start, n_slots = n_layer + (passes - 1) * core;
    const auto slot_of = [&](int il, int pass) {
        return pass == 0 ? il : n_layer + (pass - 1) * core + (il - core_start);
    };
    // The marks a long read takes: 2048 and 4096 tokens, say, each the end of a call in its group.  Two reads
    // model the first prompt and a compacted prompt that resumes at the first mark.
    const int marks[] = {2048, 4096};
    for (const int mark : marks) {
        std::vector<int> writes((size_t) n_slots, 0), owner((size_t) n_slots, -1);
        // One visit: save_slots() names the application under way and the predicate keeps only that slot.
        const auto visit = [&](int il, int pass) {
            const int current = slot_of(il, pass);
            for (int k = 0; k < n_slots; ++k)
                if (ink_saves_slot(k, current)) {
                    ++writes[(size_t) k];
                    owner[(size_t) k] = current;
                }
        };
        // the read's walks, as Engine::read and Inkling2::next_layer order them: the layers before the core, the
        // core's three applications, then the layers after it
        for (int il = 0; il < core_start; ++il) visit(il, 0);
        for (int pass = 0; pass < passes; ++pass)
            for (int il = core_start; il < core_end; ++il) visit(il, pass);
        for (int il = core_end; il < n_layer; ++il) visit(il, 0);
        for (int pass = 0; pass < passes; ++pass)
            for (int il = core_start; il < core_end; ++il) {
                const int k = slot_of(il, pass);
                if (writes[(size_t) k] != 1 || owner[(size_t) k] != k) {
                    std::printf("FAIL: checkpoint at %d: slot %d is written %d times by %s application\n", mark, k,
                                writes[(size_t) k], owner[(size_t) k] == k ? "its own" : "another");
                    return 1;
                }
            }
        // a layer outside the core runs once and writes its one slot
        for (int il = 0; il < n_layer; ++il)
            if ((il < core_start || il >= core_end) && (writes[(size_t) il] != 1 || owner[(size_t) il] != il)) {
                std::printf("FAIL: checkpoint at %d: layer %d writes %d times\n", mark, il, writes[(size_t) il]);
                return 1;
            }
    }
    // a save at a request's end (save_state()) comes after every application and writes them all once
    for (int k = 0; k < n_slots; ++k)
        if (!ink_saves_slot(k, -1)) {
            std::printf("FAIL: checkpoint: a request's end leaves slot %d unsaved\n", k);
            return 1;
        }
    std::printf("PASS checkpoint slots\n");
    return 0;
}

}  // namespace

int main() {
    if (const int bad = checkpoint_slots_check()) return bad;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("ink_kv_fmt_test: no CUDA device, skipped\n");
        return 77;
    }

    const int dim = 128, n_head = 8, n_kv = 2, rows = 3, keys = 24, n_rel = 4;
    const int64_t pos = keys - rows;   // 21: the last 3 of the 24 cached keys
    const int width = n_kv * dim, extent = keys;
    const float scale = 1.0f / std::sqrt((float) dim);

    // One fixed seed: q, r, sink, K, V and the bias ramp.
    std::mt19937 g(20261128u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) rows * n_head * dim), r((size_t) rows * n_head * n_rel),
        sink((size_t) rows * n_head);
    for (auto& x : q) x = nd(g);
    for (auto& x : r) x = 0.5f * nd(g);
    for (auto& x : sink) x = 0.1f * nd(g);
    std::vector<float> ksrc((size_t) keys * width), vsrc((size_t) keys * width);
    for (auto& x : ksrc) x = nd(g);
    for (auto& x : vsrc) x = nd(g);
    std::vector<float> rel_bias((size_t) extent * n_rel);
    for (int d = 0; d < extent; ++d)
        for (int j = 0; j < n_rel; ++j) rel_bias[(size_t) d * n_rel + j] = 0.002f * (float) (d + 1) * (float) (j + 1);

    float *dq = dev<float>(q.size()), *dr = dev<float>(r.size()), *dsink = dev<float>(sink.size()),
          *drel = dev<float>(rel_bias.size()), *dout = dev<float>((size_t) rows * n_head * dim);
    ck(cudaMemcpy(dq, q.data(), sizeof(float) * q.size(), cudaMemcpyHostToDevice), "q");
    ck(cudaMemcpy(dr, r.data(), sizeof(float) * r.size(), cudaMemcpyHostToDevice), "r");
    ck(cudaMemcpy(dsink, sink.data(), sizeof(float) * sink.size(), cudaMemcpyHostToDevice), "sink");
    ck(cudaMemcpy(drel, rel_bias.data(), sizeof(float) * rel_bias.size(), cudaMemcpyHostToDevice), "rel_bias");

    // The three caches, written by the engine's own stores from the same K/V values.
    float *dk = dev<float>(ksrc.size()), *dv = dev<float>(vsrc.size());
    ck(cudaMemcpy(dk, ksrc.data(), sizeof(float) * ksrc.size(), cudaMemcpyHostToDevice), "K");
    ck(cudaMemcpy(dv, vsrc.data(), sizeof(float) * vsrc.size(), cudaMemcpyHostToDevice), "V");

    uint16_t* kf16 = dev<uint16_t>(ksrc.size());
    uint16_t* vf16 = dev<uint16_t>(vsrc.size());
    store_f16(dk, kf16, width, 0, keys, nullptr);
    store_f16(dv, vf16, width, 0, keys, nullptr);

    const int nb = width / 32;
    int8_t* kq8 = dev<int8_t>(ksrc.size());
    int8_t* vq8 = dev<int8_t>(vsrc.size());
    uint16_t* kq8s = dev<uint16_t>((size_t) keys * nb);
    uint16_t* vq8s = dev<uint16_t>((size_t) keys * nb);
    store_q8(dk, kq8, kq8s, width, 0, keys, nullptr);
    store_q8(dv, vq8, vq8s, width, 0, keys, nullptr);

    uint8_t* kq4 = dev<uint8_t>((size_t) keys * width / 2);
    uint8_t* vq4 = dev<uint8_t>((size_t) keys * width / 2);
    uint16_t* kq4s = dev<uint16_t>((size_t) keys * nb);
    uint16_t* vq4s = dev<uint16_t>((size_t) keys * nb);
    store_q4(dk, kq4, kq4s, width, 0, keys, nullptr);
    store_q4(dv, vq4, vq4s, width, 0, keys, nullptr);
    ck(cudaDeviceSynchronize(), "stores");

    // The caches' bytes back to the host, dequantized with the documented layouts.
    std::vector<uint16_t> hf16((size_t) keys * width), hvf16((size_t) keys * width);
    std::vector<int8_t> hq8((size_t) keys * width), hvq8((size_t) keys * width);
    std::vector<uint16_t> hq8s((size_t) keys * nb), hvq8s((size_t) keys * nb);
    std::vector<uint8_t> hq4((size_t) keys * width / 2), hvq4((size_t) keys * width / 2);
    std::vector<uint16_t> hq4s((size_t) keys * nb), hvq4s((size_t) keys * nb);
    ck(cudaMemcpy(hf16.data(), kf16, sizeof(uint16_t) * hf16.size(), cudaMemcpyDeviceToHost), "kf16");
    ck(cudaMemcpy(hvf16.data(), vf16, sizeof(uint16_t) * hvf16.size(), cudaMemcpyDeviceToHost), "vf16");
    ck(cudaMemcpy(hq8.data(), kq8, sizeof(int8_t) * hq8.size(), cudaMemcpyDeviceToHost), "kq8");
    ck(cudaMemcpy(hvq8.data(), vq8, sizeof(int8_t) * hvq8.size(), cudaMemcpyDeviceToHost), "vq8");
    ck(cudaMemcpy(hq8s.data(), kq8s, sizeof(uint16_t) * hq8s.size(), cudaMemcpyDeviceToHost), "kq8s");
    ck(cudaMemcpy(hvq8s.data(), vq8s, sizeof(uint16_t) * hvq8s.size(), cudaMemcpyDeviceToHost), "vq8s");
    ck(cudaMemcpy(hq4.data(), kq4, sizeof(uint8_t) * hq4.size(), cudaMemcpyDeviceToHost), "kq4");
    ck(cudaMemcpy(hvq4.data(), vq4, sizeof(uint8_t) * hvq4.size(), cudaMemcpyDeviceToHost), "vq4");
    ck(cudaMemcpy(hq4s.data(), kq4s, sizeof(uint16_t) * hq4s.size(), cudaMemcpyDeviceToHost), "kq4s");
    ck(cudaMemcpy(hvq4s.data(), vq4s, sizeof(uint16_t) * hvq4s.size(), cudaMemcpyDeviceToHost), "vq4s");

    const auto k16 = deq_f16(hf16.data(), keys, width), v16 = deq_f16(hvf16.data(), keys, width);
    const auto k8 = deq_q8(hq8.data(), hq8s.data(), keys, width), v8 = deq_q8(hvq8.data(), hvq8s.data(), keys, width);
    const auto k4 = deq_q4(hq4.data(), hq4s.data(), keys, width), v4 = deq_q4(hvq4.data(), hvq4s.data(), keys, width);

    const auto ref16 = ref_attend(q, r, sink, rel_bias, k16, v16, scale, n_head, n_kv, dim, n_rel, extent, pos, rows);
    const auto ref8 = ref_attend(q, r, sink, rel_bias, k8, v8, scale, n_head, n_kv, dim, n_rel, extent, pos, rows);
    const auto ref4 = ref_attend(q, r, sink, rel_bias, k4, v4, scale, n_head, n_kv, dim, n_rel, extent, pos, rows);

    // The scratch ink_attend() asks for: one token's scores over the whole span.
    const size_t scratch = ink_attend_floats(n_head, n_kv, dim, (int64_t) keys);
    float* dscore = dev<float>(scratch);

    // One lane: the format's pointers, as inkling2_kernels.hpp documents them.
    const auto run = [&](InkKvFmt fmt, Kvq4 kk, Kvq4 vv) {
        InkAttn a;
        a.q = dq;
        a.r = dr;
        a.sink = dsink;
        a.keys = kk;
        a.vals = vv;
        a.fmt = fmt;
        a.rel_bias = drel;
        a.gate = nullptr;
        a.rotate = false;
        a.out = dout;
        a.score = dscore;
        a.score_n = scratch;
        a.pos = pos;
        a.rows = rows;
        a.n_head = n_head;
        a.n_kv = n_kv;
        a.dim = dim;
        a.n_rel = n_rel;
        a.extent = extent;
        a.window = 0;
        a.ring = 0;
        a.scale = scale;
        ink_attend(a, nullptr);
        ck(cudaGetLastError(), "ink_attend");
        ck(cudaDeviceSynchronize(), "ink_attend");
        std::vector<float> ho((size_t) rows * n_head * dim);
        ck(cudaMemcpy(ho.data(), dout, sizeof(float) * ho.size(), cudaMemcpyDeviceToHost), "out");
        return ho;
    };

    const auto o16 = run(InkKvFmt::kFp16, Kvq4{(const uint8_t*) kf16, nullptr}, Kvq4{(const uint8_t*) vf16, nullptr});
    const auto o8 = run(InkKvFmt::kQ8_0, Kvq4{(const uint8_t*) kq8, kq8s}, Kvq4{(const uint8_t*) vq8, vq8s});
    const auto o4 = run(InkKvFmt::kQ4_0, Kvq4{kq4, kq4s}, Kvq4{vq4, vq4s});

    std::printf("ink_kv_fmt_test: %d tokens over %d keys, %d heads of %d on %d key heads, %d relative values\n", rows,
                keys, n_head, dim, n_kv, n_rel);
    std::printf("  host spreads of the caches: q8_0 |dK| %.3e |dV| %.3e; q4_0 |dK| %.3e |dV| %.3e\n",
                worst_abs(k8, k16), worst_abs(v8, v16), worst_abs(k4, k16), worst_abs(v4, v16));

    // 1. Every lane against the reference of its own cache's bytes.  1e-3 is far above the float sums' error
    //    (the host is double, the card float) and far below a wrong-format read, which is order 1.
    report("fp16", "vs host reference of its cache", worst_abs(widen(o16), ref16), 1e-3);
    report("q8_0", "vs host reference of its cache", worst_abs(widen(o8), ref8), 1e-3);
    report("q4_0", "vs host reference of its cache", worst_abs(widen(o4), ref4), 2e-3);   // coarser nibbles

    // 2. The quantized lanes against the fp16 lane.  The bound is honest about quantization: how far apart the
    //    two host references are for the same inputs, plus each kernel's own float error (1e-3, 2e-3).
    report("q8_0", "vs fp16 lane (ref spread + 2e-3)", worst_abs(widen(o8), widen(o16)),
           worst_abs(ref8, ref16) + 2e-3);
    report("q4_0", "vs fp16 lane (ref spread + 2e-3)", worst_abs(widen(o4), widen(o16)),
           worst_abs(ref4, ref16) + 2e-3);

    ck(cudaFree(dq), "free");
    ck(cudaFree(dr), "free");
    ck(cudaFree(dsink), "free");
    ck(cudaFree(drel), "free");
    ck(cudaFree(dout), "free");
    ck(cudaFree(dk), "free");
    ck(cudaFree(dv), "free");
    ck(cudaFree(kf16), "free");
    ck(cudaFree(vf16), "free");
    ck(cudaFree(kq8), "free");
    ck(cudaFree(vq8), "free");
    ck(cudaFree(kq8s), "free");
    ck(cudaFree(vq8s), "free");
    ck(cudaFree(kq4), "free");
    ck(cudaFree(vq4), "free");
    ck(cudaFree(kq4s), "free");
    ck(cudaFree(vq4s), "free");
    ck(cudaFree(dscore), "free");

    if (fails) {
        std::printf("FAIL: %d check(s)\n", fails);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
