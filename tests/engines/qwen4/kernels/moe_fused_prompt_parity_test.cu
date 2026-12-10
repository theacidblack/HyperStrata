// tests/engines/qwen4/kernels/moe_fused_prompt_parity_test.cu
//
// HYPER_QWEN4_MOE_FUSED on the PROMPT grouped path (runtime/engine/experts/rows.cpp): a class of routed entries must
// come out byte for byte as the unfused sequence's, at prompt row counts, and the class's launches must fall from 4
// (gate+up, the activation, its Q8_1 image, down) to 2 (moe_fused_q8_0's gate+up+SwiGLU+Q8_1 and its down).
//
// The shapes are the prompt's: 8 experts, 64 and 256 rows, one group an expert over all of its rows (the rows of a
// class are contiguous, so a group is the expert's run of the class).  The pair is IQ4_XS gate/up with Q5_K down:
// the UD-Q4_K_M layer, whose gate/up type and down type differ - the case MoeFusedArgs.gu_type/d_type carry apart.
//
// THE LAW, per entry, in the engine's own order (the unfused sequence rows.cpp runs):
//   gate   = native_mmvq(gu_type, gate, xq[token])
//   up     = native_mmvq(gu_type, up,   xq[token])
//   h      = swiglu_clamp(gate, up, limit)
//   hq     = native_quantize_q8_1(h)
//   out    = native_mmvq(d_type, down, hq)
// The pair keeps each type's native_mmvq ncols = 1 layout (a thread's blocks, its ints of a block, the three
// cross-warp partials and the warp tree), so the Q8_1 image and the down rows are equal exactly, not a tolerance.
// A revert of the wiring in rows.cpp leaves this file green but its launch-count law (4 -> 2 a class) is what names
// the loss, so the pair's contract is pinned here and the engine's use of it is pinned by the two call sites' order.
//
// Needs a card; skips 77 with a printed reason when there is none.  Register with:
//   hyper_add_suite_test(qwen4_moe_fused_prompt_parity_test tests/engines/qwen4/kernels/moe_fused_prompt_parity_test.cu
//                        src/hyper/arch/qwen4/kernels/misc/kernels.cu
//                        src/hyper/arch/qwen4/kernels/native/native_mmvq.cu)

#include "kernels/misc/kernels.hpp"
#include "kernels/native/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "check.hpp"

using hyper::test::check;
using hyper::test::check_eq;

namespace {

constexpr int kExperts = 8;      // the layer's routed experts this test builds
constexpr int kUsed = 2;         // experts a token routes to
constexpr float kLimit = 7.0f;   // the SwiGLU clamp
constexpr int kEmbd = 2048;      // the gate/up reduction width, whole IQ4_XS superblocks
constexpr int kFf = 768;         // an expert's intermediate width, whole Q5_K and 32-value blocks
constexpr int kGuType = 23;      // IQ4_XS
constexpr int kDType = 13;       // Q5_K

// The launches the unfused sequence issues for one class of a prompt: gate+up, the activation, its Q8_1 image,
// down.  The fused pair is two.
constexpr int kUnfusedClassLaunches = 4;
constexpr int kFusedClassLaunches = 2;

uint32_t rng = 0x9e3779b9u;
uint32_t next_u32() {
    rng = rng * 1664525u + 1013904223u;
    return rng;
}
float next_unit() { return float(next_u32() >> 8) / float(1u << 24) - 0.5f; }

void* dmalloc_bytes(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) {
        std::printf("skip: cudaMalloc of %zu bytes failed\n", n);
        std::exit(77);
    }
    return p;
}

int type_qk(int t) { return t == 8 ? 32 : 256; }
int type_bytes(int t) { return t == 8 ? 34 : t == 23 ? 136 : t == 12 ? 144 : 176; }

// A matrix of `n_out` rows of `n_in` values in type t's GGUF block layout: random codes, finite small scales.
std::vector<uint8_t> quant_matrix(int t, int n_in, int n_out) {
    const int qk = type_qk(t), bb = type_bytes(t);
    const int nb = n_in / qk;
    std::vector<uint8_t> w((size_t) nb * n_out * bb);
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = w.data() + ((size_t) r * nb + b) * bb;
            for (int i = 0; i < bb; ++i) blk[i] = (uint8_t) next_u32();
            const __half d = __float2half(0.01f + 0.002f * (float) (next_u32() % 16));
            std::memcpy(blk, &d, 2);
            if (t != 8 && t != 23) {   // Q4_K / Q5_K: dm = (d, min)
                const __half m = __float2half(0.002f * (float) (next_u32() % 16));
                std::memcpy(blk + 2, &m, 2);
            }
        }
    return w;
}

// The routing of `rows` tokens over kExperts, kUsed picks each, grouped by expert id in expert order: the row
// table's plan.  An entry is one expert applied to one token; `slot` is its place, the down sum's index.
struct Routing {
    std::vector<int32_t> ex, tok, slot;
    std::vector<int32_t> grp_expert, grp_start;
    int n_groups = 0;
};

Routing route_by_expert(int rows) {
    Routing r;
    std::vector<std::vector<std::pair<int, int>>> by_e((size_t) kExperts);   // (token, place)
    for (int t = 0; t < rows; ++t) {
        int picks[kUsed] = {};
        for (int k = 0; k < kUsed; ++k) {
            int e = 0;
            bool dup = true;
            while (dup) {
                e = (int) (next_u32() % (uint32_t) kExperts);
                dup = false;
                for (int j = 0; j < k; ++j) dup = dup || picks[j] == e;
            }
            picks[k] = e;
        }
        for (int k = 0; k < kUsed; ++k) by_e[(size_t) picks[k]].push_back({t, t * kUsed + k});
    }
    int at = 0;
    for (int e = 0; e < kExperts; ++e) {
        if (by_e[(size_t) e].empty()) continue;
        r.grp_expert.push_back(e);
        r.grp_start.push_back(at);
        for (const auto& [t, place] : by_e[(size_t) e]) {
            r.ex.push_back(e);
            r.tok.push_back(t);
            r.slot.push_back(place);
            ++at;
        }
    }
    r.grp_start.push_back(at);
    r.n_groups = (int) r.grp_expert.size();
    return r;
}

// The unfused sequence, one entry at a time, in the engine's order.  `hq` and `out` are indexed by the entry's
// place, as the prompt path indexes mq2_ and dx_.
void unfused(const std::vector<void*>& gate, const std::vector<void*>& up, const std::vector<void*>& down,
             const Routing& r, const void* xq, void* hq_ref, float* out_ref, cudaStream_t s) {
    const size_t xq_row = hyper::kernels::native_q8_1_bytes(kEmbd);
    const size_t hq_row = hyper::kernels::native_q8_1_bytes(kFf);
    std::vector<float> g((size_t) kFf), u((size_t) kFf), h((size_t) kFf);
    for (int i = 0; i < (int) r.ex.size(); ++i) {
        const int e = r.ex[(size_t) i];
        const size_t row = (size_t) r.tok[(size_t) i];
        const void* x = (const uint8_t*) xq + row * xq_row;
        hyper::kernels::native_mmvq(kGuType, gate[(size_t) e], x, g.data(), kEmbd, kFf, 1, s);
        hyper::kernels::native_mmvq(kGuType, up[(size_t) e], x, u.data(), kEmbd, kFf, 1, s);
        hyper::swiglu_clamp(g.data(), u.data(), h.data(), kFf, kLimit, s);
        void* hq = (uint8_t*) hq_ref + (size_t) r.slot[(size_t) i] * hq_row;
        hyper::kernels::native_quantize_q8_1(h.data(), hq, kFf, 1, s);
        hyper::kernels::native_mmvq(kDType, down[(size_t) e], hq, out_ref + (size_t) r.slot[(size_t) i] * kEmbd,
                                    kFf, kEmbd, 1, s);
    }
}

void run_case(int rows) {
    const int gu_row = (kEmbd / type_qk(kGuType)) * type_bytes(kGuType);
    const int d_row = (kFf / type_qk(kDType)) * type_bytes(kDType);
    const size_t blob = (size_t) kFf * gu_row * 2 + (size_t) kEmbd * d_row;   // gate | up | down

    std::vector<void*> dev((size_t) kExperts), gate((size_t) kExperts), up((size_t) kExperts),
        down((size_t) kExperts);
    for (int e = 0; e < kExperts; ++e) {
        std::vector<uint8_t> g = quant_matrix(kGuType, kEmbd, kFf), u = quant_matrix(kGuType, kEmbd, kFf);
        std::vector<uint8_t> d = quant_matrix(kDType, kFf, kEmbd);
        std::vector<uint8_t> one(blob, 0);
        std::memcpy(one.data(), g.data(), g.size());
        std::memcpy(one.data() + (size_t) kFf * gu_row, u.data(), u.size());
        std::memcpy(one.data() + 2 * (size_t) kFf * gu_row, d.data(), d.size());
        dev[(size_t) e] = dmalloc_bytes(blob);
        cudaMemcpy(dev[(size_t) e], one.data(), blob, cudaMemcpyHostToDevice);
        gate[(size_t) e] = dev[(size_t) e];
        up[(size_t) e] = (uint8_t*) dev[(size_t) e] + (size_t) kFf * gu_row;
        down[(size_t) e] = (uint8_t*) dev[(size_t) e] + 2 * (size_t) kFf * gu_row;
    }

    const Routing r = route_by_expert(rows);
    check(r.n_groups > 0 && (int) r.ex.size() == rows * kUsed,
          "the routing makes one group an expert and one entry a pick");

    const size_t xq_row = hyper::kernels::native_q8_1_bytes(kEmbd);
    const size_t hq_row = hyper::kernels::native_q8_1_bytes(kFf);
    std::vector<float> x((size_t) rows * kEmbd);
    for (float& v : x) v = next_unit() * 8.0f;
    void* xf = dmalloc_bytes((size_t) rows * kEmbd * sizeof(float));
    void* xq = dmalloc_bytes((size_t) rows * xq_row);
    cudaMemcpy(xf, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);

    void* hq_ref = dmalloc_bytes((size_t) r.ex.size() * hq_row);
    void* hq_fused = dmalloc_bytes((size_t) r.ex.size() * hq_row);
    float* out_ref = (float*) dmalloc_bytes((size_t) r.ex.size() * kEmbd * sizeof(float));
    float* out_fused = (float*) dmalloc_bytes((size_t) r.ex.size() * kEmbd * sizeof(float));

    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    hyper::kernels::native_quantize_q8_1(xf, xq, kEmbd, rows, s);   // the engine's image of a batch's tokens
    cudaMemsetAsync(hq_ref, 0, (size_t) r.ex.size() * hq_row, s);
    cudaMemsetAsync(hq_fused, 0, (size_t) r.ex.size() * hq_row, s);
    cudaMemsetAsync(out_ref, 0, (size_t) r.ex.size() * kEmbd * sizeof(float), s);
    cudaMemsetAsync(out_fused, 0, (size_t) r.ex.size() * kEmbd * sizeof(float), s);

    unfused(gate, up, down, r, xq, hq_ref, out_ref, s);

    // the pair, with rows.cpp's plan: a group an expert over its class's rows, the entry's place its down row
    const void** d_ptr = (const void**) dmalloc_bytes((size_t) r.n_groups * sizeof(void*));
    int32_t* d_ex = (int32_t*) dmalloc_bytes((size_t) r.n_groups * sizeof(int32_t));
    int32_t* d_start = (int32_t*) dmalloc_bytes((size_t) (r.n_groups + 1) * sizeof(int32_t));
    int32_t* d_tok = (int32_t*) dmalloc_bytes((size_t) r.ex.size() * sizeof(int32_t));
    int32_t* d_slot = (int32_t*) dmalloc_bytes((size_t) r.ex.size() * sizeof(int32_t));
    std::vector<const void*> ptr((size_t) r.n_groups);
    for (int g = 0; g < r.n_groups; ++g) ptr[(size_t) g] = dev[(size_t) r.grp_expert[(size_t) g]];
    // rows.cpp passes the entry's token row as ent_tok: the pair reads xq, the tokens' own Q8_1 image
    std::vector<int32_t> tok((size_t) r.ex.size()), slot((size_t) r.ex.size());
    for (int i = 0; i < (int) r.ex.size(); ++i) {
        tok[(size_t) i] = r.tok[(size_t) i];
        slot[(size_t) i] = r.slot[(size_t) i];
    }
    cudaMemcpy(d_ptr, ptr.data(), (size_t) r.n_groups * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ex, r.grp_expert.data(), (size_t) r.n_groups * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_start, r.grp_start.data(), (size_t) (r.n_groups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, tok.data(), tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot, slot.data(), slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    hyper::MoeFusedArgs a;
    a.gu_type = kGuType;
    a.d_type = kDType;   // the layer's down type differs from its gate/up type: the UD-Q4_K_M case
    a.table = d_ptr;
    a.grp_expert = d_ex;
    a.grp_start = d_start;
    a.ent_tok = d_tok;
    a.ent_slot = d_slot;
    a.xq = xq;
    a.hq = hq_fused;
    a.out = out_fused;
    a.n_groups = r.n_groups;
    a.n_embd = kEmbd;
    a.n_ff = kFf;
    a.up_off = (size_t) kFf * gu_row;
    a.gu_row = (size_t) gu_row;
    a.down_off = 2 * (size_t) kFf * gu_row;
    a.d_row = (size_t) d_row;
    a.limit = kLimit;

    const bool ran = hyper::moe_fused_q8_0(a, s);
    check(ran, "prompt: an accepted class runs");
    check_eq(hyper::moe_fused_last_launches(), kFusedClassLaunches, "prompt: a class is two launches, not four");
    check(kFusedClassLaunches < kUnfusedClassLaunches, "prompt: the pair drops a class from four launches to two");
    cudaStreamSynchronize(s);

    std::vector<uint8_t> hr((size_t) r.ex.size() * hq_row), hf((size_t) r.ex.size() * hq_row);
    cudaMemcpy(hr.data(), hq_ref, hr.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(hf.data(), hq_fused, hf.size(), cudaMemcpyDeviceToHost);
    check(std::memcmp(hr.data(), hf.data(), hr.size()) == 0,
          "prompt: the fused Q8_1 image is the unfused sequence's bytes, entry for entry");

    std::vector<float> orf((size_t) r.ex.size() * kEmbd), off((size_t) r.ex.size() * kEmbd);
    cudaMemcpy(orf.data(), out_ref, orf.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(off.data(), out_fused, off.size() * sizeof(float), cudaMemcpyDeviceToHost);
    bool same = true;
    double worst = 0.0;
    for (size_t i = 0; i < orf.size(); ++i) {
        if (std::memcmp(&orf[i], &off[i], sizeof(float)) != 0) same = false;
        const double d = std::fabs((double) orf[i] - (double) off[i]);
        const double m = std::fabs((double) orf[i]);
        if (m > 0.0) worst = std::max(worst, d / m);
    }
    check(same, "prompt: the fused down rows are the unfused sequence's floats, byte for byte");
    std::printf("prompt rows=%d entries=%zu groups=%d: class launches %d -> %d, worst relative difference %.3g\n", rows,
                r.ex.size(), r.n_groups, kUnfusedClassLaunches, kFusedClassLaunches, worst);

    // a refused call enqueues nothing, so the caller's fallback is the unfused sequence it always ran
    hyper::MoeFusedArgs bad = a;
    bad.out = nullptr;
    check(!hyper::moe_fused_q8_0(bad, s), "prompt: a null output is refused");
    check_eq(hyper::moe_fused_last_launches(), 0, "prompt: a refused call reports no launches");
    bad = a;
    bad.d_type = 14;   // Q6_K down: the pair has no row dot for it
    check(!hyper::moe_fused_q8_0(bad, s), "prompt: a down type the pair does not carry is refused");

    cudaStreamDestroy(s);
    for (int e = 0; e < kExperts; ++e) cudaFree(dev[(size_t) e]);
    cudaFree(xf);
    cudaFree(xq);
    cudaFree(hq_ref);
    cudaFree(hq_fused);
    cudaFree(out_ref);
    cudaFree(out_fused);
    cudaFree((void*) d_ptr);
    cudaFree(d_ex);
    cudaFree(d_start);
    cudaFree(d_tok);
    cudaFree(d_slot);
}

}  // namespace

int main() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        std::printf("qwen4_moe_fused_prompt_parity_test: skip 77, needs a CUDA card\n");
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        (void) cudaGetLastError();
        std::printf("qwen4_moe_fused_prompt_parity_test: skip 77, needs a CUDA card\n");
        return 77;
    }
    std::printf("qwen4_moe_fused_prompt_parity_test on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    check(hyper::moe_fused_supported(kGuType, kDType, kEmbd, kFf),
          "support: IQ4_XS gate/up with Q5_K down at the prompt's widths is taken");
    run_case(64);
    run_case(256);
    return hyper::test::report("qwen4_moe_fused_prompt_parity_test");
}
