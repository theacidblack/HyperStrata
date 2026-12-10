// tests/engines/qwen4/kernels/moe_fused_parity_test.cu
//
// HYPER_QWEN4_MOE_FUSED: the grouped expert path's fused pair (kernels/misc/kernels.cu, moe_fused_q8_0) must give the
// unfused sequence's bytes, and must be two launches.  Four laws:
//   - gate+up: for a synthetic routing of random experts of the type under test, every entry's Q8_1 intermediate row is
//     native_mmvq(gu_type, gate, ...) then native_mmvq(gu_type, up, ...) then swiglu_clamp() then
//     native_quantize_q8_1()'s block, byte for byte.  The pair keeps the type's native_mmvq ncols = 1 layout (a
//     thread's blocks, its ints of a block, the three cross-warp partials and the warp tree), so equality is exact,
//     not a tolerance; the worst relative difference is printed so a future retiling is visible.
//   - down: every entry's down row is native_mmvq(d_type, down, hq, ..., ncols = 1)'s, float for float.
//   - launches: an accepted call reports 2 (moe_fused_last_launches), a refused one 0.
//   - refusal: a type the pair does not carry, a width that is not whole blocks, a row stride that is not the type's,
//     and an unset pointer all return false with nothing enqueued, so the caller keeps today's sequence.
//
// The types: Q8_0 (8, the control), IQ4_XS (23), Q4_K (12), Q5_K (13).  IQ4_XS gate/up with Q5_K down is the
// UD-Q4_K_M expert pair.  4 and 32 rows: 1,024 tokens' decode groups are 1..32 entries, and a prompt call's groups
// are wider.
//
// Needs a card; skips 77 with a printed reason when there is none.  Register with:
//   hyper_add_suite_test(qwen4_moe_fused_parity_test tests/engines/qwen4/kernels/moe_fused_parity_test.cu
//                        src/hyper/arch/qwen4/kernels/misc/kernels.cu
//                        src/hyper/arch/qwen4/kernels/native/native_mmvq.cu)
// and the include directories the other qwen4 kernel tests carry.

#include "kernels/misc/kernels.hpp"
#include "kernels/native/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#include "check.hpp"

using hyper::test::check;
using hyper::test::check_eq;

namespace {

constexpr int kExperts = 8;
constexpr int kUsed = 2;        // experts a token routes to
constexpr float kLimit = 7.0f;  // the SwiGLU clamp

uint32_t rng = 0x51ed270bu;
uint32_t next_u32() {
    rng = rng * 1664525u + 1013904223u;
    return rng;
}
float next_unit() { return float(next_u32() >> 8) / float(1u << 24) - 0.5f; }   // [-0.5, 0.5)

void* dmalloc_bytes(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) {
        std::printf("skip: cudaMalloc of %zu bytes failed\n", n);
        std::exit(77);
    }
    return p;
}

// One superblock's values and bytes for a GGML type the pair carries (34/136/144/176 bytes).
int type_qk(int t) { return t == 8 ? 32 : 256; }
int type_bytes(int t) { return t == 8 ? 34 : t == 23 ? 136 : t == 12 ? 144 : 176; }

// A matrix of `n_out` rows of `n_in` values in type t's GGUF block layout.  Random codes; the per-block scale
// fields are small finite halves, so a NaN cannot hide a mismatch.
std::vector<uint8_t> quant_matrix(int t, int n_in, int n_out) {
    const int qk = type_qk(t), bb = type_bytes(t);
    const int nb = n_in / qk;
    std::vector<uint8_t> w((size_t) nb * n_out * bb);
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = w.data() + ((size_t) r * nb + b) * bb;
            for (int i = 0; i < bb; ++i) blk[i] = (uint8_t) next_u32();
            const __half d = __float2half(0.01f + 0.002f * (float) (next_u32() % 16));
            if (t == 8 || t == 23) {   // one fp16 block scale
                std::memcpy(blk, &d, 2);
            } else {                   // Q4_K / Q5_K: dm = (d, min)
                const __half m = __float2half(0.002f * (float) (next_u32() % 16));
                std::memcpy(blk, &d, 2);
                std::memcpy(blk + 2, &m, 2);
            }
        }
    return w;
}

struct Case {
    int rows = 0;
    int count = 0;   // entries, one an expert applied to one token
    int n_groups = 0;
};

// The routing of `rows` tokens over kExperts, kUsed picks each, grouped by expert id: the host's plan for the pair.
struct Routing {
    std::vector<int32_t> ex, tok, slot;      // an entry's expert, token and place in the entry arrays
    std::vector<int32_t> grp_expert, grp_start;
    int n_groups = 0;
};

Routing route_by_expert(int rows, int* seed) {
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
        for (int k = 0; k < kUsed; ++k) by_e[(size_t) picks[k]].push_back({t, k});
    }
    (void) seed;
    int at = 0;
    for (int e = 0; e < kExperts; ++e) {
        if (by_e[(size_t) e].empty()) continue;
        r.grp_expert.push_back(e);
        r.grp_start.push_back(at);
        for (const auto& [t, k] : by_e[(size_t) e]) {
            r.ex.push_back(e);
            r.tok.push_back(t);
            r.slot.push_back(at);
            ++at;
        }
    }
    r.grp_start.push_back(at);
    r.n_groups = (int) r.grp_expert.size();
    return r;
}

// The unfused sequence, one entry at a time, in the engine's own order: gate, up, SwiGLU, the Q8_1 image, down.
void unfused(const std::vector<void*>& gate, const std::vector<void*>& up, const std::vector<void*>& down,
             const Routing& r, const void* xq, void* hq_ref, float* out_ref, int gu_type, int d_type, int embd,
             int ff, cudaStream_t s) {
    const size_t xq_row = hyper::kernels::native_q8_1_bytes(embd);
    const size_t hq_row = hyper::kernels::native_q8_1_bytes(ff);
    std::vector<float> g((size_t) ff), u((size_t) ff), h((size_t) ff);
    for (int i = 0; i < r.count; ++i) {
        const int e = r.ex[(size_t) i];
        const void* x = (const uint8_t*) xq + (size_t) r.tok[(size_t) i] * xq_row;
        hyper::kernels::native_mmvq(gu_type, gate[(size_t) e], x, g.data(), embd, ff, 1, s);
        hyper::kernels::native_mmvq(gu_type, up[(size_t) e], x, u.data(), embd, ff, 1, s);
        hyper::swiglu_clamp(g.data(), u.data(), h.data(), ff, kLimit, s);
        void* hq = (uint8_t*) hq_ref + (size_t) i * hq_row;
        hyper::kernels::native_quantize_q8_1(h.data(), hq, ff, 1, s);
        hyper::kernels::native_mmvq(d_type, down[(size_t) e], hq, out_ref + (size_t) i * embd, ff, embd, 1, s);
    }
}

void run_case(int rows, int* seed, int gu_type, int d_type, int embd, int ff) {
    const int gu_row = (embd / type_qk(gu_type)) * type_bytes(gu_type);
    const int d_row = (ff / type_qk(d_type)) * type_bytes(d_type);
    const size_t blob = (size_t) ff * gu_row * 2 + (size_t) embd * d_row;   // gate | up | down

    std::vector<std::vector<uint8_t>> host((size_t) kExperts);
    std::vector<void*> dev((size_t) kExperts), gate((size_t) kExperts), up((size_t) kExperts), down((size_t) kExperts);
    for (int e = 0; e < kExperts; ++e) {
        std::vector<uint8_t> g = quant_matrix(gu_type, embd, ff), u = quant_matrix(gu_type, embd, ff);
        std::vector<uint8_t> d = quant_matrix(d_type, ff, embd);
        host[(size_t) e].assign(blob, 0);
        std::memcpy(host[(size_t) e].data(), g.data(), g.size());
        std::memcpy(host[(size_t) e].data() + (size_t) ff * gu_row, u.data(), u.size());
        std::memcpy(host[(size_t) e].data() + 2 * (size_t) ff * gu_row, d.data(), d.size());
        dev[(size_t) e] = dmalloc_bytes(blob);
        cudaMemcpy(dev[(size_t) e], host[(size_t) e].data(), blob, cudaMemcpyHostToDevice);
        gate[(size_t) e] = dev[(size_t) e];
        up[(size_t) e] = (uint8_t*) dev[(size_t) e] + (size_t) ff * gu_row;
        down[(size_t) e] = (uint8_t*) dev[(size_t) e] + 2 * (size_t) ff * gu_row;
    }

    const Routing r = route_by_expert(rows, seed);
    check(r.n_groups > 0 && r.count == rows * kUsed, "the routing makes one group an expert and one entry a pick");

    // the activations, Q8_1 as the engine's router leaves them
    std::vector<float> x((size_t) rows * embd);
    for (float& v : x) v = next_unit() * 8.0f;
    const size_t xq_row = hyper::kernels::native_q8_1_bytes(embd);
    const size_t hq_row = hyper::kernels::native_q8_1_bytes(ff);
    void* xq = dmalloc_bytes((size_t) rows * xq_row);
    void* xf = dmalloc_bytes((size_t) rows * embd * sizeof(float));
    cudaMemcpy(xf, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);

    void* hq_ref = dmalloc_bytes((size_t) r.count * hq_row);
    void* hq_fused = dmalloc_bytes((size_t) r.count * hq_row);
    float* out_ref = (float*) dmalloc_bytes((size_t) r.count * embd * sizeof(float));
    float* out_fused = (float*) dmalloc_bytes((size_t) r.count * embd * sizeof(float));
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    hyper::kernels::native_quantize_q8_1(xf, xq, (int) x.size(), 1, s);
    cudaMemsetAsync(hq_ref, 0, (size_t) r.count * hq_row, s);
    cudaMemsetAsync(hq_fused, 0, (size_t) r.count * hq_row, s);
    cudaMemsetAsync(out_ref, 0, (size_t) r.count * embd * sizeof(float), s);
    cudaMemsetAsync(out_fused, 0, (size_t) r.count * embd * sizeof(float), s);

    unfused(gate, up, down, r, xq, hq_ref, out_ref, gu_type, d_type, embd, ff, s);

    // the pair: the group table on the card, exactly as moe.cpp uploads it
    const void** d_ptr = (const void**) dmalloc_bytes((size_t) r.count * sizeof(void*));
    int32_t* d_ex = (int32_t*) dmalloc_bytes((size_t) r.count * sizeof(int32_t));
    int32_t* d_start = (int32_t*) dmalloc_bytes((size_t) (r.n_groups + 1) * sizeof(int32_t));
    int32_t* d_tok = (int32_t*) dmalloc_bytes((size_t) r.count * sizeof(int32_t));
    int32_t* d_slot = (int32_t*) dmalloc_bytes((size_t) r.count * sizeof(int32_t));
    std::vector<const void*> ptr((size_t) r.count);
    for (int i = 0; i < r.count; ++i) ptr[(size_t) i] = dev[(size_t) r.ex[(size_t) i]];
    cudaMemcpy(d_ptr, ptr.data(), (size_t) r.count * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ex, r.ex.data(), (size_t) r.count * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_start, r.grp_start.data(), (size_t) (r.n_groups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, r.tok.data(), (size_t) r.count * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot, r.slot.data(), (size_t) r.count * sizeof(int32_t), cudaMemcpyHostToDevice);

    hyper::MoeFusedArgs a;
    a.gu_type = gu_type;
    a.d_type = d_type;
    a.table = d_ptr;
    a.grp_expert = d_ex;
    a.grp_start = d_start;
    a.ent_tok = d_tok;
    a.ent_slot = d_slot;
    a.xq = xq;
    a.hq = hq_fused;
    a.out = out_fused;
    a.n_groups = r.n_groups;
    a.n_embd = embd;
    a.n_ff = ff;
    a.up_off = (size_t) ff * gu_row;
    a.gu_row = (size_t) gu_row;
    a.down_off = 2 * (size_t) ff * gu_row;
    a.d_row = (size_t) d_row;
    a.limit = kLimit;

    const bool ran = hyper::moe_fused_q8_0(a, s);
    check(ran, "rows: an accepted call runs");
    check_eq(hyper::moe_fused_last_launches(), 2, "rows: the pair is two launches");
    cudaStreamSynchronize(s);

    std::vector<uint8_t> hr((size_t) r.count * hq_row), hf((size_t) r.count * hq_row);
    cudaMemcpy(hr.data(), hq_ref, hr.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(hf.data(), hq_fused, hf.size(), cudaMemcpyDeviceToHost);
    check(std::memcmp(hr.data(), hf.data(), hr.size()) == 0,
          "rows: the fused Q8_1 image is native_quantize_q8_1's bytes, entry for entry");

    std::vector<float> orf((size_t) r.count * embd), off((size_t) r.count * embd);
    cudaMemcpy(orf.data(), out_ref, orf.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(off.data(), out_fused, off.size() * sizeof(float), cudaMemcpyDeviceToHost);
    double worst = 0.0;
    bool same = true;
    for (size_t i = 0; i < orf.size(); ++i) {
        if (std::memcmp(&orf[i], &off[i], sizeof(float)) != 0) same = false;
        const double d = std::fabs((double) orf[i] - (double) off[i]);
        const double m = std::fabs((double) orf[i]);
        if (m > 0.0) worst = std::max(worst, d / m);
    }
    check(same, "rows: the fused down rows are native_mmvq's floats");
    std::printf("types gu=%d d=%d rows=%d entries=%d groups=%d: worst relative difference %.3g\n", gu_type, d_type,
                rows, r.count, r.n_groups, worst);

    // a refused call enqueues nothing and says so, so the caller keeps today's sequence
    hyper::MoeFusedArgs bad = a;
    bad.out = nullptr;
    check(!hyper::moe_fused_q8_0(bad, s), "refusal: a null output is refused");
    check_eq(hyper::moe_fused_last_launches(), 0, "refusal: a refused call reports no launches");
    bad = a;
    bad.gu_type = 14;   // Q6_K: the pair has no row dot for it
    check(!hyper::moe_fused_q8_0(bad, s), "refusal: an unsupported gate type is refused");
    check_eq(hyper::moe_fused_last_launches(), 0, "refusal: an unsupported type reports no launches");
    bad = a;
    bad.gu_row = (size_t) gu_row + 2;   // a padded row: not the layout the kernel reads
    check(!hyper::moe_fused_q8_0(bad, s), "refusal: a row stride that is not the type's is refused");
    bad = a;
    bad.n_embd = embd + 1;
    check(!hyper::moe_fused_q8_0(bad, s), "refusal: a width that is not whole blocks is refused");

    cudaStreamDestroy(s);
    for (int e = 0; e < kExperts; ++e) cudaFree(dev[(size_t) e]);
    cudaFree(xq);
    cudaFree(xf);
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
        std::printf("qwen4_moe_fused_parity_test: skip 77, needs a CUDA card\n");
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        (void) cudaGetLastError();
        std::printf("qwen4_moe_fused_parity_test: skip 77, needs a CUDA card\n");
        return 77;
    }
    std::printf("qwen4_moe_fused_parity_test on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    // the support predicate: the types with a row dot, at widths whole blocks
    check(hyper::moe_fused_supported(8, 8, 256, 64), "support: Q8_0 gate, up and down are taken");
    check(hyper::moe_fused_supported(23, 13, 512, 256), "support: IQ4_XS gate/up with Q5_K down is taken");
    check(hyper::moe_fused_supported(23, 8, 512, 256), "support: IQ4_XS gate/up with Q8_0 down is taken");
    check(hyper::moe_fused_supported(12, 12, 512, 256), "support: Q4_K gate/up and down are taken");
    check(!hyper::moe_fused_supported(14, 8, 512, 256), "support: Q6_K is refused");
    check(!hyper::moe_fused_supported(8, 13, 512, 255), "support: a width off the block is refused");
    check(!hyper::moe_fused_supported(8, 8, 257, 64), "support: a width off Q8_0's block is refused");

    int seed = 1;
    // Q8_0, the control arm: 256 / 64 as it has always been
    run_case(4, &seed, 8, 8, 256, 64);
    run_case(32, &seed, 8, 8, 256, 64);
    // IQ4_XS gate/up: alone, and with Q5_K down, the UD-Q4_K_M pair
    run_case(4, &seed, 23, 23, 512, 256);
    run_case(32, &seed, 23, 23, 512, 256);
    run_case(4, &seed, 23, 13, 512, 256);
    run_case(32, &seed, 23, 13, 512, 256);
    // Q4_K gate/up and down
    run_case(4, &seed, 12, 12, 512, 256);
    run_case(32, &seed, 12, 12, 512, 256);
    return hyper::test::report("qwen4_moe_fused_parity_test");
}
