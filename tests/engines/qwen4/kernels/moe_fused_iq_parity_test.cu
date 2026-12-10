// tests/engines/qwen4/kernels/moe_fused_iq_parity_test.cu
//
// qwen4_moe_fused_iq_parity_test: the fused IQ MoE pair (kernels/moe/moe_fused_iq.cu, moe_fused_iq_launch)
// must give the unfused sequence's bytes, and must be two launches.  Three laws:
//   - gate+up: for a synthetic routing of random experts, every entry's Q8_1 intermediate row is
//     native_mmvq(IQ4_XS, gate, ...) then native_mmvq(IQ4_XS, up, ...) then swiglu_clamp() then
//     native_quantize_q8_1()'s block, byte for byte.  The pair keeps the type's native_mmvq ncols = 1
//     layout, so equality is exact, not a tolerance; the worst relative difference of `out` is printed
//     so a future retiling is visible.
//   - down: every entry's down row is native_mmvq(Q5_K, down, hq, ..., ncols = 1)'s, float for float.
//   - launches and refusal: an accepted call reports 2 (moe_fused_iq_last_launches), a refused one 0.
//     An unsupported gate or down type, a width that is not whole super-blocks, a row stride that is not
//     the type's, and an unset pointer all leave nothing enqueued, so the caller keeps today's sequence.
//
// The pair: IQ4_XS (23, 136 B a 256-value block) gate/up and Q5_K (13, 176 B a 256-value block) down,
// the UD-Q4_K_M expert pair, quoted from kernels/moe/moe_fused_iq.hpp.  4 and 32 rows: 1,024 tokens'
// decode groups are 1..32 entries, and a prompt call's groups are wider.
//
// Needs a card; skips 77 with a printed reason when there is none.  Register with:
//   hyper_add_suite_test(qwen4_moe_fused_iq_parity_test tests/engines/qwen4/kernels/moe_fused_iq_parity_test.cu
//                        src/hyper/arch/qwen4/kernels/moe/moe_fused_iq.cu
//                        src/hyper/arch/qwen4/kernels/misc/kernels.cu
//                        src/hyper/arch/qwen4/kernels/native/native_mmvq.cu)
// and the include directories the other qwen4 kernel tests carry.

#include "kernels/moe/moe_fused_iq.hpp"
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

// One superblock's values and bytes for the pair's two GGUF types (136/176 bytes).
int type_qk(int t) { return t == 23 || t == 13 ? 256 : 0; }
int type_bytes(int t) { return t == 23 ? 136 : t == 13 ? 176 : 0; }

// A matrix of `n_out` rows of `n_in` values in type t's GGUF block layout.  Random codes; the per-block
// scale fields are small finite halves, so a NaN cannot hide a mismatch.
std::vector<uint8_t> quant_matrix(int t, int n_in, int n_out) {
    const int qk = type_qk(t), bb = type_bytes(t);
    const int nb = n_in / qk;
    std::vector<uint8_t> w((size_t) nb * n_out * bb);
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = w.data() + ((size_t) r * nb + b) * bb;
            for (int i = 0; i < bb; ++i) blk[i] = (uint8_t) next_u32();
            const __half d = __float2half(0.01f + 0.002f * (float) (next_u32() % 16));
            if (t == 23) {   // one fp16 block scale
                std::memcpy(blk, &d, 2);
            } else {         // Q5_K: dm = (d, min)
                const __half m = __float2half(0.002f * (float) (next_u32() % 16));
                std::memcpy(blk, &d, 2);
                std::memcpy(blk + 2, &m, 2);
            }
        }
    return w;
}

// The routing of `rows` tokens over kExperts, kUsed picks each, grouped by expert id: the caller's plan.
struct Routing {
    std::vector<int32_t> ex, tok, slot;      // an entry's expert, token and place in the entry arrays
    std::vector<int32_t> grp_expert, grp_start;
    int count = 0;                           // entries, one an expert applied to one token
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
    r.count = at;
    r.n_groups = (int) r.grp_expert.size();
    return r;
}

// The unfused sequence, one entry at a time, in the engine's own order: gate, up, SwiGLU, the Q8_1
// image, down.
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
        hyper::kernels::swiglu_clamp(g.data(), u.data(), h.data(), ff, kLimit, s);
        void* hq = (uint8_t*) hq_ref + (size_t) i * hq_row;
        hyper::kernels::native_quantize_q8_1(h.data(), hq, ff, 1, s);
        hyper::kernels::native_mmvq(d_type, down[(size_t) e], hq, out_ref + (size_t) i * embd, ff, embd, 1, s);
    }
}

void run_case(int rows, int gu_type, int d_type, int embd, int ff) {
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

    const Routing r = route_by_expert(rows, nullptr);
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

    // the pair: the group table on the card, exactly as rows.cpp uploads it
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

    hyper::qwen4::MoeFusedIqArgs a;
    a.gu_type = (uint32_t) gu_type;
    a.down_type = (uint32_t) d_type;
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

    hyper::qwen4::moe_fused_iq_launch(a, s);
    check_eq(hyper::qwen4::moe_fused_iq_last_launches(), 2, "rows: the pair is two launches");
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
    hyper::qwen4::MoeFusedIqArgs bad = a;
    bad.out = nullptr;
    hyper::qwen4::moe_fused_iq_launch(bad, s);
    check_eq(hyper::qwen4::moe_fused_iq_last_launches(), 0, "refusal: a null output reports no launches");
    bad = a;
    bad.gu_type = 12;   // Q4_K: the pair is IQ4_XS gate/up only
    hyper::qwen4::moe_fused_iq_launch(bad, s);
    check_eq(hyper::qwen4::moe_fused_iq_last_launches(), 0, "refusal: an unsupported gate type reports no launches");
    bad = a;
    bad.down_type = 12;   // Q4_K down: the pair is Q5_K down only
    hyper::qwen4::moe_fused_iq_launch(bad, s);
    check_eq(hyper::qwen4::moe_fused_iq_last_launches(), 0, "refusal: an unsupported down type reports no launches");
    bad = a;
    bad.gu_row = (size_t) gu_row + 2;   // a padded row: not the layout the kernel reads
    hyper::qwen4::moe_fused_iq_launch(bad, s);
    check_eq(hyper::qwen4::moe_fused_iq_last_launches(), 0, "refusal: a row stride that is not the type's is refused");
    bad = a;
    bad.n_embd = embd + 1;
    hyper::qwen4::moe_fused_iq_launch(bad, s);
    check_eq(hyper::qwen4::moe_fused_iq_last_launches(), 0, "refusal: a width that is not whole blocks is refused");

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
        std::printf("qwen4_moe_fused_iq_parity_test: skip 77, needs a CUDA card\n");
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        (void) cudaGetLastError();
        std::printf("qwen4_moe_fused_iq_parity_test: skip 77, needs a CUDA card\n");
        return 77;
    }
    std::printf("qwen4_moe_fused_iq_parity_test on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    // the support predicate: IQ4_XS gate/up with Q5_K down, at widths whole super-blocks
    check(hyper::qwen4::moe_fused_iq_supported(512, 256, 23, 13), "support: IQ4_XS gate/up with Q5_K down is taken");
    check(hyper::qwen4::moe_fused_iq_supported(2048, 512, 23, 13), "support: Qwen4's 2048 / 512 is taken");
    check(!hyper::qwen4::moe_fused_iq_supported(512, 256, 12, 13), "support: a Q4_K gate is refused");
    check(!hyper::qwen4::moe_fused_iq_supported(512, 256, 23, 12), "support: a Q4_K down is refused");
    check(!hyper::qwen4::moe_fused_iq_supported(512, 255, 23, 13), "support: a width off the super-block is refused");

    // the pair at decode-group width and at prompt-group width
    run_case(4, 23, 13, 512, 256);
    run_case(32, 23, 13, 512, 256);
    run_case(4, 23, 13, 2048, 512);
    run_case(32, 23, 13, 2048, 512);
    return hyper::test::report("qwen4_moe_fused_iq_parity_test");
}
