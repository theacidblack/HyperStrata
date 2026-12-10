// tests/engines/qwen4/kernels/moe_shexp_fold_test.cu
//
// S3 (dev/src/hyper/arch/qwen4/TODO.md): the shared expert as row 0 of the routed expert grid, in slot mode.
// Five laws:
//   - the fold's shared row is today's six-call chain: gate lin, up lin, swiglu_clamp, down lin, the gate_inp lin
//     and mul_sigmoid, in the engine's own kernels (native_mmvq, native_quantize_q8_1, gemv_f32, mul_sigmoid).
//     The four products and the multiply agree to 1e-6 relative; the scalar gate is the same bits, because the fold
//     runs gemv_kernel<float>'s own 512-thread walk and block tree.
//   - the routed rows of the same grid (8 slot rows) equal separate native_mmvq launches, expert for expert, and a
//     row's weight multiplies its down product.
//   - the shared expert costs kShexpFoldLaunches (2) launches instead of kShexpChainLaunches (6): the layer loses
//     exactly 4 a block.  One fold call makes 2 launches whatever the grid holds.
//   - a fold call with a routed row that is missing its pointer is refused, with nothing enqueued.
//   - refusal by name: a gate/up type with no folded row, a shape that is not whole blocks, and a lane outside
//     kLaneRules are refused with a printed reason rather than run.
//
// Runs 1 and 4 token rows (and 8), our file's pair: IQ4_XS gate/up, Q5_K down.  Needs a card; skips 77 with a
// printed reason when there is none.  Register with:
//   add_executable(qwen4_moe_shexp_fold_test tests/engines/qwen4/kernels/moe_shexp_fold_test.cu
//                  src/hyper/arch/qwen4/experts/shexp_fold.cu
//                  src/hyper/arch/qwen4/kernels/misc/kernels.cu
//                  src/hyper/arch/qwen4/kernels/native/native_mmvq.cu)
//   target_include_directories(qwen4_moe_shexp_fold_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
//                              ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4
//                              ${CMAKE_CURRENT_SOURCE_DIR}/tests/lib ${_hyper_gg}/include ${_hyper_gg}/src
//                              ${_hyper_gpu_include_directories})
//   target_link_libraries(qwen4_moe_shexp_fold_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
//   add_test(NAME qwen4_moe_shexp_fold_test COMMAND qwen4_moe_shexp_fold_test)
//   set_tests_properties(qwen4_moe_shexp_fold_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)

#include "experts/shexp_fold.hpp"
#include "kernels/misc/kernels.hpp"
#include "kernels/native/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "check.hpp"

using hyper::test::check;

namespace {

constexpr int kEmbd = 2048;
constexpr int kNff = 512;
constexpr int kGu = 23;   // IQ4_XS gate/up
constexpr int kD = 13;    // Q5_K down
constexpr float kClamp = 7.0f;
constexpr int kSlots = 8;   // routed rows the fold's grid carries beside the shared row

int gu_row_bytes(int type, int n_embd) { return type == 8 ? (n_embd / 32) * 34 : (n_embd / 256) * 136; }
int d_row_bytes(int type, int n_ff) { return type == 8 ? (n_ff / 32) * 34 : (n_ff / 256) * 176; }
int gu_block(int type) { return type == 8 ? 34 : 136; }
int d_block(int type) { return type == 8 ? 34 : 176; }

uint32_t rng = 0x9e3779b9u;
uint32_t next_u32() { rng = rng * 1664525u + 1013904223u; return rng; }
float next_unit() { return float(next_u32() >> 8) / float(1u << 24) - 0.5f; }

void* dbytes(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) {
        std::printf("skip: cudaMalloc of %zu bytes failed\n", n);
        std::exit(77);
    }
    return p;
}

// A matrix of `rows` rows of `row_bytes` bytes: random codes, and a small finite fp16 scale at the front of every
// `block_bytes` block so a NaN cannot hide a mismatch.
void fill_matrix(std::vector<uint8_t>& m, int rows, int row_bytes, int block_bytes) {
    m.assign((size_t) rows * row_bytes, 0);
    for (auto& b : m) b = (uint8_t) (next_u32() & 0xFFu);
    const __half d = __float2half(0.010f);
    for (int r = 0; r < rows; ++r)
        for (int o = 0; o + 2 <= row_bytes; o += block_bytes) {
            uint8_t* blk = m.data() + (size_t) r * row_bytes + o;
            std::memcpy(blk, &d, 2);
        }
}

void fill_q8_1(std::vector<uint8_t>& m, size_t blocks) {
    m.assign(blocks * 36, 0);
    for (auto& b : m) b = (uint8_t) (next_u32() & 0xFFu);
    const __half d = __float2half(0.050f), s = __float2half(0.0f);
    for (size_t i = 0; i < blocks; ++i) {
        std::memcpy(m.data() + i * 36 + 0, &d, 2);
        std::memcpy(m.data() + i * 36 + 2, &s, 2);
    }
}

float rel(float a, float b) {
    const float d = std::fabs(a - b);
    const float m = std::fmax(std::fabs(a), std::fabs(b));
    return m > 0.0f ? d / m : d;
}

void run_rows(int rows) {
    const int gu_row = gu_row_bytes(kGu, kEmbd), d_row = d_row_bytes(kD, kNff);

    std::vector<uint8_t> h_gate, h_up, h_down;
    fill_matrix(h_gate, kNff, gu_row, gu_block(kGu));
    fill_matrix(h_up, kNff, gu_row, gu_block(kGu));
    fill_matrix(h_down, kEmbd, d_row, d_block(kD));
    std::vector<uint8_t> h_xq;
    fill_q8_1(h_xq, (size_t) rows * (kEmbd / 32));
    std::vector<float> h_xn((size_t) rows * kEmbd);
    for (auto& v : h_xn) v = next_unit();
    std::vector<float> h_gi(kEmbd);
    for (auto& v : h_gi) v = next_unit();

    auto* d_gate = dbytes(h_gate.size());
    auto* d_up = dbytes(h_up.size());
    auto* d_down = dbytes(h_down.size());
    auto* d_xq = dbytes(h_xq.size());
    auto* d_xn = dbytes(h_xn.size() * 4);
    auto* d_gi = dbytes(h_gi.size() * 4);
    cudaMemcpy(d_gate, h_gate.data(), h_gate.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_up, h_up.data(), h_up.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_down, h_down.data(), h_down.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xn, h_xn.data(), h_xn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gi, h_gi.data(), h_gi.size() * 4, cudaMemcpyHostToDevice);

    // ---- today's six-call chain, in the engine's own kernels: gate, up, swiglu, down, the gate_inp lin, the gate.
    auto* c_g = dbytes((size_t) rows * kNff * 4);
    auto* c_u = dbytes((size_t) rows * kNff * 4);
    auto* c_h = dbytes((size_t) rows * kNff * 4);
    auto* c_hq = dbytes((size_t) rows * (kNff / 32) * 36);
    auto* c_fo = dbytes((size_t) rows * kEmbd * 4);
    auto* c_sig = dbytes((size_t) rows * 4);
    for (int t = 0; t < rows; ++t) {
        const uint8_t* xr = (const uint8_t*) d_xq + (size_t) t * (kEmbd / 32) * 36;
        hyper::kernels::native_mmvq(kGu, d_gate, xr, (float*) c_g + (size_t) t * kNff, kEmbd, kNff, 1, nullptr);
        hyper::kernels::native_mmvq(kGu, d_up, xr, (float*) c_u + (size_t) t * kNff, kEmbd, kNff, 1, nullptr);
    }
    hyper::kernels::swiglu_clamp((const float*) c_g, (const float*) c_u, (float*) c_h, rows * kNff, kClamp, nullptr);
    hyper::kernels::native_quantize_q8_1((const float*) c_h, c_hq, kNff, rows, nullptr);
    for (int t = 0; t < rows; ++t) {
        const uint8_t* hr = (const uint8_t*) c_hq + (size_t) t * (kNff / 32) * 36;
        hyper::kernels::native_mmvq(kD, d_down, hr, (float*) c_fo + (size_t) t * kEmbd, kNff, kEmbd, 1, nullptr);
    }
    // lin(gate_inp) at n < kStageRows is gemv_f32's one-row block, and the gate is mul_sigmoid_kernel's own.
    hyper::kernels::gemv_f32((const float*) d_gi, (const float*) d_xn, (float*) c_sig, kEmbd, 1, 1, rows, nullptr);
    hyper::kernels::mul_sigmoid((float*) c_fo, (const float*) c_sig, kEmbd, rows, 1, true, nullptr);

    std::vector<float> hfo((size_t) rows * kEmbd), csig((size_t) rows);
    cudaMemcpy(hfo.data(), c_fo, hfo.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(csig.data(), c_sig, csig.size() * 4, cudaMemcpyDeviceToHost);

    // ---- the routed rows, as separate launches (one expert a row, its own token and its own h image)
    const size_t blob = (size_t) 2 * kNff * gu_row + (size_t) kEmbd * d_row;
    std::vector<uint8_t> h_blob((size_t) kSlots * blob);
    for (auto& b : h_blob) b = (uint8_t) (next_u32() & 0xFFu);
    const __half sd = __float2half(0.010f);
    for (int g = 0; g < kSlots; ++g) {
        uint8_t* base = h_blob.data() + (size_t) g * blob;
        for (int r = 0; r < 2 * kNff; ++r)
            for (int o = 0; o < gu_row; o += gu_block(kGu)) std::memcpy(base + (size_t) r * gu_row + o, &sd, 2);
        for (int r = 0; r < kEmbd; ++r)
            for (int o = 0; o < d_row; o += d_block(kD))
                std::memcpy(base + (size_t) 2 * kNff * gu_row + (size_t) r * d_row + o, &sd, 2);
    }
    std::vector<uint8_t> h_rhq;
    fill_q8_1(h_rhq, (size_t) kSlots * (kNff / 32));
    std::vector<float> h_weight(kSlots, 1.0f);
    h_weight[3] = 0.5f;

    auto* d_blob = dbytes(h_blob.size());
    cudaMemcpy(d_blob, h_blob.data(), h_blob.size(), cudaMemcpyHostToDevice);
    auto* d_rhq = dbytes(h_rhq.size());
    cudaMemcpy(d_rhq, h_rhq.data(), h_rhq.size(), cudaMemcpyHostToDevice);

    std::vector<float> h_rgate((size_t) kSlots * 2 * kNff), h_rdown((size_t) kSlots * kEmbd);
    auto* ref_gu = dbytes(h_rgate.size() * 4);
    auto* ref_down = dbytes(h_rdown.size() * 4);
    for (int g = 0; g < kSlots; ++g) {
        const uint8_t* base = (const uint8_t*) d_blob + (size_t) g * blob;
        const uint8_t* xr = (const uint8_t*) d_xq + (size_t) (g % rows) * (kEmbd / 32) * 36;
        const uint8_t* hr = (const uint8_t*) d_rhq + (size_t) g * (kNff / 32) * 36;
        hyper::kernels::native_mmvq(kGu, base, xr, (float*) ref_gu + (size_t) g * 2 * kNff, kEmbd, kNff, 1, nullptr);
        hyper::kernels::native_mmvq(kGu, base + (size_t) kNff * gu_row, xr,
                                    (float*) ref_gu + (size_t) g * 2 * kNff + kNff, kEmbd, kNff, 1, nullptr);
        hyper::kernels::native_mmvq(kD, base + (size_t) 2 * kNff * gu_row, hr,
                                    (float*) ref_down + (size_t) g * kEmbd, kNff, kEmbd, 1, nullptr);
    }

    // ---- the fold, shared row plus the same eight routed slot rows in the same two grids
    auto* f_hq = dbytes((size_t) rows * (kNff / 32) * 36);
    auto* f_sig = dbytes((size_t) rows * 4);
    auto* f_out = dbytes((size_t) rows * kEmbd * 4);
    auto* f_gu = dbytes(h_rgate.size() * 4);
    auto* f_down = dbytes(h_rdown.size() * 4);
    hyper::qwen4::ShexpFoldArgs a;
    a.xq_q8_1 = d_xq;
    a.xn = (const float*) d_xn;
    a.sh_gate = d_gate;
    a.sh_up = d_up;
    a.sh_down = d_down;
    a.gate_inp = (const float*) d_gi;
    a.clamp = kClamp;
    a.n_embd = kEmbd;
    a.n_ff = kNff;
    a.n_tok = rows;
    a.gu_type = kGu;
    a.d_type = kD;
    a.sh_hq = f_hq;
    a.sh_sig = (float*) f_sig;
    a.sh_out = (float*) f_out;
    a.grid.count = kSlots;
    for (int g = 0; g < kSlots; ++g) {
        auto& r = a.grid.row[g];
        r.blob = (const uint8_t*) d_blob + (size_t) g * blob;
        r.x = (const uint8_t*) d_xq + (size_t) (g % rows) * (kEmbd / 32) * 36;
        r.hq = (const uint8_t*) d_rhq + (size_t) g * (kNff / 32) * 36;
        r.gu = (float*) f_gu + (size_t) g * 2 * kNff;
        r.down = (float*) f_down + (size_t) g * kEmbd;
        r.weight = h_weight[g];
    }
    check(hyper::qwen4::shexp_fold_launch(a), "fold launch accepted");
    check(hyper::qwen4::shexp_fold_last_launches() == 2, "one fold call makes 2 launches, routed rows or not");

    std::vector<float> fout((size_t) rows * kEmbd), fsig((size_t) rows);
    cudaMemcpy(fout.data(), f_out, fout.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(fsig.data(), f_sig, fsig.size() * 4, cudaMemcpyDeviceToHost);

    // The shared row: the chain's product times the chain's own gate.  The gate is the same bits as lin(gate_inp).
    check(std::memcmp(fsig.data(), csig.data(), fsig.size() * 4) == 0,
          "the scalar gate is lin(gate_inp)'s own bits");
    float worst_shared = 0.0f;
    // The four products and the multiply against the chain's own final buffer: c_fo is down lin's product after
    // mul_sigmoid, which is what the fold writes inside its down grid, so exactly one multiply is shared.
    for (size_t i = 0; i < fout.size(); ++i) worst_shared = std::fmax(worst_shared, rel(fout[i], hfo[i]));
    check(worst_shared <= 1e-6f, "shared row equals the six-call chain");

    // The routed rows of the same grid, against separate launches.
    std::vector<float> fgu(h_rgate.size()), fdown(h_rdown.size());
    std::vector<float> rgu(h_rgate.size()), rdown(h_rdown.size());
    cudaMemcpy(fgu.data(), f_gu, fgu.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(fdown.data(), f_down, fdown.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(rgu.data(), ref_gu, rgu.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(rdown.data(), ref_down, rdown.size() * 4, cudaMemcpyDeviceToHost);
    float worst_r = 0.0f;
    for (size_t i = 0; i < fgu.size(); ++i) worst_r = std::fmax(worst_r, rel(fgu[i], rgu[i]));
    for (int g = 0; g < kSlots; ++g)
        for (int i = 0; i < kEmbd; ++i) {
            const size_t k = (size_t) g * kEmbd + i;
            worst_r = std::fmax(worst_r, rel(fdown[k], rdown[k] * h_weight[g]));
        }
    check(worst_r <= 1e-6f, "routed slot rows equal separate native_mmvq launches");

    // A routed row without its pointer is refused, and nothing is enqueued.
    a.grid.row[5].down = nullptr;
    a.grid.row[5].hq = nullptr;
    a.grid.row[5].blob = nullptr;
    check(!hyper::qwen4::shexp_fold_launch(a), "a slot row with no expert pointer is refused");
    check(hyper::qwen4::shexp_fold_last_launches() == 0, "a refused call enqueues nothing");

    std::printf("  %d rows: shared rel %.2e, routed rel %.2e\n", rows, (double) worst_shared, (double) worst_r);

    cudaFree(d_gate); cudaFree(d_up); cudaFree(d_down); cudaFree(d_xq); cudaFree(d_xn); cudaFree(d_gi);
    cudaFree(c_g); cudaFree(c_u); cudaFree(c_h); cudaFree(c_hq); cudaFree(c_fo); cudaFree(c_sig);
    cudaFree(d_blob); cudaFree(d_rhq); cudaFree(ref_gu); cudaFree(ref_down);
    cudaFree(f_hq); cudaFree(f_sig); cudaFree(f_out); cudaFree(f_gu); cudaFree(f_down);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    if (!hyper::qwen4::shexp_fold_supported(kNff, kEmbd, kGu)) {
        std::printf("skip: IQ4_XS/Q5_K fold not supported here: %s\n",
                    hyper::qwen4::shexp_fold_refusal(kNff, kEmbd, kGu));
        return 77;
    }
    cudaFree(nullptr);   // bring the context up once

    // The launch-count law: the chain costs 6, the fold 2, so a block loses exactly 4.
    check(hyper::qwen4::kShexpChainLaunches - hyper::qwen4::kShexpFoldLaunches == 4,
          "the layer loses exactly 4 launches");
    // Refusals by name, never a silent fallback.
    check(!hyper::qwen4::shexp_fold_supported(kNff, kEmbd, 12), "Q4_K gate/up is refused");
    check(hyper::qwen4::shexp_fold_refusal(kNff, kEmbd, 12) != nullptr, "the refusal names the reason");
    check(hyper::qwen4::shexp_fold_supported(kNff, 1000, kGu) == false, "a shape that is not whole blocks is refused");
    check(hyper::qwen4::shexp_fold_supported(kNff, 4096, kGu) == false,
          "an n_embd outside the gate dot's 512-thread window is refused");
    check(hyper::qwen4::shexp_fold_lane_refusal(86) == nullptr, "lane 86 runs the fold");
    check(hyper::qwen4::shexp_fold_lane_refusal(121) != nullptr, "lane 121 is refused by name");

    run_rows(1);
    run_rows(4);
    run_rows(8);

    std::printf("qwen4_moe_shexp_fold_test: %d checks\n", hyper::test::checks);
    return 0;
}
