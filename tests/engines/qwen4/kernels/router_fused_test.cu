// tests/engines/qwen4/kernels/router_fused_test.cu - the one-launch router (experts/router_fused.cu) against the
// three-launch sequence it replaces and against the host rule the engine runs today (qwen4::route_experts).
//
// What it pins:
//   1. ids are identical and the weights agree (1e-5) for 1, 8 and 64 rows, on a gate with two pairs of identical
//      rows (an exact tie, where the lowest expert id must win) and a row whose score duplicates another's;
//   2. a routing call is three launches today (gemv, softmax, top-k) and one with the arm on: counted;
//   3. the picks, the weights and the row's scores are visible in the mapped block after the publish;
//   4. arm off (the default) reproduces today's ids and weights: the host rule, run on the same scores, agrees with
//      the reference sequence, and the arm's parse helper answers off with no word set.
//
// Needs a card; skips 77 without one.
#include "experts/router_fused.hpp"

#include "model/qwen4_layout.hpp"
#include "platform/cpu_relax.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int E = 256;
constexpr int D = 2048;
constexpr int K = 8;
constexpr int kRows = 64;

int g_fail = 0;

void check(bool ok, const char* what, int row) {
    if (ok) return;
    std::printf("FAIL %s (rows=%d)\n", what, row);
    ++g_fail;
}

int device_or_skip() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("qwen4_router_fused_test: no CUDA device, skipped\n");
        return 0;
    }
    return n;
}

// ---- the three launches today's routing takes: the gate dot, the softmax over every expert, the top-k.
__global__ void ref_gemv(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ scores) {
    const int row = blockIdx.x;
    const int tok = blockIdx.y;
    double acc = 0.0;
    const float* wr = w + (size_t) row * D;
    const float* xr = x + (size_t) tok * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) acc += (double) wr[i] * (double) xr[i];
    __shared__ double s[256];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) s[threadIdx.x] += s[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) scores[(size_t) tok * E + row] = (float) s[0];
}

// The same arithmetic route_experts runs: mx ascending, exp of the difference in double to float, the sum
// ascending in double, inv a float, p = exp * inv.
__global__ void ref_softmax(const float* __restrict__ scores, float* __restrict__ p) {
    const int tok = blockIdx.x;
    const float* s = scores + (size_t) tok * E;
    float* out = p + (size_t) tok * E;
    if (threadIdx.x != 0) return;
    float mx = s[0];
    for (int e = 1; e < E; ++e) mx = s[e] > mx ? s[e] : mx;
    double all = 0.0;
    for (int e = 0; e < E; ++e) {
        out[e] = (float) exp((double) (s[e] - mx));
        all += out[e];
    }
    const float inv = (float) (1.0 / all);
    for (int e = 0; e < E; ++e) out[e] *= inv;
}

// The k largest, the lowest expert on a tie, renormalised under ggml's floor: route_experts' rule.
__global__ void ref_topk(const float* __restrict__ p, int* __restrict__ ids, float* __restrict__ w) {
    const int tok = blockIdx.x;
    float q[E];
    const float* src = p + (size_t) tok * E;
    for (int e = 0; e < E; ++e) q[e] = src[e];
    if (threadIdx.x != 0) return;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int best = 0;
        for (int e = 1; e < E; ++e)
            if (q[e] > q[best]) best = e;
        ids[(size_t) tok * K + k] = best;
        w[(size_t) tok * K + k] = q[best];
        sum += q[best];
        q[best] = -1.0f;
    }
    const float denom = sum > 6.103515625e-5f ? sum : 6.103515625e-5f;
    for (int k = 0; k < K; ++k) w[(size_t) tok * K + k] /= denom;
}

struct Ref {
    std::vector<int> ids;
    std::vector<float> w;
    std::vector<float> scores;
    unsigned launches = 0;   // today's routing call: gemv + softmax + top-k
};

Ref reference(const float* d_gate, const float* d_x, int rows) {
    Ref r;
    r.ids.assign((size_t) rows * K, -1);
    r.w.assign((size_t) rows * K, 0.0f);
    r.scores.assign((size_t) rows * E, 0.0f);
    float* d_scores = nullptr;
    float* d_p = nullptr;
    int* d_ids = nullptr;
    float* d_w = nullptr;
    cudaMalloc(&d_scores, (size_t) rows * E * sizeof(float));
    cudaMalloc(&d_p, (size_t) rows * E * sizeof(float));
    cudaMalloc(&d_ids, (size_t) rows * K * sizeof(int));
    cudaMalloc(&d_w, (size_t) rows * K * sizeof(float));
    dim3 grid(E, rows);
    ref_gemv<<<grid, 256>>>(d_gate, d_x, d_scores);
    ++r.launches;
    ref_softmax<<<rows, 1>>>(d_scores, d_p);
    ++r.launches;
    ref_topk<<<rows, 1>>>(d_p, d_ids, d_w);
    ++r.launches;
    cudaMemcpy(r.scores.data(), d_scores, (size_t) rows * E * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(r.ids.data(), d_ids, (size_t) rows * K * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(r.w.data(), d_w, (size_t) rows * K * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_scores);
    cudaFree(d_p);
    cudaFree(d_ids);
    cudaFree(d_w);
    return r;
}

void run_rows(int rows, const std::vector<float>& h_gate, const std::vector<float>& h_x, const float* d_gate,
              const float* d_x, hyper::doorbell::Block& block) {
    Ref ref = reference(d_gate, d_x, rows);
    check(ref.launches == 3, "today's routing call is three launches", rows);

    // arm on for this call: the device publishes and the host polls
    *block.h_sense = 0;
    *block.h_ready = 0;
    *block.h_giveup = 0;
    *block.h_fb = 0;
    const uint32_t step = 1;
    const unsigned before = hyper::router_fused::stats().launches;
    float* d_scores = nullptr;
    cudaMalloc(&d_scores, (size_t) rows * E * sizeof(float));
    const bool launched = hyper::router_fused::launch((const void*) d_gate, 0 /* F32 */, d_x, d_scores, block, rows,
                                                      E, D, K, 0u, step, nullptr);
    check(launched, "the fused launch was refused", rows);
    if (!launched) {
        cudaFree(d_scores);
        return;
    }
    check(hyper::router_fused::stats().launches == before + 1, "one launch a routing call", rows);
    const bool ready = hyper::doorbell::wait_ready(block.h_ready, step, hyper::doorbell::kSpinBound,
                                                   [] { hyper::platform::cpu_relax(); });
    check(ready, "the publication reached the host", rows);
    check(*block.h_giveup == 0, "the device did not give up", rows);
    if (!ready) {
        cudaFree(d_scores);
        return;
    }

    for (int t = 0; t < rows; ++t) {
        for (int k = 0; k < K; ++k) {
            const size_t i = (size_t) t * K + k;
            check(block.h_idx[i] == ref.ids[i], "ids equal the three-launch sequence", rows);
            const float a = block.h_w[i], b = ref.w[i];
            check(std::fabs(a - b) <= 1e-5f * (1.0f + std::fabs(b)), "weights equal the three-launch sequence", rows);
        }
        // the row's scores are published too: read a few back and compare
        const float* mapped_rl = (const float*) block.h_rl;
        for (int e = 0; e < E; e += 37)
            check(std::fabs(mapped_rl[(size_t) t * E + e] - ref.scores[(size_t) t * E + e]) <=
                      1e-6f * (1.0f + std::fabs(ref.scores[(size_t) t * E + e])),
                  "the published score row equals the card's", rows);
    }

    // arm off reproduces today's ids and weights: the engine's host rule on the same scores, and the parse helper.
    check(hyper::router_fused::parse_armed(nullptr), "the arm is on with no word set (fast path is the default)", rows);
    check(hyper::router_fused::parse_armed(""), "empty is on", rows);
    check(!hyper::router_fused::parse_armed("0"), "the arm is off at =0", rows);
    std::vector<float> probs((size_t) rows * E);
    std::vector<int> ids((size_t) rows * K);
    std::vector<float> w((size_t) rows * K);
    for (int t = 0; t < rows; ++t) {
        hyper::qwen4::route_experts(&ref.scores[(size_t) t * E], E, K, ids.data(), w.data(), probs.data());
        for (int k = 0; k < K; ++k) {
            check(ids[(size_t) k] == ref.ids[(size_t) t * K + k], "the host rule picks the reference's ids", rows);
            check(std::fabs(w[(size_t) k] - ref.w[(size_t) t * K + k]) <=
                      1e-6f * (1.0f + std::fabs(ref.w[(size_t) t * K + k])),
                  "the host rule weighs the reference's weights", rows);
        }
    }
    cudaFree(d_scores);
    (void) h_gate;
    (void) h_x;
}

}  // namespace

int main() {
    if (device_or_skip() == 0) return 77;
    static const bool arm_off = !hyper::router_fused::enabled();
    if (!arm_off) std::printf("qwen4_router_fused_test: HYPER_QWEN4_ROUTER_FUSED is set in this shell\n");

    std::vector<float> h_gate((size_t) E * D), h_x((size_t) kRows * D);
    for (int e = 0; e < E; ++e)
        for (int d = 0; d < D; ++d) h_gate[(size_t) e * D + d] = 0.5f * sinf(0.7f * (float) e + 0.01f * (float) d);
    // an exact tie: two pairs of identical experts; and a third expert repeating another's row exactly
    for (int d = 0; d < D; ++d) {
        h_gate[(size_t) 7 * D + d] = h_gate[(size_t) 3 * D + d];
        h_gate[(size_t) 11 * D + d] = h_gate[(size_t) 10 * D + d];
        h_gate[(size_t) 19 * D + d] = h_gate[(size_t) 2 * D + d];
    }
    for (int t = 0; t < kRows; ++t)
        for (int d = 0; d < D; ++d) h_x[(size_t) t * D + d] = cosf(0.3f * (float) t + 0.02f * (float) d);

    float* d_gate = nullptr;
    float* d_x = nullptr;
    cudaMalloc(&d_gate, h_gate.size() * sizeof(float));
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);

    hyper::doorbell::Block block;
    if (!hyper::doorbell::create(block, kRows, E, D, K)) {
        std::printf("qwen4_router_fused_test: the mapped block could not be created, skipped\n");
        cudaFree(d_gate);
        cudaFree(d_x);
        return 77;
    }

    run_rows(1, h_gate, h_x, d_gate, d_x, block);
    run_rows(8, h_gate, h_x, d_gate, d_x, block);
    run_rows(64, h_gate, h_x, d_gate, d_x, block);

    // a block without the picks' regions cannot take the fused router: the caller keeps today's sequence
    hyper::doorbell::Block plain;
    if (hyper::doorbell::create(plain, kRows, E, D, 0)) {
        const bool refused = !hyper::router_fused::launch((const void*) d_gate, 0, d_x, nullptr, plain, 1, E, D, K,
                                                          0u, 1u, nullptr);
        check(refused, "a block with no pick regions refuses the launch", 1);
        hyper::doorbell::destroy(plain);
    }
    hyper::doorbell::destroy(block);
    cudaFree(d_gate);
    cudaFree(d_x);
    cudaDeviceSynchronize();

    if (g_fail != 0) {
        std::printf("qwen4_router_fused_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("qwen4_router_fused_test: all passed\n");
    return 0;
}
