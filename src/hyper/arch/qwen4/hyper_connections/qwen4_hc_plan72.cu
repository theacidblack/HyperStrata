// src/hyper/arch/qwen4/hyper_connections/qwen4_hc_plan72.cu - Qwen4's hyper-connection read in the plan72 fused
// form, tailored to this unit's pinned shape (hc 4, e 2048, lr 256, one token a row at decode).
//
// The form, against qwen4_hc2.cu's two launches (see qwen4_hc_plan72.hpp for the full order list):
// launch A forms R' = R + b_prev * h_prev per stream when apply_r is non-null, stages px = R' * gamma
// unscaled in shared memory, and dots the merged down/inject matrix per half-stream over px; rs[c] then
// scales the per-half partials in the cn_lo order and the SiLU/inject epilogues write lo and b.
// Launch B folds the up projection into the gated mean over the stored xh = px * rs, divides by hc once,
// and writes R' whole to apply_r. The Q8_0 dots are this unit's block walk (a 34-byte block's codes summed
// over the activation slice, then scaled by the block's fp16 scale), over f32 px / lo; no Q8_1 image of a
// scaled activation is formed, which is difference (b) in the header.
//
// Arm HYPER_QWEN4_HC_PLAN72 (hc_plan72_enabled below), read once, compiled default OFF. No caller is wired
// to hc_read_plan72_fused yet; both arms stay live for the owner's same-binary A/B.
#include "qwen4_hc_plan72.hpp"

#include <cstdlib>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hyper::qwen4 {
namespace {

constexpr int kHcPlan72Q8BlockBytes = 34;    // Q8_0: one fp16 scale then 32 int8 codes
constexpr int kHcPlan72Q8BlockValues = 32;

// One half-stream (1024 values, 32 Q8_0 blocks) of a down/inject row against px, lane-walked: lane takes
// blocks lane, lane + 32, ... (one block here), each block's codes summed over px then scaled, as
// hc_q8_dot in qwen4_hc.cu does. The caller warp-trees the lane partials.
__device__ __forceinline__ float hcplan72_q8_dot_half(const unsigned char* __restrict__ row,
                                                     const float* __restrict__ vec, int lane) {
    float acc = 0.f;
    for (int b = lane; b < kHcPlan72BlocksPerHalf; b += 32) {
        const unsigned char* blk = row + (size_t) b * kHcPlan72Q8BlockBytes;
        const unsigned short s16 = (unsigned short) (blk[0] | ((unsigned short) blk[1] << 8));
        const float d = __half2float(__ushort_as_half(s16));
        const signed char* q = (const signed char*) (blk + 2);
        const float* v = vec + (size_t) b * kHcPlan72Q8BlockValues;
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kHcPlan72Q8BlockValues; ++j) s += (float) q[j] * v[j];
        acc += s * d;
    }
    return acc;
}

// A whole up row (lr values) against lo, one thread's walk, as hc_read_up_kernel's gate dot.
__device__ __forceinline__ float hcplan72_q8_dot_row(const unsigned char* __restrict__ row,
                                                     const float* __restrict__ vec, int n) {
    float acc = 0.f;
    const int nb = n / kHcPlan72Q8BlockValues;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = row + (size_t) b * kHcPlan72Q8BlockBytes;
        const unsigned short s16 = (unsigned short) (blk[0] | ((unsigned short) blk[1] << 8));
        const float d = __half2float(__ushort_as_half(s16));
        const signed char* q = (const signed char*) (blk + 2);
        const float* v = vec + (size_t) b * kHcPlan72Q8BlockValues;
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kHcPlan72Q8BlockValues; ++j) s += (float) q[j] * v[j];
        acc += s * d;
    }
    return acc;
}

// R' for one element, the cn_x fmaf form. apply is uniform over the block; hp may be null when !apply.
__device__ __forceinline__ float hcplan72_rp(float r, const float* hp, int i, float bs, bool apply) {
    return apply ? hc_plan72_apply_prev(r, hp[i], bs) : r;
}

// ---------------------------------------------------------------- launch A: R', unscaled px, down, epilogues
//
// One block a (row, group of 32 stored down/inject rows). Per stream the block forms R', sums its squares
// with this unit's 256-thread tree, takes rs = rsqrtf(ss / e + eps) (the cn_lo rs, difference (b)),
// and stages px = R' * gamma (gamma as stored, trait 4) in shared memory; group 0 also writes the stored
// xh = px * rs that launch B folds over. The down dot then walks the eight half-streams per row: a warp a
// row, lanes over the half's 32 Q8_0 blocks, warp tree per half, and v accumulated a stream at a time as
// fmaf(rs[c], p[2c] + p[2c+1], v) (the cn_lo order). lo is hc_silu_scaled(v, hc); b is
// hc_inject_weight(v, hc), this unit's emitted form (difference (d) in the header).
__global__ void hcplan72_read_a_kernel(const float* __restrict__ resid, const float* __restrict__ gamma,
                                       const unsigned char* __restrict__ down_q8, float* __restrict__ xh,
                                       float* __restrict__ lo, float* __restrict__ b,
                                       const float* __restrict__ apply_h, const float* __restrict__ apply_b,
                                       int apply, int hc, int e, int lr_stored, float eps) {
    const int t = blockIdx.y;
    const int g = blockIdx.x;
    const int d = hc * e;
    const int lr = lr_stored - hc;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int warps = (int) blockDim.x >> 5;

    __shared__ float red[256];
    __shared__ float s_rs[kHcPlan72Hc];
    __shared__ float spx[kHcPlan72Hc * kHcPlan72E];

    const float* x = resid + (size_t) t * d;
    float* xout = xh + (size_t) t * d;

    for (int s = 0; s < hc; ++s) {
        const float bs = apply && apply_b != nullptr ? apply_b[(size_t) t * hc + s] : 1.f;
        const float* xs = x + (size_t) s * e;
        const float* hp = apply ? apply_h + (size_t) t * d + (size_t) s * e : nullptr;
        float ss = 0.f;
        for (int i = (int) threadIdx.x; i < e; i += (int) blockDim.x) {
            const float rp = hcplan72_rp(xs[i], hp, i, bs, apply != 0);
            ss += rp * rp;
        }
        red[threadIdx.x] = ss;
        __syncthreads();
        for (int step = (int) (blockDim.x >> 1); step > 0; step >>= 1) {
            if ((int) threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
            __syncthreads();
        }
        const float rs = rsqrtf(red[0] / (float) e + eps);
        if ((int) threadIdx.x == 0) s_rs[s] = rs;
        const float* gs = gamma + (size_t) s * e;
        float* os = xout + (size_t) s * e;
        for (int i = (int) threadIdx.x; i < e; i += (int) blockDim.x) {
            const float rp = hcplan72_rp(xs[i], hp, i, bs, apply != 0);
            const float px = rp * gs[i];   // gamma as stored (trait 4); rs is NOT folded in here
            spx[(size_t) s * e + i] = px;
            if (g == 0) os[i] = px * rs;
        }
        __syncthreads();   // red and the stream's px are done before the next stream reuses them
    }

    const size_t row_bytes = (size_t) (d / kHcPlan72Q8BlockValues) * kHcPlan72Q8BlockBytes;
    for (int local = warp; local < kHcPlan72RowGroup; local += warps) {
        const int row = g * kHcPlan72RowGroup + local;
        const bool live = row < lr_stored;
        float v = 0.f;
        if (live) {
            const unsigned char* wrow = down_q8 + (size_t) row * row_bytes;
            float p[kHcPlan72HalfStreams];
            for (int hs = 0; hs < kHcPlan72HalfStreams; ++hs) {
                float acc = hcplan72_q8_dot_half(wrow + (size_t) hs * kHcPlan72BlocksPerHalf * kHcPlan72Q8BlockBytes,
                                                 spx + (size_t) hs * kHcPlan72HalfWidth, lane);
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
                p[hs] = acc;
            }
            v = 0.f;
            for (int c = 0; c < hc; ++c) v = fmaf(s_rs[c], p[2 * c] + p[2 * c + 1], v);
        }
        if (lane == 0 && live) {
            if (row < lr) {
                lo[(size_t) t * lr + row] = hc_silu_scaled(v, hc);
            } else if (b != nullptr) {
                b[(size_t) t * hc + (row - lr)] = hc_inject_weight(v, hc);
            }
        }
    }
}

// ---------------------------------------------------------------- launch B: up folded into the gated mean
//
// One block a (row, 128-channel group). A thread a channel takes the four up dots off lo, folds each over
// the stored xh = px * rs through hc_plan72_gate_mean_add in stream order, divides once by hc into h0
// (difference (c)), and, when apply_r is non-null, writes R' whole to apply_r a element at a time: this
// thread reads resid's element, recomputes R' from it, then writes apply_r's, so aliasing apply_r to
// resid is safe (no other thread touches this element).
__global__ void hcplan72_read_b_kernel(const unsigned char* __restrict__ up_q8,
                                       const float* __restrict__ xh, const float* __restrict__ lo,
                                       float* __restrict__ h0, const float* __restrict__ resid,
                                       float* __restrict__ apply_r, const float* __restrict__ apply_h,
                                       const float* __restrict__ apply_b, int apply, int hc, int e, int lr) {
    const int t = blockIdx.y;
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= e) return;
    const int d = hc * e;
    const size_t up_row_bytes = (size_t) (lr / kHcPlan72Q8BlockValues) * kHcPlan72Q8BlockBytes;
    const float* l = lo + (size_t) t * lr;
    const float* x = xh + (size_t) t * d;
    float acc = 0.f;
    for (int s = 0; s < hc; ++s) {
        const float gate = hcplan72_q8_dot_row(up_q8 + (size_t) (s * e + i) * up_row_bytes, l, lr);
        acc = hc_plan72_gate_mean_add(acc, gate, x[(size_t) s * e + i]);
    }
    h0[(size_t) t * e + i] = hc_plan72_mixed_divide(acc, hc);
    if (apply_r != nullptr) {
        const float* rs_ = resid + (size_t) t * d;
        const float* hp = apply_h + (size_t) t * d;
        float* ro = apply_r + (size_t) t * d;
        for (int s = 0; s < hc; ++s) {
            const float bs = apply_b != nullptr ? apply_b[(size_t) t * hc + s] : 1.f;
            const size_t idx = (size_t) s * e + i;
            const float rp = apply ? hc_plan72_apply_prev(rs_[idx], hp[idx], bs) : rs_[idx];
            ro[idx] = rp;
        }
    }
}

}  // namespace

bool hc_plan72_enabled() {
    // Read once: HYPER_QWEN4_HC_PLAN72=1 arms the plan72 form read; unset or any other word keeps it off,
    // so today's path (hc_read_fused2 / the five calls) stays the compiled default.
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_HC_PLAN72");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

bool hc_read_plan72_fused(const float* resid, const float* gamma, const void* down_q8, const void* up_q8,
                          float* xh, float* lo, float* b, float* h0, int hc, int e, int lr_stored, int rows,
                          float eps, void* stream, float* apply_r, const float* apply_h,
                          const float* apply_b) {
    if (!hc_plan72_enabled()) return false;   // arm off: no launch, outputs untouched, caller falls back
    if (rows <= 0) return true;
    const int lr = lr_stored - hc;
    if (!hc_plan72_matches(hc, e, lr)) return false;
    if (resid == nullptr || gamma == nullptr || down_q8 == nullptr || up_q8 == nullptr || xh == nullptr ||
        lo == nullptr || h0 == nullptr)
        return false;
    if (apply_r != nullptr && apply_h == nullptr) return false;
    cudaStream_t s = (cudaStream_t) stream;
    const int apply = apply_r != nullptr ? 1 : 0;

    dim3 grid_a((unsigned) hc_plan72_launch_groups(lr_stored), (unsigned) rows);
    hcplan72_read_a_kernel<<<grid_a, 256, 0, s>>>(resid, gamma, (const unsigned char*) down_q8, xh, lo, b,
                                                  apply_h, apply_b, apply, hc, e, lr_stored, eps);

    dim3 grid_b((unsigned) hc_plan72_up_blocks(e), (unsigned) rows);
    hcplan72_read_b_kernel<<<grid_b, kHcPlan72UpThreads, 0, s>>>((const unsigned char*) up_q8, xh, lo, h0,
                                                                 resid, apply_r, apply_h, apply_b, apply, hc,
                                                                 e, lr);
    return true;
}

}  // namespace hyper::qwen4
