// src/hyper/arch/qwen4/experts/router_fused.cu - the one-launch router.  See experts/router_fused.hpp for the
// rule it reproduces (qwen4::route_experts) and for the arms.
//
// One launch: the gate matvec (grid (E/8 + 1, rows), a warp a row), the softmax over every expert and the top-k
// with its renormalisation, all in the last block of each token's column (Strata q4lite/q4_router.cu:104-169).
// The picks, the weights and the row's scores and input are written into runtime/doorbell.hpp's mapped block and
// published with its own sense/ready word, so the host polls instead of waiting on ev_ and copying.
#include "experts/router_fused.hpp"

#include "runtime/runtime.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace hyper::router_fused {
namespace {

constexpr int kThreads = 256;   // 8 warps: one gate row each
constexpr int kMaxExperts = 512;
constexpr int kMaxTopK = 16;
constexpr int kMaxRows = 64;    // the ticket array's bound; the engine's decode block caps rows at 16 itself

// The per-token ticket that says a column's blocks have all written their row, and the cross-token ticket that
// says every row has been published.  Both self-reset: the last holder writes 0, so a graph replays and a next
// call starts from a clean counter.  One fused launch is in flight per stream, and the ring's sense word keeps
// the next publication from starting before this one is consumed, so the two never overlap.
__device__ unsigned g_ticket[kMaxRows];
__device__ unsigned g_rows_done;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// READ 0: F32 rows.  1: BF16 rows, the exponent widened by a shift (the same value gemv_bf16 reads).
template <int READ>
__device__ __forceinline__ float row_dot(const void* w, const float* x, int D, int lane) {
    float acc = 0.0f;
    if constexpr (READ == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        if (D == 2048) {   // the model's width: all 16 weight and 16 activation float4 loads in flight first
            float4 a[16], b[16];
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                a[k] = w4[lane + 32 * k];
                b[k] = x4[lane + 32 * k];
            }
#pragma unroll
            for (int k = 0; k < 16; ++k)
                acc += a[k].x * b[k].x + a[k].y * b[k].y + a[k].z * b[k].z + a[k].w * b[k].w;
        } else {
            for (int i = lane; i < D / 4; i += 32) {
                const float4 a = w4[i], b = x4[i];
                acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        }
    } else {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(w);
        for (int i = lane; i < D; i += 32) acc += __uint_as_float((uint32_t) wb[i] << 16) * x[i];
    }
    return warp_sum(acc);
}

// The warp's k-pass argmax over the shared probabilities: the largest value, the LOWEST expert id on a tie
// (route_experts' `best_p[at - 1] < p` keeps the earlier, lower expert), one pick a pass.
__device__ __forceinline__ void warp_pick(const float* p, const int* taken, int n_expert, int lane, float& bv,
                                          int& bi) {
    bv = -INFINITY;
    bi = n_expert;
    for (int e = lane; e < n_expert; e += 32) {
        if (taken[e]) continue;
        if (p[e] > bv) {
            bv = p[e];
            bi = e;
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
}

template <int READ>
__global__ void __launch_bounds__(kThreads) router_fused_kernel(
    const void* __restrict__ gate, const float* __restrict__ x, float* __restrict__ scores, int rows, int n_expert,
    int n_embd, int top_k, float* __restrict__ m_rl, float* __restrict__ m_x, int32_t* __restrict__ m_idx,
    float* __restrict__ m_w, volatile uint32_t* sense, volatile uint32_t* ready, volatile uint32_t* giveup,
    uint32_t* fb, uint32_t want, uint32_t step, unsigned bound) {
    __shared__ float s_p[kMaxExperts];
    __shared__ int s_taken[kMaxExperts];
    __shared__ float s_cv[kMaxTopK];
    __shared__ int s_ci[kMaxTopK];
    __shared__ uint32_t s_fb;
    __shared__ int s_last;
    __shared__ int s_ok;

    const int tok = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (blockIdx.x < n_expert / 8) {
        const int row = blockIdx.x * 8 + warp;
        const float v = row_dot<READ>(reinterpret_cast<const char*>(gate) +
                                          (size_t) row * n_embd * (READ == 0 ? sizeof(float) : sizeof(uint16_t)),
                                      x + (size_t) tok * n_embd, n_embd, lane);
        if (lane == 0) scores[(size_t) tok * n_expert + row] = v;
    }
    // The extra block (blockIdx.x == n_expert / 8) computes nothing here: the shared expert's gate is
    // qwen4_shexp.cu's own launch, not this engine's router.  It still takes part in the ticket.
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        s_last = atomicAdd(&g_ticket[tok], 1u) == (unsigned) gridDim.x - 1 ? 1 : 0;
        if (s_last) g_ticket[tok] = 0;   // self-reset: the column is done
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    // ---- softmax over E and the top-k, warp 0 only (the other warps wait at the copy's barrier).
    if (warp == 0) {
        const float* lg = scores + (size_t) tok * n_expert;
        for (int e = lane; e < n_expert; e += 32) s_p[e] = lg[e];
        __syncwarp();
        // mx scanned ascending, as route_experts does; a NaN leaves mx as the comparison left it.
        if (lane == 0) {
            float mx = s_p[0];
            for (int e = 1; e < n_expert; ++e) mx = s_p[e] > mx ? s_p[e] : mx;
            s_cv[0] = mx;
        }
        __syncwarp();
        const float mx = s_cv[0];
        int nonfinite = 0;
        for (int e = lane; e < n_expert; e += 32) {
            const double d = exp((double) (s_p[e] - mx));   // double exp of the float difference, then to float
            s_p[e] = (float) d;
            if (!isfinite(s_p[e])) nonfinite = 1;
        }
        nonfinite = __any_sync(0xFFFFFFFFu, nonfinite);
        __syncwarp();
        // The sum ascending in double, on one lane: the same order route_experts adds it in.
        if (lane == 0) {
            double all = 0.0;
            for (int e = 0; e < n_expert; ++e) all += s_p[e];
            s_cv[1] = (float) (1.0 / all);
        }
        __syncwarp();
        const float inv = s_cv[1];
        for (int e = lane; e < n_expert; e += 32) s_taken[e] = 0;
        __syncwarp();
        for (int k = 0; k < top_k; ++k) {
            float bv;
            int bi;
            warp_pick(s_p, s_taken, n_expert, lane, bv, bi);
            if (lane == 0 && bi < n_expert) {
                s_ci[k] = bi;
                s_taken[bi] = 1;
            }
            __syncwarp();
            if (lane == 0) s_cv[k] = bv;   // provisional: the probability; renormalised below
            __syncwarp();
        }
        if (lane == 0) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                s_cv[k] = s_cv[k] * inv;
                sum += s_cv[k];
            }
            const float denom = sum > 6.103515625e-5f ? sum : 6.103515625e-5f;
            for (int k = 0; k < top_k; ++k) s_cv[k] /= denom;
            s_fb = nonfinite != 0 ? 1u : 0u;
        }
        __syncwarp();
    }
    __syncthreads();

    // ---- the publication: bounded wait for the host's consumed word, then the row and the picks, then ready.
    if (threadIdx.x == 0) {
        s_ok = 1;
        unsigned i = 0;
        while (*sense != want) {
            if (++i >= bound) {
                *giveup = 1u;
                s_ok = 0;
                break;
            }
        }
        if (s_ok) __threadfence_system();
    }
    __syncthreads();
    if (!s_ok) {
        // A give-up publishes nothing, but it still has to clear the cross-token ticket or the next call's ready
        // word would never be raised.  The block that takes the count to rows clears it.
        if (threadIdx.x == 0 && atomicAdd(&g_rows_done, 1u) == (unsigned) gridDim.y - 1) g_rows_done = 0;
        return;
    }
    for (int e = threadIdx.x; e < n_expert; e += kThreads)
        m_rl[(size_t) tok * n_expert + e] = scores[(size_t) tok * n_expert + e];
    for (int e = threadIdx.x; e < n_embd; e += kThreads)
        m_x[(size_t) tok * n_embd + e] = x[(size_t) tok * n_embd + e];
    if (threadIdx.x == 0) {
        for (int k = 0; k < top_k; ++k) {
            m_idx[(size_t) tok * top_k + k] = s_ci[k];
            m_w[(size_t) tok * top_k + k] = s_cv[k];
        }
        atomicOr(fb, s_fb);   // any token's non-finite flag: the host runs route() for the whole call
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned done = atomicAdd(&g_rows_done, 1u);
        if (done == (unsigned) gridDim.y - 1) {
            *ready = step;   // every row is published
            g_rows_done = 0;
        }
    }
}

}  // namespace

Stats& stats() noexcept {
    static Stats s;
    return s;
}

bool supported(int n_expert, int n_embd, int top_k, uint32_t type) noexcept {
    if (n_expert <= 0 || n_expert > kMaxExperts || n_expert % 8 != 0) return false;
    if (n_embd <= 0 || n_embd % 128 != 0) return false;
    if (top_k <= 0 || top_k > kMaxTopK) return false;
    return type == kTypeF32 || type == kTypeBF16;
}

bool launch(const void* gate, uint32_t type, const float* x, float* scores, doorbell::Block& db, int rows,
            int n_expert, int n_embd, int top_k, uint32_t want, uint32_t step, void* stream) {
    if (!supported(n_expert, n_embd, top_k, type) || rows <= 0 || rows > kMaxRows || rows > db.rows ||
        gate == nullptr || x == nullptr || scores == nullptr || db.d_rl == nullptr || db.d_x == nullptr ||
        db.d_idx == nullptr || db.d_w == nullptr || db.d_fb == nullptr) {
        ++stats().refused;
        return false;
    }
    dim3 grid((unsigned) (n_expert / 8 + 1), (unsigned) rows);
    if (type == kTypeF32) {
        router_fused_kernel<0><<<grid, kThreads, 0, (cudaStream_t) stream>>>(
            gate, x, scores, rows, n_expert, n_embd, top_k, (float*) db.d_rl, (float*) db.d_x, db.d_idx, db.d_w,
            (volatile uint32_t*) db.d_sense, (volatile uint32_t*) db.d_ready, (volatile uint32_t*) db.d_giveup,
            db.d_fb, want, step, doorbell::kDeviceSpinBound);
    } else {
        router_fused_kernel<1><<<grid, kThreads, 0, (cudaStream_t) stream>>>(
            gate, x, scores, rows, n_expert, n_embd, top_k, (float*) db.d_rl, (float*) db.d_x, db.d_idx, db.d_w,
            (volatile uint32_t*) db.d_sense, (volatile uint32_t*) db.d_ready, (volatile uint32_t*) db.d_giveup,
            db.d_fb, want, step, doorbell::kDeviceSpinBound);
    }
    if (cudaGetLastError() != cudaSuccess) {   // a refused launch never ran: the caller keeps today's sequence
        cudaGetLastError();
        ++stats().refused;
        return false;
    }
    ++stats().launches;
    return true;
}

}  // namespace hyper::router_fused
