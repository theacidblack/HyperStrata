// src/hyper/arch/qwen4/hyper_connections/qwen4_hc.cu - Qwen4's hyper-connection kernels, inside the Qwen4 unit.
//
// Four streams of 2048 are held per token as one 8192 vector, stream-major.  The five-call module is the first
// four launches here: grouped RMSNorm, the down/inject epilogues, the gated mean, and the write-back.  The two
// matrix products go through the unit's existing lin() (Q8_0 weights).  See qwen4_hc.hpp for the formulas.
//
// At decode row counts that chain is launch-bound, so a smaller read sits beside it: hc_read_fused (hc_norm, the
// down GEMV over Q8_0 with its epilogues, then the up GEMV folded into the gated mean, three launches a row, each
// tiled over its output rows) and hc_combine_norm_kernel (the write-back and the next norm, one launch a (row,
// stream)).  Two more pair the Q8_1 images into those launches: hc_mean_q8_kernel (the gated mean and h0's image)
// and hc_combine_norm_q8_kernel (the write-back, the next norm and xh's image), which delete the separate
// native_quantize_q8_1 launches per read.  The chain stays and is still what prefill calls.  Provenance: the fused
// shape follows the reference engines' hc_fused idea, reimplemented here; no code was copied.
//
// Two arms sit beside the three-launch read, both OFF and both decided by a same-binary A/B:
//   HYPER_QWEN4_HC_TWO_LAUNCH=1  the grouped norm moves inside the down launch (hc_norm_down_kernel): the RMS
//                                reduction runs in the block that walks the down rows and the normalized row is
//                                held in dynamic shared memory, so the read is two launches, not three.  The
//                                reference measured x1.145 on a 5090 and a
//                                4.5 percent LOSS on a V100: the arms ship off for that reason.
//   HYPER_QWEN4_HC_RPW1=1        four down rows a block instead of eight (more blocks at a decode call, 65
//                                against 33 at 34 rows on 46 SMs; the rows-per-warp count is one either way)
//                                and the four up dots issued before the ordered fold, so their latency overlaps
//                                (kernels/cuda/fused_gr.cu:4758-4768, 9f7f0a994: 281 -> 289 tok/s on a 5090,
//                                logits bit-identical).
// Neither arm moves a byte: the folded gamma stays folded, the mean over the four streams and the 1/4 scale on
// both paths are untouched, and the sums keep the order the default kernels use.
//
// A third arm touches only the tail write: HYPER_QWEN4_GR_FAST=1 (kernels/misc/gr_fast.hpp) runs
// hc_combine as hc_combine_vec4_kernel, one float4 a channel, with hc_apply's own expression a element, so r is
// the scalar kernel's byte for byte; every refusal keeps the scalar launch.  The routed sum's half of that
// reference kernel is moe_sum_vec4_kernel in kernels/misc/kernels.cu, because this unit's sum and tail write are
// different launches.
//
// A fourth arm fuses the write-back with the inject weight it consumes: HYPER_QWEN4_HC_MERGE_INJECT (on; =0 is the control) takes
// hc_merge_inject_norm, which forms b = 2*sigmoid(raw/hc) from the raw gate row the read left in hc_u_ and writes
// r, the next grouped norm and its Q8_1 image in one launch, where the default arm forms b in the read's epilogue,
// stores it in hc_b_*, and reads it back in hc_combine_norm_q8.  The element is hc_apply's own expression on that
// b, so r, xh and the image are hc_combine_norm_q8's bit for bit; the arm is a shape gate (4 streams, rank 256,
// width 2048) and a liveness gate (only a read whose down product landed in hc_u_), and every refusal keeps the
// pair.  See qwen4_hc.hpp for the reference form this follows.
#include "qwen4_hc.hpp"

#include "kernels/misc/gr_fast.hpp"   // HYPER_QWEN4_GR_FAST: the float4 tail write, on by default (=0 disarms)

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hyper::qwen4 {
namespace {

__global__ void hc_norm_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                               float* __restrict__ xh, int hc, int e, float eps) {
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    const float* xs = x + (size_t) t * hc * e + (size_t) s * e;
    __shared__ float red[256];
    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) ss += xs[i] * xs[i];
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = hc_rms_inv(red[0], e, eps);
    float* out = xh + (size_t) t * hc * e + (size_t) s * e;
    const float* g = gamma + (size_t) s * e;
    for (int i = threadIdx.x; i < e; i += blockDim.x) out[i] = xs[i] * inv * g[i];
}

/// One block a (row, channel segment): segment 0 also writes the inject weights.  The segment split is the
/// decode widening (hc_pre_threads): each element keeps its own silu expression, and the inject loop keeps
/// one element an iteration on the same float, so lo and b are the one-block kernel's bit for bit.
__global__ void hc_pre_kernel(const float* __restrict__ u, float* __restrict__ lo, float* __restrict__ b,
                              int hc, int lr, int stride) {
    const int t = blockIdx.y;
    const int seg = blockIdx.x;
    const int i = seg * (int) blockDim.x + (int) threadIdx.x;
    const float* row = u + (size_t) t * stride;
    if (i < lr) lo[(size_t) t * lr + i] = hc_silu_scaled(row[i], hc);
    if (b && seg == 0)
        for (int j = (int) threadIdx.x; j < hc; j += (int) blockDim.x)
            b[(size_t) t * hc + j] = hc_inject_weight(row[lr + j], hc);
}

// One block a (row, 256-channel group): every output channel is independent, so the group split changes no sum
// and lets the row use several SMs instead of one, which is what a one-block-a-row launch costs at decode.
__global__ void hc_mean_kernel(const float* __restrict__ gate, const float* __restrict__ xh,
                               float* __restrict__ h0, int hc, int e, int per_row) {
    const int t = blockIdx.x / per_row;
    const int i = (int) (blockIdx.x - t * per_row) * (int) blockDim.x + (int) threadIdx.x;
    if (i >= e) return;
    const float* g = gate + (size_t) t * hc * e;
    const float* x = xh + (size_t) t * hc * e;
    float acc = 0.f;
    for (int s = 0; s < hc; ++s) acc = hc_gate_mean_add(acc, g[(size_t) s * e + i], x[(size_t) s * e + i], hc);
    h0[(size_t) t * e + i] = acc;
}

__global__ void hc_combine_kernel(float* __restrict__ r, const float* __restrict__ h,
                                  const float* __restrict__ b, int hc, int e, size_t total) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t t = i / (size_t) (hc * e);
        const int rem = (int) (i - t * (size_t) (hc * e));
        const int s = rem / e, d = rem - s * e;
        r[i] = hc_apply(r[i], h[(size_t) t * e + d], b[t * hc + s]);
    }
}

/// hc_combine_kernel's write-back, a float4 of channels a thread (HYPER_QWEN4_GR_FAST; the reference's
/// q4_moe_combine_gr_write_vec4_kernel tail write).  Each element is hc_apply's own expression on its
/// own (r, h, b) triple, so the bytes are the scalar kernel's for any input; the vector changes only how many of them
/// one thread touches.  The four streams of a channel are hc_apply's loop in its order, one after the other.
__global__ void hc_combine_vec4_kernel(float4* __restrict__ r4, const float4* __restrict__ h4,
                                       const float* __restrict__ b, int hc, int e4) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= e4) return;
    const int t = blockIdx.y;
    const float4 hv = h4[(size_t) t * (size_t) e4 + (size_t) i];
    const float* bs = b + (size_t) t * (size_t) hc;
    float4* rs = r4 + (size_t) t * (size_t) hc * (size_t) e4 + (size_t) i;
    for (int s = 0; s < hc; ++s) {
        const float bv = bs[s];
        float4 rv = rs[(size_t) s * (size_t) e4];
        rv.x = hc_apply(rv.x, hv.x, bv);
        rv.y = hc_apply(rv.y, hv.y, bv);
        rv.z = hc_apply(rv.z, hv.z, bv);
        rv.w = hc_apply(rv.w, hv.w, bv);
        rs[(size_t) s * (size_t) e4] = rv;
    }
}

// --------------------------------------------------------------------- the fused decode path (one launch each)
//
// A Q8_0 block is one fp16 scale then 32 int8 codes, 34 bytes; value j of a block is q[j] * d.  That is the
// unit's own reader's arithmetic (qwen4_ple.cpp, ple_dequant_row / kPleQ8_0) and the engine's Q8_0 convention.
constexpr int kHcQ8BlockBytes = 34;
constexpr int kHcQ8BlockValues = 32;

// The two arms of the decode read, and the state they are read through.  Each is an environment arm, read once
// (static below), and each can be forced for a test by hc_arm_override: -1 keeps the environment, 0 forces the
// arm off, 1 forces it on.  The engine never calls the override; a hot path pays one int compare.
namespace arms {
inline int g_two_launch = -1;
inline int g_rpw1 = -1;
inline int g_launches = 0;

inline bool env_on(const char* name) {
    const char* v = std::getenv(name);
    // Default on (owner order 2026-12-10): an unset or empty word arms the arm, "0" turns it off.
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}
}  // namespace arms

/// Rows a down block serves at `rows`: the RPW1 arm halves it inside a decode window so a one-row call reaches
/// more SMs (the reference's grid at T=1), and every other row count keeps the default eight.
constexpr int kHcArmRows = 8;         // the decode window the RPW1 arm serves (kHcFastRows)
constexpr int kHcRpwWarps = 4;        // its rows a down block
constexpr int kHcArmStreams = 8;      // the four dots the latency-hidden up kernel holds at once
constexpr int kHcTwoLaunchShared = 48 * 1024;   // dynamic shared bytes a block may take without an opt-in

/// One Q8_0 row's dot with `vec`, block b landing on lane b, b + lanes, ...  The block's codes are summed first
/// and then scaled, so the value is the block's own dot times its own scale.
__device__ inline float hc_q8_dot(const unsigned char* __restrict__ row, const float* __restrict__ vec, int n,
                                  int lane, int lanes) {
    float acc = 0.f;
    const int nb = n / kHcQ8BlockValues;
    for (int b = lane; b < nb; b += lanes) {
        const unsigned char* blk = row + (size_t) b * kHcQ8BlockBytes;
        const unsigned short s16 = (unsigned short) (blk[0] | ((unsigned short) blk[1] << 8));
        const float d = __half2float(__ushort_as_half(s16));
        const signed char* q = (const signed char*) (blk + 2);
        const float* v = vec + (size_t) b * kHcQ8BlockValues;
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kHcQ8BlockValues; ++j) s += (float) q[j] * v[j];
        acc += s * d;
    }
    return acc;
}

/// The down product and the SiLU/inject epilogues: one warp an output row, `W` rows a block.  The row's Q8_0
/// blocks land on the warp's lanes and the shuffle tree adds them, exactly as the one-block read's phase B did,
/// so u and lo are its values; the epilogue is the same expression on the warp's own result.  W is a template
/// parameter because the RPW1 arm asks for more blocks at a decode call; a row's arithmetic never depends on how
/// many rows share its block.
template <int W>
__global__ void hc_read_down_kernel(const float* __restrict__ xh, const unsigned char* __restrict__ down_q8,
                                    float* __restrict__ lo, float* __restrict__ b, int hc, int e, int lr_stored,
                                    int lr) {
    const int t = blockIdx.y;
    const int row = (int) (blockIdx.x * W + (threadIdx.x >> 5));
    if (row >= lr_stored) return;
    const int lane = (int) (threadIdx.x & 31);
    const int d = hc * e;
    const float* xs = xh + (std::size_t) t * d;
    const std::size_t down_row = (std::size_t) (d / kHcQ8BlockValues) * kHcQ8BlockBytes;
    float s = hc_q8_dot(down_q8 + (std::size_t) row * down_row, xs, d, lane, 32);
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane != 0) return;   // no sync follows, so a warp may leave here while the rest of the block runs on
    if (row < lr) {
        lo[(std::size_t) t * lr + row] = hc_silu_scaled(s, hc);
    } else if (b != nullptr) {
        b[(std::size_t) t * hc + (row - lr)] = hc_inject_weight(s, hc);
    }
}

/// S5: the grouped RMSNorm and the down product in ONE launch.  The block is 256 threads, the width hc_norm_kernel
/// reduces with, so the 256-partial pairwise tree is that kernel's tree and xh is its answer bit for bit; each
/// stream's normalized row is kept in dynamic shared memory, so the down product reads the values the block just
/// made.  Tile 0 also writes xh, which the folded up launch then reads (a launch boundary orders it; no other tile
/// writes it, so there is no race).  The down rows are `W` to a block, a row a warp, in hc_read_down_kernel's
/// arithmetic.  Every tile recomputes the norm: that redundancy is the reference's form (k_hc_nd)
/// and the reason this arm is A/B'd, not defaulted -- it is cheap on a wide card and was a loss on a V100.
__global__ void hc_norm_down_kernel(const float* __restrict__ resid, const float* __restrict__ gamma,
                                    const unsigned char* __restrict__ down_q8, float* __restrict__ xh,
                                    float* __restrict__ lo, float* __restrict__ b, int hc, int e, int lr_stored,
                                    int lr, int W, float eps) {
    extern __shared__ float sxh[];   // hc * e floats: this row's normalized streams
    __shared__ float red[256];
    const int t = blockIdx.y;
    const int d = hc * e;
    const float* x = resid + (std::size_t) t * d;
    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);

    for (int s = 0; s < hc; ++s) {
        const float* xs = x + (std::size_t) s * e;
        float ss = 0.f;
        for (int i = (int) threadIdx.x; i < e; i += (int) blockDim.x) ss += xs[i] * xs[i];
        red[threadIdx.x] = ss;
        __syncthreads();
        for (int step = (int) (blockDim.x >> 1); step > 0; step >>= 1) {
            if ((int) threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
            __syncthreads();
        }
        const float inv = hc_rms_inv(red[0], e, eps);
        const float* g = gamma + (std::size_t) s * e;
        float* os = sxh + (std::size_t) s * e;
        float* go = xh + (std::size_t) t * d + (std::size_t) s * e;
        for (int i = (int) threadIdx.x; i < e; i += (int) blockDim.x) {
            const float v = xs[i] * inv * g[i];   // hc_norm_kernel's expression, in its order
            os[i] = v;
            if (blockIdx.x == 0) go[i] = v;
        }
        __syncthreads();   // this stream is in shared memory before the next stream reuses the tree
    }

    if (warp >= W) return;   // every sync above is done; a warp with no rows leaves without one
    const std::size_t down_row = (std::size_t) (d / kHcQ8BlockValues) * kHcQ8BlockBytes;
    const int workers = (int) gridDim.x * W;
    for (int row = (int) blockIdx.x * W + warp; row < lr_stored; row += workers) {
        float s = hc_q8_dot(down_q8 + (std::size_t) row * down_row, sxh, d, lane, 32);
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane != 0) continue;
        if (row < lr) {
            lo[(std::size_t) t * lr + row] = hc_silu_scaled(s, hc);
        } else if (b != nullptr) {
            b[(std::size_t) t * hc + (row - lr)] = hc_inject_weight(s, hc);
        }
    }
}

/// The up GEMV folded into the gated mean: one thread an output channel, kHcReadUpThreads channels a block.  The
/// channel's four stream contributions are still added in stream order, and each gate is still the whole row's
/// dot walked block by block (one lane), so h0 is the one-block read's value.  When h0_q8 is non-null the warp
/// also writes h0's Q8_1 image: channels are thread-contiguous here, so a warp owns one 32-block and its image
/// is hc_mean_q8_kernel's bytes (the same quantizer, the same flat rows*e layout) without a second launch.
__device__ __forceinline__ void hc_q8_block(float v, unsigned char* blk, int lane);
/// LATENT is the RPW1 arm's read order: the four stream gates are four independent dots, so they are all issued
/// before any of them is folded; the fold into h0 still walks s = 0..hc-1 through the same expression, so the
/// value is the default kernel's to the bit.  The gate of one stream is never a term of another.
template <bool LATENT>
__global__ void hc_read_up_kernel(const unsigned char* __restrict__ up_q8, const float* __restrict__ xh,
                                  const float* __restrict__ lo, float* __restrict__ h0,
                                  unsigned char* __restrict__ h0_q8, int hc, int e, int lr) {
    const int t = blockIdx.y;
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= e) return;
    const std::size_t up_row = (std::size_t) (lr / kHcQ8BlockValues) * kHcQ8BlockBytes;
    const float* x = xh + (std::size_t) t * hc * e;
    const float* l = lo + (std::size_t) t * lr;
    float acc = 0.f;
    if (LATENT && hc <= kHcArmStreams) {
        // The four dots are independent, so they are issued before any of them is folded; the fold below is the
        // default path's own statement, in the same order, so the value is that path's to the bit.
        float gate[kHcArmStreams];
        for (int s = 0; s < hc; ++s) gate[s] = hc_q8_dot(up_q8 + (std::size_t) (s * e + i) * up_row, l, lr, 0, 1);
        for (int s = 0; s < hc; ++s) acc = hc_gate_mean_add(acc, gate[s], x[(std::size_t) s * e + i], hc);
    } else {
        for (int s = 0; s < hc; ++s) {
            const float gate = hc_q8_dot(up_q8 + (std::size_t) (s * e + i) * up_row, l, lr, 0, 1);
            acc = hc_gate_mean_add(acc, gate, x[(std::size_t) s * e + i], hc);
        }
    }
    h0[(std::size_t) t * e + i] = acc;
    if (h0_q8 != nullptr) {
        // This thread's own value is its whole 32-block's lane, so no sync is needed before the warp quantizes.
        const int lane = (int) (threadIdx.x & 31);
        unsigned char* q = h0_q8 + ((std::size_t) t * e + (std::size_t) i) / kHcQ8BlockValues * kHcQ8_1Bytes;
        hc_q8_block(acc, q, lane);
    }
}

/// One (row, stream): r = hc_apply(r, h, b) in place, then the same grouped RMS into xh, in hc_norm_kernel's
/// order, so xh is that kernel's answer for the written r.
__global__ void hc_combine_norm_kernel(float* __restrict__ r, const float* __restrict__ h,
                                      const float* __restrict__ b, const float* __restrict__ gamma,
                                      float* __restrict__ xh, int hc, int e, float eps) {
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    float* rs = r + (size_t) t * hc * e + (size_t) s * e;
    const float* hs = h + (size_t) t * e;
    __shared__ float red[256];
    const float bs = b != nullptr ? b[(size_t) t * hc + s] : 1.f;

    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        const float v = hc_apply(rs[i], hs[i], bs);
        rs[i] = v;
        ss += v * v;
    }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = hc_rms_inv(red[0], e, eps);
    const float* g = gamma + (size_t) s * e;
    float* out = xh + (size_t) t * hc * e + (size_t) s * e;
    for (int i = threadIdx.x; i < e; i += blockDim.x) out[i] = rs[i] * inv * g[i];
}

// ---------------------------------------------------------- the decode fast path's Q8_1 emitters (one launch)
//
// native_quantize_q8_1_kernel (src/kernels/cuda/native_mmvq.cu) is one warp a 32-value block: the XOR-tree max
// and sum, d = amax / 127 kept finite, the codes roundf(x / d) clamped to +-127, the block's scale and sum as
// fp16 (q8_1_finite.hpp).  These helpers repeat it exactly, so the bytes are the ones the engine's lin() would
// have written, and the GEMV reads the same input either way.
__device__ __forceinline__ float hc_q8_finite(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ signed char hc_q8_code(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return (signed char) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

__device__ __forceinline__ float hc_q8_warp_max(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
    return x;
}

__device__ __forceinline__ float hc_q8_warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
    return x;
}

/// One 32-block of `v` (lane already picked) to the Q8_1 block at `blk`, in native_quantize_q8_1_kernel's layout.
__device__ __forceinline__ void hc_q8_block(const float v, unsigned char* blk, int lane) {
    const float amax = hc_q8_warp_max(fabsf(v));
    const float sum = hc_q8_warp_sum(v);
    const float d = hc_q8_finite(amax / 127.0f);
    if (lane == 0) {
        const unsigned short dh = __half_as_ushort(__float2half(d));
        const unsigned short sh = __half_as_ushort(__float2half(hc_q8_finite(sum)));
        blk[0] = (unsigned char) (dh & 0xFFu);
        blk[1] = (unsigned char) (dh >> 8);
        blk[2] = (unsigned char) (sh & 0xFFu);
        blk[3] = (unsigned char) (sh >> 8);
    }
    ((signed char*) (blk + 4))[lane] = hc_q8_code(v, d, amax);
}

/// hc_norm_kernel's grouped RMS into xh, then the Q8_1 image of each (row, stream) slice.  e a whole 32-blocks.
__global__ void hc_norm_q8_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                  float* __restrict__ xh, unsigned char* __restrict__ xh_q8, int hc, int e,
                                  float eps) {
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    const float* xs = x + (size_t) t * hc * e + (size_t) s * e;
    __shared__ float red[256];
    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) ss += xs[i] * xs[i];
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = hc_rms_inv(red[0], e, eps);
    float* out = xh + (size_t) t * hc * e + (size_t) s * e;
    const float* g = gamma + (size_t) s * e;
    for (int i = threadIdx.x; i < e; i += blockDim.x) out[i] = xs[i] * inv * g[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = (int) (threadIdx.x >> 5), warps = (int) (blockDim.x >> 5);
    const int nb = e >> 5;
    unsigned char* qs = xh_q8 + (size_t) (t * hc + s) * (size_t) nb * kHcQ8_1Bytes;
    for (int b = warp; b < nb; b += warps)
        hc_q8_block(out[(size_t) b * 32 + lane], qs + (size_t) b * kHcQ8_1Bytes, lane);
}

/// hc_mean_kernel's gated mean, then the Q8_1 image of h0.  The grid is hc_mean's: one block a (row, 256-channel
/// group), so the per-channel sum and the stored h0 value are that kernel's bit for bit.  The image is the flat
/// rows*e layout native_quantize_q8_1 makes, read at this block's own group: 256 channels are eight whole 32-blocks,
/// and a warp writes one block with hc_q8_block, so each group quantizes independently of the others and in the
/// same block order.  e (and so each row's offset) must be a whole 32-blocks; the host refuses otherwise.
__global__ void hc_mean_q8_kernel(const float* __restrict__ gate, const float* __restrict__ xh,
                                  float* __restrict__ h0, unsigned char* __restrict__ h0_q8, int hc, int e,
                                  int per_row) {
    const int t = blockIdx.x / per_row;
    const int group = (int) (blockIdx.x - t * per_row);
    const int base = group * (int) blockDim.x;
    const int i = base + (int) threadIdx.x;
    if (i < e) {
        const float* g = gate + (size_t) t * hc * e;
        const float* x = xh + (size_t) t * hc * e;
        float acc = 0.f;
        for (int s = 0; s < hc; ++s) acc = hc_gate_mean_add(acc, g[(size_t) s * e + i], x[(size_t) s * e + i], hc);
        h0[(size_t) t * e + i] = acc;
    }
    __syncthreads();   // every h0 value of the group is written before any lane reads one back to quantize it
    const int lane = threadIdx.x & 31, warp = (int) (threadIdx.x >> 5), warps = (int) (blockDim.x >> 5);
    // This block owns one 256-channel group and quantizes only its own 32-blocks.  Reading past its group would
    // quantize channels another block has not written yet; the old width (e - base) did that at every group.
    int span = e - base;
    if (span > (int) blockDim.x) span = (int) blockDim.x;
    const int nb = span >> 5;
    unsigned char* q = h0_q8 + ((size_t) t * e + base) / 32 * kHcQ8_1Bytes;
    for (int b = warp; b < nb; b += warps)
        hc_q8_block(h0[(size_t) t * e + base + (size_t) b * 32 + lane], q + (size_t) b * kHcQ8_1Bytes, lane);
}

/// hc_pre_kernel's SiLU and inject epilogues, then the Q8_1 image of lo.  lr a whole 32-blocks, at most 256.
/// One block a (row, channel segment) under the decode widening (hc_pre_threads): a segment's warps
/// quantize only that segment's 32-blocks, with the same lane-to-element map hc_q8_block always used, so
/// lo, b and the image are the one-block kernel's bit for bit; the sync still orders the segment's own lo
/// writes before its warps read them back, and no block reads another segment's lo.
__global__ void hc_pre_q8_kernel(const float* __restrict__ u, float* __restrict__ lo, float* __restrict__ b,
                                 unsigned char* __restrict__ lo_q8, int hc, int lr, int stride) {
    const int t = blockIdx.y;
    const int seg = blockIdx.x;
    const int base = seg * (int) blockDim.x;
    const float* row = u + (size_t) t * stride;
    float* lr_row = lo + (size_t) t * lr;
    const int i = base + (int) threadIdx.x;
    if (i < lr) lr_row[i] = hc_silu_scaled(row[i], hc);
    if (b && seg == 0)
        for (int j = (int) threadIdx.x; j < hc; j += (int) blockDim.x)
            b[(size_t) t * hc + j] = hc_inject_weight(row[lr + j], hc);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = (int) (threadIdx.x >> 5), warps = (int) (blockDim.x >> 5);
    int span = lr - base;
    if (span > (int) blockDim.x) span = (int) blockDim.x;
    if (span < 0) span = 0;
    const int nb = span >> 5;
    unsigned char* qs = lo_q8 + ((size_t) t * lr + (size_t) base) / 32 * kHcQ8_1Bytes;
    for (int blk_i = warp; blk_i < nb; blk_i += warps)
        hc_q8_block(lr_row[(size_t) base + (size_t) blk_i * 32 + lane], qs + (size_t) blk_i * kHcQ8_1Bytes, lane);
}

/// hc_combine_norm_kernel's write-back and grouped RMS, then the Q8_1 image of xh.  One block a (row, stream), the
/// same 256-thread tree in the same order, so xh is hc_norm_kernel's answer for the written r bit for bit; the image
/// is native_quantize_q8_1's flat rows*(hc*e) layout, one warp a 32-block, so this is hc_norm_q8_kernel's bytes.
/// e a whole 32-blocks; the host refuses otherwise.
__global__ void hc_combine_norm_q8_kernel(float* __restrict__ r, const float* __restrict__ h,
                                         const float* __restrict__ b, const float* __restrict__ gamma,
                                         float* __restrict__ xh, unsigned char* __restrict__ xh_q8, int hc, int e,
                                         float eps) {
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    float* rs = r + (size_t) t * hc * e + (size_t) s * e;
    const float* hs = h + (size_t) t * e;
    __shared__ float red[256];
    const float bs = b != nullptr ? b[(size_t) t * hc + s] : 1.f;

    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        const float v = hc_apply(rs[i], hs[i], bs);
        rs[i] = v;
        ss += v * v;
    }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = hc_rms_inv(red[0], e, eps);
    const float* g = gamma + (size_t) s * e;
    float* out = xh + (size_t) t * hc * e + (size_t) s * e;
    for (int i = threadIdx.x; i < e; i += blockDim.x) out[i] = rs[i] * inv * g[i];
    __syncthreads();   // the whole stream is in xh before a warp reads it back to quantize it
    const int lane = threadIdx.x & 31, warp = (int) (threadIdx.x >> 5), warps = (int) (blockDim.x >> 5);
    const int nb = e >> 5;
    unsigned char* qs = xh_q8 + ((size_t) t * hc + s) * (size_t) nb * kHcQ8_1Bytes;
    for (int blk_i = warp; blk_i < nb; blk_i += warps)
        hc_q8_block(out[(size_t) blk_i * 32 + lane], qs + (size_t) blk_i * kHcQ8_1Bytes, lane);
}

/// S9: the fused write-back.  hc_combine_norm_q8_kernel's block, tree, expression and image, with b formed from
/// the raw gate value the read left in the down/inject product (u[t*stride + lr + s]) instead of read from
/// hc_b_*.  That is the same float hc_pre_kernel, hc_pre_q8_kernel and hc_read_down_kernel hand to
/// hc_inject_weight, so b is the stored value bit for bit and r, xh and xh's image are the pair's.  hc is 4 and
/// e 2048 by the host's shape gate, so the shared weight row and the 256-thread tree are that kernel's.
__global__ void hc_merge_inject_norm_kernel(float* __restrict__ r, const float* __restrict__ y,
                                            const float* __restrict__ raw, int stride, int lr,
                                            const float* __restrict__ gamma, float* __restrict__ xh,
                                            unsigned char* __restrict__ xh_q8, int hc, int e, float eps) {
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    float* rs = r + (size_t) t * hc * e + (size_t) s * e;
    const float* hs = y + (size_t) t * e;
    __shared__ float red[256];
    // The epilogue's own b, formed here instead of stored and read back: same input float, same expression.
    const float bs = hc_merge_inject_weight(raw[(size_t) t * stride + lr + s], hc);

    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        const float v = hc_apply(rs[i], hs[i], bs);
        rs[i] = v;
        ss += v * v;
    }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = hc_rms_inv(red[0], e, eps);
    const float* g = gamma + (size_t) s * e;
    float* out = xh + (size_t) t * hc * e + (size_t) s * e;
    for (int i = threadIdx.x; i < e; i += blockDim.x) out[i] = rs[i] * inv * g[i];
    __syncthreads();   // the whole stream is in xh before a warp reads it back to quantize it
    const int lane = threadIdx.x & 31, warp = (int) (threadIdx.x >> 5), warps = (int) (blockDim.x >> 5);
    const int nb = e >> 5;
    unsigned char* qs = xh_q8 + ((size_t) t * hc + s) * (size_t) nb * kHcQ8_1Bytes;
    for (int blk_i = warp; blk_i < nb; blk_i += warps)
        hc_q8_block(out[(size_t) blk_i * 32 + lane], qs + (size_t) blk_i * kHcQ8_1Bytes, lane);
}

}  // namespace

void hc_norm(const float* x, const float* gamma, float* xh, int hc, int e, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    dim3 grid(hc, rows);
    hc_norm_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, gamma, xh, hc, e, eps);
}

void hc_pre(const float* u, float* lo, float* b, int hc, int lr, int stride, int rows, void* stream) {
    if (rows <= 0) return;
    const int th = hc_pre_threads(rows);
    const int per_row = lr > 0 ? (lr + th - 1) / th : 1;
    hc_pre_kernel<<<dim3((unsigned) per_row, (unsigned) rows), th, 0, (cudaStream_t) stream>>>(u, lo, b, hc, lr,
                                                                                                stride);
}

void hc_mean(const float* gate, const float* xh, float* h0, int hc, int e, int rows, void* stream) {
    if (rows <= 0 || e <= 0) return;
    const int th = hc_mean_threads(rows);
    const int per_row = (e + th - 1) / th;
    hc_mean_kernel<<<rows * per_row, th, 0, (cudaStream_t) stream>>>(gate, xh, h0, hc, e, per_row);
}

void hc_combine(float* r, const float* h, const float* b, int hc, int e, int rows, void* stream) {
    const size_t total = (size_t) rows * hc * e;
    if (total == 0) return;
    // HYPER_QWEN4_GR_FAST=1: the same write-back a float4 a channel at a time.  Every refusal - the arm off, a
    // channel count that is not a whole float4, a negative or empty shape, a pointer off a 16-byte boundary, a null
    // inject row - falls through to the scalar kernel below, unchanged (kernels/misc/gr_fast.hpp).
    if (gr_fast_on() && hc > 0 && (e & 3) == 0 && r != nullptr && h != nullptr && b != nullptr &&
        (((std::uintptr_t) r | (std::uintptr_t) h) & 15u) == 0) {
        const int e4 = e >> 2;
        const int th = hc_combine_threads(rows);
        const dim3 grid((unsigned) ((e4 + th - 1) / th), (unsigned) rows);
        hc_combine_vec4_kernel<<<grid, th, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<float4*>(r), reinterpret_cast<const float4*>(h), b, hc, e4);
        return;
    }
    const int grid = (int) std::min<size_t>(65535, (total + 255) / 256);
    hc_combine_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, h, b, hc, e, total);
}

void hc_read_fused(const float* resid, const float* gamma, const void* down_q8, const void* up_q8, float* xh,
                   float* lo, float* b, float* h0, void* h0_q8, int hc, int e, int lr_stored, int rows,
                   float eps, void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0 || lr_stored <= hc || lo == nullptr) return;
    const int d = hc * e, lr = lr_stored - hc;
    if (d % kHcQ8BlockValues != 0 || lr % kHcQ8BlockValues != 0) return;   // both rows must be whole Q8_0 blocks
    // h0's image is a flat rows*e Q8_1 layout, one 32-block a warp lane.  e a whole block of
    // kHcReadUpThreads channels keeps every up-kernel block full, so no warp in hc_q8_block's shuffle is
    // ever missing a lane that early-returned.
    if (h0_q8 != nullptr && (e % kHcReadUpThreads) != 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    const int warps = hc_down_warps(rows);
    const dim3 up_grid((e + kHcReadUpThreads - 1) / kHcReadUpThreads, rows);
    const bool latent = hc_rpw1_enabled() && rows <= kHcArmRows;
    // The grouped RMS first, which is hc_norm_kernel: one block a stream because a split of its sum would reorder
    // the reduction.  Then the two products, tiled over their output rows so a decode row's read lands on many
    // SMs instead of one block holding a 34832-byte shared image on a single SM.
    const bool two_launch = hc_two_launch_enabled() && (std::size_t) d * sizeof(float) <= (std::size_t) kHcTwoLaunchShared;
    if (two_launch) {
        // Two launches instead of three: the norm rides inside the down launch and the block keeps the normalized
        // row in shared memory (hc_norm_down_kernel).  Tile 0 of each row writes xh for the up launch below.
        const int tiles = (lr_stored + warps - 1) / warps;
        hc_norm_down_kernel<<<dim3((unsigned) tiles, (unsigned) rows), 256, (std::size_t) d * sizeof(float), s>>>(
            resid, gamma, (const unsigned char*) down_q8, xh, lo, b, hc, e, lr_stored, lr, warps, eps);
        arms::g_launches = 1;
        if (latent)
            hc_read_up_kernel<true><<<up_grid, kHcReadUpThreads, 0, s>>>(
                (const unsigned char*) up_q8, xh, lo, h0, (unsigned char*) h0_q8, hc, e, lr);
        else
            hc_read_up_kernel<false><<<up_grid, kHcReadUpThreads, 0, s>>>(
                (const unsigned char*) up_q8, xh, lo, h0, (unsigned char*) h0_q8, hc, e, lr);
        arms::g_launches = 2;
        return;
    }
    hc_norm(resid, gamma, xh, hc, e, rows, eps, stream);
    arms::g_launches = 1;
    if (warps == kHcReadDownWarps)
        hc_read_down_kernel<kHcReadDownWarps><<<dim3((lr_stored + kHcReadDownWarps - 1) / kHcReadDownWarps, rows),
                                                32 * kHcReadDownWarps, 0, s>>>(
            xh, (const unsigned char*) down_q8, lo, b, hc, e, lr_stored, lr);
    else
        hc_read_down_kernel<kHcRpwWarps><<<dim3((lr_stored + kHcRpwWarps - 1) / kHcRpwWarps, rows),
                                           32 * kHcRpwWarps, 0, s>>>(
            xh, (const unsigned char*) down_q8, lo, b, hc, e, lr_stored, lr);
    arms::g_launches = 2;
    if (latent)
        hc_read_up_kernel<true><<<up_grid, kHcReadUpThreads, 0, s>>>(
            (const unsigned char*) up_q8, xh, lo, h0, (unsigned char*) h0_q8, hc, e, lr);
    else
        hc_read_up_kernel<false><<<up_grid, kHcReadUpThreads, 0, s>>>(
            (const unsigned char*) up_q8, xh, lo, h0, (unsigned char*) h0_q8, hc, e, lr);
    arms::g_launches = 3;
}

void hc_combine_norm(float* r, const float* h, const float* b, const float* gamma, float* xh, int hc, int e,
                     int rows, float eps, void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0) return;
    dim3 grid(hc, rows);
    hc_combine_norm_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, h, b, gamma, xh, hc, e, eps);
}

bool hc_combine_norm_q8(float* r, const float* h, const float* b, const float* gamma, float* xh, void* xh_q8,
                        int hc, int e, int rows, float eps, void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0 || (e & 31) != 0 || xh_q8 == nullptr) return false;
    dim3 grid(hc, rows);
    hc_combine_norm_q8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        r, h, b, gamma, xh, (unsigned char*) xh_q8, hc, e, eps);
    return true;
}

void hc_mean_q8(const float* gate, const float* xh, float* h0, void* h0_q8, int hc, int e, int rows, void* stream) {
    if (rows <= 0 || e <= 0 || (e & 31) != 0 || h0_q8 == nullptr) return;
    const int th = hc_mean_threads(rows);
    const int per_row = (e + th - 1) / th;
    hc_mean_q8_kernel<<<rows * per_row, th, 0, (cudaStream_t) stream>>>(
        gate, xh, h0, (unsigned char*) h0_q8, hc, e, per_row);
}

bool hc_merge_inject_enabled() {
    // Read once: ON by default (2026-12-10 speed pass). The kernel forms b from the read's raw
    // gate rows with the identical expression/float as the stored-b path (traps 4/5 untouched);
    // every shape/raw-row refusal keeps hc_combine_norm_q8 + hc_combine byte for byte.
    // HYPER_QWEN4_HC_MERGE_INJECT=0 is the control arm.
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_HC_MERGE_INJECT");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

bool hc_merge_inject_matches(int hc, int e, int lr, int stride) {
    return hc == kHcMergeStreams && e == kHcMergeWidth && lr == kHcMergeRank && stride == lr + hc;
}

bool hc_merge_inject_norm(float* r, const float* y, const float* raw, int stride, int lr, const float* gamma,
                          float* xh, void* xh_q8, int hc, int e, int rows, float eps, void* stream) {
    if (!hc_merge_inject_enabled()) return false;
    if (!hc_merge_inject_matches(hc, e, lr, stride) || rows <= 0) return false;
    if ((e & 31) != 0 || xh_q8 == nullptr) return false;
    if (r == nullptr || y == nullptr || raw == nullptr || gamma == nullptr || xh == nullptr) return false;
    dim3 grid(hc, rows);
    hc_merge_inject_norm_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        r, y, raw, stride, lr, gamma, xh, (unsigned char*) xh_q8, hc, e, eps);
    return true;
}

bool hc_fast_enabled() {
    // Read once: the default is the six-launch read, HYPER_QWEN4_HC_FAST=0 keeps the eight-launch control.
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_HC_FAST");
        return v == nullptr || !(v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

bool hc_read_fused_enabled() {
    // Read once: ON by default (2026-12-10 speed pass). The fused read's shape gate is the same
    // hc_read_fused_q8() the host launch plan uses, so the two cannot drift; every refusal keeps
    // the five calls. HYPER_QWEN4_HC_FUSED=0 is the control arm.
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_HC_FUSED");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

bool hc_two_launch_enabled() {
    // Read once: ON by default since the 2026-12-10 speed pass (=0 control); same-binary A/B on this card
    // still owed (reference: x1.145 on a 5090, -4.5 percent on a V100).
    static const bool on = arms::env_on("HYPER_QWEN4_HC_TWO_LAUNCH");
    return arms::g_two_launch >= 0 ? arms::g_two_launch != 0 : on;
}

bool hc_rpw1_enabled() {
    // Read once: ON by default since the 2026-12-10 speed pass (=0 control); same-binary A/B still owed.
    static const bool on = arms::env_on("HYPER_QWEN4_HC_RPW1");
    return arms::g_rpw1 >= 0 ? arms::g_rpw1 != 0 : on;
}

void hc_arm_override(int two_launch, int rpw1) {
    arms::g_two_launch = two_launch;
    arms::g_rpw1 = rpw1;
}

int hc_read_launch_count() { return arms::g_launches; }

int hc_down_warps(int rows) {
    return hc_rpw1_enabled() && rows > 0 && rows <= kHcArmRows ? kHcRpwWarps : kHcReadDownWarps;
}

bool hc_norm_q8(const float* x, const float* gamma, float* xh, void* xh_q8, int hc, int e, int rows, float eps,
                void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0 || (e & 31) != 0 || xh_q8 == nullptr) return false;
    dim3 grid(hc, rows);
    hc_norm_q8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, gamma, xh, (unsigned char*) xh_q8, hc, e, eps);
    return true;
}

bool hc_pre_q8(const float* u, float* lo, float* b, void* lo_q8, int hc, int lr, int stride, int rows,
               void* stream) {
    if (rows <= 0 || hc <= 0 || lr <= 0 || lr > 256 || (lr & 31) != 0 || lo_q8 == nullptr) return false;
    const int th = hc_pre_threads(rows);
    const int per_row = (lr + th - 1) / th;
    hc_pre_q8_kernel<<<dim3((unsigned) per_row, (unsigned) rows), th, 0, (cudaStream_t) stream>>>(
        u, lo, b, (unsigned char*) lo_q8, hc, lr, stride);
    return true;
}

}  // namespace hyper::qwen4
