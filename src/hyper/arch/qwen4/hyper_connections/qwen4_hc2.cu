// src/hyper/arch/qwen4/hyper_connections/qwen4_hc2.cu - Qwen4's two-launch hyper-connection read, inside the Qwen4 unit.
//
// The five-call read (grouped norm, down lin(), epilogues, up lin(), gated mean) and the write-back that
// follows it are six launches a read, and at decode a launch costs about 59 us.  This file does the read and
// the write-back in two launches.  Launch A runs one block a (row, down-row tile): the block computes the
// grouped RMSNorm of the four streams exactly as hc_norm_kernel does, quantizes xh to the Q8_1 image the
// down product reads exactly as hc_norm_q8_kernel does, and its two 128-thread teams split the merged
// down/inject matrix's rows, each row the exact native_mmvq dot and its own SiLU/inject epilogue.  Launch B runs one
// block a (row, 256-channel group): its warps do the up GEMV, the gated mean and, when asked, the branch
// write-back that hc_combine_kernel would run in a launch of its own.
//
// Every arithmetic step is the existing path's, in its order, so the outputs are byte-identical to the
// five-call chain and to hc_combine.  The reductions that must not move are copied, not approximated:
// hc_norm_kernel's 256-thread sum and pairwise tree, hc_q8_block's warp max/sum quantizer, and native_mmvq's
// Q8_0 dot for one row (thread tid / 4 accumulates blocks b = tid / 4 + 32 i in order, the four 8-value
// quarters of a block sit on kqs = 2 * (tid % 4), the block value is w_scale * a_scale * integer sum, warps
// 1..3 add their partials to warp 0 in order, then the same XOR butterfly).  Duplicating those primitives
// here is deliberate: this is the Qwen4 container and it must not move another arch.
#include "qwen4_hc2.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::poly::qwen4 {
namespace {

// The pinned shape.  The launch layout, the shared buffers and the Q8_1 tiling are sized for it; the host
// gate refuses anything else.
constexpr int kHc2Hc = 4;
constexpr int kHc2E = 2048;
constexpr int kHc2Lr = 256;
constexpr int kHc2Q8BlockBytes = 34;   // Q8_0: one fp16 scale then 32 int8 codes
constexpr int kHc2Q8BlockValues = 32;
constexpr int kHc2BlocksPerRow = kHc2E / kHc2Q8BlockValues;          // Q8_1 / Q8_0 blocks in one stream
constexpr int kHc2LrBlocks = kHc2Lr / kHc2Q8BlockValues;             // blocks in lo / one up row
constexpr int kHc2QsBytes = kHc2Hc * kHc2BlocksPerRow * kHcQ8_1Bytes;
// Two teams of 128 threads a block, each team one down row at a time.  More groups buy SM fill at decode
// and pay a repeated activation read (each group recomputes the norm for its row); 64 groups (128 teams, so
// about two rows a team) fills the card's SMs for a single row and repeats a 32 KiB activation read 64 times
// against the 2.1 MiB of down weights it drives.
constexpr int kHc2GroupsA = 64;

// ---------------------------------------------------------------- the Q8_0 dot, native_mmvq's exact order
//
// native_mmvq's Q8_0 layout (src/kernels/cuda/native_mmvq.cu, small_q8_dot / SmallTraits<Q80Block, 8>): one
// output row is a block of 128 threads; thread tid accumulates blocks tid / 4, tid / 4 + 32, ...; each block
// contributes its weight scale times its activation scale times the integer dot of 8 int8 values (the two
// dp4a at kqs = 2 * (tid % 4) and kqs + 1).  Copied here verbatim in shape.

__device__ __forceinline__ int hc2_load_int_b2(const void* ptr, int i32) {
    const unsigned short* x = (const unsigned short*) ptr;
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __forceinline__ int hc2_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int s = c;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int va = (int) (signed char) ((a >> (8 * j)) & 0xFF);
        const int vb = (int) (signed char) ((b >> (8 * j)) & 0xFF);
        s += va * vb;
    }
    return s;
#endif
}

/// One Q8_0 block of an output row against one Q8_1 activation block, the exact small_q8_dot expression.
__device__ __forceinline__ float hc2_q8_0_dot_block(const unsigned char* __restrict__ row,
                                                    const unsigned char* __restrict__ act, int kqs) {
    const int v0 = hc2_load_int_b2(row + 2, kqs + 0);
    const int v1 = hc2_load_int_b2(row + 2, kqs + 1);
    const int u0 = reinterpret_cast<const int*>(act + 4)[kqs + 0];
    const int u1 = reinterpret_cast<const int*>(act + 4)[kqs + 1];
    int sumi = 0;
    sumi = hc2_dp4a(v0, u0, sumi);
    sumi = hc2_dp4a(v1, u1, sumi);
    const float d0 = __half2float(*(const __half*) row);
    const float d1 = __low2float(*(const __half2*) act);
    return d0 * d1 * (float) sumi;
}

// ---------------------------------------------------------------- the Q8_1 image, hc_q8_block's exact bytes
//
// native_quantize_q8_1_kernel / hc_q8_block: one warp a 32-value block, the XOR-tree max and sum, d =
// amax / 127 kept finite, the codes roundf(x / d) clamped to +-127, the block's scale and sum as fp16.
__device__ __forceinline__ float hc2_q8_finite(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ signed char hc2_q8_code(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return (signed char) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

__device__ __forceinline__ float hc2_q8_warp_max(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
    return x;
}

__device__ __forceinline__ float hc2_q8_warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
    return x;
}

__device__ __forceinline__ void hc2_q8_block(float v, unsigned char* blk, int lane) {
    const float amax = hc2_q8_warp_max(fabsf(v));
    const float sum = hc2_q8_warp_sum(v);
    const float d = hc2_q8_finite(amax / 127.0f);
    if (lane == 0) {
        const unsigned short dh = __half_as_ushort(__float2half(d));
        const unsigned short sh = __half_as_ushort(__float2half(hc2_q8_finite(sum)));
        blk[0] = (unsigned char) (dh & 0xFFu);
        blk[1] = (unsigned char) (dh >> 8);
        blk[2] = (unsigned char) (sh & 0xFFu);
        blk[3] = (unsigned char) (sh >> 8);
    }
    ((signed char*) (blk + 4))[lane] = hc2_q8_code(v, d, amax);
}

// ---------------------------------------------------------------- launch A: norm, down, epilogues
//
// One block a (row, group of the down-row partition).  The 256 threads first compute the norm
// exactly as hc_norm_kernel: thread t sums i = t, t + 256, ..., then the same pairwise tree over 256
// partials.  xh and its Q8_1 image are then written, and the block's two 128-thread teams take the down
// rows in a strided partition, each row the exact native_mmvq reduction.  Only group 0 writes xh; every
// group computes its own private Q8_1 image for the dot, and the values are the same bytes.
__global__ void hc2_read_a_kernel(const float* __restrict__ resid, const float* __restrict__ gamma,
                                  const unsigned char* __restrict__ down_q8, float* __restrict__ xh,
                                  float* __restrict__ lo, float* __restrict__ b, int hc, int e,
                                  int lr_stored, int groups, float eps) {
    const int t = blockIdx.y;
    const int g = blockIdx.x;
    const int d = hc * e;
    const int lr = lr_stored - hc;
    const int nb = e >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int warps = (int) blockDim.x >> 5;
    const int team = (int) threadIdx.x >> 7;
    const int lteam = (int) threadIdx.x & 127;
    const int twarp = lteam >> 5;
    const int tlane = lteam & 31;
    const int kp = lteam >> 2;       // tid / 4: the block index stride native_mmvq gives this thread
    const int kqs = 2 * (lteam & 3);

    __shared__ float red[256];
    __shared__ float part[2][3][32];
    __shared__ __align__(16) unsigned char qs[kHc2QsBytes];

    const float* x = resid + (size_t) t * d;
    float* xout = xh + (size_t) t * d;

    for (int s = 0; s < hc; ++s) {
        const float* xs = x + (size_t) s * e;
        float ss = 0.f;
        for (int i = (int) threadIdx.x; i < e; i += (int) blockDim.x) ss += xs[i] * xs[i];
        red[threadIdx.x] = ss;
        __syncthreads();
        for (int step = (int) (blockDim.x >> 1); step > 0; step >>= 1) {
            if ((int) threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
            __syncthreads();
        }
        const float inv = hc_rms_inv(red[0], e, eps);
        const float* gs = gamma + (size_t) s * e;
        float* os = xout + (size_t) s * e;
        for (int blk = warp; blk < nb; blk += warps) {
            const int i = blk * 32 + lane;
            const float v = xs[i] * inv * gs[i];
            if (g == 0) os[i] = v;
            hc2_q8_block(v, qs + ((size_t) s * nb + blk) * kHcQ8_1Bytes, lane);
        }
        __syncthreads();   // red may be reused by the next stream only after every thread took its inv
    }

    // The down GEMV: two teams of 128 threads, a row a team a pass.  A row is native_mmvq's
    // native_small_mmvq_kernel<Q80Block, 8, false>: blocks kp, kp + 32, ... on this thread, warps 1..3 of the
    // team add to warp 0, then the XOR butterfly.
    const int workers = groups * 2;
    const int iters = (lr_stored + workers - 1) / workers;
    const int wrow = g * 2 + team;
    const size_t row_blocks = (size_t) (d >> 5);
    for (int it = 0; it < iters; ++it) {
        const int r = wrow + it * workers;
        const bool live = r < lr_stored;
        const int rr = live ? r : 0;
        const unsigned char* wrowp = down_q8 + (size_t) rr * row_blocks * kHc2Q8BlockBytes;
        float acc = 0.f;
        for (int kbx = kp; kbx < (int) row_blocks; kbx += 32)
            acc += hc2_q8_0_dot_block(wrowp + (size_t) kbx * kHc2Q8BlockBytes,
                                      qs + (size_t) kbx * kHcQ8_1Bytes, kqs);
        if (twarp > 0) part[team][twarp - 1][tlane] = acc;
        __syncthreads();
        if (twarp == 0) {
            float v = acc;
            for (int l = 0; l < 3; ++l) v += part[team][l][tlane];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (tlane == 0 && live) {
                if (r < lr) lo[(size_t) t * lr + r] = hc_silu_scaled(v, hc);
                else if (b != nullptr) b[(size_t) t * hc + (r - lr)] = hc_inject_weight(v, hc);
            }
        }
        __syncthreads();   // part is reused by the next row only after warp 0 read it
    }
}

// ---------------------------------------------------------------- launch B: up, gated mean, write-back
//
// One block a (row, 256-channel group) of e, the grid hc_mean_kernel uses.  The block loads this row's lo,
// builds its Q8_1 image exactly as hc_pre_q8_kernel does, then a warp a channel computes the four up dots
// (one row a stream) and folds them into h0 in the hc_mean_kernel order.  The optional write-back is
// hc_combine_kernel's formula, r = r + h * b, over the same 256 channels of the four streams.
__global__ void hc2_read_b_kernel(const unsigned char* __restrict__ up_q8, const float* __restrict__ xh,
                                  const float* __restrict__ lo, float* __restrict__ h0,
                                  float* __restrict__ apply_r, const float* __restrict__ apply_h,
                                  const float* __restrict__ apply_b, int hc, int e, int lr) {
    const int t = blockIdx.y;
    const int g = blockIdx.x;
    const int d = hc * e;
    const int base = g * (int) blockDim.x;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int warps = (int) blockDim.x >> 5;

    __shared__ float slo[kHc2Lr];
    __shared__ __align__(16) unsigned char lq[kHc2LrBlocks * kHcQ8_1Bytes];

    if ((int) threadIdx.x < lr) slo[threadIdx.x] = lo[(size_t) t * lr + threadIdx.x];
    __syncthreads();
    const int lr_blocks = lr >> 5;
    for (int blk = warp; blk < lr_blocks; blk += warps)
        hc2_q8_block(slo[blk * 32 + lane], lq + blk * kHcQ8_1Bytes, lane);
    __syncthreads();

    // One warp a channel: 32 lanes cover the eight 32-value blocks of an up row (p = lane / 4, q = lane % 4),
    // then the same XOR butterfly.  native_mmvq's warps 1..3 hold zeros at this K and only add them, so a
    // single warp gives the same bits.
    const int kp = lane >> 2;
    const int kqs = 2 * (lane & 3);
    const int per_warp = (int) blockDim.x >> 3;   // channels a warp: 32 for a 256-thread block
    for (int k = 0; k < per_warp; ++k) {
        const int i = base + warp + k * warps;
        if (i >= e) break;
        float acc = 0.f;
        for (int s = 0; s < hc; ++s) {
            const unsigned char* row = up_q8 + (size_t) (s * e + i) * lr_blocks * kHc2Q8BlockBytes;
            float gate = 0.f;
            if (kp < lr_blocks) gate = hc2_q8_0_dot_block(row + (size_t) kp * kHc2Q8BlockBytes,
                                                         lq + (size_t) kp * kHcQ8_1Bytes, kqs);
            for (int off = 16; off > 0; off >>= 1) gate += __shfl_xor_sync(0xffffffffu, gate, off);
            acc = hc_gate_mean_add(acc, gate, xh[(size_t) t * d + (size_t) s * e + i], hc);
        }
        if (lane == 0) {
            h0[(size_t) t * e + i] = acc;
            if (apply_r != nullptr) {
                const float hv = apply_h[(size_t) t * e + i];
                float* rr = apply_r + (size_t) t * d;
                for (int s = 0; s < hc; ++s) {
                    const float bs = apply_b != nullptr ? apply_b[(size_t) t * hc + s] : 1.f;
                    rr[(size_t) s * e + i] = hc_apply(rr[(size_t) s * e + i], hv, bs);
                }
            }
        }
    }
}

}  // namespace

bool hc2_matches(int hc, int e, int lr) {
    return hc == kHc2Hc && e == kHc2E && lr == kHc2Lr;
}

bool hc_read_fused2(const float* resid, const float* gamma, const void* down_q8, const void* up_q8,
                    float* xh, float* lo, float* b, float* h0, int hc, int e, int lr_stored, int rows,
                    float eps, void* stream, float* apply_r, const float* apply_h, const float* apply_b) {
    if (rows <= 0) return true;
    const int lr = lr_stored - hc;
    if (!hc2_matches(hc, e, lr)) return false;
    if (resid == nullptr || gamma == nullptr || down_q8 == nullptr || up_q8 == nullptr || xh == nullptr ||
        lo == nullptr || h0 == nullptr)
        return false;
    if (apply_r != nullptr && apply_h == nullptr) return false;
    cudaStream_t s = (cudaStream_t) stream;

    dim3 grid_a((unsigned) kHc2GroupsA, (unsigned) rows);
    hc2_read_a_kernel<<<grid_a, 256, 0, s>>>(resid, gamma, (const unsigned char*) down_q8, xh, lo, b, hc, e,
                                             lr_stored, kHc2GroupsA, eps);

    const int groups_b = (e + 255) / 256;
    dim3 grid_b((unsigned) groups_b, (unsigned) rows);
    hc2_read_b_kernel<<<grid_b, 256, 0, s>>>((const unsigned char*) up_q8, xh, lo, h0, apply_r, apply_h,
                                             apply_b, hc, e, lr);
    return true;
}

}  // namespace strata::poly::qwen4
