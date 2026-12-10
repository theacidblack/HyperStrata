// src/hyper/arch/qwen4/hyper_connections/qwen4_hc_gr.cu - Qwen4's fused GR (gated-residual) read, inside the Qwen4 unit.
//
// The fused counterpart of qwen4_hc2.cu's two-launch read, carrying the reference fused GR read's two
// folds (fused_gr.cu gr_down_kernel / gr_up_kernel) tailored to this unit's pinned shape (hc 4, e 2048,
// lr 256, one token a row):
//   (a) the norm folded into the down (GR) dot: launch A stages each stream's activation for the down
//       product's Q8_1 image in the same launch that computes the norm, so no separate norm launch or
//       scaled-xh round trip stands between the norm and the dot.  The fold is taken only where it is
//       exact: per stream, when that stream's scale == 1.0f the staged value is xs * gs (the multiply
//       by exactly 1.0f dropped); otherwise it is xs * scale * gs, the unfused expression.  The
//       reference v3 form (stage unscaled, apply rs[c] to the partial dots in the up prologue,
//       fused_gr.cu:752-755) is NOT taken: that file names it another summation order, not bitwise,
//       and rescaling also moves the Q8_1 quantizer codes.  Here both branches are hc2's arithmetic.
//   (b) the up projection folded into the gated mean: launch B computes each stream's up dot and folds
//       it into h0 through hc_gate_mean_add in stream order, as hc2_read_b_kernel does, and optionally
//       rides the write-back in the same launch.
//
// Bit-equivalence argument (the gate for this file).  Launch A is hc2_read_a_kernel with one branch:
// when scale == 1.0f, (xs * 1.0f) * gs == xs * gs bit for bit for every finite xs (multiplication by
// exactly 1.0f is exact and preserves a signed zero), so the value handed to the Q8_1 quantizer, the
// quantizer's bytes, the down dot over them, and the xh written are the unfused path's.  When
// scale != 1.0f the staged value is xs * scale * gs, character for character hc2's expression.  Launch
// B is hc2_read_b_kernel unchanged.  xh, lo, b, h0 and the optional write-back are therefore
// hc_read_fused2's bit for bit, on either branch, for any input; the scale == 1.0f stream merely
// skips one exact multiply a element in launch A.  Trait 4 (gamma stored folded as 1 + w, used
// as-is) and trait 5 (h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]; write-back X + b*h,
// b = 2*sigmoid(z/4)) are declared in qwen4_hc_gr.hpp and unchanged here.  The rows-per-warp choice
// is hc2's (one down row a 128-thread team, one channel a warp in launch B); the
// HYPER_QWEN4_HC_TWO_LAUNCH / HYPER_QWEN4_HC_RPW1 arms in qwen4_hc.cu are untouched by this file.
//
// Arm HYPER_QWEN4_HC_GR_FUSED (hc_gr_fused_enabled below), read once, compiled default OFF.  No
// caller is wired to hc_read_gr_fused yet.
#include "qwen4_hc_gr.hpp"

#include <cstdlib>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hyper::qwen4 {
namespace {

// The pinned shape, as in qwen4_hc2.cu.
constexpr int kGrHc = 4;
constexpr int kGrE = 2048;
constexpr int kGrLr = 256;
constexpr int kGrQ8BlockBytes = 34;   // Q8_0: one fp16 scale then 32 int8 codes
constexpr int kGrQ8BlockValues = 32;
constexpr int kGrBlocksPerRow = kGrE / kGrQ8BlockValues;              // Q8_1 / Q8_0 blocks in one stream
constexpr int kGrLrBlocks = kGrLr / kGrQ8BlockValues;                 // blocks in lo / one up row
constexpr int kGrQsBytes = kGrHc * kGrBlocksPerRow * kHcQ8_1Bytes;
constexpr int kGrGroupsA = kGrE / 256;
constexpr int kGrChanB = 128;

// ---------------------------------------------------------------- the Q8_0 dot, native_mmvq's exact order
// (qwen4_hc2.cu's primitives, renamed: same thread/block walk, same warp adds, same XOR butterfly).

__device__ __forceinline__ int hcgr_load_int_b2(const void* ptr, int i32) {
    const unsigned short* x = (const unsigned short*) ptr;
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __forceinline__ int hcgr_dp4a(int a, int b, int c) {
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
__device__ __forceinline__ float hcgr_q8_0_dot_block(const unsigned char* __restrict__ row,
                                                    const unsigned char* __restrict__ act, int kqs) {
    const int v0 = hcgr_load_int_b2(row + 2, kqs + 0);
    const int v1 = hcgr_load_int_b2(row + 2, kqs + 1);
    const int u0 = reinterpret_cast<const int*>(act + 4)[kqs + 0];
    const int u1 = reinterpret_cast<const int*>(act + 4)[kqs + 1];
    int sumi = 0;
    sumi = hcgr_dp4a(v0, u0, sumi);
    sumi = hcgr_dp4a(v1, u1, sumi);
    const float d0 = __half2float(*(const __half*) row);
    const float d1 = __low2float(*(const __half2*) act);
    return d0 * d1 * (float) sumi;
}

// ---------------------------------------------------------------- the Q8_1 image, hc_q8_block's exact bytes

__device__ __forceinline__ float hcgr_q8_finite(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ signed char hcgr_q8_code(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return (signed char) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

__device__ __forceinline__ float hcgr_q8_warp_max(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
    return x;
}

__device__ __forceinline__ float hcgr_q8_warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
    return x;
}

__device__ __forceinline__ void hcgr_q8_block(float v, unsigned char* blk, int lane) {
    const float amax = hcgr_q8_warp_max(fabsf(v));
    const float sum = hcgr_q8_warp_sum(v);
    const float d = hcgr_q8_finite(amax / 127.0f);
    if (lane == 0) {
        const unsigned short dh = __half_as_ushort(__float2half(d));
        const unsigned short sh = __half_as_ushort(__float2half(hcgr_q8_finite(sum)));
        blk[0] = (unsigned char) (dh & 0xFFu);
        blk[1] = (unsigned char) (dh >> 8);
        blk[2] = (unsigned char) (sh & 0xFFu);
        blk[3] = (unsigned char) (sh >> 8);
    }
    ((signed char*) (blk + 4))[lane] = hcgr_q8_code(v, d, amax);
}

// ---------------------------------------------------------------- launch A: norm (folded), down, epilogues
//
// One block a (row, group of the down-row partition), hc2_read_a_kernel's shape.  The one change is the
// staged value: per stream the norm's scale is held in `scale`; when scale == 1.0f the value staged for
// xh and for the down product's Q8_1 image is xs[i] * gs[i] (the exact no-op multiply dropped), and
// otherwise it is xs[i] * scale * gs[i], the unfused expression.  Both are hc2's value bit for bit
// (file head).  Only group 0 writes xh; every group computes its own private Q8_1 image for the dot.
__global__ void hcgr_read_a_kernel(const float* __restrict__ resid, const float* __restrict__ gamma,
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
    const int kp = lteam >> 2;
    const int kqs = 2 * (lteam & 3);

    __shared__ float red[256];
    __shared__ float part[2][3][32];
    __shared__ __align__(16) unsigned char qs[kGrQsBytes];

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
        const float scale = hc_rms_inv(red[0], e, eps);
        const float* gs = gamma + (size_t) s * e;
        float* os = xout + (size_t) s * e;
        for (int blk = warp; blk < nb; blk += warps) {
            const int i = blk * 32 + lane;
            // The exact fold: scale == 1.0f makes xs[i] * scale a no-op, so fold it out of the staged
            // value; every other scale keeps today's expression.  Same bits either way (file head).
            const float v = (scale == 1.0f) ? xs[i] * gs[i] : xs[i] * scale * gs[i];
            if (g == 0) os[i] = v;
            hcgr_q8_block(v, qs + ((size_t) s * nb + blk) * kHcQ8_1Bytes, lane);
        }
        __syncthreads();
    }

    const int workers = groups * 2;
    const int iters = (lr_stored + workers - 1) / workers;
    const int wrow = g * 2 + team;
    const size_t row_blocks = (size_t) (d >> 5);
    for (int it = 0; it < iters; ++it) {
        const int r = wrow + it * workers;
        const bool live = r < lr_stored;
        const int rr = live ? r : 0;
        const unsigned char* wrowp = down_q8 + (size_t) rr * row_blocks * kGrQ8BlockBytes;
        float acc = 0.f;
        for (int kbx = kp; kbx < (int) row_blocks; kbx += 32)
            acc += hcgr_q8_0_dot_block(wrowp + (size_t) kbx * kGrQ8BlockBytes,
                                       qs + (size_t) kbx * kGrQ8BlockBytes, kqs);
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
        __syncthreads();
    }
}

// ---------------------------------------------------------------- launch B: up folded into the gated mean
//
// hc2_read_b_kernel unchanged: one block a (row, 256-channel group); a warp a channel computes the four
// up dots and folds each into h0 through hc_gate_mean_add in stream order (the up projection folded
// into the gated mean), then the optional write-back.  xh here is launch A's staged row, which is
// hc2's xh bit for bit on either scale branch, so the fold reads the same values.
__global__ void hcgr_read_b_kernel(const unsigned char* __restrict__ up_q8, const float* __restrict__ xh,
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

    __shared__ float slo[kGrLr];
    __shared__ __align__(16) unsigned char lq[kGrLrBlocks * kHcQ8_1Bytes];

    if ((int) threadIdx.x < lr) slo[threadIdx.x] = lo[(size_t) t * lr + threadIdx.x];
    __syncthreads();
    const int lr_blocks = lr >> 5;
    for (int blk = warp; blk < lr_blocks; blk += warps)
        hcgr_q8_block(slo[blk * 32 + lane], lq + blk * kHcQ8_1Bytes, lane);
    __syncthreads();

    const int kp = lane >> 2;
    const int kqs = 2 * (lane & 3);
    const int per_warp = (int) blockDim.x >> 3;
    for (int k = 0; k < per_warp; ++k) {
        const int i = base + warp + k * warps;
        if (i >= e) break;
        float acc = 0.f;
        for (int s = 0; s < hc; ++s) {
            const unsigned char* row = up_q8 + (size_t) (s * e + i) * lr_blocks * kGrQ8BlockBytes;
            float gate = 0.f;
            if (kp < lr_blocks) gate = hcgr_q8_0_dot_block(row + (size_t) kp * kGrQ8BlockBytes,
                                                           lq + (size_t) kp * kGrQ8BlockBytes, kqs);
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

bool hc_gr_fused_enabled() {
    // Read once: HYPER_QWEN4_HC_GR_FUSED=1 arms the fused GR read; unset or any other word keeps it
    // off, so today's path (hc_read_fused2 / the five calls) stays the compiled default.
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_HC_GR_FUSED");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

bool hc_read_gr_fused(const float* resid, const float* gamma, const void* down_q8, const void* up_q8, float* xh,
                      float* lo, float* b, float* h0, int hc, int e, int lr_stored, int rows, float eps,
                      void* stream, float* apply_r, const float* apply_h, const float* apply_b) {
    if (!hc_gr_fused_enabled()) return false;   // arm off: no launch, outputs untouched, caller falls back
    if (rows <= 0) return true;
    const int lr = lr_stored - hc;
    if (!hc_gr_matches(hc, e, lr)) return false;
    if (resid == nullptr || gamma == nullptr || down_q8 == nullptr || up_q8 == nullptr || xh == nullptr ||
        lo == nullptr || h0 == nullptr)
        return false;
    if (apply_r != nullptr && apply_h == nullptr) return false;
    cudaStream_t s = (cudaStream_t) stream;

    dim3 grid_a((unsigned) kGrGroupsA, (unsigned) rows);
    hcgr_read_a_kernel<<<grid_a, 256, 0, s>>>(resid, gamma, (const unsigned char*) down_q8, xh, lo, b, hc, e,
                                              lr_stored, kGrGroupsA, eps);

    const int groups_b = (e + 255) / 256;
    dim3 grid_b((unsigned) groups_b, (unsigned) rows);
    hcgr_read_b_kernel<<<grid_b, 256, 0, s>>>((const unsigned char*) up_q8, xh, lo, h0, apply_r, apply_h,
                                              apply_b, hc, e, lr);
    return true;
}

}  // namespace hyper::qwen4
