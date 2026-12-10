// src/hyper/arch/qwen4/attention/qwen4_qsa_select_radix.cu - the two radix QSA kernels
// tailored to this engine's pooled cache and block selection.
//
// The two kernels: block_scores_kernel (one warp
// per (query, block), a lane holding 4 consecutive dims, the xor butterfly per head, ReLU per
// head summed in head order) and block_topk_reg_kernel (1024 threads, order keys held in
// registers, per-warp 256-bin histograms folded into warp 0, choose_topk_digit by warp scan,
// block_excl_scan for the emit offsets), with order_key.
// Tailoring to this engine, and what did not survive it:
// - Pooled keys in our three cache formats, not the radix form's float rows: the score kernel reads the
//   same f16/q8_0/q4_0 rows qsa_score_fmt reads (qsa_key_bytes stride, scales trailing), through
//   the packed element accessor below. A wider stride is refused by qsa_radix_shape_ok before
//   any launch.
// - Trap 7's scale: the radix form's warp score is unscaled; the assembled ReLU sum is multiplied by
//   1/sqrt(128) here, on lane 0, so the row this writes is this model's row.
// - Block-weighted selection, not cell-weighted: the radix form's radix counts cells (4 a complete block,
//   1..3 the tail) toward a 2051-cell width and emits cells ascending, which can split a block at
//   the budget edge. Here each complete block weighs 1 toward k=512, the tail is never weighted
//   or scored, and the emitted ids are block ids - the same set qsa_select picks from the same
//   scores, as the header states. The emit order is ascending either way.
// - No dead key and no boosted tail score: our cache has no spare pooled row to score, so the
//   tail is written from the position alone, exactly as the host oracle writes it.
// - Not shipped: the tensor-core, BF16 and two-pass scorers (different summation orders again),
//   the cluster, segment and 256-wide kernels, and the wide re-read select. Past the register
//   kernel's 33792-block reach the launcher returns false and the existing selector runs.
// - No recorded-launch position argument: a captured graph replays at a later position, so this
//   arm is eager-only by construction; the existing capture-safe selector keeps those launches.
//
// Accumulation order, stated plainly: per head, lane l adds its 4 consecutive products left to
// right (the compiler may contract them), then xor-shuffle steps 16, 8, 4, 2, 1 sum the lanes -
// the radix form's order, not the serial order of qsa_score_heads, so a score can differ in its last bits
// and a near-tie at the 512th rank can select differently. The heads are summed in order after
// their ReLUs, then scaled. The radix passes read the finished floats, so given identical score
// bits the picked set is identical to the oracle's, ties to the lower block.
//
// No speed is claimed for this arm on this rig: no reference number is a QSA-select
// measurement here, and nothing here has run on our card. PENDING a same-binary A/B.
#include "qwen4_qsa_select_radix.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace hyper::qwen4 {
namespace {

constexpr int kRadixScoreWarps = 8;  // SCORE_WARPS: warps per CTA in the score kernel
constexpr int kRadixFmtF16 = 0;
constexpr int kRadixFmtQ8 = 1;
constexpr int kRadixFmtQ4 = 2;

// ---- pooled element access: the f16/q8_0/q4_0 rows of QsaCacheLayout (the score.cu form) ------
__device__ __forceinline__ float radix_h2f(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

template <int Fmt>
__device__ __forceinline__ float radix_packed_elem(const uint8_t* key, int d) {
    if (Fmt == kRadixFmtQ8) {  // q8_0: dim int8 codes, then dim/32 half scales
        const __half* sc = reinterpret_cast<const __half*>(key + kQsaRadixDim);
        return (float) (int8_t) key[d] * __half2float(sc[d >> 5]);
    }
    // q4_0: dim/2 bytes, low nibble element j, high nibble element j + 16, then dim/32 half scales.
    const __half* sc = reinterpret_cast<const __half*>(key + kQsaRadixDim / 2);
    const int b = d >> 5, j = d & 31;
    const uint8_t byte = key[b * 16 + (j & 15)];
    const int q = (j < 16) ? (byte & 0x0F) : (byte >> 4);
    return (float) (q - 8) * __half2float(sc[b]);
}

template <int Fmt>
__device__ __forceinline__ int radix_packed_key_bytes() {
    return (Fmt == kRadixFmtQ8 ? kQsaRadixDim : kQsaRadixDim / 2) + (kQsaRadixDim / 32) * 2;
}

template <int Fmt>
__device__ __forceinline__ float radix_key_elem(const void* __restrict__ pooled, int64_t b, int d) {
    if (Fmt == kRadixFmtF16) {
        return radix_h2f(reinterpret_cast<const uint16_t*>(pooled)[(size_t) b * (size_t) kQsaRadixDim +
                                                                     (size_t) d]);
    }
    const uint8_t* key = reinterpret_cast<const uint8_t*>(pooled) +
                         (size_t) b * (size_t) radix_packed_key_bytes<Fmt>();
    return radix_packed_elem<Fmt>(key, d);
}

// ---- the score: one warp a (row, block), the radix lane form ------------------------------------
// A lane holds dims lane*4..lane*4+3 of the key and of each query head. Blocks past the row's
// complete count are written -inf, so the selector can never pick an unscored block; the tail
// incomplete block is not scored here (the selector emits it from the position).
template <int Fmt>
__global__ void __launch_bounds__(kRadixScoreWarps * 32) qsa_radix_score_kernel(
    const float* __restrict__ q, const void* __restrict__ pooled, float* __restrict__ score,
    int score_stride, int rows, long long pos0, int n_blocks, float scale) {
    const int row = (int) blockIdx.y;
    const int b = (int) blockIdx.x * kRadixScoreWarps + (threadIdx.x >> 5);
    if (row >= rows || b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    float* out = score + (size_t) row * (size_t) score_stride;
    const long long pos = pos0 + row;
    int n_complete = (int) ((pos + 1) / kQsaRadixRatio);
    if (n_complete > n_blocks) n_complete = n_blocks;
    if (b >= n_complete) {
        if (lane == 0) out[b] = -INFINITY;
        return;
    }
    const float* qr = q + (size_t) row * (size_t) kQsaRadixHeads * (size_t) kQsaRadixDim +
                      (size_t) lane * 4;
    const float k0 = radix_key_elem<Fmt>(pooled, b, lane * 4);
    const float k1 = radix_key_elem<Fmt>(pooled, b, lane * 4 + 1);
    const float k2 = radix_key_elem<Fmt>(pooled, b, lane * 4 + 2);
    const float k3 = radix_key_elem<Fmt>(pooled, b, lane * 4 + 3);
    float acc = 0.f;
#pragma unroll
    for (int h = 0; h < kQsaRadixHeads; ++h) {
        const float* qh = qr + (size_t) h * (size_t) kQsaRadixDim;
        float d = k0 * qh[0] + k1 * qh[1] + k2 * qh[2] + k3 * qh[3];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        acc += d > 0.f ? d : 0.f;
    }
    if (lane == 0) out[b] = acc * scale;
}

// ---- the register radix select's two scans, the radix forms -------------------------------------
__device__ __forceinline__ int radix_block_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = s_warp[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;               // exclusive per warp
        if (lane == 31) s_warp[kQsaRadixThreads / 32] = z;  // total; the row is Threads/32 + 1 wide
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[kQsaRadixThreads / 32];
    __syncthreads();
    return r;
}

// Called by warp zero after the per-warp histograms have been folded into one: the largest digit
// d with above + (bins over d) + hist[d] >= width, as a warp scan over lane-held bin groups.
__device__ __forceinline__ void radix_choose_topk_digit(const int* bins, int64_t width, int above,
                                                         int& digit, int& above_digit) {
    const int lane = threadIdx.x & 31;
    int h[8], loc = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { h[i] = bins[lane * 8 + i]; loc += h[i]; }
    int sfx = loc;                            // inclusive sum over lanes >= this one
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(0xffffffffu, sfx, o);
        if (lane + o < 32) sfx += y;
    }
    int cum = above + sfx - loc;              // above plus the bins over this lane's group
    int d = -1, ca = 0;
#pragma unroll
    for (int i = 7; i >= 0; --i) {
        if (d < 0 && cum + h[i] >= width) { d = lane * 8 + i; ca = cum; }
        cum += h[i];
    }
    const unsigned hit = __ballot_sync(0xffffffffu, d >= 0);
    if (hit) {
        const int src = 31 - __clz(hit);      // the highest lane with a hit holds the largest digit
        d = __shfl_sync(0xffffffffu, d, src);
        ca = __shfl_sync(0xffffffffu, ca, src);
    } else {
        d = 0;
        ca = above + sfx - h[0];                  // read on lane 0: every bin over 0
    }
    if (lane == 0) { digit = d; above_digit = ca; }
}

// ---- the select: one 1024-thread CTA a row, keys in registers, block-weighted ------------------
// Each thread owns a contiguous chunk of blocks and holds up to kQsaRadixPer order keys. Four
// radix passes (top byte down) fix the threshold key: the largest key with at least k blocks at
// or above it. Blocks over the threshold are all kept; blocks at it are kept lowest-index first
// until the budget fills - the serial oracle's tie rule, written as scans, so the set and the
// ascending emit order match it block for block. At or below 512 complete blocks the identity
// (every block ascending) is written directly, which is trap 8's short-context rule and its
// reach to 2051 tokens in one path.
__global__ void __launch_bounds__(kQsaRadixThreads) qsa_radix_select_kernel(
    const float* __restrict__ scores, int score_stride, long long pos0, QsaSelection* __restrict__ d_out) {
    __shared__ int hist[kQsaRadixThreads / 32][kQsaRadixHistBins];
    __shared__ int s_warp[kQsaRadixThreads / 32 + 1];
    __shared__ int s_digit, s_above;
    const int row = (int) blockIdx.x;
    const long long pos = pos0 + row;
    int n_complete = (int) ((pos + 1) / kQsaRadixRatio);
    if (n_complete > score_stride) n_complete = score_stride;
    if (n_complete < 0) n_complete = 0;
    QsaSelection* out = &d_out[row];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t == 0) {
        out->n_block = 0;
        out->tail_first = 0;
        out->tail_last = -1;
    }
    // The tail comes from the position alone (the host oracle's rule), never from the clamped
    // scored count: a stride narrower than the row's complete blocks cannot move the tail.
    const long long tail_first = ((pos + 1) / kQsaRadixRatio) * (long long) kQsaRadixRatio;
    const bool has_tail = tail_first <= pos;

    if (n_complete <= kQsaRadixTopBlocks) {  // every complete block fits the budget: the identity
        for (int b = t; b < n_complete; b += (int) blockDim.x) out->block[b] = (int32_t) b;
        __syncthreads();
        if (t == 0) {
            out->n_block = n_complete;
            if (has_tail) {
                out->tail_first = tail_first;
                out->tail_last = pos;
            }
        }
        return;
    }

    const float* sc = scores + (size_t) row * (size_t) score_stride;
    const int nb = n_complete;
    const int per = (nb + kQsaRadixThreads - 1) / kQsaRadixThreads;  // <= kQsaRadixPer (the launcher gates it)
    const int b0 = t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[kQsaRadixPer];
#pragma unroll
    for (int j = 0; j < kQsaRadixPer; ++j)
        key[j] = (b0 + j < b1) ? qsa_radix_order_key(sc[b0 + j]) : 0u;

    uint32_t prefix = 0;
    int above = 0;  // blocks strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < kQsaRadixHistBins; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < kQsaRadixPer; ++j) {
            const int b = b0 + j;
            if (b >= b1) break;
            if ((key[j] & hi_mask) == (prefix & hi_mask))
                atomicAdd(&hist[warp][(key[j] >> shift) & 255], 1);
        }
        __syncthreads();
        if (t < kQsaRadixHistBins) {  // fold the warps' histograms into warp 0's
            int s = 0;
#pragma unroll
            for (int w2 = 0; w2 < kQsaRadixThreads / 32; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        if (warp == 0) radix_choose_topk_digit(hist[0], kQsaRadixTopBlocks, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = kQsaRadixTopBlocks - above;  // tied blocks that fit, lowest index first
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < kQsaRadixPer; ++j) {
        const int b = b0 + j;
        if (b >= b1) break;
        if (key[j] > thr) ++gt;
        else if (key[j] == thr) ++eq;
    }
    int tot;
    const int eq_before = radix_block_excl_scan(eq, s_warp, tot);
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + my_eq;
    int64_t wpos = radix_block_excl_scan(sel, s_warp, tot);
    int eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < kQsaRadixPer; ++j) {
        const int b = b0 + j;
        if (b >= b1) break;
        if (key[j] > thr) {
            out->block[wpos++] = (int32_t) b;
        } else if (key[j] == thr && eq_left > 0) {
            out->block[wpos++] = (int32_t) b;
            --eq_left;
        }
    }
    __syncthreads();
    if (t == 0) {
        out->n_block = kQsaRadixTopBlocks;
        if (has_tail) {
            out->tail_first = tail_first;
            out->tail_last = pos;
        }
    }
}

}  // namespace

bool qsa_radix_score(const float* q_heads, const void* pooled, int pooled_stride_bytes, float* score,
                      int score_stride, int rows, int64_t pos0, int n_blocks, QsaCacheFmt fmt, void* stream) {
    if (!qsa_radix_enabled()) return false;
    if (!qsa_radix_shape_ok(kQsaRadixDim, kQsaRadixHeads, kQsaRadixRatio, pooled_stride_bytes, fmt))
        return false;
    if (!q_heads || !pooled || !score) return false;
    if (rows < 1 || rows > 65535 || score_stride < 1 || n_blocks < 1 || n_blocks > score_stride ||
        pos0 < 0)
        return false;  // rows ride grid.y, whose bound is 65535
    const float scale = qsa_radix_scale();
    const dim3 grid((unsigned) ((n_blocks + kRadixScoreWarps - 1) / kRadixScoreWarps), (unsigned) rows);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (fmt) {
        case QsaCacheFmt::kF16:
            qsa_radix_score_kernel<kRadixFmtF16><<<grid, kRadixScoreWarps * 32, 0, s>>>(
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale);
            break;
        case QsaCacheFmt::kQ8_0:
            qsa_radix_score_kernel<kRadixFmtQ8><<<grid, kRadixScoreWarps * 32, 0, s>>>(
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale);
            break;
        case QsaCacheFmt::kQ4_0:
            qsa_radix_score_kernel<kRadixFmtQ4><<<grid, kRadixScoreWarps * 32, 0, s>>>(
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_radix_select_device(const float* d_score, int score_stride, int rows, int64_t pos0,
                              QsaSelection* d_out, void* stream) {
    if (!qsa_radix_enabled()) return false;
    if (!d_score || !d_out) return false;
    if (rows < 1 || score_stride < 1 || pos0 < 0) return false;
    // The widest row's complete count (clamped to the score row, as the existing rows selector
    // clamps it) must fit the register kernel's reach, or the per-thread key array would overrun.
    int64_t nc_max = (pos0 + rows) / kQsaRadixRatio;
    if (nc_max > score_stride) nc_max = score_stride;
    if (nc_max > kQsaRadixMaxBlocksReg) return false;
    qsa_radix_select_kernel<<<(unsigned) rows, kQsaRadixThreads, 0, (cudaStream_t) stream>>>(
        d_score, score_stride, (long long) pos0, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_radix_score_select(const float* q_heads, const void* pooled, int pooled_stride_bytes, float* score,
                             int score_stride, int rows, int64_t pos0, int n_blocks, QsaCacheFmt fmt,
                             QsaSelection* d_out, void* stream) {
    if (!qsa_radix_enabled()) return false;
    if (!qsa_radix_score(q_heads, pooled, pooled_stride_bytes, score, score_stride, rows, pos0, n_blocks,
                          fmt, stream))
        return false;
    return qsa_radix_select_device(score, score_stride, rows, pos0, d_out, stream);
}

}  // namespace hyper::qwen4
