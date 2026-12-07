// src/hyper/arch/qwen4/attention/qwen4_qsa.cu - the Qwen4 QSA indexer's pool, score and selection steps on the card.
//
// Every kernel calls the same inline arithmetic as the host test (qwen4_qsa.hpp), so a numeric match on the
// host is a numeric match here.  The host qsa_select stays the oracle; qsa_select_device reproduces it.
#include "qwen4_qsa.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdlib>

namespace strata::poly::qwen4 {
namespace {

// A block-wide sum over 128 threads (kQsaDim) through shared memory.
__device__ __forceinline__ float qsa_block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (threadIdx.x < step) sh[threadIdx.x] += sh[threadIdx.x + step];
        __syncthreads();
    }
    return sh[0];
}

// One CUDA block a pooled key.  Mean over the ratio raw rows, then the norm and the RoPE at 4*block.
__global__ void qsa_pool_kernel(const float* __restrict__ raw, int ratio, int rotary,
                                const float* __restrict__ gamma, float theta_scale, int64_t first_block,
                                int64_t n_blocks, float* __restrict__ pooled, float eps) {
    const int64_t b = first_block + blockIdx.x;
    if (b >= n_blocks) return;
    const int d = threadIdx.x;
    const float* row0 = raw + (size_t) b * (size_t) ratio * (size_t) kQsaDim;
    float mean = 0.f;
    for (int k = 0; k < ratio; ++k) mean += row0[(size_t) k * (size_t) kQsaDim + d];
    mean /= (float) ratio;

    __shared__ float sh[kQsaDim];
    const float ss = qsa_block_sum(mean * mean, sh);
    const float inv = qsa_rms_inv(ss, kQsaDim, eps);
    // Reuse sh for the normalized value so the rope can read the pair partner.
    __syncthreads();
    sh[d] = mean * inv * gamma[d];
    __syncthreads();

    // One thread runs the same qsa_rope_partial the host test checks, so the two agree bit for bit.
    if (d == 0) qsa_rope_partial(sh, rotary, b * (int64_t) ratio, theta_scale);
    __syncthreads();
    pooled[(size_t) b * (size_t) kQsaDim + d] = sh[d];
}

// One CUDA block a (query row, block) pair.  The four head dots are reduced one head at a time, ReLU is
// applied per head, then the sum is scaled.  Thread 0 writes the score.
__global__ void qsa_score_kernel(const float* __restrict__ q, const float* __restrict__ pooled,
                                 float* __restrict__ score, int score_stride, int rows, long long pos0,
                                 int n_blocks, float scale) {
    const int b = blockIdx.x;
    const int row = blockIdx.y;
    if (b >= n_blocks || row >= rows) return;
    float* out = score + (size_t) row * (size_t) score_stride;
    const long long pos = pos0 + row;
    const int n_complete = int((pos + 1) / kQsaRatio);
    if (b >= n_complete) {
        if (threadIdx.x == 0) out[b] = -INFINITY;
        return;
    }
    const int d = threadIdx.x;
    const float* k = pooled + (size_t) b * (size_t) kQsaDim;
    __shared__ float sh[kQsaDim];
    float acc = 0.f;
    for (int h = 0; h < kQsaHeads; ++h) {
        const float* qh = q + ((size_t) row * (size_t) kQsaHeads + (size_t) h) * (size_t) kQsaDim;
        const float dot = qsa_block_sum(qh[d] * k[d], sh);
        __syncthreads();
        if (threadIdx.x == 0 && dot > 0.f) acc += dot;
        __syncthreads();
    }
    if (threadIdx.x == 0) out[b] = acc * scale;
}

}  // namespace

void qsa_pool_gpu(const float* raw, int ratio, int rotary, const float* gamma, float theta_scale,
                  int64_t first_block, int n_blocks, float* pooled, float eps, void* stream) {
    if (n_blocks <= 0) return;
    qsa_pool_kernel<<<n_blocks, kQsaDim, 0, (cudaStream_t) stream>>>(raw, ratio, rotary, gamma, theta_scale,
                                                                    first_block, first_block + n_blocks,
                                                                    pooled, eps);
}

void qsa_score_gpu(const float* q_heads, const float* pooled, float* score, int score_stride, int rows,
                   int64_t pos0, int n_blocks, float scale, void* stream) {
    if (rows <= 0 || n_blocks <= 0) return;
    qsa_score_kernel<<<dim3(n_blocks, rows), kQsaDim, 0, (cudaStream_t) stream>>>(
        q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale);
}

// ------------------------------------------------------------------------------------------------- f16 cache
// The engine's indexer cache is f16 (kQsaCacheElemBytes = 2, 40 MiB a layer at 131072).  These kernels keep the
// same arithmetic and only change the storage, so the score and the selection match the host test's values.

namespace {

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }
__device__ __forceinline__ uint16_t f2h(float f) { return *reinterpret_cast<const uint16_t*>(&__float2half(f)); }

// `p` is a device position (at), non-null in a recorded launch: the row's place is read when the launch runs, so a
// replayed graph stores at the token it is replayed for, never at the one the recording was made at.
template <bool At>
__global__ void qsa_store_raw_kernel(const float* __restrict__ raw, uint16_t* __restrict__ cache, int64_t pos0,
                                     int rows, int dim, const long long* __restrict__ p) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) rows * (size_t) dim) return;
    const int64_t base = At ? p[0] : pos0;
    cache[(size_t) base * (size_t) dim + i] = f2h(raw[i]);
}

/// One block a (row, head): norm then rope, exactly as qsa_query_head() on the host.
template <bool At>
__global__ void qsa_query_kernel(const float* __restrict__ raw, const float* __restrict__ gamma, int64_t pos0,
                                 int rows, float theta_scale, float eps, float* __restrict__ out,
                                 const long long* __restrict__ p) {
    const int r = blockIdx.x, h = blockIdx.y;
    const int d = threadIdx.x;
    const float* in = raw + ((size_t) r * (size_t) kQsaHeads + (size_t) h) * (size_t) kQsaDim;
    float ss = in[d] * in[d];
    __shared__ float sh[kQsaDim];
    sh[d] = ss;
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (d < step) sh[d] += sh[d + step];
        __syncthreads();
    }
    const float inv = qsa_rms_inv(sh[0], kQsaDim, eps);
    __syncthreads();
    sh[d] = in[d] * inv * gamma[d];
    __syncthreads();
    if (d == 0) qsa_rope_partial(sh, kQsaRotary, (At ? (int64_t) p[0] : pos0) + r, theta_scale);
    __syncthreads();
    out[((size_t) r * (size_t) kQsaHeads + (size_t) h) * (size_t) kQsaDim + d] = sh[d];
}

/// One block a complete block: the mean of the ratio raw f16 rows, then norm and rope at 4*block.  In the recorded
/// arm (At) the block range is the one a call of `rows` tokens starting at p[0] completes, read when the launch
/// runs; the grid is `rows` blocks, so a block the call has not completed yet is skipped.
template <bool At>
__global__ void qsa_pool_f16_kernel(const uint16_t* __restrict__ cache, size_t pooled_off, int ratio, int rotary,
                                    const float* __restrict__ gamma, float theta_scale, int64_t first_block,
                                    int64_t n_blocks, float eps, const long long* __restrict__ p, int64_t rows) {
    const int64_t b = At ? (int64_t) p[0] / (int64_t) ratio + blockIdx.x : first_block + blockIdx.x;
    const int64_t last = At ? ((int64_t) p[0] + rows) / (int64_t) ratio : n_blocks;
    if (b >= last) return;
    const int d = threadIdx.x;
    float mean = 0.f;
    for (int k = 0; k < ratio; ++k)
        mean += h2f(cache[((size_t) b * (size_t) ratio + (size_t) k) * (size_t) kQsaDim + (size_t) d]);
    mean /= (float) ratio;
    __shared__ float sh[kQsaDim];
    sh[d] = mean * mean;
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (d < step) sh[d] += sh[d + step];
        __syncthreads();
    }
    const float inv = qsa_rms_inv(sh[0], kQsaDim, eps);
    __syncthreads();
    sh[d] = mean * inv * gamma[d];
    __syncthreads();
    if (d == 0) qsa_rope_partial(sh, rotary, b * (int64_t) ratio, theta_scale);
    __syncthreads();
    uint16_t* pooled = const_cast<uint16_t*>(cache) + pooled_off / sizeof(uint16_t);
    pooled[(size_t) b * (size_t) kQsaDim + (size_t) d] = f2h(sh[d]);
}

// One CTA a (row, chunk of that row's blocks).  The query row (kQsaHeads x kQsaDim) is loaded to shared
// once and the CTA walks its chunk of the complete blocks; the old kernel re-read that 8 KiB of query from
// global memory once per block, which at 131072 tokens is terabytes a layer.
//
// A decode window is 1..8 rows, so one CTA a row would leave most of the card idle above 2048 tokens and
// make each row wait on its own serial walk.  The host splits a row's blocks into as many chunks as the
// window's rows leave SMs, so the window is still one launch and its rows now fill the card together.  A
// block's score is a pure function of its pooled key and the row's query, so the chunking changes no value;
// the window test's bit-for-bit check against one launch a row gates that.
//
// Four warps take four heads each.  A warp reproduces the 128-thread shared tree's summation order exactly
// with shuffles: lane l holds x[l], x[l+32], x[l+64], x[l+96], so step 64 then 32 collapses to
// (x[l] + x[l+64]) + (x[l+32] + x[l+96]), and steps 16..1 are __shfl_down_sync.  Two syncs a block, not
// the 144 the per-head shared reduction needed.
template <bool At>
__global__ void qsa_score_f16_kernel(const float* __restrict__ q, const uint16_t* __restrict__ pooled,
                                     float* __restrict__ score, int score_stride, int rows, long long pos0,
                                     int n_blocks, float scale, int chunk, const long long* __restrict__ p) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int blk_lo = blockIdx.y * chunk;
    if (blk_lo >= n_blocks) return;
    int blk_hi = blk_lo + chunk;
    if (blk_hi > n_blocks) blk_hi = n_blocks;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float qsh[kQsaHeads * kQsaDim];
    __shared__ float ksh[kQsaDim];
    __shared__ float relv[kQsaHeads];
    const float* qr = q + (size_t) row * (size_t) kQsaHeads * (size_t) kQsaDim;
    for (int t = tid; t < kQsaHeads * kQsaDim; t += blockDim.x) qsh[t] = qr[t];
    __syncthreads();

    float* out = score + (size_t) row * (size_t) score_stride;
    const long long pos = (At ? p[0] : pos0) + row;
    const int n_complete = int((pos + 1) / kQsaRatio);
    const int nc = n_complete < n_blocks ? n_complete : n_blocks;
    // This CTA pads and scores only its own [blk_lo, blk_hi) slice, so the chunks never write the same element.
    const int pad_from = nc > blk_lo ? nc : blk_lo;
    for (int b = pad_from; b < blk_hi; ++b) out[b] = -INFINITY;
    for (int b = blk_lo; b < nc; ++b) {
        ksh[tid] = h2f(pooled[(size_t) b * (size_t) kQsaDim + (size_t) tid]);
        __syncthreads();
        for (int i = 0; i < kQsaHeads / 4; ++i) {
            const int h = warp * (kQsaHeads / 4) + i;
            const float* qh = qsh + (size_t) h * (size_t) kQsaDim;
            // __fmul_rn/__fadd_rn keep the rule's order: a fused multiply-add would round once where the
            // reference rounds twice, and the score would differ in the last bit.
            const float lo = __fadd_rn(__fmul_rn(qh[lane], ksh[lane]), __fmul_rn(qh[lane + 64], ksh[lane + 64]));
            const float hi =
                __fadd_rn(__fmul_rn(qh[lane + 32], ksh[lane + 32]), __fmul_rn(qh[lane + 96], ksh[lane + 96]));
            float s = __fadd_rn(lo, hi);
            for (int step = 16; step > 0; step >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, step));
            if (lane == 0) relv[h] = s > 0.f ? s : 0.f;
        }
        __syncthreads();
        if (tid == 0) {
            // Head order, as the rule sums them: relu(h0) + relu(h1) + ... so the value is the old one exactly.
            float acc = 0.f;
            for (int h = 0; h < kQsaHeads; ++h) acc += relv[h];
            out[b] = acc * scale;
        }
        __syncthreads();
    }
}

constexpr int kQsaScoreRowTile = 8;  ///< rows a key-stationary CTA loops inside its block chunk
constexpr int kQsaWarpBlockWarps = 4;  ///< rows a warp-a-block CTA holds: one warp a row, four rows a CTA

// One warp a block: the key is four half values a lane, held in registers, so there is no shared key tile and no
// __syncthreads at all inside the loop.  The keystat kernel below pays two barriers a block; at 15,000 blocks a row
// that was the indexer's cost (10.6 s of a 60k read, ~43 GFLOP/s of work).  The arithmetic is the rule's, bit for
// bit: the same (q0k0 + q2k2) + (q1k1 + q3k3), the same shuffle steps 16..1, the relu per head, the head sum in
// head order, then the scale.  Only which warp does which dot moved.
template <bool At>
__global__ void qsa_score_f16_warp_kernel(const float* __restrict__ q, const uint16_t* __restrict__ pooled,
                                          float* __restrict__ score, int score_stride, int rows, long long pos0,
                                          int n_blocks, float scale, int chunk, const long long* __restrict__ p) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * kQsaWarpBlockWarps + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int blk_lo = blockIdx.x * chunk;
    if (blk_lo >= n_blocks) return;
    int blk_hi = blk_lo + chunk;
    if (blk_hi > n_blocks) blk_hi = n_blocks;

    // This warp's row: four query heads, four values a lane, once.
    float q0[kQsaHeads], q1[kQsaHeads], q2[kQsaHeads], q3[kQsaHeads];
    const float* qr = q + (size_t) row * (size_t) kQsaHeads * (size_t) kQsaDim;
    for (int h = 0; h < kQsaHeads; ++h) {
        const float* qh = qr + (size_t) h * (size_t) kQsaDim;
        q0[h] = qh[lane];
        q1[h] = qh[lane + 32];
        q2[h] = qh[lane + 64];
        q3[h] = qh[lane + 96];
    }
    float* out = score + (size_t) row * (size_t) score_stride;
    const int nc = int(((At ? p[0] : pos0) + row + 1) / kQsaRatio);
    for (int b = blk_lo; b < blk_hi; ++b) {
        if (b >= nc) {   // a block this row has not completed: the sentinel the selector expects
            if (lane == 0) out[b] = -INFINITY;
            continue;
        }
        const uint16_t* kb = pooled + (size_t) b * (size_t) kQsaDim;
        const float k0 = h2f(kb[lane]), k1 = h2f(kb[lane + 32]), k2 = h2f(kb[lane + 64]), k3 = h2f(kb[lane + 96]);
        float acc = 0.f;
        for (int h = 0; h < kQsaHeads; ++h) {
            const float lo = __fadd_rn(__fmul_rn(q0[h], k0), __fmul_rn(q2[h], k2));
            const float hi = __fadd_rn(__fmul_rn(q1[h], k1), __fmul_rn(q3[h], k3));
            float s = __fadd_rn(lo, hi);
            for (int step = 16; step > 0; step >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, step));
            acc += s > 0.f ? s : 0.f;   // lane 0 holds the whole dot; the head sum is in head order
        }
        if (lane == 0) out[b] = acc * scale;
    }
}

// A decode window's rows, every warp of every CTA on a row's blocks.  A window is 1..8 rows, so the split-row
// kernel below (one CTA a row, one dot at a time through the 128-thread shared tree, ~31 barriers a block) left the
// card mostly idle and paid those barriers on every block; at a 17.5k context that was most of a QSA layer's cost.
// Here grid.y is the window's rows and grid.x splits each row's blocks: a CTA owns a row and a chunk of its blocks,
// each of the CTA's four warps owns a quarter of that chunk, and the row's four query heads sit in registers.  A
// block costs one 256-byte key load, four dots and four shuffle reductions, and no barrier at all in the loop.
//
// The value is the split-row kernel's, bit for bit: the same (q0k0 + q2k2) + (q1k1 + q3k3), the same shuffle
// steps 16..1, the ReLU a head, the head sum in head order and the scale.  A (row, block) dot is a pure function
// of the row's query and the block's pooled key, so which warp does which dot changes nothing.  Every block in
// [0, n_blocks) of every row is written exactly once, with the -INFINITY sentinel past the row's complete count.
template <bool At>
__global__ void qsa_score_f16_window_kernel(const float* __restrict__ q, const uint16_t* __restrict__ pooled,
                                            float* __restrict__ score, int score_stride, int rows, long long pos0,
                                            int n_blocks, float scale, int chunk, const long long* __restrict__ p) {
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int warps = (int) (blockDim.x >> 5);
    const int row = blockIdx.y;
    if (row >= rows) return;
    const int lo = blockIdx.x * chunk;
    if (lo >= n_blocks) return;
    int hi = lo + chunk;
    if (hi > n_blocks) hi = n_blocks;

    // This row's four query heads to shared once a CTA, then to registers once a warp: 2 KiB from global a CTA
    // instead of 2 KiB a warp, which at a context-sized grid is most of the query's traffic.
    const float* qr = q + (size_t) row * (size_t) kQsaHeads * (size_t) kQsaDim;
    __shared__ float qsh[kQsaHeads * kQsaDim];
    for (int t = (int) threadIdx.x; t < kQsaHeads * kQsaDim; t += (int) blockDim.x) qsh[t] = qr[t];
    __syncthreads();

    float q0[kQsaHeads], q1[kQsaHeads], q2[kQsaHeads], q3[kQsaHeads];
    for (int h = 0; h < kQsaHeads; ++h) {
        const float* qh = qsh + (size_t) h * (size_t) kQsaDim;
        q0[h] = qh[lane];
        q1[h] = qh[lane + 32];
        q2[h] = qh[lane + 64];
        q3[h] = qh[lane + 96];
    }

    // This warp's quarter of the CTA's chunk; the last warp's quarter can be empty.
    const int per = (hi - lo + warps - 1) / warps;
    const int wlo = lo + w * per;
    int whi = wlo + per;
    if (whi > hi) whi = hi;
    if (wlo >= whi) return;

    float* out = score + (size_t) row * (size_t) score_stride;
    const int nc = int(((At ? p[0] : pos0) + row + 1) / kQsaRatio);
    for (int b = wlo; b < whi; ++b) {
        if (b >= nc) {   // a block this row has not completed: the sentinel the selector expects
            if (lane == 0) out[b] = -INFINITY;
            continue;
        }
        const uint16_t* kb = pooled + (size_t) b * (size_t) kQsaDim;
        const float k0 = h2f(kb[lane]), k1 = h2f(kb[lane + 32]), k2 = h2f(kb[lane + 64]),
                    k3 = h2f(kb[lane + 96]);
        float acc = 0.f;
        for (int h = 0; h < kQsaHeads; ++h) {
            const float lo_v = __fadd_rn(__fmul_rn(q0[h], k0), __fmul_rn(q2[h], k2));
            const float hi_v = __fadd_rn(__fmul_rn(q1[h], k1), __fmul_rn(q3[h], k3));
            float s = __fadd_rn(lo_v, hi_v);
            for (int step = 16; step > 0; step >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, step));
            acc += s > 0.f ? s : 0.f;   // lane 0 holds the whole dot; the head sum is in head order
        }
        if (lane == 0) out[b] = acc * scale;
    }
}

// One CTA a (row tile, chunk of blocks), the key-stationary default for a prompt group (rows > 1).  The old
// kernel above gives every CTA one row, so the pooled key of a block is read again for every row of the group;
// at 1024 rows and 4096 blocks that is hundreds of MB a call.  Here a CTA owns a chunk of blocks and loops the
// tile's rows inside, so a block's pooled key is loaded to shared once and reused across the whole tile.  The
// row tile is small enough (8 rows, ~17 KiB of shared query) to keep more than one CTA resident an SM.
//
// The per-dot arithmetic is the old kernel's, unchanged: the query tile and the key are the same floats, and
// each (row, block, head) dot still reduces as (x[l]+x[l+64]) + (x[l+32]+x[l+96]) then steps 16..1, with the
// same __fmul_rn/__fadd_rn rule.  Only which CTA does which dot, and the loop nesting, moved.  The padding
// past a row's complete blocks is the same -INFINITY sentinel.  A chunk never reads past n_blocks.
template <bool At>
__global__ void qsa_score_f16_keystat_kernel(const float* __restrict__ q, const uint16_t* __restrict__ pooled,
                                             float* __restrict__ score, int score_stride, int rows, long long pos0,
                                             int n_blocks, float scale, int chunk, const long long* __restrict__ p) {
    const int blk_lo = blockIdx.x * chunk;
    if (blk_lo >= n_blocks) return;
    int blk_hi = blk_lo + chunk;
    if (blk_hi > n_blocks) blk_hi = n_blocks;
    const int row_lo = blockIdx.y * kQsaScoreRowTile;
    if (row_lo >= rows) return;
    int row_hi = row_lo + kQsaScoreRowTile;
    if (row_hi > rows) row_hi = rows;

    const int row_n = row_hi - row_lo;  // rows this tile really holds (a small decode window is not padded out)
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float qsh[kQsaScoreRowTile * kQsaHeads * kQsaDim];
    __shared__ float ksh[kQsaDim];
    __shared__ float relv[kQsaScoreRowTile][kQsaHeads];

    // The tile's queries in shared once; the zero fill keeps the out-of-range rows' dots defined.
    for (int t = tid; t < kQsaScoreRowTile * kQsaHeads * kQsaDim; t += blockDim.x) {
        const int rr = t / (kQsaHeads * kQsaDim);
        const int off = t - rr * (kQsaHeads * kQsaDim);
        const int row = row_lo + rr;
        qsh[t] = row < row_hi ? q[(size_t) row * (size_t) (kQsaHeads * kQsaDim) + (size_t) off] : 0.f;
    }
    __syncthreads();

    for (int b = blk_lo; b < blk_hi; ++b) {
        ksh[tid] = h2f(pooled[(size_t) b * (size_t) kQsaDim + (size_t) tid]);
        __syncthreads();
        for (int rr = 0; rr < row_n; ++rr) {
            const int h = warp;  // kQsaHeads / 4 == 1, one head a warp, exactly as the row kernel
            const float* qh = qsh + ((size_t) rr * (size_t) kQsaHeads + (size_t) h) * (size_t) kQsaDim;
            // __fmul_rn/__fadd_rn keep the rule's order: a fused multiply-add would round once where the
            // reference rounds twice, and the score would differ in the last bit.
            const float lo = __fadd_rn(__fmul_rn(qh[lane], ksh[lane]), __fmul_rn(qh[lane + 64], ksh[lane + 64]));
            const float hi =
                __fadd_rn(__fmul_rn(qh[lane + 32], ksh[lane + 32]), __fmul_rn(qh[lane + 96], ksh[lane + 96]));
            float s = __fadd_rn(lo, hi);
            for (int step = 16; step > 0; step >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, step));
            if (lane == 0) relv[rr][h] = s > 0.f ? s : 0.f;
        }
        __syncthreads();
        if (tid == 0) {
            for (int rr = 0; rr < row_n; ++rr) {
                const int row = row_lo + rr;
                float* out = score + (size_t) row * (size_t) score_stride;
                const long long pos = (At ? p[0] : pos0) + row;
                const int n_complete = int((pos + 1) / kQsaRatio);
                if (b >= n_complete) {
                    out[b] = -INFINITY;  // the same sentinel the row kernel writes
                    continue;
                }
                // Head order, as the rule sums them: relu(h0) + relu(h1) + ...
                float acc = 0.f;
                for (int h = 0; h < kQsaHeads; ++h) acc += relv[rr][h];
                out[b] = acc * scale;
            }
        }
        __syncthreads();
    }
}

}  // namespace

void qsa_store_raw_f16(const float* raw, uint16_t* cache, int64_t pos0, int rows, int dim, void* stream,
                       const long long* at) {
    if (rows <= 0) return;
    const int threads = 256;
    const int blocks = (int) (((size_t) rows * (size_t) dim + threads - 1) / threads);
    if (at)
        qsa_store_raw_kernel<true><<<blocks, threads, 0, (cudaStream_t) stream>>>(raw, cache, pos0, rows, dim, at);
    else
        qsa_store_raw_kernel<false><<<blocks, threads, 0, (cudaStream_t) stream>>>(raw, cache, pos0, rows, dim,
                                                                                  nullptr);
}

void qsa_query_f16(const float* raw, const float* gamma, int64_t pos0, int rows, float theta_scale, float eps,
                   float* out, void* stream, const long long* at) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) rows, (unsigned) kQsaHeads);
    if (at)
        qsa_query_kernel<true><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(raw, gamma, pos0, rows, theta_scale, eps,
                                                                           out, at);
    else
        qsa_query_kernel<false><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(raw, gamma, pos0, rows, theta_scale, eps,
                                                                            out, nullptr);
}

void qsa_pool_f16(const uint16_t* cache, size_t pooled_off, int ratio, int rotary, const float* gamma,
                  float theta_scale, int64_t first_block, int n_blocks, float eps, void* stream,
                  const long long* at, int rows) {
    if (!at && n_blocks <= 0) return;
    if (at) {
        // A recorded launch: the blocks this call completes are read from the position on the card.  One block a
        // row covers them, because n rows complete at most n blocks.  n_blocks can be 0 here (a call that completes
        // no block), so the early return above is the host's only: the launch is made and its grids find nothing.
        const int grid = rows > 0 ? rows : 1;
        qsa_pool_f16_kernel<true><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(cache, pooled_off, ratio, rotary,
                                                                             gamma, theta_scale, first_block,
                                                                             first_block + n_blocks, eps, at, rows);
        return;
    }
    qsa_pool_f16_kernel<false><<<n_blocks, kQsaDim, 0, (cudaStream_t) stream>>>(
        cache, pooled_off, ratio, rotary, gamma, theta_scale, first_block, first_block + n_blocks, eps, nullptr, 0);
}

namespace {

// The score grid's block chunks.  A chunk holds enough blocks to pay for its shared query load, and the
// chunk count is the number that fills the SMs the window's rows do not already take.  The probe is cached
// a device, as the selector's is; the engine calls scoring from one thread.
constexpr int kQsaScoreChunks = 32;     ///< a row is never split wider than this
constexpr int kQsaScoreChunkMin = 64;   ///< blocks a chunk; below this the extra query loads cost more
constexpr int kQsaWindowRows = 8;       ///< the widest decode window the one-row-a-CTA kernel takes

int g_score_dev = -1;
int g_score_sms = 0;

void qsa_score_probe(int dev) {
    if (dev == g_score_dev) return;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms < 1) sms = 1;
    g_score_sms = sms;
    g_score_dev = dev;
}

// The two arm flags, read once.  qsa_score_arm() is the single place that maps a flag and a row count to a
// kernel, so a test pins the arm the engine really runs.
int qsa_score_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_QWEN4_QSA_SPLIT");
        return v == nullptr ? -1 : std::atoi(v);
    }();
    return mode;
}

bool qsa_score_row_arm() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_QSA_ROWSCORE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

}  // namespace

int qsa_score_arm(int rows) {
    const int mode = qsa_score_mode();
    if (mode == 0) return kQsaScoreOneCta;
    if (mode == 1) return rows > 1 ? kQsaScoreKeystat : kQsaScoreSplitRow;
    if (mode > 1) return kQsaScoreSplitRow;
    if (rows > kQsaWindowRows) return kQsaScoreWarpRow;
    return qsa_score_row_arm() ? kQsaScoreWarpBlocks : kQsaScoreSplitRow;
}

void qsa_score_f16(const float* q_heads, const uint16_t* pooled, float* score, int score_stride, int rows,
                   int64_t pos0, int n_blocks, float scale, void* stream, const long long* at) {
    if (rows <= 0 || n_blocks <= 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    qsa_score_probe(dev);
    // Arms: see qsa_score_arm() and qwen4_qsa.hpp.  STRATA_QWEN4_QSA_SPLIT picks the row kernel
    // (0 one CTA a row, 1 key-stationary, unset the warp and window kernels); STRATA_QWEN4_QSA_ROWSCORE=0 keeps
    // a decode window on the old split-row grid, so the two run on one binary.
    const int arm = qsa_score_arm(rows);
    if (arm == kQsaScoreWarpBlocks) {
        // A decode window: one CTA a row, its four warps on a quarter of the row's blocks each, and the grid's
        // CTA count for the row chosen so the whole window still fills two CTAs an SM.
        int ctas = (2 * g_score_sms) / rows;
        if (ctas < 1) ctas = 1;
        if (ctas > n_blocks) ctas = n_blocks;
        int chunk = (n_blocks + ctas - 1) / ctas;
        if (chunk < 8) chunk = 8;
        const int grid_x = (n_blocks + chunk - 1) / chunk;
        const dim3 grid((unsigned) grid_x, (unsigned) rows);
        if (at)
            qsa_score_f16_window_kernel<true><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at);
        else
            qsa_score_f16_window_kernel<false><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr);
        return;
    }
    if (arm == kQsaScoreWarpRow) {
        int chunks = (2 * g_score_sms + rows - 1) / rows;
        if (chunks < 1) chunks = 1;
        if (chunks > kQsaScoreChunks) chunks = kQsaScoreChunks;
        if (chunks > n_blocks) chunks = n_blocks;
        int chunk = (n_blocks + chunks - 1) / chunks;
        if (chunk < kQsaScoreChunkMin) chunk = kQsaScoreChunkMin;
        const int grid_x = (n_blocks + chunk - 1) / chunk;
        const int warps = kQsaWarpBlockWarps;
        const dim3 grid((unsigned) grid_x, (unsigned) ((rows + warps - 1) / warps));
        if (at)
            qsa_score_f16_warp_kernel<true><<<grid, (unsigned) (warps * 32), 0, (cudaStream_t) stream>>>(
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at);
        else
            qsa_score_f16_warp_kernel<false><<<grid, (unsigned) (warps * 32), 0, (cudaStream_t) stream>>>(
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr);
        return;
    }
    if (arm == kQsaScoreKeystat) {
        // One launch for the whole group: grid.x splits the blocks, grid.y is the row tiles.  Two CTAs an SM
        // is the target before the chunk floor and the chunk cap correct it.
        const int tiles = (rows + kQsaScoreRowTile - 1) / kQsaScoreRowTile;
        int chunks = (2 * g_score_sms + tiles - 1) / tiles;
        if (chunks < 1) chunks = 1;
        if (chunks > kQsaScoreChunks) chunks = kQsaScoreChunks;
        if (chunks > n_blocks) chunks = n_blocks;
        int chunk = (n_blocks + chunks - 1) / chunks;
        if (chunk < kQsaScoreChunkMin) chunk = kQsaScoreChunkMin;
        const int grid_x = (n_blocks + chunk - 1) / chunk;
        const dim3 grid((unsigned) grid_x, (unsigned) tiles);
        if (at)
            qsa_score_f16_keystat_kernel<true><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at);
        else
            qsa_score_f16_keystat_kernel<false><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr);
        return;
    }
    // The row kernel, shared tree: one launch for the whole window, grid.y splits each row's blocks, grid.x is
    // the window's rows.  One CTA a row (STRATA_QWEN4_QSA_SPLIT=0) keeps the whole row in its single CTA.
    const bool split = (arm == kQsaScoreSplitRow);
    int chunks = split ? g_score_sms / rows : 1;
    if (chunks < 1) chunks = 1;
    if (chunks > kQsaScoreChunks) chunks = kQsaScoreChunks;
    if (chunks > n_blocks) chunks = n_blocks;
    int chunk = (n_blocks + chunks - 1) / chunks;
    if (chunk < kQsaScoreChunkMin) chunk = kQsaScoreChunkMin;
    const int grid_y = (n_blocks + chunk - 1) / chunk;
    const dim3 grid((unsigned) rows, (unsigned) grid_y);
    if (at)
        qsa_score_f16_kernel<true><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(
            q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at);
    else
        qsa_score_f16_kernel<false><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(
            q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr);
}

// ------------------------------------------------------------------------ packed indexer cache (q4_0, q8_0)
// The key is `qsa_key_bytes()`: the quant plane, then the dim/32 half scales.  q4_0 stores two codes a byte
// (element j and j + 16 in byte j, as the KV cache does) and element 127 sits in the high nibble of byte 15
// of the last block.  These kernels keep the f16 ones' arithmetic; only the load and the store change.
namespace {

template <int Fmt>
__device__ __forceinline__ float qsa_packed_elem(const uint8_t* key, int d) {
    if (Fmt == 1) {   // q8_0: dim int8 codes, then dim/32 half scales
        const __half* sc = reinterpret_cast<const __half*>(key + kQsaDim);
        return (float) (int8_t) key[d] * __half2float(sc[d >> 5]);
    }
    // q4_0: dim/2 bytes, low nibble is element j, high nibble element j + 16, then dim/32 half scales.
    const __half* sc = reinterpret_cast<const __half*>(key + kQsaDim / 2);
    const int b = d >> 5, j = d & 31;
    const uint8_t byte = key[b * 16 + (j & 15)];
    const int q = (j < 16) ? (byte & 0x0F) : (byte >> 4);
    return (float) (q - 8) * __half2float(sc[b]);
}

constexpr int kQsaPackedQ8 = 1;
constexpr int kQsaPackedQ4 = 2;

template <int Fmt>
__device__ __forceinline__ int qsa_packed_key_bytes() {
    return (Fmt == kQsaPackedQ8 ? kQsaDim : kQsaDim / 2) + (kQsaDim / 32) * 2;
}

/// One block a 32-value quant block: the signed extreme (q4_0) or the largest |v| (q8_0), the scale, then the
/// codes.  `p` is a device position as in the f16 store.
template <bool At, int Fmt>
__global__ void qsa_store_raw_packed_kernel(const float* __restrict__ raw, uint8_t* __restrict__ cache,
                                            int64_t pos0, int rows, int dim, const long long* __restrict__ p) {
    const int nb = dim >> 5;
    const int gb = blockIdx.x;
    const int r = gb / nb, b = gb - r * nb;
    const int lane = threadIdx.x;
    const int64_t base = At ? p[0] : pos0;
    uint8_t* key = cache + (size_t) (base + r) * (size_t) qsa_packed_key_bytes<Fmt>();
    const float* src = raw + (size_t) r * (size_t) dim + (size_t) b * 32;
    const float v = src[lane];
    float amax = fabsf(v), mx = v;
    for (int off = 16; off > 0; off >>= 1) {
        const float oa = __shfl_down_sync(0xffffffffu, amax, off);
        const float om = __shfl_down_sync(0xffffffffu, mx, off);
        if (oa > amax) { amax = oa; mx = om; }
    }
    amax = __shfl_sync(0xffffffffu, amax, 0);
    mx = __shfl_sync(0xffffffffu, mx, 0);
    const float d = Fmt == kQsaPackedQ8 ? amax / 127.f : mx / -8.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    __half* sc = reinterpret_cast<__half*>(key + (Fmt == kQsaPackedQ8 ? kQsaDim : kQsaDim / 2));
    if (lane == 0) sc[b] = __float2half(d);
    if (Fmt == kQsaPackedQ8) {
        reinterpret_cast<int8_t*>(key)[b * 32 + lane] = (int8_t) __float2int_rn(v * id);
    } else if (lane < 16) {
        const uint8_t xi0 = (uint8_t) min(15, (int) (int8_t) (src[lane] * id + 8.5f));
        const uint8_t xi1 = (uint8_t) min(15, (int) (int8_t) (src[lane + 16] * id + 8.5f));
        key[b * 16 + lane] = (uint8_t) (xi0 | (xi1 << 4));
    }
}

/// One CTA a complete block: dequantise the ratio raw keys, mean, norm, rope, then requantise the pooled key.
template <bool At, int Fmt>
__global__ void qsa_pool_packed_kernel(const uint8_t* __restrict__ cache, size_t pooled_off, int ratio, int rotary,
                                       const float* __restrict__ gamma, float theta_scale, int64_t first_block,
                                       int64_t n_blocks, float eps, const long long* __restrict__ p,
                                       int64_t rows, int dim) {
    const int64_t b = At ? (int64_t) p[0] / (int64_t) ratio + blockIdx.x : first_block + blockIdx.x;
    // `n_blocks` is a count: the block this launch can reach is first_block + n_blocks - 1.  Comparing b
    // against the count alone skipped every packed pool after the first chunk (first_block > 0), which is
    // why q4_0 and q8_0 both degraded while f16 worked.
    const int64_t last = At ? ((int64_t) p[0] + rows) / (int64_t) ratio : first_block + n_blocks;
    if (b >= last) return;
    const int d = (int) threadIdx.x;
    const size_t kb = (size_t) qsa_packed_key_bytes<Fmt>();
    float mean = 0.f;
    for (int k = 0; k < ratio; ++k)
        mean += qsa_packed_elem<Fmt>(cache + (size_t) (b * (int64_t) ratio + k) * kb, d);
    mean /= (float) ratio;
    __shared__ float sh[kQsaDim];
    sh[d] = mean * mean;
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (d < step) sh[d] += sh[d + step];
        __syncthreads();
    }
    const float inv = qsa_rms_inv(sh[0], kQsaDim, eps);
    __syncthreads();
    sh[d] = mean * inv * gamma[d];
    __syncthreads();
    if (d == 0) qsa_rope_partial(sh, rotary, b * (int64_t) ratio, theta_scale);
    __syncthreads();

    const int warp = d >> 5, lane = d & 31;
    uint8_t* key = const_cast<uint8_t*>(cache) + pooled_off + (size_t) b * kb;
    const float v = sh[d];
    float amax = fabsf(v), mx = v;
    for (int off = 16; off > 0; off >>= 1) {
        const float oa = __shfl_down_sync(0xffffffffu, amax, off);
        const float om = __shfl_down_sync(0xffffffffu, mx, off);
        if (oa > amax) { amax = oa; mx = om; }
    }
    amax = __shfl_sync(0xffffffffu, amax, 0);
    mx = __shfl_sync(0xffffffffu, mx, 0);
    const float dd = Fmt == kQsaPackedQ8 ? amax / 127.f : mx / -8.f;
    const float id = dd != 0.f ? 1.f / dd : 0.f;
    __half* sc = reinterpret_cast<__half*>(key + (Fmt == kQsaPackedQ8 ? kQsaDim : kQsaDim / 2));
    if (lane == 0) sc[warp] = __float2half(dd);
    if (Fmt == kQsaPackedQ8) {
        reinterpret_cast<int8_t*>(key)[warp * 32 + lane] = (int8_t) __float2int_rn(v * id);
    } else if (lane < 16) {
        const uint8_t xi0 = (uint8_t) min(15, (int) (int8_t) (sh[warp * 32 + lane] * id + 8.5f));
        const uint8_t xi1 = (uint8_t) min(15, (int) (int8_t) (sh[warp * 32 + lane + 16] * id + 8.5f));
        key[warp * 16 + lane] = (uint8_t) (xi0 | (xi1 << 4));
    }
}

// A decode window's kernel, the f16 window kernel with a packed key load.
template <bool At, int Fmt>
__global__ void qsa_score_packed_window_kernel(const float* __restrict__ q, const uint8_t* __restrict__ pooled,
                                               float* __restrict__ score, int score_stride, int rows,
                                               long long pos0, int n_blocks, float scale, int chunk,
                                               const long long* __restrict__ p) {
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int warps = (int) (blockDim.x >> 5);
    const int row = blockIdx.y;
    if (row >= rows) return;
    const int lo = blockIdx.x * chunk;
    if (lo >= n_blocks) return;
    int hi = lo + chunk;
    if (hi > n_blocks) hi = n_blocks;
    const float* qr = q + (size_t) row * (size_t) kQsaHeads * (size_t) kQsaDim;
    __shared__ float qsh[kQsaHeads * kQsaDim];
    for (int t = (int) threadIdx.x; t < kQsaHeads * kQsaDim; t += (int) blockDim.x) qsh[t] = qr[t];
    __syncthreads();
    float q0[kQsaHeads], q1[kQsaHeads], q2[kQsaHeads], q3[kQsaHeads];
    for (int h = 0; h < kQsaHeads; ++h) {
        const float* qh = qsh + (size_t) h * (size_t) kQsaDim;
        q0[h] = qh[lane];
        q1[h] = qh[lane + 32];
        q2[h] = qh[lane + 64];
        q3[h] = qh[lane + 96];
    }
    const int per = (hi - lo + warps - 1) / warps;
    const int wlo = lo + w * per;
    int whi = wlo + per;
    if (whi > hi) whi = hi;
    if (wlo >= whi) return;
    float* out = score + (size_t) row * (size_t) score_stride;
    const int nc = int(((At ? p[0] : pos0) + row + 1) / kQsaRatio);
    const size_t kb = (size_t) qsa_packed_key_bytes<Fmt>();
    for (int b = wlo; b < whi; ++b) {
        if (b >= nc) {
            if (lane == 0) out[b] = -INFINITY;
            continue;
        }
        const uint8_t* key = pooled + (size_t) b * kb;
        const float k0 = qsa_packed_elem<Fmt>(key, lane);
        const float k1 = qsa_packed_elem<Fmt>(key, lane + 32);
        const float k2 = qsa_packed_elem<Fmt>(key, lane + 64);
        const float k3 = qsa_packed_elem<Fmt>(key, lane + 96);
        float acc = 0.f;
        for (int h = 0; h < kQsaHeads; ++h) {
            const float lo_v = __fadd_rn(__fmul_rn(q0[h], k0), __fmul_rn(q2[h], k2));
            const float hi_v = __fadd_rn(__fmul_rn(q1[h], k1), __fmul_rn(q3[h], k3));
            float s = __fadd_rn(lo_v, hi_v);
            for (int step = 16; step > 0; step >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, step));
            acc += s > 0.f ? s : 0.f;
        }
        if (lane == 0) out[b] = acc * scale;
    }
}

// A prompt's kernel, the f16 warp kernel with a packed key load.
template <bool At, int Fmt>
__global__ void qsa_score_packed_warp_kernel(const float* __restrict__ q, const uint8_t* __restrict__ pooled,
                                             float* __restrict__ score, int score_stride, int rows, long long pos0,
                                             int n_blocks, float scale, int chunk, const long long* __restrict__ p) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * kQsaWarpBlockWarps + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int blk_lo = blockIdx.x * chunk;
    if (blk_lo >= n_blocks) return;
    int blk_hi = blk_lo + chunk;
    if (blk_hi > n_blocks) blk_hi = n_blocks;
    float q0[kQsaHeads], q1[kQsaHeads], q2[kQsaHeads], q3[kQsaHeads];
    const float* qr = q + (size_t) row * (size_t) kQsaHeads * (size_t) kQsaDim;
    for (int h = 0; h < kQsaHeads; ++h) {
        const float* qh = qr + (size_t) h * (size_t) kQsaDim;
        q0[h] = qh[lane];
        q1[h] = qh[lane + 32];
        q2[h] = qh[lane + 64];
        q3[h] = qh[lane + 96];
    }
    float* out = score + (size_t) row * (size_t) score_stride;
    const int nc = int(((At ? p[0] : pos0) + row + 1) / kQsaRatio);
    const size_t kb = (size_t) qsa_packed_key_bytes<Fmt>();
    for (int b = blk_lo; b < blk_hi; ++b) {
        if (b >= nc) {
            if (lane == 0) out[b] = -INFINITY;
            continue;
        }
        const uint8_t* key = pooled + (size_t) b * kb;
        const float k0 = qsa_packed_elem<Fmt>(key, lane);
        const float k1 = qsa_packed_elem<Fmt>(key, lane + 32);
        const float k2 = qsa_packed_elem<Fmt>(key, lane + 64);
        const float k3 = qsa_packed_elem<Fmt>(key, lane + 96);
        float acc = 0.f;
        for (int h = 0; h < kQsaHeads; ++h) {
            const float lo = __fadd_rn(__fmul_rn(q0[h], k0), __fmul_rn(q2[h], k2));
            const float hi = __fadd_rn(__fmul_rn(q1[h], k1), __fmul_rn(q3[h], k3));
            float s = __fadd_rn(lo, hi);
            for (int step = 16; step > 0; step >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, step));
            acc += s > 0.f ? s : 0.f;
        }
        if (lane == 0) out[b] = acc * scale;
    }
}

}  // namespace

void qsa_store_raw_fmt(const float* raw, void* cache, int64_t pos0, int rows, int dim, QsaCacheFmt fmt,
                       void* stream, const long long* at) {
    if (fmt == QsaCacheFmt::kF16) {
        qsa_store_raw_f16(raw, (uint16_t*) cache, pos0, rows, dim, stream, at);
        return;
    }
    if (rows <= 0 || dim % 32 != 0) return;
    const int nb = dim >> 5;
    const dim3 grid((unsigned) (rows * nb));
    const cudaStream_t s = (cudaStream_t) stream;
    if (fmt == QsaCacheFmt::kQ8_0) {
        if (at) qsa_store_raw_packed_kernel<true, kQsaPackedQ8><<<grid, 32, 0, s>>>(raw, (uint8_t*) cache, pos0, rows, dim, at);
        else qsa_store_raw_packed_kernel<false, kQsaPackedQ8><<<grid, 32, 0, s>>>(raw, (uint8_t*) cache, pos0, rows, dim, nullptr);
    } else {
        if (at) qsa_store_raw_packed_kernel<true, kQsaPackedQ4><<<grid, 32, 0, s>>>(raw, (uint8_t*) cache, pos0, rows, dim, at);
        else qsa_store_raw_packed_kernel<false, kQsaPackedQ4><<<grid, 32, 0, s>>>(raw, (uint8_t*) cache, pos0, rows, dim, nullptr);
    }
}

void qsa_pool_fmt(const void* cache, size_t pooled_off, int ratio, int rotary, const float* gamma,
                  float theta_scale, int64_t first_block, int n_blocks, float eps, void* stream,
                  const long long* at, int rows, QsaCacheFmt fmt) {
    if (fmt == QsaCacheFmt::kF16) {
        qsa_pool_f16((const uint16_t*) cache, pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks,
                     eps, stream, at, rows);
        return;
    }
    if (!at && n_blocks <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    // A recorded launch replays at a later position, so its grid is the most blocks a call of `rows`
    // tokens can complete - the f16 launch's rule - not the capture position's count.
    const int grid = at ? (rows > 0 ? rows : 1) : n_blocks;
    if (fmt == QsaCacheFmt::kQ8_0) {
        if (at) qsa_pool_packed_kernel<true, kQsaPackedQ8><<<grid, kQsaDim, 0, s>>>(reinterpret_cast<const uint8_t*>(cache), pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks, eps, at, rows, kQsaDim);
        else qsa_pool_packed_kernel<false, kQsaPackedQ8><<<grid, kQsaDim, 0, s>>>(reinterpret_cast<const uint8_t*>(cache), pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks, eps, nullptr, rows, kQsaDim);
    } else {
        if (at) qsa_pool_packed_kernel<true, kQsaPackedQ4><<<grid, kQsaDim, 0, s>>>(reinterpret_cast<const uint8_t*>(cache), pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks, eps, at, rows, kQsaDim);
        else qsa_pool_packed_kernel<false, kQsaPackedQ4><<<grid, kQsaDim, 0, s>>>(reinterpret_cast<const uint8_t*>(cache), pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks, eps, nullptr, rows, kQsaDim);
    }
}

void qsa_score_fmt(const float* q_heads, const void* pooled, float* score, int score_stride, int rows,
                   int64_t pos0, int n_blocks, float scale, void* stream, const long long* at, QsaCacheFmt fmt) {
    if (fmt == QsaCacheFmt::kF16) {
        qsa_score_f16(q_heads, (const uint16_t*) pooled, score, score_stride, rows, pos0, n_blocks, scale, stream, at);
        return;
    }
    if (rows <= 0 || n_blocks <= 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    qsa_score_probe(dev);
    const cudaStream_t s = (cudaStream_t) stream;
    // A decode window uses the window kernel; a prompt uses the warp kernel.  Both carry every packed format;
    // the f16-only A/B arms (split row, one CTA, key stationary) stay f16, and a packed run is one of these two.
    if (rows <= kQsaWindowRows) {
        int ctas = (2 * g_score_sms) / rows;
        if (ctas < 1) ctas = 1;
        if (ctas > n_blocks) ctas = n_blocks;
        int chunk = (n_blocks + ctas - 1) / ctas;
        if (chunk < 8) chunk = 8;
        const int grid_x = (n_blocks + chunk - 1) / chunk;
        const dim3 grid((unsigned) grid_x, (unsigned) rows);
        if (fmt == QsaCacheFmt::kQ8_0) {
            if (at) qsa_score_packed_window_kernel<true, kQsaPackedQ8><<<grid, kQsaDim, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at);
            else qsa_score_packed_window_kernel<false, kQsaPackedQ8><<<grid, kQsaDim, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr);
        } else {
            if (at) qsa_score_packed_window_kernel<true, kQsaPackedQ4><<<grid, kQsaDim, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at);
            else qsa_score_packed_window_kernel<false, kQsaPackedQ4><<<grid, kQsaDim, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr);
        }
        return;
    }
    int chunks = (2 * g_score_sms + rows - 1) / rows;
    if (chunks < 1) chunks = 1;
    if (chunks > kQsaScoreChunks) chunks = kQsaScoreChunks;
    if (chunks > n_blocks) chunks = n_blocks;
    int chunk = (n_blocks + chunks - 1) / chunks;
    if (chunk < kQsaScoreChunkMin) chunk = kQsaScoreChunkMin;
    const int grid_x = (n_blocks + chunk - 1) / chunk;
    const int warps = kQsaWarpBlockWarps;
    const dim3 grid((unsigned) grid_x, (unsigned) ((rows + warps - 1) / warps));
    if (fmt == QsaCacheFmt::kQ8_0) {
        if (at) qsa_score_packed_warp_kernel<true, kQsaPackedQ8><<<grid, (unsigned) (warps * 32), 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at);
        else qsa_score_packed_warp_kernel<false, kQsaPackedQ8><<<grid, (unsigned) (warps * 32), 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr);
    } else {
        if (at) qsa_score_packed_warp_kernel<true, kQsaPackedQ4><<<grid, (unsigned) (warps * 32), 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at);
        else qsa_score_packed_warp_kernel<false, kQsaPackedQ4><<<grid, (unsigned) (warps * 32), 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr);
    }
}

// ------------------------------------------------------------------------------------------------- selection
// The host top-k, reproduced exactly by a multi-block MSD radix select.  Each block gets a packed order key:
// the order-preserving map of its score, complemented so a larger score sorts first, in the high word; the
// block id in the low word.  Keys are unique (the id breaks every tie), so an 8-pass MSD radix select finds
// the k-th smallest key and every key <= it is the chosen set.  The bitmap is then compacted in block order,
// which is the host's ascending order with the lower id winning a tie.
//
// The cooperative kernel splits one pass over the keys across every CTA: each CTA builds a private 256-bin
// histogram in shared memory and flushes it to its own slice of the scratch, CTA 0 reduces the slices, and a
// grid-wide barrier carries the chosen digit to the next pass.  A field below kQsaSelCoopMin, or a card
// without cooperative launch, uses the single-CTA kernel below.  Both produce the same keys and threshold.
constexpr int kQsaSelThreads = 256;
constexpr int kQsaSelCtas = 32;    ///< the largest grid; a wider grid only adds barrier and reduce cost
constexpr int kQsaSelBins = 256;
// A cooperative launch costs about 25 us on Windows, so a field that small is faster on one CTA.
constexpr int kQsaSelCoopMin = 8192;

__device__ __forceinline__ uint64_t qsa_order_key(float s, uint32_t block) {
    // A NaN ranks LAST, as the host oracle's `a.score > b.score` and the other device path's order_key do:
    // every comparison against it is false, so it never wins a slot while a finite block remains.  Its key
    // is the largest possible one, past +inf's (0x007FFFFF), and the id still breaks ties.
    if (!(s == s)) return (0xFFFFFFFFull << 32) | (uint64_t) block;
    uint32_t u = __float_as_uint(s);
    // Monotone float -> uint: negatives flip all bits, others set the sign bit.  Larger u means larger s.
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    const uint32_t desc = ~u;  // descending score: the best key is the smallest
    return ((uint64_t) desc << 32) | (uint64_t) block;
}

// The cross-CTA scratch: one 256-bin histogram a CTA, the per-CTA compaction counts and offsets, the
// radix state (the exact prefix and the remaining rank), and the grid barrier's counter and generation.
// One block sizes it, one kernel reuses it.
struct QsaSelScratch {
    uint32_t hist[kQsaSelCtas * kQsaSelBins];
    int cnt[kQsaSelCtas];
    int off[kQsaSelCtas];
    uint64_t prefix;
    int rank;
    int last_cnt;
    int barrier_count;
    int barrier_gen;
};

// A generation barrier over a cooperatively launched grid: every block is co-resident, so the spin cannot
// deadlock.  A block records the generation, arrives, and either releases the grid (the last arriver) or
// waits for the generation to move on.  The generation is monotone, so successive launches need no reset.
__device__ __forceinline__ void qsa_grid_sync(QsaSelScratch* sc, int nctas) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile int* gen = &sc->barrier_gen;
        const int seen = *gen;
        __threadfence();
        const int arrived = atomicAdd(&sc->barrier_count, 1);
        if (arrived == nctas - 1) {
            sc->barrier_count = 0;
            __threadfence();
            atomicAdd(&sc->barrier_gen, 1);
        } else {
            while (*gen == seen) __nanosleep(20);
        }
        __threadfence();
    }
    __syncthreads();
}

// The leading history: 8 passes of one byte each from the most significant byte of the 64-bit key.
__device__ __forceinline__ int qsa_sel_shift(int pass) { return 56 - 8 * pass; }

// The shared state one CTA needs for one selection.  It is a parameter, not a local __shared__ array, so the
// one-row kernel and the row-batched kernel run the very same body.
struct QsaSelShared {
    uint32_t hist[256];
    int digit, before, dcount;
    int cnts[kQsaSelThreads];
    int offs[kQsaSelThreads];
};

// One selection by one CTA, exactly as the old single-CTA kernel computed it.  keys and bmp must hold a
// block count each; both are fully rewritten, so neither needs clearing between rows.
__device__ void qsa_select_one(const float* __restrict__ score, int n_complete, int n_top, int ratio, long long pos,
                               uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                               QsaSelection* __restrict__ out, QsaSelShared& sh) {
    const int t = threadIdx.x;
    const int n = n_complete;
    uint32_t* hist = sh.hist;
    int& digit = sh.digit;
    int& before = sh.before;
    int& dcount = sh.dcount;
    int* cnts = sh.cnts;
    int* offs = sh.offs;

    for (int b = t; b < n; b += blockDim.x) keys[b] = qsa_order_key(score[b], (uint32_t) b);
    __syncthreads();
    if (t == 0) {
        out->n_block = 0;
        out->tail_first = 0;
        out->tail_last = -1;
    }

    const int k = n_top < n ? n_top : n;
    if (k > 0) {
        uint64_t prefix = 0;
        int rank = k;
        int early_shift = 0;
        bool early = false;
        for (int pass = 0; pass < 8; ++pass) {
            const int shift = qsa_sel_shift(pass);
            const uint64_t pmask = (pass == 0) ? 0ULL : (~0ULL << (shift + 8));
            const uint64_t pval = prefix & pmask;
            for (int i = t; i < 256; i += blockDim.x) hist[i] = 0u;
            __syncthreads();
            for (int b = t; b < n; b += blockDim.x) {
                const uint64_t key = keys[b];
                if ((key & pmask) == pval) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (t == 0) {
                int acc = 0, d = 0, dc = 0;
                for (d = 0; d < 256; ++d) {
                    const int c = (int) hist[d];
                    if (acc + c >= rank) {
                        dc = c;
                        break;
                    }
                    acc += c;
                }
                digit = d;
                before = acc;
                dcount = dc;
            }
            __syncthreads();
            prefix |= ((uint64_t) (uint32_t) digit) << shift;
            rank -= before;
            __syncthreads();
            // One candidate left: the undecided low bits are all this key's, so set them and stop.
            if (pass < 7 && dcount == 1) {
                early = true;
                early_shift = shift;
                break;
            }
        }
        if (early) prefix |= (1ULL << early_shift) - 1ULL;

        const int words = (n + 31) / 32;
        for (int i = t; i < words; i += blockDim.x) bmp[i] = 0u;
        __syncthreads();
        for (int b = t; b < n; b += blockDim.x) {
            if (keys[b] <= prefix) atomicOr(&bmp[b >> 5], 1u << (b & 31));
        }
        __syncthreads();

        const int seg = (n + blockDim.x - 1) / blockDim.x;
        const int lo = t * seg;
        int hi = lo + seg;
        if (hi > n) hi = n;
        int cnt = 0;
        for (int b = lo; b < hi; ++b)
            if (bmp[b >> 5] & (1u << (b & 31))) ++cnt;
        cnts[t] = cnt;
        __syncthreads();
        if (t == 0) {
            int a = 0;
            for (int i = 0; i < blockDim.x; ++i) {
                offs[i] = a;
                a += cnts[i];
            }
        }
        __syncthreads();
        int o = offs[t];
        for (int b = lo; b < hi; ++b)
            if (bmp[b >> 5] & (1u << (b & 31))) out->block[o++] = (int32_t) b;
        if (t == 0) out->n_block = k;
    }

    if (t == 0) {
        const long long first = (long long) ((pos + 1) / ratio) * (long long) ratio;
        if (first <= pos) {
            out->tail_first = first;
            out->tail_last = pos;
        }
    }
}

// The single-CTA path: the old kernel, used for a small field and as the fallback when cooperative launch
// is unavailable.  At: `pos` is read from the card when the launch runs (a recorded launch).
template <bool At>
__global__ void qsa_select_1cta_kernel(const float* __restrict__ score, int n_complete, int n_top, int ratio,
                                       long long pos, uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                                       QsaSelection* __restrict__ out, const long long* __restrict__ p) {
    __shared__ QsaSelShared sh;
    qsa_select_one(score, n_complete, n_top, ratio, At ? (long long) p[0] : pos, keys, bmp, out, sh);
}

// The row-batched path: one CTA owns one row at a time, so a prompt call is one launch for all its rows
// instead of one launch a row.  The body, the block reduction and the ordering are the one-CTA body above,
// so a row's selection is identical to a qsa_select_1cta_kernel launch for that row.  Row `r` starts at
// pos0 + r and its scores are `score + r * score_stride`; block counts are clamped to score_stride, which is
// the score array's own row length.
//
// This is the reference engines' per-window selection idea, reimplemented here: a decode window selects for
// every row in one launch.  The tie-break is the host oracle's and never moves: an equal score keeps the
// lower block id, because qsa_order_key puts the complemented score in the high word and the block id in
// the low word, so among equal scores the smallest key (and the chosen set) is the lowest id, and the
// compaction walks the bitmap in ascending block order.
template <bool At>
__global__ void qsa_select_rows_kernel(const float* __restrict__ score, int score_stride, int rows, long long pos0,
                                       int n_top, int ratio, int max_blocks, uint64_t* __restrict__ keys,
                                       uint32_t* __restrict__ bmp, QsaSelection* __restrict__ out,
                                       const long long* __restrict__ p) {
    __shared__ QsaSelShared sh;
    const int words = (max_blocks + 31) / 32;
    uint64_t* my_keys = keys + (size_t) blockIdx.x * (size_t) max_blocks;
    uint32_t* my_bmp = bmp + (size_t) blockIdx.x * (size_t) words;
    for (int row = (int) blockIdx.x; row < rows; row += (int) gridDim.x) {
        const long long pos = (At ? p[0] : pos0) + row;
        long long nc = (pos + 1) / ratio;
        if (nc > score_stride) nc = score_stride;
        if (nc < 0) nc = 0;
        qsa_select_one(score + (size_t) row * (size_t) score_stride, (int) nc, n_top, ratio, pos, my_keys, my_bmp,
                       out + row, sh);
    }
}

// The same body, writing the mask kernel's own layout instead of a QsaSelection: row r's ids go straight to
// d_sel + r * sel_stride, ascending and padded with -1 from n_block to sel_stride, and the trailing block's two
// bounds go to d_tail[2r], d_tail[2r+1].  A decode step used to follow this launch with a memset and three 2-D
// device copies; the selector now writes the bytes the mask reads, in the launch that chose them.  The selection
// itself is qsa_select_one's, so the ids, their order and the tie-break are the row kernel's exactly.
template <bool At>
__global__ void qsa_select_rows_packed_kernel(const float* __restrict__ score, int score_stride, int rows,
                                              long long pos0, int n_top, int ratio, int max_blocks,
                                              uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                                              int32_t* __restrict__ d_sel, int sel_stride,
                                              int32_t* __restrict__ d_tail, const long long* __restrict__ p) {
    __shared__ QsaSelShared sh;
    // Plain storage: QsaSelection's member initialisers would make this a constructed __shared__ object.
    __shared__ __align__(8) unsigned char sel_buf[sizeof(QsaSelection)];
    QsaSelection& one = *reinterpret_cast<QsaSelection*>(sel_buf);
    const int words = (max_blocks + 31) / 32;
    uint64_t* my_keys = keys + (size_t) blockIdx.x * (size_t) max_blocks;
    uint32_t* my_bmp = bmp + (size_t) blockIdx.x * (size_t) words;
    for (int row = (int) blockIdx.x; row < rows; row += (int) gridDim.x) {
        const long long pos = (At ? p[0] : pos0) + row;
        long long nc = (pos + 1) / ratio;
        if (nc > score_stride) nc = score_stride;
        if (nc < 0) nc = 0;
        qsa_select_one(score + (size_t) row * (size_t) score_stride, (int) nc, n_top, ratio, pos, my_keys, my_bmp,
                       &one, sh);
        __syncthreads();   // the compaction's block[] writes and thread 0's n_block are visible from here
        int32_t* ids = d_sel + (size_t) row * (size_t) sel_stride;
        const int nb = one.n_block;
        for (int i = (int) threadIdx.x; i < sel_stride; i += (int) blockDim.x)
            ids[i] = i < nb ? one.block[i] : -1;
        if (threadIdx.x == 0) {
            d_tail[2 * (size_t) row] = (int32_t) one.tail_first;
            d_tail[2 * (size_t) row + 1] = (int32_t) one.tail_last;
        }
        __syncthreads();   // before the next row overwrites `one`
    }
}

// The cooperative path: the same radix passes and the same compaction, but every pass is split across the
// grid.  The grid size never changes the result; it only decides how the keys are divided.
template <bool At>
__global__ void qsa_select_coop_kernel(const float* __restrict__ score, int n_complete, int n_top, int ratio,
                                       long long pos, uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                                       QsaSelScratch* __restrict__ sc, QsaSelection* __restrict__ out,
                                       const long long* __restrict__ p) {
    const long long here = At ? (long long) p[0] : pos;
    const int t = threadIdx.x;
    const int tid = blockIdx.x * blockDim.x + t;
    const int stride = gridDim.x * blockDim.x;
    const int nctas = (int) gridDim.x;
    const int n = n_complete;
    const int k = n_top < n ? n_top : n;
    __shared__ uint32_t hist[256];
    __shared__ int cnts[kQsaSelThreads];
    __shared__ int offs[kQsaSelThreads];

    if (blockIdx.x == 0 && t == 0) {
        out->n_block = 0;
        out->tail_first = 0;
        out->tail_last = -1;
        sc->prefix = 0;
        sc->rank = k;
        sc->last_cnt = 0;
    }
    const int words = (n + 31) / 32;
    if (n > 0 && k > 0) {
        for (int b = tid; b < n; b += stride) keys[b] = qsa_order_key(score[b], (uint32_t) b);
        for (int i = tid; i < words; i += stride) bmp[i] = 0u;
    }
    qsa_grid_sync(sc, nctas);

    if (n > 0 && k > 0) {
        bool early = false;
        int early_shift = 0;
        for (int pass = 0; pass < 8; ++pass) {
            const int shift = qsa_sel_shift(pass);
            const uint64_t prefix = sc->prefix;
            const uint64_t pmask = (pass == 0) ? 0ULL : (~0ULL << (shift + 8));
            const uint64_t pval = prefix & pmask;

            for (int i = t; i < 256; i += blockDim.x) hist[i] = 0u;
            __syncthreads();
            for (int b = tid; b < n; b += stride) {
                const uint64_t key = keys[b];
                if ((key & pmask) == pval) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (t < 256) sc->hist[blockIdx.x * 256 + t] = hist[t];
            qsa_grid_sync(sc, nctas);

            if (blockIdx.x == 0) {
                if (t < 256) {
                    uint32_t sum = 0;
                    for (int c = 0; c < (int) gridDim.x; ++c) sum += sc->hist[c * 256 + t];
                    hist[t] = sum;
                }
                __syncthreads();
                if (t == 0) {
                    int acc = 0, d = 0, dc = 0;
                    for (d = 0; d < 256; ++d) {
                        const int c = (int) hist[d];
                        if (acc + c >= sc->rank) {
                            dc = c;
                            break;
                        }
                        acc += c;
                    }
                    sc->prefix = prefix | ((uint64_t) (uint32_t) d << shift);
                    sc->rank -= acc;
                    sc->last_cnt = dc;
                }
            }
            qsa_grid_sync(sc, nctas);
            // One candidate left in the bucket: every undecided bit is this key's, so the threshold is the
            // prefix with those low bits set.  It picks the same set as the exact key and needs no more passes.
            if (pass < 7 && sc->last_cnt == 1) {
                early = true;
                early_shift = shift;
                break;
            }
        }

        uint64_t threshold = sc->prefix;
        if (early) threshold |= (1ULL << early_shift) - 1ULL;
        for (int b = tid; b < n; b += stride) {
            if (keys[b] <= threshold) atomicOr(&bmp[b >> 5], 1u << (b & 31));
        }
        qsa_grid_sync(sc, nctas);

        // Compact in block order: each CTA owns one contiguous segment of block ids, its threads split that
        // segment, and the CTA offsets are scanned in CTA order, so the output stays strictly ascending.
        const int cseg = (n + (int) gridDim.x - 1) / (int) gridDim.x;
        const int clo = blockIdx.x * cseg;
        int chi = clo + cseg;
        if (chi > n) chi = n;
        const int len = chi > clo ? chi - clo : 0;
        const int seg = (len + (int) blockDim.x - 1) / (int) blockDim.x;
        const int lo = clo + t * seg;
        int hi = lo + seg;
        if (hi > chi) hi = chi;
        if (lo > chi) hi = lo;
        int cnt = 0;
        for (int b = lo; b < hi; ++b)
            if (bmp[b >> 5] & (1u << (b & 31))) ++cnt;
        cnts[t] = cnt;
        __syncthreads();
        if (t == 0) {
            int a = 0;
            for (int i = 0; i < (int) blockDim.x; ++i) {
                offs[i] = a;
                a += cnts[i];
            }
            sc->cnt[blockIdx.x] = a;
        }
        qsa_grid_sync(sc, nctas);
        if (blockIdx.x == 0 && t == 0) {
            int a = 0;
            for (int c = 0; c < (int) gridDim.x; ++c) {
                sc->off[c] = a;
                a += sc->cnt[c];
            }
        }
        qsa_grid_sync(sc, nctas);
        int o = sc->off[blockIdx.x] + offs[t];
        for (int b = lo; b < hi; ++b)
            if (bmp[b >> 5] & (1u << (b & 31))) out->block[o++] = (int32_t) b;
        if (blockIdx.x == 0 && t == 0) out->n_block = k;
    }

    if (blockIdx.x == 0 && t == 0) {
        const long long first = (long long) ((here + 1) / ratio) * (long long) ratio;
        if (first <= here) {
            out->tail_first = first;
            out->tail_last = here;
        }
    }
}

// A decode window's rows through one cooperative launch, written straight into the mask kernel's layout.  The
// single-row cooperative kernel above leaves a window of three or four rows on the one-CTA-a-row kernel, which at
// 128k context scans 32k blocks on a single CTA: 348 us a selection against 81 us split across the grid.  Here the
// grid splits each row's blocks in turn, and a row's ids go to d_sel + row * sel_stride, -1 padded, with the
// trailing block's bounds in d_tail.  Every row runs the same radix passes and compaction as the single-row
// kernel, so the ids, their order and the tie-break are identical.
template <bool At>
__global__ void qsa_select_coop_rows_packed_kernel(const float* __restrict__ score, int score_stride, int rows,
                                                   int n_top, int ratio, long long pos0,
                                                   uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                                                   QsaSelScratch* __restrict__ sc, int32_t* __restrict__ d_sel,
                                                   int sel_stride, int32_t* __restrict__ d_tail,
                                                   const long long* __restrict__ p) {
    const int t = (int) threadIdx.x;
    const int tid = blockIdx.x * (int) blockDim.x + t;
    const int stride = (int) gridDim.x * (int) blockDim.x;
    const int nctas = (int) gridDim.x;
    __shared__ uint32_t hist[256];
    __shared__ int cnts[kQsaSelThreads];
    __shared__ int offs[kQsaSelThreads];

    for (int row = 0; row < rows; ++row) {
        const long long here = (At ? (long long) p[0] : pos0) + row;
        long long nc = (here + 1) / ratio;
        if (nc > score_stride) nc = score_stride;
        if (nc < 0) nc = 0;
        const int n = (int) nc;
        const int k = n_top < n ? n_top : n;
        if (blockIdx.x == 0 && t == 0) {
            sc->prefix = 0;
            sc->rank = k;
            sc->last_cnt = 0;
        }
        // The row's ids start as -1; the compaction overwrites [0, k).
        int32_t* ids = d_sel + (size_t) row * (size_t) sel_stride;
        for (int i = tid; i < sel_stride; i += stride) ids[i] = -1;
        const int words = (n + 31) / 32;
        if (n > 0 && k > 0) {
            for (int b = tid; b < n; b += stride) keys[b] = qsa_order_key(score[(size_t) row * (size_t) score_stride + b],
                                                                         (uint32_t) b);
            for (int i = tid; i < words; i += stride) bmp[i] = 0u;
        }
        qsa_grid_sync(sc, nctas);

        if (n > 0 && k > 0) {
            bool early = false;
            int early_shift = 0;
            for (int pass = 0; pass < 8; ++pass) {
                const int shift = qsa_sel_shift(pass);
                const uint64_t prefix = sc->prefix;
                const uint64_t pmask = (pass == 0) ? 0ULL : (~0ULL << (shift + 8));
                const uint64_t pval = prefix & pmask;

                for (int i = t; i < 256; i += (int) blockDim.x) hist[i] = 0u;
                __syncthreads();
                for (int b = tid; b < n; b += stride) {
                    const uint64_t key = keys[b];
                    if ((key & pmask) == pval) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
                }
                __syncthreads();
                if (t < 256) sc->hist[blockIdx.x * 256 + t] = hist[t];
                qsa_grid_sync(sc, nctas);

                if (blockIdx.x == 0) {
                    if (t < 256) {
                        uint32_t sum = 0;
                        for (int c = 0; c < (int) gridDim.x; ++c) sum += sc->hist[c * 256 + t];
                        hist[t] = sum;
                    }
                    __syncthreads();
                    if (t == 0) {
                        int acc = 0, d = 0, dc = 0;
                        for (d = 0; d < 256; ++d) {
                            const int c = (int) hist[d];
                            if (acc + c >= sc->rank) {
                                dc = c;
                                break;
                            }
                            acc += c;
                        }
                        sc->prefix = prefix | ((uint64_t) (uint32_t) d << shift);
                        sc->rank -= acc;
                        sc->last_cnt = dc;
                    }
                }
                qsa_grid_sync(sc, nctas);
                if (pass < 7 && sc->last_cnt == 1) {
                    early = true;
                    early_shift = shift;
                    break;
                }
            }

            uint64_t threshold = sc->prefix;
            if (early) threshold |= (1ULL << early_shift) - 1ULL;
            for (int b = tid; b < n; b += stride) {
                if (keys[b] <= threshold) atomicOr(&bmp[b >> 5], 1u << (b & 31));
            }
            qsa_grid_sync(sc, nctas);

            const int cseg = (n + nctas - 1) / nctas;
            const int clo = blockIdx.x * cseg;
            int chi = clo + cseg;
            if (chi > n) chi = n;
            const int len = chi > clo ? chi - clo : 0;
            const int seg = (len + (int) blockDim.x - 1) / (int) blockDim.x;
            const int lo = clo + t * seg;
            int hi = lo + seg;
            if (hi > chi) hi = chi;
            if (lo > chi) hi = lo;
            int cnt = 0;
            for (int b = lo; b < hi; ++b)
                if (bmp[b >> 5] & (1u << (b & 31))) ++cnt;
            cnts[t] = cnt;
            __syncthreads();
            if (t == 0) {
                int a = 0;
                for (int i = 0; i < (int) blockDim.x; ++i) {
                    offs[i] = a;
                    a += cnts[i];
                }
                sc->cnt[blockIdx.x] = a;
            }
            qsa_grid_sync(sc, nctas);
            if (blockIdx.x == 0 && t == 0) {
                int a = 0;
                for (int c = 0; c < (int) gridDim.x; ++c) {
                    sc->off[c] = a;
                    a += sc->cnt[c];
                }
            }
            qsa_grid_sync(sc, nctas);
            int o = sc->off[blockIdx.x] + offs[t];
            for (int b = lo; b < hi; ++b)
                if (bmp[b >> 5] & (1u << (b & 31))) ids[o++] = (int32_t) b;
        }

        if (blockIdx.x == 0 && t == 0) {
            d_tail[2 * (size_t) row] = 0;       // no trailing partial block: the row kernel's empty tail
            d_tail[2 * (size_t) row + 1] = -1;
            const long long first = (long long) ((here + 1) / ratio) * (long long) ratio;
            if (first <= here) {
                d_tail[2 * (size_t) row] = (int32_t) first;
                d_tail[2 * (size_t) row + 1] = (int32_t) here;
            }
        }
        // Only now may the next row reuse the key and bitmap scratch: every CTA has finished reading them.
        qsa_grid_sync(sc, nctas);
    }
}

namespace {

// Cooperative launch support and the occupancy cap.  The engine calls selection from one thread, so a plain
// cache is enough; it is refreshed when the current device changes.
int g_sel_dev = -1;
bool g_sel_coop = false;
int g_sel_cap = 0;
int g_sel_sms = 0;

void qsa_sel_probe(int dev) {
    if (dev == g_sel_dev) return;
    int coop = 0, sms = 0, per = 0;
    g_sel_coop = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess && coop != 0 &&
                 cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0 &&
                 cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, qsa_select_coop_kernel<true>, kQsaSelThreads, 0) ==
                     cudaSuccess &&
                 per > 0;
    g_sel_sms = sms > 0 ? sms : 0;
    g_sel_cap = g_sel_coop ? per * sms : 0;
    if (g_sel_cap > kQsaSelCtas) g_sel_cap = kQsaSelCtas;
    g_sel_dev = dev;
}

// The SM count the row selector sizes its grid from.  It is a device attribute a decode step asked for on every
// layer; the probe caches it once, as the score probe does.
int qsa_sel_sms(int dev) {
    qsa_sel_probe(dev);
    return g_sel_sms;
}

}  // namespace

bool qsa_decode_coop_select(int rows, int n_complete, bool coop) {
    return coop && rows >= 1 && rows <= kQsaWindowRows && n_complete >= kQsaSelCoopMin;
}

size_t qsa_select_workspace_bytes(int max_blocks) {
    if (max_blocks < 0) return 0;
    const size_t keys = (size_t) max_blocks * sizeof(uint64_t);
    const size_t bmp = ((((size_t) max_blocks + 31) / 32) * sizeof(uint32_t));
    const size_t head = (keys + bmp + 7) & ~(size_t) 7;
    const size_t scratch = (head + sizeof(QsaSelScratch) + 7) & ~(size_t) 7;
    return scratch + sizeof(QsaSelection);
}

bool qsa_select_workspace_init(QsaSelectWorkspace* ws, int max_blocks, void* stream) {
    (void) stream;
    if (!ws || max_blocks < 0) return false;
    const size_t bytes = qsa_select_workspace_bytes(max_blocks);
    void* base = nullptr;
    if (bytes && cudaMalloc(&base, bytes) != cudaSuccess) return false;
    if (base) cudaMemset(base, 0, bytes);  // the grid barrier's counter and generation start at zero
    ws->max_blocks = max_blocks;
    ws->bytes = bytes;
    ws->keys = base;
    ws->bmp = base ? reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(base) +
                                                 (size_t) max_blocks * sizeof(uint64_t))
                   : nullptr;
    const size_t bmp_bytes = ((((size_t) max_blocks + 31) / 32) * sizeof(uint32_t));
    const size_t scratch_off = ((size_t) max_blocks * sizeof(uint64_t) + bmp_bytes + 7) & ~(size_t) 7;
    ws->scratch = base ? reinterpret_cast<void*>(reinterpret_cast<char*>(base) + scratch_off) : nullptr;
    const size_t sel_off = (scratch_off + sizeof(QsaSelScratch) + 7) & ~(size_t) 7;
    ws->d_sel = base ? reinterpret_cast<QsaSelection*>(reinterpret_cast<char*>(base) + sel_off) : nullptr;
    return true;
}

void qsa_select_workspace_destroy(QsaSelectWorkspace* ws) {
    if (!ws) return;
    if (ws->keys) cudaFree(ws->keys);
    ws->max_blocks = 0;
    ws->bytes = 0;
    ws->keys = nullptr;
    ws->bmp = nullptr;
    ws->scratch = nullptr;
    ws->d_sel = nullptr;
}

void qsa_select_device(const float* d_score, int n_complete, int64_t pos, QsaSelection* d_out,
                       const QsaSelectWorkspace* ws, int ratio, int n_top, void* stream, const long long* at) {
    if (!ws || !ws->ready() || !d_out) return;
    cudaStream_t s = (cudaStream_t) stream;
    const long long pos_l = (long long) pos;
    const long long* pos_p = at;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    qsa_sel_probe(dev);

    if (g_sel_coop && !at && n_complete >= kQsaSelCoopMin) {
        // A cooperative launch is never taken from a recorded launch: the mask kernel's replay would have to
        // capture it, and capture of a cooperative launch is not offered by every driver.
        int grid = (n_complete + kQsaSelThreads - 1) / kQsaSelThreads;
        if (grid < 1) grid = 1;
        if (grid > g_sel_cap) grid = g_sel_cap;
        const float* score = d_score;
        int n = n_complete;
        int k = n_top;
        uint64_t* keys = (uint64_t*) ws->keys;
        uint32_t* bmp = ws->bmp;
        QsaSelScratch* sc = (QsaSelScratch*) ws->scratch;
        void* args[] = {(void*) &score, (void*) &n,   (void*) &k,    (void*) &ratio,
                        (void*) &pos_l,   (void*) &keys, (void*) &bmp, (void*) &sc,
                        (void*) &d_out,   (void*) &pos_p};
        void* fn = at ? (void*) qsa_select_coop_kernel<true> : (void*) qsa_select_coop_kernel<false>;
        cudaLaunchCooperativeKernel(fn, dim3((unsigned) grid), dim3((unsigned) kQsaSelThreads), args, 0, s);
        return;
    }
    if (at)
        qsa_select_1cta_kernel<true><<<1, kQsaSelThreads, 0, s>>>(d_score, n_complete, n_top, ratio, pos_l,
                                                                 (uint64_t*) ws->keys, ws->bmp, d_out, at);
    else
        qsa_select_1cta_kernel<false><<<1, kQsaSelThreads, 0, s>>>(d_score, n_complete, n_top, ratio, pos_l,
                                                                  (uint64_t*) ws->keys, ws->bmp, d_out, nullptr);
}

bool qsa_select_gpu(const float* d_score, int n_complete, int64_t pos, QsaSelection* out,
                    const QsaSelectWorkspace* ws, int ratio, int n_top, void* stream) {
    if (!out || !ws || !ws->ready()) return false;
    if (ratio < 1 || n_top < 1 || n_top > kQsaTopBlocks || n_complete < 0) return false;
    if (n_complete > ws->max_blocks) return false;
    if ((int64_t) n_complete > qsa_complete_blocks(pos, ratio)) return false;
    if (n_complete > 0 && !d_score) return false;

    qsa_select_device(d_score, n_complete, pos, ws->d_sel, ws, ratio, n_top, stream);
    cudaError_t e = cudaMemcpyAsync(out, ws->d_sel, sizeof(QsaSelection), cudaMemcpyDeviceToHost,
                                    (cudaStream_t) stream);
    if (e != cudaSuccess) return false;
    return cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess;
}

namespace {

// The row-batched selector's per-CTA key and bitmap slices, allocated once for the context's block count and
// reused by every prompt call.  It is only a few MiB (32 CTAs at 131072 tokens is about 8 MiB), which is the
// whole reason the rows can select at once instead of one launch a row.
struct QsaRowScratch {
    uint64_t* keys = nullptr;
    uint32_t* bmp = nullptr;
    int max_blocks = 0;
    int slices = 0;
    int dev = -1;
};

QsaRowScratch g_rows;

bool qsa_rows_alloc(int dev, int slices, int max_blocks) {
    if (g_rows.dev == dev && g_rows.max_blocks >= max_blocks && g_rows.slices == slices && g_rows.keys) return true;
    if (g_rows.keys) cudaFree(g_rows.keys);
    if (g_rows.bmp) cudaFree(g_rows.bmp);
    g_rows = QsaRowScratch{};
    if (cudaMalloc((void**) &g_rows.keys, sizeof(uint64_t) * (size_t) slices * (size_t) max_blocks) != cudaSuccess) {
        g_rows.keys = nullptr;
        return false;
    }
    if (cudaMalloc((void**) &g_rows.bmp, sizeof(uint32_t) * (size_t) slices * (size_t) ((max_blocks + 31) / 32)) !=
        cudaSuccess) {
        cudaFree(g_rows.keys);
        g_rows.keys = nullptr;
        return false;
    }
    g_rows.max_blocks = max_blocks;
    g_rows.slices = slices;
    g_rows.dev = dev;
    return true;
}

}  // namespace

bool qsa_select_device_rows(const float* d_score, int score_stride, int rows, int64_t pos0, QsaSelection* d_out,
                            const QsaSelectWorkspace* ws, int ratio, int n_top, void* stream, const long long* at) {
    if (!ws || !ws->ready() || !d_score || !d_out) return false;
    if (rows < 1 || score_stride < 1 || score_stride > ws->max_blocks) return false;
    if (ratio < 1 || n_top < 1 || n_top > kQsaTopBlocks) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int sms = qsa_sel_sms(dev);
    if (sms < 1) return false;
    // The scratch is sized for the widest grid this card takes, not for this call's row count: a call of one row
    // after a prompt's 32 must not free and allocate inside a stream being captured for a graph.
    const int max_slices = sms < kQsaSelCtas ? sms : kQsaSelCtas;
    const int slices = max_slices < rows ? max_slices : rows;
    if (!qsa_rows_alloc(dev, max_slices, ws->max_blocks)) return false;
    const dim3 grid((unsigned) slices);
    if (at)
        qsa_select_rows_kernel<true><<<grid, kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            d_score, score_stride, rows, (long long) pos0, n_top, ratio, ws->max_blocks, g_rows.keys, g_rows.bmp,
            d_out, at);
    else
        qsa_select_rows_kernel<false><<<grid, kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            d_score, score_stride, rows, (long long) pos0, n_top, ratio, ws->max_blocks, g_rows.keys, g_rows.bmp,
            d_out, nullptr);
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_select_device_rows_packed(const float* d_score, int score_stride, int rows, int64_t pos0, int32_t* d_sel,
                                   int sel_stride, int32_t* d_tail, const QsaSelectWorkspace* ws, int ratio,
                                   int n_top, void* stream, const long long* at) {
    if (!ws || !ws->ready() || !d_score || !d_sel || !d_tail) return false;
    if (rows < 1 || score_stride < 1 || score_stride > ws->max_blocks) return false;
    if (ratio < 1 || n_top < 1 || n_top > kQsaTopBlocks || sel_stride < n_top) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int sms = qsa_sel_sms(dev);
    if (sms < 1) return false;
    // A decode window at a long context: the row kernel gives every row one CTA, and one CTA scanning 32k blocks
    // is 348 us against 81 us split across the grid.  One cooperative launch splits each row's blocks in turn.
    // A short context (below the cooperative floor) and a recorded launch keep the row kernel.
    long long nmax = ((long long) pos0 + rows) / ratio;   // row rows-1's complete-block count
    if (nmax > score_stride) nmax = score_stride;
    if (nmax < 0) nmax = 0;
    if (!at && qsa_decode_coop_select(rows, (int) nmax, g_sel_coop)) {
        int grid = ((int) nmax + kQsaSelThreads - 1) / kQsaSelThreads;
        if (grid < 1) grid = 1;
        if (grid > g_sel_cap) grid = g_sel_cap;
        const float* score = d_score;
        int ss = score_stride, rws = rows, ntop = n_top, rat = ratio, sstride = sel_stride;
        long long p0 = (long long) pos0;
        uint64_t* keys = (uint64_t*) ws->keys;
        uint32_t* bmp = ws->bmp;
        QsaSelScratch* sc = (QsaSelScratch*) ws->scratch;
        int32_t* ids = d_sel;
        int32_t* tail = d_tail;
        const long long* pp = nullptr;
        void* args[] = {(void*) &score, (void*) &ss,     (void*) &rws,     (void*) &ntop, (void*) &rat,
                        (void*) &p0,    (void*) &keys,   (void*) &bmp,     (void*) &sc,   (void*) &ids,
                        (void*) &sstride, (void*) &tail, (void*) &pp};
        if (cudaLaunchCooperativeKernel((void*) qsa_select_coop_rows_packed_kernel<false>, dim3((unsigned) grid),
                                        dim3((unsigned) kQsaSelThreads), args, 0, (cudaStream_t) stream) ==
            cudaSuccess)
            return true;
        cudaGetLastError();   // a grid that will not co-reside: fall back to the row kernel
    }
    const int max_slices = sms < kQsaSelCtas ? sms : kQsaSelCtas;
    const int slices = max_slices < rows ? max_slices : rows;
    if (!qsa_rows_alloc(dev, max_slices, ws->max_blocks)) return false;
    const dim3 grid((unsigned) slices);
    if (at)
        qsa_select_rows_packed_kernel<true><<<grid, kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            d_score, score_stride, rows, (long long) pos0, n_top, ratio, ws->max_blocks, g_rows.keys, g_rows.bmp,
            d_sel, sel_stride, d_tail, at);
    else
        qsa_select_rows_packed_kernel<false><<<grid, kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            d_score, score_stride, rows, (long long) pos0, n_top, ratio, ws->max_blocks, g_rows.keys, g_rows.bmp,
            d_sel, sel_stride, d_tail, nullptr);
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_select_rows_prepare(int max_blocks) {
    if (max_blocks < 1) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms < 1) return false;
    // Warm the two device probes and the row scratch, so the first recorded launch never allocates inside a
    // stream being captured for a graph.
    qsa_score_probe(dev);
    qsa_sel_probe(dev);
    const int max_slices = sms < kQsaSelCtas ? sms : kQsaSelCtas;
    return qsa_rows_alloc(dev, max_slices, max_blocks);
}

}  // namespace strata::poly::qwen4
