// src/hyper/arch/qwen4/attention/qsa/score.cu - the Qwen4 QSA indexer's rectified head score on the card.
//
// One launch scores a prompt group or a decode window; every arm keeps the rule's accumulation order
// and writes -inf past a row's complete blocks.  Split from attention/qwen4_qsa.cu (T29-T32).
#include "../qwen4_qsa.hpp"

#include "kernels/misc/fwht.hpp"
// The lane and its tier come from the platform resolver, never a captured cudaDeviceProp read here.
#include "platform/device.hpp"
#include "platform/gpu_tier.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace hyper::qwen4 {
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

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }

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

constexpr int kQsaScoreRowTile = 8;  ///< rows a key-stationary CTA loops inside its block chunk
constexpr int kQsaWarpBlockWarps = 4;  ///< rows a warp-a-block CTA holds: one warp a row, four rows a CTA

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
                                     int n_blocks, float scale, int chunk, const long long* __restrict__ p,
                                     bool rot) {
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
    __shared__ float scratch[kQsaDim];
    __shared__ float relv[kQsaHeads];
    const float* qr = q + (size_t) row * (size_t) kQsaHeads * (size_t) kQsaDim;
    for (int t = tid; t < kQsaHeads * kQsaDim; t += blockDim.x) qsh[t] = qr[t];
    __syncthreads();
    if (rot) {
        // Rotate each query head once, into the pooled key's basis, before the block loop.  The dot is invariant.
        for (int h = 0; h < kQsaHeads; ++h)
            hyper::fwht_head_shared(qsh + (size_t) h * (size_t) kQsaDim, scratch, kQsaDim);
        __syncthreads();
    }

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

// One warp a block: the key is four half values a lane, held in registers, so there is no shared key tile and no
// __syncthreads at all inside the loop.  The keystat kernel below pays two barriers a block; at 15,000 blocks a row
// that was the indexer's cost (10.6 s of a 60k read, ~43 GFLOP/s of work).  The arithmetic is the rule's, bit for
// bit: the same (q0k0 + q2k2) + (q1k1 + q3k3), the same shuffle steps 16..1, the relu per head, the head sum in
// head order, then the scale.  Only which warp does which dot moved.
template <bool At>
__global__ void qsa_score_f16_warp_kernel(const float* __restrict__ q, const uint16_t* __restrict__ pooled,
                                          float* __restrict__ score, int score_stride, int rows, long long pos0,
                                          int n_blocks, float scale, int chunk, const long long* __restrict__ p,
                                          bool rot) {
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
    if (rot) {
        // Once a row, in registers: rotate this warp's four heads into the pooled key's basis before the loop.
        for (int h = 0; h < kQsaHeads; ++h) {
            float v[4] = {q0[h], q1[h], q2[h], q3[h]};
            hyper::fwht_head_warp<4>(v, kQsaDim);
            q0[h] = v[0];
            q1[h] = v[1];
            q2[h] = v[2];
            q3[h] = v[3];
        }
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
                                            int n_blocks, float scale, int chunk, const long long* __restrict__ p,
                                            bool rot) {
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
    if (rot) {
        // Each warp's register copy of the row is rotated once; every warp of the CTA does the same fixed transform.
        for (int h = 0; h < kQsaHeads; ++h) {
            float v[4] = {q0[h], q1[h], q2[h], q3[h]};
            hyper::fwht_head_warp<4>(v, kQsaDim);
            q0[h] = v[0];
            q1[h] = v[1];
            q2[h] = v[2];
            q3[h] = v[3];
        }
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
                                             int n_blocks, float scale, int chunk, const long long* __restrict__ p,
                                             bool rot) {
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
    __shared__ float scratch[kQsaDim];
    __shared__ float relv[kQsaScoreRowTile][kQsaHeads];

    // The tile's queries in shared once; the zero fill keeps the out-of-range rows' dots defined.
    for (int t = tid; t < kQsaScoreRowTile * kQsaHeads * kQsaDim; t += blockDim.x) {
        const int rr = t / (kQsaHeads * kQsaDim);
        const int off = t - rr * (kQsaHeads * kQsaDim);
        const int row = row_lo + rr;
        qsh[t] = row < row_hi ? q[(size_t) row * (size_t) (kQsaHeads * kQsaDim) + (size_t) off] : 0.f;
    }
    __syncthreads();
    if (rot) {
        // Rotate each tile row's heads once, before the block loop, so every block dot is in the same basis.
        for (int rr = 0; rr < row_n; ++rr)
            for (int h = 0; h < kQsaHeads; ++h)
                hyper::fwht_head_shared(qsh + ((size_t) rr * (size_t) kQsaHeads + (size_t) h) * (size_t) kQsaDim,
                                        scratch, kQsaDim);
        __syncthreads();
    }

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

// A prompt chunk's key-stationary score for a packed cache.  The warp kernel below gives every warp one row and
// walks that row's blocks, so a block's pooled key is read again for every row of the chunk: at 1M a 1024-row
// chunk re-reads 262144 keys x 72 B x 11 layers = 212 GB.  Here a warp holds one block's key in registers and
// scores the tile's kQsaScoreRowTile (8) rows against it: a key-stationary tile, one key read for 8 rows, so
// the same chunk reads 262144 x 72 B x 128 tiles x 11 layers = 26.5 GB.
//
// The tile's queries sit in shared once a CTA and are read only afterwards, so there is NO barrier inside the
// block loop.  A barrier a block is what made an earlier key-stationary tile lose (2.3-2.7x at 512 rows x 3500
// blocks, where a 252 KiB key pool still fits L2 and the re-reads were cache hits).  At 1M the pooled keys are
// 18.9 MB a layer, well past L2, so the re-read is DRAM traffic and the trade is the other way round.  That is
// arithmetic, not a measurement: the arm is off by default and a run decides.
//
// The per-dot arithmetic is the warp kernel's exactly: the same (q0k0 + q2k2) + (q1k1 + q3k3), the same shfl
// steps 16..1 with __fmul_rn/__fadd_rn, ReLU a head, the head sum in head order, then the scale, so the scores
// are bit-identical to the default.  Warp w takes blocks blk_lo + w, blk_lo + w + warps, ..., so every
// (row, block) of the chunk is written exactly once; a chunk never reads past n_blocks, and a block a row has
// not completed gets the default's -INFINITY sentinel.
template <bool At, int Fmt>
__global__ void qsa_score_packed_keystat_kernel(const float* __restrict__ q, const uint8_t* __restrict__ pooled,
                                                float* __restrict__ score, int score_stride, int rows,
                                                long long pos0, int n_blocks, float scale, int chunk,
                                                const long long* __restrict__ p, bool rot) {
    const int blk_lo = blockIdx.x * chunk;
    if (blk_lo >= n_blocks) return;
    int blk_hi = blk_lo + chunk;
    if (blk_hi > n_blocks) blk_hi = n_blocks;
    const int row_lo = blockIdx.y * kQsaScoreRowTile;
    if (row_lo >= rows) return;
    int row_hi = row_lo + kQsaScoreRowTile;
    if (row_hi > rows) row_hi = rows;
    const int row_n = row_hi - row_lo;  // rows this tile really holds (the last tile is not padded out)
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int warps = (int) (blockDim.x >> 5);
    __shared__ float qsh[kQsaScoreRowTile * kQsaHeads * kQsaDim];
    __shared__ float scratch[kQsaDim];

    // The tile's queries in shared once; the zero fill keeps the out-of-range rows' dots defined.
    for (int t = tid; t < kQsaScoreRowTile * kQsaHeads * kQsaDim; t += blockDim.x) {
        const int rr = t / (kQsaHeads * kQsaDim);
        const int off = t - rr * (kQsaHeads * kQsaDim);
        const int row = row_lo + rr;
        qsh[t] = row < row_hi ? q[(size_t) row * (size_t) (kQsaHeads * kQsaDim) + (size_t) off] : 0.f;
    }
    __syncthreads();
    if (rot) {
        // Rotate each tile row's heads once, before the block loop, so every block dot is in the same basis.
        for (int rr = 0; rr < row_n; ++rr)
            for (int h = 0; h < kQsaHeads; ++h)
                hyper::fwht_head_shared(qsh + ((size_t) rr * (size_t) kQsaHeads + (size_t) h) * (size_t) kQsaDim,
                                        scratch, kQsaDim);
        __syncthreads();
    }

    const size_t kb = (size_t) qsa_packed_key_bytes<Fmt>();
    for (int b = blk_lo + warp; b < blk_hi; b += warps) {
        // One key read a tile: four values a lane, held in registers, then the whole row tile scores against it.
        const uint8_t* key = pooled + (size_t) b * kb;
        const float k0 = qsa_packed_elem<Fmt>(key, lane);
        const float k1 = qsa_packed_elem<Fmt>(key, lane + 32);
        const float k2 = qsa_packed_elem<Fmt>(key, lane + 64);
        const float k3 = qsa_packed_elem<Fmt>(key, lane + 96);
        for (int rr = 0; rr < row_n; ++rr) {
            const float* qh = qsh + (size_t) rr * (size_t) (kQsaHeads * kQsaDim);
            float acc = 0.f;
            for (int h = 0; h < kQsaHeads; ++h) {
                const float* qr = qh + (size_t) h * (size_t) kQsaDim;
                const float lo = __fadd_rn(__fmul_rn(qr[lane], k0), __fmul_rn(qr[lane + 64], k2));
                const float hi = __fadd_rn(__fmul_rn(qr[lane + 32], k1), __fmul_rn(qr[lane + 96], k3));
                float s = __fadd_rn(lo, hi);
                for (int step = 16; step > 0; step >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, step));
                acc += s > 0.f ? s : 0.f;   // lane 0 holds the whole dot; the head sum is in head order
            }
            if (lane == 0) {
                const int row = row_lo + rr;
                float* out = score + (size_t) row * (size_t) score_stride;
                const int nc = int(((At ? p[0] : pos0) + row + 1) / kQsaRatio);
                out[b] = b < nc ? acc * scale : -INFINITY;  // the same sentinel the row kernel writes
            }
        }
    }
}

// A decode window's kernel, the f16 window kernel with a packed key load.
template <bool At, int Fmt>
__global__ void qsa_score_packed_window_kernel(const float* __restrict__ q, const uint8_t* __restrict__ pooled,
                                               float* __restrict__ score, int score_stride, int rows,
                                               long long pos0, int n_blocks, float scale, int chunk,
                                               const long long* __restrict__ p, bool rot) {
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
    if (rot) {
        for (int h = 0; h < kQsaHeads; ++h) {
            float v[4] = {q0[h], q1[h], q2[h], q3[h]};
            hyper::fwht_head_warp<4>(v, kQsaDim);
            q0[h] = v[0];
            q1[h] = v[1];
            q2[h] = v[2];
            q3[h] = v[3];
        }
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

// A decode window's staged kernel: kernel A of the long-context pair (HYPER_QWEN4_QSA_MULTI, slice C-3A).  One CTA
// holds a row tile (<= kQsaStageRows) and a 32-block tile; the tile's keys are dequantised to fp32 in shared once
// and every row of the tile scores against them, so the per-element nibble extract, the address arithmetic and the
// scale convert leave the inner loop.  The values are the window kernel's own fp32 values and the arithmetic is
// unchanged - same (q0k0+q2k2) + (q1k1+q3k3), same __fmul_rn/__fadd_rn, same shfl steps 16..1, ReLU a head, head
// sum in head order, scale - so a score is bit-identical.  fp32 staging only: an fp16 tile would round the key and
// break identity (that is the tensor-core arm's tolerance gate, not this one).  The host admits a decode window
// only; any other shape keeps the window or warp kernel below, untouched.
constexpr int kQsaStageBlocks = 32;  ///< blocks one CTA stages in shared (design s3)
constexpr int kQsaStageRows = 8;     ///< rows a staged CTA scores against one staged key tile
constexpr int kQsaStageKeyBytes = kQsaStageBlocks * kQsaDim * (int) sizeof(float);   ///< 16,384 B
constexpr int kQsaStageQueryBytes = kQsaHeads * kQsaDim * (int) sizeof(float);       ///< 2,048 B
static_assert(kQsaStageKeyBytes == 16384, "the staged key tile is the design's 16 KiB budget");
static_assert(kQsaStageQueryBytes == 2048, "the staged query row is the design's 2 KiB budget");

template <bool At, int Fmt>
__global__ void qsa_score_packed_stage_kernel(const float* __restrict__ q, const uint8_t* __restrict__ pooled,
                                              float* __restrict__ score, int score_stride, int rows,
                                              long long pos0, int n_blocks, float scale, bool rot,
                                              const long long* __restrict__ p) {
    const int blk_lo = blockIdx.x * kQsaStageBlocks;
    if (blk_lo >= n_blocks) return;
    int blk_hi = blk_lo + kQsaStageBlocks;
    if (blk_hi > n_blocks) blk_hi = n_blocks;
    const int row_lo = blockIdx.y * kQsaStageRows;
    if (row_lo >= rows) return;
    int row_hi = row_lo + kQsaStageRows;
    if (row_hi > rows) row_hi = rows;
    const int row_n = row_hi - row_lo;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int warps = (int) (blockDim.x >> 5);
    __shared__ float kst[kQsaStageBlocks * kQsaDim];
    __shared__ float qsh[kQsaHeads * kQsaDim];

    // Stage the tile once: 32 blocks x 128 = 4,096 fp32 values, 32 a thread at 128 threads.  Each key is read
    // once and dequantised once for the whole row tile; the block loop below never dequantises again.
    const size_t kb = (size_t) qsa_packed_key_bytes<Fmt>();
    for (int t = tid; t < (blk_hi - blk_lo) * kQsaDim; t += (int) blockDim.x) {
        const int j = t / kQsaDim, d = t - j * kQsaDim;
        kst[t] = qsa_packed_elem<Fmt>(pooled + (size_t) (blk_lo + j) * kb, d);
    }
    __syncthreads();

    // Each warp owns a quarter of the tile's blocks, as the window kernel owns a quarter of its chunk, so no
    // barrier is paid inside the block loop.  A warp with an empty quarter falls through every barrier.
    const int per = (blk_hi - blk_lo + warps - 1) / warps;
    const int wlo = blk_lo + warp * per;
    int whi = wlo + per;
    if (whi > blk_hi) whi = blk_hi;

    for (int rr = 0; rr < row_n; ++rr) {
        const int row = row_lo + rr;
        // This row's four query heads to shared once a CTA, then to registers once a warp, exactly as the
        // window kernel does, so the register values and the rotation are the control's.
        const float* qr = q + (size_t) row * (size_t) kQsaHeads * (size_t) kQsaDim;
        for (int t = tid; t < kQsaHeads * kQsaDim; t += (int) blockDim.x) qsh[t] = qr[t];
        __syncthreads();
        float q0[kQsaHeads], q1[kQsaHeads], q2[kQsaHeads], q3[kQsaHeads];
        for (int h = 0; h < kQsaHeads; ++h) {
            const float* qh = qsh + (size_t) h * (size_t) kQsaDim;
            q0[h] = qh[lane];
            q1[h] = qh[lane + 32];
            q2[h] = qh[lane + 64];
            q3[h] = qh[lane + 96];
        }
        if (rot) {
            for (int h = 0; h < kQsaHeads; ++h) {
                float v[4] = {q0[h], q1[h], q2[h], q3[h]};
                hyper::fwht_head_warp<4>(v, kQsaDim);
                q0[h] = v[0];
                q1[h] = v[1];
                q2[h] = v[2];
                q3[h] = v[3];
            }
        }
        float* out = score + (size_t) row * (size_t) score_stride;
        const int nc = int(((At ? p[0] : pos0) + row + 1) / kQsaRatio);
        for (int b = wlo; b < whi; ++b) {
            if (b >= nc) {   // a block this row has not completed: the sentinel the selector expects
                if (lane == 0) out[b] = -INFINITY;
                continue;
            }
            // The staged fp32 tile holds the same numbers qsa_packed_elem returned a block at a time.
            const float* kt = kst + (size_t) (b - blk_lo) * (size_t) kQsaDim;
            const float k0 = kt[lane], k1 = kt[lane + 32], k2 = kt[lane + 64], k3 = kt[lane + 96];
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
        __syncthreads();   // before the next row rewrites qsh
    }
}

// A prompt's kernel, the f16 warp kernel with a packed key load.
template <bool At, int Fmt>
__global__ void qsa_score_packed_warp_kernel(const float* __restrict__ q, const uint8_t* __restrict__ pooled,
                                             float* __restrict__ score, int score_stride, int rows, long long pos0,
                                             int n_blocks, float scale, int chunk, const long long* __restrict__ p,
                                             bool rot) {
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
    if (rot) {
        for (int h = 0; h < kQsaHeads; ++h) {
            float v[4] = {q0[h], q1[h], q2[h], q3[h]};
            hyper::fwht_head_warp<4>(v, kQsaDim);
            q0[h] = v[0];
            q1[h] = v[1];
            q2[h] = v[2];
            q3[h] = v[3];
        }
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

// ---------------------------------------------------------------------------------- tensor-core score arm
// HYPER_QWEN4_IDX_TC: the same rectified head score as a 16x16 tiled GEMM.  Per head, the 16-row query tile
// (fp16) multiplies the 16-block key tile (fp16, staged transposed) on the mma unit with fp32 accumulate; the
// per-head dot is then ReLU'd, summed in head order and scaled, exactly the control's rule.
//
// This is NOT bit-identical to the control.  The control rounds each product before its ordered sum
// (__fmul_rn/__fadd_rn, then shfl steps 16..1); the mma unit rounds once a product and sums in the hardware
// k-tree with fp32 accumulates.  A score differs by ~1e-3 relative, so the top-512 set is identical unless two
// blocks are within that band; the arm is off by default and the ordering difference is stated, not silent.
constexpr int kQsaTcTile = 16;          ///< rows and blocks in one mma tile
constexpr int kQsaTcBlocksPerCta = 256; ///< blocks a CTA walks, so the query tile's rotate is amortised

template <int Fmt>
__global__ void qsa_score_tc_kernel(const float* __restrict__ q, const uint8_t* __restrict__ pooled,
                                    float* __restrict__ score, int score_stride, int rows, long long pos0,
                                    int n_blocks, float scale, int chunk, const long long* __restrict__ p,
                                    bool rot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int row_lo = blockIdx.y * kQsaTcTile;
    if (row_lo >= rows) return;
    const int row_hi = min(row_lo + kQsaTcTile, rows);
    const int blk_lo = blockIdx.x * chunk;
    if (blk_lo >= n_blocks) return;
    int blk_hi = blk_lo + chunk;
    if (blk_hi > n_blocks) blk_hi = n_blocks;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(32) __half qh[kQsaTcTile * kQsaHeads * kQsaDim];  // rotated query tile, one warp a head
    __shared__ __align__(32) __half kt[kQsaDim * kQsaTcTile];             // key tile, dim-major for B
    __shared__ __align__(32) float rel[kQsaHeads][kQsaTcTile][kQsaTcTile];

    // Each warp rotates its own head of the tile in registers (no barrier), then writes it as fp16.
    for (int rr = 0; rr < kQsaTcTile; ++rr) {
        const int row = row_lo + rr;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (row < row_hi) {
            const float* qr = q + ((size_t) row * (size_t) kQsaHeads + (size_t) warp) * (size_t) kQsaDim;
            v[0] = qr[lane];
            v[1] = qr[lane + 32];
            v[2] = qr[lane + 64];
            v[3] = qr[lane + 96];
            if (rot) {
                float r[4] = {v[0], v[1], v[2], v[3]};
                hyper::fwht_head_warp<4>(r, kQsaDim);
                v[0] = r[0];
                v[1] = r[1];
                v[2] = r[2];
                v[3] = r[3];
            }
        }
        __half* dst = qh + ((size_t) rr * kQsaHeads + (size_t) warp) * kQsaDim;
        dst[lane] = __float2half(v[0]);
        dst[lane + 32] = __float2half(v[1]);
        dst[lane + 64] = __float2half(v[2]);
        dst[lane + 96] = __float2half(v[3]);
    }
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, kQsaTcTile, kQsaTcTile, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, kQsaTcTile, kQsaTcTile, 16, __half, wmma::row_major> bf;
    wmma::fragment<wmma::accumulator, kQsaTcTile, kQsaTcTile, 16, float> cf;

    for (int bt = blk_lo; bt < blk_hi; bt += kQsaTcTile) {
        const int b_hi = min(bt + kQsaTcTile, blk_hi);
        // Stage this tile's keys, dequantised to fp16, transposed: kt[d * 16 + j].
        for (int t = tid; t < kQsaTcTile * kQsaDim; t += blockDim.x) {
            const int j = t / kQsaDim, d = t - j * kQsaDim;
            const int b = bt + j;
            kt[d * kQsaTcTile + j] =
                b < b_hi
                    ? __float2half(qsa_packed_elem<Fmt>(pooled + (size_t) b * (size_t) qsa_packed_key_bytes<Fmt>(), d))
                    : __float2half(0.f);
        }
        __syncthreads();
        wmma::fill_fragment(cf, 0.f);
        for (int k = 0; k < kQsaDim; k += 16) {
            // Head `warp`'s A tile: 16 rows x 16 dims starting at k.
            wmma::load_matrix_sync(af, qh + (size_t) warp * kQsaDim + k, kQsaHeads * kQsaDim);
            wmma::load_matrix_sync(bf, kt + (size_t) k * kQsaTcTile, kQsaTcTile);
            wmma::mma_sync(cf, af, bf, cf);
        }
        wmma::store_matrix_sync(&rel[warp][0][0], cf, kQsaTcTile, wmma::mem_row_major);
        __syncthreads();
        // ReLU a head (in place), sum in head order, scale, and write only real blocks of real rows.
        for (int t = tid; t < kQsaTcTile * kQsaTcTile; t += blockDim.x) {
            const int rr = t / kQsaTcTile, j = t - rr * kQsaTcTile;
            const int row = row_lo + rr, b = bt + j;
            if (row >= row_hi || b >= b_hi) continue;
            const long long pos = (p ? p[0] : pos0) + row;
            const int nc = int((pos + 1) / kQsaRatio);
            float* out = score + (size_t) row * (size_t) score_stride;
            if (b >= nc) {
                out[b] = -INFINITY;
                continue;
            }
            float acc = 0.f;
            for (int h = 0; h < kQsaHeads; ++h) {
                const float s = rel[h][rr][j];
                acc += s > 0.f ? s : 0.f;
            }
            out[b] = acc * scale;
        }
        __syncthreads();
    }
#endif
}

// The score grid's block chunks.  A chunk holds enough blocks to pay for its shared query load, and the
// chunk count is the number that fills the SMs the window's rows do not already take.  The probe is cached
// a device, as the selector's is; the engine calls scoring from one thread.

constexpr int kQsaScoreChunks = 32;     ///< a row is never split wider than this
constexpr int kQsaScoreChunkMin = 64;   ///< blocks a chunk; below this the extra query loads cost more
constexpr int kQsaWindowRows = 8;       ///< the widest decode window the one-row-a-CTA kernel takes

// The two arm flags, read once.  qsa_score_arm() is the single place that maps a flag and a row count to a
// kernel, so a test pins the arm the engine really runs.
int qsa_score_mode() {
    static const int mode = [] {
        const char* v = std::getenv("HYPER_QWEN4_QSA_SPLIT");
        return v == nullptr ? -1 : std::atoi(v);
    }();
    return mode;
}

bool qsa_score_row_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_QSA_ROWSCORE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

// The tensor-core arm: HYPER_QWEN4_IDX_TC read once, off by default (unset or 0 is the control).  The test hook
// forces it so one process can compare both orderings; the engine keeps the hook at -1 and follows the env.
int g_tc_mode = -1;      ///< -1 follows HYPER_QWEN4_IDX_TC, 0 control, 1 tensor core (the test hook)
bool g_tc_env_on = false;
bool g_tc_env_read = false;
int g_tc_last_path = 0;

int g_score_dev = -1;
int g_score_sms = 0;

void qsa_tc_read_env() {
    if (g_tc_env_read) return;
    g_tc_env_read = true;
    const char* v = std::getenv("HYPER_QWEN4_IDX_TC");
    g_tc_env_on = v != nullptr && std::atoi(v) != 0;
}

// Slice C-3A: the score half of the long-context pair.  This file carries kernel A (the staged 32-block tile);
// the select half landed in select.cu (slice C-3B) and kQsaMultiKernels (qwen4_qsa.hpp) is true, so the pair is
// carried whole.  The two halves share the one arm name, and this constant is the score half's own gate: with the
// arm set, a decode window's scores take the staged tile, while a selection is asked by its own dispatch.
// Read once, like every other arm here.
constexpr bool kQsaScoreStaged = true;

bool qsa_score_stage_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_QSA_MULTI");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return kQsaScoreStaged && on;
}

}  // namespace

bool qsa_score_tc_arm() {
    qsa_tc_read_env();
    if (g_tc_mode >= 0) return g_tc_mode != 0;
    return g_tc_env_on;
}

bool qsa_score_tc_allowed(QsaCacheFmt fmt, int cc) {
    (void) fmt;   // every indexer format stages to fp16 the same way
    // qsa_tc is true only on sm_80 and up; an unknown or unlisted lane has no row and takes the control.
    return hyper::core::feature_on(hyper::core::Feature::qsa_tc, hyper::core::lane_rules(cc),
                                   hyper::core::TierFlags{});
}

void qsa_score_tc_force(int v) {
    qsa_tc_read_env();
    g_tc_mode = v;
}

int qsa_score_tc_last_path() { return g_tc_last_path; }

// HYPER_QWEN4_SCORE_KEYS: the prompt key-stationary arm, read once and off by default.  1 takes the packed
// key-stationary kernel for a prompt (more than a decode window) and falls back to today's kernel for every
// other shape; unset or 0 is today's kernel.  Exposed so a test can pin the arm the engine really runs.
bool qsa_score_keys_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_SCORE_KEYS");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// Linked by select.cu's qsa_select_rows_prepare() to warm the score probe before a graph is captured.
void qsa_score_probe(int dev) {
    if (dev == g_score_dev) return;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms < 1) sms = 1;
    g_score_sms = sms;
    g_score_dev = dev;
}

void qsa_score_gpu(const float* q_heads, const float* pooled, float* score, int score_stride, int rows,
                   int64_t pos0, int n_blocks, float scale, void* stream) {
    if (rows <= 0 || n_blocks <= 0) return;
    qsa_score_kernel<<<dim3(n_blocks, rows), kQsaDim, 0, (cudaStream_t) stream>>>(
        q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale);
}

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
    const bool rot = idx_rotate(QsaCacheFmt::kF16);
    // Arms: see qsa_score_arm() and qwen4_qsa.hpp.  HYPER_QWEN4_QSA_SPLIT picks the row kernel
    // (0 one CTA a row, 1 key-stationary, unset the warp and window kernels); HYPER_QWEN4_QSA_ROWSCORE=0 keeps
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
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at, rot);
        else
            qsa_score_f16_window_kernel<false><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr, rot);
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
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at, rot);
        else
            qsa_score_f16_warp_kernel<false><<<grid, (unsigned) (warps * 32), 0, (cudaStream_t) stream>>>(
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr, rot);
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
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at, rot);
        else
            qsa_score_f16_keystat_kernel<false><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(
                q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr, rot);
        return;
    }
    // The row kernel, shared tree: one launch for the whole window, grid.y splits each row's blocks, grid.x is
    // the window's rows.  One CTA a row (HYPER_QWEN4_QSA_SPLIT=0) keeps the whole row in its single CTA.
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
            q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at, rot);
    else
        qsa_score_f16_kernel<false><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(
            q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr, rot);
}

void qsa_score_fmt(const float* q_heads, const void* pooled, float* score, int score_stride, int rows,
                   int64_t pos0, int n_blocks, float scale, void* stream, const long long* at, QsaCacheFmt fmt) {
    if (fmt == QsaCacheFmt::kF16) {
        g_tc_last_path = 0;   // f16 forwards to the control; the arm is packed-only today
        qsa_score_f16(q_heads, (const uint16_t*) pooled, score, score_stride, rows, pos0, n_blocks, scale, stream, at);
        return;
    }
    if (rows <= 0 || n_blocks <= 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    qsa_score_probe(dev);
    const bool rot = idx_rotate(fmt);
    const cudaStream_t s = (cudaStream_t) stream;
    // HYPER_QWEN4_IDX_TC: the tensor-core score, off by default.  It keeps the exact selection rule (top-k,
    // tie-break, tail, the -INFINITY sentinel) but sums a head's dot in the mma unit's order, so a score band of
    // ~1e-3 relative is the stated tolerance, not a silent reorder.  It is only taken for more than a decode
    // window on sm_80 or newer; otherwise this falls through to the control below with no cost.
    if (qsa_score_tc_arm()) {
        const int cc = hyper::core::device_cc_inline(dev);   // -1 when the runtime cannot describe the card: no row, control
        if (rows > kQsaWindowRows && qsa_score_tc_allowed(fmt, cc)) {
            const int chunks = std::max(1, std::min(kQsaScoreChunks, (2 * g_score_sms + rows - 1) / rows));
            int chunk = (n_blocks + chunks - 1) / chunks;
            if (chunk < kQsaTcBlocksPerCta) chunk = kQsaTcBlocksPerCta;
            const int grid_x = (n_blocks + chunk - 1) / chunk;
            const dim3 grid((unsigned) grid_x, (unsigned) ((rows + kQsaTcTile - 1) / kQsaTcTile));
            // The arm is a diagnostic.  It is timed and logged on the first armed call of a shape only, so the
            // line exists without a synchronise on every later call; a recorded graph is never timed (an event
            // inside a capture is illegal) and logs ms=-1.
            static int logged_rows = -1;
            static int logged_blocks = -1;
            const bool announce = at == nullptr && (rows != logged_rows || n_blocks != logged_blocks);
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            float ms = -1.f;
            if (announce) {
                logged_rows = rows;
                logged_blocks = n_blocks;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                cudaEventRecord(e0, s);
            }
            if (fmt == QsaCacheFmt::kQ8_0) {
                qsa_score_tc_kernel<kQsaPackedQ8><<<grid, 128, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at, rot);
            } else {
                qsa_score_tc_kernel<kQsaPackedQ4><<<grid, 128, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at, rot);
            }
            g_tc_last_path = 1;
            if (announce) {
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms, e0, e1);
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
                // One line the next run can read: chosen path, rows, blocks scored, the launch's ms.
                std::fprintf(stderr,
                             "hyper: qwen4 indexer score: path=tc rows=%d blocks=%d grid=(%d,%d) ms=%.3f fmt=%s\n",
                             rows, n_blocks, grid_x, (rows + kQsaTcTile - 1) / kQsaTcTile, ms,
                             qsa_cache_fmt_name(fmt));
            }
            return;
        }
    }
    g_tc_last_path = 0;
    // HYPER_QWEN4_SCORE_KEYS: a prompt chunk's keys are read once a row tile instead of once a row.  The
    // shape it serves is the packed prompt path (rows > kQsaWindowRows, any packed fmt).  Beyond the arm,
    // a call whose pooled keys no longer fit L2 takes it by construction: at 65536 blocks a q4_0 pool is
    // 4.7 MiB a layer (more for q8_0), past this card's L2, so the warp kernel's per-row re-reads are DRAM
    // traffic - 212 GB a 1024-row chunk at 512k against the tile's 26.5 GB (the kernel's own note above).
    // The scores are bit-identical (same per-dot order), so the long-context gate moves no answer; an
    // explicit HYPER_QWEN4_SCORE_KEYS=0 still forces the warp kernel at any length, for the A/B control.
    static const bool score_keys_forced_off = [] {
        const char* v = std::getenv("HYPER_QWEN4_SCORE_KEYS");
        return v != nullptr && v[0] == '0' && v[1] == '\0';
    }();
    if (rows > kQsaWindowRows && !score_keys_forced_off &&
        (qsa_score_keys_arm() || n_blocks >= 65536)) {
        const int tiles = (rows + kQsaScoreRowTile - 1) / kQsaScoreRowTile;
        int chunks = (2 * g_score_sms + tiles - 1) / tiles;
        if (chunks < 1) chunks = 1;
        if (chunks > kQsaScoreChunks) chunks = kQsaScoreChunks;
        if (chunks > n_blocks) chunks = n_blocks;
        int chunk = (n_blocks + chunks - 1) / chunks;
        if (chunk < kQsaScoreChunkMin) chunk = kQsaScoreChunkMin;
        const int grid_x = (n_blocks + chunk - 1) / chunk;
        const dim3 grid((unsigned) grid_x, (unsigned) tiles);
        if (fmt == QsaCacheFmt::kQ8_0) {
            if (at) qsa_score_packed_keystat_kernel<true, kQsaPackedQ8><<<grid, kQsaDim, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at, rot);
            else qsa_score_packed_keystat_kernel<false, kQsaPackedQ8><<<grid, kQsaDim, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr, rot);
        } else {
            if (at) qsa_score_packed_keystat_kernel<true, kQsaPackedQ4><<<grid, kQsaDim, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at, rot);
            else qsa_score_packed_keystat_kernel<false, kQsaPackedQ4><<<grid, kQsaDim, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr, rot);
        }
        return;
    }
    // Slice C-3A: a decode window's scores take the staged 32-block tile when the long arm is set.  The gate
    // admits rows 1..8 and a packed format only; every other shape, and the arm off, falls through to today's
    // window or warp kernel unchanged.  The tensor-core and key-stationary arms are asked first, so their own
    // shapes keep their own kernels.
    if (rows <= kQsaWindowRows && qsa_score_stage_arm()) {
        const int tiles = (n_blocks + kQsaStageBlocks - 1) / kQsaStageBlocks;
        const int row_tiles = (rows + kQsaStageRows - 1) / kQsaStageRows;
        const dim3 grid((unsigned) tiles, (unsigned) row_tiles);
        if (at) {
            if (fmt == QsaCacheFmt::kQ8_0)
                qsa_score_packed_stage_kernel<true, kQsaPackedQ8><<<grid, kQsaDim, 0, s>>>(
                    q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks,
                    scale, rot, at);
            else
                qsa_score_packed_stage_kernel<true, kQsaPackedQ4><<<grid, kQsaDim, 0, s>>>(
                    q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks,
                    scale, rot, at);
        } else {
            if (fmt == QsaCacheFmt::kQ8_0)
                qsa_score_packed_stage_kernel<false, kQsaPackedQ8><<<grid, kQsaDim, 0, s>>>(
                    q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks,
                    scale, rot, nullptr);
            else
                qsa_score_packed_stage_kernel<false, kQsaPackedQ4><<<grid, kQsaDim, 0, s>>>(
                    q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks,
                    scale, rot, nullptr);
        }
        return;
    }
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
            if (at) qsa_score_packed_window_kernel<true, kQsaPackedQ8><<<grid, kQsaDim, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at, rot);
            else qsa_score_packed_window_kernel<false, kQsaPackedQ8><<<grid, kQsaDim, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr, rot);
        } else {
            if (at) qsa_score_packed_window_kernel<true, kQsaPackedQ4><<<grid, kQsaDim, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at, rot);
            else qsa_score_packed_window_kernel<false, kQsaPackedQ4><<<grid, kQsaDim, 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr, rot);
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
        if (at) qsa_score_packed_warp_kernel<true, kQsaPackedQ8><<<grid, (unsigned) (warps * 32), 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at, rot);
        else qsa_score_packed_warp_kernel<false, kQsaPackedQ8><<<grid, (unsigned) (warps * 32), 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr, rot);
    } else {
        if (at) qsa_score_packed_warp_kernel<true, kQsaPackedQ4><<<grid, (unsigned) (warps * 32), 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, at, rot);
        else qsa_score_packed_warp_kernel<false, kQsaPackedQ4><<<grid, (unsigned) (warps * 32), 0, s>>>(q_heads, (const uint8_t*) pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale, chunk, nullptr, rot);
    }
}

}  // namespace hyper::qwen4
