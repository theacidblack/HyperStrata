// src/hyper/arch/qwen4/gdn/qwen4_gdn.cu - see qwen4_gdn.hpp.
//
// One block a value head.  Thirty-two warps: a warp owns four of the head's 128 state columns, a lane holds four
// key dimensions of each, so the head's whole state lives in registers and a token reads no state.
//
// Each token is three phases with two barriers: the convolution's four taps for this head's 256 q|k channels and
// its 128 v channels, the decay and the share; then the delta rule of the warp's four columns; then the output's
// rms norm, its weights and sigmoid(z), with the output gate fused in place of the two elementwise passes the
// three-call sequence needs after gdn_step().
//
// The sums are the same terms in the same order as gdn_state_reg_kernel<4>'s (the kernel gdn_step() picks for a
// 128-wide head), with __fmaf_rn / __fmul_rn where that kernel has them.  The convolution is the same four-tap
// sum conv4_silu_rows_kernel writes, gathered from the token rows instead of walked.
//
// Two bodies of that arithmetic, both one launch a call:
//
//   gdn_fused_kernel  a loop over rows, double-buffered shared tiles by row parity, the state tails recomputed
//                     from `proj` and `past` at the end of the call.  Any row count.
//   gdn_1row_kernel   rows == 1.  No row loop, single shared tiles, and the three convolution taps a channel
//                     kept in registers for the call's own state-tail write, so the tail reads nothing.  A
//                     decode call is one row, and that is the only caller.
//
// The two bodies compute the same numbers bit for bit: the same expressions, the same operand order, the same
// reductions.
#include "qwen4_gdn.hpp"
#include "model/qwen4_math.hpp"

#include "kernels/native/native_mmvq.hpp"
#include "kernels/misc/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace hyper::qwen4 {
namespace {

constexpr int kDim = 128;         // Qwen4's head width; a warp's four columns and four key values a lane
constexpr int kPer = kDim / 32;   // key dimensions a lane holds of a column
constexpr int kWarps = 32;        // a warp's four columns: 32 warps cover the head's 128
constexpr int kCols = kDim / kWarps;
constexpr int kThreads = kWarps * 32;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// The convolution's input `back` taps before `row`: the row itself for back 0, the state's own where the call has
// fewer rows than that (conv4_silu_rows_kernel's in()).
__device__ __forceinline__ float conv_in(const float* __restrict__ x, const float* __restrict__ st, int channel,
                                         int conv_dim, int row, int back) {
    const int r = row - back;
    return r >= 0 ? x[size_t(r) * conv_dim + channel] : st[row - back + 3];
}

// Where the state as it is after `row` goes, or null when `row` leaves none (snap_of()).
__device__ __forceinline__ int snap_slot(unsigned snaps, int row) {
    return row < 32 && (snaps >> row & 1u) ? __popc(snaps & ((1u << row) - 1u)) : -1;
}

// S4c (RAW/ref/qwen4-upstream-2026-12-10/verify-s4-device-tables-design.md section 4): when the caller hands a
// device row table (4xuint64 a row: word2 = snap_offset, the step_snap_ slot; word3 bit 0 = the row's snap bit),
// the row names its own slot instead of deriving it from the call-level bitmask.  Null rows keep `snaps` and its
// cumulative slot, which is today's path to the bit.
__device__ __forceinline__ int snap_row_slot(const uint64_t* rows, int row0, unsigned snaps, int row) {
    if (rows != nullptr) {
        const uint64_t* w = rows + 4 * size_t(row0 + row);
        return (w[3] & 1ull) != 0 ? int((int64_t) w[2]) : -1;
    }
    return snap_slot(snaps, row);
}

__global__ void __launch_bounds__(kThreads)
gdn_fused_kernel(const float* __restrict__ proj, float* __restrict__ past, const float* __restrict__ conv_w,
                 const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ dt,
                 const float* __restrict__ a, float* __restrict__ s, const float* __restrict__ z,
                 const float* __restrict__ o_norm, float* __restrict__ out, int n_head, int k_heads, int rows,
                 float norm_eps, float* __restrict__ conv_snap, float* __restrict__ state_snap, size_t stride,
                 unsigned snaps, const uint64_t* __restrict__ snap_rows, int snap_row0) {
    // Double-buffered by row parity: a row's output phase reads its own copy while the next row's first phase
    // fills the other, so the trailing barrier between rows is not needed.  The math is untouched.
    __shared__ float shq[2][kDim], shk[2][kDim], shv[2][kDim], shg[2][kDim], sho[2][kDim];
    __shared__ float decay_s[2], share_s[2];

    const int h = blockIdx.x, hk = h % k_heads;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int conv_dim = 2 * k_heads * kDim + n_head * kDim;
    const int d_inner = n_head * kDim;
    const size_t keys = size_t(kDim) * k_heads;
    const float dth = dt[h], ah = a[h];
    const float inv_dim = 1.0f / sqrtf(float(kDim));
    const int j0 = warp * kCols;

    // The warp's four columns of the head's state, four key values a lane: s[(h*dim + j)*dim + lane + 32*k].
    float c[kCols][kPer];
#pragma unroll
    for (int q = 0; q < kCols; ++q)
#pragma unroll
        for (int k = 0; k < kPer; ++k)
            c[q][k] = s[(size_t(h) * kDim + j0 + q) * kDim + lane + 32 * k];

    for (int row = 0; row < rows; ++row) {
        const int pp = row & 1;
        // One thread a convolution channel of this head: all of its 256 q|k channels and its 128 v channels.
        if (t < 3 * kDim) {
            const int which = t / kDim, i = t - which * kDim;
            int ch;
            float* dst;
            if (which == 0) {
                ch = hk * kDim + i;
                dst = shq[pp];
            } else if (which == 1) {
                ch = int(keys) + hk * kDim + i;
                dst = shk[pp];
            } else {
                ch = int(2 * keys) + h * kDim + i;
                dst = shv[pp];
            }
            const float* wc = conv_w + 4 * size_t(ch);
            const float* st = past + 3 * size_t(ch);
            const float s0 = conv_in(proj, st, ch, conv_dim, row, 3);
            const float s1 = conv_in(proj, st, ch, conv_dim, row, 2);
            const float s2 = conv_in(proj, st, ch, conv_dim, row, 1);
            const float v = proj[size_t(row) * conv_dim + ch];
            const float y = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v * wc[3];
            dst[i] = y * sigmoid(y);
            // A q or k channel is the same in the two blocks that share its key head: one of them records it.
            const int slot = conv_snap && (which == 2 || h < k_heads) ? snap_row_slot(snap_rows, snap_row0, snaps, row) : -1;
            if (slot >= 0) {
                float* m = conv_snap + size_t(slot) * stride + 3 * size_t(ch);
                m[0] = conv_in(proj, st, ch, conv_dim, row, 2);
                m[1] = conv_in(proj, st, ch, conv_dim, row, 1);
                m[2] = proj[size_t(row) * conv_dim + ch];
            }
        }
        if (t < kDim) shg[pp][t] = z[size_t(row) * d_inner + h * kDim + t];
        if (t == 0) {
            const float g = alpha[size_t(row) * n_head + h] + dth;
            decay_s[pp] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * ah);
            share_s[pp] = sigmoid(beta[size_t(row) * n_head + h]);
        }
        __syncthreads();

        // The head's normed q and k, every warp from the same shared values.  The sum is gdn_norm_kernel's block
        // sum to the bit: a warp sum over each quarter of the head's 128 values, then the four partials in order.
        const float decay = decay_s[pp], share = share_s[pp];
        float pq[4], pk[4], qa[kPer], ka[kPer];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            pq[g] = warp_sum(shq[pp][32 * g + lane] * shq[pp][32 * g + lane]);
            pk[g] = warp_sum(shk[pp][32 * g + lane] * shk[pp][32 * g + lane]);
        }
        const float qs = ((pq[0] + pq[1]) + pq[2]) + pq[3];
        const float ks = ((pk[0] + pk[1]) + pk[2]) + pk[3];
        const float qn = sqrtf(qs + norm_eps);
        const float kn = sqrtf(ks + norm_eps);
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            qa[k] = shq[pp][lane + 32 * k] / qn * inv_dim;
            ka[k] = shk[pp][lane + 32 * k] / kn;
        }

        // The warp's four columns of the delta rule: S <- decay*S + k*(v - decay*k.S)*share, o = S.q.
        const int slot = state_snap ? snap_row_slot(snap_rows, snap_row0, snaps, row) : -1;
#pragma unroll
        for (int q = 0; q < kCols; ++q) {
            const float v = shv[pp][j0 + q];
            float sk = 0.0f;
#pragma unroll
            for (int k = 0; k < kPer; ++k) sk = __fmaf_rn(__fmul_rn(decay, c[q][k]), ka[k], sk);
            sk = warp_sum(sk);
            const float d = __fmul_rn(__fsub_rn(v, sk), share);
            float* m = slot >= 0 ? state_snap + size_t(slot) * stride + (size_t(h) * kDim + j0 + q) * kDim : nullptr;
            float o = 0.0f;
#pragma unroll
            for (int k = 0; k < kPer; ++k) {
                const float n = __fmaf_rn(decay, c[q][k], __fmul_rn(ka[k], d));
                c[q][k] = n;
                if (m) m[lane + 32 * k] = n;
                o = __fmaf_rn(n, qa[k], o);
            }
            o = warp_sum(o);
            if (lane == 0) sho[pp][j0 + q] = o;
        }
        __syncthreads();

        // The output's rms norm, its weights and the file's gate: sigmoid(z), with gdn_step()'s silu(1) divided
        // out by the axpy.  The norm's sum is gdn_out_kernel's block sum in the same order.
        float po[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) po[g] = warp_sum(sho[pp][32 * g + lane] * sho[pp][32 * g + lane]);
        const float os = ((po[0] + po[1]) + po[2]) + po[3];
        if (t < kDim) {
            float v = sho[pp][t] / sqrtf(os / float(kDim) + norm_eps) * o_norm[t] * (1.0f * sigmoid(1.0f));
            v = v * (1.0f / kSiluOne);
            out[size_t(row) * d_inner + h * kDim + t] = v * sigmoid(shg[pp][t]);
        }
        // No barrier here: the next row writes the other parity of every buffer this phase reads.
    }

#pragma unroll
    for (int q = 0; q < kCols; ++q)
#pragma unroll
        for (int k = 0; k < kPer; ++k)
            s[(size_t(h) * kDim + j0 + q) * kDim + lane + 32 * k] = c[q][k];

    // The state after the call: the last three inputs, the state's own where the call has fewer (conv4_state_kernel).
    if (t < 3 * kDim) {
        const int which = t / kDim, i = t - which * kDim;
        int ch;
        if (which == 0) ch = hk * kDim + i;
        else if (which == 1) ch = int(keys) + hk * kDim + i;
        else ch = int(2 * keys) + h * kDim + i;
        if (which == 2 || h < k_heads) {   // q and k are recorded once, by the block that owns the key head
            float* st = past + 3 * size_t(ch);
            const float a0 = conv_in(proj, st, ch, conv_dim, rows, 3);
            const float a1 = conv_in(proj, st, ch, conv_dim, rows, 2);
            const float a2 = conv_in(proj, st, ch, conv_dim, rows, 1);
            st[0] = a0;
            st[1] = a1;
            st[2] = a2;
        }
    }
}

// One row.  The same three phases, with what one row makes constant taken out: no row loop, one shared tile of
// each buffer instead of two, the snapshot slot and the head's decay and share computed once, and the channel's
// three taps kept in registers so the state tail at the end of the call writes them without reading `proj` or
// `past` again.  Same expressions, same operand order, same reductions as gdn_fused_kernel's single-row pass.
__global__ void __launch_bounds__(kThreads)
gdn_1row_kernel(const float* __restrict__ proj, float* __restrict__ past, const float* __restrict__ conv_w,
                const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ dt,
                const float* __restrict__ a, float* __restrict__ s, const float* __restrict__ z,
                const float* __restrict__ o_norm, float* __restrict__ out, int n_head, int k_heads,
                float norm_eps, float* __restrict__ conv_snap, float* __restrict__ state_snap, size_t stride,
                unsigned snaps, const uint64_t* __restrict__ snap_rows, int snap_row0) {
    __shared__ float shq[kDim], shk[kDim], shv[kDim], shg[kDim], sho[kDim];
    __shared__ float decay_s, share_s;

    const int h = blockIdx.x, hk = h % k_heads;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const size_t keys = size_t(kDim) * k_heads;
    const float dth = dt[h], ah = a[h];
    const float inv_dim = 1.0f / sqrtf(float(kDim));
    const int j0 = warp * kCols;
    // S4c: this call is one row, so its snapshot slot comes from row `snap_row0` of the table, or from bit 0.
    const int slot0 = snap_row_slot(snap_rows, snap_row0, snaps, 0);

    // The warp's four columns of the head's state, four key values a lane: s[(h*dim + j)*dim + lane + 32*k].
    float c[kCols][kPer];
#pragma unroll
    for (int q = 0; q < kCols; ++q)
#pragma unroll
        for (int k = 0; k < kPer; ++k)
            c[q][k] = s[(size_t(h) * kDim + j0 + q) * kDim + lane + 32 * k];

    // This thread's convolution channel (t < 3*dim) and the three taps the call's state write needs.  The taps
    // are exactly what conv4_state_kernel would read back: the last three inputs before the next token.
    int ch = 0, which = 0;
    float tap1 = 0.0f, tap2 = 0.0f, tapv = 0.0f;

    // One thread a convolution channel of this head: all of its 256 q|k channels and its 128 v channels.
    if (t < 3 * kDim) {
        which = t / kDim;
        const int i = t - which * kDim;
        float* dst;
        if (which == 0) {
            ch = hk * kDim + i;
            dst = shq;
        } else if (which == 1) {
            ch = int(keys) + hk * kDim + i;
            dst = shk;
        } else {
            ch = int(2 * keys) + h * kDim + i;
            dst = shv;
        }
        const float* wc = conv_w + 4 * size_t(ch);
        const float* st = past + 3 * size_t(ch);
        const float s0 = st[0];
        const float s1 = st[1];
        const float s2 = st[2];
        const float v = proj[ch];
        const float y = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v * wc[3];
        dst[i] = y * sigmoid(y);
        tap1 = s1;
        tap2 = s2;
        tapv = v;
        // A q or k channel is the same in the two blocks that share its key head: one of them records it.
        // Row 0's snapshot goes to its table slot when its bit is set (snap_row_slot(); slot 0 without a table).
        if (conv_snap && (which == 2 || h < k_heads) && slot0 >= 0) {
            float* m = conv_snap + size_t(slot0) * stride + 3 * size_t(ch);
            m[0] = s1;
            m[1] = s2;
            m[2] = v;
        }
    }
    if (t < kDim) shg[t] = z[h * kDim + t];
    if (t == 0) {
        const float g = alpha[h] + dth;
        decay_s = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * ah);
        share_s = sigmoid(beta[h]);
    }
    __syncthreads();

    // The head's normed q and k, every warp from the same shared values.  The sum is gdn_norm_kernel's block
    // sum to the bit: a warp sum over each quarter of the head's 128 values, then the four partials in order.
    const float decay = decay_s, share = share_s;
    float pq[4], pk[4], qa[kPer], ka[kPer];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        pq[g] = warp_sum(shq[32 * g + lane] * shq[32 * g + lane]);
        pk[g] = warp_sum(shk[32 * g + lane] * shk[32 * g + lane]);
    }
    const float qs = ((pq[0] + pq[1]) + pq[2]) + pq[3];
    const float ks = ((pk[0] + pk[1]) + pk[2]) + pk[3];
    const float qn = sqrtf(qs + norm_eps);
    const float kn = sqrtf(ks + norm_eps);
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        qa[k] = shq[lane + 32 * k] / qn * inv_dim;
        ka[k] = shk[lane + 32 * k] / kn;
    }

    // The warp's four columns of the delta rule: S <- decay*S + k*(v - decay*k.S)*share, o = S.q.  The state
    // snapshot for row 0 is slot 0; when the caller hands `s` itself as that slot (the same base and a stride of
    // the whole state) the store would repeat the one below, so it is skipped.
    const bool snap_is_state = state_snap == s && stride == size_t(n_head) * kDim * kDim;
    float* snap_base = state_snap != nullptr && slot0 >= 0 && !snap_is_state ? state_snap + size_t(slot0) * stride : nullptr;
#pragma unroll
    for (int q = 0; q < kCols; ++q) {
        const float v = shv[j0 + q];
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < kPer; ++k) sk = __fmaf_rn(__fmul_rn(decay, c[q][k]), ka[k], sk);
        sk = warp_sum(sk);
        const float d = __fmul_rn(__fsub_rn(v, sk), share);
        float* m = snap_base ? snap_base + (size_t(h) * kDim + j0 + q) * kDim : nullptr;
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const float n = __fmaf_rn(decay, c[q][k], __fmul_rn(ka[k], d));
            c[q][k] = n;
            if (m) m[lane + 32 * k] = n;
            o = __fmaf_rn(n, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) sho[j0 + q] = o;
    }
    __syncthreads();

    // The output's rms norm, its weights and the file's gate: sigmoid(z), with gdn_step()'s silu(1) divided
    // out by the axpy.  The norm's sum is gdn_out_kernel's block sum in the same order.
    float po[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) po[g] = warp_sum(sho[32 * g + lane] * sho[32 * g + lane]);
    const float os = ((po[0] + po[1]) + po[2]) + po[3];
    if (t < kDim) {
        float v = sho[t] / sqrtf(os / float(kDim) + norm_eps) * o_norm[t] * (1.0f * sigmoid(1.0f));
        v = v * (1.0f / kSiluOne);
        out[h * kDim + t] = v * sigmoid(shg[t]);
    }

#pragma unroll
    for (int q = 0; q < kCols; ++q)
#pragma unroll
        for (int k = 0; k < kPer; ++k)
            s[(size_t(h) * kDim + j0 + q) * kDim + lane + 32 * k] = c[q][k];

    // The state after the call: the last three inputs, held from the convolution above (conv4_state_kernel).
    if (t < 3 * kDim && (which == 2 || h < k_heads)) {   // q and k are recorded once, by the owning key head
        float* st = past + 3 * size_t(ch);
        st[0] = tap1;
        st[1] = tap2;
        st[2] = tapv;
    }
}

// ============================ q|k|v and z, one launch ============================
//
// The decode step's two input products (attn_qkv_gate, 12288 rows, and ssm_a's gate z, 4096 rows) read the same
// token image and nothing lies between them, so they are two launches a block only because the several-matrix
// flash that beta|alpha takes (native_mmvq_slots) carries ONE n_out for all of its slots and these two widths
// differ, 12288 against 4096.  This is the layer head's own one-row tiling (kernels/misc/kernels.cu,
// q8_0_head_tile) over both matrices instead: blockIdx.x below blocks_a is q|k|v, at or above it is z, and a
// block is that kernel's block with a different base pointer.  Every output row is the head tile's - and so the
// one-row kernel's - to the bit: the same kbx from tid / 4, the same stride, the same two dp4a a block, the same
// cross-warp partials and the same warp tree.  A row's sum does not depend on how many rows a block walks, so
// this holds whatever HYPER_QWEN4_HEAD_TILE picks for the two-launch arm.
//
// One row only.  At n > 1 each of the caller's launches is native_mmvq's multi-column kernel and there is no
// two-width multi-column form, so this declines and the caller runs its two launches unchanged.
struct TileQ80Block {
    half d;
    int8_t qs[32];
};
struct TileQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(TileQ80Block) == 34 && alignof(TileQ80Block) == 2, "Q8_0 is 34 bytes per 32 values");
static_assert(sizeof(TileQ81Block) == 36 && alignof(TileQ81Block) == 4, "Q8_1 is 36 bytes per 32 values");

constexpr int kTileRows = 8;                                   // the layer head's default tile
constexpr int kTileWarps = 4;                                  // the block native_mmvq's one-column kernel runs
constexpr int kTileBpi = 2 * kTileWarps * 32 / 8;              // 32 activation blocks a step

// native_mmvq.cu's load_int_b2: the GGUF's 34-byte stride leaves a block's codes two-byte aligned, so a code word
// is two 16-bit loads and a little-endian combine.
__device__ __forceinline__ int tile_int2(const int8_t* p, int i32) {
    const auto* h = reinterpret_cast<const uint16_t*>(p);
    return int(h[2 * i32]) | (int(h[2 * i32 + 1]) << 16);
}

template<int ROWS>
__launch_bounds__(kTileWarps * 32, 4)
__global__ void gdn_qkv_z_kernel(const TileQ80Block* __restrict__ w_a, const TileQ80Block* __restrict__ w_b,
                                 const TileQ81Block* __restrict__ x, float* __restrict__ y_a,
                                 float* __restrict__ y_b, int n_in, int n_a, int n_b, int blocks_a) {
    const int tid = 32 * int(threadIdx.y) + int(threadIdx.x);
    const int gx = int(blockIdx.x);
    const bool on_a = gx < blocks_a;                    // q|k|v below, z above
    const TileQ80Block* w = on_a ? w_a : w_b;
    float* y = on_a ? y_a : y_b;
    const int n_out = on_a ? n_a : n_b;
    const int row0 = ROWS * (on_a ? gx : gx - blocks_a);
    const int bpr = n_in / 32;
    const int kqs = 2 * (tid % 4);
    float tmp[ROWS] = {};
    for (int kbx = tid / 4; kbx < bpr; kbx += kTileBpi) {
        const TileQ81Block* xb = x + kbx;               // the activation block: one read, ROWS uses
        const float d1 = __low2float(xb->ds);
        const int u0 = tile_int2(xb->qs, kqs);
        const int u1 = tile_int2(xb->qs, kqs + 1);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const TileQ80Block* wr = w + std::size_t(row0 + i) * bpr + kbx;
                int sumi = HYPER_DP4A(tile_int2(wr->qs, kqs), u0, 0);
                sumi = HYPER_DP4A(tile_int2(wr->qs, kqs + 1), u1, sumi);
                tmp[i] += (float) wr->d * d1 * (float) sumi;   // the same expression, in the same order
            }
        }
    }
    __shared__ float partial[kTileWarps - 1][ROWS][32];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < kTileWarps - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// HYPER_QWEN4_GDN_SLOTS, read once.  Unset or non-zero takes the one launch; 0 keeps the two launches, so an A/B
// can run both in one binary (qwen4_gdn_test holds them to the same numbers).
bool slots_config() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_GDN_SLOTS");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

// HYPER_QWEN4_GDN_FUSED, read once.  Unset or non-zero takes the one-row body; 0 keeps the row-loop kernel for
// every call, so an A/B can run both in one binary (qwen4_gdn_test holds them to the same numbers).
bool one_row_config() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_GDN_FUSED");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

void check_shape(int dim, int n_head, int k_heads) {
    if (dim != kDim) throw std::invalid_argument("gdn_fused: Qwen4's head width is 128");
    if (n_head < 1 || k_heads < 1) throw std::invalid_argument("gdn_fused: at least one head");
}

}  // namespace

bool gdn_one_row_on() { return one_row_config(); }

void gdn_fused_generic(const float* proj, float* past, const float* conv_w, const float* alpha, const float* beta,
                       const float* dt, const float* a, float* s, const float* z, const float* o_norm, float* out,
                       int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream, float* conv_snap,
                       float* state_snap, size_t stride, unsigned snaps) {
    check_shape(dim, n_head, k_heads);
    if (rows <= 0) return;
    gdn_fused_kernel<<<n_head, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        proj, past, conv_w, alpha, beta, dt, a, s, z, o_norm, out, n_head, k_heads, rows, norm_eps, conv_snap,
        state_snap, stride, snaps, nullptr, 0);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("gdn_fused: ") + cudaGetErrorString(e));
}

void gdn_fused(const float* proj, float* past, const float* conv_w, const float* alpha, const float* beta,
               const float* dt, const float* a, float* s, const float* z, const float* o_norm, float* out,
               int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream, float* conv_snap,
               float* state_snap, size_t stride, unsigned snaps) {
    check_shape(dim, n_head, k_heads);
    if (rows <= 0) return;
    if (!gdn_use_one_row(rows)) {
        gdn_fused_generic(proj, past, conv_w, alpha, beta, dt, a, s, z, o_norm, out, dim, n_head, k_heads, rows,
                          norm_eps, stream, conv_snap, state_snap, stride, snaps);
        return;
    }
    gdn_1row_kernel<<<n_head, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        proj, past, conv_w, alpha, beta, dt, a, s, z, o_norm, out, n_head, k_heads, norm_eps, conv_snap, state_snap,
        stride, snaps, nullptr, 0);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("gdn_fused: ") + cudaGetErrorString(e));
}

// S4c: the same step, with the per-row snapshot bit and slot read from the device row table (4xuint64 a row,
// word2 snap_offset, word3 bit 0) instead of the call-level `snaps`.  Null rows, or a call of no rows, is
// gdn_fused() exactly.  The table pointer is stable (dmalloc'd once, graphs.cpp) so a recording may bake it.
void gdn_fused_tab(const float* proj, float* past, const float* conv_w, const float* alpha, const float* beta,
                   const float* dt, const float* a, float* s, const float* z, const float* o_norm, float* out,
                   int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream, float* conv_snap,
                   float* state_snap, size_t stride, unsigned snaps, const void* snap_rows, int snap_row0) {
    if (snap_rows == nullptr) {
        gdn_fused(proj, past, conv_w, alpha, beta, dt, a, s, z, o_norm, out, dim, n_head, k_heads, rows, norm_eps,
                  stream, conv_snap, state_snap, stride, snaps);
        return;
    }
    check_shape(dim, n_head, k_heads);
    if (rows <= 0) return;
    const uint64_t* r = static_cast<const uint64_t*>(snap_rows);
    if (!gdn_use_one_row(rows)) {
        gdn_fused_kernel<<<n_head, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            proj, past, conv_w, alpha, beta, dt, a, s, z, o_norm, out, n_head, k_heads, rows, norm_eps, conv_snap,
            state_snap, stride, snaps, r, snap_row0);
    } else {
        gdn_1row_kernel<<<n_head, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            proj, past, conv_w, alpha, beta, dt, a, s, z, o_norm, out, n_head, k_heads, norm_eps, conv_snap,
            state_snap, stride, snaps, r, snap_row0);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("gdn_fused_tab: ") + cudaGetErrorString(e));
}

bool gdn_slots_on() { return slots_config(); }

bool gdn_project_qkv_z(int type, const void* wqkv, const void* wz, const void* xq, float* qkv_out, float* z_out,
                       int rows, int n_in, int n_qkv, int n_z, void* stream) {
    if (!gdn_slots_on() || type != 8 || rows != 1) return false;   // Q8_0, one row: the only shape this tiles
    if (!wqkv || !wz || !xq || !qkv_out || !z_out || !stream) return false;
    if (n_in <= 0 || n_in % 32 != 0 || n_qkv <= 0 || n_z <= 0) return false;
    const int blocks_a = (n_qkv + kTileRows - 1) / kTileRows;
    const int blocks_b = (n_z + kTileRows - 1) / kTileRows;
    const dim3 threads(32, kTileWarps);
    gdn_qkv_z_kernel<kTileRows><<<unsigned(blocks_a + blocks_b), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const TileQ80Block*>(wqkv), static_cast<const TileQ80Block*>(wz),
        static_cast<const TileQ81Block*>(xq), qkv_out, z_out, n_in, n_qkv, n_z, blocks_a);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("gdn_project_qkv_z: ") + cudaGetErrorString(e));
    return true;
}

bool gdn_project_beta_alpha(int type, const void* beta, const void* alpha, const void* xq, float* beta_out,
                            float* alpha_out, int rows, int n_in, int n_head, void* stream) {
    if (rows < 1 || rows > kernels::kMmvqSlotsMax / 2 || !beta || !alpha || !xq || !beta_out || !alpha_out ||
        n_in <= 0 || n_head <= 0)
        return false;
    // The image quant_xn() wrote is one token after another, each n_in/32 blocks, so a token's pointer is
    // this stride apart.  beta's matrix is row 0 of the pair and alpha's is the next, both n_in by n_head.
    kernels::MmvqSlots slots{};
    const std::size_t token = kernels::native_q8_1_bytes(n_in);
    for (int t = 0; t < rows; ++t) {
        const void* at = static_cast<const uint8_t*>(xq) + (std::size_t) t * token;
        slots.w[2 * t] = beta;
        slots.x[2 * t] = at;
        slots.y[2 * t] = beta_out + (std::size_t) t * (std::size_t) n_head;
        slots.w[2 * t + 1] = alpha;
        slots.x[2 * t + 1] = at;
        slots.y[2 * t + 1] = alpha_out + (std::size_t) t * (std::size_t) n_head;
    }
    return kernels::native_mmvq_slots(type, slots, 2 * rows, n_in, n_head, stream);
}

}  // namespace hyper::qwen4
