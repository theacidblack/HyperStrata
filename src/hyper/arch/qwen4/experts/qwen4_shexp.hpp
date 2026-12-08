// src/hyper/arch/qwen4/experts/qwen4_shexp.hpp - Qwen4's shared expert fused for decode, inside the Qwen4 unit.
//
// The unit runs the shared expert as six calls (qwen4.cpp, moe_shared):
//
//   g  = W_gate @ x        lin(L.sh_gate, xn_, g_, n, xq_)
//   u  = W_up @ x          lin(L.sh_up, xn_, u_, n, xq_)
//   h  = swiglu(g, u)      swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp)
//   fo = W_down @ h        lin(L.sh_down, h_, fo_, n)
//   sg = w_gate_inp . x    lin(B.sh_gate_inp, xn_, sg_, n)
//   fo *= sigmoid(sg)      mul_sigmoid(fo_, sg_, n_embd_, n, 1, true)
//
// That is six launches a block, forty blocks a token, and at decode each product is a GEMV: 240 launches a
// token for about 3.1 M multiply-adds a layer.  This file offers the whole shared expert in three launches a
// row, each one tiled over its output rows so a decode row spreads over the card's SMs instead of running on one.
//
// Shapes (dev/docs/models/qwen4.md): ffn_gate_shexp [2048, 512] Q8_0, ffn_up_shexp [2048, 512] Q8_0,
// ffn_down_shexp [512, 2048] Q8_0, ffn_gate_inp_shexp [2048] F32.  So e = 2048 values in and hid = 512 wide.
//
// The arithmetic is the engine's, not an approximation of it:
//   - a Q8_0 weight row against a Q8_1 activation: per 32-value block d_w * d_x * sum(q_w * q_x), the codes
//     summed as integers (native_mmvq.cu, small_q8_dot for Q80Block);
//   - swiglu_clamp_kernel: g = min(g, clamp), u = min(max(u, -clamp), clamp), h = g / (1 + exp(-g)) * u;
//   - the down product's input is quantised to Q8_1 first, exactly as lin() does when it is given no xq;
//   - mul_sigmoid_kernel with one_gate: fo[i] *= sigmoid(sg).
//
// Provenance: the fused shape follows the reference engines' fused MoE idea, reimplemented here; no code was
// copied.  The Q8_0 and Q8_1 block layouts are the engine's own (34 and 36 bytes a block).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hyper::qwen4 {

constexpr int kShexpQ8BlockValues = 32;    ///< values in one Q8_0 or Q8_1 block
constexpr int kShexpQ8_0BlockBytes = 34;   ///< one fp16 scale then 32 int8 codes
constexpr int kShexpQ8_1BlockBytes = 36;   ///< one fp16 scale, one fp16 sum, then 32 int8 codes
/// The decode window this path is claimed for.  The gate/up, gate_inp and down launches scale with the rows.
constexpr int kShexpFusedRows = 8;
/// What the launched kernels accept; above it a caller keeps the six-call chain (a prompt batch).
constexpr int kShexpFusedMaxRows = 16;

/// The shape contract of shexp_fused(): whole quant blocks, a positive row count, the fused window.  The CUDA
/// launcher and the host reference both use this one predicate, so a refusal cannot drift between them.
inline bool shexp_fused_fits(int e, int hid, int rows) {
    return rows > 0 && rows <= kShexpFusedMaxRows && e > 0 && hid > 0 &&
           e % kShexpQ8BlockValues == 0 && hid % kShexpQ8BlockValues == 0;
}

/// One Qwen4 output tile: 32 rows, one warp, and exactly one Q8_1 block of h.  A block owns this slice of the
/// output rows and each of its threads walks a whole dot product in the input's block order, so an output
/// element's summation order is the one it had when a single block did the whole expert; only the number of SMs
/// the launch touches changed.  The reduction is never split across blocks, and the dot's terms are never
/// reordered, so the arithmetic is bit for bit the old launch's.
constexpr int kShexpTileRows = 32;

/// The blocks a fused call launches.  The gate/up and down kernels are tiled over their output rows (hid/32 and
/// e/32 tiles a row).  The gate_inp dot is 2048 multiplies and stays one block a row: its sum is a 256-thread
/// tree whose order a wider grid would change, and the work is below any tile's break-even.
constexpr int shexp_gate_up_blocks(int rows, int hid) {
    return rows > 0 && hid >= kShexpTileRows ? rows * (hid / kShexpTileRows) : 0;
}
constexpr int shexp_gate_inp_blocks(int rows) { return rows > 0 ? rows : 0; }
constexpr int shexp_down_blocks(int rows, int e) {
    return rows > 0 && e >= kShexpTileRows ? rows * (e / kShexpTileRows) : 0;
}

/// The shared expert in three launches for decode row counts (claimed for rows <= 8; the kernels take up to 16).
/// xq_q8_1 is `rows` rows of e values already in Q8_1 (e/32 blocks of 36 bytes a row); xn is the same rows in
/// f32 and is what the gate_inp dot reads, because that weight is F32 and lin(..., xn_, ...) takes gemv_f32's
/// path over f32, not over the Q8_1 codes.  gate_q8 and up_q8 are hid rows of e values, down_q8 is e rows of
/// hid values, all Q8_0.  gate_inp is e f32 values.  fo is `rows` rows of e f32 values and is overwritten, not
/// accumulated, exactly as lin(B.sh_down, h_, fo_, n) overwrites it.  clamp is clamp_shexp_[il].  hq is scratch
/// of rows*(hid/32)*36 bytes for the Q8_1 image of h and sig is rows floats for the gate's sigmoid; both must be
/// non-null, because the gate/up launch writes h's image and the gate_inp launch writes the sigmoid for the down
/// launch to read.
/// rows <= 0, e <= 0, hid <= 0, rows > 16, a width that is not whole 32-value blocks, or a null scratch is a
/// no-op.
void shexp_fused(const void* xq_q8_1, const float* xn, const void* gate_q8, const void* up_q8, const void* down_q8,
                 const float* gate_inp, float clamp, float* fo, void* hq, float* sig, int e, int hid, int rows,
                 void* stream);

#ifndef __CUDACC__
// --------------------------------------------------------------------------------------------- host section
//
// The numeric test feeds this section synthetic Q8_0 weights and a synthetic Q8_1 input, so the readers below
// define the block layouts once and the references consume them.  None of it runs in the engine.

/// Exact fp16 bits -> f32, subnormals included (a Q8_0 scale may land there).  Host twin of the device read.
inline float shexp_f16_bits_to_f32(unsigned short h) {
    const std::uint32_t sign = (std::uint32_t) (h & 0x8000u) << 16;
    const std::uint32_t ex = (h >> 10) & 0x1Fu;
    const std::uint32_t man = h & 0x3FFu;
    std::uint32_t out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            std::uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++s;
            }
            out = sign | ((std::uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

/// f32 -> fp16 bits, round to nearest even, as __float2half converts the scale the kernel stores.
inline unsigned short shexp_f32_to_f16_bits(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t abs = bits & 0x7FFFFFFFu;
    const int ex = (int) ((abs >> 23) & 0xFFu) - 127;
    if (ex > 15) return (unsigned short) (sign | 0x7C00u);
    if (ex < -24) return (unsigned short) sign;
    if (ex < -14) {
        const std::uint32_t m = (abs & 0x7FFFFFu) | 0x800000u;
        const int sh = -14 - ex;
        std::uint32_t out = m >> (13 + sh);
        const std::uint32_t rem = m & ((1u << (13 + sh)) - 1u), halfway = 1u << (12 + sh);
        if (rem > halfway || (rem == halfway && (out & 1u))) out += 1;
        return (unsigned short) (sign | out);
    }
    std::uint32_t out = ((std::uint32_t) (ex + 15) << 10) | ((abs >> 13) & 0x3FFu);
    const std::uint32_t rem = abs & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) out += 1;
    return (unsigned short) (sign | out);
}

/// Weights -> one Q8_0 row: block b is one fp16 scale (max |w| / 127) then 32 int8 codes, 34 bytes a block.
inline void shexp_q8_0_quant_row(const float* w, void* row, int n) {
    unsigned char* p = (unsigned char*) row;
    for (int b = 0; b < n / kShexpQ8BlockValues; ++b) {
        const float* src = w + (std::size_t) b * kShexpQ8BlockValues;
        float mx = 0.f;
        for (int j = 0; j < kShexpQ8BlockValues; ++j) mx = std::max(mx, std::fabs(src[j]));
        const float d = mx / 127.f;
        const unsigned short h = shexp_f32_to_f16_bits(d);
        unsigned char* blk = p + (std::size_t) b * kShexpQ8_0BlockBytes;
        blk[0] = (unsigned char) (h & 0xFFu);
        blk[1] = (unsigned char) (h >> 8);
        for (int j = 0; j < kShexpQ8BlockValues; ++j) {
            const int q = d > 0.f ? (int) std::lround(src[j] / d) : 0;
            blk[2 + j] = (unsigned char) (signed char) std::max(-127, std::min(127, q));
        }
    }
}

/// One Q8_0 row to floats: value j is its int8 code times the block's fp16 scale (the engine's convention).
inline void shexp_q8_0_row_to_float(const void* row, int n, float* out) {
    const unsigned char* p = (const unsigned char*) row;
    for (int b = 0; b < n / kShexpQ8BlockValues; ++b) {
        const unsigned char* blk = p + (std::size_t) b * kShexpQ8_0BlockBytes;
        const float d = shexp_f16_bits_to_f32((unsigned short) (blk[0] | ((unsigned short) blk[1] << 8)));
        const signed char* q = (const signed char*) (blk + 2);
        for (int j = 0; j < kShexpQ8BlockValues; ++j)
            out[(std::size_t) b * kShexpQ8BlockValues + j] = (float) q[j] * d;
    }
}

/// A row to Q8_1: one fp16 scale, one fp16 sum, then 32 int8 codes.  The codes come from the full-precision
/// d = amax / 127, but `d` comes back as the fp16 value the block stores: that is what the engine's dot reads
/// (native_quantize_q8_1_kernel writes q8_1_ds, native_mmvq.cu's small_q8_dot then multiplies by the half).
inline void shexp_q8_1_encode(const float* x, int n, float* d, signed char* q) {
    for (int b = 0; b < n / kShexpQ8BlockValues; ++b) {
        const float* src = x + (std::size_t) b * kShexpQ8BlockValues;
        float mx = 0.f;
        for (int j = 0; j < kShexpQ8BlockValues; ++j) mx = std::max(mx, std::fabs(src[j]));
        const float d32 = mx / 127.f;
        for (int j = 0; j < kShexpQ8BlockValues; ++j) {
            const int c = d32 > 0.f ? (int) std::lround(src[j] / d32) : 0;
            q[(std::size_t) b * kShexpQ8BlockValues + j] =
                (signed char) std::max(-127, std::min(127, c));
        }
        d[b] = shexp_f16_bits_to_f32(shexp_f32_to_f16_bits(d32));
    }
}

/// A row to one Q8_1 block run, as native_quantize_q8_1 writes it (the scale and the sum are both fp16).
inline void shexp_q8_1_quant_row(const float* x, void* row, int n) {
    unsigned char* p = (unsigned char*) row;
    for (int b = 0; b < n / kShexpQ8BlockValues; ++b) {
        const float* src = x + (std::size_t) b * kShexpQ8BlockValues;
        float d = 0.f, sum = 0.f;
        signed char q[kShexpQ8BlockValues];
        shexp_q8_1_encode(src, kShexpQ8BlockValues, &d, q);
        for (int j = 0; j < kShexpQ8BlockValues; ++j) sum += src[j];
        const unsigned short dh = shexp_f32_to_f16_bits(d);
        const unsigned short sh = shexp_f32_to_f16_bits(sum);
        unsigned char* blk = p + (std::size_t) b * kShexpQ8_1BlockBytes;
        blk[0] = (unsigned char) (dh & 0xFFu);
        blk[1] = (unsigned char) (dh >> 8);
        blk[2] = (unsigned char) (sh & 0xFFu);
        blk[3] = (unsigned char) (sh >> 8);
        for (int j = 0; j < kShexpQ8BlockValues; ++j)
            blk[4 + j] = (unsigned char) q[j];
    }
}

/// One Q8_1 row to floats: only the low half of `ds` is read, the scale; value j is code * scale.
inline void shexp_q8_1_row_to_float(const void* row, int n, float* out) {
    const unsigned char* p = (const unsigned char*) row;
    for (int b = 0; b < n / kShexpQ8BlockValues; ++b) {
        const unsigned char* blk = p + (std::size_t) b * kShexpQ8_1BlockBytes;
        const float d = shexp_f16_bits_to_f32((unsigned short) (blk[0] | ((unsigned short) blk[1] << 8)));
        const signed char* q = (const signed char*) (blk + 4);
        for (int j = 0; j < kShexpQ8BlockValues; ++j)
            out[(std::size_t) b * kShexpQ8BlockValues + j] = (float) q[j] * d;
    }
}

/// One Q8_0 row's dot with a Q8_1 row, block by block: d_w * d_x * sum(q_w * q_x).  Host twin of the kernel's
/// reader, and the same order of operations.
inline float shexp_q8_dot(const void* wrow, const void* xrow, int n) {
    const unsigned char* w = (const unsigned char*) wrow;
    const unsigned char* x = (const unsigned char*) xrow;
    float acc = 0.f;
    for (int b = 0; b < n / kShexpQ8BlockValues; ++b) {
        const unsigned char* wb = w + (std::size_t) b * kShexpQ8_0BlockBytes;
        const unsigned char* xb = x + (std::size_t) b * kShexpQ8_1BlockBytes;
        const float dw = shexp_f16_bits_to_f32((unsigned short) (wb[0] | ((unsigned short) wb[1] << 8)));
        const float dx = shexp_f16_bits_to_f32((unsigned short) (xb[0] | ((unsigned short) xb[1] << 8)));
        const signed char* qw = (const signed char*) (wb + 2);
        const signed char* qx = (const signed char*) (xb + 4);
        int sum = 0;
        for (int j = 0; j < kShexpQ8BlockValues; ++j) sum += (int) qw[j] * (int) qx[j];
        acc += dw * dx * (float) sum;
    }
    return acc;
}

/// swiglu_clamp_kernel's expression, one value: the gate clamps at +limit, the up at -limit, and the gate is
/// silu(g).
inline float shexp_swiglu(float g, float u, float limit) {
    const float gc = std::fmin(g, limit);
    const float uc = std::fmin(std::fmax(u, -limit), limit);
    return gc / (1.f + std::exp(-gc)) * uc;
}

/// The straight six steps over the engine's own bytes, no fusion: gate lin, up lin, swiglu_clamp, the down lin
/// (which quantises its input to Q8_1 first), the gate_inp f32 lin, and mul_sigmoid.  This is the chain the
/// fused path replaces; the test holds the fused reference to it.
inline void shexp_split(const void* xq_q8_1, const float* xn, const void* gate_q8, const void* up_q8,
                        const void* down_q8, const float* gate_inp, float clamp, float* fo, int e, int hid,
                        int rows) {
    if (!shexp_fused_fits(e, hid, rows)) return;
    const std::size_t xrow = (std::size_t) (e / kShexpQ8BlockValues) * kShexpQ8_1BlockBytes;
    const std::size_t grow = (std::size_t) (e / kShexpQ8BlockValues) * kShexpQ8_0BlockBytes;
    const std::size_t drow = (std::size_t) (hid / kShexpQ8BlockValues) * kShexpQ8_0BlockBytes;
    const std::size_t hrow = (std::size_t) (hid / kShexpQ8BlockValues) * kShexpQ8_1BlockBytes;
    std::vector<float> g(hid), u(hid), h(hid);
    std::vector<unsigned char> hq(hrow);
    for (int t = 0; t < rows; ++t) {
        const unsigned char* xr = (const unsigned char*) xq_q8_1 + (std::size_t) t * xrow;
        const float* xf = xn + (std::size_t) t * e;
        float* orow = fo + (std::size_t) t * e;
        for (int k = 0; k < hid; ++k)
            g[k] = shexp_q8_dot((const unsigned char*) gate_q8 + (std::size_t) k * grow, xr, e);
        for (int k = 0; k < hid; ++k)
            u[k] = shexp_q8_dot((const unsigned char*) up_q8 + (std::size_t) k * grow, xr, e);
        for (int i = 0; i < hid; ++i) h[i] = shexp_swiglu(g[i], u[i], clamp);
        shexp_q8_1_quant_row(h.data(), hq.data(), hid);
        for (int i = 0; i < e; ++i)
            orow[i] = shexp_q8_dot((const unsigned char*) down_q8 + (std::size_t) i * drow, hq.data(), hid);
        float sg = 0.f;
        for (int i = 0; i < e; ++i) sg += gate_inp[i] * xf[i];
        const float gate = 1.f / (1.f + std::exp(-sg));
        for (int i = 0; i < e; ++i) orow[i] *= gate;
    }
}

/// The fused path's host reference, over dequantised weights: `gate` and `up` are hid x e rows, `down` is e x
/// hid rows, all as shexp_q8_0_row_to_float leaves them.  Same phases in the same order as the kernel: the Q8_1
/// input read to floats, the two GEMVs, the swiglu, the h quantised to Q8_1 for the down GEMV, the gate_inp f32
/// dot over xn, and the sigmoid on fo.  fo is overwritten.
inline void shexp_fused_ref(const void* xq_q8_1, const float* xn, const float* gate, const float* up,
                            const float* down, const float* gate_inp, float clamp, float* fo, int e, int hid,
                            int rows) {
    if (!shexp_fused_fits(e, hid, rows)) return;
    const std::size_t xrow = (std::size_t) (e / kShexpQ8BlockValues) * kShexpQ8_1BlockBytes;
    const std::size_t hrow = (std::size_t) (hid / kShexpQ8BlockValues) * kShexpQ8_1BlockBytes;
    std::vector<float> xd(e), g(hid), u(hid), h(hid), hd(hid);
    std::vector<unsigned char> hq(hrow);
    for (int t = 0; t < rows; ++t) {
        const unsigned char* xr = (const unsigned char*) xq_q8_1 + (std::size_t) t * xrow;
        const float* xf = xn + (std::size_t) t * e;
        float* orow = fo + (std::size_t) t * e;
        shexp_q8_1_row_to_float(xr, e, xd.data());
        for (int k = 0; k < hid; ++k) {
            const float* wr = gate + (std::size_t) k * e;
            float acc = 0.f;
            for (int i = 0; i < e; ++i) acc += wr[i] * xd[i];
            g[k] = acc;
        }
        for (int k = 0; k < hid; ++k) {
            const float* wr = up + (std::size_t) k * e;
            float acc = 0.f;
            for (int i = 0; i < e; ++i) acc += wr[i] * xd[i];
            u[k] = acc;
        }
        for (int i = 0; i < hid; ++i) h[i] = shexp_swiglu(g[i], u[i], clamp);
        shexp_q8_1_quant_row(h.data(), hq.data(), hid);
        shexp_q8_1_row_to_float(hq.data(), hid, hd.data());
        for (int i = 0; i < e; ++i) {
            const float* wr = down + (std::size_t) i * hid;
            float acc = 0.f;
            for (int k = 0; k < hid; ++k) acc += wr[k] * hd[k];
            orow[i] = acc;
        }
        float sg = 0.f;
        for (int i = 0; i < e; ++i) sg += gate_inp[i] * xf[i];
        const float gate_sig = 1.f / (1.f + std::exp(-sg));
        for (int i = 0; i < e; ++i) orow[i] *= gate_sig;
    }
}
#endif

}  // namespace hyper::qwen4
