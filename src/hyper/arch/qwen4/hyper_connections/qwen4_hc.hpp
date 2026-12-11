// src/hyper/arch/qwen4/hyper_connections/qwen4_hc.hpp - Qwen4's four-stream hyper-connection ("gated residual"), inside the Qwen4 unit.
//
// The math is from qwen4-plan/R-B-HC.md and llama.cpp src/models/qwen4exp.cpp
// build_hc_mix/build_hc_combine.  This is the unit's own code; it does not call the inherited 2560-wide
// gated-residual kernels (owner decision 2026-12-04).
//
//   Xh[s,:] = RMS_2048(X[s,:]) * gamma[s,:]       gamma is stored FOLDED (1 + w); use it as-is
//   u       = W_down @ Xh                          rows 0..255 of hc_*_down_inject
//   lo      = silu(u / hc)                         the /hc is INSIDE the silu
//   G[s,:]  = sigmoid(W_up @ lo)
//   h0      = (1/hc) * sum_s G[s,:] * Xh[s,:]       mean over streams, not a sum
//   b[s]    = 2 * sigmoid(W_inj[s] @ Xh / hc)      rows 256..259 of hc_*_down_inject
//   X'[s,:] = X[s,:] + b[s] * h                    h is the branch output
//
// The final mixer is the same read with no inject and no write-back; the model has no output_norm.
//
// At decode row counts the read above is five launches (norm, down lin, epilogues, up lin, mean) and the
// write-back plus the next norm is two, about 480 launches a token over 40 blocks.  This file therefore also
// declares a fused read, hc_read_fused (norm, down and epilogues, then the up GEMV folded into the mean: three
// launches a row, each tiled over its output rows so one row spreads over the card's SMs), and hc_combine_norm
// (write-back and norm, one launch a (row, stream)).  The five-call path stays and is still what prefill calls.
//
// Provenance: the fused shape follows the reference engines' hc_fused idea, reimplemented here.  No code was
// copied; the arithmetic is the five-call sequence's, in its order.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hyper::qwen4 {

#if defined(__CUDACC__)
#define QWEN4_HC_HD __host__ __device__
#else
#define QWEN4_HC_HD
#endif

/// 1 / RMS over one stream of n values.  The sum of squares is fp32.
QWEN4_HC_HD inline float hc_rms_inv(float sumsq, int n, float eps) {
    return 1.f / sqrtf(sumsq / (float) n + eps);
}

/// silu(u / hc): the division is inside the activation.
QWEN4_HC_HD inline float hc_silu_scaled(float u, int hc) {
    const float z = u / (float) hc;
    return z / (1.f + expf(-z));
}

/// 2 * sigmoid(z / hc), the per-stream scatter weight centred on 1.
QWEN4_HC_HD inline float hc_inject_weight(float z, int hc) {
    return 2.f / (1.f + expf(-z / (float) hc));
}

/// Add one stream's contribution (1/hc) * sigmoid(gate) * xh to the branch input.
QWEN4_HC_HD inline float hc_gate_mean_add(float acc, float gate, float xh, int hc) {
    return acc + (1.f / (float) hc) * (1.f / (1.f + expf(-gate))) * xh;
}

/// One channel of the write-back.
QWEN4_HC_HD inline float hc_apply(float x, float h, float b) { return x + b * h; }

void hc_norm(const float* x, const float* gamma, float* xh, int hc, int e, int rows, float eps, void* stream);
/// u has `stride` values a row; the first lr are the down projection.  b (may be null) is the inject.
void hc_pre(const float* u, float* lo, float* b, int hc, int lr, int stride, int rows, void* stream);
void hc_mean(const float* gate, const float* xh, float* h0, int hc, int e, int rows, void* stream);
void hc_combine(float* r, const float* h, const float* b, int hc, int e, int rows, void* stream);

/// The read in three launches for decode row counts: hc_norm, then the down GEMV with the SiLU/inject epilogues,
/// then the up GEMV folded into the gated mean.  Arithmetic identical to hc_norm, the down lin, hc_pre, the up
/// lin and hc_mean, in that order; hc_norm's reduction order is kept, so xh is its result bit for bit, and each
/// product's output element keeps its own walk, so lo, b and h0 are the one-block read's answers too.  down_q8 is
/// lr_stored x (hc*e) values, up_q8 is (hc*e) x lr values, both Q8_0 blocks (32 values: one fp16 scale then 32
/// int8 codes, 34 bytes).  lr = lr_stored - hc.  lo is scratch of lr floats a row (the SiLU of the rank rows, the
/// up GEMV's input) and must be non-null.  b may be null (the final mixer).  h0_q8, when non-null, receives h0's
/// Q8_1 image in the same launch as the gated mean and the separate native_quantize_q8_1 is skipped: the bytes
/// are hc_mean_q8_kernel's (the same quantizer, the same flat rows*e layout), so the branch product reads exactly
/// what the ordinary path's quantize would leave.  e must be a whole 32-blocks for that image, else this is a
/// no-op.  rows <= 0, a shape whose d = hc*e or lr is not whole Q8_0 blocks, or a null lo is a no-op.  The
/// launches tile their output rows instead of putting the whole read on one block: the down product is one warp
/// an output row and eight rows a block, the folded mean one thread an output channel and 64 channels a block.
void hc_read_fused(const float* resid, const float* gamma, const void* down_q8, const void* up_q8, float* xh,
                   float* lo, float* b, float* h0, void* h0_q8, int hc, int e, int lr_stored, int rows,
                   float eps, void* stream);

/// The tiling hc_read_fused launches with, exposed so a host test can hold the geometry without a card: warps
/// (output rows) a down block serves and output channels a folded-mean block serves, and the block counts.
/// The folded mean's block is 64 channels (32 blocks a decode row, was 128/16): a channel's four stream dots
/// are still walked by its one thread in the same order, so h0 and its image are unchanged to the bit; the
/// smaller block only puts more of those threads on more SMs.  The h0 image's shape gate follows the block:
/// e a whole 64 channels keeps every launched warp full inside hc_q8_block's shuffle (e = 2048 here).
constexpr int kHcReadDownWarps = 8;
constexpr int kHcReadUpThreads = 64;
constexpr int hc_read_down_blocks(int rows, int lr_stored) {
    return rows > 0 && lr_stored > 0 ? rows * ((lr_stored + kHcReadDownWarps - 1) / kHcReadDownWarps) : 0;
}
constexpr int hc_read_up_blocks(int rows, int e) {
    return rows > 0 && e > 0 ? rows * ((e + kHcReadUpThreads - 1) / kHcReadUpThreads) : 0;
}

/// The write-back and the next layer's read in one launch, one block a (row, stream).  Arithmetic identical to
/// hc_combine followed by hc_norm, with the norm reading the written r and hc_norm_kernel's reduction order, so
/// xh is the same answer and r is read and written once.  b may be null (a plain residual add, b = 1).
void hc_combine_norm(float* r, const float* h, const float* b, const float* gamma, float* xh, int hc, int e,
                     int rows, float eps, void* stream);

/// hc_mean plus the Q8_1 image of h0, in one launch: hc_mean_kernel's gated mean (same grid of one block a (row,
/// 256-channel group), same per-channel sum, so h0 is its answer bit for bit), then native_quantize_q8_1's flat
/// rows*e block layout over h0.  Each 256-channel group is eight whole 32-blocks, so a warp writes one block with
/// the same arithmetic hc_norm_q8 already uses.  e must be a whole 32-blocks and h0_q8 non-null; otherwise this is a
/// no-op (nothing is written) and the caller keeps the two-launch path.
void hc_mean_q8(const float* gate, const float* xh, float* h0, void* h0_q8, int hc, int e, int rows, void* stream);

/// hc_combine_norm plus the Q8_1 image of xh, in one launch: hc_combine_norm_kernel's write-back and grouped RMS
/// (same block a (row, stream), same tree, so xh and r are that kernel's bit for bit), then the flat rows*(hc*e)
/// Q8_1 image that hc_norm_q8 writes.  Returns false without launching when e is not a whole 32-blocks or xh_q8 is
/// null, so every output is untouched and the caller keeps the plain path.
bool hc_combine_norm_q8(float* r, const float* h, const float* b, const float* gamma, float* xh, void* xh_q8,
                        int hc, int e, int rows, float eps, void* stream);

/// S9: the fused write-back.  HYPER_QWEN4_HC_MERGE_INJECT=1 forms each stream's inject weight b from the raw gate
/// value the read left in its down/inject product, and writes r with it in the same launch as the next grouped
/// norm and its Q8_1 image.  Today the read's epilogue (hc_pre, hc_pre_q8, hc_read_down, hc_norm_down) forms that
/// b and stores it in hc_b_*, and the write-back (hc_combine_norm_q8) reads it back: two steps over the same four
/// floats a row, and a round trip the fused form does not need.  The arithmetic is today's, in its order:
/// b = hc_inject_weight(raw, hc) on the same float the epilogue read (u[t*stride + lr + s]) and the element is
/// hc_apply(r, y, b), so r, xh and xh's image are hc_combine_norm_q8's bit for bit.
///
/// This is the reference's one-launch merge plus inject
/// (h[c][d] += y[d] * 2*sigmoid(raw[c]/hc)) carried on the write-back this engine actually runs.  Here the pair
/// that form fuses with its MoE merge is already one launch (hc_combine_norm_q8 is the write-back and the next
/// norm), so what the arm fuses is the inject weight and the write-back: the stored b and its read are gone, the
/// launch count is the same, and whether that is faster on a card is a same-binary A/B that has not been run
/// (PENDING).
///
/// The shape gate is this model's own: 4 streams, rank 256, branch width 2048 (state 8192), stride lr + hc.  Any
/// other shape, the arm off, or a read that did not leave its raw rows (the two fused reads fold the down product
/// into their own blocks and never write hc_u_) returns false before any launch, so the caller keeps
/// hc_combine_norm_q8 and the stored b unchanged.
constexpr int kHcMergeStreams = 4;
constexpr int kHcMergeRank = 256;
constexpr int kHcMergeWidth = 2048;

/// The arm, read once: HYPER_QWEN4_HC_MERGE_INJECT, default ON (only the exact word "0" disarms it).
bool hc_merge_inject_enabled();

/// True when this write-back serves the shape: hc 4, e 2048, lr 256, stride lr + hc.
bool hc_merge_inject_matches(int hc, int e, int lr, int stride);

/// b of one stream: 2*sigmoid(raw/hc), hc_inject_weight's own expression (trap 5); host and device.
QWEN4_HC_HD inline float hc_merge_inject_weight(float raw, int hc) { return hc_inject_weight(raw, hc); }

/// The one launch: for each row t and stream s, r[t][s][d] = hc_apply(r[t][s][d], y[t][d], b) with
/// b = hc_merge_inject_weight(raw[t*stride + lr + s], hc), then the grouped RMS of the written stream into xh and
/// its Q8_1 image into xh_q8.  Both outputs are required (a null pointer refuses).  False, with nothing launched
/// and every output untouched, on any refusal above, on rows <= 0, and on an e that is not a whole 32-blocks.
bool hc_merge_inject_norm(float* r, const float* y, const float* raw, int stride, int lr, const float* gamma,
                          float* xh, void* xh_q8, int hc, int e, int rows, float eps, void* stream);

/// The Q8_1 block the engine's lin() quantizes an activation into: one fp16 scale, one fp16 sum, 32 int8 codes.
constexpr int kHcQ8_1Bytes = 36;

/// The decode fast path (n <= kHcFastRows).  The ordinary read hands the down lin() a float xh, so lin() runs
/// native_quantize_q8_1 on it (a launch) before its GEMV; the up lin() does the same to lo.  These two kernels
/// already hold xh and lo, so they also write that Q8_1 image, and lin() is then called with its xq pointed at
/// it: a mix is six launches instead of eight, and the two products read exactly the bytes the ordinary path
/// would have made.  The block is native_quantize_q8_1's arithmetic bit for bit (warp a 32-block, the same XOR
/// max and sum, d = amax / 127 kept finite, the same roundf codes and fp16 scale/sum), so xh, b, lo and h0 are
/// the old path's.  e and lr must be whole 32-blocks and lr <= 256; a shape that is not, or a null q8 buffer,
/// returns false and leaves every output untouched, so the caller keeps the two-launch path.
/// HYPER_QWEN4_HC_FAST=0 is the control arm (read once, in hc_fast_enabled()).
constexpr int kHcFastRows = 8;

/// A prompt chunk's floor: the row count at which a product stops being a GEMV and becomes an MMQ tile
/// (kStageRows, runtime/runtime.hpp).  From here up, lin() quantizes the activation into the MMQ image and
/// never reads the Q8_1 image this unit's kernels write (runtime/engine.cpp: the mmq branch at 5577-5588
/// returns before the `if (!xq)` path at 5589).  So a prompt chunk cannot take the decode read's fused
/// norm/epilogue image: that image would be a dead write, and the product's own quantize launch stays.
constexpr int kHcPromptRows = 32;

/// True for the read whose norm and epilogue hand their Q8_1 image straight to the product: a decode window
/// (kHcFastRows rows or fewer).  A prompt chunk keeps the five-call chain, and so does the band between.
constexpr bool hc_read_fused_q8(int rows) { return rows > 0 && rows <= kHcFastRows; }

/// The decode-window widening (rows <= kHcFastRows): the small elementwise and quantize kernels spread one
/// row over more blocks so a one-row call reaches more SMs, without touching any per-row sum.  Every output
/// element keeps its own expression and its own walk - a channel's stream fold in stream order, a 32-block's
/// warp quantizer with the same lane-to-element map, the same silu/inject expressions - only the block a warp
/// sits in changes.  Past the window every launch keeps its old 256-thread block, so a prompt chunk's
/// geometry is the old one.  At the shipped shape (rows 1, lr 256, e 2048): hc_pre_q8 goes 1 block to 8 (one
/// warp a 32-block, the quantizer's own warp), hc_mean_q8 8 blocks to 32, the float4 tail write 2 blocks to 8.
/// Refused by name: widening hc_norm, hc_norm_q8, hc_combine_norm, hc_combine_norm_q8 or
/// hc_merge_inject_norm across blocks.  A split of their grouped RMS sum would add per-block partials in a
/// different tree than the pinned 256-partial pairwise order, and the fused write-backs read and write the
/// same stream in place, so a channel-sliced tile could read a neighbour tile's written values for its sum;
/// splitting that sum is the only widening those kernels admit, and it changes the reduction order.
constexpr int kHcWidePreThreads = 32;
constexpr int kHcWideMeanThreads = 64;
constexpr int kHcWideCombineThreads = 64;

/// Block threads hc_pre / hc_pre_q8 launch with at `rows`: one warp a 32-block inside the decode window.
constexpr int hc_pre_threads(int rows) { return rows > 0 && rows <= kHcFastRows ? kHcWidePreThreads : 256; }
constexpr int hc_pre_blocks(int rows, int lr) {
    return rows > 0 && lr > 0 ? rows * ((lr + hc_pre_threads(rows) - 1) / hc_pre_threads(rows)) : 0;
}

/// Block threads hc_mean / hc_mean_q8 launch with at `rows`.
constexpr int hc_mean_threads(int rows) { return rows > 0 && rows <= kHcFastRows ? kHcWideMeanThreads : 256; }
constexpr int hc_mean_blocks(int rows, int e) {
    return rows > 0 && e > 0 ? rows * ((e + hc_mean_threads(rows) - 1) / hc_mean_threads(rows)) : 0;
}

/// Block threads hc_combine's float4 tail write launches with at `rows` (the scalar fallback stays 256).
constexpr int hc_combine_threads(int rows) {
    return rows > 0 && rows <= kHcFastRows ? kHcWideCombineThreads : 256;
}
constexpr int hc_combine_vec4_blocks(int rows, int e) {
    return rows > 0 && e > 0 ? rows * (((e >> 2) + hc_combine_threads(rows) - 1) / hc_combine_threads(rows)) : 0;
}

/// The launches one mix's read issues at `rows`, each lin()'s own quantize counted.  The fused read is five
/// (norm+image, down, pre+image, up, mean+image); the chain is seven (norm, quantize, down, pre, quantize, up,
/// mean).  With hc_fast_enabled() off the decode window also takes the chain; this names the unfused fast path.
/// A prompt with no MMQ (gpu experts off) is not this plan: its products fall to native_mmvq, a launch an 8 rows.
/// NOTE: what this constant names is the UNFUSED fast path, not the shipped read.  The hc_read_fused arm
/// (HYPER_QWEN4_HC_FUSED) is on by default since 2026-12-10 and issues three launches a read (norm,
/// down+epilogues, up+mean+h0 image), two fewer than the five this returns; with the two-launch arm
/// (HYPER_QWEN4_HC_TWO_LAUNCH) inside it, two.  So a decode read's shipped plan is 3 and this constant
/// over-counts it by two: the flip was owed when the arm became the default and is still owed, together with
/// the values qwen4_prefill_rules_test pins below.  The count is left at the unfused form because it is
/// pinned there and a wrong estimate is not a wrong launch; nothing reads it on the engine's path.
constexpr int hc_read_launches(int rows) { return rows <= 0 ? 0 : (hc_read_fused_q8(rows) ? 5 : 7); }

/// The launches one block's hyper-connection path issues: the attention read, the MoE read, and the write-back
/// plus the next norm (hc_combine_norm_q8, one launch both ways).  The MoE read's norm is already computed and
/// its image already written by that write-back, so it is one launch shorter than the attention read.
constexpr int hc_block_launches(int rows) {
    return rows <= 0 ? 0 : hc_read_launches(rows) + (hc_read_fused_q8(rows) ? 4 : 6) + 1;
}

bool hc_fast_enabled();
/// The fused read's arm, read once.  ON by default (2026-12-10 speed pass): hc_read_fused runs whenever the
/// shape is served (both weights Q8_0, down_inject n_out == lr + hc, up n_out == hc*e, n <= kHcFastRows).
/// HYPER_QWEN4_HC_FUSED=0 is the control arm and keeps the five calls exactly (hc_norm_q8, down lin,
/// hc_pre_q8, up lin, hc_mean_q8); every shape refusal keeps them too.
/// It is a separate flag from HYPER_HC_FUSED, which arms the older three-launch read without h0's image (and so
/// cannot serve a call that hands its branch input to a product).
bool hc_read_fused_enabled();

/// S5, the two-launch read: HYPER_QWEN4_HC_TWO_LAUNCH=1 moves the grouped RMSNorm inside the down launch (the
/// reduction and the normalized row live in the block's shared memory) and drops the separate norm launch, so
/// hc_read_fused issues two launches where it issues three.  Bit-identical to the three-launch arm: the block is
/// 256 threads, hc_norm_kernel's own reduction width, and xh, lo, b, h0 and h0's image keep that kernel's
/// arithmetic and order.  ON by default (2026-12-10 speed pass; HYPER_QWEN4_HC_TWO_LAUNCH=0 is the control);
/// the reference measured x1.145 on a 5090 and a 4.5 percent loss on a V100, so the same-binary A/B on this
/// card is still owed, and a shape whose hc*e exceeds 48 KiB of shared memory
/// keeps the three-launch path.
bool hc_two_launch_enabled();

/// S6, the RPW1 read: HYPER_QWEN4_HC_RPW1=1 makes a down block serve four rows instead of eight inside a decode
/// window (more blocks at T=1, where 33 blocks do not fill 46 SMs; the rows-per-warp count is one either way) and
/// issues the four up dots before folding them, so their latency overlaps.  Bit-identical: a row's dot is still
/// one warp with the same walk, and h0's fold still walks the streams in order.  ON by default (2026-12-10
/// speed pass; HYPER_QWEN4_HC_RPW1=0 is the control); same-binary A/B on this card still owed.
bool hc_rpw1_enabled();

/// Rows a down block serves for a read of `rows`: eight, or four for the RPW1 arm inside its window.
int hc_down_warps(int rows);

/// The number of launches the last hc_read_fused call issued: 3 on the default path, 2 with the two-launch arm.
/// An arm read-out for the parity test, not a clock: no timer, no event, one int store a launch.
int hc_read_launch_count();

/// For a test that must compare both arms in one process: -1 keeps the environment arm, 0 forces an arm off, 1
/// forces it on.  The engine never calls this, and a hot path pays one int compare either way.
void hc_arm_override(int two_launch, int rpw1);

bool hc_norm_q8(const float* x, const float* gamma, float* xh, void* xh_q8, int hc, int e, int rows, float eps,
                void* stream);
bool hc_pre_q8(const float* u, float* lo, float* b, void* lo_q8, int hc, int lr, int stride, int rows,
               void* stream);

// Host-only references (the numeric tests call them).  Gate on the device pass, not on __CUDACC__: nvcc defines
// __CUDACC__ in its host pass too, so a `.cu` host test could not see these.  __CUDA_ARCH__ is set only in the
// device pass, so a plain C++ build and nvcc's host pass both keep them, and the device pass skips them.
#if !defined(__CUDA_ARCH__)
/// A host reference of one module over explicit arrays, for the numeric test.  Not used by the engine.
/// Layouts: x, gamma, xh are [hc, e]; down is [lr, hc*e]; up is [hc*e, lr]; inject is [hc, hc*e].
inline void hc_mix_ref(const float* x, const float* gamma, const float* down, const float* up,
                       const float* inject, int hc, int e, int lr, float eps, float* xh, float* h0,
                       float* b) {
    const int d = hc * e;
    for (int s = 0; s < hc; ++s) {
        float ss = 0.f;
        for (int i = 0; i < e; ++i) ss += x[s * e + i] * x[s * e + i];
        const float inv = hc_rms_inv(ss, e, eps);
        for (int i = 0; i < e; ++i) xh[s * e + i] = x[s * e + i] * inv * gamma[s * e + i];
    }
    float lo[256];   // the test keeps lr <= 256
    for (int k = 0; k < lr; ++k) {
        float u = 0.f;
        for (int i = 0; i < d; ++i) u += down[k * d + i] * xh[i];
        lo[k] = hc_silu_scaled(u, hc);
    }
    for (int i = 0; i < e; ++i) {
        float acc = 0.f;
        for (int s = 0; s < hc; ++s) {
            float g = 0.f;
            for (int k = 0; k < lr; ++k) g += up[(s * e + i) * lr + k] * lo[k];
            acc = hc_gate_mean_add(acc, g, xh[s * e + i], hc);
        }
        h0[i] = acc;
    }
    if (b) {
        for (int s = 0; s < hc; ++s) {
            float z = 0.f;
            for (int i = 0; i < d; ++i) z += inject[s * d + i] * xh[i];
            b[s] = hc_inject_weight(z, hc);
        }
    }
}

/// Exact fp16 bits -> f32, including the subnormals (a Q8_0 scale may land there).  Host twin of the device read.
inline float hc_f16_to_f32(unsigned short h) {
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

/// One Q8_0 row of n values to floats: a block is one fp16 scale then 32 int8 codes, and value j is q[j] * d.
/// This is the unit's Q8_0 reader's arithmetic (qwen4_ple.cpp, ple_dequant_row / kPleQ8_0), on the same 34-byte
/// block; the test writes Q8_0 bytes and reads them back through it, so the fused reference is fed weights by
/// the engine's own convention.
inline void hc_q8_0_row_to_float(const void* row, int n, float* out) {
    const unsigned char* p = (const unsigned char*) row;
    for (int b = 0; b < n / 32; ++b) {
        const unsigned char* blk = p + (std::size_t) b * 34;
        const float d = hc_f16_to_f32((unsigned short) (blk[0] | ((unsigned short) blk[1] << 8)));
        const signed char* q = (const signed char*) (blk + 2);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = (float) q[j] * d;
    }
}

/// The host reference of hc_read_fused, over dequantised weights.  down is lr_stored x (hc*e) rows of the merged
/// down/inject matrix, up is (hc*e) x lr, both as hc_q8_0_row_to_float leaves them.  b may be null.  Same phase
/// order and the same inline primitives as the kernel, so the two are twins.
inline void hc_read_fused_ref(const float* resid, const float* gamma, const float* down, const float* up, int hc,
                              int e, int lr_stored, int rows, float eps, float* xh, float* b, float* h0) {
    const int d = hc * e;
    const int lr = lr_stored - hc;
    for (int t = 0; t < rows; ++t) {
        const float* x = resid + (std::size_t) t * d;
        float* xs = xh + (std::size_t) t * d;
        for (int s = 0; s < hc; ++s) {
            float ss = 0.f;
            for (int i = 0; i < e; ++i) ss += x[s * e + i] * x[s * e + i];
            const float inv = hc_rms_inv(ss, e, eps);
            for (int i = 0; i < e; ++i) xs[s * e + i] = x[s * e + i] * inv * gamma[s * e + i];
        }
        float u[260];   // the test keeps lr_stored <= 260
        float lo[256];  // and lr <= 256
        for (int k = 0; k < lr_stored; ++k) {
            float acc = 0.f;
            for (int i = 0; i < d; ++i) acc += down[k * d + i] * xs[i];
            u[k] = acc;
        }
        for (int k = 0; k < lr; ++k) lo[k] = hc_silu_scaled(u[k], hc);
        if (b) {
            for (int s = 0; s < hc; ++s) b[(std::size_t) t * hc + s] = hc_inject_weight(u[lr + s], hc);
        }
        for (int i = 0; i < e; ++i) {
            float acc = 0.f;
            for (int s = 0; s < hc; ++s) {
                float g = 0.f;
                for (int k = 0; k < lr; ++k) g += up[(s * e + i) * lr + k] * lo[k];
                acc = hc_gate_mean_add(acc, g, xs[s * e + i], hc);
            }
            h0[(std::size_t) t * e + i] = acc;
        }
    }
}

/// The host reference of hc_combine_norm: r = hc_apply(r, h, b), then the grouped RMS into xh.  b may be null.
inline void hc_combine_norm_ref(float* r, const float* h, const float* b, const float* gamma, int hc, int e,
                                int rows, float eps, float* xh) {
    for (int t = 0; t < rows; ++t) {
        for (int s = 0; s < hc; ++s) {
            float* rs = r + ((std::size_t) t * hc + s) * e;
            const float* hs = h + (std::size_t) t * e;
            const float bs = b ? b[t * hc + s] : 1.f;
            float ss = 0.f;
            for (int i = 0; i < e; ++i) {
                rs[i] = hc_apply(rs[i], hs[i], bs);
                ss += rs[i] * rs[i];
            }
            const float inv = hc_rms_inv(ss, e, eps);
            float* out = xh + ((std::size_t) t * hc + s) * e;
            for (int i = 0; i < e; ++i) out[i] = rs[i] * inv * gamma[s * e + i];
        }
    }
}

/// f32 -> fp16 bits, round to nearest even, the rule __float2half uses.  Host twin of the fast path's scale and
/// sum store; only the test reads it.
inline std::uint16_t hc_f32_to_f16_bits(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::uint32_t exp32 = (x >> 23) & 0xFFu;
    std::uint32_t mant = x & 0x7FFFFFu;
    if (exp32 == 0xFFu) return (std::uint16_t) (sign | 0x7C00u | (mant ? 0x200u : 0u));
    const int e = (int) exp32 - 127 + 15;
    if (e >= 31) return (std::uint16_t) (sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (std::uint16_t) sign;
        mant |= 0x800000u;
        const int shift = 14 - e;
        std::uint32_t h = mant >> shift;
        const std::uint32_t rem = mant & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (h & 1u))) ++h;
        return (std::uint16_t) (sign | h);
    }
    std::uint32_t h = ((std::uint32_t) e << 10) | (mant >> 13);
    const std::uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;   // a carry rolls into the exponent, as it should
    return (std::uint16_t) (sign | h);
}

/// A row of n (a whole number of 32-blocks) to Q8_1: one fp16 scale, one fp16 sum, then 32 signed codes.  The
/// canonical image the engine's native_quantize_q8_1 makes, so the fast path's bytes can be compared to it.
inline void hc_q8_1_encode_ref(const float* x, int n, unsigned char* out) {
    for (int b = 0; b < n / 32; ++b) {
        const float* src = x + (std::size_t) b * 32;
        float mx = 0.f, sum = 0.f;
        for (int j = 0; j < 32; ++j) {
            mx = std::max(mx, std::fabs(src[j]));
            sum += src[j];
        }
        const float d = mx / 127.f;
        const std::uint16_t dh = hc_f32_to_f16_bits(d);
        const std::uint16_t sh = hc_f32_to_f16_bits(sum);
        unsigned char* blk = out + (std::size_t) b * kHcQ8_1Bytes;
        blk[0] = (unsigned char) (dh & 0xFFu);
        blk[1] = (unsigned char) (dh >> 8);
        blk[2] = (unsigned char) (sh & 0xFFu);
        blk[3] = (unsigned char) (sh >> 8);
        for (int j = 0; j < 32; ++j) {
            int q = d > 0.f ? (int) std::lround(src[j] / d) : 0;
            q = std::max(-127, std::min(127, q));
            blk[4 + j] = (unsigned char) (signed char) q;
        }
    }
}

/// A Q8_1 row back to floats: code * (the block's stored fp16 scale).  What the GEMV's integer dot multiplies.
inline void hc_q8_1_decode_ref(const unsigned char* row, int n, float* out) {
    for (int b = 0; b < n / 32; ++b) {
        const unsigned char* blk = row + (std::size_t) b * kHcQ8_1Bytes;
        const float d = hc_f16_to_f32((unsigned short) (blk[0] | ((unsigned short) blk[1] << 8)));
        const signed char* q = (const signed char*) (blk + 4);
        for (int j = 0; j < 32; ++j) out[(std::size_t) b * 32 + j] = (float) q[j] * d;
    }
}

/// Host twin of hc_norm_q8: the grouped RMS into xh, then the Q8_1 image of every (row, stream) slice.
inline void hc_norm_q8_ref(const float* x, const float* gamma, int hc, int e, int rows, float eps, float* xh,
                           unsigned char* xh_q8) {
    for (int t = 0; t < rows; ++t) {
        const float* xr = x + (std::size_t) t * hc * e;
        float* out = xh + (std::size_t) t * hc * e;
        for (int s = 0; s < hc; ++s) {
            float ss = 0.f;
            for (int i = 0; i < e; ++i) ss += xr[s * e + i] * xr[s * e + i];
            const float inv = hc_rms_inv(ss, e, eps);
            for (int i = 0; i < e; ++i) out[s * e + i] = xr[s * e + i] * inv * gamma[s * e + i];
        }
        hc_q8_1_encode_ref(out, hc * e, xh_q8 + (std::size_t) t * (hc * e / 32) * kHcQ8_1Bytes);
    }
}

/// Host twin of hc_pre_q8: the SiLU and inject epilogues, then the Q8_1 image of lo.
inline void hc_pre_q8_ref(const float* u, float* lo, float* b, unsigned char* lo_q8, int hc, int lr, int stride,
                          int rows) {
    for (int t = 0; t < rows; ++t) {
        const float* row = u + (std::size_t) t * stride;
        float* lr_row = lo + (std::size_t) t * lr;
        for (int k = 0; k < lr; ++k) lr_row[k] = hc_silu_scaled(row[k], hc);
        if (b) {
            for (int s = 0; s < hc; ++s) b[(std::size_t) t * hc + s] = hc_inject_weight(row[lr + s], hc);
        }
        hc_q8_1_encode_ref(lr_row, lr, lo_q8 + (std::size_t) t * (lr / 32) * kHcQ8_1Bytes);
    }
}
#endif

}  // namespace hyper::qwen4
