// src/hyper/arch/qwen4/gdn/qwen4_gdn_wide64.hpp - Qwen4's wide tensor-core GDN scan: the chunked recurrence of
// kernels/gdn/gdn_mma.cu (llama.cpp PR 29353, commit 7182ef71e6d5dd0c8ea76486fac134fcd25025d4, as copied in the
// qwen35 sibling engine) retiled for this model.  Each block owns 64 value columns of one head
// (kGdnWide64TileV), two slices a head, so one call is 32 heads x 2 slices = 64 blocks.  On the 46-SM owner rig
// that fills every SM in the first wave, where the whole-head schedule's 32 blocks leave SMs idle and the
// 32-column slices (128 blocks) redo the Gram and inverse work four times a head instead of two.  Scan operands
// are BF16 hi/lo pairs: hi is the round-to-nearest BF16 of the FP32 value and lo of the residual, and a tile
// product is the three tensor-core products over those pairs.  The recurrent state itself stays FP32.
//
// Traits kept exact (AGENTS.md section 2):
//   trait 1 (output gate): the epilogue multiplies by sigmoid(z), where z is the last 4096 columns of
//     attn_qkv_gate for the token (rows x 4096 here).  It never forms the product of z with its sigmoid and
//     never the silu form; the sibling model's gate is a different fact and does not enter this file.
//   trait 2 (state decay): ssm_a as stored is already -exp(A_log).  The gate prep multiplies the softplus term
//     by a[h] exactly once and never negates it, and A_log is never exponentiated again.  The scan exponentiates
//     prefix sums of those products, which are the same per-token decay factors the fused step forms directly.
//
// Arm and fallback: HYPER_QWEN4_GDN_WIDE64 is read once and is OFF by default (unset or 0).  The lane gate is the
// resolver's gdn_mma feature (platform/gpu_tier.hpp: lanes 86, 89 and 120 today).  The arm off, a lane without
// that feature, an unmet shape, or a short shared-memory opt-in all return false before anything is mutated, and
// the caller then runs today's path (gdn/qwen4_gdn.cu, or the kernels/gdn chunked step) unchanged.  No caller is
// wired yet; the orchestrator owns the dispatch.
//
// Rounding: not bitwise against qwen4_gdn.cu.  The BF16 hi/lo split drops the lo-by-lo product (about 2^-16
// relative a product) and the mma accumulation order differs from the FMA chain; the epilogue also drops the
// constant-one gate round-trip the older chain needed, at most a couple of ULP on the gate factor.
#pragma once

#include <cstddef>
#include <cstdlib>

#include "platform/gpu_tier.hpp"

namespace hyper::qwen4 {

/// Qwen4's GDN geometry, pinned: 32 value heads, 16 key heads, head width 128.
inline constexpr int kGdnWide64Dim = 128;
inline constexpr int kGdnWide64VHeads = 32;
inline constexpr int kGdnWide64KHeads = 16;
/// Value columns one block owns, and tokens one serial scan step owns.
inline constexpr int kGdnWide64TileV = 64;
inline constexpr int kGdnWide64Chunk = 16;
/// Slices a head splits into, and blocks one call launches (one sequence): 64, sized for 46 SMs.
inline constexpr int kGdnWide64Slices = kGdnWide64Dim / kGdnWide64TileV;
inline constexpr int kGdnWide64Blocks = kGdnWide64VHeads * kGdnWide64Slices;

/// One (head, lane, column) element of the wide tile plan.  `lane` is the thread id inside the block (256
/// threads: 8 warps); `column` is the global value column of the head, 0..127.  block -1 on any out-of-range
/// input, so a wrong tile reads as a refusal, not as a neighbouring head's column.
struct GdnWide64Index {
    int block = -1;         ///< launch block: value_head * slices + slice
    int slice = -1;         ///< column / 64
    int col0 = -1;          ///< first value column of the slice: slice * 64
    int key_head = -1;      ///< value_head % 16
    int tile_column = -1;   ///< column inside the 64-wide tile
    int warp = -1;          ///< lane / 32
    int warp_lane = -1;     ///< lane % 32
};

inline GdnWide64Index gdn_wide64_index(int value_head, int lane, int column) {
    GdnWide64Index r;
    if (value_head < 0 || value_head >= kGdnWide64VHeads || lane < 0 || lane >= 256 || column < 0 ||
        column >= kGdnWide64Dim)
        return r;
    r.slice = column / kGdnWide64TileV;
    r.col0 = r.slice * kGdnWide64TileV;
    r.tile_column = column - r.col0;
    r.key_head = value_head % kGdnWide64KHeads;
    r.block = value_head * kGdnWide64Slices + r.slice;
    r.warp = lane / 32;
    r.warp_lane = lane % 32;
    return r;
}

/// The inverse map, block index to (head, slice): the kernel's slice = blockIdx.x % 2 and
/// head = (blockIdx.x / 2) % n_head with one sequence.  head -1 out of range.
struct GdnWide64Plan {
    int head = -1;
    int slice = -1;
    int col0 = -1;
    int key_head = -1;
};

inline GdnWide64Plan gdn_wide64_plan(int block_index) {
    GdnWide64Plan r;
    if (block_index < 0 || block_index >= kGdnWide64Blocks) return r;
    r.slice = block_index % kGdnWide64Slices;
    r.head = (block_index / kGdnWide64Slices) % kGdnWide64VHeads;
    r.col0 = r.slice * kGdnWide64TileV;
    r.key_head = r.head % kGdnWide64KHeads;
    return r;
}

/// The warp's j-th state tile inside the 64-wide slice: (128/16) x (64/8) = 64 tiles over 8 warps, tile
/// index warp + 8j, row band of 16 key rows, column band of 8 value columns.
inline void gdn_wide64_state_tile(int warp, int j, int& row0, int& col0) {
    const int ti = warp + j * 8;
    row0 = (ti / 8) * 16;
    col0 = (ti % 8) * 8;
}

/// The shape this port serves: exactly Qwen4's 128 / 32V / 16QK, at least one full 16-token chunk.  Shorter
/// calls keep today's fused path, which is measured faster there.
inline bool gdn_wide64_shape_ok(int dim, int n_head, int k_heads, int rows) {
    return dim == kGdnWide64Dim && n_head == kGdnWide64VHeads && k_heads == kGdnWide64KHeads &&
           rows >= kGdnWide64Chunk;
}

/// The arm's pure form, so a host test can pin it: on only for a set, non-zero value.  Unset (null) is off.
inline bool gdn_wide64_arm_on(const char* value) { return value != nullptr && std::atoi(value) != 0; }

/// HYPER_QWEN4_GDN_WIDE64, read once.  Default OFF: unset or 0 keeps today's path in the same binary.
bool gdn_wide64_on();

/// The lane gate through the resolver, never a bare capability test: true only on lanes whose gdn_mma row is
/// set (86, 89, 120 in platform/gpu_tier.hpp).  Every other lane takes the fallback, by construction here.
inline bool gdn_wide64_lane_ok(int cc) {
    return core::feature_on(core::Feature::gdn_mma, core::lane_rules(cc), core::TierFlags{});
}

/// One GDN block's chunked scan over `rows` tokens, no snapshots.  Same input contract as the kernels/gdn
/// chunked step, with the real gate input z and no snapshot path:
///
///   qkv: rows x (2*k_heads + n_head) * dim, the conv output (q blocks, then k, then v; value head h reads
///        key head h % k_heads).  Normed in place here.
///   alpha, beta: rows x n_head raw gate projections.  Overwritten here with the per-token log decay and
///        sigmoid(beta); trait 2 lives in that overwrite: a[h] enters it once, unnegated.
///   dt, a: n_head each; a is already -exp(A_log) as stored.
///   s: n_head * dim * dim state [head][value column][key dimension], updated in place.
///   z: rows x (n_head * dim) - trait 1's gate input, the last 4096 columns of attn_qkv_gate a token.
///   o_norm: dim weights, the same for each head.  out: rows x (n_head * dim), pre-norm scan output in,
///        normed and gated output out.  dim must be 128, n_head 32, k_heads 16, rows >= 16 (shape_ok).
///
/// False, with nothing mutated, when the arm is off, the shape is unmet, the lane lacks the resolver's
/// gdn_mma feature, or the card's shared-memory opt-in cannot hold the tile: the caller then runs today's
/// qwen4_gdn.cu path.  True once the launches are enqueued; a launch failure after the gate prep throws,
/// because the inputs are already folded and no fallback could read them back (the same contract as the
/// kernels/gdn step).  stream is a CUDA stream as void*.
bool gdn_wide64_step(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s,
                     const float* z, const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows,
                     float norm_eps, void* stream);

}  // namespace hyper::qwen4
