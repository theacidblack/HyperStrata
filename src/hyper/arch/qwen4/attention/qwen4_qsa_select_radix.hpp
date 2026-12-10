// src/hyper/arch/qwen4/attention/qwen4_qsa_select_radix.hpp - Qwen4's QSA block selection in
// the radix form: a warp a (query, block) for the rectified score, then one 1024-thread CTA a query
// holding each block's order key in registers and radix-selecting the top blocks (block_scores_kernel,
// block_topk_reg_kernel, choose_topk_digit, block_excl_scan, order_key), tailored to this engine.
// The device code is qwen4_qsa_select_radix.cu. Nothing calls it yet: the dispatch is the
// orchestrator's to wire, behind qsa_radix_enabled() below. Off by default.
//
// Traps kept exact (ARCH.md 6/7/8, MODEL.md section 7; MODEL.md wins on any disagreement):
//   6  a block key is the mean of its 4 raw keys BEFORE RMSNorm and BEFORE RoPE, rotated at the
//      block's first position 4b (qsa_pool_block in qwen4_qsa.hpp; this file does not pool).
//   7  score = (1/sqrt(128)) * sum_h ReLU(q_idx[h] . kbar_b): no learned head weight, no softmax,
//      no output projection. The radix form's scores carry no 1/sqrt(d) (its qsa.hpp says so); the positive
//      scale is applied here so the row is this model's row. In exact arithmetic a positive scale
//      cannot change the picked set; in float it can merge two values a last bit apart into a tie.
//   8  selection is the top 512 COMPLETE blocks plus the trailing incomplete block, always; no
//      sink, no local window. Below 2049 positions every block is selected.
//
// Tailoring, and where the picked SET can differ from the radix form's and from ours, stated plainly:
// - Block-weighted, not cell-weighted. The radix form weights a complete block by its 4 cells and the tail
//   by its 1..3 cells toward a 2051-cell width, and emits CELLS; a budget remainder that is not a
//   multiple of 4 splits a block. Ours weights each complete block 1, keeps 512 blocks, and emits
//   the tail separately, so the set is a set of whole blocks exactly as qsa_select picks it.
// - Given bit-identical scores, this radix threshold (largest order key by descending digit, then
//   the tied blocks lowest-index first) picks the same top-512 set as the serial host oracle.
// - The scores are NOT bit-identical to our serial qsa_score_heads: the radix form's warp holds 4
//   consecutive dims a lane, adds them left to right, and butterfly-shuffles (16, 8, 4, 2, 1) per
//   head, where the serial form adds 128 products in order. A score can move in its last bits, so
//   two blocks within that band of the 512th rank can swap in or out. That is the whole difference;
//   the fallback when it matters is ours (qsa_select_device), which this arm never replaces.
// - No dead-key tail score: our pooled cache has no spare row, so the tail is never scored and
//   never boosted; the selector writes it as tail_first/tail_last, as the host oracle does.
// - Not shipped from the radix form's file: the tensor-core and BF16 scorers, the two-pass scorer, the
//   cluster, segment and 256-wide kernels. The register select reaches 1024*33 = 33792 blocks
//   (135168 tokens, past the shipped 131072); past that this launcher returns false and the
//   existing wide/cooperative selector keeps the run.
// - Trap 12 untouched: the indexer cache layout, stride bytes and saved-conversation form are
//   exactly QsaCacheLayout's; this arm reads the pooled rows and writes only a selection.
#pragma once

#include "qwen4_qsa.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace hyper::qwen4 {

// ---------------------------------------------------------------------------------------------- geometry
inline constexpr int kQsaRadixDim = kQsaDim;                  ///< indexer key width, 128 (MQA: one key a block)
inline constexpr int kQsaRadixHeads = kQsaHeads;              ///< indexer query heads, 4
inline constexpr int kQsaRadixRatio = kQsaRatio;              ///< tokens a block, 4
inline constexpr int kQsaRadixTopBlocks = kQsaTopBlocks;      ///< complete blocks kept, 512
inline constexpr int kQsaRadixTopTokens = kQsaTopTokens;      ///< its token budget, 2048
inline constexpr int64_t kQsaRadixAllBelow = 2049;            ///< n_kv below this selects every block (trap 8)
inline constexpr int kQsaRadixThreads = 1024;                 ///< the radix TK_T: the register select's CTA
inline constexpr int kQsaRadixPer = 33;                       ///< the radix TK_PER: order keys a thread
inline constexpr int kQsaRadixHistBins = 256;                 ///< one byte of key a radix pass
inline constexpr int kQsaRadixMaxBlocksReg = kQsaRadixThreads * kQsaRadixPer;  ///< 33792 blocks

/// Trap 7's scale, 1/sqrt(128) at this model's width. One function, so the host oracle and the
/// device scorer multiply by the same bits.
inline float qsa_radix_scale() { return 1.f / sqrtf((float) kQsaRadixDim); }

/// The radix form's monotone float order key, lifted: larger key = larger score, bit for bit the same map
/// as its order_key (NaN maps to 0, below every finite key, so a NaN block ranks last; -0.0 folds
/// to +0.0). The radix passes walk its digits from the top byte down.
QSA_HD inline uint32_t qsa_radix_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b;
#if defined(__CUDA_ARCH__)
    b = __float_as_uint(v);
#else
    std::memcpy(&b, &v, sizeof(b));
#endif
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

/// Complete blocks at position `pos` (the last token, 0-based): (pos + 1) / 4, as the host rule.
inline constexpr int64_t qsa_radix_complete_blocks(int64_t pos) {
    return pos < 0 ? 0 : (pos + 1) / kQsaRadixRatio;
}

/// Trap 8's short-context rule in tokens seen: below 2049 positions every block is selected. The
/// selector's identity path is wider (every complete block fits when there are at most 512 of
/// them, up to 2051 tokens); this predicate is the stated rule, kept so a test can pin its edge.
inline constexpr bool qsa_radix_below_all(int64_t n_kv) {
    return n_kv >= 0 && n_kv < kQsaRadixAllBelow;
}

/// Bytes of shared memory the register select stages: one 256-bin histogram a warp, the per-warp
/// scan row plus its total, and the digit/above pair. 32908 bytes at the pinned shape, inside the
/// 48 KiB a CTA gets without an opt-in on every supported lane.
inline constexpr size_t qsa_radix_select_shared_bytes() {
    return (size_t) (kQsaRadixThreads / 32 * kQsaRadixHistBins + (kQsaRadixThreads / 32 + 1) + 2) *
           sizeof(int);
}

/// Bytes of the picked block ids for a budget of `n_top` blocks (2048 bytes at the model's 512).
inline constexpr size_t qsa_radix_select_ids_bytes(int n_top) {
    return n_top > 0 ? (size_t) n_top * sizeof(int32_t) : 0;
}

// ---------------------------------------------------------------------------------------------- the arm
/// HYPER_QWEN4_QSA_SELECT_RADIX, read once, compiled default OFF. Unlike the score arms whose ON
/// only changes a launch shape, this arm swaps in a different summation order (see the header
/// note), so absent, empty, the off spellings and anything unrecognised all leave it OFF; only
/// the four on spellings below turn it on.
enum class QsaRadixArm : int { kOff = 0, kOn = 1 };
inline constexpr bool kEnvQsaRadixDefault = false;

inline bool qsa_radix_word_is(const char* v, const char* lit) {
    while (*lit != '\0') {
        if (*v != *lit) return false;
        ++v;
        ++lit;
    }
    return *v == '\0';
}

inline QsaRadixArm qsa_radix_arm_from(const char* value) {
    if (value == nullptr || value[0] == '\0')
        return kEnvQsaRadixDefault ? QsaRadixArm::kOn : QsaRadixArm::kOff;
    if (qsa_radix_word_is(value, "1") || qsa_radix_word_is(value, "on") ||
        qsa_radix_word_is(value, "true") || qsa_radix_word_is(value, "yes"))
        return QsaRadixArm::kOn;
    return QsaRadixArm::kOff;
}

/// The switch, read once. One static a process, so a decode step never pays a getenv.
inline bool qsa_radix_enabled() {
    static const bool on = qsa_radix_arm_from(std::getenv("HYPER_QWEN4_QSA_SELECT_RADIX")) == QsaRadixArm::kOn;
    return on;
}

// ---------------------------------------------------------------------------------------------- shape gate
/// The one shape this port serves: MQA 128-wide keys, 4 heads, ratio 4, and a pooled row stride of
/// exactly this model's bytes for `fmt` (f16 256, q8_0 136, q4_0 72). Anything else - the radix form's
/// 256-wide sibling geometry, a wider interleaved-layers stride, a wrong row width - is not ours
/// and the launchers return false before any launch, so the caller keeps the existing arm.
inline bool qsa_radix_shape_ok(int dim, int heads, int ratio, int pooled_stride_bytes, QsaCacheFmt fmt) {
    if (dim != kQsaRadixDim || heads != kQsaRadixHeads || ratio != kQsaRadixRatio) return false;
    if (fmt != QsaCacheFmt::kF16 && fmt != QsaCacheFmt::kQ8_0 && fmt != QsaCacheFmt::kQ4_0) return false;
    return pooled_stride_bytes == qsa_key_bytes(dim, fmt);
}

// ---------------------------------------------------------------------------------------------- host oracle
/// Trap 7's score in our serial order (the same arithmetic qsa_score_heads runs), exposed so a
/// test can pin the device scorer's promise against hand-picked keys. q_heads is 4 heads of 128,
/// kbar one pooled block key.
inline float qsa_radix_score_heads(const float* q_heads, const float* kbar) {
    return qsa_score_heads(q_heads, kbar, kQsaRadixHeads, kQsaRadixDim, qsa_radix_scale());
}

/// Better first: higher score, a NaN below every finite score, then the lower block id. A total
/// order, so the picked set is unique however the scan runs.
inline bool qsa_radix_better(float sa, int32_t ba, float sb, int32_t bb) {
    const bool na = !(sa == sa), nb = !(sb == sb);
    if (na != nb) return !na;
    if (na && nb) return ba < bb;
    if (sa != sb) return sa > sb;
    return ba < bb;
}

/// The serial host oracle of trap 8, control form only (no sink/local window): top 512 complete
/// blocks ascending, plus the trailing incomplete block, exactly qsa_select's set when both read
/// the same scores. O(n*512) by design - it is the reference a hardware test compares the card
/// against, never a launch path. False on a bad argument: no output, a negative count, or more
/// complete blocks claimed than position `pos` can have finished.
inline bool qsa_radix_select_oracle(const float* score, int n_complete, int64_t pos, QsaSelection* out) {
    if (!out || n_complete < 0 || pos < 0) return false;
    if (n_complete > 0 && !score) return false;
    if ((int64_t) n_complete > qsa_radix_complete_blocks(pos)) return false;
    out->n_block = 0;
    out->tail_first = 0;
    out->tail_last = -1;
    const int k = n_complete < kQsaRadixTopBlocks ? n_complete : kQsaRadixTopBlocks;
    if (k > 0) {
        std::vector<int32_t> picked;
        picked.reserve((size_t) k);
        if (k == n_complete) {
            for (int b = 0; b < n_complete; ++b) picked.push_back((int32_t) b);
        } else {
            std::vector<char> used((size_t) n_complete, 0);
            for (int it = 0; it < k; ++it) {
                int best = -1;
                for (int b = 0; b < n_complete; ++b) {
                    if (used[(size_t) b]) continue;
                    if (best < 0 || qsa_radix_better(score[b], (int32_t) b, score[best], (int32_t) best))
                        best = b;
                }
                used[(size_t) best] = 1;
                picked.push_back((int32_t) best);
            }
        }
        std::sort(picked.begin(), picked.end());
        for (int i = 0; i < k; ++i) out->block[i] = picked[(size_t) i];
        out->n_block = k;
    }
    const int64_t first = qsa_radix_complete_blocks(pos) * (int64_t) kQsaRadixRatio;
    if (first <= pos) {
        out->tail_first = first;
        out->tail_last = pos;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------- device (CUDA)
// qwen4_qsa_select_radix.cu. The score kernel writes row r's rectified scores (unscored blocks
// -inf, so they can never be picked); the select kernel radix-picks the top 512 complete blocks
// and writes the tail beside them. `stream` is a cudaStream_t. Both take no recorded-launch
// position: a captured graph keeps the existing selector, which is the fallback this arm is
// measured against.

/// The radix form's scores over this engine's pooled cache, in `fmt` (the cache QsaCacheLayout sizes).
/// `q_heads` is [rows][4][128] already normed and rotated. False, with nothing launched, when the
/// arm is off or the shape/stride is not ours (qsa_radix_shape_ok).
bool qsa_radix_score(const float* q_heads, const void* pooled, int pooled_stride_bytes, float* score,
                      int score_stride, int rows, int64_t pos0, int n_blocks, QsaCacheFmt fmt, void* stream);

/// The register radix select over a scored row set: row r reads score_strided scores at pos0 + r
/// and writes one QsaSelection a row. False, with nothing launched, when the arm is off, an
/// argument is bad, or the widest row's complete-block count passes the register kernel's reach
/// (kQsaRadixMaxBlocksReg).
bool qsa_radix_select_device(const float* d_score, int score_stride, int rows, int64_t pos0,
                              QsaSelection* d_out, void* stream);

/// Score then select on one stream, the end-to-end form a caller wires behind the arm. False,
/// with nothing launched, when either half refuses.
bool qsa_radix_score_select(const float* q_heads, const void* pooled, int pooled_stride_bytes, float* score,
                             int score_stride, int rows, int64_t pos0, int n_blocks, QsaCacheFmt fmt,
                             QsaSelection* d_out, void* stream);

}  // namespace hyper::qwen4
