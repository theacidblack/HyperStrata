// src/hyper/qwen4_qsa.hpp - Qwen4's Qwen Sparse Attention indexer, inside the Qwen4 unit.
//
// The math is RAW/plan/qwen4-2026-12-04/R-A-ARCH.md section 4 and FACTS.md's blk.N.indexer.* shapes.
// This unit does not call the inherited idx_pool_kernel (a softmax + learned-position pool, a different
// function) and does not borrow the 2560-wide sibling's constants.
//
//   q_idx[i,h] = PRoPE(RMSNorm_128(W_iq[h] x_i), pos = i)          four query heads, width 128
//   kbar_b     = PRoPE(RMSNorm_128(mean_{t=4b..4b+3} W_ik x_t), pos = 4b)
//   score[i,b] = (1/sqrt(128)) * sum_h ReLU(q_idx[i,h] . kbar_b)  no learned head weights, no softmax
//
// Keys are pooled over 4 tokens BEFORE the norm and BEFORE the RoPE, so the four tokens share one rotary
// phase.  The selection is the attention mask: top 512 complete blocks, plus the trailing incomplete
// block.  There is no sink and no local window.  The indexer cache is separate from the main KV:
// a raw 128-wide key per token and a pooled 128-wide key per complete block.
//
// HOW TO WIRE (qwen4.cpp is owned by another agent today):
// 1. At load, read blk.N.indexer.{q_proj [2048,512], k_proj [2048,128], q_norm [128], k_norm [128]}.
//    The two norms are stored folded (1 + w) by the converter: multiply, do not add 1.
// 2. Per QSA layer (the 10 trunk layers plus block 40), call qsa_cache_layout(ctx, compress_ratio) and
//    allocate that many bytes in the indexer cache, not in the main K/V cache.  Keep compress_ratio = 4;
//    the main attention KV stays one row a token.
// 3. Per token i: store k_raw = W_ik x_i in the raw array at qsa_cache_layout::raw_ptr_offset(i), before
//    norm and before RoPE.  When i ends a block (i % 4 == 3), call qsa_pool_block over the four raw rows
//    with k_norm and block position 4*(i/4), and store it at pooled_ptr_offset(i/4).
// 4. Per query i: q_idx per head with qsa_query_head(pos = i); score every complete block (4b+3 <= i) with
//    qsa_score_heads; call qsa_select(score, n_complete, i, &sel).  Build the main attention mask 0 on
//    the four tokens of each sel.block[b], and 0 on sel.tail_first..sel.tail_last, -inf elsewhere.
// 5. Below 2051 tokens every complete block is selected, so the existing dense causal path is exact.
// 6. qwen4_qsa.cu has the device pool, score and selection kernels.  qsa_select is the host oracle; the
//    device selection (qsa_select_device) returns the same set in the same ascending order.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly::qwen4 {

#if defined(__CUDACC__)
#define QSA_HD __host__ __device__
#else
#define QSA_HD
#endif

// ---------------------------------------------------------------------------------------------- geometry
// FACTS.md: qwen4exp.attention.indexer.{head_count,key_length,top_k} and compress_ratios = 4.
inline constexpr int kQsaHeads = 4;                 ///< indexer query heads
inline constexpr int kQsaDim = 128;                 ///< width of a query head and a key
inline constexpr int kQsaRotary = 64;               ///< the first 64 values of 128 rotate, as the main q/k do
inline constexpr int kQsaRatio = 4;                 ///< compress_ratios on every QSA layer
inline constexpr int kQsaTopTokens = 2048;          ///< indexer.top_k, in tokens
inline constexpr int kQsaTopBlocks = kQsaTopTokens / kQsaRatio;  ///< 512 complete blocks
inline constexpr float kQsaRopeBase = 10000000.f;   ///< rope.freq_base
inline constexpr float kQsaEps = 1e-6f;             ///< attention.layer_norm_rms_epsilon
inline constexpr int kQsaCacheElemBytes = 2;        ///< provisional f16; the format is PENDING (R-A open q. 13)
inline constexpr int kQsaCacheLayers = 11;          ///< 10 trunk QSA layers plus the block-40 MTP layer
inline constexpr int kQsaSparseAbove = 2048;        ///< tokens above which the sparse mask runs (qsa_mode 1)

// ---------------------------------------------------------------------------------------------- arithmetic
/// A requested top-block count clamped to the one the selection buffer holds.  Anything below 1 means the
/// published default; anything above kQsaTopBlocks is that maximum.
inline constexpr int qsa_top_blocks_clamped(int want) {
    return want < 1 ? kQsaTopBlocks : (want > kQsaTopBlocks ? kQsaTopBlocks : want);
}

/// True when this run's indexer mode and context need the sparse mask.  Mode 0 is an explicit dense run and
/// never needs it; below the budget every block is complete and the dense path is exact.
inline constexpr bool qsa_mask_runs(int qsa_mode, long long max_context) {
    return qsa_mode != 0 && max_context > kQsaSparseAbove;
}

/// The load-time refusal for a sparse indexer over a KV format with no mask kernel (only q4_0 has
/// attend_mask_q4).  Returns empty when the run is fine, else a true reason naming the format and the
/// budget.  A dense run (qsa_mode 0) is allowed on any format, because it never asks for the mask.
inline std::string qsa_sparse_kv_problem(bool kv_is_q4_0, const char* kv_name, int qsa_mode,
                                         long long max_context) {
    if (kv_is_q4_0 || !qsa_mask_runs(qsa_mode, max_context)) return std::string();
    return std::string("qwen4exp: --kv ") + (kv_name != nullptr ? kv_name : "?") +
           " cannot run the QSA mask above " + std::to_string(kQsaSparseAbove) +
           " tokens; the sparse indexer is q4_0 only. Use --kv q4_0, or STRATA_QWEN4_QSA=0 for an explicit "
           "dense run";
}
/// 1 / RMS over n values, fp32 sum of squares.
QSA_HD inline float qsa_rms_inv(float sumsq, int n, float eps) {
    return 1.f / sqrtf(sumsq / (float) n + eps);
}

/// The RoPE's per-pair base factor: base^(-2 / rotary).  With rotary 64 and base 1e7 this is the main
/// q/k's factor, and plain partial RoPE is correct for text (R-A section 3.3).
QSA_HD inline float qsa_theta_scale(float base, int rotary) {
    return powf(base, -2.f / (float) rotary);
}

/// In-place partial RoPE in the NEOX pairing the reference uses for this architecture (rope type IMROPE,
/// which rotates like NEOX: value p pairs with p + rotary/2, never 2p with 2p+1).  Pair p turns by
/// pos * theta_scale^p.  Values at or past `rotary` are untouched.
QSA_HD inline void qsa_rope_partial(float* x, int rotary, long long pos, float theta_scale) {
    const int half = rotary / 2;
    float t = 1.f;
    for (int p = 0; p < half; ++p) {
        const float a = (float) pos * t;
        const float c = cosf(a), s = sinf(a);
        const float x0 = x[p], x1 = x[p + half];
        x[p] = x0 * c - x1 * s;
        x[p + half] = x0 * s + x1 * c;
        t *= theta_scale;
    }
}

/// out = RMSNorm(x) * gamma over dim values.  gamma is stored folded.  out may alias x.
QSA_HD inline void qsa_rms_norm(const float* x, const float* gamma, float* out, int dim, float eps) {
    float ss = 0.f;
    for (int d = 0; d < dim; ++d) ss += x[d] * x[d];
    const float inv = qsa_rms_inv(ss, dim, eps);
    for (int d = 0; d < dim; ++d) out[d] = x[d] * inv * gamma[d];
}

/// One query head at position pos: norm first, then RoPE.  raw and out are one 128-wide head.
QSA_HD inline void qsa_query_head(const float* raw, int dim, int rotary, long long pos, const float* gamma,
                                  float theta_scale, float eps, float* out) {
    qsa_rms_norm(raw, gamma, out, dim, eps);
    qsa_rope_partial(out, rotary, pos, theta_scale);
}

/// One pooled block key: the MEAN of `ratio` raw keys first, then the norm, then the RoPE at block_pos.
/// raw is ratio*dim floats, one raw key a row.  This is not the inherited idx_pool_kernel's function.
QSA_HD inline void qsa_pool_block(const float* raw, int ratio, int dim, int rotary, long long block_pos,
                                  const float* gamma, float theta_scale, float eps, float* out) {
    for (int d = 0; d < dim; ++d) out[d] = 0.f;
    for (int k = 0; k < ratio; ++k) {
        const float* row = raw + (size_t) k * (size_t) dim;
        for (int d = 0; d < dim; ++d) out[d] += row[d];
    }
    const float inv_ratio = 1.f / (float) ratio;
    for (int d = 0; d < dim; ++d) out[d] *= inv_ratio;
    qsa_rms_norm(out, gamma, out, dim, eps);
    qsa_rope_partial(out, rotary, block_pos, theta_scale);
}

/// The per-block score: the unweighted sum over heads of ReLU(q_h . k), times `scale`.
/// Pass scale = 1/sqrt(dim).  A negative dot contributes 0, never a negative score.
QSA_HD inline float qsa_score_heads(const float* q_heads, const float* kbar, int heads, int dim, float scale) {
    float acc = 0.f;
    for (int h = 0; h < heads; ++h) {
        const float* q = q_heads + (size_t) h * (size_t) dim;
        float dot = 0.f;
        for (int d = 0; d < dim; ++d) dot += q[d] * kbar[d];
        if (dot > 0.f) acc += dot;
    }
    return acc * scale;
}

// -------------------------------------------------------------------------------------------- cache layout
/// Byte layout of one QSA layer's indexer cache: the raw keys for every token, then the pooled keys for
/// every complete block, both dim wide and elem_bytes each.  Sizes derive from context and ratio only.
struct QsaCacheLayout {
    int64_t n_ctx = 0;          ///< tokens the cache holds
    int ratio = kQsaRatio;      ///< compress_ratios on this layer
    int elem_bytes = kQsaCacheElemBytes;
    int64_t n_blocks = 0;       ///< complete blocks that fit: ceil(n_ctx / ratio)
    size_t raw_bytes = 0;       ///< n_ctx * 128 * elem_bytes
    size_t pooled_bytes = 0;    ///< n_blocks * 128 * elem_bytes
    size_t total_bytes = 0;     ///< raw_bytes + pooled_bytes

    bool valid() const { return n_ctx >= 0 && ratio >= 1 && elem_bytes >= 1; }
    /// Byte offset of token `pos`'s raw key from the cache base.
    size_t raw_ptr_offset(int64_t pos) const;
    /// Byte offset of block `block`'s pooled key from the cache base (the raw array comes first).
    size_t pooled_ptr_offset(int64_t block) const;
};

QsaCacheLayout qsa_cache_layout(int64_t n_ctx, int ratio = kQsaRatio, int elem_bytes = kQsaCacheElemBytes);

/// Total bytes for `layers` indexer caches at this context and ratio.  For FACTS.md: 11 layers, ratio 4.
size_t qsa_cache_total_bytes(int64_t n_ctx, int ratio, int layers, int elem_bytes = kQsaCacheElemBytes);

// ---------------------------------------------------------------------------------------------- selection
/// The selection for one query: ascending complete-block ids, plus the trailing incomplete block.
/// Ascending order is deterministic and lets the caller walk the mask once.  block[] holds at most 512.
struct QsaSelection {
    int n_block = 0;
    int32_t block[kQsaTopBlocks] = {};
    int64_t tail_first = 0;   ///< first token of the trailing incomplete block
    int64_t tail_last = -1;   ///< its last token; < tail_first means the position ends on a block boundary

    bool has_tail() const { return tail_last >= tail_first; }
    int64_t tail_len() const { return has_tail() ? tail_last - tail_first + 1 : 0; }
};

/// Complete blocks with 4b+3 <= pos, i.e. fully in the past.
int64_t qsa_complete_blocks(int64_t pos, int ratio = kQsaRatio);

/// Choose the top `n_top` (default 512) of `n_complete` scored blocks, plus the tail.
/// score[b] belongs to block b; only complete, already-scored blocks are passed.  Ties break by the lower
/// block index.  False on a bad argument: n_complete < 0, n_complete beyond the complete blocks at pos,
/// or n_top < 1.  The tail is set even when every score is negative; it is never scored.
bool qsa_select(const float* score, int n_complete, int64_t pos, QsaSelection* out,
                int ratio = kQsaRatio, int n_top = kQsaTopBlocks);

// ---------------------------------------------------------------------------------------------- device (CUDA)
// qwen4_qsa.cu.  Pool, score and selection run on the card; qsa_select above stays the host oracle.
// raw and pooled are the whole indexer cache (see QsaCacheLayout); pooled keys are written for every block
// in [first_block, n_blocks).  For a batch of `rows` queries starting at pos0, a score at or past a row's
// own complete-block count is written -inf so it can never be selected.  `stream` is a cudaStream_t.
void qsa_pool_gpu(const float* raw, int ratio, int rotary, const float* gamma, float theta_scale,
                  int64_t first_block, int n_blocks, float* pooled, float eps, void* stream);
void qsa_score_gpu(const float* q_heads, const float* pooled, float* score, int score_stride, int rows,
                   int64_t pos0, int n_blocks, float scale, void* stream);

// The same steps over the f16 indexer cache the engine allocates (kQsaCacheElemBytes = 2): the raw keys are
// stored as f16 per token, the pooled keys as f16 per complete block, and the score kernel reads them back.
// raw_out is the cache base; pooled follows the raw array (QsaCacheLayout).
void qsa_store_raw_f16(const float* raw, uint16_t* cache, int64_t pos0, int rows, int dim, void* stream);
void qsa_query_f16(const float* raw, const float* gamma, int64_t pos0, int rows, float theta_scale, float eps,
                   float* out, void* stream);
void qsa_pool_f16(const uint16_t* cache, size_t pooled_off, int ratio, int rotary, const float* gamma,
                  float theta_scale, int64_t first_block, int n_blocks, float eps, void* stream);
void qsa_score_f16(const float* q_heads, const uint16_t* pooled, float* score, int score_stride, int rows,
                   int64_t pos0, int n_blocks, float scale, void* stream);

// -------------------------------------------------------------------------------------- device selection
// qsa_select_device reproduces qsa_select on the card: the same scores keep the same top `n_top` complete
// blocks in the same ascending order, a lower block id winning a tie, plus the trailing partial block.
// It reads a device score array and writes a device QsaSelection; it does not copy to the host or sync.
//
// The workspace is sized once from the largest block count and reused for every token, so a per-token
// selection allocates nothing.  keys holds one packed order key a block, bmp one bit a block, scratch the
// per-CTA histograms and the grid barrier's state, d_sel the device result.  Size it for the context's
// block count: 131072 tokens at ratio 4 is 32768 blocks.
struct QsaSelectWorkspace {
    int max_blocks = 0;             ///< block count the workspace was sized for
    size_t bytes = 0;               ///< device bytes owned
    void* keys = nullptr;           ///< device: uint64_t[max_blocks]
    uint32_t* bmp = nullptr;        ///< device: one bit a block
    void* scratch = nullptr;        ///< device: per-CTA histograms and scan state
    QsaSelection* d_sel = nullptr;  ///< device: one selection

    bool ready() const { return keys != nullptr && bmp != nullptr && scratch != nullptr && d_sel != nullptr; }
};

/// Device bytes for a workspace over `max_blocks` blocks; 0 on a negative count.
size_t qsa_select_workspace_bytes(int max_blocks);

/// Allocate the workspace once.  Returns false on a bad argument or an allocation failure.
bool qsa_select_workspace_init(QsaSelectWorkspace* ws, int max_blocks, void* stream = nullptr);

/// Free the workspace.  Safe on an empty struct.
void qsa_select_workspace_destroy(QsaSelectWorkspace* ws);

/// Device-only selection, no host copy and no sync.  The caller must have sized ws for >= n_complete.
void qsa_select_device(const float* d_score, int n_complete, int64_t pos, QsaSelection* d_out,
                       const QsaSelectWorkspace* ws, int ratio = kQsaRatio, int n_top = kQsaTopBlocks,
                       void* stream = nullptr);

/// Run the device selection and bring the result back to `out`.  Blocks until the copy is done.
/// False on a bad argument (as qsa_select refuses), a workspace too small, or a CUDA error.
bool qsa_select_gpu(const float* d_score, int n_complete, int64_t pos, QsaSelection* out,
                    const QsaSelectWorkspace* ws, int ratio = kQsaRatio, int n_top = kQsaTopBlocks,
                    void* stream = nullptr);

}  // namespace strata::poly::qwen4
