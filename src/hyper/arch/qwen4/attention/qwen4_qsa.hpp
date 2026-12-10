// src/hyper/arch/qwen4/attention/qwen4_qsa.hpp - Qwen4's Qwen Sparse Attention indexer, inside the Qwen4 unit.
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
// block.  There is normally no sink and no local window.  The indexer cache is separate from the main KV:
// a raw 128-wide key per token and a pooled 128-wide key per complete block.
//
// KV SELECTION WINDOW (kQsaWindowArm).  Off by default, a compiled constant and not a flag.  When on, the
// 512-block budget is split 16 sink / 448 top / 48 local, so the first blocks and the newest sealed blocks
// are attended even when the score does not rank them; the split is what lets a later change size the KV
// slab by the working set instead of by the context.  It changes which tokens a long prompt and a long
// decode can attend, so a run with the arm on answers differently from the control at long context.  The
// arm is a selection split inside the same buffer, so no array grows and the control (sink = 0, local = 0)
// reproduces the old selection exactly, byte for byte.
//
// INDEXER ROTATION (HYPER_QWEN4_IDX_ROTATE).  At q4_0 a key's outliers dominate the 4-bit round, so the
// selected blocks drift from the f16 oracle.  Before each key is quantised, it is multiplied by the same
// orthonormal Hadamard (the 128-value Sylvester FWHT with the 1/sqrt(128) normaliser, kernels/fwht.hpp)
// that the KV cache's --kv-rotate uses.  A dot product is invariant under it as long as both sides are
// rotated the same way, so the score is unchanged in exact arithmetic and the 4-bit round is much closer.
// The transform is fixed and position independent: it is a matrix, not an angle, so no RoPE phase enters.
// The exact order, written once here so the kernels cannot drift:
//   raw key store   : W_ik x            -> rotate -> quantize (f16/q8_0/q4_0)
//   pooled key      : mean of raw rows  -> unrotate -> RMSNorm -> RoPE -> rotate -> quantize
//   query           : RMSNorm -> RoPE   -> rotate (once, in the score kernel) -> score
// Pooling is before the pooled key's rotation because the mean and an orthonormal transform commute; the
// raw keys are rotated only so their own q4_0 round is closer, and the pool un-rotates the mean before
// the norm because RMSNorm with a per-channel gamma does not commute with the transform.  Off (the
// control value 0) is bit-identical to the cache before this arm: no transform is applied anywhere.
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
// 6. attention/qsa/pool.cu, qsa/score.cu and qsa/select.cu have the device pool, score and selection
//    kernels (qsa/cache.cu the raw-key store).  qsa_select is the host oracle; the
//    device selection (qsa_select_device) returns the same set in the same ascending order.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace hyper::qwen4 {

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
inline constexpr int kQsaCacheElemBytes = 2;        ///< f16 width; the default is q4_0 (see QsaCacheFmt)
inline constexpr int kQsaCacheLayers = 11;          ///< 10 trunk QSA layers plus the block-40 MTP layer
inline constexpr int kQsaSparseAbove = 2048;        ///< tokens above which the sparse mask runs (qsa_mode 1)
inline constexpr int kQsaSelectRowsCap = 8;         ///< the widest decode window a capture selection batches
inline constexpr int kQsaSelectSlicesCap = 64;      ///< the widest per-row grid the capture selection splits over (widened from 32 for decode: rows=1 needs 64 slices to spread 32k blocks across more CTA work)

/// The KV selection window arm.  Off by default and a compiled constant, not an environment arm: it cannot be
/// switched on by accident.  When on, the kQsaTopBlocks budget is partitioned 16 sink / 448 top / 48 local,
/// the split BasinKV reserves scaled from their B=16 tracks to our 4-token blocks.  It changes long-context
/// answers (which tokens are attended), which is the point: it is the policy that lets the KV slab be sized
/// by the working set later.  qsa_window_active() is the one place this constant is read.
inline constexpr bool kQsaWindowArm = false;
inline constexpr int kQsaWindowSinkBlocks = 16;   ///< blocks at the head always attended when the arm is on
inline constexpr int kQsaWindowLocalBlocks = 48;  ///< blocks just before the open tail always attended

/// How the top-block budget is partitioned when the window runs: `sink` head blocks, `sparse` blocks ranked by
/// score, `local` blocks before the trailing incomplete block.  The three always sum to the budget, so the
/// selection buffer is the same size with the arm off and on.
struct QsaWindow {
    int sink;
    int sparse;
    int local;
};

/// The window split for a budget of `n_top` blocks.  A budget too small to hold 16 + 48 falls back to the
/// control partition (no sink, no local), so a --qsa-top override can never be made to reserve more than it has.
inline constexpr QsaWindow qsa_window(int n_top = kQsaTopBlocks) {
    if (n_top <= kQsaWindowSinkBlocks + kQsaWindowLocalBlocks) return QsaWindow{0, n_top > 0 ? n_top : 0, 0};
    return QsaWindow{kQsaWindowSinkBlocks, n_top - kQsaWindowSinkBlocks - kQsaWindowLocalBlocks,
                     kQsaWindowLocalBlocks};
}

/// The partition this build selects with.  The one read of kQsaWindowArm: off returns the control, spending the
/// whole budget on the top blocks, and the selector's sink/local parameters stay 0/0.
inline constexpr QsaWindow qsa_window_active(int n_top = kQsaTopBlocks) {
    return kQsaWindowArm ? qsa_window(n_top) : QsaWindow{0, n_top, 0};
}

/// The concrete ranges one selection emits, derived once so the host oracle and every device kernel apply the
/// same clamps.  `sink` head blocks and `local` tail complete blocks are reserved, `sparse` of the middle
/// [sink, n_complete - local) fills the rest of the budget, and the total is what the selector writes.  The
/// ranges can never overlap and the total never exceeds the budget, so a caller cannot reserve more slots than
/// the selection buffer holds.  With sink 0 and local 0 the result is the control: `total` is the top-k count
/// and the middle is the whole field.
struct QsaWindowSpan {
    int sink = 0;       ///< blocks [0, sink) always selected
    int local = 0;      ///< blocks [mid_last, n_complete) always selected
    int mid_first = 0;  ///< first middle block, == sink
    int mid_last = 0;   ///< one past the last middle block, == n_complete - local
    int mid = 0;        ///< middle blocks to rank
    int sparse = 0;     ///< middle blocks the budget keeps
    int total = 0;      ///< sink + sparse + local: the number of ids the selection emits
};

/// The window's ranges for `n_complete` scored blocks, a top budget of `n_top`, and the requested reservation.
/// QSA_HD so the host oracle and the device kernels run the very same arithmetic; the clamps are the host rule
/// written once: the budget is capped at kQsaTopBlocks, the sink at the field and the budget, and the local at
/// what the field and the budget leave after the sink.
QSA_HD inline constexpr int qsa_min_i(int a, int b) { return a < b ? a : b; }

QSA_HD inline constexpr QsaWindowSpan qsa_window_span(int n_complete, int n_top, int sink_blocks,
                                                      int local_blocks) {
    QsaWindowSpan s;
    const int n = n_complete < 0 ? 0 : n_complete;
    const int budget = qsa_min_i(n_top < 1 ? 0 : n_top, kQsaTopBlocks);
    if (sink_blocks <= 0 && local_blocks <= 0) {
        // The control: no reservation, the whole field is the middle, and the top-k count is min(n_top, n),
        // exactly the selector's old k.  Read n_top unclamped so the control is the pre-window selection even
        // for an out-of-range budget the caller should never pass.
        s.mid_last = n;
        s.mid = n;
        s.sparse = n_top > 0 ? qsa_min_i(n, n_top) : 0;
        s.total = s.sparse;
        return s;
    }
    s.sink = qsa_min_i(sink_blocks > 0 ? sink_blocks : 0, qsa_min_i(n, budget));
    const int room = budget - s.sink;
    s.local = qsa_min_i(local_blocks > 0 ? local_blocks : 0, qsa_min_i(n - s.sink, room));
    s.mid_first = s.sink;
    s.mid_last = n - s.local;
    s.mid = s.mid_last > s.mid_first ? s.mid_last - s.mid_first : 0;
    s.sparse = qsa_min_i(s.mid, budget - s.sink - s.local);
    s.total = s.sink + s.sparse + s.local;
    return s;
}

/// The indexer cache's storage.  q4_0 is the engine default: 72 bytes a 128-key instead of f16's 256, so 11
/// layers cost 3.5x less VRAM and the score reads 3.5x fewer bytes.  q8_0 and f16 stay selectable.
/// The 2026-12-06 report that q4_0 and q8_0 repeated tool calls was a packed-pool bug, not a precision limit:
/// qsa_pool_packed_kernel() compared a chunk's block against the block count instead of first_block + count,
/// so every packed pool after the first chunk was skipped.  Fixed there; q4_0 ships as the default again.
enum class QsaCacheFmt : int { kF16 = 0, kQ8_0 = 1, kQ4_0 = 2 };
inline constexpr QsaCacheFmt kQsaCacheDefault = QsaCacheFmt::kQ4_0;

/// Bytes of one `dim`-wide key in `fmt`.  q4_0: dim/2 quants then dim/32 half scales; q8_0: dim codes then
/// dim/32 half scales; f16: dim halves.  The scales trail the quants, one array a key.
inline int qsa_key_bytes(int dim, QsaCacheFmt fmt) {
    if (dim <= 0 || dim % 32 != 0) return 0;
    if (fmt == QsaCacheFmt::kF16) return dim * 2;
    return (fmt == QsaCacheFmt::kQ8_0 ? dim : dim / 2) + (dim / 32) * 2;
}

inline const char* qsa_cache_fmt_name(QsaCacheFmt fmt) {
    return fmt == QsaCacheFmt::kF16 ? "f16" : (fmt == QsaCacheFmt::kQ8_0 ? "q8_0" : "q4_0");
}

/// The indexer rotation arm.  HYPER_QWEN4_IDX_ROTATE is read once, on the first call:
///   0        the control: no rotation anywhere, bit-identical to the cache before this arm
///   > 0      force it on for every format (an experiment override)
///   unset    on for q4_0 (outliers dominate its 4-bit round), off for q8_0 and f16 (it buys nothing there)
/// The transform is the same orthonormal Hadamard the KV cache's --kv-rotate uses; see the order note at the
/// top of this file.  A fixed matrix, so it is position independent.
inline bool idx_rotate(QsaCacheFmt fmt) {
    static const int arm = [] {
        const char* v = std::getenv("HYPER_QWEN4_IDX_ROTATE");
        return v == nullptr ? -1 : std::atoi(v);
    }();
    if (arm == 0) return false;
    if (arm > 0) return true;
    return fmt == QsaCacheFmt::kQ4_0;
}

/// The basis an indexer cache is written in.  HYPER_QWEN4_IDX_ROTATE changes what a stored raw and pooled key
/// means, so a cache is only comparable with a cache in the same basis.  0 is the basis every cache had before
/// the rotation arm existed (and the basis a saved conversation that carries no basis field is read as); 1 is
/// rotated.  A session file stores the basis the run that wrote it was actually in, so a resume in another
/// basis is refused and read again from the prompt instead of silently mixing the two.
inline constexpr int kQsaBasisPlain = 0;    ///< no transform: the pre-rotation basis
inline constexpr int kQsaBasisRotated = 1;  ///< Hadamard-rotated keys and pooled keys

inline int qsa_basis_of(bool rotate) { return rotate ? kQsaBasisRotated : kQsaBasisPlain; }

/// The basis a run with this indexer format writes: the arm's own decision (idx_rotate).
inline int qsa_idx_basis(QsaCacheFmt fmt) { return qsa_basis_of(idx_rotate(fmt)); }

inline const char* qsa_basis_name(int basis) { return basis == kQsaBasisRotated ? "rotated" : "unrotated"; }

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

/// Whether one row's attention selects by the indexer.  A trunk row follows the rule its mode and length set.  A
/// row of block 40, the MTP drafter, follows the same rule: its reference layer is a QSA layer (kQsaCacheLayers
/// counts it), so a draft above kQsaSparseAbove selects the top blocks, not the whole prefix.  The positioned
/// control HYPER_QWEN4_MTP_QSA=0 keeps the drafter dense, which is what it ran before 2026-12-05.
inline bool qsa_selection_runs(bool mtp_row, long long end, int qsa_mode, bool pool, bool mtp_qsa) {
    if (qsa_mode == 0 || !pool) return false;
    if (mtp_row && !mtp_qsa) return false;
    return qsa_mode >= 2 || end > kQsaSparseAbove;
}

/// The drafter's selection, from the environment, read once.  Default on; HYPER_QWEN4_MTP_QSA=0 is the control.
inline bool mtp_qsa_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_MTP_QSA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

/// Whether the indexer may select on the card for this call.  The host KV tier resolves each
/// selected block to a slab row on the host, so it reads the selection from idx_hsel_.  That is a
/// copy-back, not a reason to score and select every row on the CPU: idx_run() runs the card
/// selector and copies the rows to the host before the tier walks them.  A card selection used to
/// leave idx_hsel_ empty and the tier's first row read a null pointer (the 2026-12-09 crash), so
/// the copy-back is what makes the card arm safe with the host tier on.  The flag is still a
/// control arm: HYPER_QWEN4_QSA_SELECT=0 keeps the CPU selector.
inline bool qsa_device_select(bool host_kv_tier, bool host_select_flag, bool workspace_ready,
                              bool device_slots) {
    (void) host_kv_tier;
    if (host_select_flag) return false;
    return workspace_ready && device_slots;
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
/// Under HYPER_QWEN4_IDX_TIER the raw array is not on the card: the host raw store (attention/qsa/
/// raw_store.hpp) holds it in its three tiers, keyed by (sequence, layer, position), so two sequences
/// bound at once never share a ring, an arena page or a row counter.  The layout below then describes
/// only the pooled array the engine allocates.
struct QsaCacheLayout {
    int64_t n_ctx = 0;          ///< tokens the cache holds
    int ratio = kQsaRatio;      ///< compress_ratios on this layer
    int elem_bytes = kQsaCacheElemBytes;
    QsaCacheFmt fmt = QsaCacheFmt::kF16;  ///< the storage; q4_0 for the engine's default
    int key_bytes = 0;          ///< bytes of one dim-wide key in `fmt`
    int64_t n_blocks = 0;       ///< complete blocks that fit: ceil(n_ctx / ratio)
    size_t raw_bytes = 0;       ///< n_ctx * key_bytes
    size_t pooled_bytes = 0;    ///< n_blocks * key_bytes
    size_t total_bytes = 0;     ///< raw_bytes + pooled_bytes

    bool valid() const { return n_ctx >= 0 && ratio >= 1 && elem_bytes >= 1 && key_bytes > 0; }
    /// Byte offset of token `pos`'s raw key from the cache base.
    size_t raw_ptr_offset(int64_t pos) const;
    /// Byte offset of block `block`'s pooled key from the cache base (the raw array comes first).
    size_t pooled_ptr_offset(int64_t block) const;
};

QsaCacheLayout qsa_cache_layout(int64_t n_ctx, int ratio = kQsaRatio, int elem_bytes = kQsaCacheElemBytes);

/// The format-aware layout.  `fmt` sets the key width (qsa_key_bytes), so the raw and pooled arrays are packed
/// and the offsets are exact.  q4_0 at 131072 is 11.5 MiB a layer against f16's 40 MiB.
QsaCacheLayout qsa_cache_layout_fmt(int64_t n_ctx, int ratio = kQsaRatio, QsaCacheFmt fmt = kQsaCacheDefault);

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

/// The complete blocks a whole call can finish: `rows` queries starting at `pos0` end at pos0 + rows, so every
/// block whose last token is inside the call is complete, (pos0 + rows) / ratio.  This is the eager prompt
/// path's stride: no row of the call can complete a later block, so scoring past it is wasted work.  It also
/// bounds every row: qsa_complete_blocks(pos0 + r) <= qsa_call_blocks(pos0, rows) for 0 <= r < rows.
inline constexpr int64_t qsa_call_blocks(int64_t pos0, int64_t rows, int ratio = kQsaRatio) {
    if (pos0 < 0 || rows <= 0 || ratio < 1) return 0;
    return (pos0 + rows) / ratio;
}

/// The one block stride a call's score kernel and its selector both use, in blocks.  A recorded launch keeps
/// the room() band's count (`room_tokens` / ratio): its grid was baked for a whole power-of-two position band
/// and a replayed graph must not change it.  An eager call has no baked grid, so it uses its own complete-block
/// count and scores no block it cannot finish.  Both call sites read this single result, so the two strides
/// can never disagree - a narrower score stride against a wider selector stride once mis-selected mid-prompt.
inline constexpr int64_t qsa_score_stride(bool recorded, int64_t pos0, int64_t rows, int64_t room_tokens,
                                          int ratio = kQsaRatio) {
    if (ratio < 1) return 0;
    return recorded ? (room_tokens > 0 ? room_tokens / ratio : 0) : qsa_call_blocks(pos0, rows, ratio);
}

/// Choose the top `n_top` (default 512) of `n_complete` scored blocks, plus the tail.
/// score[b] belongs to block b; only complete, already-scored blocks are passed.  Ties break by the lower
/// block index.  False on a bad argument: n_complete < 0, n_complete beyond the complete blocks at pos,
/// or n_top < 1.  The tail is set even when every score is negative; it is never scored.
///
/// `sink_blocks` and `local_blocks` run the KV selection window: blocks [0, sink) and the last
/// `local` complete blocks are emitted whether or not they rank, and the rest of the budget is the top
/// blocks of the middle.  The result stays ascending, deduplicated, inside kQsaTopBlocks, and the trailing
/// incomplete block is always kept.  Both default to 0, which is the control: the selection is the same
/// bytes the selector produced before the window existed.
bool qsa_select(const float* score, int n_complete, int64_t pos, QsaSelection* out,
                int ratio = kQsaRatio, int n_top = kQsaTopBlocks, int sink_blocks = 0,
                int local_blocks = 0);

// ---------------------------------------------------------------------------------------------- device (CUDA)
// attention/qsa/pool.cu, qsa/score.cu and qsa/select.cu.  Pool, score and selection run on the card;
// qsa_select above stays the host oracle.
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
// `at` is a device position, non-null in a recorded launch: the step reads the row's place from the card when
// the graph runs, instead of the host's pos0 baked in at capture.  A recorded graph is replayed at another
// position, so a host position there would be stale.
void qsa_store_raw_f16(const float* raw, uint16_t* cache, int64_t pos0, int rows, int dim, void* stream,
                       const long long* at = nullptr);
void qsa_query_f16(const float* raw, const float* gamma, int64_t pos0, int rows, float theta_scale, float eps,
                   float* out, void* stream, const long long* at = nullptr);
void qsa_pool_f16(const uint16_t* cache, size_t pooled_off, int ratio, int rotary, const float* gamma,
                  float theta_scale, int64_t first_block, int n_blocks, float eps, void* stream,
                  const long long* at = nullptr, int rows = 0);
/// The window's scores in one launch.  For a prompt batch (more than 8 rows) the default is the warp kernel: a warp
/// owns a row and holds the whole key in registers, with no shared tile and no barrier in its block loop.  For a
/// decode window (1..8 rows) the default is the window kernel: one CTA a row, each of its four warps on a quarter of
/// the row's block chunk, so the card is filled instead of one CTA reducing one dot at a time through the shared
/// tree.  The per-dot accumulation order is unchanged, so the scores are bit-identical across the arms.
///
/// HYPER_QWEN4_QSA_SPLIT selects the A/B arm and is read once, on the first call:
///   unset    a warp a row above 8 rows, the window kernel at or below (the default)
///   0        the oldest one-CTA-a-row grid
///   1        the key-stationary kernel for more than one row, the split row grid for one row
///   other    the split row grid (HYPER_QWEN4_QSA_SPLIT=2, the arm before the warp kernel)
/// HYPER_QWEN4_QSA_ROWSCORE=0 keeps a decode window on the split row grid, so the two run on one binary.
/// All the arms write the same bytes for the same inputs; only the CTA mapping and loop nesting differ.
void qsa_score_f16(const float* q_heads, const uint16_t* pooled, float* score, int score_stride, int rows,
                   int64_t pos0, int n_blocks, float scale, void* stream, const long long* at = nullptr);

// ------------------------------------------------------------------------------- packed cache (q4_0, q8_0)
// The same steps over a packed indexer cache.  The key layout is qsa_key_bytes(): quant bytes then the
// dim/32 half scales.  A null fmt (the default) is q4_0.  f16 forwards to the routines above, so a caller can
// hold one format value and never branch.  These kernels keep the arithmetic of the f16 ones: the raw key is
// quantised once, the pool dequantises, means, norms, ropes and requantises, and the score dequantises a value
// at a time.  The two default score arms (a warp a row above 8 rows, a CTA a row at or below) carry every
// format; the f16-only A/B arms stay f16.  One packed arm chooses its kernel by flag: HYPER_QWEN4_SCORE_KEYS=1
// puts a prompt (more than 8 rows) on the key-stationary kernel, which reads a block's key once for a tile of
// 8 rows instead of once a row (26.5 GB a 1024-row chunk at 1M against 212 GB); unset or 0 is today's kernel,
// and a decode window or any shape the tile cannot serve falls back to it.  The scores are bit-identical to
// the default: same per-dot products, same shuffle steps, same head order, same scale.
void qsa_store_raw_fmt(const float* raw, void* cache, int64_t pos0, int rows, int dim, QsaCacheFmt fmt,
                       void* stream, const long long* at = nullptr);
void qsa_pool_fmt(const void* cache, size_t pooled_off, int ratio, int rotary, const float* gamma,
                  float theta_scale, int64_t first_block, int n_blocks, float eps, void* stream,
                  const long long* at = nullptr, int rows = 0, QsaCacheFmt fmt = kQsaCacheDefault);
void qsa_score_fmt(const float* q_heads, const void* pooled, float* score, int score_stride, int rows,
                   int64_t pos0, int n_blocks, float scale, void* stream, const long long* at = nullptr,
                   QsaCacheFmt fmt = kQsaCacheDefault);

/// The kernel a qsa_score_f16 call of `rows` rows takes.  The dispatch below and the score test both read this
/// decision, so a test pins the arm that a decode step really runs and the two can never drift.
///   kQsaScoreSplitRow   the row-split shared-tree kernel, a CTA a row with the blocks split across the grid
///   kQsaScoreOneCta     the same kernel with one CTA a row (HYPER_QWEN4_QSA_SPLIT=0)
///   kQsaScoreWarpRow    the warp kernel, one warp a row (a prompt batch's default, above 8 rows)
///   kQsaScoreKeystat    the key-stationary kernel, a CTA a (row tile, block chunk) (HYPER_QWEN4_QSA_SPLIT=1)
///   kQsaScoreWarpBlocks the window kernel, one CTA a row and its four warps on quarters of the row's blocks (a
///                       decode window's default, 1..8 rows; HYPER_QWEN4_QSA_ROWSCORE=0 restores the split row grid)
// ------------------------------------------------------------------------------- tensor-core score arm
// HYPER_QWEN4_IDX_TC is the rectified head score on the tensor cores (wmma m16n16k16, fp32 accumulate).  Read
// once, off by default: unset or 0 keeps every kernel unchanged as the control.  1 takes the tensor-core path
// when qsa_score_tc_allowed() says yes, else falls through to the control with no cost.
//
// ORDERING GUARANTEE, stated so nobody assumes it silently.  The control reduces a head's 128-value dot as
// (q0k0 + q2k2) + (q1k1 + q3k3) at lane l, then shfl_down steps 16..1, all __fmul_rn/__fadd_rn.  The
// tensor-core path stages the query and the dequantised key as fp16 and lets the mma unit accumulate in fp32 in
// its own k-tree, so it rounds once a product and sums in a different order: it is NOT bit-identical.  A score
// differs by ~1e-3 relative, so the top-512 set is identical unless two blocks are within that band.  The arm
// stays off until a run measures it; the test pins this tolerance and the selection equality, not a silent
// reorder.
bool qsa_score_tc_arm();

/// The gate for the tensor-core path: the two packed indexer formats (f16 forwards to the control) and the
/// lane's qsa_tc tier (sm_80 or newer), looked up in platform/gpu_tier.hpp.  `cc` is the compute capability
/// as an int (86 for 8.6), the form device_cc() returns.  Pure, so a test reads the same decision.
bool qsa_score_tc_allowed(QsaCacheFmt fmt, int cc);

/// Test hook: -1 follows HYPER_QWEN4_IDX_TC, 0 forces the control, 1 forces the gate.  The engine never calls it.
void qsa_score_tc_force(int v);

/// 1 when the last qsa_score_fmt call launched the tensor-core kernel, else 0.  The test asserts it, so removing
/// the arm fails rather than passing a self-comparison.
int qsa_score_tc_last_path();

/// HYPER_QWEN4_SCORE_KEYS, read once, off by default: 1 takes the packed key-stationary prompt kernel, so a
/// block's pooled key is read once for a tile of 8 rows instead of once a row.  Read once and exposed, so a
/// test pins the arm the engine really runs.
bool qsa_score_keys_arm();

enum QsaScoreArm {
    kQsaScoreSplitRow = 0,
    kQsaScoreOneCta = 1,
    kQsaScoreWarpRow = 2,
    kQsaScoreKeystat = 3,
    kQsaScoreWarpBlocks = 4,
};
int qsa_score_arm(int rows);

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
    // The capture-safe two-pass arm's scratch: one key array a row (pass A), one candidate array a row, and one
    // bitmap a row.  Allocated with the workspace, so a recorded launch allocates nothing.
    uint64_t* tp_keys = nullptr;    ///< device: uint64_t[kQsaSelectRowsCap * max_blocks]
    uint64_t* tp_cand = nullptr;    ///< device: uint64_t[kQsaSelectRowsCap * kQsaSelectSlicesCap * kQsaTopBlocks]
    uint32_t* tp_bmp = nullptr;     ///< device: bitmap[kQsaSelectRowsCap], one per row
    // The long decode pair's scratch (HYPER_QWEN4_QSA_MULTI): qsa_multi_scratch_ints() int32 words, one
    // query's counters a query.  Allocated with the workspace so no launch allocates; null only when a build
    // carries no multi-CTA kernels, and mt_ready() is the one read of that.
    int32_t* mt = nullptr;          ///< device: int32[qsa_multi_scratch_ints(kQsaSelectRowsCap)]

    bool ready() const { return keys != nullptr && bmp != nullptr && scratch != nullptr && d_sel != nullptr; }
    /// True when the capture-safe two-pass scratch is present; a workspace that lacks it keeps the row kernel.
    bool tp_ready() const { return tp_keys != nullptr && tp_cand != nullptr && tp_bmp != nullptr; }
    /// True when the long decode pair's scratch is present; a workspace that lacks it keeps today's kernels.
    bool mt_ready() const { return mt != nullptr; }
};

/// Device bytes for a workspace over `max_blocks` blocks; 0 on a negative count.
size_t qsa_select_workspace_bytes(int max_blocks);

/// Allocate the workspace once.  Returns false on a bad argument or an allocation failure.
bool qsa_select_workspace_init(QsaSelectWorkspace* ws, int max_blocks, void* stream = nullptr);

/// Free the workspace.  Safe on an empty struct.
void qsa_select_workspace_destroy(QsaSelectWorkspace* ws);

/// Device-only selection, no host copy and no sync.  The caller must have sized ws for >= n_complete.  `at` is a
/// device position, non-null in a recorded launch: the tail and the row's place come from the card.
///
/// `sink_blocks`/`local_blocks` run the same KV selection window the host oracle does: the head blocks and the
/// last complete blocks are reserved and the rest of the budget ranks the middle, with the ranges derived by
/// qsa_window_span() so the card and the host cannot disagree.  Both default to 0, the control: the selection is
/// the pre-window top-k, byte for byte.  False on a bad argument, an unusable workspace, or a window this lane
/// cannot run (refused by name through platform/gpu_tier.hpp).
bool qsa_select_device(const float* d_score, int n_complete, int64_t pos, QsaSelection* d_out,
                       const QsaSelectWorkspace* ws, int ratio = kQsaRatio, int n_top = kQsaTopBlocks,
                       void* stream = nullptr, const long long* at = nullptr, int sink_blocks = 0,
                       int local_blocks = 0);

/// Selection for `rows` queries in one launch.  Row r scores `d_score + r * score_stride` (score_stride is
/// the score array's row length), starts at pos0 + r and writes d_out[r].  Each row takes the same one-CTA
/// path as qsa_select_device, so its selection is identical to a per-row call; only the launches differ.
/// The scratch is allocated once (a few MiB) and reused.  False when the batch cannot run, so the caller can
/// fall back to one launch a row.  No host copy and no sync.  `at` as qsa_select_device's.
bool qsa_select_device_rows(const float* d_score, int score_stride, int rows, int64_t pos0, QsaSelection* d_out,
                            const QsaSelectWorkspace* ws, int ratio = kQsaRatio, int n_top = kQsaTopBlocks,
                            void* stream = nullptr, const long long* at = nullptr, int sink_blocks = 0,
                            int local_blocks = 0);

/// The same selection, written straight into the mask kernel's own layout, in one launch: row r's block ids go to
/// d_sel + r * sel_stride in ascending order and padded with -1 from n_block to sel_stride, and
/// d_tail[2r], d_tail[2r+1] are the trailing block's first and last position.  Selection is identical to
/// qsa_select_device_rows (the same body, the same tie-break); only the output shape differs.
///
/// This is the packing qwen4.cpp used to do with a memset and three 2-D device copies per decode step: one launch
/// where five operations used to be enqueued.  sel_stride must hold n_top ids (kQsaTopBlocks in the engine) so a
/// row's row is never shorter than the selection.  False when the batch cannot run, so the caller keeps the old
/// path.  No host copy and no sync.  `at` as qsa_select_device_rows's.
///
/// A recorded launch (`at` non-null) takes the capture-safe two-pass selector when the row's context is at or above
/// the cooperative floor: pass A writes each (row, slice) segment's local top-k into the workspace and pass B
/// merges them.  Both are plain launches, so the launch is capturable and the top-k set and its tie-break are the
/// one-CTA selector's exactly.  HYPER_QWEN4_SELECT_CAPTURE=0 is the control: it keeps the one-CTA-a-row kernel on
/// a recorded launch, today's behaviour.  An eager launch (`at` null) is unchanged: it keeps the cooperative grid.
bool qsa_select_device_rows_packed(const float* d_score, int score_stride, int rows, int64_t pos0, int32_t* d_sel,
                                   int sel_stride, int32_t* d_tail, const QsaSelectWorkspace* ws,
                                   int ratio = kQsaRatio, int n_top = kQsaTopBlocks, void* stream = nullptr,
                                   const long long* at = nullptr, int sink_blocks = 0, int local_blocks = 0);

/// Whether a packed row-batch takes the cooperative multi-CTA selector instead of the one-CTA-a-row kernel.  A
/// decode window at a long context does; a short context or a card without cooperative launch does not.  A test
/// reads the same decision the engine takes.
bool qsa_decode_coop_select(int rows, int n_complete, bool coop);

/// Allocate the row-batched selector's per-CTA scratch once, before any launch is recorded.  A CUDA graph
/// capture cannot allocate, so a recorded Qwen4 layer calls this at load: the scratch is sized for the widest
/// grid the card takes at `max_blocks`, and no later call frees or allocates it.  False on a bad argument or an
/// allocation failure (a caller may ignore it: the rows path then declines and the per-row one runs).
bool qsa_select_rows_prepare(int max_blocks);

// --------------------------------------------------------------------------- long decode (multi-CTA pair)
// Strata's answer to an O(ctx) select, STRATA_SELECT_LONG (its core/verify.cpp:226-243, the scratch carve at
// :1347-1348): a decode window's top-k runs several CTAs a query (block_topk_multi_hist/count/emit, six plain
// launches through a caller-sized int32 scratch) and its block scores come from a shuffle-free 32-block tile
// (block_scores_dx_kernel).  Both keep the plain kernels' ids and score bits.  Upstream gates the arm on the
// scratch size: qsa_topk_multi_scratch_ints() returns 0 in a build without those kernels, so the caller carves
// no scratch, no second graph is captured, and the arm is refused by name (verify.cpp:235-238).
//
// HYPER_QWEN4_QSA_MULTI arms the same pair here, read once and OFF by default.  The pair is carried since
// 2026-12-10: the score half is the staged 32-block tile (score.cu, qsa_score_packed_stage_kernel) and the
// select half is hist/count/emit over a query's block ranges across kQsaMultiCtas CTAs (select.cu).  Both
// keep the plain kernels' ids and score bits: every key is the one qsa_order_key, and k comes from the same
// qsa_window_span(), so a selection the pair takes is the one-CTA selection byte for byte.  The pair reads a
// row's place from the card (`p[0] + row`), so a caller hands it a device position (Engine::at_); a call with
// no device position keeps today's kernels.  The arm stays off because a multi-CTA select is correctness and
// capture hygiene, and the measured A/B against 81 us has not been run.
inline constexpr int kQsaMultiCtas = 32;         ///< CTAs a query, at most (upstream MT_NMAX)
inline constexpr int kQsaMultiMaxQueries = 16;   ///< a call above this fills the card with one CTA a query
inline constexpr bool kQsaMultiKernels = true;   ///< this build carries the long decode pair
inline constexpr bool kQsaMultiArmDefault = false;  ///< the arm is off; no build may default it on unmeasured

/// HYPER_QWEN4_QSA_MULTI, read once: true only for a non-zero value and only in a build that carries the pair.
/// A build without it prints the reason once and stays off, exactly as upstream's select_long_on() does.
bool qsa_multi_arm();

/// The int32 word count the long decode pair's scratch needs for `nq` queries: 0 when this build carries no
/// multi-CTA kernels, else one upstream-shaped block of counters a query.  The workspace is sized with it.
int64_t qsa_multi_scratch_ints(int64_t nq);

/// The gate a call passes before the pair may take it: the arm on, the scratch present, a decode window, and a
/// block count past the point where one CTA a row stops paying.  Pure, so a test reads what the engine reads.
bool qsa_multi_ok(int rows, int score_stride, const QsaSelectWorkspace& ws);

/// The one place the long decode pair can take a call, asked before the capture pair in the packed row-batch
/// selector.  False keeps today's path, unchanged: the arm off, the pair's scratch absent, a shape it does not
/// carry, a KV selection window, or a call with no device position all fall through to today's kernels.
bool qsa_multi_select_rows_packed(const float* d_score, int score_stride, int rows, int64_t pos0, int32_t* d_sel,
                                  int sel_stride, int32_t* d_tail, const QsaSelectWorkspace* ws, int ratio,
                                  int n_top, void* stream, const long long* at, int sink_blocks,
                                  int local_blocks);

/// Run the device selection and bring the result back to `out`.  Blocks until the copy is done.
/// False on a bad argument (as qsa_select refuses), a workspace too small, or a CUDA error.
bool qsa_select_gpu(const float* d_score, int n_complete, int64_t pos, QsaSelection* out,
                    const QsaSelectWorkspace* ws, int ratio = kQsaRatio, int n_top = kQsaTopBlocks,
                    void* stream = nullptr, int sink_blocks = 0, int local_blocks = 0);

}  // namespace hyper::qwen4
