// src/hyper/qwen4.hpp - Qwen4-35B-A3B (llama.cpp architecture "qwen4exp").
//
// A hybrid: 30 gated-delta-net layers and 11 full-attention layers (3, 7, ..., 39 and block 40, the MTP
// block).  Every layer routes to 256 experts (top 8) beside a gated shared expert, and every layer carries
// four hyper-connection residual streams.  The metadata is read by qwen4_layout.hpp; every number comes from
// RAW/plan/qwen4-2026-12-04/FACTS.md, not from the 2560-wide Flash-Next variant the tree's inherited kernels
// were written for.
//
// Phase 3: dense prefill and decode.  The four hyper-connection streams are the unit's own read/write: the
// grouped 2048 RMSNorm with the folded 8192 gamma, the 256-rank gate, the mean over streams, and the
// 2*sigmoid inject (qwen4_hc.hpp/cu).  QSA selection (the indexer), the PLE n-gram table and the MTP
// drafter are later phases; below 2051 tokens QSA's selection is the whole causal prefix, so dense attention
// is exact there, and the draft block is turned off until phase 8.
//
// Overridden virtuals:
//   load_geometry()        reads and validates the qwen4exp metadata through read_qwen4_shape().
//   load_layer()           loads a block's tensors from FACTS.md into this unit's own Dev buffers.
//   load_drafter()         block 40's nextn tensors would be loaded by load_layer(); the draft is off.
//   check_draft_block()    block 40 must be full attention with a MoE FFN, never a GDN block.
//   begin_pass()           sizes this unit's block table (the base calls it before every load pass).
//   recurrent_floats()     the 30 GDN layers' convolution and delta state.
//   alloc_caches()         per-attention KV (q4_0 default, 6,336 B a token), GDN state, indexer pool.
//   assign_scratch()       the GDN and attention scratch, one arena (a layer is one or the other).
//   widest()               8192: the GDN convolution width.
//   streams()              4: the four hyper-connection residual streams.
//   save_layer()           a GDN layer's convolution and delta state.
//   card_row_bytes()       one row of every attention cache, in the selected KV format.
//   save_card_rows()       a session's KV rows; the indexer pool is not saved yet (phase 6).
//   load_card_rows()       the same in reverse.
//   output_norm_name()     "output_hc_norm.weight": the final norm is four streams wide, not n_embd.
//   output_norm_width()    4 * n_embd; output_rows() reads its first n_embd lanes.
//   layer_head()/layer_tail()/output_rows()  the trunk's read, write and final norm.
//   route()/moe_shared()   256 experts, top 8, softmax, renormalized, plus the gated shared expert.
//
// Deferred, all throwing "qwen4exp: forward pass is not ported yet (phase N)":
//   block_attend(), block_rows(), draft_step() - the MTP block is phase 8 and the draft is off until then.
#pragma once

#include "engine.hpp"
#include "qwen4_layout.hpp"
#include "qwen4_ple.hpp"

namespace strata::poly {

class Qwen4 final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void load_drafter() override;
    void check_draft_block() override;
    void begin_pass() override;
    size_t recurrent_floats() const override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 4; }
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    size_t extra_bytes() const override;
    void load_extra(const uint8_t* src, int64_t pos) override;

    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    void moe_shared(const Layer& L, int il, int n) override;
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;
    void draft_step(int32_t token, int i) override;

    const char* output_norm_name() const override { return "output_hc_norm.weight"; }
    int output_norm_width() const override { return n_embd_ * 4; }

private:
    struct Block;
    void gdn(Block& B, int n);
    void attn(Block& B, int64_t pos, int n);
    void attn_store(Block& B, int64_t pos, int n);
    /// The four-stream read: Xh from resid (n rows, stream-major), h0 the branch input, b the inject (null: none).
    void hc_mix(const float* resid, const Dev& norm, const Dev& down_inject, const Dev& up, float* b, float* h0,
                int n);
    /// Q8_1 forms of xn_ for the branch and the router.
    void quant_xn(int n);
    /// The per-layer embedding for `n` rows from pos_: gather rows (head-slowest), key/value, the grouped
    /// norm, the gate, the conv and the add into r_ (block 1 only).
    void ple_apply(int n);
    /// The QSA indexer for an attention layer: store the raw keys, pool the blocks that complete in this call,
    /// score every complete block and select per row.  Fills the mask used by attn() above 2048 tokens.
    void idx_run(Block& B, int64_t pos, int n);
    /// One sequence's n-gram predecessors, kept so a decode step hashes against the real two tokens.
    struct PleSeq {
        int64_t pos = -1;      ///< the position after the last token hashed
        int32_t tok[2] = {-1, -1};  ///< the tokens at pos-2 and pos-1; below 0 means absent
    };

    /// A layer's weights beyond the Layer base, the GDN state pointers and the KV cache.
    struct Block {
        bool gdn = false;   ///< gated delta net; else full attention over the cache
        // Gated delta net: q, k, v and the output gate are one [2048, 12288] matrix, split at load into
        // its first 8192 rows (q|k|v) and its last 4096 (z).  beta|alpha are one [2048, 64] matrix split
        // the same way, beta's 32 rows first.
        Dev wqkv, wz, conv, alpha, beta, a, dt, norm, wo;
        float* past = nullptr;   ///< the convolution's: 3 * conv_dim
        float* s = nullptr;      ///< v_heads * s_dim * s_dim
        // Full attention: q is [query(256) | gate(256)] per head.
        Dev wq, wk, wv, wo_attn, q_norm, k_norm;
        // Indexer (QSA): BF16 projections and the two 128-wide norms.  idx_pool is the f16 indexer cache the
        // layout in qwen4_qsa.hpp sizes: raw keys per token, then pooled keys per complete block.
        Dev idx_q, idx_k, idx_qn, idx_kn;
        uint8_t* idx_pool = nullptr;
        size_t idx_raw_bytes = 0;
        int64_t idx_pool_rows = 0;
        // Hyper-connections: two branch ups, two down/inject matrices, two norms (phase 5).
        Dev hc_attn_up, hc_attn_down_inject, hc_attn_norm;
        Dev hc_ffn_up, hc_ffn_down_inject, hc_ffn_norm;
        // Per-layer embedding (block 1 only); the 10.73 GiB table itself is never touched here (phase 7).
        Dev ple_key, ple_value, ple_conv, ple_norm_key, ple_norm_query, ple_norm_conv;
        // Block 40's MTP tensors (phase 8).
        Dev nextn_eh_proj, nextn_enorm, nextn_hnorm, nextn_hc_up, nextn_hc_down, nextn_hc_norm;
        Dev sh_gate_inp;   ///< the shared expert's gate
        // KV cache, exactly as Qwen35's Block names it (q4_0 default, q8_0 and fp16 opt-in).
        uint16_t* keys = nullptr;
        uint16_t* vals = nullptr;
        int8_t* k_codes = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t* v_codes = nullptr;
        uint16_t* v_scales = nullptr;
        uint8_t* k_quants = nullptr;
        uint16_t* k_qscales = nullptr;
        uint8_t* v_quants = nullptr;
        uint16_t* v_qscales = nullptr;
    };

    std::vector<Block> blocks_;
    Qwen4Shape shape_;
    Dev output_hc_up_, output_hc_down_;   ///< the final mix's projections (output_hc_norm is out_norm_)
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    float attn_scale_ = 0.f, theta_scale_ = 0.f;
    int s_dim_ = 0, k_heads_ = 0, v_heads_ = 0, d_inner_ = 0, conv_dim_ = 0;
    int n_gdn_ = 0, n_attn_ = 0;

    // Device scratch.  One arena holds the gated delta net's buffers and the attention's; a layer is one or
    // the other, so the two families may lie on top of each other (the offsets are in assign_scratch()).
    float* arena_ = nullptr;
    float *proj_ = nullptr, *qkv_ = nullptr, *z_ = nullptr, *alpha_ = nullptr, *beta_ = nullptr,
          *gated_ = nullptr, *ones_ = nullptr;
    float *qg_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr;
    float* score_ = nullptr;
    float* sg_ = nullptr;   ///< the shared expert's gate, n values a call
    int chunk_ = 1;   ///< rows of attention one launch of attend() takes
    // Hyper-connection scratch: the normalized streams, the merged 260-row product, its SiLU, the up gate,
    // and the two injects (one per module).  Held for all rows.
    float *hc_xh_ = nullptr, *hc_u_ = nullptr, *hc_lo_ = nullptr, *hc_gate_ = nullptr;
    float *hc_b_attn_ = nullptr, *hc_b_ffn_ = nullptr;

    // The PLE block (block 1).  The table itself is never here: ple_ streams 16 rows a token from the shard.
    static constexpr int kPleChunk = 32;    ///< rows the block's scratch holds at once
    static constexpr int kPleTaps = 4;      ///< ple.conv_kernel
    qwen4::PleTable ple_;
    bool ple_on_ = false;
    int ple_dim_ = 0;      ///< values in one n-gram row (the tensor's ne0)
    int ple_in_ = 0;       ///< the projection's input width: n_head * ple_dim_
    float* ple_emb_ = nullptr;    ///< kPleChunk * ple_in_
    float* ple_value_ = nullptr;  ///< kPleChunk * n_embd_
    int ple_hist_rows_ = 0;       ///< (taps - 1) * dilation
    float* ple_hist_ = nullptr;   ///< the conv's history, ple_hist_rows_ * hc * n_embd_
    float* ple_normbuf_ = nullptr;  ///< (hist_rows + kPleChunk) rows of hc * n_embd_
    float *ple_key_ = nullptr, *ple_keyn_ = nullptr, *ple_qn_ = nullptr, *ple_gated_ = nullptr,
          *ple_conv_ = nullptr;
    std::vector<PleSeq> ple_seq_;   ///< a sequence's predecessors, by bound index
    std::vector<std::vector<float>> ple_hist_host_;  ///< a copy a sequence switch restores
    int ple_hist_owner_ = -1;       ///< the bound sequence whose history is on the card
    uint64_t ple_bytes_before_ = 0;
    uint64_t ple_tokens_ = 0;

    // The QSA indexer (10 trunk attention layers).  0: off, 1: on, mask above 2048 (the task's rule),
    // 2: force the mask at any length (the short-context equivalence A/B).
    int qsa_mode_ = 1;
    float *idx_kraw_ = nullptr, *idx_qraw_ = nullptr, *idx_q_ = nullptr, *idx_score_ = nullptr;
    int32_t *idx_sel_ = nullptr, *idx_tail_ = nullptr;
    int64_t idx_score_rows_ = 0;    ///< rows the score buffer holds at once
    std::vector<float> idx_hscore_;     ///< pinned: one group's scores
    std::vector<int32_t> idx_hsel_;     ///< rows x kQsaTopBlocks, -1 unused
    std::vector<int32_t> idx_htail_;    ///< rows x 2
};

}  // namespace strata::poly
