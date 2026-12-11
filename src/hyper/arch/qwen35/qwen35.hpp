// src/hyper/arch/qwen35/qwen35.hpp - Qwen3.5 and Qwen3.6 with routed experts (llama.cpp architecture "qwen35moe"), and the models
// trained from them.
//
// One residual stream.  Three layers in four have a recurrent attention, the gated delta net; the fourth has
// attention over the keys and values of every token so far, with a rotary embedding and a gate on its output.
// Every layer's FFN is routed experts with a gated shared one.  One more block after the model's, with the plain
// attention, guesses a token ahead.
#pragma once

#include "runtime/engine.hpp"
#include "model/gdn_mma_control.hpp"
#include "cache/kv_host/kv_tier.hpp"

namespace hyper {

class Qwen35 final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    bool sees() const override { return !clover_; }
    bool reads_picture_rows() const override { return true; }
    void read_axes(int64_t pos, int n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void check_draft_block() override;
    size_t recurrent_floats() const override;
    // English answers write no token past 77,000, Chinese prose one in twenty past 131,072, and guesses from the
    // first 131,072 still write a Chinese answer faster than from all 248,320
    int guess_vocab() const override { return 131072; }
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;
    int head_key(int il, int n) const override;
    int64_t turn(int64_t row) const override;
    int block_mask() const override { return mask_; }
    void route_block(int il, float* scores, int n) override;
    void reset_tier() override;

private:
    /// A layer's weights beside the ones every architecture has (Layer), and its places in the state and caches.
    struct Block {
        bool gdn = false;   ///< the gated delta net; else attention over the cache
        Dev wo;
        // gated delta net
        Dev wqkv, wz, conv, dt, a, alpha, beta, o_norm;
        // Clover's, for a block of tokens that see each other (gdn_block()): the convolution's taps over the next
        // three tokens, and a head's logit scale and the bias and log factor of its weight on the state
        Dev conv_right, bd_scale, bd_hist_b, bd_hist_c;
        float* past = nullptr;   ///< the convolution's: 3 * conv_dim
        float* s = nullptr;      ///< v_heads * s_dim * s_dim
        // attention
        Dev wq, wk, wv, q_norm, k_norm;
        uint16_t* keys = nullptr;   ///< max_context * n_kv * head_dim, fp16
        uint16_t* vals = nullptr;
        // q8_0 cache (opt-in): codes are n_kv*head_dim int8 a row; scales are one fp16 per 32-value block
        // (n_kv*(head_dim/32) a row).  Used instead of keys/vals when Options::kv_format == kQ8_0.
        int8_t*   k_codes  = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t*   v_codes  = nullptr;
        uint16_t* v_scales = nullptr;
        // q4_0 cache (opt-in): quants are n_kv*head_dim/2 packed nibble bytes a row; qscales are one fp16 per
        // 32-value block (n_kv*(head_dim/32) a row).  Used instead of keys/vals when Options::kv_format == kQ4_0.
        uint8_t*  k_quants = nullptr;
        uint16_t* k_qscales = nullptr;
        uint8_t*  v_quants = nullptr;
        uint16_t* v_qscales = nullptr;
        Dev sh_gate_inp;   ///< the shared expert's gate
        int attn_ord = -1;  ///< dense attention ordinal (0..n_attn_-1); the tier layer index when armed
    };

    void gdn(Block& B, int n);
    void gdn_block_pass(Block& B, int n);
    void attn(Block& B, int64_t pos, int n);
    void attn_block_pass(Block& B, int64_t pos, int n);
    void attn_rows(Block& B, int n);
    void attn_store(Block& B, int64_t pos, int n);
    void attn_store(Block& B, int64_t pos, int n, const int32_t* axes, int64_t first);
    void turn_of(int64_t row, int32_t* thw) const;
    const int32_t* turns(int64_t pos, int n, int64_t* first);

    std::vector<Block> blocks_;   ///< one a layer of layers_
    bool clover_ = false;         ///< a Clover file (architecture clover_moe): text only, its ssm_a is A_log itself
    bool ssm_a_flipped_ = false;  ///< ssm_a is A_log and is negated and exponentiated at load; else it is the decay rate
    int mask_ = -1;               ///< Clover's mask token, which its block of guesses is filled with; -1: no block
    float coreset_ = 0.f;         ///< Clover: a block's tokens choose among the experts of this share of its weight
                                  ///< (moe_block_coreset_top_p); 0: among all
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    float attn_scale_ = 0.f;   ///< 1 / sqrt(head_dim_), the attention's scale at every layer
    float theta_scale_ = 0;   ///< a rotary pair turns by position * theta_scale^pair
    int sections_ = 1;        ///< the pairs the rotary embedding's three axes take in turn before they start over
    int32_t* axes_ = nullptr;         ///< positions on the three axes, when the rows have a picture among them: a
                                      ///< read's whole window (read_axes()), or else one call's
    size_t axes_rows_ = 0;            ///< the rows axes_ was sized for
    std::vector<int32_t> h_axes_;
    int64_t axes_pos_ = -1;           ///< the call axes_ holds: its first row, its rows and the pictures it was
    int axes_n_ = 0;                  ///< made for (images_set_)
    uint64_t axes_set_ = 0;
    int64_t axes_read_pos_ = -1;      ///< the read-wide map in axes_: its first row
    int axes_read_n_ = 0;             ///< its rows; 0: none
    uint64_t axes_read_set_ = 0;      ///< the pictures it was made for (images_set_)
    int s_dim_ = 0, k_heads_ = 0, v_heads_ = 0, d_inner_ = 0, conv_dim_ = 0;
    int n_gdn_ = 0, n_attn_ = 0;
    GdnMmaControl gdn_mma_;           ///< captured request and per-engine capability (HYPER_GDN_MMA=1)
    int chunk_ = 1;   ///< tokens the attention takes at a time

    // device scratch
    float *proj_ = nullptr, *qkv_ = nullptr, *z_ = nullptr, *alpha_ = nullptr, *beta_ = nullptr, *gated_ = nullptr;
    float *qg_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr,
          *score_ = nullptr, *sg_ = nullptr;
    float* awork_ = nullptr;   ///< a prompt batch's attention (attend_batch)
    float* q8w_ = nullptr;             ///< a q8 prompt batch's K and V blocks, dequantized to fp16 (kwork | vwork)
    size_t work_halves_ = 0;           ///< the halves of each of q8w_'s two halves (kQ8WorkRows rows at most)
    bool fattn_ = false;               ///< a prompt batch through fattn_q8() / fattn_q4() / fattn_f16() (HYPER_FATTN=0: never)
    bool fattn_q4_ = false;            ///< a q4_0 prompt batch through fattn_q4() (HYPER_FATTN_Q4=0: never)
    bool fdec_ = false;                ///< a few tokens through fdec_q8() / fdec_f16() (HYPER_FDEC=0: never)
    int64_t fdec_from_ = 0;            ///< ...once the cache holds this many positions (HYPER_FDEC=1: from the first)

    // 3-tier KV (HYPER_QWEN36_KV_TIER=1): small VRAM slab + authoritative host arena (blueprint §6).
    // Arm off = today's VRAM-resident cache byte for byte. The slab pointers B.* above point into
    // kv_slab_ planes when armed; stores still write VRAM, then the rows are copied slab -> arena.
    kv_host::KvTierQ35 kv_tier_;
    std::vector<std::vector<uint8_t*>> kv_slab_;  ///< [plane][attn_ord] device slab bases
    int kv_slots_ = 0;                            ///< slab slots a layer (ring size)
    int kv_planes_ = 0;                           ///< 4 (q4_0/q8_0) or 2 (fp16)
    int kv_epoch_ = 0;                            ///< ring_claim epoch, bumped per tiered attend
    float* kv_acc_ = nullptr;                     ///< running fold: acc (n*n_head*dim)
    float* kv_max_ = nullptr;                     ///< running fold: max (n*n_head)
    float* kv_sum_ = nullptr;                     ///< running fold: sum (n*n_head)
    float* kv_part_ = nullptr;                    ///< range scratch part (splits*kv_heads*32*dim)
    float* kv_ml_ = nullptr;                      ///< range scratch ml (2*splits*kv_heads*32)
    int kv_scratch_splits_ = 0;                   ///< splits the range scratch holds
    std::vector<int32_t> kv_blocks_;
    std::vector<int32_t> kv_slots_h_;
    std::vector<int> kv_slab_rows_;
    std::vector<uint8_t> kv_stage_h_;             ///< pinned staging for slab->arena copies (store rows)
    // Rolling KV (JIT preload): while chunk k folds on st_, chunk k+1 gathers host -> VRAM on
    // kv_copy_st_ into the other half of the sequence's ring quota. Events order the two streams;
    // no host sync in the loop. Created once with the slab in alloc_caches().
    void* kv_copy_st_ = nullptr;                  ///< copy stream the gathers run on (cudaStream_t)
    void* kv_ev_gather_[2] = {};                  ///< per ping-pong half: recorded on kv_copy_st_ after its gather
    void* kv_ev_fold_[2] = {};                    ///< per ping-pong half: recorded on st_ after its fold

};

}  // namespace hyper
