// src/hyper/arch/inkling2/inkling2.hpp - Thinking Machines' Inkling 2 with a looped core (llama.cpp architecture
// "inkling2"): Inkling 2 Mini.
//
// 24 layers of weights make 48 layer applications: the layers before the core run once, the core's run loop.count
// times, each pass from the output of the layers before it, and the layers after it once.  Every application has
// attention rows and convolution state of its own (a "slot"); the routed experts are the layer's, whatever the
// pass.
//
// A layer: attention with no rotary embedding (a learned bias by distance and a sink term in the softmax), short
// causal convolutions over K, V, the attention's output and the FFN's, and routed experts with the SiTU activation.
// Every block_size layers start a new residual stream; a layer's inputs are a learned mix of the streams so far.
// Most layers attend a window of the last tokens, a few all of them.
//
// This header and its loader are the first step: the forward pass is not here yet.  Both layer runs throw.
#pragma once

#include "runtime/engine.hpp"
#include "model/inkling2_kernels.hpp"
#include "cache/kv_host/kv_tier.hpp"
#include "cache/kv_host/gather.hpp"

namespace hyper {

class Inkling2 final : public Engine {
public:
    ~Inkling2() override;
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void finish_logits(float* logits, int rows) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    void experts_act(const float* gu, float* h, int n_ff, int rows, float limit, const ExpertScales* es) const override;
    size_t extra_bytes() const override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    int head_key(int il, int n) const override;
    int tail_key(int il, int n) const override;
    int next_layer(int il) const override;
    int visits() const override;
    /// A/B switch, default on: INKLING2_GROUP_READ=0 turns the grouped two-call read off, so read() takes each call
    /// through eval() as it did before the carry port.  Nothing else changes.
    bool reads_by_layer() const override { return group_read_; }
    /// The four residual streams and the core's bank, a row a token each: read() carries them between the calls of
    /// a two-call group.  Without them a group's second call would overwrite the first's before its next run.
    int carry_rows() const override { return kBlocks + 2; }
    void carry_at(float* at) override;
    /// The core is applied three times: its physical layer is the key whose staged experts the read keeps until the
    /// last application, one slice a core layer.  A layer outside the core is applied once and stages as before.
    int stage_layer(int il) const override { return il >= core_start_ && il < core_end_ ? il - core_start_ : -1; }
    // The per-layer staging slices cost more in lost expert cache than they save on this 8 GB card, so they are
    // off by default: one slice is the base staging buffer. INKLING2_STAGE_SLICES=1 turns them on for a test.
    int stage_layers() const override { return std::getenv("INKLING2_STAGE_SLICES") ? core_end_ - core_start_ : 1; }
    void load_drafter() override;
    void draft_step(int32_t token, int i) override;
    int guess_vocab() const override { return n_unpadded_; }
    /// A picture comes in as rows of this model's width in place of the pad tokens its template writes, and this
    /// model reads positions one way, so the rows need nothing of their own: they are the tokens' rows, made by the
    /// encoder.  Nothing of the three feature taps or the drafter touches them.
    bool sees() const override { return true; }

private:
    static constexpr int kCtrl = 4;     ///< a looped layer's controllers: Q, K, V and the FFN
    static constexpr int kBlocks = 4;   ///< the most residual streams before the current one

    /// A loop controller: [normed input | normed message] down to the gate's rank, and its gain and forget gates.
    struct Ctrl {
        Dev down, gain, forget;
    };
    /// A layer's weights beside the ones every architecture has (Layer).
    struct Block {
        bool swa = false;   ///< attends the window; else every token so far
        int extent = 0;     ///< the distances its bias table has
        Dev wq, wk, wv, wo, gate, rel, sink;
        Dev q_clip, rel_bias, rel_clip;
        Dev k_conv, v_conv, a_conv, f_conv;
        Dev attn_norm;                       ///< a window layer's
        Dev q_norm, k_norm, v_norm;          ///< a full layer's
        Dev k_dyn, v_dyn;                    ///< a full layer's convolution taps by the input
        Dev attn_query, ffn_query;           ///< the mixes over the residual streams
        Dev ffn_norm;
        // a core layer's
        Dev msg_query;
        Ctrl ctrl[kCtrl];
        // routed experts: the bias their pick adds to the gates
        std::vector<float> probs_b;
        Dev probs_b_dev;
    };
    /// What one application of a layer keeps of the sequence: keys and values in the run's cache format, a row a
    /// position, or a window layer's ring of rows, and the convolutions' last inputs.
    struct Slot {
        int il = 0;
        uint8_t* k_quants = nullptr;   ///< a row's values: q4_0's n_kv * head_dim / 2 nibble bytes, q8_0's one int8
                                       ///< code a value, fp16's two bytes a half
        uint16_t* k_scales = nullptr;  ///< n_kv * head_dim / 32 fp16 scales a row; null in fp16
        uint8_t* v_quants = nullptr;
        uint16_t* v_scales = nullptr;
        float* past = nullptr;         ///< the convolutions' last inputs: K, V, the attention's output, the FFN's
    };

    int slot_of(int il, int pass) const {
        return pass == 0 ? il : n_layer_ + (pass - 1) * (core_end_ - core_start_) + (il - core_start_);
    }
    /// The pass layer il's application under way is of: the core's pass_, and 0 outside the core.
    int pass_of(int il) const { return il >= core_start_ && il < core_end_ ? pass_ : 0; }
    size_t past_floats() const {
        return (size_t) (taps_ - 1) * (2 * (size_t) n_kv_ * head_dim_ + 2 * (size_t) n_embd_);
    }
    float* past_k(const Slot& s) const { return s.past; }
    float* past_v(const Slot& s) const { return s.past + (size_t) (taps_ - 1) * n_kv_ * head_dim_; }
    float* past_a(const Slot& s) const { return s.past + (size_t) (taps_ - 1) * 2 * n_kv_ * head_dim_; }
    float* past_f(const Slot& s) const { return past_a(s) + (size_t) (taps_ - 1) * n_embd_; }
    /// Where a window's first snapshot of the state at `past` goes (snap_at_ at its place in state_), or null.
    float* snap_of(const float* past) const { return snap_bits_ ? snap_at_ + (past - state_) : nullptr; }
    /// The cache's format: --kv q8_0 or fp16 (opt-in), else q4_0.
    InkKvFmt kv_fmt() const {
        return opt_.kv_format == KvFmt::kQ8_0 ? InkKvFmt::kQ8_0
             : opt_.kv_format == KvFmt::kFp16 ? InkKvFmt::kFp16
                                              : InkKvFmt::kQ4_0;
    }
    const char* kv_fmt_name() const {
        return kv_fmt() == InkKvFmt::kQ8_0 ? "q8_0" : kv_fmt() == InkKvFmt::kFp16 ? "fp16" : "q4_0";
    }
    /// A cache row of one side: the bytes of its values, then the scales of a 32-value block, which fp16 has none.
    size_t quants_row() const {
        const size_t width = (size_t) n_kv_ * head_dim_;
        return kv_fmt() == InkKvFmt::kQ4_0 ? width / 2 : kv_fmt() == InkKvFmt::kQ8_0 ? width : width * 2;
    }
    size_t scales_row() const {
        return kv_fmt() == InkKvFmt::kFp16 ? 0 : (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    }
    size_t kv_row() const { return quants_row() + scales_row(); }
    template <class F>
    void window_runs(int64_t pos, F&& f) const;
    /// A side of a slot's cache in the run's format: a full slot's rows at the positions, a window slot's at their
    /// places in the ring.  `at` is a recorded launch's positions on the card, or null.  `value` picks V for K.
    void store_kv(const float* x, const Slot& s, bool value, const long long* at, int n);
    void save_slots(int il, int64_t pos, uint8_t* dst);
    InkStates streams_of(int blocks, size_t at) const;
    void copy_rows(const float* from, float* to, int n) const;
    void control(const float* cur, const float* msg, const Ctrl& c, float* out, int n);
    /// Two projections of one format and shape in one launch (one row, decode): true when both ran, false
    /// when the caller must run them itself.  The values are native_mmvq()'s, slot for slot.
    bool lin2(const Dev& a, const Dev& b, const void* xq_a, const void* xq_b, float* ya, float* yb, int n);

    /// The session heat, summed over this layer's applications (experts/session_heat.hpp): the core's
    /// three passes route the same weights apart, so the victim order reads their sum.
    uint32_t heat_of(int il, int e) const override {
        if (heat_.empty() || il < 0 || e < 0) return 0;
        const size_t ne = (size_t) n_expert_;
        uint32_t sum = 0;
        const bool core = il >= core_start_ && il < core_end_;
        for (int pass = 0; pass < n_pass_; ++pass) {
            if (pass > 0 && !core) break;
            sum += heat_.use((size_t) visit_of(il, pass) * ne + (size_t) e);
        }
        return sum;
    }
    /// The application a pick under way belongs to (the heat map's index): the core's current pass.
    int heat_visit(int il) const override { return visit_of(il, pass_of(il)); }

    /// The application number of layer il in pass `pass`, in the order a call runs them (the drafter's taps name
    /// three of these).
    int visit_of(int il, int pass) const {
        const int core = core_end_ - core_start_;
        return il < core_start_ ? il : il < core_end_ ? core_start_ + pass * core + il - core_start_
                                                       : il + (n_pass_ - 1) * core;
    }

    // ---- the DSpark drafter (--draft-model, architecture dflash) ----
    static constexpr int kDsRing = 16;   ///< positions whose mix-3 context the drafter keeps
    static constexpr int kDsRows = 8;    ///< a guess block's rows at most
    struct DsLayer {
        Dev wq, wk, wv, wo, k_ctx, v_ctx, gate, up, down;
        Dev attn_norm, ffn_norm, dflare, q_norm, k_norm, k_ctx_norm;
        bool swa = false;
        uint8_t *kq = nullptr, *vq = nullptr;   ///< q4_0: width/2 nibble bytes a row
        uint16_t *ks = nullptr, *vs = nullptr;  ///< and width/32 scales a row
        long long* tags = nullptr;              ///< a window layer's: the position each cell holds
        int64_t cap = 0;
    };
    void ds_open();
    void ds_commit(int n);
    void ds_block(int32_t token, int nb);
    std::unique_ptr<Shards> ds_file_;
    std::vector<DsLayer> ds_;
    Dev ds_wsp_, ds_wh_, ds_wf_, ds_jb_, ds_ob_, ds_mask_, ds_norm_, ds_mnorm_, ds_w1_, ds_hout_;
    float* ds_alpha_ = nullptr;
    int ds_block_ = 0, ds_window_ = 0, ds_ff_ = 0, ds_rank_ = 0, ds_visit_[3] = {}, ds_nb_ = 0;
    float ds_theta_ = 0, ds_eps_ = 0, ds_cap_ = 0;
    bool ds_loaded_ = false, ds_fold_done_ = false;
    bool ds_ring_seeded_ = false;   ///< ds_ring_ holds the rows of the commits up to ds_ring_at_, and no gap
    int64_t ds_ring_at_ = 0;        ///< the position after the last commit's rows
    bool ds_trace_on_ = false;   ///< INKLING2_DS_TRACE=1 (debug): one line a drafter stage, and a launch check
    void ds_trace(const char* what) const;
    void ds_check(const char* what) const;
    float *ds_tap_ = nullptr, *ds_mixbuf_ = nullptr, *ds_k_ = nullptr, *ds_v_ = nullptr, *ds_x_ = nullptr,
          *ds_y_ = nullptr, *ds_q_ = nullptr, *ds_att_ = nullptr, *ds_g_ = nullptr, *ds_u_ = nullptr,
          *ds_h_ = nullptr, *ds_base_ = nullptr, *ds_fy_ = nullptr, *ds_fold_b_ = nullptr, *ds_ctxh_ = nullptr,
          *ds_ctxf_ = nullptr, *ds_in_ = nullptr, *ds_sp_ = nullptr, *ds_state_ = nullptr, *ds_lat_ = nullptr,
          *ds_ring_ = nullptr, *ds_frc_ = nullptr;
    int32_t* ds_prev_ = nullptr;
    float* h_ds_row_ = nullptr;

    std::vector<Block> blocks_;   ///< one a layer
    std::vector<Slot> slots_;     ///< one an application of a layer
    std::vector<bool> swa_;       ///< a layer attends the window
    Dev tok_norm_, out_query_;
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rel_ = 0, taps_ = 0, blk_ = 0;
    int window_ = 0, ring_ = 0, keep_ = 0;
    int core_start_ = 0, core_end_ = 0, n_pass_ = 1, rank_ = 0;
    int n_unpadded_ = 0;
    float qk_clip_ = 0, rel_clip_ = 0, log_alpha_ = 0, log_floor_ = 1, softcap_ = 0;
    float w_scale_ = 0;
    bool group_read_ = true;  ///< INKLING2_GROUP_READ (default 1): the grouped two-call read; 0: eval a call
    bool q4_check_ = false;   ///< INKLING2_Q4_CHECK=1 (debug): compare each read with a scalar reference once a site
    float* ck_ = nullptr;     ///< its scratch: 3 maxima, then 3 unsigned long long counts at + 4 floats

    // device scratch, a row a token
    float* bl_[kBlocks] = {};   ///< the residual streams the blocks started from
    float* home_[kBlocks + 2] = {};   ///< bl_, bank_ and bank_out_ in the arena, where carry_at(nullptr) points them
    float *bank_ = nullptr, *bank_out_ = nullptr;
    float *in_[3] = {}, *xin_[3] = {}, *msg_[kCtrl] = {};
    float *cat_ = nullptr, *ch_ = nullptr, *gain_ = nullptr, *forget_ = nullptr, *mixf_ = nullptr;
    float *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *vraw_ = nullptr, *v_ = nullptr, *rr_ = nullptr,
          *sink_ = nullptr, *gate_ = nullptr, *kdyn_ = nullptr, *vdyn_ = nullptr, *att_ = nullptr, *aoraw_ = nullptr,
          *fc_ = nullptr;
    float* score_ = nullptr;
    size_t score_n_ = 0;        ///< the floats of score_
    // ---- the host KV tier (cache/kv_host), HYPER_INKLING2_KV_TIER=1 ----
    // Slot-indexed over the FULL slots only (layers in the tier = full slots, in slots_ order; window
    // rings and the DSpark ring stay resident). The host arena is authoritative; the VRAM slab (quota
    // blocks a slot) is a ring cache of it. kv_full_of_[slot] is the tier layer or -1 when the slot is
    // windowed or the tier is off. kv_slab_[tier layer][plane] is the slab base; pairs with Slot's
    // k_quants/k_scales/v_quants/v_scales, which point at plane 0's/2's/... bases when tiered.
    kv_host::KvTierInk kv_tier_;
    std::vector<int> kv_full_of_;              ///< slot -> tier layer, -1 = not tiered
    uint8_t* kv_slab_[64][4] = {};             ///< [tier layer][plane] slab bases (<= 64 full slots)
    int kv_planes_ = 4;                        ///< 4 for q4_0/q8_0, 2 for fp16
    int kv_slots_ = 0;                         ///< slab blocks a slot (the ring size)
    unsigned long long kv_epoch_ = 0;
    float* fold_ = nullptr;                    ///< chunk partials: nchunks * n_head * kSplitS * 130 floats
    size_t fold_n_ = 0;
    uint8_t* kv_stage_ = nullptr;              ///< pinned staging for the store's D2H append
    size_t kv_stage_bytes_ = 0;
    void* kv_copy_st_ = nullptr;               ///< cudaStream_t: gathers + appends run here
    void* kv_ev_[2] = {nullptr, nullptr};      ///<(cudaEvent_t) ping-pong orders for the rolling fold
    /// Open the tier over this run's full slots and size the slab. False leaves today's VMM path.
    bool kv_tier_open();
    /// The tier layer of slot si, or -1 (window slot, or the tier is off).
    int kv_layer_of(int si) const { return si < (int) kv_full_of_.size() ? kv_full_of_[(size_t) si] : -1; }
    /// Rows the slab holds flat a slot (quota * kBlockRows); past it, attend folds chunk by chunk.
    int64_t kv_flat_rows() const { return (int64_t) kv_slots_ * kv_host::kBlockRows; }
    /// Store the rows just written at [first, first+n) of tier layer tl from device into the host arena.
    void kv_append_rows(int tl, int64_t first, int n, const uint8_t* planes_d[4]);
    void* aq_ = nullptr;        ///< the attention's inputs in Q8_1, a slot each: 3 * rows_ * n_embd_'s blocks

    /// The core's pass the call under way is in.  The base advances the loop in a const call (next_layer()), so the
    /// pass changes through a mutable member.
    mutable int pass_ = 0;
    uint32_t attn_type_ = 0;   ///< --attn-requant's type for the attention's six matrices; 0: the file's types
    bool ctrl_bf16_ = false;   ///< --loop-bf16: the loop controllers' matrices in BF16, not the file's F32
    bool root_layout_ = false; ///< the official `inkling2` root file: block_count counts slots, names differ
};

}  // namespace hyper
