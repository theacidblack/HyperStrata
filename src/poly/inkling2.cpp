// src/poly/inkling2.cpp - the layers of Inkling 2 with a looped core.  The reference for the math is llama.cpp's
// inkling2 graph (src/models/inkling2.cpp and inkling2-loop.cpp).
//
// This file is the loader: geometry, every weight, the 48 slots' caches, the state's save and load, the route.  The
// forward's kernels are not in the tree yet, so a layer run throws.
#include "inkling2.hpp"

#include "runtime.hpp"
#include "ggml.h"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace strata::poly {
namespace {

const char* const kCtrlName[] = {"q", "k", "v", "ffn"};

}  // namespace

void Inkling2::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    tok_norm_ = out_query_ = Dev{};
}

void Inkling2::load_geometry() {
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    // Whether a DSpark drafter was asked for.  load_shape() probes the model's own nextn block when opt_.draft is
    // set; a dflash file is not one, so the probe is off for it and the drafter is opened below.
    const bool asked_draft = opt_.draft;
    opt_.draft = false;
    need(opt_.batch == 0, "Inkling 2 runs one sequence (--batch is not supported for it yet)");
    need(opt_.layer_split.empty(), "Inkling 2 runs on one card (--layer-split is not supported for it yet)");
    need(opt_.kv_format == KvFmt::kQ4_0 || !opt_.kv_given,
         "Inkling 2's attention caches are q4_0: --kv q4_0 (its only format)");
    if (!opt_.kv_given) {
        opt_.kv_format = KvFmt::kQ4_0;
        std::fprintf(stderr, "strata-poly: Inkling 2: --kv not given, using q4_0, the model's only cache format\n");
    }
    load_shape();
    opt_.draft = asked_draft;
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto first_u = [&](const char* key) {   // a number, or a list's first where every layer has the same
        const MetaValue* v = find(key);
        need(v != nullptr, key);
        if (v->type != MetaType::ARRAY) return (int) v->u;
        need((int) v->items.size() >= n_layer_, key);
        for (int il = 1; il < n_layer_; ++il) need(v->items[(size_t) il].u == v->items[0].u, key);
        return (int) v->items[0].u;
    };
    n_head_ = first_u("attention.head_count");
    n_kv_ = first_u("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    need(n_head_ > 0 && n_kv_ > 0 && n_head_ % n_kv_ == 0 && n_head_ <= 256, "bad attention heads");
    need(head_dim_ > 0 && head_dim_ <= 128 && shape_i("attention.value_length") == head_dim_, "bad head size");
    n_rel_ = shape_i("attention.relative_length");
    need(n_rel_ > 0 && n_rel_ <= 32, "bad attention.relative_length");
    need(n_head_ / n_kv_ <= 4 && (head_dim_ == 64 || head_dim_ == 128),
         "attention heads that ink_attend() does not take");
    qk_clip_ = shape_f("attention.qk_clip");
    rel_clip_ = shape_f("attention.relative_clip");
    log_floor_ = (float) shape_i("attention.log_scale_floor");
    log_alpha_ = shape_f("attention.log_scale_alpha");
    need(qk_clip_ > 0 && rel_clip_ > 0 && log_floor_ >= 1 && log_alpha_ >= 0, "bad clipping or scaling");
    window_ = shape_i("attention.sliding_window");
    need(window_ > 0, "bad attention.sliding_window");
    taps_ = shape_i("shortconv.l_cache");
    need(taps_ >= 2 && taps_ <= 8, "shortconv.l_cache is not 2 to 8");
    blk_ = shape_i("attn_res.block_size");
    need(blk_ > 0 && (n_layer_ - 1) / blk_ + 1 <= kBlocks, "bad attn_res.block_size");
    const MetaValue* scale = find("expert_weights_scale");
    w_scale_ = scale ? (float) scale->num() : 0.f;
    expert_situ_b_ = shape_f("activation.situ_beta");
    expert_situ_lb_ = shape_f("activation.situ_linear_beta");
    need(expert_situ_b_ > 0 && expert_situ_lb_ >= 0, "bad activation.situ_beta");
    const MetaValue* cap = find("final_logit_softcapping");
    softcap_ = cap ? (float) cap->num() : 0.f;
    const MetaValue* unpadded = find("vocab_size_unpadded");
    n_unpadded_ = unpadded ? (int) unpadded->u : n_vocab_;
    need(n_unpadded_ > 0 && n_unpadded_ <= n_vocab_, "bad vocab_size_unpadded");
    core_start_ = shape_i("loop.start");
    core_end_ = shape_i("loop.end");
    n_pass_ = shape_i("loop.count");
    rank_ = shape_i("loop.gate_rank");
    const MetaValue* varying = find("loop.varying");
    need(!varying || varying->u == 0, "a loop of a varying number of passes is not supported");
    need(n_pass_ >= 2 && n_pass_ <= 8 && rank_ > 0 && core_start_ > 0 && core_start_ < core_end_ &&
             core_end_ <= n_layer_ && core_start_ % blk_ == 0 && core_end_ % blk_ == 0,
         "bad loop");
    need((core_end_ - core_start_) / blk_ - 1 <= 1, "a loop core of more than two blocks is not supported");
    // every expert's scale goes on its joined gate and up product, whatever the experts' type
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
    // --attn-requant: the attention's six matrices quantized again to that type at load, fewer bytes a token than the
    // file's own.  --loop-bf16: the loop controllers' matrices as BF16, half the bytes of their F32.  Both are this
    // model's alone; another family never reads them, and neither touches the q4_0 KV caches or the context.
    attn_type_ = opt_.attn_requant == "q4_0" ? 2 : opt_.attn_requant == "q5_0" ? 6 : opt_.attn_requant == "iq4_nl" ? 20 : 0;
    if (!opt_.attn_requant.empty() && attn_type_ == 0)
        throw std::runtime_error("--attn-requant takes q4_0, q5_0 or iq4_nl");
    if (attn_type_) guess_type_ = attn_type_;
    ctrl_bf16_ = opt_.loop_bf16;
    if (attn_type_) {
        const double bytes = (attn_type_ == 6 ? 22.0 : 18.0) / 32.0;   // Q5_0 a 22-byte block, Q4_0 and IQ4_NL 18
        std::fprintf(stderr, "strata-poly: --attn-requant %s: the attention's six matrices quantized again at load, "
                             "%.2f bytes a weight instead of the file's; the answers move a little\n",
                     opt_.attn_requant.c_str(), bytes);
    }
    if (ctrl_bf16_) {
        std::fprintf(stderr, "strata-poly: --loop-bf16: the loop controllers' matrices in BF16, not F32: half the "
                             "bytes a token, on a lossy path, so the answers move a little\n");
    }

    const MetaValue* pattern = find("attention.sliding_window_pattern");
    need(pattern && pattern->type == MetaType::ARRAY && (int) pattern->items.size() >= n_layer_,
         "attention.sliding_window_pattern has no value for every layer");
    slots_.assign((size_t) n_layer_ + (size_t) (n_pass_ - 1) * (core_end_ - core_start_), Slot{});
    for (int il = 0; il < n_layer_; ++il)
        for (int p = 0; p < (il >= core_start_ && il < core_end_ ? n_pass_ : 1); ++p)
            slots_[(size_t) slot_of(il, p)].il = il;
    swa_.assign((size_t) n_layer_, false);
    for (int il = 0; il < n_layer_; ++il) swa_[(size_t) il] = pattern->items[(size_t) il].u != 0;
    // The drafter, when --draft-model names one: its own small model (architecture dflash), read here because the
    // base engine's draft block is the model's own nextn layer.
    if (asked_draft && !opt_.draft_model.empty()) {
        ds_open();
        draft_ = true;        // draft_step() runs the DSpark block; there is no nextn layer in the model
        block_layer_ = false; // so the base's draft rows are only the output row it copies
    }
    // A window of guesses: the drafter's block when one is loaded, otherwise the builder's default 4 would turn
    // guessing on for every Inkling run; repeats alone are asked for with --window.
    if (opt_.window == 0) opt_.window = ds_file_ ? ds_block_ : 1;
    // DEBUG PATH, off unless INKLING2_SPLIT_READ=1: read() splits a prompt into calls of prompt_batch tokens, so a
    // call of one token makes eval() take every prompt token on its own.  Same cache, same math, only the batching
    // changes: it tells a batched-attention or call-boundary store bug apart from the model's numbers.  Unset, this
    // changes nothing.
    static const bool split_read = [] {
        const char* v = std::getenv("INKLING2_SPLIT_READ");
        return v && v[0] == '1';
    }();
    if (split_read) opt_.prompt_batch = 1;
    // Default ON since 2026-11-24: the attention reads the q4_0 rows in place (the fused nibble lane and the block
    // fetch) instead of expanding each row into the fp16 workspace.  Measured on a 19,020-token read, same binary:
    // 34 s / 559 tok/s with it, 42 s / 453 tok/s on the workspace route, and 40.6 against 37.8 tok/s decode.  The
    // workspace route is gone: there is no switch back to it.
    // A/B switch, default on: INKLING2_GROUP_READ=0 makes reads_by_layer() false, so read() takes each call through
    // eval() as it did before the grouped path (the base guard is untouched).  Read here, once.
    group_read_ = [] {
        const char* v = std::getenv("INKLING2_GROUP_READ");
        return !(v && v[0] == '0');
    }();
    // DEBUG, off unless INKLING2_Q4_CHECK=1: the attention compares each checked read row with a scalar reference
    // in register (q4_ref), reports the largest difference once a site, and keeps the fused lane's result.
    static const bool q4_check = [] {
        const char* v = std::getenv("INKLING2_Q4_CHECK");
        return v && v[0] == '1';
    }();
    q4_check_ = q4_check;
    // DEBUG, off unless INKLING2_DS_TRACE=1: a line a drafter stage and a launch check, to find where a run stops.
    static const bool ds_trace = [] {
        const char* v = std::getenv("INKLING2_DS_TRACE");
        return v && v[0] == '1';
    }();
    ds_trace_on_ = ds_trace;
}

void Inkling2::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    // --attn-requant: the six matrices the attention reads every token, quantized again at load; the rest stay as the
    // file has them (the sink and a full layer's convolution taps are small)
    auto att = [&](const char* n, int64_t a, int64_t b) {
        return upload(tensor(il, n), blk(il, n), a, b, attn_type_ ? kGuessMat : kAnyMat);
    };
    const int64_t e = n_embd_, hq = (int64_t) n_head_ * head_dim_, kv = (int64_t) n_kv_ * head_dim_;

    if (il == 0) {
        tok_norm_ = upload(gg_->find("token_embd_norm.weight"), "token_embd_norm.weight", e, 1, kF32);
        out_query_ = upload(gg_->find("output_res_query.weight"), "output_res_query.weight", e, 1, kF32);
    }
    B.swa = swa_[(size_t) il];
    // The launches read the position on the card (at_) when they are recorded: head_key()/tail_key() give each of
    // the 48 applications its own graph.  The q4 debug check syncs and prints, so it stays on the one-by-one path;
    // with a drafter the last layer's tail commits the drafter's caches from the host's position, so it is not
    // recorded either.
    L.fixed = !q4_check_ && !(ds_file_ && il == n_layer_ - 1);
    B.wq = att("attn_q.weight", e, hq);
    B.wk = att("attn_k.weight", e, kv);
    B.wv = att("attn_v.weight", e, kv);
    B.wo = att("attn_output.weight", hq, e);
    B.gate = att("attn_gate.weight", e, hq);
    B.rel = att("attn_rel.weight", e, (int64_t) n_rel_ * n_head_);
    B.sink = mat("attn_sink_proj.weight", e, n_head_);
    B.q_clip = f32("attn_q_clip.weight", head_dim_, n_head_);
    B.rel_clip = f32("attn_rel_clip.weight", n_rel_, n_head_);
    const TensorInfo* bias = tensor(il, "attn_rel_bias.weight");
    if (!bias || bias->shape.size() != 2 || (int64_t) bias->shape[0] != n_rel_)
        throw std::runtime_error(blk(il, "attn_rel_bias.weight") + " is " + (bias ? shape_of(*bias) : "missing"));
    B.extent = (int) bias->shape[1];
    if (B.swa && B.extent != window_)
        throw std::runtime_error(blk(il, "attn_rel_bias.weight") + " does not have a column a position of the window");
    B.rel_bias = f32("attn_rel_bias.weight", n_rel_, B.extent);
    B.k_conv = f32("attn_k_conv.weight", taps_, kv);
    B.v_conv = f32("attn_v_conv.weight", taps_, kv);
    B.a_conv = f32("attn_post_conv.weight", taps_, e);
    B.f_conv = f32("ffn_post_conv.weight", taps_, e);
    if (B.swa) {
        B.attn_norm = f32("attn_norm.weight", e);
    } else {
        B.q_norm = f32("attn_q_inp_norm.weight", e);
        B.k_norm = f32("attn_k_inp_norm.weight", e);
        B.v_norm = f32("attn_v_inp_norm.weight", e);
        B.k_dyn = mat("attn_k_conv_proj.weight", e, (int64_t) taps_ * n_kv_);
        B.v_dyn = mat("attn_v_conv_proj.weight", e, (int64_t) taps_ * n_kv_);
    }
    if (il > 0) B.attn_query = f32("attn_res_query.weight", e, B.swa ? 1 : 3);
    B.ffn_query = f32("ffn_res_query.weight", e);
    B.ffn_norm = f32("ffn_norm.weight", e);
    if (il >= core_start_ && il < core_end_) {
        B.msg_query = f32("loop_msg_query.weight", e, kCtrl);
        // --loop-bf16: a `fix` takes upload() past the file's F32 to the matrices' BF16; the kernels read both
        auto ctl = [&](const std::string& n, int64_t a, int64_t b) {
            return ctrl_bf16_ ? upload(tensor(il, n.c_str()), blk(il, n.c_str()), a, b, kFloatMat,
                                       [](float v) { return v; })
                              : f32(n.c_str(), a, b);
        };
        for (int c = 0; c < kCtrl; ++c) {
            const std::string pre = std::string("loop_") + kCtrlName[c] + "_ctrl_";
            B.ctrl[c].down = ctl(pre + "down.weight", 2 * e, rank_);
            B.ctrl[c].gain = ctl(pre + "gain.weight", rank_, e);
            B.ctrl[c].forget = ctl(pre + "forget.weight", rank_, e);
        }
    }
    load_moe(il, false);
    B.probs_b.assign((size_t) n_expert_, 0.f);
    const TensorInfo* b = tensor(il, "exp_probs_b.bias");
    if (b) {
        if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
            throw std::runtime_error(blk(il, "exp_probs_b.bias") + " is " + shape_of(*b) + ", expected F32 [" +
                                     std::to_string(n_expert_) + "]");
        home(*b).payload(*b);
        std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
        B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
    }
}

size_t Inkling2::recurrent_floats() const { return slots_.size() * past_floats(); }

int Inkling2::widest() const { return std::max(n_head_ * head_dim_, 2 * n_embd_); }

// Every application of a layer has caches of its own: a full layer's keep a row a position, a window layer's a
// ring of the rows a call can read.  The convolutions' past inputs are in state_.  The caches are q4_0 only: a row
// of one side is its nibble bytes and, after them, the fp16 scales.
void Inkling2::alloc_caches() {
    ring_ = std::min(opt_.max_context, window_ + rows_);
    keep_ = std::min(window_, ring_);
    const size_t qrow = quants_row(), srow = scales_row();
    std::fprintf(stderr, "strata-poly: q4_0 KV cache: %zu bytes a row\n", kv_row());
    int full = 0, rings = 0;
    for (const Slot& s : slots_) {
        if (blocks_[(size_t) s.il].swa) ++rings;
        else ++full;
    }
    std::fprintf(stderr, "strata-poly: inkling2: %d slots, %d full, %d windowed\n", (int) slots_.size(), full, rings);
    float* st = state_;
    for (Slot& s : slots_) {
        if (!runs(s.il)) continue;
        s.past = st;
        st += past_floats();
        if (blocks_[(size_t) s.il].swa) {
            s.k_quants = (uint8_t*) seq_alloc((size_t) ring_ * qrow, "the attention cache");
            s.k_scales = (uint16_t*) seq_alloc((size_t) ring_ * srow, "the attention cache");
            s.v_quants = (uint8_t*) seq_alloc((size_t) ring_ * qrow, "the attention cache");
            s.v_scales = (uint16_t*) seq_alloc((size_t) ring_ * srow, "the attention cache");
        } else {
            s.k_quants = (uint8_t*) kv_alloc(qrow, 1);
            s.k_scales = (uint16_t*) kv_alloc(srow, 1);
            s.v_quants = (uint8_t*) kv_alloc(qrow, 1);
            s.v_scales = (uint16_t*) kv_alloc(srow, 1);
        }
    }
}

// Per-token buffers hold rows_ tokens, row after row.
void Inkling2::assign_scratch() {
    const size_t n = (size_t) rows_, e = n * n_embd_, heads = n * n_head_ * head_dim_, kv = n * n_kv_ * head_dim_;
    for (float*& b : bl_) b = fbuf(e);
    bank_ = fbuf(e);
    bank_out_ = fbuf(e);
    for (float*& b : in_) b = fbuf(e);
    for (float*& b : xin_) b = fbuf(e);
    for (float*& b : msg_) b = fbuf(e);
    cat_ = fbuf(2 * e);
    ch_ = fbuf(n * rank_);
    gain_ = fbuf(e);
    forget_ = fbuf(e);
    mixf_ = fbuf(e);
    q_ = fbuf(heads);
    kraw_ = fbuf(kv);
    k_ = fbuf(kv);
    vraw_ = fbuf(kv);
    v_ = fbuf(kv);
    rr_ = fbuf(n * n_head_ * n_rel_);
    sink_ = fbuf(n * n_head_);
    gate_ = fbuf(heads);
    kdyn_ = fbuf(n * taps_ * n_kv_);
    vdyn_ = fbuf(n * taps_ * n_kv_);
    att_ = fbuf(heads);
    aoraw_ = fbuf(e);
    fc_ = fbuf(e);
    // a token's scores of the whole context, and what ink_attend() keeps beside them
    score_n_ = ink_attend_floats(n_head_, n_kv_, head_dim_, opt_.max_context);
    score_ = fbuf(score_n_);
    ck_ = fbuf(10);
    // where carry_at(nullptr) points them: the arena's own six rows (read() moves them to a call's half)
    std::copy(bl_, bl_ + kBlocks, home_);
    home_[kBlocks] = bank_;
    home_[kBlocks + 1] = bank_out_;
    if (ds_loaded_) {   // the DSpark drafter's: a call's features and mixes, and a block's rows
        const size_t E = (size_t) n_embd_, B = (size_t) kDsRows, kv = (size_t) n_kv_ * head_dim_,
                     hq = (size_t) n_head_ * head_dim_, V = (size_t) n_vocab_, R = (size_t) ds_rank_;
        ds_tap_ = fbuf(4 * n * E);
        ds_mixbuf_ = fbuf(3 * n * E);
        ds_k_ = fbuf(std::max(n, B) * kv);
        ds_v_ = fbuf(std::max(n, B) * kv);
        ds_x_ = fbuf(B * E);
        ds_y_ = fbuf(B * E);
        ds_q_ = fbuf(B * hq);
        ds_att_ = fbuf(B * hq);
        ds_g_ = fbuf(B * (size_t) ds_ff_);
        ds_u_ = fbuf(B * (size_t) ds_ff_);
        ds_h_ = fbuf(B * E);
        ds_base_ = fbuf(B * V);
        ds_fy_ = fbuf(V);
        ds_fold_b_ = fbuf(V);
        ds_ctxh_ = fbuf(B * 3 * R);
        ds_ctxf_ = fbuf(3 * R);
        ds_in_ = fbuf(2 * R);
        ds_sp_ = fbuf(3 * R);
        ds_state_ = fbuf(R);
        ds_lat_ = fbuf(R);
        ds_ring_ = fbuf((size_t) kDsRing * E);
        ds_frc_ = fbuf(E);
    }
}

// ---- the DSpark drafter: --draft-model, architecture dflash ----

Inkling2::~Inkling2() = default;

// Its shape and the checks that it is this model's drafter, from upstream's ds_open().  The weights are loaded by
// load_drafter(), which the base calls once the file's tensors have their places.
void Inkling2::ds_open() {
    ds_file_ = std::make_unique<Shards>(opt_.draft_model);
    const auto bad = [&](const std::string& what) {
        throw std::runtime_error(opt_.draft_model + ": not a DSpark drafter of this model (" + what + ")");
    };
    const MetaValue* arch = ds_file_->get("general.architecture");
    if (!arch || arch->s != "dflash" || !ds_file_->find("markov_w1.weight")) bad("general.architecture dflash, markov_w1");
    const auto key = [&](const char* k) {
        const MetaValue* v = ds_file_->get(std::string("dflash.") + k);
        if (!v) bad(std::string("dflash.") + k);
        return v;
    };
    ds_block_ = (int) key("block_size")->u;
    ds_window_ = (int) key("attention.sliding_window")->u;
    ds_ff_ = (int) key("feed_forward_length")->u;
    ds_rank_ = (int) key("dspark.markov_rank")->u;
    ds_theta_ = (float) key("rope.freq_base")->num();
    ds_eps_ = (float) key("attention.layer_norm_rms_epsilon")->num();
    ds_cap_ = (float) key("final_logit_softcapping")->num();
    const int layers = (int) key("block_count")->u;
    const MetaValue* swa = key("attention.sliding_window_pattern");
    const MetaValue* targets = key("target_layers");
    const int visits = n_layer_ + (n_pass_ - 1) * (core_end_ - core_start_);
    const auto same = [&](const char* k, int v) { return (int) key(k)->u == v; };
    if (!(same("embedding_length", n_embd_) && same("attention.head_count", n_head_) &&
          same("attention.head_count_kv", n_kv_) && same("attention.key_length", head_dim_) && head_dim_ == 128 &&
          same("vocab_size", n_vocab_)))
        bad("the target's width, heads and vocabulary");
    if (!(ds_block_ >= 2 && ds_block_ <= kDsRows && ds_rank_ % 32 == 0 && ds_rank_ <= 1024 && ds_ff_ > 0 &&
          ds_window_ > 0 && layers == 3 && n_head_ % n_kv_ == 0 && n_head_ / n_kv_ * ds_block_ <= 24))
        bad("a block of 2 to 8, three layers (the four features), and 24 query rows a key head at most");
    if (key("sample_from_anchor")->u || key("attention.causal")->u)
        bad("drafts from the mask rows, a block's rows seeing each other");
    if (swa->type != MetaType::ARRAY || (int) swa->items.size() != layers || targets->type != MetaType::ARRAY ||
        targets->items.size() != 4 || (int) targets->items[3].u != visits)
        bad("a window pattern a layer, three layer runs and the final state as its features");
    for (int k = 0; k < 3; ++k) {
        ds_visit_[k] = (int) targets->items[(size_t) k].u;
        if (ds_visit_[k] < 0 || ds_visit_[k] >= visits) bad("a feature of a layer run this model does not make");
    }
    ds_.assign((size_t) layers, DsLayer{});
    for (int l = 0; l < layers; ++l) ds_[(size_t) l].swa = swa->items[(size_t) l].u != 0;
}

// Its weights and q4_0 caches to VRAM, once.  The KV is q4_0 like the target's: nibble bytes and fp16 scales, read in
// registers by ds_attend(), never expanded to halves.
void Inkling2::load_drafter() {
    if (!ds_file_ || ds_loaded_) return;
    const Shards& f = *ds_file_;
    // STRATA_DS_W: the type the block's nine matrices a layer are kept in on the card.  Unset, or q8_0, copies the
    // file's Q8_0 bytes, the path before this switch.  q6_k, q5_0 and q4_0 requantize at load to that type and the
    // freed VRAM becomes routed experts: about 62, 93 and 125 MiB of the 265 MiB the nine take.  q4_0 is NOT a
    // default: measured on this rig at a 4.2k context, the guesses fell from 72% accepted (31 of 43) to 23%
    // (5 of 22).  q5_0 and q6_K are the middle rungs and are the arms to measure.  STRATA_DS_Q4=1 still means q4_0.
    ggml_type ds_w_type = GGML_TYPE_Q8_0;
    if (const char* e = std::getenv("STRATA_DS_W")) {
        const std::string w = e;
        if (w == "q4_0") ds_w_type = GGML_TYPE_Q4_0;
        else if (w == "q5_0") ds_w_type = GGML_TYPE_Q5_0;
        else if (w == "q6_k") ds_w_type = GGML_TYPE_Q6_K;
        else if (w != "q8_0" && !w.empty())
            throw std::runtime_error(opt_.draft_model + ": STRATA_DS_W is \"" + w +
                                     "\", not q8_0, q6_k, q5_0 or q4_0");
    } else if (const char* q4 = std::getenv("STRATA_DS_Q4")) {
        if (std::strtol(q4, nullptr, 10) == 1) ds_w_type = GGML_TYPE_Q4_0;   // the switch's first name
    }
    // STRATA_DS_CAP: the non-windowed layer's ring, in positions.  Unset, or not a positive integer: 8192, which the
    // loader sizes a block more.  At or past the context the layer keeps today's ring and its whole-context attention,
    // so that value is the control arm.  Beyond the context buys nothing and would only cost VRAM.
    ds_ring_cap_ = 8192;
    if (const char* e = std::getenv("STRATA_DS_CAP")) {
        char* end = nullptr;
        const long long v = std::strtoll(e, &end, 10);
        if (end && end != e && *end == '\0' && v > 0)
            ds_ring_cap_ = (int) std::min<long long>(v, opt_.max_context);
    }
    // the requantize's workers: one pool for every matrix, the engine's own are started later than this
    Workers pool(std::max(1u, std::thread::hardware_concurrency() / 2));
    const auto find = [&](const std::string& name, uint64_t n_in, uint64_t n_out) -> const TensorInfo* {
        const TensorInfo* t = f.find(name);
        const bool ok = t && !t->shape.empty() && t->shape[0] == n_in && t->elements() == n_in * n_out &&
                        (t->type == kTypeF32 || t->type == kTypeBF16 || t->type == 8u);
        if (!ok)
            throw std::runtime_error(opt_.draft_model + ": " + name + (t ? " is " + shape_of(*t) : " is missing"));
        return t;
    };
    const auto to_dev = [&](const TensorInfo* t) {
        const size_t bytes = f.payload(*t);
        void* d = dmalloc(bytes, "the drafter");
        ck(cudaMemcpy(d, f.data(*t), bytes, cudaMemcpyHostToDevice), "the drafter");
        return d;
    };
    size_t ds_w_bytes = 0;   // the block's nine matrices a layer, in bytes on the card, for the load print
    const auto mat = [&](const std::string& name, uint64_t n_in, uint64_t n_out) {
        const TensorInfo* t = find(name, n_in, n_out);
        if (ds_w_type == GGML_TYPE_Q8_0 || t->type != 8u) {   // 8u is ggml's Q8_0; every other type goes as it is
            ds_w_bytes += f.payload(*t);
            return Dev{to_dev(t), t->type, (int) n_in, (int) n_out};
        }
        // Q8_0 to the wanted type: the file's rows to floats and back, a few thousand rows at a time, as upload()
        // does for a guess matrix.  Every type wants a row of a multiple of its block: 32 values for Q4_0 and Q5_0,
        // 256 for Q6_K, and these are 2304, 3072 and 9216 wide.  A file of another shape must say why rather than
        // read blocks that are not there.
        if ((int64_t) n_in % ggml_blck_size(ds_w_type))
            throw std::runtime_error(opt_.draft_model + ": " + name + " is " + shape_of(*t) +
                                     ", a width " + ggml_type_name(ds_w_type) + " cannot hold (it needs a multiple of " +
                                     std::to_string((int64_t) ggml_blck_size(ds_w_type)) + ")");
        const size_t bytes = f.payload(*t);
        const size_t in_row = bytes / (size_t) n_out;   // Q8_0's row
        const size_t row = ggml_row_size(ds_w_type, (int64_t) n_in), out = row * (size_t) n_out;
        const ggml_to_float_t to_float = ggml_get_type_traits((ggml_type) t->type)->to_float;
        if (!to_float) throw std::runtime_error(opt_.draft_model + ": " + name + " is a type this engine cannot read");
        const uint8_t* src = f.data(*t);
        const size_t batch = 4096;
        std::vector<uint8_t> q(out);
        std::vector<float> fl(std::min(batch, (size_t) n_out) * (size_t) n_in);
        for (size_t r0 = 0; r0 < (size_t) n_out; r0 += batch) {
            const size_t m = std::min(batch, (size_t) n_out - r0);
            pool.run((int) ((m + 255) / 256), [&](int k) {
                const size_t a = (size_t) k * 256, b = std::min(m, a + 256);
                to_float(src + (r0 + a) * in_row, fl.data() + a * n_in, (int64_t) ((b - a) * n_in));
                ggml_quantize_chunk(ds_w_type, fl.data() + a * n_in, q.data() + (r0 + a) * row, 0,
                                    (int64_t) (b - a), (int64_t) n_in, nullptr);
            });
        }
        ds_w_bytes += out;
        void* d = dmalloc(out, "the drafter");
        ck(cudaMemcpy(d, q.data(), out, cudaMemcpyHostToDevice), "the drafter");
        return Dev{d, (uint32_t) ds_w_type, (int) n_in, (int) n_out};   // the type lin() picks its kernel by
    };
    const auto f32 = [&](const std::string& name, uint64_t n) {
        const TensorInfo* t = find(name, n, 1);
        if (t->type != kTypeF32) throw std::runtime_error(opt_.draft_model + ": " + name + " is not F32");
        return Dev{to_dev(t), kTypeF32, (int) n, 1};
    };
    const uint64_t E = (uint64_t) n_embd_, hq = (uint64_t) n_head_ * head_dim_, kv = (uint64_t) n_kv_ * head_dim_,
                   ff = (uint64_t) ds_ff_, R = (uint64_t) ds_rank_, V = (uint64_t) n_vocab_;
    for (size_t l = 0; l < ds_.size(); ++l) {
        DsLayer& L = ds_[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        L.wq = mat(b + "attn_q.weight", E, hq);
        L.wk = mat(b + "attn_k.weight", E, kv);
        L.wv = mat(b + "attn_v.weight", E, kv);
        L.wo = mat(b + "attn_output.weight", hq, E);
        L.k_ctx = mat(b + "attn_k_ctx.weight", E, kv);
        L.v_ctx = mat(b + "attn_v_ctx.weight", E, kv);
        L.gate = mat(b + "ffn_gate.weight", E, ff);
        L.up = mat(b + "ffn_up.weight", E, ff);
        L.down = mat(b + "ffn_down.weight", ff, E);
        L.attn_norm = f32(b + "attn_norm.weight", E);
        L.ffn_norm = f32(b + "ffn_norm.weight", E);
        L.dflare = f32(b + "dflare_norm.weight", E);
        L.q_norm = f32(b + "attn_q_norm.weight", (uint64_t) head_dim_);
        L.k_norm = f32(b + "attn_k_norm.weight", (uint64_t) head_dim_);
        L.k_ctx_norm = f32(b + "attn_k_ctx_norm.weight", (uint64_t) head_dim_);
        // a window layer's ring holds its window and a block; the full layer every position, unless a cap was asked
        // for: then it holds that many positions and a block, a ring that wraps at a long context.  Its attention
        // reads it with tags, so a cell a later position has overwritten is not scored at an earlier one.
        const bool capped = !L.swa && ds_ring_cap_ < opt_.max_context;
        L.cap = L.swa ? (int64_t) ds_window_ + 64
                      : capped ? (int64_t) ds_ring_cap_ + 64 : (int64_t) opt_.max_context + 64;
        L.kq = (uint8_t*) dmalloc((size_t) L.cap * (kv / 2), "the drafter's caches");
        L.ks = (uint16_t*) dmalloc((size_t) L.cap * (kv / 32) * sizeof(uint16_t), "the drafter's caches");
        L.vq = (uint8_t*) dmalloc((size_t) L.cap * (kv / 2), "the drafter's caches");
        L.vs = (uint16_t*) dmalloc((size_t) L.cap * (kv / 32) * sizeof(uint16_t), "the drafter's caches");
        if (L.swa || capped) {   // a ring's tags: a conversation taken up again from an earlier place finds later
                                 // positions in the ring, and 0xff marks every cell it has not written yet
            L.tags = (long long*) dmalloc((size_t) L.cap * sizeof(long long), "the drafter's caches");
            ck(cudaMemset(L.tags, 0xff, (size_t) L.cap * sizeof(long long)), "the drafter's caches");
        }
    }
    {   // the drafter's caches are q4_0 too, as the target's are: a row's nibbles and its fp16 scales
        size_t row = 0, total = 0;
        const size_t kv_row = (size_t) n_kv_ * head_dim_ / 2 + (size_t) n_kv_ * head_dim_ / 32 * sizeof(uint16_t);
        for (const DsLayer& L : ds_) {
            row += 2 * kv_row;   // K and V
            total += 2 * kv_row * (size_t) L.cap;
        }
        std::fprintf(stderr, "strata-poly: the drafter's q4_0 KV cache: %zu bytes a row a layer, %zu MiB at most\n",
                     row, total >> 20);
    }
    std::fprintf(stderr, "strata-poly: the drafter's block matrices: %s, %zu MiB\n",
                 ds_w_type == GGML_TYPE_Q8_0 ? "q8_0, as the file has them" : ggml_type_name(ds_w_type),
                 ds_w_bytes >> 20);
    {   // each mix's weights over the four features, a softmax (in double) of the file's
        const TensorInfo* t = find("dspark_fuse.weight", 4, 4);
        if (t->type != kTypeF32) throw std::runtime_error(opt_.draft_model + ": dspark_fuse.weight is not F32");
        float al[16];
        f.payload(*t);
        const float* raw = (const float*) f.data(*t);
        for (int j = 0; j < 4; ++j) {
            double m = raw[j * 4], z = 0;
            for (int k = 1; k < 4; ++k) m = std::max(m, (double) raw[j * 4 + k]);
            for (int k = 0; k < 4; ++k) z += std::exp((double) raw[j * 4 + k] - m);
            for (int k = 0; k < 4; ++k) al[j * 4 + k] = (float) (std::exp((double) raw[j * 4 + k] - m) / z);
        }
        ds_alpha_ = (float*) dmalloc(sizeof(al), "the drafter");
        ck(cudaMemcpy(ds_alpha_, al, sizeof(al), cudaMemcpyHostToDevice), "the drafter");
    }
    ds_mask_ = f32("mask_embd.weight", E);
    ds_norm_ = f32("output_norm.weight", E);
    ds_mnorm_ = f32("dspark_norm.weight", E);
    ds_jb_ = f32("joint_proj.bias", 3 * R);
    ds_ob_ = f32("dspark_hidden_out.bias", E);
    ds_hout_ = mat("dspark_hidden_out.weight", R, E);
    {
        const TensorInfo* t = find("markov_w1.weight", R, V);
        if (t->type != kTypeBF16) throw std::runtime_error(opt_.draft_model + ": markov_w1.weight is not BF16");
        ds_w1_ = Dev{to_dev(t), kTypeBF16, (int) R, (int) V};
    }
    {   // the recurrence's projection by its inputs: [state ; previous token's row] | hidden | context
        const uint64_t in = 2 * R + 2 * E;
        const TensorInfo* t = find("joint_proj.weight", in, 3 * R);
        if (t->type != kTypeBF16) throw std::runtime_error(opt_.draft_model + ": joint_proj.weight is not BF16");
        f.payload(*t);
        const uint16_t* w = (const uint16_t*) f.data(*t);
        std::vector<uint16_t> sp(3 * R * 2 * R), h(3 * R * E), c(3 * R * E);
        for (uint64_t o = 0; o < 3 * R; ++o) {
            std::memcpy(&sp[o * 2 * R], w + o * in, 2 * R * 2);
            std::memcpy(&h[o * E], w + o * in + 2 * R, E * 2);
            std::memcpy(&c[o * E], w + o * in + 2 * R + E, E * 2);
        }
        const auto up = [&](const std::vector<uint16_t>& v, uint64_t n_in) {
            void* d = dmalloc(v.size() * 2, "the drafter");
            ck(cudaMemcpy(d, v.data(), v.size() * 2, cudaMemcpyHostToDevice), "the drafter");
            return Dev{d, kTypeBF16, (int) n_in, (int) (3 * R)};
        };
        ds_wsp_ = up(sp, 2 * R);
        ds_wh_ = up(h, E);
        ds_wf_ = up(c, E);
    }
    // the block's input row (pinned, for input()) and the Markov head's token: both were missing, and the first
    // draft() dereferenced the null host row before any prompt line.
    h_ds_row_ = (float*) hmalloc(E * sizeof(float), "pinned memory");
    ds_prev_ = (int32_t*) dmalloc(64, "the drafter");
    ds_loaded_ = true;
}

void Inkling2::ds_trace(const char* what) const {
    if (ds_trace_on_) std::fprintf(stderr, "inkling2 ds: %s\n", what);
}

void Inkling2::ds_check(const char* what) const {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "inkling2 ds: %s: %s\n", what, cudaGetErrorString(e));
}

// A target call's n tokens' features into the drafter's caches: the four features mixed, each layer's context keys
// and values, rotated and stored q4_0 at their positions.
void Inkling2::ds_commit(int n) {
    if (!ds_loaded_ || n <= 0) return;
    const size_t E = (size_t) n_embd_, kv = (size_t) n_kv_ * head_dim_;
    if (ds_trace_on_) std::fprintf(stderr, "inkling2 ds: commit n=%d pos=%lld\n", n, (long long) pos_);
    ds_trace("commit output_rows");
    output_rows(0, n, ds_tap_ + 3 * (size_t) rows_ * E);
    ds_check("commit output_rows");
    const float* norms[4];
    for (int l = 0; l < 3; ++l) norms[l] = fp(ds_[(size_t) l].dflare);
    norms[3] = fp(ds_mnorm_);
    ds_trace("commit mix");
    ds_mix(ds_tap_, (size_t) rows_ * E, ds_alpha_, norms, ds_mixbuf_, ds_ring_, kDsRing, pos_, n_embd_, n, ds_eps_,
           st_);
    ds_check("commit mix");
    for (size_t l = 0; l < ds_.size(); ++l) {
        DsLayer& L = ds_[l];
        ds_trace("commit layer");
        lin(L.k_ctx, ds_mixbuf_ + l * (size_t) n * E, ds_k_, n);
        lin(L.v_ctx, ds_mixbuf_ + l * (size_t) n * E, ds_v_, n);
        ds_check("commit ctx");
        ds_rope(ds_k_, n_kv_, n, fp(L.k_ctx_norm), ds_eps_, ds_theta_, pos_, st_);
        ds_check("commit rope");
        ds_store_rows(ds_k_, (int) kv, L.kq, L.ks, pos_, n, L.cap, L.tags, st_);
        ds_store_rows(ds_v_, (int) kv, L.vq, L.vs, pos_, n, L.cap, nullptr, st_);
        ds_check("commit store");
    }
}

// The guess block: the anchor token's row and nb - 1 mask rows through the drafter's layers, over the caches ds_commit
// filled and the block's own rows, then the head's scores and the Markov head's context for every block row.
void Inkling2::ds_block(int32_t token, int nb) {
    const size_t E = (size_t) n_embd_, kv = (size_t) n_kv_ * head_dim_;
    ds_trace("block input");
    input(token, pos_, h_ds_row_);
    ck(cudaMemcpyAsync(ds_y_, h_ds_row_, E * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "the drafter");
    rms_norm(ds_y_, fp(tok_norm_), ds_x_, n_embd_, 1, rms_eps_, st_);
    ck(cudaMemcpyAsync(ds_prev_, &token, sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)), "the drafter");
    ds_block_in(ds_x_, (const float*) ds_mask_.p, n_embd_, nb, pos_, ds_prev_, ds_state_, ds_rank_, ds_prev_, ds_ring_,
                kDsRing, ds_frc_, st_);
    ds_check("block_in");
    const float scale = 1.f / std::sqrt((float) head_dim_);
    // The capped full layer reads its ring, so its attention stops at the row its tags could still hold; when the
    // ring is the whole context the window is 0, as it always was, and ds_attend() reads every position.
    const int full_win = ds_ring_cap_ < opt_.max_context ? ds_ring_cap_ : 0;
    for (DsLayer& L : ds_) {
        ds_trace("block layer");
        rms_norm(ds_x_, fp(L.attn_norm), ds_y_, n_embd_, nb, ds_eps_, st_);
        lin(L.wq, ds_y_, ds_q_, nb);
        lin(L.wk, ds_y_, ds_k_, nb);
        lin(L.wv, ds_y_, ds_v_, nb);
        ds_rope(ds_q_, n_head_, nb, fp(L.q_norm), ds_eps_, ds_theta_, pos_, st_);
        ds_rope(ds_k_, n_kv_, nb, fp(L.k_norm), ds_eps_, ds_theta_, pos_, st_);
        ds_check("rope");
        ds_store_rows(ds_k_, (int) kv, L.kq, L.ks, pos_, nb, L.cap, L.tags, st_);
        ds_store_rows(ds_v_, (int) kv, L.vq, L.vs, pos_, nb, L.cap, nullptr, st_);
        ds_check("store");
        ds_trace("block attend");
        ds_attend(ds_q_, Kvq4{L.kq, L.ks}, Kvq4{L.vq, L.vs}, L.tags, L.cap, pos_, nb,
                  L.swa ? ds_window_ : full_win, n_head_, n_kv_, head_dim_, scale, ds_att_, st_);
        ds_check("attend");
        lin(L.wo, ds_att_, ds_y_, nb);
        axpy(ds_y_, 1.f, ds_x_, (int) (nb * E), true, st_);
        rms_norm(ds_x_, fp(L.ffn_norm), ds_y_, n_embd_, nb, ds_eps_, st_);
        lin(L.gate, ds_y_, ds_g_, nb);
        lin(L.up, ds_y_, ds_u_, nb);
        swiglu_clamp(ds_g_, ds_u_, ds_h_, nb * ds_ff_, INFINITY, st_);
        lin(L.down, ds_h_, ds_y_, nb);
        axpy(ds_y_, 1.f, ds_x_, (int) (nb * E), true, st_);
        ds_check("ffn");
    }
    ds_trace("block head");
    // The heads read the mask rows only: row 0 is the anchor, a token the model already has, and a mask row's
    // hidden predicts the token at its own position.  nd guesses, one after the anchor.
    const int nd = nb - 1;
    rms_norm(ds_x_ + E, fp(ds_norm_), ds_h_, n_embd_, nd, ds_eps_, st_);
    lin(output_, ds_h_, ds_base_, nd);
    lin(ds_wh_, ds_h_, ds_ctxh_, nd);
    lin(ds_wf_, ds_frc_, ds_ctxf_, 1);
    ds_check("head");
}

// One guess: the Markov head's step i and its scores into logits_, where draft() picks.  i == 0 runs the block first.
void Inkling2::draft_step(int32_t token, int i) {
    if (!ds_loaded_) throw std::logic_error("inkling2: no drafter");
    if (ds_trace_on_) std::fprintf(stderr, "inkling2 ds: draft_step token=%d i=%d pos=%lld\n", token, i, (long long) pos_);
    // STRATA_ROUND_PROF=1: a guess's time by the block, the Markov fold and the output matrix.  Off unless asked for.
    static const bool prof = std::getenv("STRATA_ROUND_PROF") != nullptr;
    const Clock::time_point t_all = Clock::now();
    const int nb = (int) std::min<int64_t>({(int64_t) ds_block_, (int64_t) opt_.window, opt_.max_context - pos_});
    if (nb < 2 || pos_ < 1) throw std::logic_error("draft: the drafter has no block to guess");
    if (i == 0) {
        ds_block(token, nb);
        ds_nb_ = nb - 1;
    }
    if (prof) ck(cudaStreamSynchronize(cs(st_)), "the drafter");   // the block's true time, not its launches'
    const double block_ms = ms_since(t_all);
    if (i < 0 || i >= ds_nb_) throw std::logic_error("draft: the block's rows are done");
    if (!ds_fold_done_) {   // output . hidden_out's bias, once: the fold's constant part
        ds_trace("fold bias");
        lin(output_, fp(ds_ob_), ds_fold_b_, 1);
        ds_check("fold bias");
        ds_fold_done_ = true;
    }
    ds_trace("markov");
    ck(cudaMemcpyAsync(ds_prev_, &token, sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)), "the drafter");
    ds_markov_in(ds_state_, (const uint16_t*) ds_w1_.p, ds_prev_, ds_in_, ds_rank_, st_);
    lin(ds_wsp_, ds_in_, ds_sp_, 1);
    ds_markov_step(ds_ctxh_ + (size_t) i * 3 * ds_rank_, ds_ctxf_, fp(ds_jb_), ds_sp_, ds_state_, ds_lat_, ds_rank_,
                   st_);
    ds_check("markov");
    ds_trace("scores");
    lin(ds_hout_, ds_lat_, ds_fy_, 1);           // hidden_out . latent
    lin(output_, ds_fy_, logits_, 1);            // ... through the output matrix
    axpy(ds_base_ + (size_t) i * n_vocab_, 1.f, logits_, n_vocab_, true, st_);
    axpy(ds_fold_b_, 1.f, logits_, n_vocab_, true, st_);
    // The drafter's logits take the target's cap, as ds_pick() does: cap * tanh(sum / cap), then the tail
    // outside the unpadded vocabulary is -inf so that the pick cannot read it.
    ink_softcap(logits_, n_unpadded_, n_vocab_, 1, ds_cap_ > 0.f ? ds_cap_ : INFINITY, st_);
    ds_check("scores");
    if (prof) {
        ck(cudaStreamSynchronize(cs(st_)), "the drafter");   // the head's true time too
        std::fprintf(stderr, "ds: i=%d block=%.2f head=%.2f\n", i, block_ms, ms_since(t_all) - block_ms);
    }
}

// The first `blocks` residual streams and the current one, from float `at` of each.
InkStates Inkling2::streams_of(int blocks, size_t at) const {
    InkStates s;
    for (int i = 0; i < blocks; ++i) s.p[s.n++] = bl_[i] + at;
    s.p[s.n++] = r_ + at;
    return s;
}

void Inkling2::copy_rows(const float* from, float* to, int n) const {
    ck(cudaMemcpyAsync(to, from, (size_t) n * n_embd_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "rows");
}

// Points the six carried buffers at `at` (rows_ rows each), or back at the arena's with null.
void Inkling2::carry_at(float* at) {
    const auto place = [&](int i) { return at ? at + (size_t) i * rows_ * n_embd_ : home_[i]; };
    for (int i = 0; i < kBlocks; ++i) bl_[i] = place(i);
    bank_ = place(kBlocks);
    bank_out_ = place(kBlocks + 1);
}

// A loop controller: out = cur - tanh(forget) * cur + tanh(gain) * msg, the two gates from cur and msg.  out may
// be cur.
void Inkling2::control(const float* cur, const float* msg, const Ctrl& c, float* out, int n) {
    ink_cat_norm(cur, msg, cat_, n_embd_, n, st_);
    lin(c.down, cat_, ch_, n);
    lin(c.gain, ch_, gain_, n);
    lin(c.forget, ch_, forget_, n);
    ink_gate(cur, msg, gain_, forget_, out, (size_t) n * n_embd_, st_);
}

// A layer from its input to its router's copy: the attention, the block's residual, and the experts' input.
void Inkling2::layer_head(Layer& L, int il, int n) {
    if (il == lo_) pass_ = 0;   // a call starts at its first layer
    if (ds_loaded_) {           // the drafter's features: the inputs of three layer applications
        const int visit = visit_of(il, pass_of(il));
        for (int k = 0; k < 3; ++k)
            if (visit == ds_visit_[k]) copy_rows(r_, ds_tap_ + (size_t) k * rows_ * n_embd_, n);
    }
    Block& B = blocks_[(size_t) il];
    Slot& S = slots_[(size_t) slot_of(il, pass_of(il))];
    const int e = n_embd_, kv = n_kv_ * head_dim_;

    if (il == 0) {   // the tokens' embeddings, normed
        rms_norm(r_, fp(tok_norm_), mixf_, e, n, rms_eps_, st_);
        copy_rows(mixf_, r_, n);
    }
    // A later pass of the core starts again from the stream the core's first block started from, with the pass
    // before it as its bank: that pass's later block (if the core has two) and its output.
    const int core_block = core_start_ / blk_;
    const int n_bank = (core_end_ - core_start_) / blk_ - 1;
    if (il == core_start_ && pass_ > 0) {
        if (n_bank > 0) copy_rows(bl_[core_block + 1], bank_, n);
        copy_rows(r_, bank_out_, n);
        copy_rows(bl_[core_block], r_, n);
    }

    // the attention's inputs: a mix of the streams so far, one for a window layer and one each for Q, K and V for
    // a full one
    const float* in[3] = {r_, r_, r_};
    const bool looped = pass_of(il) > 0;   // a later pass of the core: its inputs take the pass before's messages
    if (il > 0) {
        float* out[3] = {in_[0], in_[1], in_[2]};
        ink_mix(streams_of((il - 1) / blk_ + 1, 0), fp(B.attn_query), B.swa ? 1 : 3, out, e, n, st_);
        in[0] = in_[0];
        in[1] = B.swa ? in_[0] : in_[1];
        in[2] = B.swa ? in_[0] : in_[2];
    }
    float* const* msg = msg_;   // the pass's messages for this layer
    if (looped) {
        // the layer's four messages, a query each, from the bank the pass before it left
        InkStates bank;
        if (n_bank > 0) bank.p[bank.n++] = bank_;
        bank.p[bank.n++] = bank_out_;
        for (int j = 0; j < kCtrl; ++j) {
            float* one[1] = {msg_[j]};
            ink_mix(bank, fp(B.msg_query) + (size_t) j * n_embd_, 1, one, e, n, st_);
        }
        // Q's last: a window layer's three inputs are one buffer until the messages make them differ
        for (int j = 2; j >= 0; --j) control(in[j], msg_[j], B.ctrl[j], in_[j], n);
        for (int j = 0; j < 3; ++j) in[j] = in_[j];
    }
    const float* x[3];
    if (B.swa && !looped) {
        rms_norm(in[0], fp(B.attn_norm), xin_[0], e, n, rms_eps_, st_);
        x[0] = x[1] = x[2] = xin_[0];
    } else {   // three inputs
        const float* w[3] = {fp(B.attn_norm), fp(B.attn_norm), fp(B.attn_norm)};
        if (!B.swa) {
            w[0] = fp(B.q_norm);
            w[1] = fp(B.k_norm);
            w[2] = fp(B.v_norm);
        }
        for (int j = 0; j < 3; ++j) rms_norm(in[j], w[j], xin_[j], e, n, rms_eps_, st_);
        for (int j = 0; j < 3; ++j) x[j] = xin_[j];
    }
    dbg("attn_in", il, xin_[0], e);

    lin(B.wq, x[0], q_, n);
    lin(B.wk, x[1], kraw_, n);
    lin(B.wv, x[2], vraw_, n);
    lin(B.rel, x[0], rr_, n);
    lin(B.gate, x[0], gate_, n);
    lin(B.sink, x[0], sink_, n);
    const float *kd = nullptr, *vd = nullptr;
    if (!B.swa) {
        lin(B.k_dyn, x[1], kdyn_, n);
        lin(B.v_dyn, x[2], vdyn_, n);
        kd = kdyn_;
        vd = vdyn_;
    }
    const float alpha = B.swa ? 0.f : log_alpha_;
    // A recorded launch reads each token's position from the card (Engine::at_) instead of the host's pos_.
    const long long* at = recording_ ? at_ : nullptr;
    // K and V through their convolutions, then Q, K, V and the relative positions' clip or RMS
    ink_conv(kraw_, past_k(S), fp(B.k_conv), kd, k_, kv, n_kv_, taps_, n, st_, snap_of(past_k(S)), rec_n_, snap_bits_);
    ink_conv(vraw_, past_v(S), fp(B.v_conv), vd, v_, kv, n_kv_, taps_, n, st_, snap_of(past_v(S)), rec_n_, snap_bits_);
    ink_clip(q_, fp(B.q_clip), qk_clip_, head_dim_, n_head_, n, pos_, alpha, log_floor_, st_, at);
    ink_clip(k_, nullptr, qk_clip_, head_dim_, n_kv_, n, pos_, 0.f, 1.f, st_, at);
    ink_head_rms(v_, head_dim_, n_kv_, n, rms_eps_, st_);
    ink_clip(rr_, fp(B.rel_clip), rel_clip_, n_rel_, n_head_, n, pos_, alpha, log_floor_, st_, at);
    // the caches, q4_0: a row the position, or its place in a window layer's ring
    if (at) {
        store_q4_at(k_, S.k_quants, S.k_scales, kv, at, n, B.swa ? ring_ : 0, st_);
        store_q4_at(v_, S.v_quants, S.v_scales, kv, at, n, B.swa ? ring_ : 0, st_);
    } else if (B.swa) {
        const int at = (int) (pos_ % ring_), head = std::min(n, ring_ - at);
        store_q4(k_, S.k_quants, S.k_scales, kv, at, head, st_);
        store_q4(v_, S.v_quants, S.v_scales, kv, at, head, st_);
        if (head < n) {
            store_q4(k_ + (size_t) head * kv, S.k_quants, S.k_scales, kv, 0, n - head, st_);
            store_q4(v_ + (size_t) head * kv, S.v_quants, S.v_scales, kv, 0, n - head, st_);
        }
    } else {
        store_q4(k_, S.k_quants, S.k_scales, kv, pos_, n, st_);
        store_q4(v_, S.v_quants, S.v_scales, kv, pos_, n, st_);
    }

    InkAttn a;
    a.q = q_;
    a.r = rr_;
    a.sink = sink_;
    a.keys = Kvq4{S.k_quants, S.k_scales};
    a.vals = Kvq4{S.v_quants, S.v_scales};
    a.rel_bias = fp(B.rel_bias);
    a.gate = gate_;
    a.out = att_;
    a.score = score_;
    a.score_n = score_n_;
    a.pos = pos_;
    a.at = at;
    a.room = at ? room(n) : 0;
    a.rows = n;
    a.n_head = n_head_;
    a.n_kv = n_kv_;
    a.dim = head_dim_;
    a.n_rel = n_rel_;
    a.extent = B.extent;
    a.window = B.swa ? window_ : 0;
    a.ring = B.swa ? ring_ : 0;
    a.scale = 1.f / std::sqrt((float) head_dim_);
    a.q4_check = q4_check_;
    a.check = ck_;
    if (n >= kStageRows && ink_attend_batch(a, st_)) {
        // the prompt's tokens on the tensor cores, no score written out
    } else {
        ink_attend(a, st_);
    }
    lin(B.wo, att_, aoraw_, n);
    // the first layer of a block starts a new stream from the attention's output; the one it had joins the mixes
    const int mode = il % blk_ != 0 ? 0 : il == core_start_ && looped ? 2 : 1;
    if (n == 1) {
        ink_conv_add(aoraw_, past_a(S), fp(B.a_conv), ao_, r_, mode == 1 ? bl_[il / blk_] : nullptr, 1.f, mode, e,
                     taps_, st_);
    } else {
        ink_conv(aoraw_, past_a(S), fp(B.a_conv), nullptr, ao_, e, 1, taps_, n, st_, snap_of(past_a(S)), rec_n_,
                 snap_bits_);
        if (il % blk_ == 0) {
            if (!(il == core_start_ && looped)) copy_rows(r_, bl_[il / blk_], n);
            copy_rows(ao_, r_, n);
        } else {
            axpy(ao_, 1.f, r_, n * e, true, st_);
        }
    }
    dbg("attn", il, ao_, e);

    // the experts' input
    float* mixed[1] = {mixf_};
    ink_mix(streams_of(il / blk_ + 1, 0), fp(B.ffn_query), 1, mixed, e, n, st_);
    if (looped) control(mixf_, msg[3], B.ctrl[3], mixf_, n);
    kernels::native_add_rms_norm_q8_1(mixf_, nullptr, fp(B.ffn_norm), xn_, xq_, e, n, rms_eps_, sum_threads(e), st_);
    dbg("ffn_in", il, xn_, e);
    if (!batched(L, n)) moe_router(L, n);
}

// The experts' sum through its convolution, onto the stream.
void Inkling2::layer_tail(Layer&, int il, int n) {
    const Slot& S = slots_[(size_t) slot_of(il, pass_of(il))];
    if (n == 1) {
        ink_conv_add(fo_, past_f(S), fp(blocks_[(size_t) il].f_conv), fc_, r_, nullptr, 1.f, 0, n_embd_, taps_, st_);
    } else {
        ink_conv(fo_, past_f(S), fp(blocks_[(size_t) il].f_conv), nullptr, fc_, n_embd_, 1, taps_, n, st_,
                 snap_of(past_f(S)), rec_n_, snap_bits_);
        axpy(fc_, 1.f, r_, n * n_embd_, true, st_);
    }
    if (ds_loaded_ && il == n_layer_ - 1) ds_commit(n);   // the drafter's features and caches for this call
}

// The experts' SiTU, on the card.
void Inkling2::experts_act(const float* gu, float* h, int n_ff, int rows, float limit,
                           const ExpertScales* es) const {
    (void) limit;   // SiTU has no SwiGLU limit
    situ_rows(gu, h, n_ff, rows, expert_situ_b_, expert_situ_lb_, st_, es);
}

// The output mix over the residual streams, normed.
void Inkling2::output_rows(int first, int rows, float* h) {
    const size_t at = (size_t) first * n_embd_;
    float* mixed[1] = {mixf_ + at};
    ink_mix(streams_of((n_layer_ - 1) / blk_ + 1, at), fp(out_query_), 1, mixed, n_embd_, rows, st_);
    rms_norm(mixf_ + at, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

// The scores' soft cap, and the output matrix's rows past the vocabulary's unpadded size out of every pick.
void Inkling2::finish_logits(float* logits, int rows) {
    if (softcap_ > 0.f || n_unpadded_ < n_vocab_) {
        ink_softcap(logits, n_unpadded_, n_vocab_, rows, softcap_ > 0.f ? softcap_ : INFINITY, st_);
    }
}

// What llama.cpp's MoE graph does for this model: sigmoid gates, the n_used largest of gate + bias, and weights
// from the bare gates, divided by their sum and scaled.
void Inkling2::route(int il, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    const std::vector<float>& bias = blocks_[(size_t) il].probs_b;
    float* pick = probs + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        probs[e] = 1.f / (1.f + std::exp(-logits[e]));
        pick[e] = probs[e] + bias[(size_t) e];
    }
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = sum + 1e-20f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.f) w[k] *= w_scale_;
    }
}

bool Inkling2::route_card(int il, int n, int32_t* ids, float* w) {
    const Block& B = blocks_[(size_t) il];
    route_rows(rl_, n_expert_, n_used_, n, 1, 1.f, B.probs_b_dev.p ? fp(B.probs_b_dev) : nullptr, nullptr, true,
               w_scale_, ids, w, st_);
    return true;
}

// No shared expert: the routed experts' sum starts from nothing.
void Inkling2::moe_shared(const Layer&, int, int n) {
    ck(cudaMemsetAsync(fo_, 0, (size_t) n * n_embd_ * sizeof(float), cs(st_)), "experts");
}

// ---- a sequence's state and rows ----

// The last keep_ positions before `pos` as runs of a ring's rows: f(the run's place among the keep_, its first
// ring row, its rows).  A position before the sequence's start has no run.
template <class F>
void Inkling2::window_runs(int64_t pos, F&& f) const {
    for (int64_t p = std::max<int64_t>(0, pos - keep_); p < pos;) {
        const int64_t at = p % ring_, m = std::min<int64_t>(pos - p, ring_ - at);
        f((size_t) (p - (pos - keep_)), (size_t) at, (size_t) m);
        p += m;
    }
}

// What the window slots have of the sequence: the rows the next token attends, keys then values, each its nibble
// bytes and then its scales.
size_t Inkling2::extra_bytes() const {
    size_t n = 0;
    for (const Slot& s : slots_) n += blocks_[(size_t) s.il].swa ? 1 : 0;
    return n * 2 * (size_t) keep_ * kv_row();
}

// A layer's slots: each one's convolution inputs at their place in the state, and a window slot's rows behind the
// state, after the window slots before it.
void Inkling2::save_slots(int il, int64_t pos, uint8_t* dst) {
    const size_t qrow = quants_row(), srow = scales_row(), whole = 2 * (size_t) keep_ * kv_row();
    size_t rings = 0;
    for (const Slot& s : slots_) {
        const bool swa = blocks_[(size_t) s.il].swa;
        if (s.il == il && s.past) {
            ck(cudaMemcpyAsync(dst + (size_t) (s.past - state_) * sizeof(float), s.past,
                               past_floats() * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
               "save state");
            if (swa) {
                uint8_t* out = dst + state_n_ * sizeof(float) + rings * whole;
                const auto save_ring = [&](const uint8_t* cache, size_t one_row) {
                    std::memset(out, 0, (size_t) keep_ * one_row);   // the places of positions before the start
                    window_runs(pos, [&](size_t place, size_t at, size_t m) {
                        ck(cudaMemcpyAsync(out + place * one_row, cache + at * one_row, m * one_row,
                                           cudaMemcpyDeviceToHost, cs(st_)),
                           "save state");
                    });
                    out += (size_t) keep_ * one_row;
                };
                save_ring(s.k_quants, qrow);
                save_ring((const uint8_t*) s.k_scales, srow);
                save_ring(s.v_quants, qrow);
                save_ring((const uint8_t*) s.v_scales, srow);
            }
        }
        rings += swa ? 1 : 0;
    }
}

void Inkling2::save_layer(int il, int64_t pos, uint8_t* dst) { save_slots(il, pos, dst); }

void Inkling2::load_extra(const uint8_t* src, int64_t pos) {
    const size_t qrow = quants_row(), srow = scales_row();
    for (const Slot& s : slots_) {
        if (!blocks_[(size_t) s.il].swa) continue;
        const auto load_ring = [&](uint8_t* cache, size_t one_row) {
            window_runs(pos, [&](size_t place, size_t at, size_t m) {
                ck(cudaMemcpy(cache + at * one_row, src + place * one_row, m * one_row, cudaMemcpyHostToDevice),
                   "load state");
            });
            src += (size_t) keep_ * one_row;
        };
        load_ring(s.k_quants, qrow);
        load_ring((uint8_t*) s.k_scales, srow);
        load_ring(s.v_quants, qrow);
        load_ring((uint8_t*) s.v_scales, srow);
    }
}

// The full slots' rows of the whole context, keys then values a slot, each its nibble bytes and then its scales.
size_t Inkling2::card_row_bytes() const {
    size_t n = 0;
    for (const Slot& s : slots_) n += blocks_[(size_t) s.il].swa ? 0 : 1;
    return n * 2 * kv_row();
}

void Inkling2::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const size_t qrow = quants_row(), srow = scales_row();
    const size_t at_q = (size_t) first * qrow, at_s = (size_t) first * srow;
    const size_t n_q = (size_t) n * qrow, n_s = (size_t) n * srow;
    for (const Slot& s : slots_) {
        if (blocks_[(size_t) s.il].swa || !s.k_quants || n == 0) continue;
        ck(cudaMemcpy(dst, s.k_quants + at_q, n_q, cudaMemcpyDeviceToHost), "save rows");
        dst += n_q;
        ck(cudaMemcpy(dst, (const uint8_t*) s.k_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
        dst += n_s;
        ck(cudaMemcpy(dst, s.v_quants + at_q, n_q, cudaMemcpyDeviceToHost), "save rows");
        dst += n_q;
        ck(cudaMemcpy(dst, (const uint8_t*) s.v_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
        dst += n_s;
    }
}

void Inkling2::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const size_t qrow = quants_row(), srow = scales_row();
    const size_t at_q = (size_t) first * qrow, at_s = (size_t) first * srow;
    const size_t n_q = (size_t) n * qrow, n_s = (size_t) n * srow;
    const size_t sk_q = (size_t) (first - from) * qrow, sk_s = (size_t) (first - from) * srow;
    const size_t all_q = (size_t) count * qrow, all_s = (size_t) count * srow;
    for (const Slot& s : slots_) {
        if (blocks_[(size_t) s.il].swa || !s.k_quants || n == 0) continue;
        ck(cudaMemcpy(s.k_quants + at_q, src + sk_q, n_q, cudaMemcpyHostToDevice), "load rows");
        src += all_q;
        ck(cudaMemcpy((uint8_t*) s.k_scales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
        src += all_s;
        ck(cudaMemcpy(s.v_quants + at_q, src + sk_q, n_q, cudaMemcpyHostToDevice), "load rows");
        src += all_q;
        ck(cudaMemcpy((uint8_t*) s.v_scales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
        src += all_s;
    }
}

// After the core's last layer, its first again, until the passes are done.  Called for every layer a call runs,
// replayed or not, so the pass is right for the recordings' keys.
int Inkling2::next_layer(int il) const {
    if (il == core_end_ - 1) {
        if (pass_ + 1 < n_pass_) {
            ++pass_;
            return core_start_;
        }
        pass_ = 0;
    }
    return il + 1;
}

// How many layer runs a call makes: the layers once, the core's again for every pass after the first.
int Inkling2::visits() const { return n_layer_ + (n_pass_ - 1) * (core_end_ - core_start_); }

// A layer's recordings: one a pass of the core, and for a full layer one a size of the rows it reads.
int Inkling2::head_key(int il, int n) const {
    return pass_of(il) * 32 + (blocks_[(size_t) il].swa ? 0 : room_key(n));
}

int Inkling2::tail_key(int il, int) const { return pass_of(il); }

}  // namespace strata::poly
