// src/hyper/arch/inkling2/model/inkling2.cpp - the layers of Inkling 2 with a looped core.  The reference for the math is llama.cpp's
// inkling2 graph (src/models/inkling2.cpp and inkling2-loop.cpp).
//
// This file is the loader: geometry, every weight, the 48 slots' caches, the state's save and load, the route.  The
// forward's kernels are not in the tree yet, so a layer run throws.
#include "inkling2.hpp"

#include "model/meta_defaults.hpp"
#include "runtime/runtime.hpp"
#include "kernels/fwht.hpp"
#include "kernels/native_mmvq.hpp"
#include "kernels/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace hyper {
namespace {

const char* const kCtrlName[] = {"q", "k", "v", "ffn"};
// The official root layout's own controller names, in the same q, k, v, ffn order.
const char* const kRootCtrlName[] = {"attn", "k", "v", "mlp"};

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
    // "auto" is the lab's default for every family and means "place the model
    // automatically", which for this one card is no split at all. Only an
    // explicit split is refused, and the value is cleared so the shared loader
    // does not try to cut the layers across devices.
    if (opt_.layer_split == "auto") opt_.layer_split.clear();
    need(opt_.layer_split.empty(), "Inkling 2 runs on one card (--layer-split is not supported for it yet)");
    need(opt_.kv_format == KvFmt::kQ4_0 || opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kFp16,
         "Inkling 2's attention caches are q4_0, q8_0 or fp16: --kv q4_0, --kv q8_0 or --kv fp16");
    if (!opt_.kv_given) {
        opt_.kv_format = KvFmt::kQ4_0;
        std::fprintf(stderr, "hyper: Inkling 2: --kv not given, using q4_0, its default cache format\n");
    }
    // The drafter's kernels read q4_0 rows in registers (q4_val, ds_attend_kernel), so a q8_0 or fp16 cache would
    // hand them the wrong bytes.  A drafter beside another format is refused, not quietly turned off.
    if (asked_draft && opt_.kv_format != KvFmt::kQ4_0)
        throw std::runtime_error(std::string("Inkling 2: --draft-model reads q4_0 cache rows, so it needs --kv q4_0; "
                                             "it cannot run with --kv ") + kv_fmt_name());
    load_shape();
    opt_.draft = asked_draft;
    const MetaValue* arch = gg_->get("general.architecture");
    root_layout_ = arch && arch->s == "inkling2";
    if (root_layout_) {
        // The official root file declares block_count as the cache-slot count: 24 physical layers plus the
        // (n_pass - 1) * (core_end - core_start) extra applications of the loop, 48.  Its weights are blk.0..23,
        // so the physical count is the highest blk.N present, not block_count.
        int top = -1;
        for (int il = 0; il < std::max(n_layer_, 1024); ++il)
            if (gg_->find(blk(il, "attn_q.weight")) || gg_->find(blk(il, "ffn_norm.weight"))) top = il;
        if (top < 0) throw std::runtime_error("inkling2: the file has no blk.N tensors to map");
        n_layer_ = top + 1;
    }
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    const std::string arch_name = gg_->get("general.architecture")->s;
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
    if (opt_.kv_rotate && head_dim_ != 64 && head_dim_ != 128 && head_dim_ != 256)
        throw std::runtime_error("--kv-rotate needs an attention key length of 64, 128 or 256 values (fwht_rows); "
                                 "this model has " + std::to_string(head_dim_));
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
    // W12: these three change the arithmetic, so an absent key is this model refusing a file it cannot read
    // correctly.  A silent 0 here dropped the router's scale and the logit cap; a silent padded count made
    // <|unused_N|> rows sampleable.
    const MetaValue* scale = find("expert_weights_scale");
    hyper::inkling2::require_meta(scale != nullptr, arch_name, "expert_weights_scale");
    w_scale_ = (float) scale->num();
    expert_situ_b_ = shape_f("activation.situ_beta");
    expert_situ_lb_ = shape_f("activation.situ_linear_beta");
    need(expert_situ_b_ > 0 && expert_situ_lb_ >= 0, "bad activation.situ_beta");
    const MetaValue* cap = find("final_logit_softcapping");
    hyper::inkling2::require_meta(cap != nullptr, arch_name, "final_logit_softcapping");
    softcap_ = (float) cap->num();
    const MetaValue* unpadded = find("vocab_size_unpadded");
    hyper::inkling2::require_meta(unpadded != nullptr, arch_name, "vocab_size_unpadded");
    n_unpadded_ = (int) unpadded->u;
    need(n_unpadded_ > 0 && n_unpadded_ <= n_vocab_, "bad vocab_size_unpadded");
    auto first_u_any = [&](const char* a, const char* b) {
        const MetaValue* v = find(a);
        if (!v) v = find(b);
        need(v != nullptr, a);
        return (int) v->u;
    };
    core_start_ = first_u_any("loop.start", "loop.core_start");
    core_end_ = first_u_any("loop.end", "loop.core_end");
    n_pass_ = first_u_any("loop.count", "num_loops");
    rank_ = shape_i("loop.gate_rank");
    const MetaValue* varying = find("loop.varying");
    need(!varying || varying->u == 0, "a loop of a varying number of passes is not supported");
    need(n_pass_ >= 2 && n_pass_ <= 8 && rank_ > 0 && core_start_ > 0 && core_start_ < core_end_ &&
             core_end_ <= n_layer_ && core_start_ % blk_ == 0 && core_end_ % blk_ == 0,
         "bad loop");
    need((core_end_ - core_start_) / blk_ - 1 <= 1, "a loop core of more than two blocks is not supported");
    if (root_layout_) {
        // The root file may declare either the physical count or the slot count; anything else is malformed.
        const int declared = shape_i("block_count");
        need(declared == n_layer_ || declared == n_layer_ + (n_pass_ - 1) * (core_end_ - core_start_),
             "the root file's block_count does not agree with its layers, loop core and passes");
    }
    // every expert's scale goes on its joined gate and up product, whatever the experts' type
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
    // --attn-requant: the attention's six matrices quantized again to that type at load, fewer bytes a token than the
    // file's own.  --loop-bf16: the loop controllers' matrices as BF16, half the bytes of their F32.  Both are this
    // model's alone; another family never reads them, and neither touches the KV caches or the context.
    attn_type_ = opt_.attn_requant == "q4_0" ? 2 : opt_.attn_requant == "q5_0" ? 6 : opt_.attn_requant == "iq4_nl" ? 20 : 0;
    if (!opt_.attn_requant.empty() && attn_type_ == 0)
        throw std::runtime_error("--attn-requant takes q4_0, q5_0 or iq4_nl");
    if (attn_type_) guess_type_ = attn_type_;
    ctrl_bf16_ = opt_.loop_bf16;
    if (attn_type_) {
        const double bytes = (attn_type_ == 6 ? 22.0 : 18.0) / 32.0;   // Q5_0 a 22-byte block, Q4_0 and IQ4_NL 18
        std::fprintf(stderr, "hyper: --attn-requant %s: the attention's six matrices quantized again at load, "
                             "%.2f bytes a weight instead of the file's; the answers move a little\n",
                     opt_.attn_requant.c_str(), bytes);
    }
    if (ctrl_bf16_) {
        std::fprintf(stderr, "hyper: --loop-bf16: the loop controllers' matrices in BF16, not F32: half the "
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
    // swa_ holds exactly the n_layer_ physical layers the pattern describes (load_geometry, :175).  The
    // base loader appends the model's own nextn block at il == n_layer_ (block_layer_), which the pattern
    // does not cover; it is not read out of bounds and is treated as a full-attention block, the loader's
    // value-initialized default.
    B.swa = il < (int) swa_.size() && swa_[(size_t) il];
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
        // The loop layout stores one msg_query [n_embd, 4] a core layer.  The official root layout stores the two
        // query tables once, [n_embd, 2 x core layers], and core layer core_start + i takes its four rows from
        // them as q[2i], kv[2i], kv[2i + 1], q[2i + 1] (llama.cpp conversion/inkling2.py:323-329, a name
        // dictionary for the official layout; the loop path is unchanged).
        const auto root_msg = [&](int i) -> Dev {
            const TensorInfo* q = gg_->find("loop_res_query.weight");
            const TensorInfo* kv = gg_->find("loop_kv_res_query.weight");
            const int nc = core_end_ - core_start_;
            if (!q || !kv || q->type != kTypeF32 || kv->type != kTypeF32 || q->shape.size() != 2 ||
                kv->shape.size() != 2 || (int64_t) q->shape[0] != e || (int64_t) kv->shape[0] != e ||
                (int64_t) q->shape[1] != 2 * nc || kv->shape[1] != q->shape[1] || i < 0 || i >= nc)
                throw std::runtime_error("inkling2: loop_res_query.weight and loop_kv_res_query.weight are not F32 "
                                         "[embedding, 2 x the core layers]");
            const float* qd = (const float*) gg_->data(*q);
            const float* kd = (const float*) gg_->data(*kv);
            const size_t at = (size_t) (2 * i) * (size_t) e;
            std::vector<float> rows((size_t) kCtrl * (size_t) e);
            std::memcpy(rows.data(), qd + at, (size_t) e * sizeof(float));
            std::memcpy(rows.data() + e, kd + at, (size_t) e * sizeof(float));
            std::memcpy(rows.data() + 2 * e, kd + at + e, (size_t) e * sizeof(float));
            std::memcpy(rows.data() + 3 * e, qd + at + e, (size_t) e * sizeof(float));
            const size_t bytes = rows.size() * sizeof(float);
            Dev d{dense_ ? (void*) (dense_ + dense_at_) : nullptr, kTypeF32, (int) e, kCtrl};
            dense_at_ += pad(bytes) + kTail;
            if (!dense_) return d;
            if (dense_at_ > dense_bytes_)
                throw std::runtime_error("the dense arena is too small for loop_msg_query.weight");
            h2d(d.p, rows.data(), bytes);
            return d;
        };
        B.msg_query = root_layout_ ? root_msg(il - core_start_) : f32("loop_msg_query.weight", e, kCtrl);
        // --loop-bf16: a `fix` takes upload() past the file's F32 to the matrices' BF16; the kernels read both
        auto ctl = [&](const std::string& n, int64_t a, int64_t b) {
            return ctrl_bf16_ ? upload(tensor(il, n.c_str()), blk(il, n.c_str()), a, b, kFloatMat,
                                       [](float v) { return v; })
                              : f32(n.c_str(), a, b);
        };
        for (int c = 0; c < kCtrl; ++c) {
            const std::string pre = root_layout_ ? std::string("loop_") + kRootCtrlName[c] + "_"
                                                 : std::string("loop_") + kCtrlName[c] + "_ctrl_";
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

// The host KV tier's arena allocator: pinned host memory (cudaMallocHost), so gathers run zero-copy
// over PCIe. Installed once, before the first Arena is built; a refusal falls back to pageable memory
// inside the arena (host page faults, never a wrong answer).
namespace {
void* kv_arena_alloc(size_t bytes) {
    void* p = nullptr;
    return cudaMallocHost(&p, bytes) == cudaSuccess ? p : nullptr;
}
void kv_arena_release(void* p) { cudaFreeHost(p); }
}  // namespace

// Open the host KV tier over the full slots (HYPER_INKLING2_KV_TIER=1, exact). Layers here are SLOTS:
// the full-attention slots in slots_ order - a per-physical-layer index would halve the cache on the
// looped core. False (a refused shape, named on stderr) leaves today's whole-context VMM path.
bool Inkling2::kv_tier_open() {
    if (!kv_host::kv_tier_armed() || kv_tier_.on()) return kv_tier_.on();
    kv_full_of_.assign(slots_.size(), -1);
    int full = 0;
    for (size_t si = 0; si < slots_.size(); ++si)
        if (!blocks_[(size_t) slots_[si].il].swa) kv_full_of_[si] = full++;
    if (full == 0 || full > 64) {
        std::fprintf(stderr, "hyper: inkling2 KV tier: %d full slots, outside the slab's 64 - tier off\n", full);
        return false;
    }
    const bool fp16 = kv_fmt() == InkKvFmt::kFp16;
    kv_planes_ = fp16 ? 2 : 4;
    const size_t qrow = quants_row(), srow = scales_row();
    kv_host::Config c;
    c.layers = full;
    c.planes = kv_planes_;
    c.max_rows = (int) opt_.max_context;
    c.max_blocks = (int) ((opt_.max_context + kv_host::kBlockRows - 1) / kv_host::kBlockRows);
    c.max_sequences = 1;
    // The slab's flat reach in rows (HYPER_INKLING2_KV_SLAB_ROWS, default 16384): past it, decode
    // attend folds chunk by chunk through the ring halves.
    int slab_rows = 16384;
    if (const char* v = std::getenv("HYPER_INKLING2_KV_SLAB_ROWS")) {
        const int want = std::atoi(v);
        if (want >= 2048) slab_rows = want;
    }
    slab_rows = std::min(slab_rows, (int) opt_.max_context);
    c.slots_per_layer = std::max(2, slab_rows / kv_host::kBlockRows);
    const size_t rb[4] = {qrow, srow, qrow, srow};
    const size_t pb[4] = {fp16 ? qrow * kv_host::kBlockRows : rb[0] * kv_host::kBlockRows,
                          fp16 ? qrow * kv_host::kBlockRows : rb[1] * kv_host::kBlockRows,
                          rb[2] * kv_host::kBlockRows, rb[3] * kv_host::kBlockRows};
    for (int p = 0; p < kv_planes_; ++p) c.plane_block[p] = pb[p];
    kv_host::set_arena_alloc({kv_arena_alloc, kv_arena_release});
    std::string err;
    if (!kv_tier_.open(c, err)) {
        std::fprintf(stderr, "hyper: %s - host KV tier off, resident cache kept\n", err.c_str());
        return false;
    }
    kv_slots_ = c.slots_per_layer;
    // The copy stream and its two ping-pong events (rolling fold), and the pinned store staging.
    cudaStream_t cp = nullptr;
    ck(cudaStreamCreateWithFlags(&cp, cudaStreamNonBlocking), "kv tier copy stream");
    kv_copy_st_ = cp;
    for (void*& ev : kv_ev_) ck(cudaEventCreateWithFlags((cudaEvent_t*) &ev, cudaEventDisableTiming), "kv tier events");
    kv_stage_bytes_ = (size_t) rows_ * kv_row() + kv_host::kBlockRows * kv_row();
    kv_stage_ = (uint8_t*) hmalloc(kv_stage_bytes_, "kv tier staging");
    std::fprintf(stderr,
                 "hyper: inkling2 KV tier: %d full slots on a %d-block slab (%.1f MiB VRAM a slot), "
                 "host arena %.1f MiB pinned, %d blocks at %d rows\n",
                 full, kv_slots_, (double) kv_tier_.vram_bytes() / full / 1048576.0,
                 (double) kv_tier_.host_bytes() / 1048576.0, c.max_blocks, kv_host::kBlockRows);
    return true;
}

// Copy the rows just stored at [first, first+n) of tier layer tl from the slab into the authoritative
// host arena. The store ordered itself on st_; the copy stream waits that event, stages the rows
// (plane-major, contiguous - the ring's block break is gathered here), and the host appends them from
// pinned staging once the copy event lands. One event sync a stored layer (the v1 law, named).
void Inkling2::kv_append_rows(int tl, int64_t first, int n, const uint8_t* planes_d[4]) {
    const size_t qrow = quants_row(), srow = scales_row();
    const size_t rb[4] = {qrow, srow, qrow, srow};
    const bool fp16 = kv_fmt() == InkKvFmt::kFp16;
    cudaStream_t cp = cs(kv_copy_st_);
    ck(cudaEventRecord((cudaEvent_t) kv_ev_[0], cs(st_)), "kv tier append event");
    ck(cudaStreamWaitEvent(cp, (cudaEvent_t) kv_ev_[0], 0), "kv tier append wait");
    // Plane-major staging: plane p's n rows at staging + p * n * rb(p) (fp16: p * n * qrow).
    int64_t at = first;
    int left = n;
    while (left > 0) {
        const int block = (int) (at / kv_host::kBlockRows);
        const int row = (int) (at % kv_host::kBlockRows);
        const int take = std::min(left, kv_host::kBlockRows - row);
        const int slot = kv_tier_.slot_of(tl, block);
        if (slot < 0) throw std::logic_error("the inkling2 KV tier: appended block is not in the slab ring");
        const size_t slab_row = (size_t) slot * kv_host::kBlockRows + (size_t) row;
        size_t dst_off = 0;
        for (int p = 0; p < kv_planes_; ++p) {
            const size_t rbytes = fp16 ? qrow : rb[p];
            ck(cudaMemcpyAsync(kv_stage_ + dst_off + (size_t) (at - first) * rbytes,
                               planes_d[p] + slab_row * rbytes, (size_t) take * rbytes, cudaMemcpyDeviceToHost, cp),
               "kv tier append copy");
            dst_off += (size_t) n * rbytes;
        }
        at += take;
        left -= take;
    }
    ck(cudaEventRecord((cudaEvent_t) kv_ev_[1], cp), "kv tier append done");
    ck(cudaEventSynchronize((cudaEvent_t) kv_ev_[1]), "kv tier append done");
    const void* hp[4];
    size_t dst_off = 0;
    for (int p = 0; p < kv_planes_; ++p) {
        hp[p] = kv_stage_ + dst_off;
        dst_off += (size_t) n * (fp16 ? qrow : rb[p]);
    }
    std::vector<int> rows;
    if (!kv_tier_.append(tl, first, n, hp, kv_planes_, rows))
        throw std::logic_error("the inkling2 KV tier: append refused for slot " + std::to_string(tl));
}

// Every application of a layer has caches of its own: a full layer's keep a row a position, a window layer's a
// ring of the rows a call can read.  The convolutions' past inputs are in state_.  A row is its format's: q4_0's
// nibble bytes and fp16 scales, q8_0's int8 codes and the same scales, or fp16's halves alone.
void Inkling2::alloc_caches() {
    ring_ = std::min(opt_.max_context, window_ + rows_);
    keep_ = std::min(window_, ring_);
    const size_t qrow = quants_row(), srow = scales_row();
    std::fprintf(stderr, "hyper: %s KV cache: %zu bytes a row\n", kv_fmt_name(), kv_row());
    int full = 0, rings = 0;
    for (const Slot& s : slots_) {
        if (blocks_[(size_t) s.il].swa) ++rings;
        else ++full;
    }
    std::fprintf(stderr, "hyper: inkling2: %d slots, %d full, %d windowed\n", (int) slots_.size(), full, rings);
    const bool tiered = kv_tier_open();
    float* st = state_;
    for (size_t si = 0; si < slots_.size(); ++si) {
        Slot& s = slots_[si];
        if (!runs(s.il)) continue;
        s.past = st;
        st += past_floats();
        if (blocks_[(size_t) s.il].swa) {
            s.k_quants = (uint8_t*) seq_alloc((size_t) ring_ * qrow, "the attention cache");
            s.k_scales = srow ? (uint16_t*) seq_alloc((size_t) ring_ * srow, "the attention cache") : nullptr;
            s.v_quants = (uint8_t*) seq_alloc((size_t) ring_ * qrow, "the attention cache");
            s.v_scales = srow ? (uint16_t*) seq_alloc((size_t) ring_ * srow, "the attention cache") : nullptr;
        } else if (tiered) {
            // The slab: quota blocks a slot on the card; the whole context lives in the host arena.
            const int tl = kv_full_of_[si];
            const size_t phys = (size_t) kv_slots_ * kv_host::kBlockRows;
            const bool fp16 = kv_fmt() == InkKvFmt::kFp16;
            for (int p = 0; p < kv_planes_; ++p)
                kv_slab_[tl][p] = (uint8_t*) seq_alloc(phys * (fp16 ? qrow : (p % 2 ? srow : qrow)),
                                                       "the attention cache slab");
            s.k_quants = kv_slab_[tl][0];
            s.k_scales = kv_planes_ > 2 ? (uint16_t*) kv_slab_[tl][1] : nullptr;
            s.v_quants = kv_slab_[tl][kv_planes_ > 2 ? 2 : 1];
            s.v_scales = kv_planes_ > 2 ? (uint16_t*) kv_slab_[tl][3] : nullptr;
        } else {
            s.k_quants = (uint8_t*) kv_alloc(qrow, 1);
            s.k_scales = srow ? (uint16_t*) kv_alloc(srow, 1) : nullptr;
            s.v_quants = (uint8_t*) kv_alloc(qrow, 1);
            s.v_scales = srow ? (uint16_t*) kv_alloc(srow, 1) : nullptr;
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
    // The host tier's fold partials: chunks of half a slab (quota/2 blocks) over the whole context,
    // one token's splits (8 splits x 130 floats a head) a chunk. Refused by name at the fold if short.
    if (kv_tier_.on()) {
        const int half = std::max(1, kv_slots_ / 2);
        const int64_t blocks = (opt_.max_context + kv_host::kBlockRows - 1) / kv_host::kBlockRows;
        const int nchunks = (int) ((blocks + half - 1) / half);
        fold_n_ = (size_t) n_head_ * 8 * (128 + 2) * (size_t) nchunks;
        fold_ = fbuf(fold_n_);
    }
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
    // The attention's three inputs in Q8_1, a slot each: the projections of one input reuse its blocks
    aq_ = fbuf((3 * n * kernels::native_q8_1_bytes(n_embd_) + sizeof(float) - 1) / sizeof(float));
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
    const auto mat = [&](const std::string& name, uint64_t n_in, uint64_t n_out) {
        const TensorInfo* t = find(name, n_in, n_out);
        return Dev{to_dev(t), t->type, (int) n_in, (int) n_out};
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
        // a window layer's ring holds its window and a block; a full layer every position
        L.cap = L.swa ? (int64_t) ds_window_ + 64 : (int64_t) opt_.max_context + 64;
        L.kq = (uint8_t*) dmalloc((size_t) L.cap * (kv / 2), "the drafter's caches");
        L.ks = (uint16_t*) dmalloc((size_t) L.cap * (kv / 32) * sizeof(uint16_t), "the drafter's caches");
        L.vq = (uint8_t*) dmalloc((size_t) L.cap * (kv / 2), "the drafter's caches");
        L.vs = (uint16_t*) dmalloc((size_t) L.cap * (kv / 32) * sizeof(uint16_t), "the drafter's caches");
        if (L.swa) {   // a conversation taken up again from an earlier place finds later positions in the ring
            L.tags = (long long*) dmalloc((size_t) L.cap * sizeof(long long), "the drafter's caches");
            ck(cudaMemset(L.tags, 0xff, (size_t) L.cap * sizeof(long long)), "the drafter's caches");
        }
    }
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
    // The mix ring is activation context, and it is not in the saved state: a sequence that does not go on from
    // where the last commit ended (a restore at an earlier place, another conversation, a reset) must not mix the
    // rows the ring still holds of the one before it.  Cleared here, then seeded by this commit's rows.
    if (!ds_ring_seeded_ || pos_ != ds_ring_at_) {
        ck(cudaMemsetAsync(ds_ring_, 0, (size_t) kDsRing * E * sizeof(float), cs(st_)), "the drafter");
        ds_ring_seeded_ = true;
    }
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
    ds_ring_at_ = pos_ + n;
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
                  L.swa ? ds_window_ : 0, n_head_, n_kv_, head_dim_, scale, ds_att_, st_);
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
    const int nb = (int) std::min<int64_t>({(int64_t) ds_block_, (int64_t) opt_.window, opt_.max_context - pos_});
    if (nb < 2 || pos_ < 1) throw std::logic_error("draft: the drafter has no block to guess");
    if (i == 0) {
        ds_block(token, nb);
        ds_nb_ = nb - 1;
    }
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

// Two projections of one format and one shape, each with its own Q8_1 column, in one launch: the slot kernel
// gives what two native_mmvq() calls give.  Decode only: a prompt row takes the MMQ path in lin(), and any pair
// the slot kernel does not take (a different format or shape, a product scale) returns false with nothing run.
bool Inkling2::lin2(const Dev& a, const Dev& b, const void* xq_a, const void* xq_b, float* ya, float* yb, int n) {
    if (n != 1 || !xq_a || !xq_b || !a.p || !b.p) return false;
    if (a.type != b.type || a.n_in != b.n_in || a.n_out != b.n_out) return false;
    if (a.type == kTypeF32 || a.type == kTypeBF16 || a.scale != 1.0f || b.scale != 1.0f) return false;
    kernels::MmvqSlots slots;
    slots.w[0] = a.p;
    slots.x[0] = xq_a;
    slots.y[0] = ya;
    slots.w[1] = b.p;
    slots.x[1] = xq_b;
    slots.y[1] = yb;
    return kernels::native_mmvq_slots((int) a.type, slots, 2, a.n_in, a.n_out, st_);
}

// A side of a slot's cache, in the run's format: a full slot's rows at the positions, a window slot's at their
// places in the ring.  --kv-rotate fuses into every store, one pass a head, so k_ and v_ are read once.
void Inkling2::store_kv(const float* x, const Slot& s, bool value, const long long* at, int n) {
    const int width = n_kv_ * head_dim_;
    const bool swa = blocks_[(size_t) s.il].swa;
    const int rot = opt_.kv_rotate ? head_dim_ : 0;
    if (kv_fmt() == InkKvFmt::kFp16) {
        uint16_t* cache = (uint16_t*) (value ? s.v_quants : s.k_quants);
        if (at) return store_f16_at(x, cache, width, at, n, swa ? ring_ : 0, st_, rot);
        if (!swa) return store_f16(x, cache, width, pos_, n, st_, rot);
        const int first = (int) (pos_ % ring_), head = std::min(n, ring_ - first);
        store_f16(x, cache, width, first, head, st_, rot);
        if (head < n) store_f16(x + (size_t) head * width, cache, width, 0, n - head, st_, rot);
        return;
    }
    uint8_t* quants = value ? s.v_quants : s.k_quants;
    uint16_t* scales = value ? s.v_scales : s.k_scales;
    if (kv_fmt() == InkKvFmt::kQ8_0) {
        int8_t* codes = (int8_t*) quants;
        if (at) return store_q8_at(x, codes, scales, width, at, n, swa ? ring_ : 0, st_, rot);
        if (!swa) return store_q8(x, codes, scales, width, pos_, n, st_, rot);
        const int first = (int) (pos_ % ring_), head = std::min(n, ring_ - first);
        store_q8(x, codes, scales, width, first, head, st_, rot);
        if (head < n) store_q8(x + (size_t) head * width, codes, scales, width, 0, n - head, st_, rot);
        return;
    }
    if (at) return store_q4_at(x, quants, scales, width, at, n, swa ? ring_ : 0, st_, rot);
    if (!swa) return store_q4(x, quants, scales, width, pos_, n, st_, rot);
    const int first = (int) (pos_ % ring_), head = std::min(n, ring_ - first);
    store_q4(x, quants, scales, width, first, head, st_, rot);
    if (head < n) store_q4(x + (size_t) head * width, quants, scales, width, 0, n - head, st_, rot);
}

// A layer from its input to its router's copy: the attention, the block's residual, and the experts' input.
void Inkling2::layer_head(Layer& L, int il, int n) {
    if (il == lo_) pass_ = 0;   // a call starts at its first layer
    if (il == lo_ && pos_ == 0 && kv_tier_.on()) kv_tier_.reset(0);   // a fresh sequence: every block Missing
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
        // the layer's messages, from the bank the pass before it left
        InkStates bank;
        if (n_bank > 0) bank.p[bank.n++] = bank_;
        bank.p[bank.n++] = bank_out_;
        // the layer's four messages, four queries in one launch: each query is one matrix row of msg_query,
        // and a query's mix depends on nothing but the bank and its own row
        ink_mix(bank, fp(B.msg_query), kCtrl, msg_, e, n, st_);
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
        // one launch for the three rows: the same sums and block size as the three rms_norm() calls
        ink_norm3(in[0], w[0], in[1], w[1], in[2], w[2], xin_[0], xin_[1], xin_[2], e, n, rms_eps_, st_);
        for (int j = 0; j < 3; ++j) x[j] = xin_[j];
    }
    dbg("attn_in", il, xin_[0], e);

    // The projections below quantize the input they read; a distinct input is quantized once here and its blocks are
    // handed to every one of them.  A prompt batch (n >= kStageRows) has mmq_ make its own, so it gets none of this.
    const size_t aq_row = kernels::native_q8_1_bytes(n_embd_);
    void* xq[3] = {nullptr, nullptr, nullptr};
    if (n < kStageRows) {
        const int slots = x[0] == x[1] && x[0] == x[2] ? 1 : 3;
        for (int j = 0; j < slots; ++j)
            kernels::native_quantize_q8_1(x[j], (uint8_t*) aq_ + (size_t) j * rows_ * aq_row, n_embd_ * n, 1, st_);
        for (int j = 0; j < 3; ++j) xq[j] = (uint8_t*) aq_ + (size_t) (j < slots ? j : 0) * rows_ * aq_row;
    }

    // Decode: two projections of one format and shape run in one launch (lin2).  A prompt row and any pair
    // the slot kernel does not take run one by one, as before.
    if (!lin2(B.wq, B.gate, xq[0], xq[0], q_, gate_, n)) {
        lin(B.wq, x[0], q_, n, xq[0]);
        lin(B.gate, x[0], gate_, n, xq[0]);
    }
    if (!lin2(B.wk, B.wv, xq[1], xq[2], kraw_, vraw_, n)) {
        lin(B.wk, x[1], kraw_, n, xq[1]);
        lin(B.wv, x[2], vraw_, n, xq[2]);
    }
    lin(B.rel, x[0], rr_, n, xq[0]);
    lin(B.sink, x[0], sink_, n, xq[0]);
    const float *kd = nullptr, *vd = nullptr;
    if (!B.swa) {
        if (!lin2(B.k_dyn, B.v_dyn, xq[1], xq[2], kdyn_, vdyn_, n)) {
            lin(B.k_dyn, x[1], kdyn_, n, xq[1]);
            lin(B.v_dyn, x[2], vdyn_, n, xq[2]);
        }
        kd = kdyn_;
        vd = vdyn_;
    }
    const float alpha = B.swa ? 0.f : log_alpha_;
    // A recorded launch reads each token's position from the card (Engine::at_) instead of the host's pos_.
    const long long* at = recording_ ? at_ : nullptr;
    // K and V through their convolutions, then Q, K, V and the relative positions' clip or RMS, in one launch.
    // Decode runs both convolutions in one launch (ink_conv2); other row counts keep the two calls.
    if (n == 1) {
        ink_conv2(kraw_, past_k(S), fp(B.k_conv), kd, k_, vraw_, past_v(S), fp(B.v_conv), vd, v_, kv, n_kv_, taps_, n,
                  st_, snap_of(past_k(S)), snap_of(past_v(S)), rec_n_, snap_bits_);
    } else {
        ink_conv(kraw_, past_k(S), fp(B.k_conv), kd, k_, kv, n_kv_, taps_, n, st_, snap_of(past_k(S)), rec_n_,
                 snap_bits_);
        ink_conv(vraw_, past_v(S), fp(B.v_conv), vd, v_, kv, n_kv_, taps_, n, st_, snap_of(past_v(S)), rec_n_,
                 snap_bits_);
    }
    InkPost post;
    post.q = q_;
    post.q_scale = fp(B.q_clip);
    post.k = k_;
    post.v = v_;
    post.r = rr_;
    post.r_scale = fp(B.rel_clip);
    post.rows = n;
    post.n_head = n_head_;
    post.n_kv = n_kv_;
    post.dim = head_dim_;
    post.n_rel = n_rel_;
    post.pos = pos_;
    post.qk_thr = qk_clip_;
    post.rel_thr = rel_clip_;
    post.alpha = alpha;
    post.floor = log_floor_;
    post.rms_eps = rms_eps_;
    post.at = at;
    post.rotate = opt_.kv_rotate;
    ink_post(post, st_);
    // --kv-rotate: K and V enter the cache in the orthonormal Hadamard basis.  Inkling 2 has no rotary
    // embedding, so the transform belongs after their every transform (the convolutions, the clips and
    // the value RMS), and the stores below do it themselves, one fused pass a head: no transform
    // launch and no second read of k_ or v_.  Q is rotated inside InkPost's pass.  The convolutions'
    // past state, the relative values, the sinks and the relative bias stay unrotated.
    // the caches in the run's format: a row the position, or its place in a window layer's ring.  q4_0 stores
    // both sides in one launch; --kv-rotate and the other formats keep their own store.
    // The host tier (full slots only): each block the rows span is placed in the slab ring, the store
    // writes at the slab row, and the rows are appended to the authoritative host arena after. A
    // recorded launch (at) reads the slab flat and is refused by name past the flat reach.
    const int tl = B.swa ? -1 : kv_layer_of((int) (&S - slots_.data()));
    if (tl >= 0 && kv_tier_.on()) {
        if (at && pos_ + n > kv_flat_rows())
            throw std::runtime_error("the inkling2 KV tier: a recorded launch past the slab's flat reach (" +
                                     std::to_string(kv_flat_rows()) + " rows) cannot be served from the host tier");
        if (!at) {
            ++kv_epoch_;
            int64_t seg = pos_;
            int left = n;
            int done = 0;
            Slot slab_slot = S;   // the store kernels take the slot's pointers; aim them at the slab rows
            while (left > 0) {
                const int block = (int) (seg / kv_host::kBlockRows);
                const int row = (int) (seg % kv_host::kBlockRows);
                const int take = std::min(left, kv_host::kBlockRows - row);
                const int slot = kv_tier_.place_ring(tl, block, kv_epoch_);
                if (slot < 0)
                    throw std::runtime_error("the inkling2 KV tier: block " + std::to_string(block) +
                                             " overflowed the slab ring (slots a slot " + std::to_string(kv_slots_) + ")");
                const int64_t slab_pos = (int64_t) slot * kv_host::kBlockRows + row;
                const size_t srow_b = scales_row();
                slab_slot.k_quants = kv_slab_[tl][0] + (size_t) slab_pos * quants_row();
                slab_slot.k_scales = kv_planes_ > 2 ? (uint16_t*) (kv_slab_[tl][1] + (size_t) slab_pos * srow_b) : nullptr;
                slab_slot.v_quants = kv_slab_[tl][kv_planes_ > 2 ? 2 : 1] + (size_t) slab_pos * quants_row();
                slab_slot.v_scales = kv_planes_ > 2 ? (uint16_t*) (kv_slab_[tl][3] + (size_t) slab_pos * srow_b) : nullptr;
                const float* kk = k_ + (size_t) done * kv;
                const float* vv = v_ + (size_t) done * kv;
                if (kv_fmt() == InkKvFmt::kQ4_0 && !opt_.kv_rotate) {
                    ink_store_kv_q4(kk, vv, slab_slot.k_quants, slab_slot.k_scales, slab_slot.v_quants,
                                    slab_slot.v_scales, kv, slab_pos, take, 0, nullptr, st_);
                } else {
                    // store_kv() addresses rows by pos_ into the slot's base, so aim the base at the
                    // slab (not offset) and park pos_ at the segment's slab row for the two calls.
                    slab_slot.k_quants = kv_slab_[tl][0];
                    slab_slot.k_scales = kv_planes_ > 2 ? (uint16_t*) kv_slab_[tl][1] : nullptr;
                    slab_slot.v_quants = kv_slab_[tl][kv_planes_ > 2 ? 2 : 1];
                    slab_slot.v_scales = kv_planes_ > 2 ? (uint16_t*) kv_slab_[tl][3] : nullptr;
                    const int64_t save_pos = pos_;
                    pos_ = slab_pos;
                    store_kv(kk, slab_slot, false, nullptr, take);
                    store_kv(vv, slab_slot, true, nullptr, take);
                    pos_ = save_pos;
                }
                seg += take;
                done += take;
                left -= take;
            }
            const uint8_t* pd[4] = {kv_slab_[tl][0], kv_slab_[tl][1],
                                    kv_planes_ > 2 ? kv_slab_[tl][2] : kv_slab_[tl][1],
                                    kv_planes_ > 2 ? kv_slab_[tl][3] : kv_slab_[tl][1]};
            kv_append_rows(tl, pos_, n, pd);
        }
    }
    if (tl < 0 || !kv_tier_.on()) {
        if (kv_fmt() == InkKvFmt::kQ4_0 && !opt_.kv_rotate) {
            ink_store_kv_q4(k_, v_, S.k_quants, S.k_scales, S.v_quants, S.v_scales, kv, pos_, n, B.swa ? ring_ : 0, at,
                            st_);
        } else {
            store_kv(k_, S, false, at, n);
            store_kv(v_, S, true, at, n);
        }
    } else if (at) {
        // Recorded: the slab flat, exactly the resident store (the host arena is stale past a capture;
        // an unrecorded store re-appends on its next pass) - qwen35's law, named here.
        if (kv_fmt() == InkKvFmt::kQ4_0 && !opt_.kv_rotate) {
            ink_store_kv_q4(k_, v_, S.k_quants, S.k_scales, S.v_quants, S.v_scales, kv, pos_, n, 0, at, st_);
        } else {
            store_kv(k_, S, false, at, n);
            store_kv(v_, S, true, at, n);
        }
    }

    InkAttn a;
    a.q = q_;
    a.r = rr_;
    a.sink = sink_;
    a.fmt = kv_fmt();
    a.keys = Kvq4{S.k_quants, S.k_scales};
    a.vals = Kvq4{S.v_quants, S.v_scales};
    a.rel_bias = fp(B.rel_bias);
    a.gate = gate_;
    a.rotate = opt_.kv_rotate;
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
    // The host tier past the slab's flat reach: stream chunk after chunk through the ring halves
    // (ping-pong - chunk c+1 gathers on the copy stream while chunk c's splits fold on st_), folding
    // each chunk's splits into the token's out. One token a fold (the v1 law, named): a prompt past
    // the flat reach waves its tokens through one at a time, gather-bound as it is. Within the flat
    // reach the slab IS the cache and today's dispatch below reads it exactly as before.
    const bool tier_fold = tl >= 0 && kv_tier_.on() && !at && pos_ + n > kv_flat_rows();
    if (tier_fold) {
        if (head_dim_ != 128)
            throw std::runtime_error("the inkling2 KV tier: the chunk fold needs 128-value heads");
        const int quota = kv_slots_;
        const int half = std::max(1, quota / 2);
        const size_t bpb[4] = {(size_t) kv_tier_.arena(tl, 0).bytes_per_block(),
                               kv_planes_ > 2 ? (size_t) kv_tier_.arena(tl, 1).bytes_per_block() : 0,
                               kv_planes_ > 2 ? (size_t) kv_tier_.arena(tl, 2).bytes_per_block() : 0,
                               kv_planes_ > 2 ? (size_t) kv_tier_.arena(tl, 3).bytes_per_block() : 0};
        const size_t stride = (size_t) n_head_ * 8 * (128 + 2);
        ++kv_epoch_;
        cudaStream_t cp = cs(kv_copy_st_);
        auto gather_chunk = [&](int64_t b0, int nb, int h, std::vector<int32_t>& gblk, std::vector<int32_t>& gsl) {
            gblk.clear();
            gsl.clear();
            for (int b = 0; b < nb; ++b) {
                const int block = (int) b0 + b;
                const int slot = kv_tier_.ring_claim(tl, block, kv_epoch_);
                if (slot < 0)
                    throw std::runtime_error("the inkling2 KV tier: block " + std::to_string(block) +
                                             " overflowed the slab ring (slots a slot " + std::to_string(quota) + ")");
                if (!kv_tier_.ring_resident(tl, block)) {
                    gblk.push_back(block);
                    gsl.push_back(slot);
                }
            }
            if (!gblk.empty()) {
                kv_host::GatherPlan plan;
                plan.n_blocks = (int) gblk.size();
                plan.blocks_h = gblk.data();
                plan.slots_h = gsl.data();
                plan.n_planes = kv_planes_;
                for (int p = 0; p < kv_planes_; ++p) {
                    plan.host_planes[p] = kv_tier_.arena(tl, p).aligned_base();
                    plan.slab_planes[p] = kv_slab_[tl][p];
                    plan.plane_block[p] = bpb[p];
                }
                if (!kv_host::gather_plan_ok(plan) || !kv_host::kv_gather_claims(plan, cp))
                    throw std::runtime_error("the inkling2 KV tier: gather refused for slot " + std::to_string(tl));
                for (int32_t blk : gblk) kv_tier_.mark_resident(tl, blk);
            }
        };
        for (int t = 0; t < n; ++t) {
            const int64_t pt = pos_ + t;
            const int64_t end = pt + 1;
            const int64_t blocks = (end + kv_host::kBlockRows - 1) / kv_host::kBlockRows;
            const int nchunks = (int) ((blocks + half - 1) / half);
            const size_t need = stride * (size_t) nchunks;
            if (need > fold_n_)
                throw std::runtime_error("the inkling2 KV tier: " + std::to_string(nchunks) +
                                         " chunks do not fit the fold partials (" + std::to_string(fold_n_) +
                                         " floats); grow HYPER_INKLING2_KV_SLAB_ROWS");
            std::vector<int32_t> gblk[2], gsl[2];
            // Prime chunk 0's gather on the copy stream; st_ waits it before the first splits.
            {
                const int nb0 = (int) std::min<int64_t>(half, blocks);
                gather_chunk(0, nb0, 0, gblk[0], gsl[0]);
                ck(cudaEventRecord((cudaEvent_t) kv_ev_[0], cp), "kv tier gather event");
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) kv_ev_[0], 0), "kv tier gather wait");
            }
            for (int c = 0; c < nchunks; ++c) {
                const int h = c % 2;
                const int64_t b0 = (int64_t) c * half;
                const int nb = (int) std::min<int64_t>(half, blocks - b0);
                const int64_t r0 = b0 * kv_host::kBlockRows;
                const size_t half_off = (size_t) h * (size_t) half * (size_t) kv_host::kBlockRows;
                InkAttn ac = a;
                ac.q = q_ + (size_t) t * n_head_ * head_dim_;
                ac.r = rr_ + (size_t) t * n_head_ * n_rel_;
                ac.sink = sink_ + (size_t) t * n_head_;
                ac.gate = gate_ ? gate_ + (size_t) t * n_head_ * head_dim_ : nullptr;
                ac.out = att_ + (size_t) t * n_head_ * head_dim_;
                ac.score = fold_ + (size_t) c * stride;
                ac.score_n = stride;
                ac.pos = pt;
                ac.rows = 1;
                ac.keys = Kvq4{kv_slab_[tl][0] + half_off * quants_row(),
                               kv_planes_ > 2 ? (uint16_t*) (kv_slab_[tl][1] + half_off * scales_row()) : nullptr};
                ac.vals = Kvq4{kv_slab_[tl][kv_planes_ > 2 ? 2 : 1] + half_off * quants_row(),
                               kv_planes_ > 2 ? (uint16_t*) (kv_slab_[tl][3] + half_off * scales_row()) : nullptr};
                ac.key_lo = r0;
                ac.key_hi = r0 + (int64_t) nb * kv_host::kBlockRows;
                ac.row_base = r0;
                ac.q4_check = false;
                ink_attend_chunk_splits(ac, st_);
                if (c + 1 < nchunks) {
                    // st_ is done with this half: its fold event frees it for chunk c+2's gather.
                    ck(cudaEventRecord((cudaEvent_t) kv_ev_[h], cs(st_)), "kv tier fold event");
                    ck(cudaStreamWaitEvent(cp, (cudaEvent_t) kv_ev_[h], 0), "kv tier fold wait");
                    const int64_t nb2 = std::min<int64_t>(half, blocks - (int64_t) (c + 1) * half);
                    gather_chunk((int64_t) (c + 1) * half, (int) nb2, (c + 1) % 2, gblk[(c + 1) % 2], gsl[(c + 1) % 2]);
                    ck(cudaEventRecord((cudaEvent_t) kv_ev_[(c + 1) % 2], cp), "kv tier gather event");
                    ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) kv_ev_[(c + 1) % 2], 0), "kv tier gather wait");
                }
            }
            InkAttn am = a;
            am.q = q_ + (size_t) t * n_head_ * head_dim_;
            am.r = rr_ + (size_t) t * n_head_ * n_rel_;
            am.sink = sink_ + (size_t) t * n_head_;
            am.gate = gate_ ? gate_ + (size_t) t * n_head_ * head_dim_ : nullptr;
            am.out = att_ + (size_t) t * n_head_ * head_dim_;
            am.score = fold_;
            am.score_n = fold_n_;
            am.pos = pt;
            am.rows = 1;
            ink_attend_foldmerge(am, nchunks, st_);
        }
    } else if (n >= kStageRows && ink_attend_batch(a, st_)) {
        // the prompt's tokens on the tensor cores, no score written out
    } else {
        ink_attend(a, st_);
    }
    if (opt_.kv_rotate) {
        // The attention's result comes back to the plain basis inside the gate's own pass: every kernel
        // that writes att_ under rotation leaves the gate out (InkAttn::rotate), because the gate belongs
        // to the unrotated values, not to a rotated sum.  This covers the batch (flash), the plain decode
        // (score, softmax, value, join) and the split decode (split, merge) alike.  One pass, one launch.
        mul_sigmoid(att_, gate_, head_dim_, n * n_head_, head_dim_, false, st_, true);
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

// What the window slots have of the sequence: the rows the next token attends, keys then values, each a row of
// the run's format.
size_t Inkling2::extra_bytes() const {
    size_t n = 0;
    for (const Slot& s : slots_) n += blocks_[(size_t) s.il].swa ? 1 : 0;
    return n * 2 * (size_t) keep_ * kv_row();
}

// A layer's slots: each one's convolution inputs at their place in the state, and a window slot's rows behind the
// state, after the window slots before it.
//
// Inside read() a mark is written one application at a time, and only the application under way has run every
// token before `pos`: a later pass of a looped layer has already run to the read's end, and writing it here would
// put the read's end into a checkpoint at an earlier place (its rows, and its convolution state).  save_state()
// comes after every application, so it writes all of a layer's slots.
void Inkling2::save_slots(int il, int64_t pos, uint8_t* dst) {
    const size_t qrow = quants_row(), srow = scales_row(), whole = 2 * (size_t) keep_ * kv_row();
    const int current = shared_ahead_ ? slot_of(il, pass_of(il)) : -1;
    size_t rings = 0;
    for (size_t k = 0; k < slots_.size(); ++k) {
        const Slot& s = slots_[k];
        const bool swa = blocks_[(size_t) s.il].swa;
        if (s.il == il && s.past && ink_saves_slot((int) k, current)) {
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
                if (srow) save_ring((const uint8_t*) s.k_scales, srow);
                save_ring(s.v_quants, qrow);
                if (srow) save_ring((const uint8_t*) s.v_scales, srow);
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
        if (srow) load_ring((uint8_t*) s.k_scales, srow);
        load_ring(s.v_quants, qrow);
        if (srow) load_ring((uint8_t*) s.v_scales, srow);
    }
}

// The full slots' rows of the whole context, keys then values a slot, each a row of the run's format.
size_t Inkling2::card_row_bytes() const {
    size_t n = 0;
    for (const Slot& s : slots_) n += blocks_[(size_t) s.il].swa ? 0 : 1;
    return n * 2 * kv_row();
}

void Inkling2::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    if (kv_tier_.on() && n > 0) {
        // The host arena is authoritative: rows come from it, block by block (the slab ring's layout
        // never shows). The conversation store's wire format is unchanged.
        ck(cudaStreamSynchronize(cs(st_)), "save rows");
        const size_t qrow = quants_row(), srow = scales_row();
        const bool fp16 = kv_fmt() == InkKvFmt::kFp16;
        for (size_t si = 0; si < slots_.size(); ++si) {
            const int tl = kv_layer_of((int) si);
            if (tl < 0) continue;
            for (int p = 0; p < kv_planes_; ++p) {
                const size_t rbytes = fp16 ? qrow : (p % 2 ? srow : qrow);
                if (p == 1 && kv_planes_ > 2 && srow == 0) continue;
                int64_t at = first;
                int64_t left = n;
                while (left > 0) {
                    const int block = (int) (at / kv_host::kBlockRows);
                    const int row = (int) (at % kv_host::kBlockRows);
                    const int64_t take = std::min<int64_t>(left, kv_host::kBlockRows - row);
                    const uint8_t* src = kv_tier_.arena(tl, p).block_ptr(block);
                    if (!src) throw std::logic_error("save_rows: the host tier's arena is short");
                    std::memcpy(dst + (size_t) (at - first) * rbytes, src + (size_t) row * rbytes,
                                (size_t) take * rbytes);
                    at += take;
                    left -= take;
                }
                dst += (size_t) n * rbytes;
            }
        }
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const size_t qrow = quants_row(), srow = scales_row();
    const size_t at_q = (size_t) first * qrow, at_s = (size_t) first * srow;
    const size_t n_q = (size_t) n * qrow, n_s = (size_t) n * srow;
    for (const Slot& s : slots_) {
        if (blocks_[(size_t) s.il].swa || !s.k_quants || n == 0) continue;
        ck(cudaMemcpy(dst, s.k_quants + at_q, n_q, cudaMemcpyDeviceToHost), "save rows");
        dst += n_q;
        if (srow) {
            ck(cudaMemcpy(dst, (const uint8_t*) s.k_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
        }
        ck(cudaMemcpy(dst, s.v_quants + at_q, n_q, cudaMemcpyDeviceToHost), "save rows");
        dst += n_q;
        if (srow) {
            ck(cudaMemcpy(dst, (const uint8_t*) s.v_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
        }
    }
}

void Inkling2::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    if (kv_tier_.on() && n > 0) {
        // Into the host arena, block by block; the blocks read as Ram and gather on demand.
        const size_t qrow = quants_row(), srow = scales_row();
        const bool fp16 = kv_fmt() == InkKvFmt::kFp16;
        const size_t sk_q = (size_t) (first - from) * qrow, sk_s = (size_t) (first - from) * srow;
        const size_t all_q = (size_t) count * qrow, all_s = (size_t) count * srow;
        for (size_t si = 0; si < slots_.size(); ++si) {
            const int tl = kv_layer_of((int) si);
            if (tl < 0) continue;
            for (int p = 0; p < kv_planes_; ++p) {
                const size_t rbytes = fp16 ? qrow : (p % 2 ? srow : qrow);
                const size_t skip = p % 2 ? sk_s : sk_q;
                const size_t all = (p % 2 && kv_planes_ > 2) ? all_s : all_q;
                const uint8_t* s0 = src + skip;
                int64_t at = first;
                int64_t left = n;
                while (left > 0) {
                    const int block = (int) (at / kv_host::kBlockRows);
                    const int row = (int) (at % kv_host::kBlockRows);
                    const int64_t take = std::min<int64_t>(left, kv_host::kBlockRows - row);
                    uint8_t* dst = kv_tier_.arena(tl, p).block_ptr(block);
                    if (!dst) throw std::logic_error("load_rows: the host tier's arena is short");
                    std::memcpy(dst + (size_t) row * rbytes, s0 + (size_t) (at - first) * rbytes,
                                (size_t) take * rbytes);
                    at += take;
                    left -= take;
                }
                src += all;
            }
        }
        for (int tl = 0; tl < kv_tier_.layers(); ++tl)
            for (int64_t at = first; at < first + n; at += kv_host::kBlockRows)
                kv_tier_.page_table(tl).set_residence((int) (at / kv_host::kBlockRows), kv_host::Res::Ram);
        return;
    }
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
        if (srow) {
            ck(cudaMemcpy((uint8_t*) s.k_scales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
        }
        ck(cudaMemcpy(s.v_quants + at_q, src + sk_q, n_q, cudaMemcpyHostToDevice), "load rows");
        src += all_q;
        if (srow) {
            ck(cudaMemcpy((uint8_t*) s.v_scales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
        }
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

}  // namespace hyper
