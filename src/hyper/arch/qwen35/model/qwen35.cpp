// src/hyper/arch/qwen35/model/qwen35.cpp - the layers of Qwen3.5 and Qwen3.6 with routed experts.  The reference for the math is
// llama.cpp's qwen35moe graph.
#include "qwen35.hpp"

#include "q35_scratch_arena.hpp"
#include "metadata_gates.hpp"

#include "attention/fattn.hpp"
#include "cache/kv_host/gather.hpp"
#include "platform/page_lock.hpp"

#include "runtime/runtime.hpp"
#include "kernels/fwht.hpp"
#include "kernels/kernels.hpp"
#include "kernels/native_mmvq.hpp"
#ifdef HYPER_GDN_MMA
#include "kernels/gdn_mma.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace hyper {
namespace {

constexpr int kConv = 4;   // what conv4_silu is written for; checked at load
constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum
constexpr size_t kScoreFloats = size_t(16) << 20;  // the attention's scores of the tokens it takes at a time
// A q8 prompt batch's product reads a block of keys at a time; before each block its K and V rows are dequantized
// into an fp16 workspace of this many rows.  Bounded, so it does not grow with the context: the natural block is
// about 16/3 * head_dim rows, well under this, so real prompts take the same products the fp16 path takes.
constexpr size_t kQ8WorkRows = 2048;

// 3-tier KV host allocator (blueprint §6): page-locked arenas so host->VRAM gathers run at PCIe
// speed with no pageable bounce. A refused lock falls back to pageable memory - correct, just
// slower - and alloc_caches() reports the pageable span by name.
void* qwen36_host_alloc(size_t bytes) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess) return nullptr;
    return p;
}
void qwen36_host_release(void* p) { if (p) cudaFreeHost(p); }

}  // namespace

void Qwen35::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_gdn_ = n_attn_ = 0;
}

void Qwen35::check_draft_block() {
    if (blocks_[(size_t) n_layer_].gdn)
        throw std::runtime_error("the block that guesses ahead is not one this engine runs; --no-draft loads "
                                 "the model without it");
}

void Qwen35::load_geometry() {
    gdn_mma_.capture_request();
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    if (opt_.kv_rotate && head_dim_ != 64 && head_dim_ != 128 && head_dim_ != 256)
        throw std::runtime_error("--kv-rotate needs an attention key length of 64, 128 or 256 values (fwht_rows); "
                                 "this model has " + std::to_string(head_dim_));
    if (opt_.kv_format == KvFmt::kQ8_0 && (n_kv_ * head_dim_) % 32 != 0)
        throw std::runtime_error("--kv q8_0 needs n_kv*head_dim to be a multiple of 32 (ggml QK8_0); this model "
                                 "has " + std::to_string(n_kv_ * head_dim_));
    // q4_0 quantizes in 32-value blocks too, and a block's scale has to line up with a group's first value:
    // both n_kv*head_dim and head_dim are multiples of 32 (ggml QK4_0).
    if (opt_.kv_format == KvFmt::kQ4_0 && ((n_kv_ * head_dim_) % 32 != 0 || head_dim_ % 32 != 0))
        throw std::runtime_error("--kv q4_0 needs n_kv*head_dim AND head_dim to be multiples of 32 (ggml QK4_0); "
                                 "this model has " + std::to_string(n_kv_ * head_dim_) + " values and head_dim " +
                                 std::to_string(head_dim_));
    const MetaValue* rot = find("rope.dimension_count");
    // Absent, the rotary would turn every value of a head; say the assumed width rather than default silently.
    {
        const RopeGate g = gate_rope(rot != nullptr, head_dim_, gg_->get("general.architecture")->s);
        if (!g.line.empty()) std::fprintf(stderr, "hyper: %s\n", g.line.c_str());
    }
    n_rot_ = rot ? (int) rot->u : head_dim_;
    s_dim_ = shape_i("ssm.state_size");
    k_heads_ = shape_i("ssm.group_count");
    v_heads_ = shape_i("ssm.time_step_rank");
    d_inner_ = shape_i("ssm.inner_size");
    conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_;

    need(n_kv_ > 0 && n_head_ % n_kv_ == 0 && n_head_ <= 256, "bad attention.head_count");
    need(head_dim_ > 0 && shape_i("attention.value_length") == head_dim_,
         "the attention's keys and values differ in length");
    need(n_rot_ > 0 && n_rot_ % 2 == 0 && n_rot_ <= head_dim_, "bad rope.dimension_count");
    need(shape_i("ssm.conv_kernel") == kConv, "ssm.conv_kernel is not 4");
    need(s_dim_ > 0 && s_dim_ % 32 == 0 && s_dim_ <= 256, "ssm.state_size is not a multiple of 32 up to 256");
    need(k_heads_ > 0 && v_heads_ % k_heads_ == 0 && d_inner_ == v_heads_ * s_dim_, "bad ssm head counts");

    // The rotary embedding has an axis for time, two for an image and a spare one, and its sections say which
    // pairs turn by which.  A token of text has its position on the first three and none on the spare one, so
    // the kernel turns every pair by the position: that is wrong for a pair the sections leave to the spare axis.
    // Clover reads no pictures and its file has no sections: every pair turns by the position, as a text token's do.
    clover_ = gg_->get("general.architecture")->s == "clover_moe";
    // ssm_a is a decay rate (-exp(A_log), llama.cpp's converter) or A_log itself (Clover).  No metadata key names
    // the convention, so the arch is only an assumption; HYPER_SSM_A_SIGN (normal / flipped) overrides it.
    ssm_a_flipped_ = clover_;
    if (const char* sign = std::getenv("HYPER_SSM_A_SIGN"); sign && *sign) {
        if (std::strcmp(sign, "flipped") == 0) ssm_a_flipped_ = true;
        else if (std::strcmp(sign, "normal") == 0) ssm_a_flipped_ = false;
        else throw std::runtime_error(std::string("HYPER_SSM_A_SIGN is 'normal' or 'flipped', not '") + sign + "'");
    }
    std::fprintf(stderr, "hyper: %s: ssm_a is read as %s (assumed from the arch '%s'; no metadata key names the "
                         "convention, HYPER_SSM_A_SIGN=normal|flipped overrides it)\n", opt_.model.c_str(),
                 ssm_a_flipped_ ? "A_log, negated and exponentiated at load" : "the decay rate, used as stored",
                 clover_ ? "clover_moe" : "qwen35moe");
    if (clover_) {
        // the token its block of guesses is filled with, and the share of the block's routing its experts are
        // chosen from
        const MetaValue* mask = gg_->get("tokenizer.ggml.mask_token_id");
        mask_ = mask && mask->is_num() && mask->u < (uint64_t) n_vocab_ ? (int) mask->u : -1;
        const MetaValue* on = find("moe_block_coreset_enabled");
        const MetaValue* share = find("moe_block_coreset_top_p");
        coreset_ = on && on->u && share && share->is_num() ? (float) share->num() : 0.f;
    } else {
        const MetaValue* sec = find("rope.dimension_sections");
        need(sec && sec->type == MetaType::ARRAY && sec->items.size() >= 3, "no rope.dimension_sections");
        int sections[4] = {}, covered = 0;
        for (size_t i = 0; i < 4 && i < sec->items.size(); ++i) covered += sections[i] = (int) sec->items[i].u;
        need(covered > 0, "empty rope.dimension_sections");
        for (int pair = 0; pair < n_rot_ / 2; ++pair) {
            const int s = pair % covered;
            need(s < 3 * sections[s % 3], "the rotary embedding leaves pairs to an axis text has no position on");
        }
        sections_ = covered;
    }
    theta_scale_ = std::pow(shape_f("rope.freq_base"), -2.f / (float) n_rot_);
    // llama.cpp reads attention.scale from the file (f_attention_scale), defaulting to
    // 1/sqrt(head_dim). Published Qwen3.5/3.6 files omit it; a finetune that sets it must be
    // honoured or every attention score is off by that factor. Absent key -> the default.
    if (const MetaValue* sc = find("attention.scale"))
        attn_scale_ = (float) sc->num();
    else
        attn_scale_ = 1.f / std::sqrt((float) head_dim_);

    // this architecture puts no limit on a SwiGLU's inputs
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
}

void Qwen35::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    L.ffn_norm = f32("post_attention_norm.weight", n_embd_);
    B.gdn = tensor(il, "attn_qkv.weight") != nullptr;
    L.fixed = true;   // the attention's launches read the position on the card when they are recorded
    if (B.gdn) {
        B.wqkv = mat("attn_qkv.weight", n_embd_, conv_dim_);
        B.wz = mat("attn_gate.weight", n_embd_, d_inner_);
        B.conv = f32("ssm_conv1d.weight", kConv, conv_dim_);
        B.dt = f32("ssm_dt.bias", v_heads_);
        // a decay rate: llama.cpp's converter stores -exp(A_log), Clover's A_log itself
        B.a = ssm_a_flipped_ ? upload(tensor(il, "ssm_a"), blk(il, "ssm_a"), v_heads_, 1, kF32,
                                      [](float a) { return -std::exp(a); })
                             : f32("ssm_a", v_heads_);
        B.alpha = mat("ssm_alpha.weight", n_embd_, v_heads_);
        B.beta = mat("ssm_beta.weight", n_embd_, v_heads_);
        B.o_norm = f32("ssm_norm.weight", s_dim_);
        B.wo = mat("ssm_out.weight", d_inner_, n_embd_);
        if (mask_ >= 0) {
            B.conv_right = f32("ssm_conv1d.weight_right", kConv - 1, conv_dim_);
            B.bd_scale = f32("ssm_bd_logit_scale.weight", v_heads_);
            B.bd_hist_b = f32("ssm_bd_history.bias", v_heads_);
            B.bd_hist_c = f32("ssm_bd_history.weight", v_heads_);
        }
        ++n_gdn_;
    } else {
        // the query projection gives every head its query and then the gate of its output
        B.wq = mat("attn_q.weight", n_embd_, (int64_t) 2 * n_head_ * head_dim_);
        B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.q_norm = f32("attn_q_norm.weight", head_dim_);
        B.k_norm = f32("attn_k_norm.weight", head_dim_);
        B.wo = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
        ++n_attn_;
    }
    load_moe(il);
    B.sh_gate_inp = f32("ffn_gate_inp_shexp.weight", n_embd_);
}

size_t Qwen35::recurrent_floats() const {
    return size_t(n_gdn_) * (size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_);
}

int Qwen35::widest() const { return std::max(d_inner_, n_head_ * head_dim_); }

// The attention layers' caches, and each recurrent layer's convolution and delta-rule state in state_.
void Qwen35::alloc_caches() {
    // q4_0 is the default and the tested format; q8_0 and fp16 are opt-in.  A value the table does not know (kAuto,
    // int8) must not fall through to the fp16 allocation below at 3.6 times the bytes: refuse it and name the
    // formats.
    if (opt_.kv_format != KvFmt::kQ4_0 && opt_.kv_format != KvFmt::kQ8_0 && opt_.kv_format != KvFmt::kFp16)
        throw std::runtime_error("Qwen3.6's KV cache is q4_0 by default; --kv q8_0 or --kv fp16 are the only other "
                                 "formats, and this run asked for neither");
    if (opt_.kv_format == KvFmt::kQ8_0 && !axes_) {
        // K and V a row, as card_row_bytes() counts them: codes plus a fp16 scale a block, twice.
        const size_t row_bytes =
            2 * ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
        std::fprintf(stderr, "hyper: q8_0 KV cache: %zu bytes a row\n", row_bytes);
    }
    if (opt_.kv_format == KvFmt::kQ4_0 && !axes_) {
        // A q4_0 row is n/2 packed nibbles plus n/32 fp16 scales, for K and V: 9/32 of the fp16 row, 9/17 of a q8_0
        // row.
        const size_t row_bytes =
            2 * ((size_t) n_kv_ * head_dim_ / 2 + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
        std::fprintf(stderr, "hyper: q4_0 KV cache: %zu bytes a row\n", row_bytes);
    }
    const size_t past_n = size_t(3) * conv_dim_, s_n = size_t(v_heads_) * s_dim_ * s_dim_;
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    float* st = state_;
    // 3-tier KV: HYPER_QWEN36_KV_TIER=1 sizes one slab pool + host arenas for the whole context
    // (blueprint §6). Arm off keeps the resident kv_alloc() path byte for byte below.
    // First pass only (kv_tier_.on() false): size, open, allocate the slab, create the rolling
    // copy stream. take_bound() replays alloc_caches() per sequence (again_ indexing), so the
    // per-layer binding below must rebind into the bound sequence's own quota range rather
    // than recreate anything.
    const bool host_kv = kv_host::kv_tier_armed() && n_attn_ > 0;
    if (host_kv && kv_tier_.on() == false) {
        int ord = 0;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            Block& B = blocks_[(size_t) il];
            if (!runs(il)) continue;
            B.attn_ord = B.gdn ? -1 : ord++;
        }
        const int quota_want = std::max(1, opt_.batch + 1) > 8 ? 8 : std::max(1, opt_.batch + 1);
        const int sequences = quota_want;
        size_t pr[4] = {};
        kv_planes_ = opt_.kv_format == KvFmt::kFp16 ? 2 : 4;
        if (opt_.kv_format == KvFmt::kQ8_0) {
            pr[0] = pr[2] = (size_t) n_kv_ * head_dim_;
            pr[1] = pr[3] = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        } else if (opt_.kv_format == KvFmt::kQ4_0) {
            pr[0] = pr[2] = (size_t) n_kv_ * head_dim_ / 2;
            pr[1] = pr[3] = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        } else {
            pr[0] = pr[1] = row;
        }
        const size_t slot_bytes = pr[0] + pr[1] + (kv_planes_ > 2 ? pr[2] + pr[3] : 0);
        // Slab: 256 MiB a sequence, clamped to the whole context's KV (never more than it holds).
        size_t slab_bytes = size_t(256) << 20;
        slab_bytes *= (size_t) sequences;
        const size_t whole = slot_bytes * (size_t) n_attn_ * (size_t) (opt_.max_context / kv_host::kBlockRows + 1);
        if (slab_bytes > whole) slab_bytes = whole;
        kv_slots_ = slot_bytes == 0 ? 0 : (int) (slab_bytes / (slot_bytes * (size_t) n_attn_));
        // The rolling attend folds in two ping-pong halves of the quota; an odd quota wraps
        // block->slot off the half grid (ci*half % quota != (ci%2)*half) and the fold would
        // read the wrong half. Force the per-sequence quota even (drop at most one slot).
        if (kv_slots_ >= 2 * sequences) kv_slots_ -= (kv_slots_ / sequences) % 2;
        const int quota = sequences > 0 ? kv_slots_ / sequences : 0;
        if (quota < 1)
            throw std::runtime_error("the qwen36 KV tier: " + std::to_string(kv_slots_) +
                                     " slab slots a layer cannot give each of " + std::to_string(sequences) +
                                     " sequences even one ring slot; raise the slab or lower --batch");
        kv_host::set_arena_alloc({&qwen36_host_alloc, &qwen36_host_release});
        kv_host::Config c;
        c.max_blocks = (opt_.max_context + kv_host::kBlockRows - 1) / kv_host::kBlockRows;
        c.layers = n_attn_;
        for (int pp = 0; pp < 4; ++pp) c.plane_block[pp] = pp < kv_planes_ ? (size_t) kv_host::kBlockRows * pr[pp] : 0;
        c.slots_per_layer = kv_slots_;
        c.max_rows = opt_.max_context;
        c.planes = kv_planes_;
        c.max_sequences = sequences;
        std::string err;
        if (!kv_tier_.open(c, err)) throw std::runtime_error("the host KV tier: " + err);
        kv_slab_.assign((size_t) kv_planes_, {});
        for (int pp = 0; pp < kv_planes_; ++pp) {
            kv_slab_[(size_t) pp].reserve((size_t) n_attn_);
            for (int o = 0; o < n_attn_; ++o)
                kv_slab_[(size_t) pp].push_back((uint8_t*) dmalloc((size_t) kv_slots_ * c.plane_block[pp],
                                                                  "the host KV slab"));
        }
        // Rolling KV: the JIT-preload copy stream + ping-pong events (chunk k+1 gathers while
        // chunk k folds). Non-blocking so the gathers never serialize with st_'s implicit syncs.
        ck(cudaStreamCreateWithFlags((cudaStream_t*) &kv_copy_st_, cudaStreamNonBlocking), "kv tier copy stream");
        for (int h = 0; h < 2; ++h) {
            ck(cudaEventCreateWithFlags((cudaEvent_t*) &kv_ev_gather_[h], cudaEventDisableTiming), "kv tier events");
            ck(cudaEventCreateWithFlags((cudaEvent_t*) &kv_ev_fold_[h], cudaEventDisableTiming), "kv tier events");
        }
        // Chunk scratch: one range window of quota blocks (splits == blocks), plus the fold state.
        kv_scratch_splits_ = quota;
        const size_t part_f = (size_t) quota * n_kv_ * 32 * head_dim_;
        const size_t ml_f = 2u * (size_t) quota * n_kv_ * 32;
        kv_part_ = (float*) dmalloc(part_f * sizeof(float), "the host KV range scratch");
        kv_ml_ = (float*) dmalloc(ml_f * sizeof(float), "the host KV range scratch");
        kv_acc_ = (float*) dmalloc((size_t) rows_ * n_head_ * head_dim_ * sizeof(float), "the host KV fold");
        kv_max_ = (float*) dmalloc((size_t) rows_ * n_head_ * sizeof(float), "the host KV fold");
        kv_sum_ = (float*) dmalloc((size_t) rows_ * n_head_ * sizeof(float), "the host KV fold");
        size_t kv_pageable = 0;
        for (int sq = 0; sq < sequences; ++sq)
            for (int l = 0; l < n_attn_; ++l)
                for (int pp = 0; pp < kv_planes_; ++pp) {
                    const kv_host::Arena& a = kv_tier_.arena(l, pp, sq);
                    if (a.blocks() > 0 && !a.pinned()) kv_pageable += a.bytes();
                }
        if (kv_pageable != 0)
            std::fprintf(stderr,
                         "hyper: qwen36: host KV tier: %.1f MiB could not be page-locked and is pageable; "
                         "raise the locked-memory limit (Linux ulimit -l, Windows Lock pages in memory) to "
                         "keep it resident\n",
                         kv_pageable / 1048576.0);
        std::fprintf(stderr, "hyper: qwen36: host KV tier: %.1f MiB %s host, %.1f MiB VRAM slab (%d slots a "
                             "layer, %d blocks, %d sequences)\n",
                     kv_tier_.host_bytes() / 1048576.0, kv_pageable == 0 ? "pinned" : "pageable",
                     kv_tier_.vram_bytes() / 1048576.0, kv_slots_, c.max_blocks, sequences);
        opt_.kv_grow = false;  // the arena is already the whole context; cover() maps nothing
    }
    int attn_ord = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.gdn) {
            B.past = st;
            st += past_n;
            B.s = st;
            st += s_n;
        } else if (host_kv && kv_tier_.on()) {
            B.attn_ord = attn_ord++;
            // Rebind, not recreate: take_bound() replays alloc_caches() per sequence, so the slab
            // base must move to the bound sequence's own quota range (seq * quota). The stores
            // write rows relative to this base; the ring slots sit inside it.
            const int base = kv_tier_.seq_slot_base(bound_);
            const size_t bpb[4] = {(size_t) kv_tier_.arena(B.attn_ord, 0, bound_).bytes_per_block(),
                                   (size_t) kv_tier_.arena(B.attn_ord, 1, bound_).bytes_per_block(),
                                   kv_planes_ > 2 ? (size_t) kv_tier_.arena(B.attn_ord, 2, bound_).bytes_per_block() : 0,
                                   kv_planes_ > 2 ? (size_t) kv_tier_.arena(B.attn_ord, 3, bound_).bytes_per_block() : 0};
            uint8_t* slab0 = kv_slab_[0][(size_t) B.attn_ord] + (size_t) base * bpb[0];  // plane 0 base
            if (opt_.kv_format == KvFmt::kQ8_0) {
                B.k_codes = (int8_t*) slab0;
                B.k_scales = (uint16_t*) (kv_slab_[1][(size_t) B.attn_ord] + (size_t) base * bpb[1]);
                B.v_codes = (int8_t*) (kv_slab_[2][(size_t) B.attn_ord] + (size_t) base * bpb[2]);
                B.v_scales = (uint16_t*) (kv_slab_[3][(size_t) B.attn_ord] + (size_t) base * bpb[3]);
            } else if (opt_.kv_format == KvFmt::kQ4_0) {
                B.k_quants = slab0;
                B.k_qscales = (uint16_t*) (kv_slab_[1][(size_t) B.attn_ord] + (size_t) base * bpb[1]);
                B.v_quants = kv_slab_[2][(size_t) B.attn_ord] + (size_t) base * bpb[2];
                B.v_qscales = (uint16_t*) (kv_slab_[3][(size_t) B.attn_ord] + (size_t) base * bpb[3]);
            } else {
                B.keys = (uint16_t*) slab0;
                B.vals = (uint16_t*) (kv_slab_[1][(size_t) B.attn_ord] + (size_t) base * bpb[1]);
            }
        } else if (opt_.kv_format == KvFmt::kQ8_0) {
            B.attn_ord = attn_ord++;
            const size_t codes_row = (size_t) n_kv_ * head_dim_;                            // int8
            const size_t scales_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);  // fp16
            B.k_codes = (int8_t*) kv_alloc(codes_row, 1);
            B.k_scales = (uint16_t*) kv_alloc(scales_row, 1);
            B.v_codes = (int8_t*) kv_alloc(codes_row, 1);
            B.v_scales = (uint16_t*) kv_alloc(scales_row, 1);
        } else if (opt_.kv_format == KvFmt::kQ4_0) {
            B.attn_ord = attn_ord++;
            const size_t quants_row = (size_t) n_kv_ * head_dim_ / 2;                        // packed nibbles
            const size_t scales_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);  // fp16, as q8_0's
            B.k_quants = (uint8_t*) kv_alloc(quants_row, 1);
            B.k_qscales = (uint16_t*) kv_alloc(scales_row, 1);
            B.v_quants = (uint8_t*) kv_alloc(quants_row, 1);
            B.v_qscales = (uint16_t*) kv_alloc(scales_row, 1);
        } else {
            B.attn_ord = attn_ord++;
            B.keys = (uint16_t*) kv_alloc(row, 1);
            B.vals = (uint16_t*) kv_alloc(row, 1);
        }
    }
    // a block of guesses attends in one launch (attn_block_pass())
    const size_t fewest = mask_ >= 0 ? std::min(opt_.window, rows_) : 1;
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), fewest, (size_t) rows_);
    // the host vector must hold every row of a read, whatever context re-fit sized the device buffer
    if (h_axes_.size() < (size_t) read_rows_ * 3) h_axes_.resize((size_t) read_rows_ * 3);
    // a re-fit can grow the rows after bind(): the device buffer grows with them, or read_axes() would write past it
    if (axes_rows_ < (size_t) read_rows_) {
        axes_ = (int32_t*) dmalloc((size_t) read_rows_ * 3 * sizeof(int32_t), "a read's rotary positions");
        axes_rows_ = (size_t) read_rows_;
    }
}

// Session boundary (Engine::reset): every sequence's page tables go Missing again. The host
// arena bytes stay (stale by law - nothing reads a Missing block), and load_card_rows rewrites
// them for a restored prefix. Without this the new conversation reads the old one's slab slots
// as VRAM-resident and answers from recycled rows.
void Qwen35::reset_tier() {
    if (!kv_tier_.on()) return;
    for (int sq = 0; sq < kv_tier_.max_sequences(); ++sq) kv_tier_.reset(sq);
}

// Per-token buffers hold rows_ tokens, row after row.
void Qwen35::assign_scratch() {
    const size_t n = (size_t) rows_, heads = n * n_head_ * head_dim_, kv = n * n_kv_ * head_dim_;
    // Recurrent and full-attention layers consume these temporary families in
    // separate phases on the same compute stream. Keep members within a family
    // disjoint, and keep score_/q8w_/persistent state outside this arena.
    constexpr bool scratch_alias = true;
    if (scratch_alias) {
        const std::array<size_t, 6> recurrent = {
            n * conv_dim_, n * conv_dim_, n * d_inner_, n * v_heads_, n * v_heads_, n * d_inner_};
        const std::array<size_t, 7> attention = {
            2 * heads, heads, kv, kv, kv, heads,
            rows_ >= kStageRows ? heads + heads / 2 + 1 + 3 * n * n_head_ : 0};
        const auto layout = hyper_scratch::plan(recurrent, attention);
        float* arena = fbuf(layout.total);
        auto at = [&](size_t offset) { return arena != nullptr ? arena + offset : nullptr; };
        proj_ = at(layout.a[0]);
        qkv_ = at(layout.a[1]);
        z_ = at(layout.a[2]);
        alpha_ = at(layout.a[3]);
        beta_ = at(layout.a[4]);
        gated_ = at(layout.a[5]);
        qg_ = at(layout.b[0]);
        q_ = at(layout.b[1]);
        kraw_ = at(layout.b[2]);
        k_ = at(layout.b[3]);
        v_ = at(layout.b[4]);
        att_ = at(layout.b[5]);
        if (rows_ >= kStageRows) awork_ = at(layout.b[6]);
    } else {
        proj_ = fbuf(n * conv_dim_);
        qkv_ = fbuf(n * conv_dim_);
        z_ = fbuf(n * d_inner_);
        alpha_ = fbuf(n * v_heads_);
        beta_ = fbuf(n * v_heads_);
        gated_ = fbuf(n * d_inner_);

        qg_ = fbuf(2 * heads);
        q_ = fbuf(heads);
        kraw_ = fbuf(kv);
        k_ = fbuf(kv);
        v_ = fbuf(kv);
        att_ = fbuf(heads);
    }
    {
        score_ = fbuf((size_t) chunk_ * n_head_ * opt_.max_context);
        if (!scratch_alias && rows_ >= kStageRows) awork_ = fbuf(heads + heads / 2 + 1 + 3 * n * n_head_);   // a prompt batch's attention
        if (rows_ >= kStageRows && (opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kQ4_0)) {
            // the K and V blocks a q8/q4 prompt batch dequantizes, side by side; work_halves_ halves each
            work_halves_ = kQ8WorkRows * (size_t) n_kv_ * head_dim_;
            q8w_ = fbuf((2 * work_halves_ + 1) / 2);
        }
    }
    if (gdn_mma_.initialize([&] {
#ifdef HYPER_GDN_MMA
            return gdn_mma_available(s_dim_, v_heads_, k_heads_);
#else
            return false;
#endif
        })) {
        std::fprintf(stderr, "hyper: HYPER_GDN_MMA: %s\n",
                     gdn_mma_.enabled() ? "prefill through chunked GDN MMA; decode and snapshots unchanged"
#ifdef HYPER_GDN_MMA
                                        : "unchanged (unsupported shape, architecture or shared memory)"
#else
                                        : "unchanged (requires a CUDA build)"
#endif
        );
    }
    // A prompt batch through llama.cpp's flash-attention kernel, in score_ (fattn.hpp), wherever it fits (Ampere or
    // later, heads of 256): on unless HYPER_FATTN=0.  At 100K of context on an RTX PRO 6000 held to 12 GB, Qwen3.6
    // read 8,210 tokens/s instead of 5,837; the answers part from the old path's at near-ties.  A card it does not fit
    // keeps the old path without a word, unless HYPER_FATTN=1 asked for it.
    const char* fa = std::getenv("HYPER_FATTN");
    if (rows_ >= kStageRows && !(fa && std::atoi(fa) == 0) && !fattn_) {   // assign_scratch() runs twice: say it once
        fattn_ = fattn_fits(head_dim_, n_head_, n_kv_, rows_, (size_t) chunk_ * n_head_ * opt_.max_context);
        if (fattn_ || (fa && std::atoi(fa) == 1))
            std::fprintf(stderr, "hyper: HYPER_FATTN: prompt attention %s\n",
                         fattn_ ? "through llama.cpp's flash-attention kernel (HYPER_FATTN=0 turns it off)"
                                : "unchanged (no kernel for it on this card, or --prompt-batch too large for the scratch)");
        // A q4_0 cache, the shipped one, takes the same kernel through fattn_q4(), which reads its rows the way the
        // decode kernel does (fdec_q4).  On by default: without it the prompt pays attend_batch()'s dequant and
        // cuBLAS, the path the flash kernel replaced for q8_0.  HYPER_FATTN_Q4=0 keeps that path for an A/B and
        // for a rollback without a rebuild.  Read here, with the rest, so a call does no lookup.
        const char* fq = fattn_ ? std::getenv("HYPER_FATTN_Q4") : nullptr;
        if (fattn_) {
            fattn_q4_ = !(fq && std::atoi(fq) == 0);
            std::fprintf(stderr, "hyper: HYPER_FATTN_Q4: a q4_0 prompt batch %s\n",
                         fattn_q4_ ? "through the flash-attention kernel (HYPER_FATTN_Q4=0 keeps attend_batch())"
                                   : "through attend_batch() (HYPER_FATTN_Q4=0)");
        }
    }
    // A few tokens' attention through fdec_q8() / fdec_f16(), in score_ (fattn.hpp), wherever it fits: on unless
    // HYPER_FDEC=0, from 4,096 positions of context, below which its kernel was the slower one (docs/DETAILS.md);
    // HYPER_FDEC=1 from the first position, as the opt-in was.  At 100K Qwen3.6 wrote 230 tokens/s instead of 106.
    const char* fd = std::getenv("HYPER_FDEC");
    if (!(fd && std::atoi(fd) == 0) && !fdec_) {
        fdec_ = fdec_fits(head_dim_, n_head_, n_kv_, (int) opt_.max_context, (size_t) chunk_ * n_head_ * opt_.max_context);
        fdec_from_ = fd && std::atoi(fd) == 1 ? 0 : 4096;
        if (fdec_ || (fd && std::atoi(fd) == 1))
            std::fprintf(stderr, "hyper: HYPER_FDEC: decode attention %s\n",
                         !fdec_ ? "unchanged (no kernel for it on this card)"
                         : fdec_from_ ? "through the tensor-core decode kernel from 4,096 tokens of context (HYPER_FDEC=0 "
                                        "turns it off)"
                                      : "through the tensor-core decode kernel");
    }
    sg_ = fbuf(n);
}

// A recurrent layer's convolution and delta-rule state lie one behind the other in state_ (alloc_caches()).
void Qwen35::save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (!B.past) return;
    const size_t n = size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_;
    ck(cudaMemcpy(dst + (size_t) (B.past - state_) * sizeof(float), B.past, n * sizeof(float),
                  cudaMemcpyDeviceToHost),
       "save state");
}

size_t Qwen35::card_row_bytes() const {
    if (opt_.kv_format == KvFmt::kQ8_0)
        return (size_t) n_attn_ * 2 *
               ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    if (opt_.kv_format == KvFmt::kQ4_0)
        return (size_t) n_attn_ * 2 *
               ((size_t) n_kv_ * head_dim_ / 2 + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    return (size_t) n_attn_ * 2 * n_kv_ * head_dim_ * sizeof(uint16_t);
}

void Qwen35::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    // 3-tier: the arena is authoritative; read the saved range from host (identical bytes).
    if (kv_tier_.on() && n > 0) {
        const int seq = bound_;
        const size_t crow = opt_.kv_format == KvFmt::kQ8_0 ? (size_t) n_kv_ * head_dim_
                            : opt_.kv_format == KvFmt::kQ4_0 ? (size_t) n_kv_ * head_dim_ / 2
                                                             : (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        for (const Block& B : blocks_) {
            if (B.attn_ord < 0) continue;
            const size_t rb[4] = {crow, kv_planes_ == 4 ? srow : crow, kv_planes_ == 4 ? crow : 0,
                                  kv_planes_ == 4 ? srow : 0};
            for (int pp = 0; pp < kv_planes_; ++pp) {
                const uint8_t* base = kv_tier_.arena(B.attn_ord, pp, seq).block_ptr(0);
                const size_t brow = rb[pp];
                int64_t left = n;
                int64_t at = first;
                while (left > 0) {
                    const int64_t blk = at / kv_host::kBlockRows;
                    const int64_t row = at % kv_host::kBlockRows;
                    const int64_t take = std::min<int64_t>(left, kv_host::kBlockRows - row);
                    std::memcpy(dst, base + (size_t) blk * kv_tier_.arena(B.attn_ord, pp, seq).bytes_per_block() +
                                         (size_t) row * brow,
                                (size_t) take * brow);
                    dst += (size_t) take * brow;
                    at += take;
                    left -= take;
                }
            }
        }
        return;
    }
    if (opt_.kv_format == KvFmt::kQ8_0) {
        // q8_0: each attention block writes k_codes, k_scales, v_codes, v_scales, in that order, so that a load
        // can walk the same runs back.  Same layout as card_row_bytes() sums to (n * card_row_bytes() / n_attn_).
        const size_t crow = (size_t) n_kv_ * head_dim_,
                     srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow;
        const size_t n_c = (size_t) n * crow, n_s = (size_t) n * srow;
        for (const Block& B : blocks_) {
            if (!B.k_codes || n == 0) continue;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_codes + at_c, n_c, cudaMemcpyDeviceToHost), "save rows");
            dst += n_c;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_codes + at_c, n_c, cudaMemcpyDeviceToHost), "save rows");
            dst += n_c;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
        }
        return;
    }
    if (opt_.kv_format == KvFmt::kQ4_0) {
        // q4_0: each attention block writes k_quants, k_qscales, v_quants, v_qscales, in that order.  A q4_0 run
        // is n/2 packed nibbles plus the same scales run as q8_0's; card_row_bytes() sums to that per row.
        const size_t qrow = (size_t) n_kv_ * head_dim_ / 2,
                     srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t at_q = (size_t) first * qrow, at_s = (size_t) first * srow;
        const size_t n_q = (size_t) n * qrow, n_s = (size_t) n * srow;
        for (const Block& B : blocks_) {
            if (!B.k_quants || n == 0) continue;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_quants + at_q, n_q, cudaMemcpyDeviceToHost), "save rows");
            dst += n_q;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_qscales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_quants + at_q, n_q, cudaMemcpyDeviceToHost), "save rows");
            dst += n_q;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_qscales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
        }
        return;
    }
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), at = (size_t) first * row, bytes = (size_t) n * row;
    for (const Block& B : blocks_) {
        if (!B.keys || bytes == 0) continue;
        for (const uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy(dst, (const uint8_t*) cache + at, bytes, cudaMemcpyDeviceToHost), "save rows");
            dst += bytes;
        }
    }
}

void Qwen35::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    // 3-tier: load into the authoritative arena (the slab re-gathers from it on demand).
    if (kv_tier_.on() && n > 0) {
        const int seq = bound_;
        const size_t crow = opt_.kv_format == KvFmt::kQ8_0 ? (size_t) n_kv_ * head_dim_
                            : opt_.kv_format == KvFmt::kQ4_0 ? (size_t) n_kv_ * head_dim_ / 2
                                                             : (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        for (const Block& B : blocks_) {
            if (B.attn_ord < 0) continue;
            for (int pp = 0; pp < kv_planes_; ++pp) {
                const size_t brow = pp == 1 || pp == 3 ? (kv_planes_ == 4 ? srow : crow) : crow;
                uint8_t* base = kv_tier_.arena(B.attn_ord, pp, seq).block_ptr(0);
                const uint8_t* sp = src + (size_t) (first - from) * brow;
                int64_t left = n;
                int64_t at = first;
                while (left > 0) {
                    const int64_t blk = at / kv_host::kBlockRows;
                    const int64_t row = at % kv_host::kBlockRows;
                    const int64_t take = std::min<int64_t>(left, kv_host::kBlockRows - row);
                    std::memcpy(base + (size_t) blk * kv_tier_.arena(B.attn_ord, pp, seq).bytes_per_block() +
                                    (size_t) row * brow,
                                sp, (size_t) take * brow);
                    sp += (size_t) take * brow;
                    at += take;
                    left -= take;
                }
                src += (size_t) count * brow;
            }
        }
        return;
    }
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (opt_.kv_format == KvFmt::kQ8_0) {
        // q8_0: mirror save_card_rows run for run, advancing by each run's own saved size (count * row) so
        // multi-layer blobs line up; the rows wanted start `first - from` rows into the run.
        const size_t crow = (size_t) n_kv_ * head_dim_,
                     srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow;
        const size_t n_c = (size_t) n * crow, n_s = (size_t) n * srow;
        const size_t sk_c = (size_t) (first - from) * crow, sk_s = (size_t) (first - from) * srow;
        const size_t all_c = (size_t) count * crow, all_s = (size_t) count * srow;
        for (const Block& B : blocks_) {
            if (!B.k_codes || n == 0) continue;
            ck(cudaMemcpy((uint8_t*) B.k_codes + at_c, src + sk_c, n_c, cudaMemcpyHostToDevice), "load rows");
            src += all_c;
            ck(cudaMemcpy((uint8_t*) B.k_scales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
            ck(cudaMemcpy((uint8_t*) B.v_codes + at_c, src + sk_c, n_c, cudaMemcpyHostToDevice), "load rows");
            src += all_c;
            ck(cudaMemcpy((uint8_t*) B.v_scales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
        }
        return;
    }
    if (opt_.kv_format == KvFmt::kQ4_0) {
        // q4_0: mirror save_card_rows run for run, advancing by each run's own saved size (count * row) so
        // multi-layer blobs line up; the rows wanted start `first - from` rows into the run.
        const size_t qrow = (size_t) n_kv_ * head_dim_ / 2,
                     srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t at_q = (size_t) first * qrow, at_s = (size_t) first * srow;
        const size_t n_q = (size_t) n * qrow, n_s = (size_t) n * srow;
        const size_t sk_q = (size_t) (first - from) * qrow, sk_s = (size_t) (first - from) * srow;
        const size_t all_q = (size_t) count * qrow, all_s = (size_t) count * srow;
        for (const Block& B : blocks_) {
            if (!B.k_quants || n == 0) continue;
            ck(cudaMemcpy((uint8_t*) B.k_quants + at_q, src + sk_q, n_q, cudaMemcpyHostToDevice), "load rows");
            src += all_q;
            ck(cudaMemcpy((uint8_t*) B.k_qscales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
            ck(cudaMemcpy((uint8_t*) B.v_quants + at_q, src + sk_q, n_q, cudaMemcpyHostToDevice), "load rows");
            src += all_q;
            ck(cudaMemcpy((uint8_t*) B.v_qscales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
        }
        return;
    }
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), at = (size_t) first * row, bytes = (size_t) n * row;
    const size_t skip = (size_t) (first - from) * row, all = (size_t) count * row;
    for (const Block& B : blocks_) {
        if (!B.keys || bytes == 0) continue;
        for (uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy((uint8_t*) cache + at, src + skip, bytes, cudaMemcpyHostToDevice), "load rows");
            src += all;
        }
    }
}

// The gated delta net.  One projection gives the queries, keys and values, which a convolution over the last
// four tokens mixes; another gives the gate of the output.
void Qwen35::gdn(Block& B, int n) {
    lin(B.wqkv, xn_, proj_, n, xq_);
    lin(B.wz, xn_, z_, n, xq_);
    lin(B.alpha, xn_, alpha_, n, xq_);
    lin(B.beta, xn_, beta_, n, xq_);
    if (rows_of_) {   // step(): each sequence's rows with its own convolution and state
        for (int i = 0, m; i < n; i += m) {
            // a token and its guess (step() with guesses) go in one call, a window of two, leaving the state after
            // the first at its snap for keep_step()
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = rows_of_[i].snap;
            const size_t c = (size_t) i * conv_dim_, h = (size_t) i * v_heads_, d = (size_t) i * d_inner_;
            conv4_silu(proj_ + c, seq_state(s, B.past), fp(B.conv), qkv_ + c, conv_dim_, m, st_,
                       snap ? snap + (B.past - state_) : nullptr, rec_n_, snap ? 1u : 0u);
            gdn_step(qkv_ + c, alpha_ + h, beta_ + h, fp(B.dt), fp(B.a), seq_state(s, B.s), z_ + d, fp(B.o_norm),
                     gated_ + d, s_dim_, v_heads_, k_heads_, m, rms_eps_, st_, snap ? snap + (B.s - state_) : nullptr,
                     rec_n_, snap ? 1u : 0u);
        }
    } else {
        conv4_silu(proj_, B.past, fp(B.conv), qkv_, conv_dim_, n, st_,
                   snap_bits_ ? snap_at_ + (B.past - state_) : nullptr, rec_n_, snap_bits_);
#ifdef HYPER_GDN_MMA
        if (!(gdn_mma_.enabled() && !recording_ && gdn_mma_step(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), B.s, z_, fp(B.o_norm), gated_,
                                          s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, snap_bits_ != 0)))
#endif
        gdn_step(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), B.s, z_, fp(B.o_norm), gated_, s_dim_, v_heads_, k_heads_, n,
                 rms_eps_, st_, snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_, snap_bits_);
    }
    lin(B.wo, gated_, ao_, n);
}

// gdn() for a block of guesses (Engine::guess_block()): the block's tokens see each other and the state is only
// read.  The scratch of the attention's scores holds the block's weights: no attention runs meanwhile.
void Qwen35::gdn_block_pass(Block& B, int n) {
    lin(B.wqkv, xn_, proj_, n, xq_);
    lin(B.wz, xn_, z_, n, xq_);
    lin(B.alpha, xn_, alpha_, n, xq_);
    conv4_block_silu(proj_, B.past, fp(B.conv), fp(B.conv_right), qkv_, conv_dim_, n, st_);
    gdn_block(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), B.s, z_, fp(B.o_norm), fp(B.bd_scale), fp(B.bd_hist_b),
              fp(B.bd_hist_c), gated_, score_, s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
    lin(B.wo, gated_, ao_, n);
}

// A row's position on the rotary embedding's three axes, as llama.cpp's mtmd counts them.  Text has the same on
// all three and counts up.  A picture's rows share the position the picture starts at on the first axis, and add
// their line to it on the second and their column on the third; the text after a picture goes on as many
// positions later as the picture has lines or columns, whichever is more.
void Qwen35::turn_of(int64_t row, int32_t* thw) const {
    int64_t skipped = 0;   // the rows before this one that took no position of their own
    for (const Image& im : images_) {
        if (row < im.at) break;
        if (row < im.at + im.n) {
            const int64_t p = im.at - skipped, j = row - im.at;
            thw[0] = (int32_t) p;
            thw[1] = (int32_t) (p + j / im.nx);
            thw[2] = (int32_t) (p + j % im.nx);
            return;
        }
        skipped += im.n - std::max(im.nx, im.n / im.nx);
    }
    thw[0] = thw[1] = thw[2] = (int32_t) (row - skipped);
}

// A read's rows, pictures among them: every row's position on the three axes, built once and uploaded once, so
// each call of each layer only points into it.  A read without a picture's row uploads nothing and leaves the
// call path exactly as it was.
void Qwen35::read_axes(int64_t pos, int n) {
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos;
    });
    if (!pictures) return;
    if (n > read_rows_) throw std::logic_error("read_axes: a read's rotary positions overflow their buffer");
    for (int t = 0; t < n; ++t) turn_of(pos + t, h_axes_.data() + (size_t) t * 3);
    // the launches that read the positions of the call before this one have to be through
    ck(cudaStreamSynchronize(cs(st_)), "rotary positions");
    // a plain copy: the source is pageable and rewritten by the next call, so no staged async copy of it
    ck(cudaMemcpy(axes_, h_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice), "rotary positions");
    // the map is also the call cache, so turns() finds the window whole; any rebuild elsewhere moves
    // axes_pos_/axes_n_ off the window, and a stale axes_ is never taken for it
    axes_pos_ = pos;
    axes_n_ = n;
    axes_set_ = images_set_;
    axes_read_pos_ = pos;
    axes_read_n_ = n;
    axes_read_set_ = images_set_;
}

// The rotary positions of n rows from row `pos`.  Rows of text alone count up from *first, and the result is
// null.  With a picture's rows among them the result is the positions of each row on the three axes, on the card.
const int32_t* Qwen35::turns(int64_t pos, int n, int64_t* first) {
    // A read primed the whole window (read_axes()): every call of every layer only points into it, with no
    // rebuild and no synchronise.  The call cache must still hold that map; a later eval() that rebuilt it
    // leaves axes_pos_ or axes_n_ off the window, and the existing path below builds the call's own.
    if (axes_read_n_ > 0 && axes_read_set_ == images_set_ && axes_pos_ == axes_read_pos_ &&
        axes_n_ == axes_read_n_ && pos >= axes_read_pos_ && pos + n <= axes_read_pos_ + axes_read_n_) {
        const int32_t* a = axes_ + (size_t) (pos - axes_read_pos_) * 3;
        *first = h_axes_[(size_t) (pos - axes_read_pos_) * 3];
        return a;
    }
    int32_t thw[3];
    turn_of(pos, thw);
    *first = thw[0];
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos;
    });
    if (!pictures) return nullptr;
    if (axes_pos_ != pos || axes_n_ != n || axes_set_ != images_set_) {
        for (int t = 0; t < n; ++t) turn_of(pos + t, h_axes_.data() + (size_t) t * 3);
        // the launches that read the positions of the call before this one have to be through
        ck(cudaStreamSynchronize(cs(st_)), "rotary positions");
        ck(cudaMemcpy(axes_, h_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
           "rotary positions");
        axes_pos_ = pos;
        axes_n_ = n;
        axes_set_ = images_set_;
    }
    return axes_;
}

// The rows n tokens from position `pos` leave in an attention layer's caches: each head group's key, normed and
// turned by the position, and its value.  xn_ and xq_ hold the layer's input.  The caller that already holds the
// rows' rotary positions hands them in; the others ask turns().
void Qwen35::attn_store(Block& B, int64_t pos, int n) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    attn_store(B, pos, n, axes, first);
}

void Qwen35::attn_store(Block& B, int64_t pos, int n, const int32_t* axes, int64_t first) {
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    lin(B.wk, xn_, kraw_, n, xq_);
    // --kv-rotate: K leaves head_norm_rope already in the orthonormal Hadamard basis (its own fused
    // pass), so the store writes it as it lies.  V is projected plain and the store's fused pass
    // rotates it on the way into the cache, once, with no pass over v_ of its own.  The stores see
    // the same floats either way, so q4_0, q8_0 and fp16 all keep their own layout.
    const int vrot = opt_.kv_rotate ? head_dim_ : 0;
    // 3-tier rolling store: split [pos, pos+n) at kBlockRows boundaries; each segment places its
    // block in the ring (place_ring: VRAM-resident immediately, no gather race) and writes at
    // slot-relative rows. The flat case is the identity of this mapping (block < quota =>
    // slot row == pos), so one code path serves both. The store kernels address
    // cache + pos*stride internally, so they take the RAW slab plane base and the absolute
    // slot row - never a pre-offset pointer.
    const bool tiered = kv_tier_.on() && B.attn_ord >= 0 && !recording_;
    // KF-3 fused K leg covers the q4_0 text case below (tiered segments and the flat store alike:
    // norm+rope+store from kraw_ in one launch, same values to the bit), so the unfused
    // head_norm_rope into k_ would be dead work: skip it exactly when the fused leg runs.
    // Recording keeps today's pair (its rope/store pointers differ by one by design).
    const bool fused_k = opt_.kv_format == KvFmt::kQ4_0 && !axes && !opt_.kv_rotate && !at;
    if (!fused_k)
        head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_, st_,
                       nullptr, axes, sections_, at ? at + 1 : nullptr, opt_.kv_rotate);
    const int seq = bound_;
    lin(B.wv, xn_, v_, n, xq_);
    if (tiered) {
        kv_blocks_.clear();
        kv_slots_h_.clear();
        int64_t seg_at = pos;
        int seg_left = n;
        int seg_done = 0;
        while (seg_left > 0) {
            const int block = (int) (seg_at / kv_host::kBlockRows);
            const int row_in = (int) (seg_at % kv_host::kBlockRows);
            const int take = seg_left < kv_host::kBlockRows - row_in ? seg_left : kv_host::kBlockRows - row_in;
            const int slot = kv_tier_.place_ring(B.attn_ord, block, (unsigned long long) kv_epoch_, seq);
            if (slot < 0)
                throw std::runtime_error("the qwen36 KV tier: store block " + std::to_string(block) +
                                         " overflowed the slab ring (slots a layer " + std::to_string(kv_slots_) +
                                         ")");
            kv_blocks_.push_back(block);
            kv_slots_h_.push_back(slot);
            const int64_t srow = (int64_t) slot * kv_host::kBlockRows + row_in;
            const float* ks = k_ + (size_t) seg_done * (size_t) n_kv_ * head_dim_;
            const float* vs = v_ + (size_t) seg_done * (size_t) n_kv_ * head_dim_;
            // KF-3 fused K leg (q4_0, tiered, text rows only): norm+rope+quantize-store in one
            // launch straight from kraw_, the same values to the bit as head_norm_rope + store_q4
            // (the kernel's own guarantee). The fp32 k_ round-trip and one launch per segment go
            // away. With picture axes the segment's tok must offset into the axes map, which the
            // fused kernel does not take - those rows keep the two-launch form above.
            if (fused_k) {
                head_norm_rope_store_q4(kraw_ + (size_t) seg_done * (size_t) n_kv_ * head_dim_,
                                        n_kv_ * head_dim_, fp(B.k_norm),
                                        kv_slab_[0][(size_t) B.attn_ord],
                                        (uint16_t*) kv_slab_[1][(size_t) B.attn_ord],
                                        head_dim_, n_kv_, n_rot_, theta_scale_, first + seg_done, take, rms_eps_,
                                        st_, nullptr, nullptr, sections_, nullptr, nullptr, srow, false);
                store_q4(vs, kv_slab_[2][(size_t) B.attn_ord],
                         (uint16_t*) kv_slab_[3][(size_t) B.attn_ord],
                         n_kv_ * head_dim_, srow, take, st_, vrot);
                seg_at += take;
                seg_left -= take;
                seg_done += take;
                continue;
            }
            if (opt_.kv_format == KvFmt::kQ8_0) {
                store_q8(ks, (int8_t*) kv_slab_[0][(size_t) B.attn_ord],
                         (uint16_t*) kv_slab_[1][(size_t) B.attn_ord],
                         n_kv_ * head_dim_, srow, take, st_);
                store_q8(vs, (int8_t*) kv_slab_[2][(size_t) B.attn_ord],
                         (uint16_t*) kv_slab_[3][(size_t) B.attn_ord],
                         n_kv_ * head_dim_, srow, take, st_, vrot);
            } else if (opt_.kv_format == KvFmt::kQ4_0) {
                store_q4(ks, kv_slab_[0][(size_t) B.attn_ord],
                         (uint16_t*) kv_slab_[1][(size_t) B.attn_ord],
                         n_kv_ * head_dim_, srow, take, st_);
                store_q4(vs, kv_slab_[2][(size_t) B.attn_ord],
                         (uint16_t*) kv_slab_[3][(size_t) B.attn_ord],
                         n_kv_ * head_dim_, srow, take, st_, vrot);
            } else {
                store_f16(ks, (uint16_t*) kv_slab_[0][(size_t) B.attn_ord],
                          n_kv_ * head_dim_, srow, take, st_);
                store_f16(vs, (uint16_t*) kv_slab_[1][(size_t) B.attn_ord],
                          n_kv_ * head_dim_, srow, take, st_, vrot);
            }
            seg_at += take;
            seg_left -= take;
            seg_done += take;
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        if (at) {
            store_q8_at(k_, B.k_codes, B.k_scales, n_kv_ * head_dim_, at, n, 0, st_);
            store_q8_at(v_, B.v_codes, B.v_scales, n_kv_ * head_dim_, at, n, 0, st_, vrot);
        } else {
            store_q8(k_, B.k_codes, B.k_scales, n_kv_ * head_dim_, pos, n, st_);
            store_q8(v_, B.v_codes, B.v_scales, n_kv_ * head_dim_, pos, n, st_, vrot);
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        if (at) {
            store_q4_at(k_, B.k_quants, B.k_qscales, n_kv_ * head_dim_, at, n, 0, st_);
            store_q4_at(v_, B.v_quants, B.v_qscales, n_kv_ * head_dim_, at, n, 0, st_, vrot);
        } else if (fused_k) {
            head_norm_rope_store_q4(kraw_, n_kv_ * head_dim_, fp(B.k_norm), B.k_quants, B.k_qscales,
                                    head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_, st_, nullptr,
                                    nullptr, sections_, nullptr, nullptr, pos, false);
            store_q4(v_, B.v_quants, B.v_qscales, n_kv_ * head_dim_, pos, n, st_, vrot);
        } else {
            store_q4(k_, B.k_quants, B.k_qscales, n_kv_ * head_dim_, pos, n, st_);
            store_q4(v_, B.v_quants, B.v_qscales, n_kv_ * head_dim_, pos, n, st_, vrot);
        }
    } else if (at) {
        store_f16_at(k_, B.keys, n_kv_ * head_dim_, at, n, 0, st_);
        store_f16_at(v_, B.vals, n_kv_ * head_dim_, at, n, 0, st_, vrot);
    } else {
        store_f16(k_, B.keys, n_kv_ * head_dim_, pos, n, st_);
        store_f16(v_, B.vals, n_kv_ * head_dim_, pos, n, st_, vrot);
    }
    // 3-tier: the host arena is authoritative (append-always-no-invalidation, blueprint §5).
    // Every row this store wrote - flat or ring - is copied into the arena now: 100% of the
    // span, from the slot rows it actually landed in. That is the whole prefix-reuse contract:
    // a later session re-gathers from host and never re-reads a block the slab has recycled.
    if (kv_tier_.on() && B.attn_ord >= 0 && !recording_) {
        const int seq2 = bound_;
        const size_t rowb = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t crow = opt_.kv_format == KvFmt::kQ8_0 ? (size_t) n_kv_ * head_dim_
                            : opt_.kv_format == KvFmt::kQ4_0 ? (size_t) n_kv_ * head_dim_ / 2
                                                             : rowb;
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t rb[4] = {crow, kv_planes_ == 4 ? srow : rowb, kv_planes_ == 4 ? crow : 0,
                              kv_planes_ == 4 ? srow : 0};
        const size_t span_bytes = (size_t) n * (rb[0] + rb[1] + (kv_planes_ == 4 ? rb[2] + rb[3] : 0));
        if (kv_stage_h_.size() < span_bytes) kv_stage_h_.resize(span_bytes);
        // Stage layout per plane: the span's rows contiguous (append() block-splits host-side).
        size_t plane_off[4] = {};
        for (int pp = 1; pp < kv_planes_; ++pp) plane_off[pp] = plane_off[pp - 1] + (size_t) n * rb[pp - 1];
        // The D2H copies run on the copy stream, off st_'s back: st_ records an event after the
        // stores land, the copy stream waits it and copies, and only the copy stream is synced
        // before the host memcpy below. A sync on st_ here would stall every following launch
        // once per attention layer per token.
        ck(cudaEventRecord((cudaEvent_t) kv_ev_gather_[0], cs(st_)), "kv tier append event");
        ck(cudaStreamWaitEvent(cs(kv_copy_st_), (cudaEvent_t) kv_ev_gather_[0], 0), "kv tier append wait");
        if (tiered) {
            // Segments were recorded by the ring store above, in order.
            int64_t seg_at = pos;
            int done = 0;
            for (size_t si = 0; si < kv_blocks_.size(); ++si) {
                const int slot = kv_slots_h_[si];
                const int row_in = (int) (seg_at % kv_host::kBlockRows);
                const int take = std::min<int64_t>(n - done, kv_host::kBlockRows - row_in);
                const int64_t srow_at = (int64_t) slot * kv_host::kBlockRows + row_in;
                for (int pp = 0; pp < kv_planes_; ++pp) {
                    ck(cudaMemcpyAsync(kv_stage_h_.data() + plane_off[pp] + (size_t) done * rb[pp],
                                       kv_slab_[(size_t) pp][(size_t) B.attn_ord] + (size_t) srow_at * rb[pp],
                                       (size_t) take * rb[pp], cudaMemcpyDeviceToHost, cs(kv_copy_st_)),
                       "kv tier append");
                }
                seg_at += take;
                done += take;
            }
        } else {
            const uint8_t* src[4] = {};
            if (opt_.kv_format == KvFmt::kQ8_0) {
                src[0] = (const uint8_t*) B.k_codes; src[1] = (const uint8_t*) B.k_scales;
                src[2] = (const uint8_t*) B.v_codes; src[3] = (const uint8_t*) B.v_scales;
            } else if (opt_.kv_format == KvFmt::kQ4_0) {
                src[0] = B.k_quants; src[1] = (const uint8_t*) B.k_qscales;
                src[2] = B.v_quants; src[3] = (const uint8_t*) B.v_qscales;
            } else {
                src[0] = (const uint8_t*) B.keys; src[1] = (const uint8_t*) B.vals;
            }
            for (int pp = 0; pp < kv_planes_; ++pp) {
                ck(cudaMemcpyAsync(kv_stage_h_.data() + plane_off[pp], src[pp] + (size_t) pos * rb[pp],
                                   (size_t) n * rb[pp], cudaMemcpyDeviceToHost, cs(kv_copy_st_)),
                   "kv tier append");
            }
        }
        ck(cudaStreamSynchronize(cs(kv_copy_st_)), "kv tier append");
        const void* hp[4] = {kv_stage_h_.data(),
                             kv_planes_ > 1 ? kv_stage_h_.data() + plane_off[1] : nullptr,
                             kv_planes_ == 4 ? kv_stage_h_.data() + plane_off[2] : nullptr,
                             kv_planes_ == 4 ? kv_stage_h_.data() + plane_off[3] : nullptr};
        std::vector<int> rows;
        if (!kv_tier_.append(B.attn_ord, pos, n, hp, kv_planes_, rows, seq2))
            throw std::runtime_error("the qwen36 KV tier: append refused for layer " +
                                     std::to_string(B.attn_ord));
        // Close the call window this store opened with place_ring (in_use_ marks): the flat
        // and decode paths never reach the pipelined attend's end_call, so without this the
        // first rolling attend would refuse every slot a flat store touched.
        kv_tier_.page_table(B.attn_ord, seq2).end_call();
    }
}

// The recordings of an attention layer's head are numbered by the rows they are sized for.  A request with a
// picture bakes the axes pointer into its recording, so it gets keys of its own: a later text-only request must
// never replay a launch that reads positions from a picture's map.
int Qwen35::head_key(int il, int n) const {
    return blocks_[(size_t) il].gdn ? 0 : room_key(n) * 2 + (images_.empty() ? 0 : 1);
}

int64_t Qwen35::turn(int64_t row) const {
    int32_t thw[3];
    turn_of(row, thw);
    return thw[0];
}

void Qwen35::attn(Block& B, int64_t pos, int n) {
    if (rows_of_) return attn_rows(B, n);
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = recording_ ? at_ : nullptr;
    lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, at ? at + 1 : nullptr, opt_.kv_rotate);
    attn_store(B, pos, n, axes, first);
    const float scale = attn_scale_;
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const bool q4 = opt_.kv_format == KvFmt::kQ4_0;
    // 3-tier chunked attend (blueprint §6): while the whole prompt fits the slab flat, the
    // resident kernels below read it exactly as today. Past the slab, stream chunk after chunk
    // through the ring, folding each chunk's splits into the running state. Never recorded:
    // a graph capture takes the resident path (not armed here).
    if (kv_tier_.on() && B.attn_ord >= 0 && !recording_) {
        const int seq = bound_;
        const int64_t end = pos + n;
        const int quota = kv_tier_.slots_per_sequence();
        const int64_t flat = (int64_t) quota * kv_host::kBlockRows;
        if (end <= flat) {
            // fits flat: fall through to the resident dispatch below (slab == cache base)
        } else {
            // Rolling KV, JIT-preloaded: the sequence's quota splits into two ping-pong halves.
            // Chunk k folds on st_ while chunk k+1 gathers host -> VRAM on kv_copy_st_ into the
            // other half - the PCIe transfer hides under the compute, so reads run at VRAM speed.
            // Events order the streams (gather done -> fold may read; fold done -> the half may be
            // overwritten); no host sync inside the loop. Chunk 0 has no predecessor to hide
            // behind: its gather launches first and st_ waits its event, exactly once.
            const int64_t total_blocks = (end + kv_host::kBlockRows - 1) / kv_host::kBlockRows;
            kv_epoch_++;
            const int half = quota / 2;
            if (half < 1)
                throw std::runtime_error("the qwen36 KV tier: slab quota " + std::to_string(quota) +
                                         " cannot hold two rolling halves; raise the slab");
            const int64_t chunk_blocks = half;
            const int64_t nchunks = (total_blocks + chunk_blocks - 1) / chunk_blocks;
            const size_t bpb[4] = {(size_t) kv_tier_.arena(B.attn_ord, 0, seq).bytes_per_block(),
                                   (size_t) kv_tier_.arena(B.attn_ord, 1, seq).bytes_per_block(),
                                   kv_planes_ > 2 ? (size_t) kv_tier_.arena(B.attn_ord, 2, seq).bytes_per_block() : 0,
                                   kv_planes_ > 2 ? (size_t) kv_tier_.arena(B.attn_ord, 3, seq).bytes_per_block() : 0};
            const uint8_t* slabp[4];
            for (int pp = 0; pp < kv_planes_; ++pp) slabp[pp] = kv_slab_[(size_t) pp][(size_t) B.attn_ord];
            const int seq_base = kv_tier_.seq_slot_base(seq);

            auto claim_chunk = [&](int64_t b0, int nb, std::vector<int32_t>& gblk,
                                   std::vector<int32_t>& gsl) {
                gblk.clear();
                gsl.clear();
                for (int64_t b = 0; b < nb; ++b) {
                    const int block = (int) (b0 + b);
                    const int slot = kv_tier_.ring_claim(B.attn_ord, block,
                                                          (unsigned long long) kv_epoch_, seq);
                    if (slot < 0)
                        throw std::runtime_error(
                            "the qwen36 KV tier: block " + std::to_string(block) +
                            " overflowed the slab ring (slots a layer " + std::to_string(kv_slots_) + ")");
                    if (!kv_tier_.ring_resident(B.attn_ord, block, seq)) {
                        gblk.push_back(block);
                        gsl.push_back(slot);
                    }
                }
            };

            auto launch_gather = [&](const std::vector<int32_t>& gblk, const std::vector<int32_t>& gsl,
                                     bool on_copy) {
                if (gblk.empty()) return;
                kv_host::GatherPlan plan;
                plan.n_blocks = (int) gblk.size();
                plan.blocks_h = gblk.data();
                plan.slots_h = gsl.data();
                plan.n_planes = kv_planes_;
                for (int pp = 0; pp < kv_planes_; ++pp) {
                    plan.host_planes[pp] = kv_tier_.arena(B.attn_ord, pp, seq).aligned_base();
                    plan.slab_planes[pp] = (void*) slabp[pp];
                    plan.plane_block[pp] = bpb[pp];
                }
                cudaStream_t gs = on_copy ? cs(kv_copy_st_) : cs(st_);
                if (!kv_host::gather_plan_ok(plan) || !kv_host::kv_gather_claims(plan, gs))
                    throw std::runtime_error("the qwen36 KV tier: gather refused for layer " +
                                             std::to_string(B.attn_ord));
                for (int32_t blk : gblk) kv_tier_.mark_resident(B.attn_ord, blk, seq);
            };

            auto fold_chunk = [&](int64_t b0, int nb, int h, bool init) {
                const int r0 = (int) (b0 * kv_host::kBlockRows);
                const int rows_in_slab = (int) (nb * kv_host::kBlockRows);
                const int splits = kv_scratch_splits_ < nb ? (int) nb : kv_scratch_splits_;
                FdecRangeScratch sc{kv_part_, kv_ml_, splits};
                // The ring maps block -> seq_base + block % quota; a chunk starting at
                // b0 = ci*half occupies locals [ci*half % quota, ...) == half h's range, so the
                // fold's window is the slab at seq_base + h*half with keys [r0, r0+rows).
                const size_t half_off = (size_t) (seq_base + h * half);
                bool ok = false;
                if (q4)
                    ok = fdec_q4_range(q_, Kvq4{slabp[0] + half_off * bpb[0],
                                                 (uint16_t*) (slabp[1] + half_off * bpb[1])},
                                       Kvq4{slabp[2] + half_off * bpb[2],
                                            (uint16_t*) (slabp[3] + half_off * bpb[3])},
                                       pos, n, r0, rows_in_slab, kv_acc_, kv_max_, kv_sum_, init ? 1 : 0,
                                       head_dim_, n_head_, n_kv_, scale, sc, st_);
                else if (q8)
                    ok = fdec_q8_range(q_, Kvq8{(int8_t*) (slabp[0] + half_off * bpb[0]),
                                                (uint16_t*) (slabp[1] + half_off * bpb[1])},
                                       Kvq8{(int8_t*) (slabp[2] + half_off * bpb[2]),
                                            (uint16_t*) (slabp[3] + half_off * bpb[3])},
                                       pos, n, r0, rows_in_slab, kv_acc_, kv_max_, kv_sum_, init ? 1 : 0,
                                       head_dim_, n_head_, n_kv_, scale, sc, st_);
                else
                    ok = fdec_f16_range(q_, (uint16_t*) (slabp[0] + half_off * bpb[0]),
                                        (uint16_t*) (slabp[1] + half_off * bpb[1]),
                                        pos, n, r0, rows_in_slab, kv_acc_, kv_max_, kv_sum_, init ? 1 : 0,
                                        head_dim_, n_head_, n_kv_, scale, sc, st_);
                if (!ok)
                    throw std::runtime_error("the qwen36 KV tier: range attend refused for layer " +
                                             std::to_string(B.attn_ord));
            };

            std::vector<int32_t> gblk[2], gsl[2];
            // Prime: chunk 0 gathers on the copy stream; st_ waits it before the first fold.
            {
                const int64_t nb0 = std::min<int64_t>(chunk_blocks, total_blocks);
                claim_chunk(0, (int) nb0, gblk[0], gsl[0]);
                launch_gather(gblk[0], gsl[0], true);
                ck(cudaEventRecord((cudaEvent_t) kv_ev_gather_[0], cs(kv_copy_st_)), "kv tier gather event");
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) kv_ev_gather_[0], 0), "kv tier wait gather");
            }
            for (int64_t ci = 0; ci < nchunks; ++ci) {
                const int h = (int) (ci % 2);
                const int64_t b0 = ci * chunk_blocks;
                const int nb = (int) std::min<int64_t>(chunk_blocks, total_blocks - b0);
                if (ci + 1 < nchunks) {
                    const int nh = 1 - h;
                    const int64_t nb_next = std::min<int64_t>(chunk_blocks, total_blocks - b0 - chunk_blocks);
                    claim_chunk(b0 + chunk_blocks, (int) nb_next, gblk[nh], gsl[nh]);
                    // The next half may be overwritten only once the fold that last used it is
                    // done: the copy stream waits that half's fold event (chunk ci-1's, for ci>=1).
                    if (ci >= 1)
                        ck(cudaStreamWaitEvent(cs(kv_copy_st_), (cudaEvent_t) kv_ev_fold_[nh], 0),
                           "kv tier wait fold");
                    launch_gather(gblk[nh], gsl[nh], true);
                    ck(cudaEventRecord((cudaEvent_t) kv_ev_gather_[nh], cs(kv_copy_st_)), "kv tier gather event");
                    ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) kv_ev_gather_[nh], 0), "kv tier wait gather");
                }
                fold_chunk(b0, nb, h, ci == 0);
                ck(cudaEventRecord((cudaEvent_t) kv_ev_fold_[h], cs(st_)), "kv tier fold event");
            }
            kv_tier_.page_table(B.attn_ord, seq).end_call();
            if (!fdec_finalize_range(kv_acc_, kv_sum_, n, att_, head_dim_, n_head_, st_))
                throw std::runtime_error("the qwen36 KV tier: finalize refused for layer " +
                                         std::to_string(B.attn_ord));
            mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_, opt_.kv_rotate);
            lin(B.wo, att_, ao_, n);
            return;
        }
    }
    // a prompt batch through the flash-attention kernels (or cuBLAS without one); a few tokens with the kernels that
    // give a token the same bits in any company
    if (n >= kStageRows) {
        // a prompt batch: the fp16 path passes the caches where they lie (null caches and no workspace under
        // q8/q4); under q8/q4 attend_batch() dequantizes each block of K and V the products read into q8w_ (kwork
        // then vwork), which the flash-attention kernels do not use.  Heads of 128 values in groups of 8 read the
        // cache in registers there instead (attn_flash128_kernel), so those take neither workspace.
        const uint16_t* kc = (q8 || q4) ? nullptr : B.keys;
        const uint16_t* vc = (q8 || q4) ? nullptr : B.vals;
        uint16_t* kw = (q8 || q4) ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = (q8 || q4) ? kw + work_halves_ : nullptr;
        const size_t score_floats = (size_t) chunk_ * n_head_ * opt_.max_context;
        // a q4 cache takes fattn_q4(), the q8_0 batch's kernel over the q4 read the decode kernel makes; q8_0 and
        // fp16 keep theirs.  Without a kernel (fattn_ or fattn_q4_ off) attend_batch() takes the batch.
        const bool fa = fattn_ && (!q4 || fattn_q4_);
        if (!(fa && (q4 ? fattn_q4(q_, Kvq4{B.k_quants, B.k_qscales}, Kvq4{B.v_quants, B.v_qscales}, pos, n, att_,
                                     head_dim_, n_head_, n_kv_, scale, score_, score_floats, st_)
                        : q8 ? fattn_q8(q_, Kvq8{B.k_codes, B.k_scales}, Kvq8{B.v_codes, B.v_scales}, pos, n,
                                        att_, head_dim_, n_head_, n_kv_, scale, score_, score_floats, st_)
                             : fattn_f16(q_, B.keys, B.vals, pos, n, att_, head_dim_, n_head_, n_kv_, scale,
                                         score_, score_floats, st_))))
            attend_batch(blas_, q_, kc, vc, pos, n, score_, score_floats, awork_, att_, head_dim_, n_head_, n_kv_, scale,
                         st_, 0, 0, false, q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{},
                         q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{}, kw, vw, (q8 || q4) ? work_halves_ : 0, nullptr,
                         q4 ? Kvq4{B.k_quants, B.k_qscales} : Kvq4{}, q4 ? Kvq4{B.v_quants, B.v_qscales} : Kvq4{});
    } else if (!(fdec_ && pos >= fdec_from_ &&
                 (q4 ? fdec_q4(q_, Kvq4{B.k_quants, B.k_qscales}, Kvq4{B.v_quants, B.v_qscales}, pos, n, at,
                                at ? room(n) : 0, att_, head_dim_, n_head_, n_kv_, scale, score_,
                                (size_t) chunk_ * n_head_ * opt_.max_context, st_)
                     : q8 ? fdec_q8(q_, Kvq8{B.k_codes, B.k_scales}, Kvq8{B.v_codes, B.v_scales}, pos, n, at,
                                    at ? room(n) : 0, att_, head_dim_, n_head_, n_kv_, scale, score_,
                                    (size_t) chunk_ * n_head_ * opt_.max_context, st_)
                          : fdec_f16(q_, B.keys, B.vals, pos, n, at, at ? room(n) : 0, att_, head_dim_, n_head_,
                                     n_kv_, scale, score_, (size_t) chunk_ * n_head_ * opt_.max_context, st_))))
        attend(q_, (q8 || q4) ? nullptr : B.keys, (q8 || q4) ? nullptr : B.vals, pos, n, score_, chunk_, att_, head_dim_,
               n_head_, n_kv_, scale, st_, 0, 0, false, at, at ? room(n) : 0, /*score_floats*/ 0,
               q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{}, q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{}, nullptr,
               (size_t) chunk_ * n_head_ * opt_.max_context /*part_floats: the decode kernel's partial sums*/,
               q4 ? Kvq4{B.k_quants, B.k_qscales} : Kvq4{}, q4 ? Kvq4{B.v_quants, B.v_qscales} : Kvq4{});
    // --kv-rotate: the attention output is a combination of rotated values.  The gate multiplies it
    // back into the plain basis in the same pass (its fused un-rotate), so no transform of att_
    // stands between the attention and the output projection.
    mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_, opt_.kv_rotate);
    lin(B.wo, att_, ao_, n);
}

// attn() for a block of guesses: the block's tokens see each other, each attending to the rows up to the block's last.
// One launch (chunk_ holds a window), so a recording reads the position on the card as attn()'s do.
void Qwen35::attn_block_pass(Block& B, int64_t pos, int n) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = recording_ ? at_ : nullptr;
    lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, at ? at + 1 : nullptr, opt_.kv_rotate);
    attn_store(B, pos, n, axes, first);
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const bool q4 = opt_.kv_format == KvFmt::kQ4_0;
    const float scale = attn_scale_;
    // the same decode kernel as attn()'s: a block of guesses is a few tokens, each attending to the rows up to
    // its own, which is what fdec_* does; attend() only where the decode kernel is off or does not fit
    if (!(fdec_ && pos >= fdec_from_ &&
          (q4 ? fdec_q4(q_, Kvq4{B.k_quants, B.k_qscales}, Kvq4{B.v_quants, B.v_qscales}, pos, n, at,
                        at ? room(n) : 0, att_, head_dim_, n_head_, n_kv_, scale, score_,
                        (size_t) chunk_ * n_head_ * opt_.max_context, st_)
              : q8 ? fdec_q8(q_, Kvq8{B.k_codes, B.k_scales}, Kvq8{B.v_codes, B.v_scales}, pos, n, at,
                             at ? room(n) : 0, att_, head_dim_, n_head_, n_kv_, scale, score_,
                             (size_t) chunk_ * n_head_ * opt_.max_context, st_)
                   : fdec_f16(q_, B.keys, B.vals, pos, n, at, at ? room(n) : 0, att_, head_dim_, n_head_, n_kv_,
                              scale, score_, (size_t) chunk_ * n_head_ * opt_.max_context, st_))))
        attend(q_, (q8 || q4) ? nullptr : B.keys, (q8 || q4) ? nullptr : B.vals, pos, n, score_, chunk_, att_, head_dim_,
               n_head_, n_kv_, scale, st_, 0, 0, true, at, at ? room(n) : 0, 0,
               q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{}, q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{}, nullptr,
               0,
               q4 ? Kvq4{B.k_quants, B.k_qscales} : Kvq4{}, q4 ? Kvq4{B.v_quants, B.v_qscales} : Kvq4{});
    // --kv-rotate: back to the plain basis, as in attn(), in the gate's own pass.
    mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_, opt_.kv_rotate);
    lin(B.wo, att_, ao_, n);
}

// step()'s rows, each of its own sequence: the products for all of them at once, each row's position from at_, and
// each row's keys and values stored and attended to in its own sequence's caches.
void Qwen35::attn_rows(Block& B, int n) {
    // The batched step reads each sequence through seq_buf()'s buffer map, which names slab
    // buffers the host tier never allocates (its B.* point at the rebased slab). Refuse by
    // name rather than answer from the wrong sequence's rows: tiered runs take attn().
    if (kv_tier_.on() && B.attn_ord >= 0)
        throw std::runtime_error("the qwen36 KV tier: the batched step (attn_rows) is not tiered; "
                                 "run the sequence through attn()");
    const long long* at = at_;
    lin(B.wq, xn_, qg_, n, xq_);
    lin(B.wk, xn_, kraw_, n, xq_);
    lin(B.wv, xn_, v_, n, xq_);
    const float scale = attn_scale_;
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const bool q4 = opt_.kv_format == KvFmt::kQ4_0;
    const size_t kv = (size_t) n_kv_ * head_dim_, hq = (size_t) n_head_ * head_dim_;
    for (int i = 0, m; i < n; i += m) {
        const Row& r = rows_of_[i];
        const long long* ai = at + 2 * i;
        // a sequence's rows at a time: one, or a token and its guess (step() with guesses), a window of two.  The
        // turn takes one position and counts on from it, which suits a window's rows only.
        m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
        head_norm_rope(qg_ + 2 * i * hq, 2 * head_dim_, fp(B.q_norm), q_ + i * hq, head_dim_, n_head_, n_rot_,
                       theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1, opt_.kv_rotate);
        head_norm_rope(kraw_ + i * kv, head_dim_, fp(B.k_norm), k_ + i * kv, head_dim_, n_kv_, n_rot_, theta_scale_, 0, m,
                       rms_eps_, st_, nullptr, nullptr, sections_, ai + 1, opt_.kv_rotate);
        // --kv-rotate: Q and K leave head_norm_rope rotated (its fused pass); V is rotated by the stores
        // below on the way into each sequence's cache, so no transform runs over q_, k_ or v_ here.
        const int vrot = opt_.kv_rotate ? head_dim_ : 0;
        Kvq8 kq{}, vq{};
        Kvq4 k4{}, v4{};
        uint16_t *kc = nullptr, *vc = nullptr;
        if (q8) {
            kq = {(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales)};
            vq = {(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales)};
            store_q8_at(k_ + i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, ai, m, 0, st_);
            store_q8_at(v_ + i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, ai, m, 0, st_, vrot);
        } else if (q4) {
            k4 = {(uint8_t*) seq_buf(r.seq, B.k_quants), (uint16_t*) seq_buf(r.seq, B.k_qscales)};
            v4 = {(uint8_t*) seq_buf(r.seq, B.v_quants), (uint16_t*) seq_buf(r.seq, B.v_qscales)};
            store_q4_at(k_ + i * kv, (uint8_t*) k4.quants, (uint16_t*) k4.scales, (int) kv, ai, m, 0, st_);
            store_q4_at(v_ + i * kv, (uint8_t*) v4.quants, (uint16_t*) v4.scales, (int) kv, ai, m, 0, st_, vrot);
        } else {
            kc = (uint16_t*) seq_buf(r.seq, B.keys);
            vc = (uint16_t*) seq_buf(r.seq, B.vals);
            store_f16_at(k_ + i * kv, kc, (int) kv, ai, m, 0, st_);
            store_f16_at(v_ + i * kv, vc, (int) kv, ai, m, 0, st_, vrot);
        }
        const int64_t keep = pos_;
        pos_ = r.pos;
        const int sized = room(m);
        pos_ = keep;
        const size_t sf = (size_t) chunk_ * n_head_ * opt_.max_context;
        if (!(fdec_ && r.pos >= fdec_from_ &&
              (q4 ? fdec_q4(q_ + i * hq, k4, v4, r.pos, m, ai, sized, att_ + i * hq, head_dim_, n_head_, n_kv_,
                            scale, score_, sf, st_)
                  : q8 ? fdec_q8(q_ + i * hq, kq, vq, r.pos, m, ai, sized, att_ + i * hq, head_dim_, n_head_, n_kv_,
                                 scale, score_, sf, st_)
                       : fdec_f16(q_ + i * hq, kc, vc, r.pos, m, ai, sized, att_ + i * hq, head_dim_, n_head_, n_kv_,
                                  scale, score_, sf, st_))))
            attend(q_ + i * hq, kc, vc, r.pos, m, score_, chunk_, att_ + i * hq, head_dim_, n_head_, n_kv_, scale, st_,
                   0, 0, false, ai, sized, 0, kq, vq, nullptr, 0, k4, v4);
    }
    // --kv-rotate: the attention output comes back to the plain basis inside the gate's own pass, one read of
    // every row instead of a transform pass and then a gate pass.  The gate's layout is contiguous over
    // (token, head), so one call covers the rows of every sequence.
    mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_, opt_.kv_rotate);
    lin(B.wo, att_, ao_, n);
}

// A layer from its input to its router's copy.  A prompt batch's MoE (moe_rows) does its own routing.  A norm and
// its quantization are one launch, and so are the residual's sum and the next norm (the fused kernel is held to
// the three launches' bits).
void Qwen35::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    const int threads = sum_threads(n_embd_);
    // The fused norm needs whole 32-value blocks; every file of this family has them, and an odd one keeps the
    // three launches it always had.
    const auto norm_q8 = [&](const float* add, const float* w) {
        if (n_embd_ % 32 == 0) {
            kernels::native_add_rms_norm_q8_1(r_, add, w, xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
            return;
        }
        if (add) axpy(add, 1.f, r_, n * n_embd_, true, st_);
        rms_norm(r_, w, xn_, n_embd_, n, rms_eps_, st_);
        kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    };
    norm_q8(nullptr, fp(L.attn_norm));
    dbg("attn_in", il, xn_, n_embd_);
    if (block_pass_) {
        if (B.gdn) gdn_block_pass(B, n);
        else attn_block_pass(B, pos_, n);
    } else if (B.gdn) {
        gdn(B, n);
    } else {
        attn(B, pos_, n);
    }
    dbg("attn", il, ao_, n_embd_);
    norm_q8(ao_, fp(L.ffn_norm));
    dbg("ffn_in", il, xn_, n_embd_);
    if (!batched(L, n)) moe_router(L, n);
}

void Qwen35::layer_tail(Layer&, int, int n) { axpy(fo_, 1.f, r_, n * n_embd_, true, st_); }

void Qwen35::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

// What ggml's MoE graph does for this model: a softmax over every expert's score, the n_used most likely, and
// their weights made to sum to one.  One pass over the scores gives the softmax's sum and the likeliest few: a
// probability rises with its score, so the scores rank as the probabilities do and tie the same way.  The old
// form walked every expert again for each place, which the host paid at every layer of every decode call.
void Qwen35::route(int, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    float mx = logits[0];
    for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
    // The general form: every probability in `probs`, then the search repeated for each place.  It also covers a
    // score that is not finite, where "the largest" no longer orders the experts the way the old search did.
    const auto general = [&] {
        double all = 0.0;
        for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] - mx);
        const float inv = (float) (1.0 / all);
        float sum = 0.f;
        for (int k = 0; k < n_used_; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert_; ++e)
                if (probs[e] > probs[best]) best = e;
            ids[k] = best;
            w[k] = probs[best] * inv;
            sum += w[k];
            probs[best] = -1.f;
        }
        const float denom = std::max(sum, kMinWeightSum);
        for (int k = 0; k < n_used_; ++k) w[k] /= denom;
    };
    constexpr int kMost = 16;   // the most experts any of this family's files routes a token to
    if (n_used_ <= 0 || n_used_ > kMost) {   // no such file today: keep the general form's answer
        general();
        return;
    }
    float best_p[kMost];
    int best_i[kMost];
    int m = 0;
    double all = 0.0;
    for (int e = 0; e < n_expert_; ++e) {
        const float p = std::exp(logits[e] - mx);
        if (!std::isfinite(p)) {   // rare: let the old search decide exactly as it did
            general();
            return;
        }
        all += p;
        // equal probabilities keep the lower expert first, as the repeated search did
        if (m == n_used_ && p <= best_p[n_used_ - 1]) continue;
        int at = m < n_used_ ? m++ : n_used_ - 1;
        for (; at > 0 && best_p[at - 1] < p; --at) {
            best_p[at] = best_p[at - 1];
            best_i[at] = best_i[at - 1];
        }
        best_p[at] = p;
        best_i[at] = e;
    }
    const float inv = (float) (1.0 / all);
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        ids[k] = best_i[k];
        w[k] = best_p[k] * inv;
        sum += w[k];
    }
    const float denom = std::max(sum, kMinWeightSum);
    for (int k = 0; k < n_used_; ++k) w[k] /= denom;
}

// Clover's block of guesses chooses its experts among few: each token's n_used likeliest, their probabilities added
// up over the block, and the experts with the most of that sum, in order, while the ones before them hold less than
// coreset_ of it.  The others' scores become -inf for every token of the block.  Ties go to the lower expert.
void Qwen35::route_block(int, float* scores, int n) {
    if (coreset_ <= 0.f) return;
    std::vector<float> mass((size_t) n_expert_, 0.f), p((size_t) n_expert_);
    std::vector<int> order((size_t) n_expert_);
    const auto likelier = [&](const std::vector<float>& v) {
        return [&v](int a, int b) { return v[(size_t) a] > v[(size_t) b] || (v[(size_t) a] == v[(size_t) b] && a < b); };
    };
    for (int t = 0; t < n; ++t) {
        const float* s = scores + (size_t) t * n_expert_;
        const float mx = *std::max_element(s, s + n_expert_);
        double all = 0.0;
        for (int e = 0; e < n_expert_; ++e) all += p[(size_t) e] = std::exp(s[e] - mx);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + n_used_, order.end(), likelier(p));
        for (int k = 0; k < n_used_; ++k) mass[(size_t) order[(size_t) k]] += (float) (p[(size_t) order[(size_t) k]] / all);
    }
    double total = 0.0;
    for (float m : mass) total += m;
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), likelier(mass));
    std::vector<char> keep((size_t) n_expert_, 0);
    double before = 0.0;
    for (int k = 0; k < n_expert_; ++k) {
        if (k > 0 && before >= coreset_ * total) break;
        keep[(size_t) order[(size_t) k]] = 1;
        before += mass[(size_t) order[(size_t) k]];
    }
    for (int t = 0; t < n; ++t)
        for (int e = 0; e < n_expert_; ++e)
            if (!keep[(size_t) e]) scores[(size_t) t * n_expert_ + e] = -INFINITY;
}

bool Qwen35::route_card(int, int n, int32_t* ids, float* w) {
    if (block_pass_ && coreset_ > 0.f) coreset_mask(rl_, n_expert_, n_used_, n, coreset_, st_);   // route_block()'s
    route_rows(rl_, n_expert_, n_used_, n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w, st_);
    return true;
}

// The shared expert, times the sigmoid of its own gate.  It runs on the GPU while the host routes.
void Qwen35::moe_shared(const Layer& L, int il, int n) {
    lin(L.sh_gate, xn_, g_, n, xq_);
    lin(L.sh_up, xn_, u_, n, xq_);
    swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
    lin(L.sh_down, h_, fo_, n);
    lin(blocks_[(size_t) il].sh_gate_inp, xn_, sg_, n);
    mul_sigmoid(fo_, sg_, n_embd_, n, 1, true, st_);
}

// The draft block is one more attention layer.
void Qwen35::block_attend(int64_t pos, int n) { attn(blocks_[(size_t) n_layer_], pos, n); }
void Qwen35::block_rows(int64_t pos, int n) { attn_store(blocks_[(size_t) n_layer_], pos, n); }

}  // namespace hyper
