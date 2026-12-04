// src/hyper/qwen4.cpp - Qwen4-35B-A3B: geometry, the real tensor load, the caches, and the dense trunk.
//
// Every tensor name and shape here comes from RAW/plan/qwen4-2026-12-04/FACTS.md, read from the owner's
// Unsloth UD-Q4_K_M file.  This is not the 2560-wide Flash-Next variant under include/strata/kernels/, and
// none of its constants or kernels are used here (owner decision 2026-12-04).
//
// The trunk is 40 blocks: 30 gated delta nets and 10 dense attention blocks.  Each block's MoE is the same
// math as Qwen3.6's and runs through the base's router, expert cache and shared expert unchanged.  The four
// hyper-connection streams are the unit's own read/write (qwen4_hc.hpp); block 40 (MTP) is not part of the
// trunk and the draft is off until phase 8.
#include "qwen4.hpp"

#include "qwen4_gdn.hpp"
#include "qwen4_hc.hpp"
#include "qwen4_math.hpp"
#include "qwen4_mtp.hpp"
#include "qwen4_ple_block.hpp"
#include "qwen4_attend_mask.hpp"
#include "qwen4_attend_flash.hpp"
#include "qwen4_qsa.hpp"

#include "runtime.hpp"
#include "strata/hyper/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

// One matrix written as several, at a row boundary: the GGUF keeps a projection's outputs as rows, so the
// merged tensors (attn_qkv_gate = q|k|v|z, ssm_beta_alpha = beta|alpha) split into row ranges.  A row's
// bytes come from the type the upload settled on, which is the file's own for every quantized type this
// file has and BF16 where it had to convert.
Dev rows_of(const Dev& d, int64_t row0, int64_t rows) {
    Dev v = d;
    v.n_out = (int) rows;
    if (!d.p) {
        v.p = nullptr;
        return v;
    }
    const size_t rb = ggml_row_size((ggml_type) d.type, d.n_in);
    v.p = (uint8_t*) d.p + (size_t) row0 * rb;
    return v;
}

}  // namespace

Qwen4::~Qwen4() { qwen4::qsa_select_workspace_destroy(&idx_ws_); }

void Qwen4::begin_pass() {
    // the base calls this at the start of each of the two load passes, once layers_ is sized
    blocks_.assign(layers_.size(), Block{});
    n_gdn_ = n_attn_ = 0;
}

void Qwen4::load_geometry() {
    // The batch guess path feeds block 40 through block_attend(), which this unit does not port.  Refuse at
    // load so the server hears it before the first request, not on the first step.
    if (const std::string why = qwen4::batch_mtp_problem(opt_.batch_mtp); !why.empty())
        throw std::runtime_error(why);
    // Block 40 is the MTP drafter.  --no-draft leaves it alone; otherwise the unit guesses with it.  The guess
    // depth is the engine's usual --window (4 for a recurrent model, so three guesses a round) and --mtp-guesses.
    load_shape();   // sets n_layer_ = block_count - nextn, and draft_ when block 40 carries its nextn tensors
    if (draft_) {
        std::fprintf(stderr, "hyper: qwen4exp: MTP drafter on: block 40 dense attention, up to 3 guesses a round "
                             "(--mtp-guesses/--window)\n");
    } else if (opt_.draft) {
        std::fprintf(stderr, "hyper: qwen4exp: no MTP block with nextn tensors; running the trunk without a guess\n");
    } else {
        std::fprintf(stderr, "hyper: qwen4exp: the MTP drafter is off (--no-draft); the trunk runs alone\n");
    }
    auto get = [&](const char* key) { return gg_->get(key); };
    std::string err;
    if (!read_qwen4_shape(get, shape_, err)) throw std::runtime_error(err);

    n_head_ = shape_.n_head;
    n_kv_ = shape_.n_kv;
    head_dim_ = shape_.head_dim;
    n_rot_ = shape_.n_rot;
    s_dim_ = shape_.ssm_state;
    k_heads_ = shape_.ssm_groups;
    v_heads_ = shape_.ssm_rank;
    d_inner_ = shape_.ssm_inner;
    conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_;
    if (conv_dim_ != 2 * 16 * 128 + 4096 || conv_dim_ != 8192)
        throw std::runtime_error("qwen4exp: ssm.conv_kernel shape is not the 8192-wide GDN convolution this port "
                                 "expects");
    if (n_embd_ != shape_.n_embd || n_layer_ != shape_.n_layer)
        throw std::runtime_error("qwen4exp: block_count - nextn_predict_layers is not 40, this port expects 40 "
                                 "trunk blocks");
    theta_scale_ = std::pow(shape_.freq_base, -2.f / (float) n_rot_);
    attn_scale_ = 1.f / std::sqrt((float) head_dim_);
    // the architecture puts no limit on a SwiGLU's inputs
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
    std::fprintf(stderr, "hyper: qwen4exp: %d trunk blocks (%d GDN, %d attention), %d experts top %d, "
                         "HC %d streams rank %d, indexer %dx%d top %d (phase 6)\n",
                 n_layer_, shape_.n_recurrent, shape_.n_attn - (shape_.n_nextn ? 1 : 0), shape_.n_expert,
                 shape_.n_used, shape_.hc, shape_.hc_lr, shape_.idx_heads, shape_.idx_key, shape_.idx_top_k);

    // The unit's two knobs.  The host parser has no per-arch flag group, so they are seeded here from the
    // environment; set_options() is the doorway a CLI flag would use (main.cpp is owned by another agent).
    {
        const char* mb = std::getenv("STRATA_QWEN4_PLE_CACHE_MB");
        if (mb != nullptr) {
            const long long v = std::atoll(mb);
            if (v > 0) qopt_.ple_cache_bytes = (size_t) v << 20;
        }
        const char* top = std::getenv("STRATA_QWEN4_QSA_TOP");
        if (top != nullptr) {
            const int v = std::atoi(top);
            if (v != 0) {   // 0 asks for the published default, as it always did
                if (const std::string why = qwen4::top_blocks_problem(v, qwen4::kQsaTopBlocks, qwen4::kQsaRatio);
                    !why.empty())
                    throw std::runtime_error(why);
                qopt_.qsa_top_blocks = v;
            }
        }
        // set_options() may have supplied the value: it is held to the same rule.
        if (const std::string why =
                qwen4::top_blocks_problem(qopt_.qsa_top_blocks, qwen4::kQsaTopBlocks, qwen4::kQsaRatio);
            !why.empty())
            throw std::runtime_error(why);
        const char* gdn = std::getenv("STRATA_QWEN4_GDN");
        if (gdn != nullptr) gdn_fused_ = std::atoi(gdn) != 0;
        // P1's control arm: 0 selects on the host again (the old D2H + sort path), for a same-binary A/B.
        const char* sel = std::getenv("STRATA_QWEN4_QSA_SELECT");
        idx_host_select_ = sel != nullptr && std::atoi(sel) == 0;
        if (idx_host_select_) std::fprintf(stderr, "hyper: qwen4exp: QSA selection on the host (STRATA_QWEN4_QSA_SELECT=0)\n");
    }

    // The QSA indexer: 1 uses the mask above 2048 tokens (the rule), 2 forces it at any length (the
    // short-context equivalence A/B), 0 never runs it (the dense reference).
    {
        const char* v = std::getenv("STRATA_QWEN4_QSA");
        qsa_mode_ = v != nullptr ? std::atoi(v) : 1;
        if (qsa_mode_ < 0 || qsa_mode_ > 3) qsa_mode_ = 1;
        std::fprintf(stderr, "hyper: qwen4exp: QSA indexer mode %d (%s)\n", qsa_mode_,
                     qsa_mode_ == 0 ? "off, dense" : qsa_mode_ == 1 ? "on, sparse above 2048" :
                     qsa_mode_ == 2 ? "on, mask at any length" : "mask kernel, dense selection (A/B)");
    }

    // The PLE n-gram table: its rows, stride and element format are the tensor's own fields, and it is opened
    // here so the load does not touch the 10.73 GiB of rows.  Nothing is mapped and nothing is read whole.
    {
        const TensorInfo* t = gg_->find("per_layer_token_embd.weight");
        if (t == nullptr)
            throw std::runtime_error("qwen4exp: per_layer_token_embd.weight is missing; this architecture needs "
                                     "its PLE n-gram table");
        const auto where = gg_->place(gg_->data(*t));
        if (where.first < 0)
            throw std::runtime_error("qwen4exp: per_layer_token_embd.weight is in none of the model's files");
        qwen4::PleTableMeta m;
        m.data_start = 0;
        m.tensor_offset = (int64_t) where.second;
        m.rows = (int64_t) t->shape[1];
        m.head_dim = (int) t->shape[0];
        m.type = (int) t->type;
        m.ngram = shape_.ple_ngram;
        m.heads_per_ngram = shape_.ple_heads_per_ngram;
        m.n_head = (m.ngram - 1) * m.heads_per_ngram;
        m.eos = shape_.ple_eos;
        if (m.n_head < 1 || m.n_head > qwen4::kPleMaxHeads)
            throw std::runtime_error("qwen4exp: ple.ngram_size * ple.heads_per_ngram declares " +
                                     std::to_string(m.n_head) + " heads; this reader keeps 1 to " +
                                     std::to_string(qwen4::kPleMaxHeads));
        for (int i = 0; i < m.ngram && i < 3; ++i) {
            if (i < (int) shape_.ple_layer_multipliers.size())
                m.mult[i] = (uint64_t) shape_.ple_layer_multipliers[(size_t) i];
        }
        for (int h = 0; h < m.n_head; ++h) {
            if (h < (int) shape_.ple_head_offsets.size()) m.head_offset[h] = shape_.ple_head_offsets[(size_t) h];
            if (h < (int) shape_.ple_head_vocab_sizes.size()) m.head_vocab[h] = shape_.ple_head_vocab_sizes[(size_t) h];
        }
        std::string err;
        if (!ple_.open(gg_->paths()[(size_t) where.first], m, qopt_.ple_cache_bytes, err)) throw std::runtime_error(err);
        ple_on_ = true;
        ple_dim_ = m.head_dim;
        ple_in_ = m.n_head * m.head_dim;
        ple_hist_rows_ = (kPleTaps - 1) * shape_.ple_ngram;
        // The reader prints its own one-line open summary (PleTable::open_line(), "ple: table streamed from
        // disk, ...") when subsystem logging is on; the unit does not print a second copy.
        if (!m.note.empty()) std::fprintf(stderr, "hyper: qwen4exp: PLE shape note: %s\n", m.note.c_str());
        // A rollback for an A/B on one binary: STRATA_QWEN4_PLE=0 runs block 1 without the per-layer embedding.
        const char* off = std::getenv("STRATA_QWEN4_PLE");
        if (off != nullptr && off[0] == '0') {
            ple_on_ = false;
            std::fprintf(stderr, "hyper: qwen4exp: PLE disabled by STRATA_QWEN4_PLE=0\n");
        }
    }
}

void Qwen4::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    // The final mix's projections are global tensors.  They load on the first block this pass visits, not
    // block 0's visit: a split load can start above 0, and the handles say whether a pass has already filled
    // them (the counting pass leaves them null).  hi_ == n_layer_ is the same condition out_norm_ loads under.
    if (hi_ == n_layer_ && qwen4::final_mixer_needed(output_hc_up_.p != nullptr, output_hc_down_.p != nullptr)) {
        output_hc_up_ = upload(gg_->find("output_hc_up.weight"), "output_hc_up.weight", shape_.hc_lr,
                               (int64_t) shape_.hc * n_embd_, kAnyMat);
        output_hc_down_ = upload(gg_->find("output_hc_down.weight"), "output_hc_down.weight",
                                 (int64_t) shape_.hc * n_embd_, shape_.hc_lr, kAnyMat);
    }

    // Every block carries four hyper-connection streams: two branch ups, two down/inject, two norms.  The
    // read this phase uses is the first stream's 2048 gammas (qwen4.hpp).
    L.attn_norm = f32("hc_attn_norm.weight", (int64_t) shape_.hc * n_embd_);
    L.ffn_norm = f32("hc_ffn_norm.weight", (int64_t) shape_.hc * n_embd_);
    B.hc_attn_norm = L.attn_norm;
    B.hc_ffn_norm = L.ffn_norm;
    B.hc_attn_up = mat("hc_attn_up.weight", shape_.hc_lr, (int64_t) shape_.hc * n_embd_);
    B.hc_attn_down_inject = mat("hc_attn_down_inject.weight", (int64_t) shape_.hc * n_embd_,
                                shape_.hc_lr + shape_.hc);
    B.hc_ffn_up = mat("hc_ffn_up.weight", shape_.hc_lr, (int64_t) shape_.hc * n_embd_);
    B.hc_ffn_down_inject = mat("hc_ffn_down_inject.weight", (int64_t) shape_.hc * n_embd_,
                               shape_.hc_lr + shape_.hc);

    B.gdn = shape_.recurrent_at(il);
    // The attention's launches read the position from the host and store at it, so they are not replayed from
    // a recording made for another position; a gated delta net's are the same every token.  Block 1 is not
    // recorded: its PLE n-gram rows come from the token ids of the call, which a replay would not see.
    L.fixed = B.gdn && il != 1;
    if (B.gdn) {
        // One matrix carries q, k, v and the output gate: rows 0..8191 are q|k|v, rows 8192..12287 the gate.
        // ssm_beta_alpha is [2048, 64]: beta's 32 rows first, then alpha's.
        const Dev merged = mat("attn_qkv_gate.weight", n_embd_, (int64_t) conv_dim_ + d_inner_);
        B.wqkv = rows_of(merged, 0, conv_dim_);
        B.wz = rows_of(merged, conv_dim_, d_inner_);
        B.conv = f32("ssm_conv1d.weight", shape_.ssm_conv, conv_dim_);
        const Dev ba = mat("ssm_beta_alpha.weight", n_embd_, 2 * (int64_t) v_heads_);
        B.beta = rows_of(ba, 0, v_heads_);
        B.alpha = rows_of(ba, v_heads_, v_heads_);
        // ssm_a is already -exp(A_log) in this file: use it as stored (landmine 3).
        B.a = f32("ssm_a", v_heads_);
        B.dt = f32("ssm_dt.bias", v_heads_);
        B.norm = f32("ssm_norm.weight", s_dim_);
        B.wo = mat("ssm_out.weight", d_inner_, n_embd_);
        ++n_gdn_;
    } else {
        // attn_q is [query | output gate] interleaved per head, 2 * n_head * head_dim wide.
        B.wq = mat("attn_q.weight", n_embd_, 2 * (int64_t) n_head_ * head_dim_);
        B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.q_norm = f32("attn_q_norm.weight", head_dim_);
        B.k_norm = f32("attn_k_norm.weight", head_dim_);
        B.wo_attn = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
        // The QSA indexer: four BF16 projections and two 128-wide norms.  Loaded, not used until phase 6.
        B.idx_q = mat("indexer.q_proj.weight", n_embd_, (int64_t) shape_.idx_heads * shape_.idx_key);
        B.idx_k = mat("indexer.k_proj.weight", n_embd_, shape_.idx_key);
        B.idx_qn = f32("indexer.q_norm.weight", shape_.idx_key);
        B.idx_kn = f32("indexer.k_norm.weight", shape_.idx_key);
        ++n_attn_;
    }
    load_moe(il);
    B.sh_gate_inp = f32("ffn_gate_inp_shexp.weight", n_embd_);

    // Block 1's per-layer embedding weights.  The 10.73 GiB per_layer_token_embd table is never named here.
    if (il == 1) {
        B.ple_key = mat("ple_key.weight", n_embd_, (int64_t) 4 * n_embd_);
        B.ple_value = mat("ple_value.weight", n_embd_, n_embd_);
        B.ple_conv = f32("ple_conv1d.weight", shape_.ple_conv, (int64_t) 4 * n_embd_);
        B.ple_norm_key = f32("ple_norm_key.weight", (int64_t) 4 * n_embd_);
        B.ple_norm_query = f32("ple_norm_query.weight", (int64_t) 4 * n_embd_);
        B.ple_norm_conv = f32("ple_norm_conv.weight", (int64_t) 4 * n_embd_);
    }

    // Block 40 is the MTP block, not a trunk layer.  Its nextn tensors are loaded here, in both passes.
    if (il == n_layer_) {
        B.nextn_eh_proj = mat("nextn.eh_proj.weight", (int64_t) 2 * n_embd_, n_embd_);
        B.nextn_enorm = f32("nextn.enorm.weight", n_embd_);
        B.nextn_hnorm = f32("nextn.hnorm.weight", (int64_t) 4 * n_embd_);
        B.nextn_hc_up = mat("nextn.hc_head_up.weight", shape_.hc_lr, (int64_t) 4 * n_embd_);
        B.nextn_hc_down = mat("nextn.hc_head_down.weight", (int64_t) 4 * n_embd_, shape_.hc_lr);
        B.nextn_hc_norm = f32("nextn.hc_head_norm.weight", (int64_t) 4 * n_embd_);
    }
}

// Block 40's own weights (its attention, MoE, hyper-connections) and its nextn tensors are loaded by
// load_layer() in both passes.  This hook only refuses a block that cannot draft with the math this unit has.
void Qwen4::load_drafter() {
    // The first load pass only counts bytes: no tensor has a place on the card yet, so its presence cannot be
    // checked there.  dense_ is the arena the second pass fills.
    if (dense_ == nullptr) return;
    check_draft_block();
    std::fprintf(stderr, "hyper: qwen4exp: drafter block 40: dense attention over its own KV cache, MoE top %d, "
                         "nextn.hc_head mixer; its QSA indexer is deferred, so above 2048 tokens the draft block "
                         "attends the whole causal prefix\n",
                 shape_.n_used);
}

void Qwen4::check_draft_block() {
    const Block& B = blocks_[(size_t) n_layer_];
    const bool attn_tensors = B.wq.p && B.wk.p && B.wv.p && B.wo_attn.p;
    const bool nextn_tensors = B.nextn_eh_proj.p && B.nextn_enorm.p && B.nextn_hnorm.p && B.nextn_hc_up.p &&
                               B.nextn_hc_down.p && B.nextn_hc_norm.p;
    const std::string why =
        qwen4_mtp_problem(shape_, B.gdn, attn_tensors, layers_[(size_t) n_layer_].moe, nextn_tensors);
    if (!why.empty())
        throw std::runtime_error("qwen4exp: this file's block 40 cannot be the MTP drafter: " + why +
                                 "; --no-draft loads the model without it");
}

size_t Qwen4::recurrent_floats() const {
    return size_t(n_gdn_) * (size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_);
}

int Qwen4::widest() const { return std::max(conv_dim_, n_head_ * head_dim_); }

void Qwen4::alloc_caches() {
    if (opt_.kv_format != KvFmt::kQ4_0 && opt_.kv_format != KvFmt::kQ8_0 && opt_.kv_format != KvFmt::kFp16)
        throw std::runtime_error("Qwen4's KV cache is q4_0 by default; --kv q8_0 or --kv fp16 are the only other "
                                 "formats, and this run asked for neither");
    // Only q4_0 has a sparse attention mask (attend_mask_q4); a q8_0 or fp16 run above the QSA budget would
    // silently attend densely and answer differently from the reference.  Refuse by name instead.
    {
        const std::string why = qwen4::qsa_sparse_kv_problem(opt_.kv_format == KvFmt::kQ4_0,
                                                             kv_format_help(opt_.kv_format).c_str(), qsa_mode_,
                                                             opt_.max_context);
        if (!why.empty()) throw std::runtime_error(why);
    }
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t row_bytes =
            2 * ((size_t) n_kv_ * head_dim_ / 2 + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
        std::fprintf(stderr, "hyper: q4_0 KV cache: %zu bytes a row, %zu bytes a token in %d attention layers\n",
                     row_bytes, row_bytes * (size_t) n_attn_, n_attn_);
    }

    const size_t past_n = size_t(3) * conv_dim_, s_n = size_t(v_heads_) * s_dim_ * s_dim_;
    // Every GDN call passes a snapshot bit, even outside a window: with bits 0 the kernels take another path
    // and a token computed in a window is not bit-identical to the same token computed alone.
    if (rec_n_ > 0) gdn_scratch_ = fbuf(rec_n_);
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    float* st = state_;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.gdn) {
            B.past = st;
            st += past_n;
            B.s = st;
            st += s_n;
            continue;
        }
        if (opt_.kv_format == KvFmt::kQ8_0) {
            const size_t codes_row = (size_t) n_kv_ * head_dim_;
            const size_t scales_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
            B.k_codes = (int8_t*) kv_alloc(codes_row, 1);
            B.k_scales = (uint16_t*) kv_alloc(scales_row, 1);
            B.v_codes = (int8_t*) kv_alloc(codes_row, 1);
            B.v_scales = (uint16_t*) kv_alloc(scales_row, 1);
        } else if (opt_.kv_format == KvFmt::kQ4_0) {
            const size_t quants_row = (size_t) n_kv_ * head_dim_ / 2;
            const size_t scales_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
            B.k_quants = (uint8_t*) kv_alloc(quants_row, 1);
            B.k_qscales = (uint16_t*) kv_alloc(scales_row, 1);
            B.v_quants = (uint8_t*) kv_alloc(quants_row, 1);
            B.v_qscales = (uint16_t*) kv_alloc(scales_row, 1);
        } else {
            B.keys = (uint16_t*) kv_alloc(row, 1);
            B.vals = (uint16_t*) kv_alloc(row, 1);
        }
        // The QSA pool cache: one pooled key (idx_key values) per compress_ratio positions.
        const int ratio = shape_.compress[(size_t) il] > 0 ? shape_.compress[(size_t) il] : 4;
        B.idx_pool_rows = (opt_.max_context + ratio - 1) / ratio + 1;
        // The indexer cache in the f16 layout qwen4_qsa.hpp declares: raw keys for every token, then pooled
        // keys for every complete block.  40 MiB a layer at 131072 (kQsaCacheElemBytes = 2).
        const qwen4::QsaCacheLayout lay =
            qwen4::qsa_cache_layout(opt_.max_context, ratio, qwen4::kQsaCacheElemBytes);
        B.idx_raw_bytes = lay.raw_bytes;
        B.idx_pool = (uint8_t*) seq_alloc(lay.total_bytes, "qwen4 indexer cache");
        std::fprintf(stderr, "hyper: qwen4exp: indexer cache layer %d: %.1f MiB (%lld raw + %lld pooled)\n", il,
                     (double) lay.total_bytes / (1024.0 * 1024.0), (long long) lay.raw_bytes,
                     (long long) lay.pooled_bytes);
    }
}

// One arena.  A layer is a gated delta net or an attention block, never both, so the attention's buffers lie
// over the delta net's; each family's own buffers within the arena do not overlap.
void Qwen4::assign_scratch() {
    const size_t R = (size_t) rows_;
    const size_t hq = (size_t) n_head_ * head_dim_, kv = (size_t) n_kv_ * head_dim_;
    const size_t hc_e = (size_t) shape_.hc * n_embd_;
    const size_t hc_u = (size_t) shape_.hc_lr + shape_.hc;
    const size_t per = 2 * (size_t) conv_dim_ + 3 * (size_t) d_inner_ + 2 * (size_t) v_heads_ +
                       2 * hc_e + hc_u + (size_t) shape_.hc_lr + 2 * (size_t) shape_.hc;
    arena_ = fbuf(R * per);
    // gated delta net: raw q|k|v|z projections, the convolution's output, beta|alpha, the gated output.
    proj_ = arena_;
    qkv_ = proj_ + R * conv_dim_;
    z_ = qkv_ + R * conv_dim_;
    alpha_ = z_ + R * d_inner_;
    beta_ = alpha_ + R * v_heads_;
    gated_ = beta_ + R * v_heads_;
    ones_ = gated_ + R * d_inner_;
    // hyper-connections: the normalized streams, the merged down+inject product, its SiLU, the up gate, the two
    // injects.  Outside the gated-delta-net / attention overlap, because both modules use them every layer.
    hc_xh_ = ones_ + R * d_inner_;
    hc_u_ = hc_xh_ + R * hc_e;
    hc_lo_ = hc_u_ + R * hc_u;
    hc_gate_ = hc_lo_ + R * shape_.hc_lr;
    hc_b_attn_ = hc_gate_ + R * hc_e;
    hc_b_ffn_ = hc_b_attn_ + R * shape_.hc;
    // attention: q with its gate, q, raw k, k, v, the attention's output.
    qg_ = arena_;
    q_ = qg_ + R * 2 * hq;
    kraw_ = q_ + R * hq;
    k_ = kraw_ + R * kv;
    v_ = k_ + R * kv;
    att_ = v_ + R * kv;
    constexpr size_t kScoreFloats = size_t(16) << 20;   // the attention's scores, as Qwen3.6's scratch sizes them
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * (size_t) opt_.max_context), 1,
                                      std::max<size_t>(1, R));
    score_ = fbuf((size_t) chunk_ * n_head_ * opt_.max_context);
    sg_ = fbuf(R);
    // The PLE block's scratch, one chunk of rows at a time: the gathered rows, the key/value projections, the
    // two norms, the gate, the conv and its history.  Nothing here holds the table.
    if (ple_on_) {
        const size_t chunk = (size_t) kPleChunk, hce = (size_t) shape_.hc * (size_t) n_embd_;
        ple_emb_ = fbuf(chunk * (size_t) ple_in_);
        ple_value_ = fbuf(chunk * (size_t) n_embd_);
        ple_key_ = fbuf(chunk * hce);
        ple_keyn_ = fbuf(chunk * hce);
        ple_qn_ = fbuf(chunk * hce);
        ple_gated_ = fbuf(chunk * hce);
        ple_conv_ = fbuf(chunk * hce);
        ple_normbuf_ = fbuf(((size_t) ple_hist_rows_ + chunk) * hce);
        ple_hist_ = fbuf((size_t) ple_hist_rows_ * hce);
        ple_ring_ = fbuf((size_t) kPleRingRows * hce);
        if (arena_) {
            if (ple_hist_rows_ > 0)
                ck(cudaMemsetAsync(ple_hist_, 0, (size_t) ple_hist_rows_ * hce * sizeof(float), cs(st_)),
                   "qwen4 ple history");
            ck(cudaMemsetAsync(ple_ring_, 0, (size_t) kPleRingRows * hce * sizeof(float), cs(st_)),
               "qwen4 ple ring");
        }
        ple_ring_owner_ = -1;
        ple_ring_seq_.clear();
    }
    // The QSA indexer's scratch: the two projections' rows, the query after norm+rope, one group of scores,
    // and the per-row selection the mask kernel reads.  The score group is bounded so a 131072-token prefill
    // never needs the whole rows x blocks product at once.
    {
        const size_t R64 = (size_t) rows_;
        idx_kraw_ = fbuf(R64 * (size_t) shape_.idx_key);
        idx_qraw_ = fbuf(R64 * (size_t) shape_.idx_heads * (size_t) shape_.idx_key);
        idx_q_ = fbuf(R64 * (size_t) shape_.idx_heads * (size_t) shape_.idx_key);
        const int64_t nblk = (int64_t) opt_.max_context / 4 + 1;
        constexpr int64_t kScoreCap = 4ll << 20;  // 16 MiB
        idx_score_rows_ = std::clamp<int64_t>(kScoreCap / std::max<int64_t>(1, nblk), 1, (int64_t) rows_);
        idx_score_ = fbuf((size_t) idx_score_rows_ * (size_t) nblk);
        idx_sel_ = (int32_t*) fbuf(R64 * (size_t) qwen4::kQsaTopBlocks);
        idx_tail_ = (int32_t*) fbuf(2 * R64);
        // P1's device results: one QsaSelection a row, and the selector's workspace sized for this context.
        // fbuf() counts the bytes in the first (measuring) pass and points into the arena in the second.
        idx_dsel_ = (uint8_t*) fbuf(((size_t) R64 * sizeof(qwen4::QsaSelection) + sizeof(float) - 1) / sizeof(float));
    }
    if (arena_ && !idx_host_select_ && !idx_ws_.ready()) {
        const int max_blocks = (int) (opt_.max_context / qwen4::kQsaRatio) + 2;
        if (!qwen4::qsa_select_workspace_init(&idx_ws_, max_blocks, st_)) {
            idx_host_select_ = true;   // no VRAM for the workspace: keep the host selector, never a stale one
            std::fprintf(stderr, "hyper: qwen4exp: no VRAM for the QSA selection workspace; selecting on the host\n");
        }
    }
    // Block 40's scratch: the trunk residual the drafter conditions on, the block's own state for its second guess
    // onward, and one chunk of the input projection's pieces.  Allocated only when the drafter is on.
    if (block_layer_) {
        const size_t hce = (size_t) shape_.hc * (size_t) n_embd_;
        // The drafter's own pinned input copy: mtp_input() must never write h_r_, the trunk's pinned residual.
        if (mtp_hr_ == nullptr)
            mtp_hr_ = (float*) hmalloc((size_t) kMtpChunk * (size_t) n_embd_ * sizeof(float), "qwen4 mtp input");
        mtp_h_ = fbuf((size_t) rows_ * hce);
        mtp_own_ = fbuf(hce);
        mtp_cur_ = fbuf((size_t) kMtpChunk * (size_t) n_embd_);
        mtp_en_ = fbuf((size_t) kMtpChunk * (size_t) n_embd_);
        mtp_hn_ = fbuf((size_t) kMtpChunk * hce);
        mtp_cat_ = fbuf((size_t) kMtpChunk * 2 * hce);
        mtp_x_ = fbuf((size_t) kMtpChunk * hce);
        mtp_rows_ = 0;
    }
    // gdn_step() is handed a gate of 1, so it writes rms_norm(o) * ssm_norm * silu(1) (qwen4_math.hpp).
    // arena_ is null in the base's first (counting) pass; a re-fit builds a new arena, so fill it every time.
    if (arena_) {
        std::vector<float> one(R * (size_t) d_inner_, 1.f);
        ck(cudaMemcpy(ones_, one.data(), one.size() * sizeof(float), cudaMemcpyHostToDevice), "qwen4 gate");
    }
}

void Qwen4::save_layer(int il, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (!B.past) return;
    const size_t n = size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_;
    ck(cudaMemcpy(dst + (size_t) (B.past - state_) * sizeof(float), B.past, n * sizeof(float),
                  cudaMemcpyDeviceToHost),
       "save state");
    // The PLE conv history behind every layer's state, with the two predecessor tokens a restored sequence
    // needs to hash against.
    if (il == 1 && ple_on_ && ple_hist_ != nullptr) {
        uint8_t* out = dst + state_n_ * sizeof(float);
        const size_t bytes = (size_t) ple_hist_rows_ * (size_t) shape_.hc * (size_t) n_embd_ * sizeof(float);
        if (bytes > 0)
            ck(cudaMemcpy(out, ple_hist_, bytes, cudaMemcpyDeviceToHost), "save ple history");
        out += bytes;
        const PleSeq& sh = ple_seq_.empty() ? PleSeq{} : ple_seq_[(size_t) bound()];
        int32_t tail[4] = {(int32_t) pos, sh.tok[0], sh.tok[1], 0};
        std::memcpy(out, tail, sizeof tail);
    }
}

size_t Qwen4::extra_bytes() const {
    if (!ple_on_) return 0;
    return (size_t) ple_hist_rows_ * (size_t) shape_.hc * (size_t) n_embd_ * sizeof(float) + 4 * sizeof(int32_t);
}

void Qwen4::load_extra(const uint8_t* src, int64_t pos) {
    if (!ple_on_) return;
    const size_t bytes = (size_t) ple_hist_rows_ * (size_t) shape_.hc * (size_t) n_embd_ * sizeof(float);
    if (ple_hist_ != nullptr && bytes > 0) {
        if (pos == 0)
            ck(cudaMemset(ple_hist_, 0, bytes), "load ple history");
        else
            ck(cudaMemcpy(ple_hist_, src, bytes, cudaMemcpyHostToDevice), "load ple history");
    }
    int32_t tail[4] = {};
    std::memcpy(tail, src + bytes, sizeof tail);
    const int s = bound();
    if ((int) ple_seq_.size() <= s) ple_seq_.resize((size_t) s + 1);
    ple_seq_[(size_t) s].pos = tail[0];
    ple_seq_[(size_t) s].tok[0] = tail[1];
    ple_seq_[(size_t) s].tok[1] = tail[2];
    ple_hist_owner_ = s;
}

size_t Qwen4::card_row_bytes() const {
    const qwen4::IndexerRows idx = qwen4::indexer_rows(shape_.idx_key, qwen4::kQsaCacheElemBytes);
    size_t kv = 0;
    if (opt_.kv_format == KvFmt::kQ8_0)
        kv = (size_t) n_attn_ * 2 *
             ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    else if (opt_.kv_format == KvFmt::kQ4_0)
        kv = (size_t) n_attn_ * 2 *
             ((size_t) n_kv_ * head_dim_ / 2 + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    else
        kv = (size_t) n_attn_ * 2 * n_kv_ * head_dim_ * sizeof(uint16_t);
    // Only the trunk's attention layers carry a used indexer cache; block 40 is dense, so it is not saved.
    int idx_layers = 0;
    for (int il = 0; il < n_layer_ && il < (int) blocks_.size(); ++il)
        if (blocks_[(size_t) il].idx_pool != nullptr && blocks_[(size_t) il].idx_raw_bytes != 0) ++idx_layers;
    // The indexer rows are saved beside the KV rows.  Their size is part of the row stride, so an older state
    // file whose header still carries the KV-only stride fails Conversations::read_start()'s row_bytes check
    // and is refused, never read as this layout.
    return (size_t) qwen4::indexer_state_row_bytes((int64_t) kv, idx_layers, idx);
}

uint8_t* Qwen4::save_indexer_rows(int64_t first, int64_t n, uint8_t* dst) const {
    const qwen4::IndexerRows g = qwen4::indexer_rows(shape_.idx_key, qwen4::kQsaCacheElemBytes);
    if (n <= 0) return dst;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        if (il >= n_layer_) break;   // block 40 is dense; its indexer cache is never read
        const Block& B = blocks_[(size_t) il];
        if (B.idx_pool == nullptr || B.idx_raw_bytes == 0) continue;
        const int ratio = shape_.compress[(size_t) il] > 0 ? shape_.compress[(size_t) il] : qwen4::kQsaRatio;
        const size_t raw_n = (size_t) n * (size_t) g.raw_row;
        const size_t pool_n = (size_t) n * (size_t) g.pooled_row;
        ck(cudaMemcpy(dst, B.idx_pool + (size_t) first * (size_t) g.raw_row, raw_n, cudaMemcpyDeviceToHost),
           "save indexer rows");
        // Only a block's last token fills a pooled slot.  The rest of the reservation is padding so the row
        // stride stays constant; zero it, so two saves of one conversation write the same bytes.
        std::memset(dst + raw_n, 0, pool_n);
        const qwen4::BlockSpan span = qwen4::complete_blocks(first, n, ratio);
        if (!span.empty())
            ck(cudaMemcpy(dst + raw_n, B.idx_pool + B.idx_raw_bytes + (size_t) span.b0 * (size_t) g.pooled_row,
                          (size_t) span.count * (size_t) g.pooled_row, cudaMemcpyDeviceToHost),
               "save indexer pool");
        dst += raw_n + pool_n;
    }
    return dst;
}

const uint8_t* Qwen4::load_indexer_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first,
                                        int64_t n) {
    const qwen4::IndexerRows g = qwen4::indexer_rows(shape_.idx_key, qwen4::kQsaCacheElemBytes);
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        if (il >= n_layer_) break;   // block 40 is dense; its indexer cache is never read
        const Block& B = blocks_[(size_t) il];
        if (B.idx_pool == nullptr || B.idx_raw_bytes == 0) continue;
        const int ratio = shape_.compress[(size_t) il] > 0 ? shape_.compress[(size_t) il] : qwen4::kQsaRatio;
        const size_t piece_bytes = (size_t) count * (size_t) g.row_bytes();
        const size_t raw_n = (size_t) n * (size_t) g.raw_row;
        if (raw_n > 0)
            ck(cudaMemcpy(B.idx_pool + (size_t) first * (size_t) g.raw_row,
                          src + (size_t) (first - from) * (size_t) g.raw_row, raw_n, cudaMemcpyHostToDevice),
               "load indexer rows");
        const qwen4::BlockSpan pspan = qwen4::complete_blocks(from, count, ratio);
        const qwen4::BlockSpan span = qwen4::complete_blocks(first, n, ratio);
        if (!span.empty()) {
            if (span.b0 < pspan.b0)
                throw std::logic_error("load indexer: a requested block is outside the saved piece");
            const size_t src_off = (size_t) count * (size_t) g.raw_row +
                                   (size_t) (span.b0 - pspan.b0) * (size_t) g.pooled_row;
            ck(cudaMemcpy(B.idx_pool + B.idx_raw_bytes + (size_t) span.b0 * (size_t) g.pooled_row, src + src_off,
                          (size_t) span.count * (size_t) g.pooled_row, cudaMemcpyHostToDevice),
               "load indexer pool");
        }
        src += piece_bytes;
    }
    return src;
}

void Qwen4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (opt_.kv_format == KvFmt::kQ8_0) {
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
        save_indexer_rows(first, n, dst);
        return;
    }
    if (opt_.kv_format == KvFmt::kQ4_0) {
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
        save_indexer_rows(first, n, dst);
        return;
    }
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), at = (size_t) first * row,
                 bytes = (size_t) n * row;
    for (const Block& B : blocks_) {
        if (!B.keys || bytes == 0) continue;
        for (const uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy(dst, (const uint8_t*) cache + at, bytes, cudaMemcpyDeviceToHost), "save rows");
            dst += bytes;
        }
    }
    save_indexer_rows(first, n, dst);
}

void Qwen4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (opt_.kv_format == KvFmt::kQ8_0) {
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
        load_indexer_rows(src, from, count, first, n);
        return;
    }
    if (opt_.kv_format == KvFmt::kQ4_0) {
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
        load_indexer_rows(src, from, count, first, n);
        return;
    }
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), at = (size_t) first * row,
                 bytes = (size_t) n * row;
    const size_t skip = (size_t) (first - from) * row, all = (size_t) count * row;
    for (const Block& B : blocks_) {
        if (!B.keys || bytes == 0) continue;
        for (uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy((uint8_t*) cache + at, src + skip, bytes, cudaMemcpyHostToDevice), "load rows");
            src += all;
        }
    }
    load_indexer_rows(src, from, count, first, n);
}

// The gated delta net.  One projection gives q, k, v and the output gate; a convolution over the last four
// tokens mixes q|k|v; the delta rule walks the state; the output is rms-normed, scaled and gated with
// sigmoid(z), which is the one number this family does differently from Qwen3.6 (qwen4_math.hpp).
void Qwen4::gdn(Block& B, int n) {
    lin(B.wqkv, xn_, proj_, n, xq_);
    lin(B.wz, xn_, z_, n, xq_);
    lin(B.beta, xn_, beta_, n, xq_);
    lin(B.alpha, xn_, alpha_, n, xq_);
    // Every call takes the snapshot kernels with a real snapshot bit, so a token's numbers do not depend on
    // whether it sat in a guess window: outside a window the state after its first token goes to scratch.
    float* snap = snap_bits_ ? snap_at_ : gdn_scratch_;
    const unsigned bits = snap_bits_ ? snap_bits_ : 1u;
    if (gdn_fused_ && qwen4::gdn_use_fused(n)) {
        // Few rows (a decode call): one launch instead of four, same arithmetic, and the sigmoid(z) gate is
        // fused in.  The snapshots take the chain's two bases and the real bit, never a null with 0.
        qwen4::gdn_fused(proj_, B.past, fp(B.conv), alpha_, beta_, fp(B.dt), fp(B.a), B.s, z_, fp(B.norm), gated_,
                         s_dim_, v_heads_, k_heads_, n, rms_eps_, st_,
                         snap ? snap + (B.past - state_) : nullptr, snap ? snap + (B.s - state_) : nullptr,
                         rec_n_, bits);
    } else {
        conv4_silu(proj_, B.past, fp(B.conv), qkv_, conv_dim_, n, st_, snap ? snap + (B.past - state_) : nullptr,
                   rec_n_, bits);
        gdn_step(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), B.s, ones_, fp(B.norm), gated_, s_dim_, v_heads_, k_heads_,
                 n, rms_eps_, st_, snap ? snap + (B.s - state_) : nullptr, rec_n_, bits);
        // undo the constant silu(1) gdn_step() applied, then apply the file's sigmoid(z)
        axpy(gated_, 1.f / qwen4::kSiluOne, gated_, n * d_inner_, false, st_);
        mul_sigmoid(gated_, z_, d_inner_, n, d_inner_, false, st_);
    }
    lin(B.wo, gated_, ao_, n);
}

// The full attention block: per-head RMS norm of width 256, partial RoPE on 64, GQA 16/2, scale 1/16, and the
// sigmoid of the interleaved per-head gate on the output.  Below 2051 positions QSA selects the whole causal
// prefix, so this dense path is exact there (R-A-ARCH.md 3.4).
void Qwen4::attn_store(Block& B, int64_t pos, int n) {
    lin(B.wk, xn_, kraw_, n, xq_);
    head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, pos, n, rms_eps_, st_);
    lin(B.wv, xn_, v_, n, xq_);
    const int kv = n_kv_ * head_dim_;
    if (opt_.kv_format == KvFmt::kQ8_0) {
        store_q8(k_, B.k_codes, B.k_scales, kv, pos, n, st_);
        store_q8(v_, B.v_codes, B.v_scales, kv, pos, n, st_);
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        store_q4(k_, B.k_quants, B.k_qscales, kv, pos, n, st_);
        store_q4(v_, B.v_quants, B.v_qscales, kv, pos, n, st_);
    } else {
        store_f16(k_, B.keys, kv, pos, n, st_);
        store_f16(v_, B.vals, kv, pos, n, st_);
    }
}

void Qwen4::attn(Block& B, int64_t pos, int n) {
    lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, pos, n, rms_eps_,
                   st_);
    attn_store(B, pos, n);
    // The indexer runs after the rows are stored: its raw keys are the same input's projection, and a block
    // pools four rows that this call may have just written.  Below 2048 tokens the selection is the whole
    // causal prefix, so the rule keeps the dense path and the indexer is not run (mode 2 forces it for the
    // short-context equivalence A/B).
    const int64_t end = pos + n;
    // Block 40 is dense here: its QSA indexer is deferred (load_drafter() says so).  The trunk's layers are not
    // touched by mtp_dense_, which is only true inside the drafter's calls.
    if (!mtp_dense_ && (end > qwen4::kQsaSparseAbove || qsa_mode_ >= 2)) idx_run(B, pos, n);
    const size_t part = (size_t) chunk_ * n_head_ * opt_.max_context;
    const bool use_mask = !mtp_dense_ && qsa_mode_ != 0 && (qsa_mode_ >= 2 || end > qwen4::kQsaSparseAbove) &&
                          opt_.kv_format == KvFmt::kQ4_0 && B.idx_pool != nullptr && n_head_ % n_kv_ == 0 &&
                          head_dim_ == 256;
    if (use_mask) {
        // The tiled tensor-core kernel, off by default: STRATA_QWEN4_FLASH=1 selects it and attend_mask_q4 stays the
        // control arm.  Both read the same selection and answer within fp16 rounding (qwen4_attend_flash_test).
        static const bool flash_on = [] {
            const char* v = std::getenv("STRATA_QWEN4_FLASH");
            const bool on = v != nullptr && std::atoi(v) == 1;
            if (on) std::fprintf(stderr, "hyper: qwen4exp: tiled flash attention on (STRATA_QWEN4_FLASH=1)\n");
            return on;
        }();
        if (flash_on && qwen4::attend_flash_q4_supported(head_dim_, n_head_, n_kv_)) {
            qwen4::attend_flash_q4(q_, B.k_quants, B.k_qscales, B.v_quants, B.v_qscales, pos, n, head_dim_, n_head_,
                                   n_kv_, attn_scale_, idx_sel_, qwen4::kQsaTopBlocks, idx_tail_, att_, st_);
        } else {
            // The selection rows are written kQsaTopBlocks wide (idx_run), so the mask reads the same stride.  qopt_
            // only limits how many blocks the selector keeps; it never changes the row width.
            qwen4::attend_mask_q4(q_, B.k_quants, B.k_qscales, B.v_quants, B.v_qscales, pos, n, head_dim_, n_head_,
                                  n_kv_, attn_scale_, idx_sel_, qwen4::kQsaTopBlocks, idx_tail_, att_, st_);
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        attend(q_, nullptr, nullptr, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0,
               false, nullptr, 0, 0, Kvq8{}, Kvq8{}, nullptr, part, Kvq4{B.k_quants, B.k_qscales},
               Kvq4{B.v_quants, B.v_qscales});
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        attend(q_, nullptr, nullptr, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0,
               false, nullptr, 0, 0, Kvq8{B.k_codes, B.k_scales}, Kvq8{B.v_codes, B.v_scales}, nullptr, part);
    } else {
        attend(q_, B.keys, B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_);
    }
    mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
    lin(B.wo_attn, att_, ao_, n);
}

// One token's four-stream read, into h0 (the branch input) and b (the inject; null for the final mixer).
// The two matrix products are the unit's lin(); the grouped norm, the SiLU/inject epilogues, the gated mean
// and the write-back are the unit's own kernels (qwen4_hc.cu).
void Qwen4::hc_mix(const float* resid, const Dev& norm, const Dev& down_inject, const Dev& up, float* b,
                   float* h0, int n) {
    const int hc = shape_.hc, e = n_embd_, lr = shape_.hc_lr;
    qwen4::hc_norm(resid, fp(norm), hc_xh_, hc, e, n, rms_eps_, st_);
    lin(down_inject, hc_xh_, hc_u_, n);
    const int stride = down_inject.n_out;
    qwen4::hc_pre(hc_u_, hc_lo_, b, hc, lr, stride, n, st_);
    lin(up, hc_lo_, hc_gate_, n);
    qwen4::hc_mean(hc_gate_, hc_xh_, h0, hc, e, n, st_);
}

void Qwen4::quant_xn(int n) { kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_); }

// The QSA indexer for one attention layer.  Raw keys are stored as they are projected; a block's key is the
// mean of its four raw keys, then norm and rope at the block's position; each query scores every complete
// block with the rectified head sum; the top 512 blocks plus the trailing block are selected per row.  Below
// 2048 tokens every block is complete and selected, so attention stays dense there.
void Qwen4::idx_run(Block& B, int64_t pos, int n) {
    if (qsa_mode_ == 0 || n <= 0 || B.idx_pool == nullptr) return;
    // The dense selection: every row empty and tail 0..-1.  The mask path may already be chosen (mode 2 at any
    // length, mode 3's A/B), so every early return that leaves no sparse selection writes it.
    const auto dense = [&] {
        idx_hsel_.assign((size_t) n * (size_t) qwen4::kQsaTopBlocks, -1);
        idx_htail_.assign((size_t) n * 2, -1);
        qwen4::dense_selection(n, idx_hsel_.data(), qwen4::kQsaTopBlocks, idx_htail_.data());
        ck(cudaMemcpyAsync(idx_sel_, idx_hsel_.data(), (size_t) n * qwen4::kQsaTopBlocks * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 indexer selection");
        ck(cudaMemcpyAsync(idx_tail_, idx_htail_.data(), (size_t) n * 2 * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 indexer tail");
    };
    if (qsa_mode_ == 3) {
        dense();
        return;
    }
    const int dim = shape_.idx_key, heads = shape_.idx_heads;
    const int64_t end = pos + n;
    const int64_t nblk = end / (int64_t) qwen4::kQsaRatio;
    if (nblk <= 0) {
        // Fewer than one complete block: no block was stored or pooled yet, and the tail rule is the whole
        // prefix.  Mode 2 still reads idx_sel_, which the previous call left stale without this.
        dense();
        return;
    }
    const float scale = 1.f / std::sqrt((float) dim);
    const float theta = qwen4::qsa_theta_scale(qwen4::kQsaRopeBase, qwen4::kQsaRotary);
    uint16_t* cache = (uint16_t*) B.idx_pool;

    lin(B.idx_k, xn_, idx_kraw_, n);
    qwen4::qsa_store_raw_f16(idx_kraw_, cache, pos, n, dim, st_);
    const int64_t b0 = pos / (int64_t) qwen4::kQsaRatio;
    const int64_t b1 = end / (int64_t) qwen4::kQsaRatio;
    qwen4::qsa_pool_f16(cache, B.idx_raw_bytes, qwen4::kQsaRatio, qwen4::kQsaRotary, fp(B.idx_kn), theta, b0,
                        (int) (b1 - b0), rms_eps_, st_);
    lin(B.idx_q, xn_, idx_qraw_, n);
    qwen4::qsa_query_f16(idx_qraw_, fp(B.idx_qn), pos, n, theta, rms_eps_, idx_q_, st_);

    const bool device_select = !idx_host_select_ && idx_ws_.ready() && idx_dsel_ != nullptr;
    if (!device_select) {
        if ((int) idx_hscore_.size() < (int) (idx_score_rows_ * nblk))
            idx_hscore_.resize((size_t) (idx_score_rows_ * nblk));
        idx_hsel_.resize((size_t) n * (size_t) qwen4::kQsaTopBlocks);
        idx_htail_.resize((size_t) n * 2);
    }
    const size_t sel_row = (size_t) qwen4::kQsaTopBlocks * sizeof(int32_t);
    for (int r = 0; r < n; r += (int) idx_score_rows_) {
        const int gm = std::min<int>((int) idx_score_rows_, n - r);
        const float* qg = idx_q_ + (size_t) r * (size_t) heads * (size_t) dim;
        qwen4::qsa_score_f16(qg, (const uint16_t*) B.idx_pool + B.idx_raw_bytes / sizeof(uint16_t), idx_score_,
                             (int) nblk, gm, pos + r, (int) nblk, scale, st_);
        if (device_select) {
            // P1: the card selects.  The row buffers are pre-filled with -1, because qsa_select_device writes
            // only block[0..n_block); the 2D copies then take the whole row, ids and -1 padding, into idx_sel_,
            // and the two int64 tails into idx_tail_ (their low int32 is the value the mask reads).
            auto* dsel = (qwen4::QsaSelection*) idx_dsel_;
            ck(cudaMemsetAsync(dsel + r, 0xFF, (size_t) gm * sizeof(qwen4::QsaSelection), cs(st_)),
               "qwen4 indexer selections");
            for (int g = 0; g < gm; ++g) {
                const int64_t at = pos + r + g;
                const int nc = (int) qwen4::qsa_complete_blocks(at);
                qwen4::qsa_select_device(idx_score_ + (size_t) g * (size_t) nblk, nc, at, dsel + (r + g), &idx_ws_,
                                         qwen4::kQsaRatio, qopt_.qsa_top_blocks, st_);
            }
            ck(cudaMemcpy2DAsync(idx_sel_ + (size_t) r * (size_t) qwen4::kQsaTopBlocks, sel_row,
                                 (const char*) (dsel + r) + offsetof(qwen4::QsaSelection, block),
                                 sizeof(qwen4::QsaSelection), sel_row, (size_t) gm, cudaMemcpyDeviceToDevice,
                                 cs(st_)),
               "qwen4 indexer selection");
            ck(cudaMemcpy2DAsync(idx_tail_ + (size_t) r * 2, 2 * sizeof(int32_t),
                                 (const char*) (dsel + r) + offsetof(qwen4::QsaSelection, tail_first),
                                 sizeof(qwen4::QsaSelection), sizeof(int32_t), (size_t) gm, cudaMemcpyDeviceToDevice,
                                 cs(st_)),
               "qwen4 indexer tail first");
            ck(cudaMemcpy2DAsync(idx_tail_ + (size_t) r * 2 + 1, 2 * sizeof(int32_t),
                                 (const char*) (dsel + r) + offsetof(qwen4::QsaSelection, tail_last),
                                 sizeof(qwen4::QsaSelection), sizeof(int32_t), (size_t) gm, cudaMemcpyDeviceToDevice,
                                 cs(st_)),
               "qwen4 indexer tail last");
            continue;
        }
        ck(cudaMemcpyAsync(idx_hscore_.data(), idx_score_, (size_t) gm * (size_t) nblk * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)),
           "qwen4 indexer scores");
        ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer scores");
        for (int g = 0; g < gm; ++g) {
            const int64_t at = pos + r + g;
            const int nc = (int) qwen4::qsa_complete_blocks(at);
            qwen4::QsaSelection sel;
            if (!qwen4::qsa_select(idx_hscore_.data() + (size_t) g * (size_t) nblk, nc, at, &sel,
                                   qwen4::kQsaRatio, qopt_.qsa_top_blocks))
                throw std::runtime_error("qwen4exp: the indexer refused to select for position " + std::to_string(at));
            int32_t* row = idx_hsel_.data() + (size_t) (r + g) * (size_t) qwen4::kQsaTopBlocks;
            for (int i = 0; i < qwen4::kQsaTopBlocks; ++i) row[i] = -1;
            for (int i = 0; i < sel.n_block; ++i) row[i] = sel.block[i];
            idx_htail_[(size_t) (r + g) * 2] = (int32_t) sel.tail_first;
            idx_htail_[(size_t) (r + g) * 2 + 1] = (int32_t) sel.tail_last;
        }
    }
    if (!device_select) {
        ck(cudaMemcpyAsync(idx_sel_, idx_hsel_.data(), (size_t) n * qwen4::kQsaTopBlocks * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 indexer selection");
        ck(cudaMemcpyAsync(idx_tail_, idx_htail_.data(), (size_t) n * 2 * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 indexer tail");
    }
}


// The per-layer embedding, block 1 only.  16 n-gram rows a token are streamed from the shard, decoded on the
// host, projected by ple_key/ple_value, gated per stream, convolved over the last 9 positions and added to all
// four residual streams.  The history and the two predecessors are kept by absolute position in a small ring:
// a window keeps n of its t tokens when the guesses are checked, so the next token must see the history of the
// kept positions and not of the last call.  ple_hist_ stays the session file's copy of the newest rows.
void Qwen4::ple_apply(int n) {
    if (!ple_on_ || n <= 0) return;
    if (tok_ == nullptr) throw std::logic_error("qwen4exp: the PLE block has no token ids for this call");
    const int hc = shape_.hc, e = n_embd_;
    const int nhead = ple_.meta().n_head;
    const size_t hce = (size_t) hc * (size_t) e;
    const size_t hist_f = (size_t) ple_hist_rows_ * hce;
    const size_t ring_bytes = (size_t) kPleRingRows * hce * sizeof(float);
    const int s = bound();
    const int64_t p0 = pos_;
    if ((int) ple_seq_.size() <= s) ple_seq_.resize((size_t) s + 1);
    if ((int) ple_hist_host_.size() <= s) ple_hist_host_.resize((size_t) s + 1);

    // The card holds one sequence's history: save the previous owner's and bring this one's in on a switch.
    if (ple_hist_owner_ >= 0 && ple_hist_owner_ != s && hist_f > 0) {
        std::vector<float>& prev = ple_hist_host_[(size_t) ple_hist_owner_];
        prev.resize(hist_f);
        ck(cudaMemcpy(prev.data(), ple_hist_, hist_f * sizeof(float), cudaMemcpyDeviceToHost), "ple history swap");
    }
    if (ple_hist_owner_ != s) {
        std::vector<float>& h = ple_hist_host_[(size_t) s];
        if (h.size() != hist_f) h.assign(hist_f, 0.f);
        if (hist_f > 0)
            ck(cudaMemcpyAsync(ple_hist_, h.data(), hist_f * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
               "ple history in");
        ple_hist_owner_ = s;
    }

    if ((int) ple_ring_seq_.size() <= s) ple_ring_seq_.resize((size_t) s + 1);
    PleRing& R = ple_ring_seq_[(size_t) s];
    if (R.rows.size() != (size_t) kPleRingRows * hce) {
        R.rows.assign((size_t) kPleRingRows * hce, 0.f);
        R.tag.assign((size_t) kPleRingRows, -1);
        R.tok.assign((size_t) kPleRingRows, -1);
    }
    if (ple_ring_owner_ >= 0 && ple_ring_owner_ != s) {
        PleRing& prev = ple_ring_seq_[(size_t) ple_ring_owner_];
        ck(cudaMemcpy(prev.rows.data(), ple_ring_, ring_bytes, cudaMemcpyDeviceToHost), "ple ring swap");
    }
    if (ple_ring_owner_ != s) {
        ck(cudaMemcpyAsync(ple_ring_, R.rows.data(), ring_bytes, cudaMemcpyHostToDevice, cs(st_)), "ple ring in");
        ple_ring_owner_ = s;
    }

    PleSeq& sh = ple_seq_[(size_t) s];
    // A restored sequence has ple_hist_ for the rows ending at p0-1 but no ring yet: seed it.  A fresh start
    // (p0 0) has nothing to seed.
    const bool ring_knows = p0 > 0 && R.tag[(size_t) ((p0 - 1) % kPleRingRows)] == p0 - 1;
    if (!ring_knows && p0 > 0 && ple_hist_rows_ > 0) {
        for (int i = 0; i < ple_hist_rows_; ++i) {
            const int64_t p = p0 - ple_hist_rows_ + i;
            if (p < 0) continue;
            const size_t slot = (size_t) (p % kPleRingRows);
            ck(cudaMemcpyAsync(ple_ring_ + slot * hce, ple_hist_ + (size_t) i * hce, hce * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "ple ring seed");
            R.tag[slot] = p;
            R.tok[slot] = -1;
        }
        if (sh.pos == p0) {
            const size_t a = (size_t) ((p0 - 2) % kPleRingRows), b = (size_t) ((p0 - 1) % kPleRingRows);
            if (p0 >= 2) R.tok[a] = sh.tok[0];
            R.tok[b] = sh.tok[1];
        }
    }
    const auto ring_row = [&](int64_t p, float* dst) {
        const size_t slot = p >= 0 ? (size_t) (p % kPleRingRows) : 0;
        if (p >= 0 && R.tag[slot] == p)
            ck(cudaMemcpyAsync(dst, ple_ring_ + slot * hce, hce * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
               "ple ring row");
        else
            ck(cudaMemsetAsync(dst, 0, hce * sizeof(float), cs(st_)), "ple ring row");
    };
    const auto ring_put = [&](int64_t p, int32_t token, const float* src) {
        const size_t slot = (size_t) (p % kPleRingRows);
        ck(cudaMemcpyAsync(ple_ring_ + slot * hce, src, hce * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
           "ple ring out");
        R.tag[slot] = p;
        R.tok[slot] = token;
    };
    const auto ring_tok = [&](int64_t p) -> int32_t {
        if (p < 0) return -1;
        const size_t slot = (size_t) (p % kPleRingRows);
        return R.tag[slot] == p ? R.tok[slot] : -1;
    };

    Block& B = blocks_[1];
    // P2: the hash and the gather run a chunk at a time (kPleChunk rows), and ahead() prefetches the next
    // chunk while this one's per-token kernels run.  The kernels themselves stay one token a call, in the same
    // order as before, so a row computed inside a window is still bit-identical to a single-token call.
    const int kChunk = kPleChunk;
    std::vector<uint32_t> rows, next_rows;
    std::vector<float> emb;
    int32_t p1 = ring_tok(p0 - 1), p2 = ring_tok(p0 - 2);
    int t0 = 0;
    int m = std::min(kChunk, n);
    rows.resize((size_t) m * (size_t) nhead);
    for (int r = 0; r < m; ++r) {
        const int32_t tok = tok_[t0 + r];
        ple_.rows_for_context(tok, p1, p2, rows.data() + (size_t) r * (size_t) nhead);
        p2 = p1;
        p1 = tok;
    }
    for (;;) {
        emb.resize((size_t) m * (size_t) ple_in_);
        // A previous ahead() is reaped by this gather, so its reads usually land in the row cache.
        if (!ple_.gather(rows.data(), m * nhead, emb.data()))
            throw std::runtime_error("qwen4exp: the PLE table read failed; the shard holding "
                                     "per_layer_token_embd.weight is not readable");
        // The next chunk's hash, then its prefetch, issued before this chunk's kernels so the reads overlap.
        const int t1 = t0 + m;
        const int m2 = t1 < n ? std::min(kChunk, n - t1) : 0;
        if (m2 > 0) {
            next_rows.resize((size_t) m2 * (size_t) nhead);
            for (int r = 0; r < m2; ++r) {
                const int32_t tok = tok_[t1 + r];
                ple_.rows_for_context(tok, p1, p2, next_rows.data() + (size_t) r * (size_t) nhead);
                p2 = p1;
                p1 = tok;
            }
            (void) ple_.ahead(next_rows.data(), m2 * nhead);   // advisory: gather() reads what it still needs
        }
        ck(cudaMemcpyAsync(ple_emb_, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 ple rows");
        for (int r = 0; r < m; ++r) {
            const int t = t0 + r;
            const float* pe = ple_emb_ + (size_t) r * (size_t) ple_in_;
            lin(B.ple_key, pe, ple_key_, 1);
            lin(B.ple_value, pe, ple_value_, 1);
            qwen4::ple_norm(ple_key_, fp(B.ple_norm_key), ple_keyn_, hc, e, 1, rms_eps_, st_);
            qwen4::ple_norm(r_ + (size_t) t * hce, fp(B.ple_norm_query), ple_qn_, hc, e, 1, rms_eps_, st_);
            qwen4::ple_gate(ple_keyn_, ple_qn_, ple_value_, ple_gated_, hc, e, 1, st_);
            // the conv's history is the ring's rows at the positions before this token, not the last call's
            for (int i = 0; i < ple_hist_rows_; ++i)
                ring_row(p0 + t - ple_hist_rows_ + i, ple_normbuf_ + (size_t) i * hce);
            qwen4::ple_norm(ple_gated_, fp(B.ple_norm_conv), ple_normbuf_ + hist_f, hc, e, 1, rms_eps_, st_);
            qwen4::ple_conv(ple_normbuf_, fp(B.ple_conv), ple_conv_, hc, e, kPleTaps, shape_.ple_ngram, 1,
                            ple_hist_rows_, st_);
            qwen4::ple_add(r_ + (size_t) t * hce, ple_gated_, ple_conv_, hc, e, 1, st_);
            ring_put(p0 + t, tok_[t], ple_normbuf_ + hist_f);
        }
        if (m2 == 0) break;
        rows.swap(next_rows);
        t0 = t1;
        m = m2;
    }
    // The session file's copy: the newest rows by position, so a saved state at a window's end is the kept one.
    for (int i = 0; i < ple_hist_rows_; ++i) ring_row(p0 + n - ple_hist_rows_ + i, ple_hist_ + (size_t) i * hce);
    sh.pos = p0 + n;
    sh.tok[0] = ring_tok(p0 + n - 2);
    sh.tok[1] = ring_tok(p0 + n - 1);

    // The streaming proof the owner can read: bytes the device gave per token over this window.
    ple_tokens_ += (uint64_t) n;
    const uint64_t read = ple_.stats().bytes_read;
    if (ple_tokens_ >= 64 || n > 1) {
        const uint64_t got = read - ple_bytes_before_;
        std::fprintf(stderr,
                     "hyper: qwen4exp: PLE io: %llu tokens, %llu bytes read, %.0f B/token, %llu page reads, "
                     "%llu hits, %llu misses\n",
                     (unsigned long long) ple_tokens_, (unsigned long long) got,
                     ple_tokens_ ? (double) got / (double) ple_tokens_ : 0.0,
                     (unsigned long long) ple_.stats().page_reads, (unsigned long long) ple_.stats().cache_hits,
                     (unsigned long long) ple_.stats().cache_misses);
        ple_bytes_before_ = read;
        ple_tokens_ = 0;
    }
}


// A layer from its input to its router's copy.  Two hyper-connection modules replace the attention and FFN
// norms: read the four streams to the branch input, run the branch, add b*h back to every stream, then the
// same read for the MoE.
void Qwen4::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    // The per-layer embedding sits at the top of block 1, before its delta-net sublayer: it reads the
    // four-stream residual and adds its result to all four streams.
    if (il == 1 && ple_on_) ple_apply(n);
    hc_mix(r_, L.attn_norm, B.hc_attn_down_inject, B.hc_attn_up, hc_b_attn_, xn_, n);
    quant_xn(n);
    dbg("attn_in", il, xn_, n_embd_);
    if (B.gdn) {
        gdn(B, n);
    } else {
        attn(B, pos_, n);
    }
    dbg("attn", il, ao_, n_embd_);
    qwen4::hc_combine(r_, ao_, hc_b_attn_, shape_.hc, n_embd_, n, st_);
    hc_mix(r_, L.ffn_norm, B.hc_ffn_down_inject, B.hc_ffn_up, hc_b_ffn_, xn_, n);
    quant_xn(n);
    dbg("ffn_in", il, xn_, n_embd_);
    if (!batched(L, n)) moe_router(L, n);
}

void Qwen4::layer_tail(Layer&, int, int n) {
    qwen4::hc_combine(r_, fo_, hc_b_ffn_, shape_.hc, n_embd_, n, st_);
}

// The final mixer: the same gated mean, no inject and no write-back, over the four streams of r_.  There is
// no output_norm; this is the model's last norm.
void Qwen4::output_rows(int first, int rows, float* h) {
    const size_t hce = (size_t) shape_.hc * (size_t) n_embd_;
    const float* resid = r_ + (size_t) first * hce;
    // The drafter conditions on the trunk residual before this mixer, not on its output, so keep those rows.
    if (mtp_h_ != nullptr && rows > 0) {
        ck(cudaMemcpyAsync(mtp_h_ + (size_t) first * hce, resid, (size_t) rows * hce * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)),
           "qwen4 mtp residual");
        mtp_rows_ = first + rows;
    }
    hc_mix(resid, out_norm_, output_hc_down_, output_hc_up_, nullptr, h, rows);
}

// A softmax over every expert's score, the n_used likeliest, their weights made to sum to one: ggml's MoE
// graph, as Qwen3.6's unit does it.  The one-pass form is in qwen4::route_experts() so a host test can hold it
// to the repeated search it replaces (ties, and the 6.103515625e-5 sum floor).
void Qwen4::route(int, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    qwen4::route_experts(logits, n_expert_, n_used_, ids, w, probs);
}

// The shared expert, times the sigmoid of its own gate.
void Qwen4::moe_shared(const Layer& L, int il, int n) {
    lin(L.sh_gate, xn_, g_, n, xq_);
    lin(L.sh_up, xn_, u_, n, xq_);
    swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
    lin(L.sh_down, h_, fo_, n);
    lin(blocks_[(size_t) il].sh_gate_inp, xn_, sg_, n);
    mul_sigmoid(fo_, sg_, n_embd_, n, 1, true, st_);
}

// Block 40's input for n rows.  The token embedding goes through enorm; the trunk's four-stream residual goes
// through hnorm (one gamma a stream); the two sit side by side and nextn.eh_proj turns each concatenation into
// one 2048-wide stream.  Chunked so the concatenation buffer is kMtpChunk rows, not a call's.
void Qwen4::mtp_input(const int32_t* tokens, int64_t base_row, int n, const float* h4, bool store_only) {
    if (n <= 0) return;
    Block& B = blocks_[(size_t) n_layer_];
    const int e = n_embd_, hc = shape_.hc;
    const size_t hce = (size_t) hc * (size_t) e;
    if (!B.nextn_eh_proj.p) throw std::logic_error("qwen4exp: block 40's nextn tensors are not loaded");
    if (mtp_hr_ == nullptr) throw std::logic_error("qwen4exp: the drafter's pinned input is not allocated");
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    }
    for (int off = 0; off < n; off += kMtpChunk) {
        const int m = std::min(kMtpChunk, n - off);
        // The previous chunk or draft() call may still be reading this pinned buffer: wait before overwriting it.
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
        for (int r = 0; r < m; ++r) input(tokens[off + r], base_row + off + r, mtp_hr_ + (size_t) r * e);
        copy2(mtp_hr_, mtp_cur_, m * e, nullptr, nullptr, 0, st_);
        ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
        rms_norm(mtp_cur_, fp(B.nextn_enorm), mtp_en_, e, m, rms_eps_, st_, e);
        qwen4::hc_norm(h4 + (size_t) off * hce, fp(B.nextn_hnorm), mtp_hn_, hc, e, m, rms_eps_, st_);
        qwen4::mtp_pack(mtp_en_, mtp_hn_, mtp_cat_, e, hc, m, st_);
        lin(B.nextn_eh_proj, mtp_cat_, mtp_x_, m * hc);
        if (!store_only) continue;
        // The prefix a later guess attends: the row's key and value, from the block's own attn read.
        hc_mix(mtp_x_, B.hc_attn_norm, B.hc_attn_down_inject, B.hc_attn_up, hc_b_attn_, xn_, m);
        quant_xn(m);
        attn_store(B, base_row + off, m);
    }
}

// The rows block 40 keeps for tokens [first, n) of a call that has run.  The base's version conditions on the
// final mixer's 2048-wide output; block 40 needs the trunk's four-stream residual, kept by output_rows().
void Qwen4::draft_rows(const int32_t* tokens, int first, int n) {
    const size_t e = (size_t) n_embd_;
    const size_t hce = (size_t) shape_.hc * e;
    if (block_layer_ && first < n && mtp_h_ != nullptr && first < mtp_rows_) {
        const int rows = std::min(n, mtp_rows_) - first;
        mtp_input(tokens + first, pos_ + first, rows, mtp_h_ + (size_t) first * hce, true);
    }
    // A rejected guess's residual was not kept, so it must not seed the next round's first guess.
    mtp_rows_ = std::min(mtp_rows_, n);
    copy2(hn_ + (size_t) n * e, hn_, (int) e, nullptr, nullptr, 0, st_);
    ahead_pos_ = -1;
}

// One token through block 40 at pos() + i, its guess picked from the shared output head.  The first guess
// conditions on the trunk residual the last call left; the guesses after it condition on the block's own
// four-stream state, as the base's single-stream path conditions on its own output.
void Qwen4::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    const int e = n_embd_, hc = shape_.hc;
    const size_t hce = (size_t) hc * (size_t) e;
    if (mtp_x_ == nullptr || mtp_own_ == nullptr)
        throw std::logic_error("qwen4exp: draft_step was called without the drafter's scratch (--no-draft?)");
    const int64_t pos = pos_ + i;
    const float* h4 = nullptr;
    if (i == 0) {
        if (mtp_rows_ <= 0) throw std::logic_error("qwen4exp: the draft block has no trunk residual to read");
        h4 = mtp_h_ + (size_t) (mtp_rows_ - 1) * hce;
    } else {
        h4 = mtp_own_;
    }
    mtp_input(&token, pos, 1, h4, false);
    hc_mix(mtp_x_, B.hc_attn_norm, B.hc_attn_down_inject, B.hc_attn_up, hc_b_attn_, xn_, 1);
    quant_xn(1);
    mtp_dense_ = true;
    attn(B, pos, 1);
    mtp_dense_ = false;
    qwen4::hc_combine(mtp_x_, ao_, hc_b_attn_, hc, e, 1, st_);
    hc_mix(mtp_x_, B.hc_ffn_norm, B.hc_ffn_down_inject, B.hc_ffn_up, hc_b_ffn_, xn_, 1);    quant_xn(1);
    if (!batched(L, 1)) moe_router(L, 1);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, 1);
    tok_ = nullptr;   // a guess's row has no token of the sequence
    // A guessed row must not teach the shared expert policy: hold it for this MoE call only.
    struct PolicyHold {
        bool& hold;
        bool was;
        ~PolicyHold() { hold = was; }
    } policy_hold{spec_hold_, spec_hold_};
    spec_hold_ = true;
    const bool expert_added = moe(L, n_layer_, 1);
    spec_hold_ = policy_hold.was;
    if (expert_added) moe_add(1);
    qwen4::hc_combine(mtp_x_, fo_, hc_b_ffn_, hc, e, 1, st_);
    // The block's own head mixer (nextn.hc_head_*), no inject: the analogue of the trunk's final mixer.
    hc_mix(mtp_x_, B.nextn_hc_norm, B.nextn_hc_down, B.nextn_hc_up, nullptr, xn_, 1);
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    lin(head, xn_, logits_, 1);
    finish_logits(logits_, 1);
    // The block's four-stream state for the next guess of this round.
    ck(cudaMemcpyAsync(mtp_own_, mtp_x_, hce * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
       "qwen4 mtp state");
}

// The batch path (--batch-mtp) feeds every row through block_attend().  The refusal is now at load_geometry();
// this stays as the guard for any path that reaches it anyway.
void Qwen4::block_attend(int64_t, int) {
    throw std::runtime_error(qwen4::batch_mtp_problem(true));
}

}  // namespace strata::poly
