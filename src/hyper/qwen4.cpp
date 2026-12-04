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

#include "qwen4_hc.hpp"
#include "qwen4_math.hpp"
#include "qwen4_ple_block.hpp"
#include "qwen4_attend_mask.hpp"
#include "qwen4_qsa.hpp"

#include "runtime.hpp"
#include "strata/hyper/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::poly {
namespace {

[[noreturn]] void not_ported(int phase) {
    throw std::runtime_error("qwen4exp: forward pass is not ported yet (phase " + std::to_string(phase) + ")");
}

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

void Qwen4::begin_pass() {
    // the base calls this at the start of each of the two load passes, once layers_ is sized
    blocks_.assign(layers_.size(), Block{});
    n_gdn_ = n_attn_ = 0;
}

void Qwen4::load_geometry() {
    // The MTP drafter is phase 8.  Until it lands the draft block is not loaded and no guess is made, so the
    // engine runs the 40-block trunk alone; --draft cannot turn it on behind this.
    if (opt_.draft || opt_.window != 1) {
        std::fprintf(stderr, "hyper: qwen4exp: the MTP drafter is phase 8; running the trunk without a guess\n");
        opt_.draft = false;
        opt_.window = 1;
    }
    load_shape();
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
        if (!ple_.open(gg_->paths()[(size_t) where.first], m, qwen4::kPleDefaultCacheBytes, err)) throw std::runtime_error(err);
        ple_on_ = true;
        ple_dim_ = m.head_dim;
        ple_in_ = m.n_head * m.head_dim;
        ple_hist_rows_ = (kPleTaps - 1) * shape_.ple_ngram;
        std::fprintf(stderr,
                     "hyper: qwen4exp: PLE table streamed from %s: %lld rows x %d values, %s, %lld B a row "
                     "(%d heads), cache %zu MiB, never mapped\n",
                     gg_->paths()[(size_t) where.first].c_str(), (long long) m.rows, m.head_dim,
                     qwen4::ple_type_name(m.type), (long long) m.stride(), m.n_head, ple_.cache_bytes() >> 20);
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

    // The final mix's projections are global tensors, loaded once from block 0's visit.
    if (il == 0) {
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

// Block 40's nextn tensors are loaded by load_layer(); the base hook only checks the block's shape.
void Qwen4::load_drafter() { check_draft_block(); }

void Qwen4::check_draft_block() {
    if (blocks_[(size_t) n_layer_].gdn)
        throw std::runtime_error("qwen4exp: block 40 must be the MTP block with full attention, not a gated delta "
                                 "net block; --no-draft loads the model without it");
}

size_t Qwen4::recurrent_floats() const {
    return size_t(n_gdn_) * (size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_);
}

int Qwen4::widest() const { return std::max(conv_dim_, n_head_ * head_dim_); }

void Qwen4::alloc_caches() {
    if (opt_.kv_format != KvFmt::kQ4_0 && opt_.kv_format != KvFmt::kQ8_0 && opt_.kv_format != KvFmt::kFp16)
        throw std::runtime_error("Qwen4's KV cache is q4_0 by default; --kv q8_0 or --kv fp16 are the only other "
                                 "formats, and this run asked for neither");
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t row_bytes =
            2 * ((size_t) n_kv_ * head_dim_ / 2 + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
        std::fprintf(stderr, "hyper: q4_0 KV cache: %zu bytes a row, %zu bytes a token in %d attention layers\n",
                     row_bytes, row_bytes * (size_t) n_attn_, n_attn_);
    }

    const size_t past_n = size_t(3) * conv_dim_, s_n = size_t(v_heads_) * s_dim_ * s_dim_;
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
        if (arena_) {
            if (ple_hist_rows_ > 0)
                ck(cudaMemsetAsync(ple_hist_, 0, (size_t) ple_hist_rows_ * hce * sizeof(float), cs(st_)),
                   "qwen4 ple history");
        }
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
    if (opt_.kv_format == KvFmt::kQ8_0)
        return (size_t) n_attn_ * 2 *
               ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    if (opt_.kv_format == KvFmt::kQ4_0)
        return (size_t) n_attn_ * 2 *
               ((size_t) n_kv_ * head_dim_ / 2 + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    return (size_t) n_attn_ * 2 * n_kv_ * head_dim_ * sizeof(uint16_t);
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
}

// The gated delta net.  One projection gives q, k, v and the output gate; a convolution over the last four
// tokens mixes q|k|v; the delta rule walks the state; the output is rms-normed, scaled and gated with
// sigmoid(z), which is the one number this family does differently from Qwen3.6 (qwen4_math.hpp).
void Qwen4::gdn(Block& B, int n) {
    lin(B.wqkv, xn_, proj_, n, xq_);
    lin(B.wz, xn_, z_, n, xq_);
    lin(B.beta, xn_, beta_, n, xq_);
    lin(B.alpha, xn_, alpha_, n, xq_);
    conv4_silu(proj_, B.past, fp(B.conv), qkv_, conv_dim_, n, st_, nullptr, rec_n_, 0u);
    gdn_step(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), B.s, ones_, fp(B.norm), gated_, s_dim_, v_heads_, k_heads_, n,
             rms_eps_, st_, nullptr, rec_n_, 0u);
    // undo the constant silu(1) gdn_step() applied, then apply the file's sigmoid(z)
    axpy(gated_, 1.f / qwen4::kSiluOne, gated_, n * d_inner_, false, st_);
    mul_sigmoid(gated_, z_, d_inner_, n, d_inner_, false, st_);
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
    if (end > 2048 || qsa_mode_ >= 2) idx_run(B, pos, n);
    const size_t part = (size_t) chunk_ * n_head_ * opt_.max_context;
    const bool use_mask = qsa_mode_ != 0 && (qsa_mode_ >= 2 || end > 2048) && opt_.kv_format == KvFmt::kQ4_0 &&
                          B.idx_pool != nullptr && n_head_ % n_kv_ == 0 && head_dim_ == 256;    if (use_mask) {
        qwen4::attend_mask_q4(q_, B.k_quants, B.k_qscales, B.v_quants, B.v_qscales, pos, n, head_dim_, n_head_, n_kv_,
                              attn_scale_, idx_sel_, qwen4::kQsaTopBlocks, idx_tail_, att_, st_);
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
    if (qsa_mode_ == 3) {
        // The mask kernel's own dense mode: every row's selection is empty, so it attends the whole causal
        // prefix.  This is the numeric A/B of attend_mask_q4() against attend().
        idx_hsel_.assign((size_t) n * (size_t) qwen4::kQsaTopBlocks, -1);
        idx_htail_.assign((size_t) n * 2, -1);
        for (int r = 0; r < n; ++r) idx_htail_[(size_t) r * 2] = 0;
        ck(cudaMemcpyAsync(idx_sel_, idx_hsel_.data(), (size_t) n * qwen4::kQsaTopBlocks * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 indexer selection");
        ck(cudaMemcpyAsync(idx_tail_, idx_htail_.data(), (size_t) n * 2 * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 indexer tail");
        return;
    }
    const int dim = shape_.idx_key, heads = shape_.idx_heads;
    const int64_t end = pos + n;
    const int64_t nblk = end / (int64_t) qwen4::kQsaRatio;
    if (nblk <= 0) return;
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

    if ((int) idx_hscore_.size() < (int) (idx_score_rows_ * nblk)) idx_hscore_.resize((size_t) (idx_score_rows_ * nblk));
    idx_hsel_.resize((size_t) n * (size_t) qwen4::kQsaTopBlocks);
    idx_htail_.resize((size_t) n * 2);
    for (int r = 0; r < n; r += (int) idx_score_rows_) {
        const int gm = std::min<int>((int) idx_score_rows_, n - r);
        const float* qg = idx_q_ + (size_t) r * (size_t) heads * (size_t) dim;
        qwen4::qsa_score_f16(qg, (const uint16_t*) B.idx_pool + B.idx_raw_bytes / sizeof(uint16_t), idx_score_,
                             (int) nblk, gm, pos + r, (int) nblk, scale, st_);
        ck(cudaMemcpyAsync(idx_hscore_.data(), idx_score_, (size_t) gm * (size_t) nblk * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)),
           "qwen4 indexer scores");
        ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer scores");
        for (int g = 0; g < gm; ++g) {
            const int64_t at = pos + r + g;
            const int nc = (int) qwen4::qsa_complete_blocks(at);
            qwen4::QsaSelection sel;
            if (!qwen4::qsa_select(idx_hscore_.data() + (size_t) g * (size_t) nblk, nc, at, &sel))
                throw std::runtime_error("qwen4exp: the indexer refused to select for position " + std::to_string(at));
            int32_t* row = idx_hsel_.data() + (size_t) (r + g) * (size_t) qwen4::kQsaTopBlocks;
            for (int i = 0; i < qwen4::kQsaTopBlocks; ++i) row[i] = -1;
            for (int i = 0; i < sel.n_block; ++i) row[i] = sel.block[i];
            idx_htail_[(size_t) (r + g) * 2] = (int32_t) sel.tail_first;
            idx_htail_[(size_t) (r + g) * 2 + 1] = (int32_t) sel.tail_last;
        }
    }
    ck(cudaMemcpyAsync(idx_sel_, idx_hsel_.data(), (size_t) n * qwen4::kQsaTopBlocks * sizeof(int32_t),
                       cudaMemcpyHostToDevice, cs(st_)),
       "qwen4 indexer selection");
    ck(cudaMemcpyAsync(idx_tail_, idx_htail_.data(), (size_t) n * 2 * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
       "qwen4 indexer tail");
}


// The per-layer embedding, block 1 only.  16 n-gram rows a token are streamed from the shard, decoded on the
// host, projected by ple_key/ple_value, gated per stream, convolved over the last 9 positions and added to all
// four residual streams.  The rows are gathered a chunk of tokens at a time; the conv's history lives between
// calls so a decode step sees the sequence, not the call.
void Qwen4::ple_apply(int n) {
    if (!ple_on_ || n <= 0) return;
    if (tok_ == nullptr) throw std::logic_error("qwen4exp: the PLE block has no token ids for this call");
    const int hc = shape_.hc, e = n_embd_;
    const int nhead = ple_.meta().n_head;
    const size_t hce = (size_t) hc * (size_t) e;
    const size_t hist_f = (size_t) ple_hist_rows_ * hce;
    const int s = bound();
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

    PleSeq& sh = ple_seq_[(size_t) s];
    // A position that is not the one the history ends at cannot be threaded: both predecessors are absent.
    int32_t p1 = sh.pos == pos_ ? sh.tok[1] : -1;
    int32_t p2 = sh.pos == pos_ ? sh.tok[0] : -1;

    Block& B = blocks_[1];
    std::vector<uint32_t> rows;
    std::vector<float> emb;
    for (int t0 = 0; t0 < n; t0 += kPleChunk) {
        const int m = std::min<int>(kPleChunk, n - t0);
        rows.resize((size_t) m * (size_t) nhead);
        emb.resize((size_t) m * (size_t) ple_in_);
        for (int r = 0; r < m; ++r) {
            const int32_t tok = tok_[t0 + r];
            ple_.rows_for_context(tok, p1, p2, rows.data() + (size_t) r * (size_t) nhead);
            p2 = p1;
            p1 = tok;
        }
        if (!ple_.gather(rows.data(), m * nhead, emb.data()))
            throw std::runtime_error("qwen4exp: the PLE table read failed; the shard holding "
                                     "per_layer_token_embd.weight is not readable");
        ck(cudaMemcpyAsync(ple_emb_, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 ple rows");
        lin(B.ple_key, ple_emb_, ple_key_, m);
        lin(B.ple_value, ple_emb_, ple_value_, m);
        qwen4::ple_norm(ple_key_, fp(B.ple_norm_key), ple_keyn_, hc, e, m, rms_eps_, st_);
        qwen4::ple_norm(r_ + (size_t) t0 * hce, fp(B.ple_norm_query), ple_qn_, hc, e, m, rms_eps_, st_);
        qwen4::ple_gate(ple_keyn_, ple_qn_, ple_value_, ple_gated_, hc, e, m, st_);
        if (hist_f > 0)
            ck(cudaMemcpyAsync(ple_normbuf_, ple_hist_, hist_f * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
               "qwen4 ple history");
        qwen4::ple_norm(ple_gated_, fp(B.ple_norm_conv), ple_normbuf_ + hist_f, hc, e, m, rms_eps_, st_);
        qwen4::ple_conv(ple_normbuf_, fp(B.ple_conv), ple_conv_, hc, e, kPleTaps, shape_.ple_ngram, m,
                        ple_hist_rows_, st_);
        qwen4::ple_add(r_ + (size_t) t0 * hce, ple_gated_, ple_conv_, hc, e, m, st_);
        if (hist_f > 0) {
            const size_t keep_from = (size_t) m;
            ck(cudaMemcpyAsync(ple_hist_, ple_normbuf_ + keep_from * hce, hist_f * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "qwen4 ple history out");
        }
    }
    sh.pos = pos_ + n;
    sh.tok[0] = p2;
    sh.tok[1] = p1;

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
    const float* resid = r_ + (size_t) first * shape_.hc * n_embd_;
    hc_mix(resid, out_norm_, output_hc_down_, output_hc_up_, nullptr, h, rows);
}

// A softmax over every expert's score, the n_used likeliest, their weights made to sum to one: ggml's MoE
// graph, as Qwen3.6's unit does it.  Ties keep the lower expert first.
void Qwen4::route(int, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    float mx = logits[0];
    for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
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
    const float denom = std::max(sum, 6.103515625e-5f);
    for (int k = 0; k < n_used_; ++k) w[k] /= denom;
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

// Block 40 is the MTP block: phase 8.
void Qwen4::block_attend(int64_t, int) { not_ported(8); }
void Qwen4::block_rows(int64_t, int) { not_ported(8); }
void Qwen4::draft_step(int32_t, int) { not_ported(8); }

}  // namespace strata::poly
