// src/hyper/arch/qwen4/model/qwen4.cpp - Qwen4-35B-A3B: geometry, the real tensor load, the caches, and the dense trunk.
//
// Every tensor name and shape here comes from RAW/plan/qwen4-2026-12-04/FACTS.md, read from the owner's
// Unsloth UD-Q4_K_M file.  This is not the 2560-wide variant under include/hyper/kernels/, and
// none of its constants or kernels are used here (owner decision 2026-12-04).
//
// The trunk is 40 blocks: 30 gated delta nets and 10 dense attention blocks.  Each block's MoE is the same
// math and runs through the base's router, expert cache and shared expert unchanged.  The four
// hyper-connection streams are the unit's own read/write (qwen4_hc.hpp); block 40 (MTP) is not part of the
// trunk and the draft is off until phase 8.
#include "qwen4.hpp"

#include "core/geometry.hpp"
#include "kernels/gdn_mma.hpp"
#include "gdn/qwen4_gdn.hpp"
#include "hyper_connections/qwen4_hc.hpp"
#include "hyper_connections/qwen4_hc2.hpp"
#include "qwen4_math.hpp"
#include "qwen4_meta.hpp"
#include "drafter/qwen4_mtp.hpp"
#include "experts/qwen4_shexp.hpp"
#include "ple/qwen4_ple.hpp"
#include "ple/qwen4_ple_block.hpp"
#include "attention/qwen4_attend_mask.hpp"
#include "attention/qwen4_attend_flash.hpp"
#include "attention/qwen4_qsa.hpp"
#include "qwen4_profile.hpp"

#include "runtime/runtime.hpp"
#include "kernels/kernels.hpp"
#include "kernels/native_mmvq.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace hyper {
namespace {

using qwen4::Profile;
using qwen4::Stage;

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

// The attention's scores, as the scratch buffer sizes them: the score buffer is chunk_ rows wide, and
// a launch asks dense_row_chunk() how many of those rows it needs for this call's positions.
constexpr size_t kScoreFloats = size_t(16) << 20;

// The GDN convolution width this engine is compiled for: 2 * 16 key heads * 128 state + 32 value heads * 128.
// core/geometry.hpp already holds it; the static_assert proves the two spellings are one number, and the
// loader's compare below still refuses a file whose own ssm keys sum to any other width (the refusal, not the
// number, is what protects a non-conforming file).
constexpr int kConvDim = (int) hyper::core::kCompiledGeometry.ssm_conv_channels;
static_assert(kConvDim == 2 * 16 * 128 + 4096, "core/geometry.hpp's GDN convolution width is not this port's");

}  // namespace

Qwen4::~Qwen4() { qwen4::qsa_select_workspace_destroy(&idx_ws_); }

void Qwen4::begin_pass() {
    // the base calls this at the start of each of the two load passes, once layers_ is sized
    blocks_.assign(layers_.size(), Block{});
    n_gdn_ = n_attn_ = 0;
}

void Qwen4::load_geometry() {
    // Block 40's attention takes n rows now (block_attend), so --batch-mtp is no longer refused.  The engine's
    // batch draft hook (draft_rows_of) still feeds the single-stream nextn input, and the recurrent trunk has no
    // per-row snapshot for keep_step, so no guess is batched end to end yet.  Say so once instead of letting the
    // flag look active.  batch_mtp_problem() stays as the single gate a later hook can fill in.
    if (const std::string why = qwen4::batch_mtp_problem(opt_.batch_mtp); !why.empty())
        throw std::runtime_error(why);
    if (opt_.batch_mtp)
        std::fprintf(stderr, "hyper: qwen4exp: --batch-mtp accepted; block 40 attends a batch, but the engine's "
                             "batch draft hook still runs the single-stream drafter, so no guess is batched yet\n");
    // Block 40 is the MTP drafter.  --no-draft leaves it alone; otherwise the unit guesses with it.  The guess
    // depth is the engine's usual --window (4 for a recurrent model, so three guesses a round) and --mtp-guesses.
    load_shape();   // sets n_layer_ = block_count - nextn, and draft_ when block 40 carries its nextn tensors
    auto get = [&](const char* key) { return gg_->get(key); };
    std::string err;
    if (!read_qwen4_shape(get, shape_, err)) throw std::runtime_error(err);
    // The file's declared length bounds the run: asking for more is refused by name, both numbers given.
    if (const std::string over = qwen4_meta::context_refusal(shape_.context_length, opt_.max_context); !over.empty())
        throw std::runtime_error("qwen4exp: " + over);
    // A file with no nextn block already printed its one line in load_shape() (plan_nextn); the rest say why the
    // drafter is not running when the file does carry a block or the run turned it off.
    if (draft_) {
        std::fprintf(stderr, "hyper: qwen4exp: MTP drafter on: block 40 dense attention, up to 3 guesses a round "
                             "(--mtp-guesses/--window)\n");
    } else if (!opt_.draft) {
        std::fprintf(stderr, "hyper: qwen4exp: the MTP drafter is off (--no-draft); the trunk runs alone\n");
    } else if (shape_.n_nextn != 0) {
        std::fprintf(stderr, "hyper: qwen4exp: the file's nextn block cannot be the drafter; running the trunk "
                             "without a guess\n");
    }

    n_head_ = shape_.n_head;
    n_kv_ = shape_.n_kv;
    head_dim_ = shape_.head_dim;
    n_rot_ = shape_.n_rot;
    s_dim_ = shape_.ssm_state;
    k_heads_ = shape_.ssm_groups;
    v_heads_ = shape_.ssm_rank;
    d_inner_ = shape_.ssm_inner;
    conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_;
    if (conv_dim_ != kConvDim)
        throw std::runtime_error("qwen4exp: ssm.conv_kernel shape is not the 8192-wide GDN convolution this port "
                                 "expects");
    if (n_embd_ != shape_.n_embd || n_layer_ != shape_.n_layer)
        throw std::runtime_error("qwen4exp: block_count - nextn_predict_layers is not 40, this port expects 40 "
                                 "trunk blocks");
    theta_scale_ = std::pow(shape_.freq_base, -2.f / (float) n_rot_);
    attn_scale_ = 1.f / std::sqrt((float) head_dim_);
    // ggml's IMROPE gives rotary pair j the axis (j % sections) % 3, and `sections` is the SUM of
    // rope.dimension_sections, 11+11+10+0 = 32, not the first one.  Qwen3.6 sets the same sum (qwen35.cpp,
    // "covered").  With 11 the axis would cycle every 11 pairs and a picture's line and column would turn at
    // the wrong angles.
    sections_ = 0;
    for (int sec : shape_.rope_sections) sections_ += sec;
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
        const char* mb = std::getenv("HYPER_QWEN4_PLE_CACHE_MB");
        if (mb != nullptr) {
            const long long v = std::atoll(mb);
            if (v > 0) qopt_.ple_cache_bytes = (size_t) v << 20;
        }
        const char* top = std::getenv("HYPER_QWEN4_QSA_TOP");
        if (top != nullptr) {
            const int v = std::atoi(top);
            if (v != 0) {   // 0 asks for the published default, as it always did
                if (const std::string why = qwen4::top_blocks_problem(v, qwen4::kQsaTopBlocks, qwen4::kQsaRatio);
                    !why.empty())
                    throw std::runtime_error(why);
                qopt_.qsa_top_blocks = v;
            }
        }
        // The indexer cache's storage: q4_0 by default, q8_0 and f16 still selectable.  A Qwen4 knob, so it is
        // seeded here from the unit's own environment and never reaches another arch.
        const char* idf = std::getenv("HYPER_QWEN4_IDX_KV");
        if (idf != nullptr && idf[0] != '\0') {
            const std::string f(idf);
            if (f == "q4_0") qopt_.idx_fmt = qwen4::QsaCacheFmt::kQ4_0;
            else if (f == "q8_0") qopt_.idx_fmt = qwen4::QsaCacheFmt::kQ8_0;
            else if (f == "f16" || f == "fp16") qopt_.idx_fmt = qwen4::QsaCacheFmt::kF16;
            else
                throw std::runtime_error("qwen4exp: --idx-kv is q4_0, q8_0 or f16; this run asked for " + f);
        }
        // P2's control arm: 0 runs the block one token a call again, for a same-binary A/B.
        const char* plb = std::getenv("HYPER_QWEN4_PLE_BATCH");
        ple_batch_ = !(plb != nullptr && std::atoi(plb) == 0);
        if (!ple_batch_)
            std::fprintf(stderr, "hyper: qwen4exp: PLE block one token a call (HYPER_QWEN4_PLE_BATCH=0)\n");
        // set_options() may have supplied the value: it is held to the same rule.
        if (const std::string why =
                qwen4::top_blocks_problem(qopt_.qsa_top_blocks, qwen4::kQsaTopBlocks, qwen4::kQsaRatio);
            !why.empty())
            throw std::runtime_error(why);
        const char* gdn = std::getenv("HYPER_QWEN4_GDN");
        if (gdn != nullptr) gdn_fused_ = std::atoi(gdn) != 0;
#ifdef HYPER_GDN_MMA_KERNELS
        // The chunked prefill the rest of the tree uses, when this card and shape fit it.  Decode calls and calls
        // that need a snapshot stay on the chain; HYPER_GDN_MMA=0 is the same-binary control arm.
        const char* mma = std::getenv("HYPER_GDN_MMA");
        const bool mma_asked = mma == nullptr || std::atoi(mma) != 0;
        gdn_mma_ready_ = mma_asked && kernels::gdn_mma_available(s_dim_, v_heads_, k_heads_);
        if (gdn_mma_ready_) {
            std::fprintf(stderr, "hyper: qwen4exp: GDN prefill through the chunked MMA (HYPER_GDN_MMA=0 the chain)\n");
        } else if (mma_asked) {
            // Asked for, offered by neither the shape nor the card: the prefill keeps the chain.  Said out loud so a
            // missing "through the chunked MMA" line is not mistaken for a chain that ran because it was faster.
            std::fprintf(stderr, "hyper: qwen4exp: chunked GDN MMA is not offered for this shape on this card; "
                                 "prefill uses the chain\n");
        }
#endif
        // P1's control arm: 0 selects on the host again (the old D2H + sort path), for a same-binary A/B.
        const char* sel = std::getenv("HYPER_QWEN4_QSA_SELECT");
        idx_host_select_ = sel != nullptr && std::atoi(sel) == 0;
        if (idx_host_select_) std::fprintf(stderr, "hyper: qwen4exp: QSA selection on the host (HYPER_QWEN4_QSA_SELECT=0)\n");
    }

    // The QSA indexer: 1 uses the mask above 2048 tokens (the rule), 2 forces it at any length (the
    // short-context equivalence A/B), 0 never runs it (the dense reference).
    {
        const char* v = std::getenv("HYPER_QWEN4_QSA");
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
        // A rollback for an A/B on one binary: HYPER_QWEN4_PLE=0 runs block 1 without the per-layer embedding.
        const char* off = std::getenv("HYPER_QWEN4_PLE");
        if (off != nullptr && off[0] == '0') {
            ple_on_ = false;
            std::fprintf(stderr, "hyper: qwen4exp: PLE disabled by HYPER_QWEN4_PLE=0\n");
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
    // The attention's launches read the position from the card (Engine::at_): the rope, the KV store of every
    // format, the decode attention and the QSA indexer all take it, so one recording is replayed for every later
    // token.  A gated delta net's launches are the same every token.  Block 1 stays out: its PLE n-gram rows come
    // from the token ids of the call, which a replay would not see.  qwen4_replay.hpp holds the rule and why the
    // QSA modes 2 and 3 (host-side A/B arms) cannot be captured.  A host-only selector (no workspace, or
    // HYPER_QWEN4_QSA_SELECT=0) clears the flag again in assign_scratch().
    // HYPER_QWEN4_REPLAY=0 is the control arm: every layer runs its launches eagerly, as it did before the change.
    static const bool replay_on = [] {
        const char* v = std::getenv("HYPER_QWEN4_REPLAY");
        return v == nullptr || std::atoi(v) != 0;
    }();
    L.fixed = replay_on && qwen4::layer_replays(B.gdn, il, qsa_mode_, ple_on_);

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
    // The hook runs on every card of a layer split, but block 40 is loaded and run only on the card that ends
    // the model: runs() gives block 40 to that card alone, the same condition load_layer() loads its nextn
    // tensors and out_norm_ under.  A card below it has an empty block 40, so nothing here may inspect it.
    if (!runs(n_layer_)) return;
    // The first load pass only counts bytes: no tensor has a place on the card yet, so its presence cannot be
    // checked there.  dense_ is the arena the second pass fills.
    if (dense_ == nullptr) return;
    check_draft_block();
    std::fprintf(stderr, "hyper: qwen4exp: drafter block 40: QSA attention (HYPER_QWEN4_MTP_QSA=0 keeps it dense), "
                         "MoE top %d, nextn.hc_head mixer\n",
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
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t row_bytes =
            2 * ((size_t) n_kv_ * head_dim_ / 2 + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
        std::fprintf(stderr, "hyper: q4_0 KV cache: %zu bytes a row, %zu bytes a token in %d attention layers\n",
                     row_bytes, row_bytes * (size_t) n_attn_, n_attn_);
    }

    const size_t past_n = size_t(3) * conv_dim_, s_n = size_t(v_heads_) * s_dim_ * s_dim_;
    // Every GDN call passes a snapshot bit, even outside a window: with bits 0 the kernels take another path
    // and a token computed in a window is not bit-identical to the same token computed alone.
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
        const int ratio = shape_.compress_at(il) > 0 ? shape_.compress_at(il) : 4;
        B.idx_pool_rows = (opt_.max_context + ratio - 1) / ratio + 1;
        // The indexer cache in the selected format: quant bytes then the dim/32 half scales a key.  q4_0 is
        // 72 bytes a 128-key, 11.5 MiB a layer at 131072, against f16's 256 bytes and 40 MiB.
        const qwen4::QsaCacheLayout lay =
            qwen4::qsa_cache_layout_fmt(opt_.max_context, ratio, qopt_.idx_fmt);
        B.idx_raw_bytes = lay.raw_bytes;
        B.idx_pool = (uint8_t*) seq_alloc(lay.total_bytes, "qwen4 indexer cache");
        std::fprintf(stderr, "hyper: qwen4exp: indexer cache layer %d: %.1f MiB (%lld raw + %lld pooled), %s\n",
                     il, (double) lay.total_bytes / (1024.0 * 1024.0), (long long) lay.raw_bytes,
                     (long long) lay.pooled_bytes, qwen4::qsa_cache_fmt_name(qopt_.idx_fmt));
    }
    // A picture's rows turn at the grid's positions: three axis values a row on the card, and the host twin.
    // Text alone never uploads one.  The buffer is 12 bytes a read row, 1.5 MiB at the shipped context.  The
    // guard keeps a later alloc_caches() (a second sequence's, or a re-bound one) from allocating it twice.
    if (h_axes_.size() < (size_t) read_rows_ * 3) h_axes_.resize((size_t) read_rows_ * 3);
    if (axes_rows_ < (size_t) read_rows_) {
        axes_ = (int32_t*) dmalloc((size_t) read_rows_ * 3 * sizeof(int32_t), "a read's rotary positions");
        axes_rows_ = (size_t) read_rows_;
    }
}

// One arena.  A layer is a gated delta net or an attention block, never both, so the attention's buffers lie
// over the delta net's; each family's own buffers within the arena do not overlap.
// The indexer's score buffer: 16 MiB of floats, independent of the context, because the group size is derived
// from each call's own block count and group * blocks never exceeds this.  File-local so no header changes.
static constexpr int64_t kIdxScoreCap = 4ll << 20;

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
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * (size_t) opt_.max_context), 1,
                                      std::max<size_t>(1, R));
    score_ = fbuf((size_t) chunk_ * n_head_ * opt_.max_context);
    sg_ = fbuf(R);
    // The PLE block's scratch, one chunk of rows at a time: the gathered rows, the key/value projections, the
    // two norms, the gate, the conv and its history.  Nothing here holds the table.  The gathered rows have two
    // slots, so the next chunk's upload is issued beside the current chunk's kernels; the pinned host twin of
    // those slots is allocated once, the way mtp_hr_ is, and goes back with host_allocs_.
    if (ple_on_) {
        const size_t chunk = (size_t) kPleChunk, hce = (size_t) shape_.hc * (size_t) n_embd_;
        ple_emb_ = fbuf(2 * chunk * (size_t) ple_in_);
        if (ple_pin_[0] == nullptr) {
            const size_t pin = chunk * (size_t) ple_in_ * sizeof(float);
            ple_pin_[0] = (float*) hmalloc(pin, "qwen4 ple rows a");
            ple_pin_[1] = (float*) hmalloc(pin, "qwen4 ple rows b");
        }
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
        // The score group is sized from the call's own block count in idx_run(), not from the maximum context:
        // a 16k call has 4k blocks and can score 1024 rows a launch instead of 128, eight times fewer launches.
        // The buffer is the cap, so any call's group fits: group * blocks <= cap by construction.
        idx_score_rows_ = std::clamp<int64_t>(kIdxScoreCap / std::max<int64_t>(1, nblk), 1, (int64_t) rows_);
        idx_score_ = fbuf((size_t) kIdxScoreCap);
        idx_sel_ = (int32_t*) fbuf(R64 * (size_t) qwen4::kQsaTopBlocks);
        idx_tail_ = (int32_t*) fbuf(2 * R64);
        // The split sparse-attention partials, one slice a SM, sized for the widest call this unit serves.  It
        // comes from the same arena, so a captured graph always has its buffer.
        flash_scratch_bytes_ = qwen4::attend_flash_q4_split_scratch((int) R64, n_head_, n_kv_, head_dim_);
        flash_scratch_ = flash_scratch_bytes_ != 0
                             ? (void*) fbuf((flash_scratch_bytes_ + sizeof(float) - 1) / sizeof(float))
                             : nullptr;
        // P1's device results: one QsaSelection a row, and the selector's workspace sized for this context.
        // fbuf() counts the bytes in the first (measuring) pass and points into the arena in the second.
        idx_dsel_ = (uint8_t*) fbuf(((size_t) R64 * sizeof(qwen4::QsaSelection) + sizeof(float) - 1) / sizeof(float));
    }
    if (arena_ && !idx_host_select_ && !idx_ws_.ready()) {
        const int max_blocks = (int) (opt_.max_context / qwen4::kQsaRatio) + 2;
        if (!qwen4::qsa_select_workspace_init(&idx_ws_, max_blocks, st_)) {
            idx_host_select_ = true;   // no VRAM for the workspace: keep the host selector, never a stale one
            std::fprintf(stderr, "hyper: qwen4exp: no VRAM for the QSA selection workspace; selecting on the host\n");
        } else if (!qwen4::qsa_select_rows_prepare(idx_ws_.max_blocks)) {
            // The row selector works without this (it allocates on its first call), but that first call may be a
            // recorded one, and a graph capture cannot allocate.  Said out loud so a capture failure is not a
            // mystery; the engine still runs, eagerly for the attention layers when the host selector is used.
            std::fprintf(stderr, "hyper: qwen4exp: could not pre-allocate the QSA row selector scratch\n");
        }
    }
    if (idx_host_select_) {
        // The host selector copies the scores down and syncs, which a captured graph cannot do: an attention layer
        // runs eagerly then, exactly as it did before its launches were made replayable.
        for (size_t il = 0; il < blocks_.size(); ++il)
            if (!blocks_[il].gdn) layers_[il].fixed = false;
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
    const qwen4::IndexerRows idx = qwen4::indexer_rows_bytes(qwen4::qsa_key_bytes(shape_.idx_key, qopt_.idx_fmt));
    size_t kv = 0;
    if (opt_.kv_format == KvFmt::kQ8_0)
        kv = (size_t) n_attn_ * 2 *
             ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    else if (opt_.kv_format == KvFmt::kQ4_0)
        kv = (size_t) n_attn_ * 2 *
             ((size_t) n_kv_ * head_dim_ / 2 + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    else
        kv = (size_t) n_attn_ * 2 * n_kv_ * head_dim_ * sizeof(uint16_t);
    // Every used indexer pool is saved, block 40's included when its own QSA runs: a restored drafter that
    // scores another conversation's keys loses its acceptance.
    int idx_layers = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (qwen4::indexer_layer_saved(il, n_layer_, B.idx_pool != nullptr, B.idx_raw_bytes != 0,
                                       qwen4::mtp_qsa_enabled()))
            ++idx_layers;
    }
    // The indexer rows are saved beside the KV rows.  Their size is part of the row stride, so an older state
    // file whose header still carries the KV-only stride fails Conversations::read_start()'s row_bytes check
    // and is refused, never read as this layout.
    return (size_t) qwen4::indexer_state_row_bytes((int64_t) kv, idx_layers, idx);
}

uint8_t* Qwen4::save_indexer_rows(int64_t first, int64_t n, uint8_t* dst) const {
    const qwen4::IndexerRows g = qwen4::indexer_rows_bytes(qwen4::qsa_key_bytes(shape_.idx_key, qopt_.idx_fmt));
    if (n <= 0) return dst;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!qwen4::indexer_layer_saved(il, n_layer_, B.idx_pool != nullptr, B.idx_raw_bytes != 0,
                                        qwen4::mtp_qsa_enabled()))
            continue;
        const int ratio = shape_.compress_at(il) > 0 ? shape_.compress_at(il) : qwen4::kQsaRatio;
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
    const qwen4::IndexerRows g = qwen4::indexer_rows_bytes(qwen4::qsa_key_bytes(shape_.idx_key, qopt_.idx_fmt));
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!qwen4::indexer_layer_saved(il, n_layer_, B.idx_pool != nullptr, B.idx_raw_bytes != 0,
                                        qwen4::mtp_qsa_enabled()))
            continue;
        const int ratio = shape_.compress_at(il) > 0 ? shape_.compress_at(il) : qwen4::kQsaRatio;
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
// sigmoid(z), which is the one number this family does differently (qwen4_math.hpp).
void Qwen4::gdn(Block& B, int n) {
    lin(B.wqkv, xn_, proj_, n, xq_);
    lin(B.wz, xn_, z_, n, xq_);
    // beta and alpha are the two row ranges of ssm_beta_alpha and read the same token's Q8_1 image.  One
    // several-matrix launch computes both where the format allows (a launch a block, ~30 a token); the two
    // projections otherwise.  A scaled view or a row count above the slot list falls back unchanged.
    const bool ba_one = B.beta.scale == 1.0f && B.alpha.scale == 1.0f && B.beta.type == B.alpha.type &&
                        B.beta.n_in == B.alpha.n_in &&
                        qwen4::gdn_project_beta_alpha((int) B.beta.type, B.beta.p, B.alpha.p, xq_, beta_, alpha_, n,
                                                      B.beta.n_in, v_heads_, st_);
    if (!ba_one) {
        lin(B.beta, xn_, beta_, n, xq_);
        lin(B.alpha, xn_, alpha_, n, xq_);
    }
    // A snapshot is a side write: it cannot change s, past or out, so outside a guess window it is skipped
    // instead of written to scratch that nothing reads (2 MiB of state write a block, 30 blocks a token).
    float* snap = snap_bits_ ? snap_at_ : nullptr;
    const unsigned bits = snap_bits_;
    if (gdn_fused_ && qwen4::gdn_use_fused(n)) {
        // Few rows (a decode call): one launch instead of four, same arithmetic, and the sigmoid(z) gate is
        // fused in.  The snapshots take the chain's two bases and the real bit, never a null with 0.
        qwen4::gdn_fused(proj_, B.past, fp(B.conv), alpha_, beta_, fp(B.dt), fp(B.a), B.s, z_, fp(B.norm), gated_,
                         s_dim_, v_heads_, k_heads_, n, rms_eps_, st_,
                         snap ? snap + (B.past - state_) : nullptr, snap ? snap + (B.s - state_) : nullptr,
                         rec_n_, bits);
    } else {
        // A prompt call that asks for no snapshot can take the chunked MMA: it normalizes q/k, folds the gates
        // and runs the recurrence over the whole call, instead of the row-at-a-time state kernel.  Snapshots and
        // decode stay on the chain, which is what the snapshot bit exists for.
        bool mma = false;
#ifdef HYPER_GDN_MMA_KERNELS
        mma = gdn_mma_ready_ && snap_bits_ == 0 && !recording_ && n >= 64;
#endif
        conv4_silu(proj_, B.past, fp(B.conv), qkv_, conv_dim_, n, st_, snap ? snap + (B.past - state_) : nullptr,
                   rec_n_, mma ? 0u : bits);
        bool done = false;
#ifdef HYPER_GDN_MMA_KERNELS
        if (mma)
            done = gdn_mma_step(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), B.s, ones_, fp(B.norm), gated_, s_dim_,
                                v_heads_, k_heads_, n, rms_eps_, st_, false);
#endif
        (void) done;
        if (!done)
            gdn_step(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), B.s, ones_, fp(B.norm), gated_, s_dim_, v_heads_,
                     k_heads_, n, rms_eps_, st_, snap ? snap + (B.s - state_) : nullptr, rec_n_, bits);
        // undo the constant silu(1) gdn_step() applied, then apply the file's sigmoid(z)
        axpy(gated_, 1.f / qwen4::kSiluOne, gated_, n * d_inner_, false, st_);
        mul_sigmoid(gated_, z_, d_inner_, n, d_inner_, false, st_);
    }
    lin(B.wo, gated_, ao_, n);
}

// A row's rotary position on the three axes, as llama.cpp's mtmd counts a picture: text has the same value on
// all three and counts up past the positions the pictures before it did not take; a picture's rows share the
// position the picture starts at on the first axis and add their line and column on the other two.
void Qwen4::mrope_rebuild() const {
    if (mrope_set_ == images_set_) return;
    mrope_im_.clear();
    mrope_im_.reserve(images_.size());
    for (const Image& im : images_) mrope_im_.push_back({im.at, im.n, std::max(1, im.nx)});
    mrope_set_ = images_set_;
}

void Qwen4::turn_of(int64_t row, int32_t* thw) const {
    mrope_rebuild();
    qwen4::mrope_axes(mrope_im_.data(), (int) mrope_im_.size(), row, thw);
}

int64_t Qwen4::turn(int64_t row) const {
    int32_t thw[3];
    turn_of(row, thw);
    return thw[0];
}

// A read's rows, pictures among them: every row's position on the three axes, built once and uploaded once, so
// each call of each layer only points into it.  A read without a picture's row uploads nothing and leaves the
// call path exactly as it was.
void Qwen4::read_axes(int64_t pos, int n) {
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos;
    });
    if (!pictures) return;
    if (n > read_rows_) throw std::logic_error("read_axes: a read's rotary positions overflow their buffer");
    if (h_axes_.size() < (size_t) n * 3) h_axes_.resize((size_t) n * 3);
    for (int t = 0; t < n; ++t) turn_of(pos + t, h_axes_.data() + (size_t) t * 3);
    // the launches that read the positions of the call before this one have to be through
    ck(cudaStreamSynchronize(cs(st_)), "rotary positions");
    // a plain copy: the source is pageable and rewritten by the next call, so no staged async copy of it
    ck(cudaMemcpy(axes_, h_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
       "rotary positions");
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
const int32_t* Qwen4::turns(int64_t pos, int n, int64_t* first) {
    // A read primed the whole window (read_axes()): every call of every layer only points into it, with no
    // rebuild and no synchronise.  The call cache must still hold that map; a later eval() that rebuilt it
    // leaves axes_pos_ or axes_n_ off the window.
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
        if (h_axes_.size() < (size_t) n * 3) h_axes_.resize((size_t) n * 3);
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

// The id the PLE n-gram hashes at a row.  A picture's rows carry negative ids (main's take_pictures()), and the
// hash must see the image token they stand in for: that is also what makes a picture cheap here, because every
// interior row of one picture then names the same 16 table rows.
int32_t Qwen4::ple_id(int64_t row, int32_t tok) const {
    if (tok >= 0 || images_.empty()) return tok;
    return qwen4::ple_token_for(tok, image_at(row) != nullptr, shape_.ple_image);
}

// The full attention block: per-head RMS norm of width 256, partial RoPE on 64, GQA 16/2, scale 1/16, and the
// sigmoid of the interleaved per-head gate on the output.  Below 2051 positions QSA selects the whole causal
// prefix, so this dense path is exact there (R-A-ARCH.md 3.4).
void Qwen4::attn_store(Block& B, int64_t pos, int n) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    attn_store(B, pos, n, axes, first);
}

void Qwen4::attn_store(Block& B, int64_t pos, int n, const int32_t* axes, int64_t first) {
    // A recorded launch reads the rows' place from the card (at_), so a replayed graph stores at the token it is
    // replayed for and not at the one it was recorded at.
    const long long* at = recording_ ? at_ : nullptr;
    lin(B.wk, xn_, kraw_, n, xq_);
    // --kv-rotate: K leaves head_norm_rope already in the orthonormal Hadamard basis (its own fused pass), so
    // the store writes it as it lies.  V is projected plain and the store's fused pass rotates it on the way
    // into the cache, once, with no pass over v_ of its own.  The stores see the same floats either way, so
    // q4_0, q8_0 and fp16 all keep their own layout.
    const int vrot = opt_.kv_rotate ? head_dim_ : 0;
    head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_, st_,
                   nullptr, axes, sections_, at, opt_.kv_rotate);
    lin(B.wv, xn_, v_, n, xq_);
    const int kv = n_kv_ * head_dim_;
    if (opt_.kv_format == KvFmt::kQ8_0) {
        if (at) {
            store_q8_at(k_, B.k_codes, B.k_scales, kv, at, n, 0, st_);
            store_q8_at(v_, B.v_codes, B.v_scales, kv, at, n, 0, st_, vrot);
        } else {
            store_q8(k_, B.k_codes, B.k_scales, kv, pos, n, st_);
            store_q8(v_, B.v_codes, B.v_scales, kv, pos, n, st_, vrot);
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        if (at) {
            store_q4_at(k_, B.k_quants, B.k_qscales, kv, at, n, 0, st_);
            store_q4_at(v_, B.v_quants, B.v_qscales, kv, at, n, 0, st_, vrot);
        } else {
            store_q4(k_, B.k_quants, B.k_qscales, kv, pos, n, st_);
            store_q4(v_, B.v_quants, B.v_qscales, kv, pos, n, st_, vrot);
        }
    } else if (at) {
        store_f16_at(k_, B.keys, kv, at, n, 0, st_);
        store_f16_at(v_, B.vals, kv, at, n, 0, st_, vrot);
    } else {
        store_f16(k_, B.keys, kv, pos, n, st_);
        store_f16(v_, B.vals, kv, pos, n, st_, vrot);
    }
}

void Qwen4::attn(Block& B, int64_t pos, int n) {
    // A recorded launch reads every position from the card (at_), never from the host's pos: the graph is replayed
    // for the tokens that follow and a baked-in position would store and attend at the wrong row.
    const long long* at = recording_ ? at_ : nullptr;
    // A picture's rows turn at the positions of its grid (turns()).  Text alone counts up from pos, so first ==
    // pos and axes is null, and every launch below reads exactly the numbers it read before.
    int64_t first = pos;
    const int32_t* axes = turns(pos, n, &first);
    {
        Profile::Dev dev(Stage::AttnStore, st_, n);
        lin(B.wq, xn_, qg_, n, xq_);
        head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n,
                       rms_eps_, st_, nullptr, axes, sections_, at, opt_.kv_rotate);
        attn_store(B, pos, n, axes, first);
    }
    // The indexer runs after the rows are stored: its raw keys are the same input's projection, and a block
    // pools four rows that this call may have just written.  Below 2048 tokens the selection is the whole
    // causal prefix, so the rule keeps the dense path and the indexer is not run (mode 2 forces it for the
    // short-context equivalence A/B).
    const int64_t end = pos + n;
    // Block 40 is a QSA layer like the trunk's: above kQsaSparseAbove it selects the indexer's top blocks, which
    // is the layer it was trained as.  HYPER_QWEN4_MTP_QSA=0 keeps the drafter dense over the whole prefix, the
    // arm it ran before 2026-12-05.  Every other layer sees mtp_dense_ false and is unaffected.
    // Store and pool the indexer keys on every call that runs the indexer, not only once the selection is
    // sparse.  These used to live inside idx_run(), which itself only runs above kQsaSparseAbove, so a prompt
    // shorter than 2048 never wrote pooled blocks 0..511; at the crossing the first sparse score read the
    // uninitialised pool.  Pooling a partial block is a no-op (b0 == b1).
    if (qsa_mode_ != 0 && n > 0 && B.idx_pool != nullptr) {
        {
            Profile::Dev dev(Stage::IdxStore, st_, n);
            idx_store_keys(B, pos, n);
        }
        {
            Profile::Dev dev(Stage::IdxPool, st_, n);
            idx_pool(B, pos, n);
        }
    }
    const bool sparse = qwen4::qsa_selection_runs(mtp_dense_, end, qsa_mode_, B.idx_pool != nullptr,
                                                  qwen4::mtp_qsa_enabled());
    if (sparse) {
        Profile::Dev dev(Stage::Idx, st_, n);
        idx_run(B, pos, n);
    }
    const size_t part = (size_t) chunk_ * n_head_ * opt_.max_context;
    // The mask kernel's two shape guards are pinned at load, so they are not re-tested here: read_qwen4_shape
    // refuses attention.head_count != 16 and attention.head_count_kv != 2 (model/qwen4_layout.hpp, the two
    // expect() calls right before "attention.key_length"), hence 16 % 2 == 0, and it refuses
    // attention.key_length != 256, hence head_dim == 256.  Those refusals are the guarantee; this comparison
    // only needs to know whether the sparse selection ran.
    const bool use_mask = sparse;
    if (use_mask) {
        Profile::Dev dev(Stage::Sparse, st_, n);
        // The tiled tensor-core kernel is the default.  HYPER_QWEN4_FLASH=0 selects the older
        // position-at-a-time mask kernel as the control arm.  Both read the same selection and
        // answer within fp16 rounding (qwen4_attend_flash_test).  Every KV format has both arms.
        static const bool flash_on = [] {
            const char* v = std::getenv("HYPER_QWEN4_FLASH");
            const bool on = v == nullptr || std::atoi(v) != 0;
            std::fprintf(stderr, "hyper: qwen4exp: sparse attention kernel: %s\n",
                         on ? "tiled flash (HYPER_QWEN4_FLASH=0 for the mask kernel)"
                            : "mask (HYPER_QWEN4_FLASH=0)");
            return on;
        }();
        // The split arm cuts the selected blocks over the card's SMs and merges the partials: the one-launch
        // kernel runs two blocks for a decode row, which is a latency measurement, not a bandwidth one.
        // Measured 2026-12-06: rows 1, 16 heads, 2 KV heads, 512 selected blocks.  HYPER_QWEN4_FLASH_SPLIT=0
        // is the same-binary control arm.
        static const bool split_on = [] {
            const char* v = std::getenv("HYPER_QWEN4_FLASH_SPLIT");
            return !(v != nullptr && std::atoi(v) == 0);
        }();
        const bool mma = flash_on && qwen4::attend_flash_q4_supported(head_dim_, n_head_, n_kv_);
        const size_t need = mma ? qwen4::attend_flash_q4_split_scratch(n, n_head_, n_kv_, head_dim_) : 0;
        const bool split = mma && split_on && need > 0 && need <= flash_scratch_bytes_ && flash_scratch_ != nullptr;
        // One of the two calls, never an early return: the gate and the output projection below are this
        // function's remainder and they run for every arm.  (A return here skipped both, and the text was
        // garbage at every context above the sparse threshold.)
        if (opt_.kv_format == KvFmt::kQ4_0) {
            if (mma && split) {
                qwen4::attend_flash_q4_split(q_, B.k_quants, B.k_qscales, B.v_quants, B.v_qscales, pos, n,
                                             head_dim_, n_head_, n_kv_, attn_scale_, idx_sel_,
                                             qwen4::kQsaTopBlocks, idx_tail_, att_, flash_scratch_, st_, at);
            } else if (mma) {
                qwen4::attend_flash_q4(q_, B.k_quants, B.k_qscales, B.v_quants, B.v_qscales, pos, n, head_dim_,
                                       n_head_, n_kv_, attn_scale_, idx_sel_, qwen4::kQsaTopBlocks, idx_tail_, att_,
                                       st_, at);
            } else {
                // The selection rows are written kQsaTopBlocks wide (idx_run), so the mask reads the same stride.
                // qopt_ only limits how many blocks the selector keeps; it never changes the row width.
                qwen4::attend_mask_q4(q_, B.k_quants, B.k_qscales, B.v_quants, B.v_qscales, pos, n, head_dim_,
                                      n_head_, n_kv_, attn_scale_, idx_sel_, qwen4::kQsaTopBlocks, idx_tail_, att_,
                                      st_, at);
            }
        } else if (opt_.kv_format == KvFmt::kQ8_0) {
            if (mma && split) {
                qwen4::attend_flash_q8_split(q_, B.k_codes, B.k_scales, B.v_codes, B.v_scales, pos, n, head_dim_,
                                             n_head_, n_kv_, attn_scale_, idx_sel_, qwen4::kQsaTopBlocks, idx_tail_,
                                             att_, flash_scratch_, st_, at);
            } else if (mma) {
                qwen4::attend_flash_q8(q_, B.k_codes, B.k_scales, B.v_codes, B.v_scales, pos, n, head_dim_, n_head_,
                                       n_kv_, attn_scale_, idx_sel_, qwen4::kQsaTopBlocks, idx_tail_, att_, st_, at);
            } else {
                qwen4::attend_mask_q8(q_, B.k_codes, B.k_scales, B.v_codes, B.v_scales, pos, n, head_dim_, n_head_,
                                      n_kv_, attn_scale_, idx_sel_, qwen4::kQsaTopBlocks, idx_tail_, att_, st_, at);
            }
        } else {
            if (mma && split) {
                qwen4::attend_flash_f16_split(q_, B.keys, B.vals, pos, n, head_dim_, n_head_, n_kv_, attn_scale_,
                                              idx_sel_, qwen4::kQsaTopBlocks, idx_tail_, att_, flash_scratch_, st_,
                                              at);
            } else if (mma) {
                qwen4::attend_flash_f16(q_, B.keys, B.vals, pos, n, head_dim_, n_head_, n_kv_, attn_scale_, idx_sel_,
                                        qwen4::kQsaTopBlocks, idx_tail_, att_, st_, at);
            } else {
                qwen4::attend_mask_f16(q_, B.keys, B.vals, pos, n, head_dim_, n_head_, n_kv_, attn_scale_, idx_sel_,
                                       qwen4::kQsaTopBlocks, idx_tail_, att_, st_, at);
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        Profile::Dev dev(Stage::Sparse, st_, n);
        attend(q_, nullptr, nullptr, pos, n, score_,
               std::min(chunk_, qwen4::dense_row_chunk(n_head_, (long long) opt_.max_context, pos, n,
                                                       (long long) kScoreFloats, chunk_)),
               att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false, at, at ? room(n) : 0, 0, Kvq8{},
               Kvq8{}, nullptr, part, Kvq4{B.k_quants, B.k_qscales}, Kvq4{B.v_quants, B.v_qscales});
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        Profile::Dev dev(Stage::Sparse, st_, n);
        attend(q_, nullptr, nullptr, pos, n, score_,
               std::min(chunk_, qwen4::dense_row_chunk(n_head_, (long long) opt_.max_context, pos, n,
                                                       (long long) kScoreFloats, chunk_)),
               att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false, at, at ? room(n) : 0, 0,
               Kvq8{B.k_codes, B.k_scales}, Kvq8{B.v_codes, B.v_scales}, nullptr, part);
    } else {
        Profile::Dev dev(Stage::Sparse, st_, n);
        attend(q_, B.keys, B.vals, pos, n, score_,
               std::min(chunk_, qwen4::dense_row_chunk(n_head_, (long long) opt_.max_context, pos, n,
                                                       (long long) kScoreFloats, chunk_)),
               att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false, at, at ? room(n) : 0);
    }
    {
        Profile::Dev dev(Stage::Gate, st_, n);
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_, opt_.kv_rotate);
        lin(B.wo_attn, att_, ao_, n);
    }
}

// One token's four-stream read, into h0 (the branch input) and b (the inject; null for the final mixer).
// The two matrix products are the unit's lin(); the grouped norm, the SiLU/inject epilogues, the gated mean
// and the write-back are the unit's own kernels (qwen4_hc.cu).
void Qwen4::hc_mix(const float* resid, const Dev& norm, const Dev& down_inject, const Dev& up, float* b,
                   float* h0, int n, void* h0_q8, const float* xh_in) {
    const int hc = shape_.hc, e = n_embd_, lr = shape_.hc_lr;
    // The gated mean and h0's Q8_1 image in one launch: a call that hands its branch input to a product saves the
    // separate quantize, which is one launch a read at every row count.
    const bool q8_h0 = h0_q8 != nullptr && e % 32 == 0;
    // HYPER_HC_MEAN_Q8=0 is the control arm: the gated mean, then the separate image.  It is also the fallback
    // whenever the fused form is off, so the branch product always has its image.
    static const bool mean_q8_on = [] {
        const char* v = std::getenv("HYPER_HC_MEAN_Q8");
        return !(v != nullptr && std::atoi(v) == 0);
    }();
    auto mean = [&](const float* xh) {
        if (q8_h0 && mean_q8_on) {
            qwen4::hc_mean_q8(hc_gate_, xh, h0, h0_q8, hc, e, n, st_);
        } else {
            qwen4::hc_mean(hc_gate_, xh, h0, hc, e, n, st_);
            if (q8_h0) kernels::native_quantize_q8_1(h0, h0_q8, e * n, 1, st_);
        }
    };
    constexpr uint32_t kGgmlQ8_0 = 8;
    const int stride = down_inject.n_out;
    // The whole read in two launches (qwen4_hc2.cu): norm, down and inject, then up, the gated mean and an optional
    // write-back.  It holds bit parity with the five calls below on the shape it serves.  MEASURED 2026-12-06: it
    // is SLOWER than the five calls here (36.8 t/s against 46.7 on mode A), because its first launch recomputes the
    // grouped norm in every group and its second is eight blocks wide.  It stays as the base for the next attempt
    // and is off by default; HYPER_QWEN4_HC2=1 runs it.
    static const bool hc2_on = [] {
        const char* v = std::getenv("HYPER_QWEN4_HC2");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (hc2_on && xh_in == nullptr && qwen4::hc2_matches(hc, e, lr) && down_inject.type == kGgmlQ8_0 &&
        up.type == kGgmlQ8_0 && down_inject.n_in == hc * e && down_inject.n_out == lr + hc && up.n_in == lr &&
        up.n_out == hc * e && qwen4::hc_read_fused2(resid, fp(norm), down_inject.p, up.p, hc_xh_, hc_lo_, b, h0, hc,
                                                    e, lr + hc, n, rms_eps_, st_, nullptr, nullptr, nullptr)) {
        // The image the branch product reads: the same bytes the ordinary path's quantize would leave.
        if (q8_h0) kernels::native_quantize_q8_1(h0, h0_q8, e * n, 1, st_);
        return;
    }
    // A caller that already ran the norm and wrote its image (hc_combine_norm_q8) skips this read's norm launch:
    // the down product reads the image it left in xq_, so the chain is down, pre, up, mean.
    if (xh_in != nullptr) {
        lin(down_inject, xh_in, hc_u_, n, xq_);
        if (qwen4::hc_pre_q8(hc_u_, hc_lo_, b, q8_, hc, lr, stride, n, st_)) {
            lin(up, hc_lo_, hc_gate_, n, q8_);
            mean(xh_in);
            return;
        }
        qwen4::hc_pre(hc_u_, hc_lo_, b, hc, lr, stride, n, st_);
        lin(up, hc_lo_, hc_gate_, n);
        mean(xh_in);
        return;
    }
    // A decode window's rows: both products are GEMVs, so the norm, the down product with its epilogues and the
    // up product folded into the gated mean run as hc_read_fused (qwen4_hc.cu): three launches, each tiled over
    // its output rows, against the five calls.  The five-call path stays for a prompt batch, where the products
    // are GEMMs and the card's tiles win.
    // The five-call path is the default: its two products are the decode MMVQ kernel.  The fused read was measured
    // at 1.25 ms a call for three rows as a single block a row, the window's largest cost, 10x the five calls; it
    // now tiles its output rows across the SMs, and HYPER_HC_FUSED=1 is still the control arm that measures it.
    static const bool hc_fused = [] {
        const char* v = std::getenv("HYPER_HC_FUSED");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    if (hc_fused && !q8_h0 && n <= kHcFusedRows && down_inject.type == kGgmlQ8_0 && up.type == kGgmlQ8_0 &&
        down_inject.n_in == hc * e && down_inject.n_out == lr + hc && up.n_in == lr && up.n_out == hc * e) {
        qwen4::hc_read_fused(resid, fp(norm), down_inject.p, up.p, hc_xh_, hc_lo_, b, h0, hc, e, lr + hc, n,
                             rms_eps_, st_);
        return;
    }
    // The fast read: the grouped norm and the SiLU/inject epilogue each write the Q8_1 activation image too, so
    // the two products lose their separate quantize launch.  Same bytes, same kernels' outputs; a window's rows
    // only.  A prompt chunk (n >= kHcPromptRows) must not take it: its product quantizes into the MMQ image and
    // never reads the Q8_1 one (engine.cpp, lin_raw's mmq branch), so the fusion would be a dead write and save
    // no launch.  HYPER_QWEN4_HC_FAST=0 is the control arm.  The bound lives in hc_read_fused_q8() so the host
    // launch plan and this branch cannot drift.
    if (qwen4::hc_read_fused_q8(n) && qwen4::hc_fast_enabled() && qwen4::hc_norm_q8(resid, fp(norm), hc_xh_, q8_,
                                                                                  hc, e, n, rms_eps_, st_)) {
        lin(down_inject, hc_xh_, hc_u_, n, q8_);
        if (qwen4::hc_pre_q8(hc_u_, hc_lo_, b, q8_, hc, lr, stride, n, st_)) {
            lin(up, hc_lo_, hc_gate_, n, q8_);
            mean(hc_xh_);
            return;
        }
        qwen4::hc_pre(hc_u_, hc_lo_, b, hc, lr, stride, n, st_);   // hc_pre_q8 wrote nothing
        lin(up, hc_lo_, hc_gate_, n);
        mean(hc_xh_);
        return;
    }
    qwen4::hc_norm(resid, fp(norm), hc_xh_, hc, e, n, rms_eps_, st_);
    lin(down_inject, hc_xh_, hc_u_, n);
    qwen4::hc_pre(hc_u_, hc_lo_, b, hc, lr, stride, n, st_);
    lin(up, hc_lo_, hc_gate_, n);
    mean(hc_xh_);
}

void Qwen4::quant_xn(int n) { kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_); }

// The QSA indexer for one attention layer.  Raw keys are stored as they are projected; a block's key is the
// mean of its four raw keys, then norm and rope at the block's position; each query scores every complete
// block with the rectified head sum; the top 512 blocks plus the trailing block are selected per row.  Below
// 2048 tokens every block is complete and selected, so attention stays dense there.
void Qwen4::idx_store_keys(Block& B, int64_t pos, int n) {
    if (n <= 0 || B.idx_pool == nullptr) return;
    const int dim = shape_.idx_key;
    // xq_ already holds xn_ in Q8_1 form from this layer's q projection, and nothing since has changed xn_:
    // reusing it drops a quantize launch a layer at decode.  A shape mismatch falls back to quantizing.
    lin(B.idx_k, xn_, idx_kraw_, n, B.idx_k.n_in == n_embd_ ? (const void*) xq_ : nullptr);
    qwen4::qsa_store_raw_fmt(idx_kraw_, B.idx_pool, pos, n, dim, qopt_.idx_fmt, st_, recording_ ? at_ : nullptr);
}

void Qwen4::idx_pool(Block& B, int64_t pos, int n) {
    if (n <= 0 || B.idx_pool == nullptr) return;
    const int64_t b0 = pos / (int64_t) qwen4::kQsaRatio;
    const int64_t b1 = (pos + n) / (int64_t) qwen4::kQsaRatio;
    const float theta = qwen4::qsa_theta_scale(qwen4::kQsaRopeBase, qwen4::kQsaRotary);
    qwen4::qsa_pool_fmt(B.idx_pool, B.idx_raw_bytes, qwen4::kQsaRatio, qwen4::kQsaRotary, fp(B.idx_kn), theta,
                        b0, (int) (b1 - b0), rms_eps_, st_, recording_ ? at_ : nullptr, n, qopt_.idx_fmt);
}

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
    // A recorded launch reads every position from the card.  Its launches are also sized for the room() of this
    // call, not for its own block count: room() doubles only where pos + n passes a power of two, so the same
    // recording serves a whole band of positions and a replayed graph has the grid its later tokens need.  The
    // blocks past a row's complete count are the -INFINITY sentinel the score kernels already write, and the
    // selector ranks that below every real score, so the selection is the one the call's own count gives.
    // An eager call has no baked grid, so it sizes to the blocks its own positions finish: room()'s band is up to
    // 1.33x the blocks a call ending just past a power of two can complete (a 16k read's last chunks), and the
    // score kernel would do that extra work for nothing.  qsa_score_stride() returns both rules from one call.
    const long long* pos_at = recording_ ? at_ : nullptr;
    // One stride for the whole call: the score kernel's stride and its block bound are both blocks_room, and the
    // selector reads every row at blocks_room.  An earlier fix passed the call's own narrow count to the score
    // kernel while the selector kept the room() stride, so every row but the first was read from the wrong place -
    // wrong block selection in the middle of a prompt, not a decode step, and only in some position bands.  The
    // -INFINITY sentinel past a row's complete count is what makes the recorded path's wider field safe.
    const int64_t blocks_room = qwen4::qsa_score_stride(recording_, pos, n, (int64_t) room(n),
                                                        qwen4::kQsaRatio);
    const float scale = 1.f / std::sqrt((float) dim);

    {
        Profile::Dev dev(Stage::IdxQuery, st_, n);
        const float theta = qwen4::qsa_theta_scale(qwen4::kQsaRopeBase, qwen4::kQsaRotary);
        lin(B.idx_q, xn_, idx_qraw_, n, B.idx_q.n_in == n_embd_ ? (const void*) xq_ : nullptr);
        qwen4::qsa_query_f16(idx_qraw_, fp(B.idx_qn), pos, n, theta, rms_eps_, idx_q_, st_, pos_at);
    }

    const bool device_select = !idx_host_select_ && idx_ws_.ready() && idx_dsel_ != nullptr;
    // The score group for this call: the whole 16 MiB score buffer over this call's block stride (blocks_room), so
    // a short prompt scores many rows a launch instead of the 128 that the 131k worst case allows.  Every use below
    // (the host mirror's resize, the loop's group) reads this member, so it is set here and not at allocation.
    idx_score_rows_ = std::clamp<int64_t>(kIdxScoreCap / std::max<int64_t>(1, blocks_room), 1, (int64_t) rows_);
    if (!device_select) {
        if ((int) idx_hscore_.size() < (int) (idx_score_rows_ * blocks_room))
            idx_hscore_.resize((size_t) (idx_score_rows_ * blocks_room));
        idx_hsel_.resize((size_t) n * (size_t) qwen4::kQsaTopBlocks);
        idx_htail_.resize((size_t) n * 2);
    }
    const size_t sel_row = (size_t) qwen4::kQsaTopBlocks * sizeof(int32_t);
    for (int r = 0; r < n; r += (int) idx_score_rows_) {
        const int gm = std::min<int>((int) idx_score_rows_, n - r);
        const float* qg = idx_q_ + (size_t) r * (size_t) heads * (size_t) dim;
        {
            Profile::Dev dev(Stage::IdxScore, st_, n);
            qwen4::qsa_score_fmt(qg, (const uint8_t*) B.idx_pool + B.idx_raw_bytes, idx_score_,
                                 (int) blocks_room, gm, pos + r, (int) blocks_room, scale, st_, pos_at,
                                 qopt_.idx_fmt);
        }
        Profile::Dev sel(Stage::IdxSelect, st_, n);
        if (device_select) {
            // P4: the selector writes the mask's own rows and tails in one launch, so a decode step enqueues no
            // memset and no packing copy.  Unset runs it; HYPER_QWEN4_QSA_PACK=0 keeps the memset, the batched
            // selector and the three strided copies, so old and new can be A/B'd on one binary.
            static const bool pack_select = [] {
                const char* v = std::getenv("HYPER_QWEN4_QSA_PACK");
                return v == nullptr || std::atoi(v) != 0;
            }();
            if (pack_select &&
                qwen4::qsa_select_device_rows_packed(
                    idx_score_, (int) blocks_room, gm, pos + r, idx_sel_ + (size_t) r * (size_t) qwen4::kQsaTopBlocks,
                    qwen4::kQsaTopBlocks, idx_tail_ + (size_t) r * 2, &idx_ws_, qwen4::kQsaRatio,
                    qopt_.qsa_top_blocks, st_, pos_at)) {
                continue;
            }
            // P1: the card selects.  The row buffers are pre-filled with -1, because qsa_select_device writes
            // only block[0..n_block); the 2D copies then take the whole row, ids and -1 padding, into idx_sel_,
            // and the two int64 tails into idx_tail_ (their low int32 is the value the mask reads).
            auto* dsel = (qwen4::QsaSelection*) idx_dsel_;
            ck(cudaMemsetAsync(dsel + r, 0xFF, (size_t) gm * sizeof(qwen4::QsaSelection), cs(st_)),
               "qwen4 indexer selections");
            // P2: the card selects a group's rows in one launch instead of one launch a row.  The row body is
            // the same, so the packed ids below are unchanged.  HYPER_QWEN4_QSA_ROWS=0 restores the loop.
            static const bool rows_select = [] {
                const char* v = std::getenv("HYPER_QWEN4_QSA_ROWS");
                return v == nullptr || std::atoi(v) != 0;
            }();
            bool rows_done = false;
            if (rows_select) {
                rows_done = qwen4::qsa_select_device_rows(idx_score_, (int) blocks_room, gm, pos + r, dsel + r,
                                                          &idx_ws_, qwen4::kQsaRatio, qopt_.qsa_top_blocks, st_,
                                                          pos_at);
            }
            for (int g = 0; !rows_done && g < gm; ++g) {
                const int64_t row_pos = pos + r + g;
                // A recorded launch reads the row's place from the card, so the count it is given is the room()'s:
                // the blocks past the row's own complete count are -INFINITY in the score array and rank last.
                const int64_t nc = pos_at ? blocks_room : (int64_t) qwen4::qsa_complete_blocks(row_pos);
                qwen4::qsa_select_device(idx_score_ + (size_t) g * (size_t) blocks_room, (int) nc, row_pos,
                                         dsel + (r + g), &idx_ws_, qwen4::kQsaRatio, qopt_.qsa_top_blocks, st_,
                                         pos_at);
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
        ck(cudaMemcpyAsync(idx_hscore_.data(), idx_score_, (size_t) gm * (size_t) blocks_room * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)),
           "qwen4 indexer scores");
        ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer scores");
        for (int g = 0; g < gm; ++g) {
            const int64_t row_pos = pos + r + g;
            const int nc = (int) qwen4::qsa_complete_blocks(row_pos);
            qwen4::QsaSelection sel;
            if (!qwen4::qsa_select(idx_hscore_.data() + (size_t) g * (size_t) blocks_room, nc, row_pos, &sel,
                                   qwen4::kQsaRatio, qopt_.qsa_top_blocks))
                throw std::runtime_error("qwen4exp: the indexer refused to select for position " +
                                         std::to_string(row_pos));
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


// The sampled token's PLE row is known before the block guessers run, so its pages are queued now and the
// gather at layer 1 finds them in flight instead of paying a demand fault a page on the compute thread.  The
// row hash is the one ple_apply() takes at p0: the two predecessors come from the position ring, not the last
// call, so a guess window that kept fewer tokens still hashes the right pair.  Advisory: nothing here can
// change an answer, and the gather reads whatever the pool did not finish.  HYPER_PLE_PREFETCH_DECODE=0 is
// the same-binary control arm.
void Qwen4::prefetch_token(int32_t tok) {
    if (!ple_on_ || tok < 0) return;
    const int s = bound();
    if (s < 0 || (size_t) s >= ple_ring_seq_.size()) return;
    const PleRing& R = ple_ring_seq_[(size_t) s];
    if (R.tag.size() != (size_t) kPleRingRows) return;
    const auto ring_tok = [&](int64_t p) -> int32_t {
        if (p < 0) return -1;
        const size_t slot = (size_t) (p % kPleRingRows);
        return R.tag[slot] == p ? R.tok[slot] : -1;
    };
    const int64_t p0 = pos_;
    ple_prefetch(tok, ring_tok(p0 - 1), ring_tok(p0 - 2));
}

// A guess window's rows, hashed with the window's own predecessors rather than the position ring: a guess at
// pos_ + 1 + i follows the guesses before it, which the ring does not hold until the window is verified.  The
// wrong pair can only send the pool after pages the gather will not need; it cannot change an answer.
void Qwen4::prefetch_guess(int32_t tok, int32_t prev1, int32_t prev2) { ple_prefetch(tok, prev1, prev2); }

void Qwen4::ple_prefetch(int32_t tok, int32_t prev1, int32_t prev2) {
    if (!ple_on_ || tok < 0) return;
    const char* arm = std::getenv("HYPER_PLE_PREFETCH_DECODE");
    if (arm != nullptr && arm[0] == '0') return;
    const int nhead = ple_.meta().n_head;
    if (nhead <= 0 || nhead > 64) return;   // the file declares 16; 64 is only a guard on a corrupt header
    uint32_t rows[64];
    ple_.rows_for_context(tok, prev1, prev2, rows);
    ple_.prefault_async(rows, (size_t) nhead);
}

// The window's other rows.  A verify pass hashes every row at layer 1, each with the two tokens before it
// inside the window (ple_apply()'s shift), and only row 0 was queued at the sample: rows 1..t-1 of a drafted
// window were queued a guess at a time, and a lookup window, which never calls draft(), was queued nowhere.
// This walks the window in ple_apply()'s own order, starting from the position ring's pair, and hands the
// whole set to the pool in one submission.  Bounded by the window the caller already built (at most 8 rows,
// so at most 7 queues); the caller only calls it for a window it is about to verify.  Advisory: a wrong window
// only reads pages the gather will not need, the switch and the off path are prefetch_token()'s, and nothing
// here waits on the pool.
void Qwen4::prefetch_window(const int32_t* tokens, int t) {
    if (!ple_on_ || tokens == nullptr) return;
    const char* arm = std::getenv("HYPER_PLE_PREFETCH_DECODE");
    if (arm != nullptr && arm[0] == '0') return;
    const int nhead = ple_.meta().n_head;
    if (nhead <= 0 || nhead > 64) return;   // the file declares 16; 64 is only a guard on a corrupt header
    const int rows_n = std::min(t, 8);       // a window is at most DraftPolicy::kMaxT rows; the buffer is that wide
    if (rows_n <= 1) return;                 // row 0 alone is prefetch_token()'s, queued at the sample
    const int s = bound();
    if (s < 0 || (size_t) s >= ple_ring_seq_.size()) return;
    const PleRing& R = ple_ring_seq_[(size_t) s];
    if (R.tag.size() != (size_t) kPleRingRows) return;
    const auto ring_tok = [&](int64_t p) -> int32_t {
        if (p < 0) return -1;
        const size_t slot = (size_t) (p % kPleRingRows);
        return R.tag[slot] == p ? R.tok[slot] : -1;
    };
    uint32_t rows[8 * 64];
    const int64_t p0 = pos_;
    int32_t p1 = ring_tok(p0 - 1), p2 = ring_tok(p0 - 2);
    for (int r = 0; r < rows_n; ++r) {
        // Row 0 is hashed only to carry its token into row 1's pair; it is already queued, so queueing it
        // again would only re-read pages the sample's call put in flight.
        if (r > 0) ple_.rows_for_context(tokens[r], p1, p2, rows + (size_t) (r - 1) * (size_t) nhead);
        p2 = p1;
        p1 = tokens[r];
    }
    ple_.prefault_async(rows, (size_t) (rows_n - 1) * (size_t) nhead);
}

// The per-layer embedding, block 1 only.  16 n-gram rows a token are streamed from the shard, decoded on the
// host, projected by ple_key/ple_value, gated per stream, convolved over the last 9 positions and added to all
// four residual streams.  The history and the two predecessors are kept by absolute position in a small ring:
// a window keeps n of its t tokens when the guesses are checked, so the next token must see the history of the
// kept positions and not of the last call.  ple_hist_ stays the session file's copy of the newest rows.
void Qwen4::read_ids(const int32_t* tokens, int n) {
    if (!ple_on_ || tokens == nullptr || n <= qwen4::kPleChunkRows) return;
    // The hash of every position and the page list behind it used to be built here, before the first layer:
    // 16 rows a token and a sort of every unique page.  The pool now takes the token ids and does that work
    // itself, 64 tokens at a time in prompt order, so the layer loop starts at once and the first batch's
    // pages are the first touched.  The two positions before the read only steer the first two tokens; the
    // pool uses -1 there (the EOS cut, which is what a fresh sequence has), which costs at most two rows the
    // gather still reads itself and never changes an answer.
    const bool timing = qwen4::profile_gate(std::getenv("HYPER_QWEN4_PROFILE"));
    const auto t0 = std::chrono::steady_clock::now();
    // A picture's rows carry negative ids (main's take_pictures()); the PLE hashes the image token they stand in
    // for, so the pages queued here are the pages ple_apply() will ask for at layer 1.  The copy is made only when
    // a picture meets this read, and it is ids, never rows: one int a token.
    std::vector<int32_t> ids;
    const int32_t* src = tokens;
    if (std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
            return im.at < pos_ + n && im.at + im.n > pos_;
        })) {
        ids.assign(tokens, tokens + n);
        for (int r = 0; r < n; ++r) ids[(size_t) r] = ple_id(pos_ + r, ids[(size_t) r]);
        src = ids.data();
    }
    // The control arm for a same-binary A/B: 1 hashes every row and builds the page list here, before the
    // first layer, exactly as the prefetch did before the pool took the token ids.  Unset runs the pool.
    const char* inline_env = std::getenv("HYPER_QWEN4_PLE_PREFAULT_INLINE");
    if (inline_env != nullptr && inline_env[0] == '1') {
        const int nhead = ple_.meta().n_head;
        std::vector<uint32_t> rows((size_t) n * (size_t) nhead);
        for (int r = 0; r < n; ++r)
            ple_.rows_for_context(src[r], r >= 1 ? src[r - 1] : -1, r >= 2 ? src[r - 2] : -1,
                                  rows.data() + (size_t) r * (size_t) nhead);
        ple_.prefault_async(rows.data(), (size_t) n * (size_t) nhead);
    } else {
        ple_.prefault_tokens_async(src, (size_t) n);
    }
    if (timing) {
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "hyper: qwen4exp: PLE setup: %d tokens queued, %.3f ms before layer 1%s\n", n, ms,
                     inline_env != nullptr && inline_env[0] == '1' ? " (inline control)" : "");
    }
}

void Qwen4::ple_apply(int n) {
    if (!ple_on_ || n <= 0) return;
    if (tok_ == nullptr) throw std::logic_error("qwen4exp: the PLE block has no token ids for this call");
    Profile& prof = Profile::get();
    const bool prof_here = prof.wants(n);
    Profile::Cpu ple_wall(Stage::Ple, n);
    qwen4::PleTable::Stats ple0;
    int ple_launch0 = 0;
    if (prof_here) {
        ple0 = ple_.stats();
        ple_launch0 = qwen4::ple_launch_count();
    }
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
    const auto ring_tok = [&](int64_t p) -> int32_t {
        if (p < 0) return -1;
        const size_t slot = (size_t) (p % kPleRingRows);
        return R.tag[slot] == p ? R.tok[slot] : -1;
    };

    Block& B = blocks_[1];
    if (ple_pin_[0] == nullptr || ple_pin_[1] == nullptr)
        throw std::logic_error("qwen4exp: the PLE block's pinned staging is not allocated");
    // P2: the hash, the gather and the block's math all run a chunk at a time (kPleChunk rows); ahead()
    // prefetches the next chunk while this one's kernels run.  The projections take the chunk's rows in one
    // launch, and ple_norm/ple_gate/ple_conv/ple_add already take a row count, so a chunk costs a fixed set of
    // launches instead of about ten a token.  A row is still bit-identical to a single-token call: within a
    // chunk the conv's recent taps read the rows already normed into this buffer, and the rows before row 0
    // come from the ring, exactly the positions a per-token call would have put there.
    //
    // The gathered rows land in a pinned slot, not a pageable vector: the upload is then a DMA from locked
    // memory instead of a copy the driver stages itself, and the two slots let the next chunk be gathered and
    // uploaded while this chunk's kernels are queued.  copy_done[b] is recorded after slot b's upload and
    // awaited before the slot is gathered into again, so a host write never meets a copy still in flight.
    struct PleCopyDone {
        cudaEvent_t ev[2] = {nullptr, nullptr};
        ~PleCopyDone() {
            for (cudaEvent_t e : ev)
                if (e != nullptr) cudaEventDestroy(e);
        }
    } copy_done;
    const int kChunk = kPleChunk;
    const size_t chunk_f = (size_t) kChunk * (size_t) ple_in_;
    std::vector<uint32_t> rows, next_rows;
    int32_t p1 = ring_tok(p0 - 1), p2 = ring_tok(p0 - 2);
    int t0 = 0;
    int m = std::min(kChunk, n);
    rows.resize((size_t) m * (size_t) nhead);
    for (int r = 0; r < m; ++r) {
        const int32_t tok = ple_id(p0 + t0 + r, tok_[t0 + r]);
        ple_.rows_for_context(tok, p1, p2, rows.data() + (size_t) r * (size_t) nhead);
        p2 = p1;
        p1 = tok;
    }
    if (n > kChunk)
        for (int b = 0; b < 2; ++b)
            ck(cudaEventCreateWithFlags(&copy_done.ev[b], cudaEventDisableTiming), "qwen4 ple rows");
    int emb_slot = 0;
    bool slot_ready[2] = {false, false};
    {
        Profile::Cpu g(Stage::PleGather, n);
        if (!ple_.gather(rows.data(), m * nhead, ple_pin_[0]))
            throw std::runtime_error(
                "qwen4exp: the PLE table read failed: " +
                (ple_.last_error().empty() ? std::string("no reader reason was recorded") : ple_.last_error()) +
                "; the shard holding per_layer_token_embd.weight is not readable");
    }
    for (;;) {
        // This pass is one layer, the first, and can take seconds cold: tell the read how far into it we are so
        // the progress line moves instead of freezing at the layer before.
        (void) read_tick(t0, n);
        float* emb_dev = ple_emb_ + (size_t) emb_slot * chunk_f;
        // The next chunk's hash; its prefetch is issued after this chunk's kernels are launched, below.
        const int t1 = t0 + m;
        const int m2 = t1 < n ? std::min(kChunk, n - t1) : 0;
        if (m2 > 0) {
            Profile::Cpu g(Stage::PleGather, n);
            next_rows.resize((size_t) m2 * (size_t) nhead);
            for (int r = 0; r < m2; ++r) {
                const int32_t tok = ple_id(p0 + t1 + r, tok_[t1 + r]);
                ple_.rows_for_context(tok, p1, p2, next_rows.data() + (size_t) r * (size_t) nhead);
                p2 = p1;
                p1 = tok;
            }
        }
        Profile::Dev ple_dev(Stage::PleKernels, st_, n);
        if (!slot_ready[emb_slot]) {
            // This chunk's upload, inside the block's device stage as it always was: the prologue's chunk is
            // gathered above, later chunks at the end of the previous iteration.
            ck(cudaMemcpyAsync(emb_dev, ple_pin_[emb_slot], (size_t) m * (size_t) ple_in_ * sizeof(float),
                               cudaMemcpyHostToDevice, cs(st_)),
               "qwen4 ple rows");
            if (copy_done.ev[emb_slot] != nullptr)
                ck(cudaEventRecord(copy_done.ev[emb_slot], cs(st_)), "qwen4 ple rows");
            slot_ready[emb_slot] = true;
        }
        if (!ple_batch_) {
            // The control arm: one token a call, the composition the batching replaced.
            for (int r = 0; r < m; ++r) {
                const int t = t0 + r;
                const float* pe = emb_dev + (size_t) r * (size_t) ple_in_;
                lin(B.ple_key, pe, ple_key_, 1);
                lin(B.ple_value, pe, ple_value_, 1);
                qwen4::ple_norm(ple_key_, fp(B.ple_norm_key), ple_keyn_, hc, e, 1, rms_eps_, st_);
                qwen4::ple_norm(r_ + (size_t) t * hce, fp(B.ple_norm_query), ple_qn_, hc, e, 1, rms_eps_, st_);
                qwen4::ple_gate(ple_keyn_, ple_qn_, ple_value_, ple_gated_, hc, e, 1, st_);
                for (int i = 0; i < ple_hist_rows_; ++i)
                    ring_row(p0 + t - ple_hist_rows_ + i, ple_normbuf_ + (size_t) i * hce);
                qwen4::ple_norm(ple_gated_, fp(B.ple_norm_conv), ple_normbuf_ + hist_f, hc, e, 1, rms_eps_, st_);
                qwen4::ple_conv(ple_normbuf_, fp(B.ple_conv), ple_conv_, hc, e, kPleTaps, shape_.ple_ngram, 1,
                                ple_hist_rows_, st_);
                qwen4::ple_add(r_ + (size_t) t * hce, ple_gated_, ple_conv_, hc, e, 1, st_);
                const size_t slot_r = (size_t) ((p0 + t) % kPleRingRows);
                ck(cudaMemcpyAsync(ple_ring_ + slot_r * hce, ple_normbuf_ + hist_f, hce * sizeof(float),
                                   cudaMemcpyDeviceToDevice, cs(st_)),
                   "ple ring out");
                R.tag[slot_r] = p0 + t;
                R.tok[slot_r] = ple_id(p0 + t, tok_[t]);
            }
        } else {
            lin(B.ple_key, emb_dev, ple_key_, m);
            lin(B.ple_value, emb_dev, ple_value_, m);
            // The whole post-GEMM chain in two launches: both norms, the gate, the value broadcast, the conv's
            // history read from the ring by position, the conv, silu, the add and the ring write.  The five-call
            // form (two norms, gate, conv, add) plus the host copies of the ring rows was a token's cost.
            qwen4::ple_postops(ple_key_, r_ + (size_t) t0 * hce, ple_value_, fp(B.ple_norm_key),
                               fp(B.ple_norm_query), fp(B.ple_norm_conv), fp(B.ple_conv), ple_keyn_, ple_qn_,
                               ple_gated_, ple_normbuf_, ple_ring_, kPleRingRows, p0 + t0,
                               r_ + (size_t) t0 * hce, hc, e, kPleTaps, shape_.ple_ngram, m, ple_hist_rows_,
                               rms_eps_, st_);
            // The ring's values were written by position inside the kernel; its tags and tokens are still the
            // host's bookkeeping, and they are what a restored sequence is checked against.
            for (int i = 0; i < m; ++i) {
                const int64_t p = p0 + t0 + i;
                const size_t sl = (size_t) (p % kPleRingRows);
                R.tag[sl] = p;
                R.tok[sl] = ple_id(p0 + t0 + i, tok_[t0 + i]);
            }
        }
        if (m2 == 0) break;
        // The next chunk's pages are queued only now, after this chunk's kernels are on the card: the
        // gather's faults and reads then run beside the kernels instead of ahead of them.
        (void) ple_.ahead(next_rows.data(), m2 * nhead);   // advisory: gather() reads what it still needs
        const int next_slot = 1 - emb_slot;
        {
            Profile::Cpu g(Stage::PleGather, n);
            // The slot's last upload has left it, so the host may write it again.
            if (copy_done.ev[next_slot] != nullptr)
                ck(cudaEventSynchronize(copy_done.ev[next_slot]), "qwen4 ple rows");
            if (!ple_.gather(next_rows.data(), m2 * nhead, ple_pin_[next_slot]))
                throw std::runtime_error(
                    "qwen4exp: the PLE table read failed: " +
                    (ple_.last_error().empty() ? std::string("no reader reason was recorded") : ple_.last_error()) +
                    "; the shard holding per_layer_token_embd.weight is not readable");
        }
        ck(cudaMemcpyAsync(ple_emb_ + (size_t) next_slot * chunk_f, ple_pin_[next_slot],
                           (size_t) m2 * (size_t) ple_in_ * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 ple rows");
        if (copy_done.ev[next_slot] != nullptr)
            ck(cudaEventRecord(copy_done.ev[next_slot], cs(st_)), "qwen4 ple rows");
        slot_ready[next_slot] = true;
        rows.swap(next_rows);
        t0 = t1;
        m = m2;
        emb_slot = next_slot;
    }
    // The session file's copy: the newest rows by position, so a saved state at a window's end is the kept one.
    // The ring slots for those positions are consecutive and only wrap once, so this is at most two copies; the
    // per-row form issued one copy (or one memset) a row, six launches on every decode token.
    {
        const int64_t first = p0 + n - ple_hist_rows_;
        bool consecutive = first >= 0;
        for (int i = 0; i < ple_hist_rows_ && consecutive; ++i)
            if (R.tag[(size_t) ((first + i) % kPleRingRows)] != first + i) consecutive = false;
        if (consecutive) {
            for (int i = 0; i < ple_hist_rows_;) {
                const int slot = (int) ((first + i) % kPleRingRows);
                const int run = std::min(ple_hist_rows_ - i, kPleRingRows - slot);
                ck(cudaMemcpyAsync(ple_hist_ + (size_t) i * hce, ple_ring_ + (size_t) slot * hce,
                                   (size_t) run * hce * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
                   "ple hist span");
                i += run;
            }
        } else {
            for (int i = 0; i < ple_hist_rows_; ++i)
                ring_row(first + i, ple_hist_ + (size_t) i * hce);
        }
    }
    sh.pos = p0 + n;
    sh.tok[0] = ring_tok(p0 + n - 2);
    sh.tok[1] = ring_tok(p0 + n - 1);

    // The streaming proof the owner can read: bytes the device gave per token over this window.
    ple_tokens_ += (uint64_t) n;
    const uint64_t read = ple_.stats().bytes_read;
    if (qwen4::ple_io_line_due(ple_tokens_, n)) {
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
    if (prof_here) {
        const qwen4::PleTable::Stats& s = ple_.stats();
        prof.add_ple((int64_t) (s.bytes_read - ple0.bytes_read), (int64_t) (s.page_reads - ple0.page_reads),
                     (int64_t) (s.cache_hits - ple0.cache_hits), (int64_t) (s.cache_misses - ple0.cache_misses));
        prof.add_ple_launches((int64_t) (qwen4::ple_launch_count() - ple_launch0));
    }
}


// A layer from its input to its router's copy.  Two hyper-connection modules replace the attention and FFN
// norms: read the four streams to the branch input, run the branch, add b*h back to every stream, then the
// same read for the MoE.
void Qwen4::layer_head(Layer& L, int il, int n) {
    auto& prof = Profile::get();
    const bool prof_here = prof.wants(n);
    if (il == lo_) {
        // A prompt read is layer-major: every call goes through this layer before the next, so the frame opens
        // at the first call and each later call adds its rows here.  The last call may be shorter than 32 rows;
        // it still belongs to the read, and end_call() below closes on the layer, not on the row count.
        if (!prof.in_call()) {
            if (prof_here) {
                prof.begin_call(n, pos_, st_);
                prof_cached0_ = stats_.batch_cached;
                prof_staged0_ = stats_.batch_staged;
                prof_moved0_ = stage_moved_;
                prof_route0_ = stats_.route_wait_ms;
                prof_cpums0_ = stats_.cpu_ms;
            }
        } else {
            prof.add_call_rows(n);
        }
    }
    Block& B = blocks_[(size_t) il];
    // The per-layer embedding sits at the top of block 1, before its delta-net sublayer: it reads the
    // four-stream residual and adds its result to all four streams.
    if (il == 1 && ple_on_) ple_apply(n);
    {
        Profile::Dev dev(Stage::HcAttn, st_, n);
        hc_mix(r_, L.attn_norm, B.hc_attn_down_inject, B.hc_attn_up, hc_b_attn_, xn_, n, xq_);
    }
    dbg("attn_in", il, xn_, n_embd_);
    if (B.gdn) {
        Profile::Dev dev(Stage::Gdn, st_, n);
        gdn(B, n);
    } else {
        Profile::Dev dev(Stage::Attn, st_, n);
        attn(B, pos_, n);
    }
    dbg("attn", il, ao_, n_embd_);
    // The attention branch's write-back and the MoE read's norm in one launch: the write-back, the grouped norm
    // and its Q8_1 image were three launches, and at one row each is a whole submission of the pass's fixed cost.
    bool combined = false;
    {
        Profile::Dev dev(Stage::HcAttn, st_, n);
        combined = qwen4::hc_combine_norm_q8(r_, ao_, hc_b_attn_, fp(L.ffn_norm), hc_xh_, xq_, shape_.hc, n_embd_,
                                             n, rms_eps_, st_);
        if (!combined) qwen4::hc_combine(r_, ao_, hc_b_attn_, shape_.hc, n_embd_, n, st_);
    }
    {
        Profile::Dev dev(Stage::FfnHc, st_, n);
        hc_mix(r_, L.ffn_norm, B.hc_ffn_down_inject, B.hc_ffn_up, hc_b_ffn_, xn_, n, xq_,
               combined ? hc_xh_ : nullptr);
    }
    dbg("ffn_in", il, xn_, n_embd_);
    if (!batched(L, n)) moe_router(L, n);
    if (prof_here) prof.head_done(st_);
}

// An attention layer's head is recorded once for the room() band it was sized for: its launches (the sparse
// mask's, and the dense attention's with `at` and `room`) are sized by that band, so a recording from one band
// must never be replayed in another.  A gated delta net's launches do not read the position and keep key 0.
int Qwen4::head_key(int il, int n) const { return blocks_[(size_t) il].gdn ? 0 : room_key(n); }

void Qwen4::layer_tail(Layer&, int il, int n) {
    auto& prof = Profile::get();
    if (prof.in_call()) prof.tail_begin(st_);
    {
        Profile::Dev dev(Stage::Tail, st_, n);
        qwen4::hc_combine(r_, fo_, hc_b_ffn_, shape_.hc, n_embd_, n, st_);
    }
    if (prof.in_call() && il == hi_ - 1) {
        prof.set_experts(stats_.batch_cached - prof_cached0_, stats_.batch_staged - prof_staged0_,
                         (int64_t) (stage_moved_ - prof_moved0_), stats_.route_wait_ms - prof_route0_,
                         stats_.cpu_ms - prof_cpums0_);
        prof.end_call(st_);
    }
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
// graph.  The one-pass form is in qwen4::route_experts() so a host test can hold it
// to the repeated search it replaces (ties, and the 6.103515625e-5 sum floor).
void Qwen4::route(int, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    qwen4::route_experts(logits, n_expert_, n_used_, ids, w, probs);
}

// The same rule as route(), on the card: one launch a layer, the prompt batch's picks and weights written to
// device ids and w.  The arguments are the host rule's (qwen4_layout.hpp): gate 0 is the softmax,
// in_scale 1 leaves the scores alone, no bias and no expert scale, norm true divides by the kept weights' sum
// under ggml's 6.103515625e-5 floor, and w_scale 0 applies no extra scale.  route_rows()'s search breaks a tie by
// the lower expert, as qwen4::route_experts() does.  moe_card() and moe_rows() call it only for a layer whose
// three expert types have id kernels, with every slot already filled.
bool Qwen4::route_card(int, int n, int32_t* ids, float* w) {
    route_rows(rl_, n_expert_, n_used_, n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w, st_);
    return true;
}

// The shared expert, times the sigmoid of its own gate.
void Qwen4::moe_shared(const Layer& L, int il, int n) {
    // Six launches a layer, forty layers a token: gate and up, the swiglu, down, the scalar shexp gate dot and its
    // sigmoid.  At a decode window that is three launches (qwen4_shexp.cu), tiled over the output rows, with the
    // same block readers the gate/up lin already used (Q8_1 input, Q8_0 weights, f32 gate row) and the layer's
    // own clamp.
    constexpr uint32_t kGgmlQ8_0 = 8;
    // The fused launch ran one block a row, which at a decode row is one SM on 3.1 MB of weights: measured
    // 2026-12-06, mode A, 11.4 t/s fused against **39.0 t/s** on the six calls.  It now runs three tiled launches
    // (hid/32 + 1 + e/32 blocks a row), so the six calls stay the default and the fused path is the control arm
    // (HYPER_SHEXP_FUSED=1).  Do not flip this back without a same-binary A/B.
    static const bool shexp_fused_on = [] {
        const char* v = std::getenv("HYPER_SHEXP_FUSED");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (shexp_fused_on && n <= qwen4::kShexpFusedRows && L.sh_gate.type == kGgmlQ8_0 &&
        L.sh_up.type == kGgmlQ8_0 && L.sh_down.type == kGgmlQ8_0 && L.sh_gate.n_in == n_embd_ &&
        L.sh_gate.n_out == n_ff_shexp_ && L.sh_up.n_in == n_embd_ && L.sh_up.n_out == n_ff_shexp_ &&
        L.sh_down.n_in == n_ff_shexp_ && L.sh_down.n_out == n_embd_ && xn_ != nullptr && xq_ != nullptr &&
        h_ != nullptr && sg_ != nullptr && blocks_[(size_t) il].sh_gate_inp.p != nullptr) {
        // h_ is the swiglu output's buffer and sg_ the gate's, both unused by the fused path: the first carries
        // the Q8_1 image of h and the second the sigmoid, so the three launches have no scratch of their own.
        qwen4::shexp_fused(xq_, xn_, L.sh_gate.p, L.sh_up.p, L.sh_down.p, fp(blocks_[(size_t) il].sh_gate_inp),
                           clamp_shexp_[(size_t) il], fo_, h_, sg_, n_embd_, n_ff_shexp_, n, st_);
        return;
    }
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
        hc_mix(mtp_x_, B.hc_attn_norm, B.hc_attn_down_inject, B.hc_attn_up, hc_b_attn_, xn_, m, xq_);
        attn_store(B, base_row + off, m);
        // Block 40's indexer sees every trunk row exactly as its KV does.  Without this its pool would hold only
        // the rows a guess wrote, and a sparse selection above kQsaSparseAbove would score blocks it never got.
        if (qwen4::mtp_qsa_enabled()) {
            idx_store_keys(B, base_row + off, m);
            idx_pool(B, base_row + off, m);
        }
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
    block_attend(pos, 1);
    hc_mix(mtp_x_, B.hc_ffn_norm, B.hc_ffn_down_inject, B.hc_ffn_up, hc_b_ffn_, xn_, 1, xq_);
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

// Block 40's attention branch for n rows, the batched form of the stage draft_step() runs for one.  mtp_x_ holds
// the block's input rows (mtp_input() leaves one hc * n_embd four-stream residual a row): hc_mix reads them to the
// branch input, attn() attends the block's own KV and indexer caches at pos .. pos+n-1, and hc_combine writes the
// branch back into mtp_x_.  attn() applies the same rule here as for a trunk attention layer, so block 40 stays
// dense below the QSA budget and sparse above it.  The MoE, the nextn.hc_head mixer and the logits stay a row at
// a time in draft_step(): the engine's batch draft hook is still the single-stream nextn path, so a batched guess
// is not wired end to end yet.
void Qwen4::block_attend(int64_t pos, int n) {
    if (n <= 0) return;
    if (mtp_x_ == nullptr)
        throw std::logic_error("qwen4exp: block_attend was called without the drafter's scratch (--no-draft?)");
    Block& B = blocks_[(size_t) n_layer_];
    const int hc = shape_.hc, e = n_embd_;
    hc_mix(mtp_x_, B.hc_attn_norm, B.hc_attn_down_inject, B.hc_attn_up, hc_b_attn_, xn_, n, xq_);
    mtp_dense_ = true;
    attn(B, pos, n);
    mtp_dense_ = false;
    qwen4::hc_combine(mtp_x_, ao_, hc_b_attn_, hc, e, n, st_);
}

}  // namespace hyper





