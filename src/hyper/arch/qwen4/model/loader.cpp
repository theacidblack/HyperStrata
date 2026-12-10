// src/hyper/arch/qwen4/model/loader.cpp - Qwen4-35B-A3B: the shape read, the tensor load, the PLE
// tensor record, the resident estimate, the block table and the drafter's block check.
//
// Split out of model/qwen4.cpp with every body verbatim (owner order 2026-12-09); no member is renamed
// or reordered and every signature stays the one in qwen4.hpp.

#include "qwen4.hpp"

#include "model/geometry.hpp"
#include "kernels/gdn/gdn_mma.hpp"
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
#include "platform/device.hpp"
#include "platform/gpu_lane.hpp"

#include "runtime/runtime.hpp"
#include "kernels/misc/kernels.hpp"
#include "kernels/native/native_mmvq.hpp"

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

// The GDN convolution width this engine is compiled for: 2 * 16 key heads * 128 state + 32 value heads * 128.
// core/geometry.hpp already holds it; the static_assert proves the two spellings are one number, and the
// loader's compare below still refuses a file whose own ssm keys sum to any other width (the refusal, not the
// number, is what protects a non-conforming file).
constexpr int kConvDim = (int) hyper::core::kCompiledGeometry.ssm_conv_channels;
static_assert(kConvDim == 2 * 16 * 128 + 4096, "core/geometry.hpp's GDN convolution width is not this port's");

}  // namespace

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
        // The host KV tier keeps the selection on the host: the resolve runs between the score and the
        // attend launch, and a device selection would need a D2H and a sync to feed it.
        if (opt_.kv_host_mib > 0) idx_host_select_ = true;
        if (idx_host_select_)
            std::fprintf(stderr, "hyper: qwen4exp: QSA selection on the host%s\n",
                         opt_.kv_host_mib > 0 ? " (the host KV tier)" : " (HYPER_QWEN4_QSA_SELECT=0)");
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
        // The table's type and stride come from THIS tensor's own GGUF record, through the shape reader, so a
        // frankenstein whose trunk is Q4_K and whose per_layer_token_embd is Q8_0 gets the Q8_0 stride and never
        // the trunk's.  read_qwen4_ple_tensor() also leaves row_bytes 0 for a type this reader cannot decode, and
        // PleTable::open() refuses that type by id and tensor name instead of guessing a stride.
        read_qwen4_ple_tensor(*t, shape_);
        qwen4::PleTableMeta m;
        m.data_start = 0;
        m.tensor_offset = (int64_t) where.second;
        m.rows = (int64_t) t->shape[1];
        m.head_dim = (int) t->shape[0];
        m.type = shape_.ple_type;
        m.row_bytes = shape_.ple_row_bytes;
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

    // The resident estimate, once per load, on the one hook Engine::load() calls exactly once.  It is taken HERE,
    // before the arena claims any VRAM, so estimate_resident()'s weights + KV + scratch are compared with the
    // card's whole free VRAM.  Taken after the weights were uploaded it would count them twice: the tensors in
    // the sum and again in the free VRAM they had already taken.  The PLE table is streamed from disk and is
    // excluded by resident_tensor(), so the same verdict covers the PLE open path and does not need a second
    // refusal there: no path of the run may report a different fit than this one.
    {
        std::vector<qwen4::TensorBytes> tensors;
        gg_->each([&](const TensorInfo& t) {
            tensors.push_back({t.name, hyper::tensor_payload_bytes(t), t.type});
        });
        const qwen4::ResidentEstimate est =
            qwen4::estimate_resident(tensors, shape_, opt_.max_context, gg_->bytes());
        std::fprintf(stderr, "%s\n", qwen4::estimate_line(est).c_str());
        // A tensor the estimate could not size is refused by name, before any arena is claimed: the estimate and
        // the load must agree on the file, and a zero-byte row would have the load read past its row.
        if (!est.refusal.empty()) throw std::runtime_error(est.refusal);
        // The run's own reserve: --vram-reserve-mib when given, else the 128 MiB floor net_load::reserve_mib()
        // keeps for an unknown card.  The card-scaled reserve is settled later, by fill_expert_cache(), from the
        // card's total; this check runs before it, so it uses the smallest reserve the engine ever keeps.
        const int margin_mib = opt_.vram_reserve_mib >= 0 ? opt_.vram_reserve_mib : 128;
        // One card holds the whole file, so the whole estimate is that card's need.  In a layer split each card
        // holds a slice, and this sum (every shard's tensors) is not one card's: the line is printed, and the
        // verdict is left to the card that ends the model, which is the only one that can judge it.  The host KV
        // tier (--kv-host-mib) moves the KV term to host RAM and keeps only a slab in VRAM, so the whole-context
        // KV this estimate counts is not that arm's need: the line is printed and this verdict is not applied,
        // rather than refusing a file the tier would run.
        if (!split_ && opt_.kv_host_mib <= 0) {
            const int64_t free_mib = vram_free_mib();   // the engine's own query; no second cudaMemGetInfo here
            const qwen4::ResidentFit fit = qwen4::check_resident_fit(
                est, (uint64_t) std::max<int64_t>(free_mib, 0) << 20, (uint64_t) margin_mib << 20);
            if (fit.refuse) throw std::runtime_error(fit.message);
        }
    }
    load_dflash2();   // DFlash2 slice 2: plan + lane gate only when armed + a sidecar is open; arm off returns first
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
    // from the token ids of the call, which a replay would not see.  qwen4_replay.hpp holds the rule and why
    // modes 2 and 3 replay (both reach dense(), which copies from page-locked memory).  A host-only selector
    // (no workspace, or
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

/// DFlash2 slice 2b (TODO.md R2): validate the sidecar plan beside load_drafter().  Arm off returns
/// before df2_ is touched (zero opens, zero allocs beyond today's).  Arm on with no sidecar open
/// (--dflash2-model landed in runtime/cli/args.cpp; HYPER_QWEN4_DFLASH2 arm required, env seam in runtime/engine/load.cpp) also returns: no file is
/// touched and today's draft path runs byte for byte.  With a sidecar open, the lane gate and the
/// 81-tensor plan run here and the plan is stored; no tensor is uploaded in slice 2 - the file
/// stays mapped in df2_ and upload lands with the forward slice, so plan-only validation never
/// pays the weight cost.  The tap copy is slice 2c, not here.
void Qwen4::load_dflash2() {
    if (!qwen4::dflash2_enabled()) return;
    if (!df2_) return;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    int cc = 0, smem = 0, sms = 0;
    const bool lane_known = hyper::core::device_lane_facts(dev, cc, smem, sms);
    const hyper::core::GpuLane* lane = lane_known ? hyper::core::gpu_lane(cc) : nullptr;
    if (!lane || !lane->mma_f16)
        throw std::runtime_error("qwen4exp: dflash2 needs sm_75+: gpu_lane(cc)->mma_f16 is false for this card (sm_" +
                                 std::to_string(cc) + "); refused by name, no fallback tap");
    std::vector<std::string> present;
    df2_->each([&](const TensorInfo& t) { present.push_back(t.name); });
    // Numeric targets are not read until the design section-1 check names the sidecar metadata keys
    // (converter slice); the plan derives the tap count from fc.weight and hardcodes no layer.
    const Dflash2Plan plan = plan_dflash2([&](const std::string& n) { return df2_->find(n); }, present);
    if (!plan.refusal.empty()) throw std::runtime_error(plan.refusal);
    df2_plan_ = plan;
    std::fprintf(stderr, "hyper: qwen4exp: dflash2 sidecar planned: %d tensors in %d drafter layers, %d taps "
                         "(slice 2: no weight upload; upload lands with the forward slice)\n",
                 (int) df2_plan_.names.size(), df2_plan_.layers, df2_plan_.targets);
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

}  // namespace hyper
