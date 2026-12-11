// src/hyper/arch/qwen4/model/block.cpp - Qwen4-35B-A3B: the per-block forward pieces.
//
// The gated delta net, the hyper-connection mixer, the shared expert, the router wrappers, the layer
// head and tail, the final mixer and the block key.  Split out of model/qwen4.cpp with every body
// verbatim (owner order 2026-12-09).

#include "qwen4.hpp"

#include "model/geometry.hpp"
#include "kernels/gdn/gdn_mma.hpp"
#include "kernels/native/native_mmvq.hpp"
#include "gdn/qwen4_gdn.hpp"
#include "hyper_connections/qwen4_hc.hpp"
#include "hyper_connections/qwen4_hc2.hpp"
#include "qwen4_math.hpp"
#include "qwen4_meta.hpp"
#include "drafter/qwen4_mtp.hpp"
#include "experts/qwen4_shexp.hpp"
#include "experts/shexp_fold.hpp"
#include "ple/qwen4_ple.hpp"
#include "ple/qwen4_ple_block.hpp"
#include "attention/qwen4_attend_mask.hpp"
#include "attention/qwen4_attend_flash.hpp"
#include "attention/qwen4_qsa.hpp"
#include "qwen4_profile.hpp"

#include "runtime/runtime.hpp"
#include "kernels/misc/kernels.hpp"
#include "gdn/qwen4_gdn_wide64.hpp"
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

// The multi-token half of the head tile (kernels/misc/kernels.cu, q8_0_head_tile_tokens): ROWS weight rows a
// block over up to eight token images, the weight block read once for all of them.  Declared here rather than
// in kernels.hpp because this arm has one caller; the header is outside this change.
bool q8_0_head_tile_tokens(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int rows, int tokens,
                           void* stream);

namespace {

using qwen4::Profile;
using qwen4::Stage;

constexpr uint32_t kTypeQ8_0 = 8;   // ggml's Q8_0, the type of every dense projection of the layer head

// The layer head's Q8_0 GEMVs at a decode call: 8 output rows a block, the activation block read once and used
// eight times (kernels/misc/kernels.cu, q8_0_head_tile; q8_0_head_tile_tokens for a 2..8-row window).  Every
// output is the one-row kernel's to the bit.  HYPER_QWEN4_HEAD_TILE is the A/B arm: unset or 1 = 8 rows, 4 = 4
// rows, 0 = the old launch, exactly.
int head_tile_rows() {
    static const int rows = [] {
        const char* v = std::getenv("HYPER_QWEN4_HEAD_TILE");
        if (v == nullptr || v[0] == '\0') return 8;
        const int n = std::atoi(v);
        if (n == 0) return 0;
        return n == 4 ? 4 : 8;
    }();
    return rows;
}

// The layer tail's write-back and the next layer's grouped norm in one launch (hc_combine_norm_q8, the same twin
// layer_head already uses for its own write-back).  Default on: it deletes one submission a block.  The kernel is
// hc_combine then hc_norm_q8 in their order, so r, xh and the Q8_1 image are those two launches' bytes.
// HYPER_QWEN4_TAIL_FUSE=0 restores the pair (write-back, then the next layer's norm).
bool tail_fuse_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_TAIL_FUSE");
        return v == nullptr || !(v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

}  // namespace

// The gated delta net.  One projection gives q, k, v and the output gate; a convolution over the last four
// tokens mixes q|k|v; the delta rule walks the state; the output is rms-normed, scaled and gated with
// sigmoid(z), which is the one number this family does differently (qwen4_math.hpp).
void Qwen4::gdn(Block& B, int n) {
    // q|k|v and z read the same token image: one launch where the format and the row count allow (a launch a
    // block, ~30 a token), the two layer-head projections otherwise.  HYPER_QWEN4_GDN_SLOTS=0 keeps them apart.
    // Multi-row needs the multi-column kernel, which has no two-width form, so the fused entry declines there.
    const bool qz_one = B.wqkv.scale == 1.0f && B.wz.scale == 1.0f && B.wqkv.type == B.wz.type &&
                        B.wqkv.n_in == B.wz.n_in && kernels::native_mmvq_splitk() <= 1 &&
                        qwen4::gdn_project_qkv_z((int) B.wqkv.type, B.wqkv.p, B.wz.p, xq_, proj_, z_, n,
                                                 B.wqkv.n_in, B.wqkv.n_out, B.wz.n_out, st_);
    if (!qz_one) {
        lin_head(B.wqkv, xn_, proj_, n, xq_);
        lin_head(B.wz, xn_, z_, n, xq_);
    }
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
    // A batched head call may carry rows from several sequences.  Everything above (q|k|v, z, beta, alpha) reads
    // only the row's token image and is already row-wide, but conv4_silu/gdn_step/gdn_fused read and write one
    // sequence's recurrent state (B.past, B.s, both places in state_), so those rows cannot share one recurrence:
    // each row runs it alone against its own sequence's state.
    bool two_seqs = false;
    if (rows_of_ != nullptr && n_rows_of_ == n)
        for (int r = 1; r < n; ++r)
            if (rows_of_[r].seq != rows_of_[0].seq) two_seqs = true;
    if (two_seqs) {
        // The same kernel family the n-row call above would take, so a row's arithmetic matches its sequence's
        // bound path; only the state base and the snapshot place are the row's own.
        const bool fused_one = gdn_fused_ && qwen4::gdn_use_fused(n);
        for (int r = 0; r < n; ++r) {
            const Row& row = rows_of_[r];
            float* past = seq_state(row.seq, B.past);
            float* s = seq_state(row.seq, B.s);
            // A row's snapshot place is the one step() bound to the row (Row::snap), not the bound sequence's
            // snap_at_; the bit is the row's own, so a guessed row still leaves the state it must undo.
            float* conv_snap = row.snap ? row.snap + (B.past - state_) : nullptr;
            float* state_snap = row.snap ? row.snap + (B.s - state_) : nullptr;
            const unsigned row_bits = row.snap ? 1u : 0u;
            float* z = z_ + (size_t) r * d_inner_;
            float* out = gated_ + (size_t) r * d_inner_;
            if (fused_one) {
                qwen4::gdn_fused(proj_ + (size_t) r * conv_dim_, past, fp(B.conv),
                                 alpha_ + (size_t) r * v_heads_, beta_ + (size_t) r * v_heads_, fp(B.dt), fp(B.a),
                                 s, z, fp(B.norm), out, s_dim_, v_heads_, k_heads_, 1, rms_eps_, st_, conv_snap,
                                 state_snap, rec_n_, row_bits);
            } else {
                float* qkv = qkv_ + (size_t) r * conv_dim_;
                conv4_silu(proj_ + (size_t) r * conv_dim_, past, fp(B.conv), qkv, conv_dim_, 1, st_, conv_snap,
                           rec_n_, row_bits);
                gdn_step(qkv, alpha_ + (size_t) r * v_heads_, beta_ + (size_t) r * v_heads_, fp(B.dt), fp(B.a), s,
                         ones_, fp(B.norm), out, s_dim_, v_heads_, k_heads_, 1, rms_eps_, st_, state_snap, rec_n_,
                         row_bits);
                axpy(out, 1.f / qwen4::kSiluOne, out, d_inner_, false, st_);
                mul_sigmoid(out, z, d_inner_, 1, d_inner_, false, st_);
            }
        }
    } else if (gdn_fused_ && qwen4::gdn_use_fused(n)) {
        // Few rows (a decode call): one launch instead of four, same arithmetic, and the sigmoid(z) gate is
        // fused in.  The snapshots take the chain's two bases and the real bit, never a null with 0.
        // S4c: under the row-table gates (the arm that allocates d_rowtab_, the table live, this call's rows
        // being exactly the published Row list of one sequence - !two_seqs) the snapshot bit and slot are read
        // per row from the device table, so a captured head survives a snapshot row.  Any gate fail, and rows
        // without the table, keep today's scalars byte for byte.
        const bool tab = d_rowtab_ != nullptr && rows_of_ != nullptr && n_rows_of_ == n;
        if (tab)
            qwen4::gdn_fused_tab(proj_, B.past, fp(B.conv), alpha_, beta_, fp(B.dt), fp(B.a), B.s, z_, fp(B.norm),
                                 gated_, s_dim_, v_heads_, k_heads_, n, rms_eps_, st_,
                                 snap ? step_snap_ + (B.past - state_) : nullptr,
                                 snap ? step_snap_ + (B.s - state_) : nullptr, rec_n_, bits, d_rowtab_, 0);
        else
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
        // HYPER_QWEN4_GDN_WIDE64 (off): the BF16 hi/lo MMA scan with the sigmoid(z) gate in its epilogue, for a
        // call wide enough to amortise the tensor-core set-up.  It writes the gated output itself, so the axpy
        // and mul_sigmoid below are skipped when it runs; a snapshot call and a recording stay on the chain,
        // which is what the bit exists for.  Not bitwise with gdn_step (BF16 hi/lo drops the lo*lo term), so
        // gdn_fused_ stays the fallback and this arm is the owner's A/B only.
        bool wide = false;
        if (!done && snap_bits_ == 0 && !recording_ && qwen4::gdn_wide64_on() && n >= 16 &&
            qwen4::gdn_wide64_shape_ok(s_dim_, v_heads_, k_heads_, n)) {
            wide = qwen4::gdn_wide64_step(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), B.s, z_, fp(B.norm), gated_,
                                          s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
        }
        if (!done && !wide)
            gdn_step(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), B.s, ones_, fp(B.norm), gated_, s_dim_, v_heads_,
                     k_heads_, n, rms_eps_, st_, snap ? snap + (B.s - state_) : nullptr, rec_n_, bits);
        // undo the constant silu(1) gdn_step() applied, then apply the file's sigmoid(z)
        if (!wide) {
            axpy(gated_, 1.f / qwen4::kSiluOne, gated_, n * d_inner_, false, st_);
            mul_sigmoid(gated_, z_, d_inner_, n, d_inner_, false, st_);
        }
    }
    lin(B.wo, gated_, ao_, n);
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
    // S9 (HYPER_QWEN4_HC_MERGE_INJECT): a read whose down product lands in hc_u_ leaves this call's raw inject
    // gate rows there (u[t*stride + lr + c]), and the write-back can form b = 2*sigmoid(raw/4) from them instead
    // of reading hc_b_*.  The two fused reads below fold that product into their own blocks and never write
    // hc_u_, so the flag stays false there and the write-back keeps the stored b.  keep_raw() runs right after
    // each down product, so no later branch can claim a raw row it did not leave.
    hc_raw_ok_ = false;
    hc_raw_rows_ = 0;
    hc_raw_stride_ = 0;
    auto keep_raw = [&] {
        // Read once, in hc_merge_inject_enabled(): with the arm off a read pays no store and the site never asks.
        if (!qwen4::hc_merge_inject_enabled()) return;
        hc_raw_ok_ = true;
        hc_raw_rows_ = n;
        hc_raw_stride_ = stride;
    };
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
        lin_head(down_inject, xh_in, hc_u_, n, xq_);
        keep_raw();
        if (qwen4::hc_pre_q8(hc_u_, hc_lo_, b, q8_, hc, lr, stride, n, st_)) {
            lin_head(up, hc_lo_, hc_gate_, n, q8_);
            mean(xh_in);
            return;
        }
        qwen4::hc_pre(hc_u_, hc_lo_, b, hc, lr, stride, n, st_);
        lin(up, hc_lo_, hc_gate_, n);
        mean(xh_in);
        return;
    }
    // A decode window's rows: both products are GEMVs, so the grouped norm, the down product with its
    // epilogues, and the up product folded into the gated mean (with h0's Q8_1 image in the same launch) run as
    // hc_read_fused (qwen4_hc.cu): three launches, each tiled over its output rows, against the five calls, and
    // no separate hc_mean_q8 launch.  The fused read reuses hc_read_fused_q8's shape gate so the two cannot drift.
    // HYPER_QWEN4_HC_FUSED=0 is the control arm, restoring hc_norm_q8 + lin + hc_pre_q8 + lin + hc_mean_q8 below.
    if (qwen4::hc_read_fused_q8(n) && qwen4::hc_read_fused_enabled() && down_inject.type == kGgmlQ8_0 &&
        up.type == kGgmlQ8_0 && down_inject.n_in == hc * e && down_inject.n_out == lr + hc && up.n_in == lr &&
        up.n_out == hc * e) {
        qwen4::hc_read_fused(resid, fp(norm), down_inject.p, up.p, hc_xh_, hc_lo_, b, h0, q8_h0 ? h0_q8 : nullptr,
                             hc, e, lr + hc, n, rms_eps_, st_);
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
        lin_head(down_inject, hc_xh_, hc_u_, n, q8_);
        keep_raw();
        if (qwen4::hc_pre_q8(hc_u_, hc_lo_, b, q8_, hc, lr, stride, n, st_)) {
            lin_head(up, hc_lo_, hc_gate_, n, q8_);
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
    keep_raw();
    qwen4::hc_pre(hc_u_, hc_lo_, b, hc, lr, stride, n, st_);
    lin(up, hc_lo_, hc_gate_, n);
    mean(hc_xh_);
}

void Qwen4::quant_xn(int n) { kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_); }

// A layer-head product at a decode call: the tiled launch when the weight is Q8_0 and the caller already holds the
// rows' Q8_1 image, else lin() unchanged.  Eight weight rows a block (four with HYPER_QWEN4_HEAD_TILE=4), the
// activation block read once for all of them, and every output the one-row kernel's to the bit
// (kernels/misc/kernels.cu, q8_0_head_tile).  At 2..8 token rows the token image is the only thing that changes:
// q8_0_head_tile_tokens walks all of them in the same block and reads each weight block once for the window, so
// the weights are not the 2.2 KiB-a-block one-row read native_mmvq still runs a decode window at.  Amortising the
// activation was never the missing piece; the work a block was.  Two reasons a call keeps the old path: a product
// whose activation is only in floats (the GDN's wo, the shared expert's down product) has no image to reuse here,
// and an armed HYPER_QWEN4_SPLITK is the older split-K experiment, which must be measured on its own rather than
// shadowed.  HYPER_QWEN4_HEAD_TILE=0 is the A/B arm and keeps every row count on the old path.
void Qwen4::lin_head(const Dev& w, const float* x, float* y, int n, const void* xq) {
    const int rows = head_tile_rows();
    if (rows != 0 && n >= 1 && n <= 8 && xq != nullptr && w.scale == 1.0f && w.type == kTypeQ8_0 &&
        kernels::native_mmvq_splitk() <= 1) {
        if (n == 1) {
            if (q8_0_head_tile(w.p, xq, y, w.n_in, w.n_out, rows, st_)) return;
        } else if (q8_0_head_tile_tokens(w.p, xq, y, w.n_in, w.n_out, rows, n, st_)) {
            return;
        }
    }
    lin(w, x, y, n, xq);
}

// The vocabulary head's product: the largest read a token makes (151k weight rows).  At a decode call the tiled
// launch reads each Q8_0 block once for the whole window instead of once a row, which is the same tile the layer
// head already runs, so the head takes it too when it can.  The tile needs the rows' Q8_1 image, which lin() would
// build on its own anyway, so this quantises once here and hands it over; above the tile's eight rows, or for a
// weight the tile does not take, lin() is the path and the bytes are the base's.  n = 1 stays on the tile: the
// one-column tile is recorded as reproducing native_mmvq's sum exactly (block.cpp, lin_head), so the token is the
// same bit for bit.  HYPER_QWEN4_HEAD_TILE=0 is the control: this takes lin() and issues no extra launch.
void Qwen4::output_lin(const Dev& w, const float* x, float* y, int n) {
    if (n >= 1 && n <= 8 && head_tile_rows() != 0 && w.scale == 1.0f && w.type == kTypeQ8_0 &&
        w.n_in == n_embd_ && kernels::native_mmvq_splitk() <= 1) {
        kernels::native_quantize_q8_1(x, xq_, n_embd_ * n, 1, st_);
        lin_head(w, x, y, n, xq_);
        return;
    }
    lin(w, x, y, n);
}

// The draft half of the head: a row that only proposes a guess may score the conversation's own recent rows
// instead of the whole 540 MB output.weight (drafter/qwen4_mtp.hpp, HYPER_QWEN4_HEAD_SUBSET=1).  A guess is
// checked by the trunk and the accepted token's sample is the trunk's full head (output_lin()), so a bounded
// candidate set here cannot change the model's output distribution.  Every other condition - the flag unset, a
// head the subset kernel cannot take, a set below kHeadSubsetMin, a vocabulary no larger than the cap - falls
// back to output_lin() unchanged, so an unarmed run issues exactly today's calls and bytes.
void Qwen4::output_lin_draft(const Dev& w, const float* x, float* y, int n) {
    if (!qwen4::head_subset_enabled() || w.type != kTypeQ8_0 || w.scale != 1.0f || w.n_in % 32 != 0 ||
        mtp_cat_ == nullptr) {
        output_lin(w, x, y, n);
        return;
    }
    // The candidates: the bound sequence's own PLE position ring, newest first.  A stale slot is skipped, and a
    // run with no PLE ring has no known token, so head_subset_ready() leaves the step on the full head.
    int32_t recent[kPleRingRows];
    int n_recent = 0;
    const int s = bound();
    if (s >= 0 && (size_t) s < ple_ring_seq_.size()) {
        const PleRing& R = ple_ring_seq_[(size_t) s];
        if (R.tag.size() == (size_t) kPleRingRows) {
            for (int k = 1; k <= kPleRingRows; ++k) {
                const int64_t p = pos_ - k;
                if (p < 0) break;
                const size_t slot = (size_t) (p % kPleRingRows);
                if (R.tag[slot] != p) continue;
                recent[n_recent++] = R.tok[slot];
            }
        }
    }
    int32_t cand[qwen4::kHeadSubsetCap];
    const int n_cand = qwen4::head_subset_build(recent, n_recent, -1, w.n_out, qwen4::kHeadSubsetCap, cand);
    if (!qwen4::head_subset_ready(n_cand) || w.n_out <= qwen4::kHeadSubsetCap) {
        output_lin(w, x, y, n);
        return;
    }
    // mtp_cat_ is the drafter's input scratch, finished by the time any draft head runs; the row ids ride it the
    // way model/mtp.cpp does, so no new buffer is allocated a token.  The mask makes every row this step does not
    // score -INFINITY, so an untouched row can never win the sample.
    ck(cudaMemcpyAsync(mtp_cat_, cand, (size_t) n_cand * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
       "qwen4 head subset rows");
    for (int r = 0; r < n; ++r) {
        float* row = y + (size_t) r * w.n_out;
        kernels::native_quantize_q8_1(x + (size_t) r * n_embd_, xq_, n_embd_, 1, st_);
        qwen4::mtp_head_mask(row, w.n_out, st_);
        if (!qwen4::mtp_head_subset(w.p, xq_, (const int32_t*) mtp_cat_, row, w.n_in, w.n_out, n_cand, st_)) {
            // The kernel refused the shape: recompute every row on the full head rather than leave a masked logit.
            output_lin(w, x, y, n);
            return;
        }
    }
}

void Qwen4::output_head(Engine& e, const Dev& w, const float* x, float* y, int n, bool draft) {
    Qwen4& q = static_cast<Qwen4&>(e);
    if (draft) q.output_lin_draft(w, x, y, n);
    else q.output_lin(w, x, y, n);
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
    // A fused tail (layer_tail) already wrote this layer's grouped norm into hc_xh_ and its Q8_1 image into xq_,
    // one launch instead of two.  It is taken only when the flag names this layer and these rows, and never when
    // the PLE changes r_ first or this is the call's first layer (whose tail did not run in this call).  Any other
    // case clears it and runs the norm, so a stale flag can only cost the launch it was meant to save.
    if (il == lo_) {
        hc_tail_il_ = -1;
        hc_tail_rows_ = 0;
    }
    const bool tail_norm = hc_tail_il_ == il && hc_tail_rows_ == n && n <= qwen4::kHcFastRows &&
                           !(il == 1 && ple_on_);
    hc_tail_il_ = -1;
    hc_tail_rows_ = 0;
    // The per-layer embedding sits at the top of block 1, before its delta-net sublayer: it reads the
    // four-stream residual and adds its result to all four streams.
    // Issue this call's PLE pages at the first layer, so they fault under layer 0 instead of blocking
    // ple_apply() at layer 1 (2026-12-10 latency audit; advisory, gather() reaps).  With
    // HYPER_QWEN4_PLE_EARLY_ISSUE=1 the forward already issued them before the embed, and the flag it set is
    // consumed here: a second ahead() would reap the first batch, which waits.  Unset, the flag is never set
    // and this is the issue point it always was.
    if (il == lo_ && lo_ + 1 == 1 && ple_on_) {
        const bool issued_early = ple_early_issued_;
        ple_early_issued_ = false;
        if (!issued_early) ple_issue_ahead(n);
    }
    if (il == 1 && ple_on_) ple_apply(n);
    {
        Profile::Dev dev(Stage::HcAttn, st_, n);
        hc_mix(r_, L.attn_norm, B.hc_attn_down_inject, B.hc_attn_up, hc_b_attn_, xn_, n, xq_,
               tail_norm ? hc_xh_ : nullptr);
    }
    // DMTP tap (TODO.md R3 slice 2; dmtp-tap-slice2-design.md section 1): xn_ here is the post-HC-mix,
    // pre-attention branch input - the source string's "post_next_hc_mix" site, taken after hc_mix wrote it
    // and before the branch split below reads it.  One read-only device copy queued on st_, so it reads
    // exactly the bytes that launch left; it writes no trunk buffer and changes no launch's arguments.  Arm
    // off is one cached bool here: no call, no branch.  The FFN twin (the second hc_mix below) is NOT
    // tapped: the design takes the block input and refuses the other reading by name.
    if (qwen4::dmtp_tap_enabled()) dmtp_tap(il, n);
    // DFlash2 tap (TODO.md R2 slice 2c; dflash2-slice2-design.md section 1): the same read-only site as
    // the DMTP tap above - xn_ between the attn hc_mix and the branch split, before the FFN hc_mix below
    // overwrites it - into the DFlash2 slot-major buffer, never a trunk buffer. Arm off is one cached
    // bool here (no call taken); the tap layer is derived in dflash2_tap() (il == target + 1) and every
    // other layer skips there.
    if (qwen4::dflash2_enabled()) dflash2_tap(il, n);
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
    // S9: HYPER_QWEN4_HC_MERGE_INJECT=1 takes hc_merge_inject_norm first, the same one launch with b formed from
    // the read's own raw gate rows in hc_u_ instead of read back from hc_b_attn_; its r, xh and image are
    // hc_combine_norm_q8's bit for bit.  Any refusal - the arm off, a shape that is not 4/256/2048, a read that
    // left no raw rows (the two fused reads) - runs the pair below unchanged.
    bool combined = false;
    {
        Profile::Dev dev(Stage::HcAttn, st_, n);
        if (hc_raw_ok_ && hc_raw_rows_ == n)
            combined = qwen4::hc_merge_inject_norm(r_, ao_, hc_u_, hc_raw_stride_, shape_.hc_lr, fp(L.ffn_norm),
                                                   hc_xh_, xq_, shape_.hc, n_embd_, n, rms_eps_, st_);
        if (!combined)
            combined = qwen4::hc_combine_norm_q8(r_, ao_, hc_b_attn_, fp(L.ffn_norm), hc_xh_, xq_, shape_.hc,
                                                 n_embd_, n, rms_eps_, st_);
        if (!combined) qwen4::hc_combine(r_, ao_, hc_b_attn_, shape_.hc, n_embd_, n, st_);
    }
    {
        Profile::Dev dev(Stage::FfnHc, st_, n);
        hc_mix(r_, L.ffn_norm, B.hc_ffn_down_inject, B.hc_ffn_up, hc_b_ffn_, xn_, n, xq_,
               combined ? hc_xh_ : nullptr);
    }
    dbg("ffn_in", il, xn_, n_embd_);
    // The expert gap starts here, before moe_router launches its gate GEMV and D2H copies: the profile's
    // stated intent (qwen4_profile.hpp) is that the gap is routing, shared expert, staging and routed
    // experts together, so the router's device time belongs in the experts bucket, not in idle.  The
    // event is recorded only under prof_here (off: no call taken); real launches keep their order.
    if (prof_here) prof.head_done(st_);
    if (!batched(L, n)) moe_router(L, n);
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
        // The write-back and the next layer's norm: two launches (hc_combine, then hc_norm_q8 inside the next
        // layer's hc_mix), or one (hc_combine_norm_q8 writes r, xh and its Q8_1 image).  The fused twin is the
        // same functions that one, in their order (qwen4_hc.cu), so r and xh are bit for bit the pair's and the
        // image is native_quantize_q8_1's.  The next block's read then skips its norm launch and reads hc_xh_/xq_.
        // S9: HYPER_QWEN4_HC_MERGE_INJECT=1 takes hc_merge_inject_norm in its place, under the same window: the
        // same one launch with b formed from this read's raw gate rows in hc_u_ instead of read back from
        // hc_b_ffn_, and the same r, xh and image.  A refusal runs the pair below unchanged.
        bool fused = false;
        if (hc_raw_ok_ && hc_raw_rows_ == n && il + 1 < hi_ && n > 0 && n <= qwen4::kHcFastRows)
            fused = qwen4::hc_merge_inject_norm(r_, fo_, hc_u_, hc_raw_stride_, shape_.hc_lr,
                                                fp(layers_[(size_t) il + 1].attn_norm), hc_xh_, xq_, shape_.hc,
                                                n_embd_, n, rms_eps_, st_);
        if (fused) {
            hc_tail_il_ = il + 1;
            hc_tail_rows_ = n;
        }
        if (!fused && tail_fuse_on() && il + 1 < hi_ && n > 0 && n <= qwen4::kHcFastRows) {
            fused = qwen4::hc_combine_norm_q8(r_, fo_, hc_b_ffn_, fp(layers_[(size_t) il + 1].attn_norm), hc_xh_, xq_,
                                              shape_.hc, n_embd_, n, rms_eps_, st_);
            hc_tail_il_ = fused ? il + 1 : -1;
            hc_tail_rows_ = fused ? n : 0;
        }
        if (!fused) {
            hc_tail_il_ = -1;
            hc_tail_rows_ = 0;
            qwen4::hc_combine(r_, fo_, hc_b_ffn_, shape_.hc, n_embd_, n, st_);
        }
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
    // HYPER_QWEN4_SHEXP_FOLD=1: the six calls as two launches (experts/shexp_fold.cu).  The gate/up grid writes the
    // shared expert's swiglu and Q8_1 image and the scalar gate's dot, the down grid writes its product times that
    // gate's sigmoid, so the layer loses four launches a block.  Two things make it the chain's own arithmetic: the
    // gate dot is gemv_kernel<float>'s 512-thread walk and block tree (what lin(sh_gate_inp) at n < kStageRows is),
    // and the multiply is mul_sigmoid_kernel's own.  Anything else - a prompt batch, a gate row that is not F32 or
    // carries a scale, a type or shape the fold has no row for - keeps the six calls below, in their own order.
    static const bool shexp_fold_on = [] {
        const char* v = std::getenv("HYPER_QWEN4_SHEXP_FOLD");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (shexp_fold_on && n > 0 && n < kStageRows && xn_ != nullptr && xq_ != nullptr && h_ != nullptr &&
        sg_ != nullptr && blocks_[(size_t) il].sh_gate_inp.type == kTypeF32 &&
        blocks_[(size_t) il].sh_gate_inp.scale == 1.0f && blocks_[(size_t) il].sh_gate_inp.n_out == 1 &&
        blocks_[(size_t) il].sh_gate_inp.n_in == n_embd_ && L.sh_gate.n_in == n_embd_ &&
        L.sh_gate.n_out == n_ff_shexp_ && L.sh_up.n_in == n_embd_ && L.sh_up.n_out == n_ff_shexp_ &&
        L.sh_down.n_in == n_ff_shexp_ && L.sh_down.n_out == n_embd_ &&
        (int) L.sh_down.type == qwen4::shexp_fold_down_type((int) L.sh_gate.type) &&
        qwen4::shexp_fold_supported(n_ff_shexp_, n_embd_, (int) L.sh_gate.type)) {
        qwen4::ShexpFoldArgs a;
        a.xq_q8_1 = xq_;
        a.xn = xn_;
        a.sh_gate = L.sh_gate.p;
        a.sh_up = L.sh_up.p;
        a.sh_down = L.sh_down.p;
        a.gate_inp = fp(blocks_[(size_t) il].sh_gate_inp);
        a.clamp = clamp_shexp_[(size_t) il];
        a.n_embd = n_embd_;
        a.n_ff = n_ff_shexp_;
        a.n_tok = n;
        a.gu_type = (int) L.sh_gate.type;
        a.d_type = (int) L.sh_down.type;
        a.sh_hq = h_;
        a.sh_sig = sg_;
        a.sh_out = fo_;
        a.stream = st_;
        if (qwen4::shexp_fold_launch(a)) return;
    }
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
    lin_head(L.sh_gate, xn_, g_, n, xq_);
    lin_head(L.sh_up, xn_, u_, n, xq_);
    swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
    lin(L.sh_down, h_, fo_, n);
    lin(blocks_[(size_t) il].sh_gate_inp, xn_, sg_, n);
    mul_sigmoid(fo_, sg_, n_embd_, n, 1, true, st_);
}

}  // namespace hyper
