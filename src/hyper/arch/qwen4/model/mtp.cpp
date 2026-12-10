// src/hyper/arch/qwen4/model/mtp.cpp - Qwen4-35B-A3B: the MTP drafter block path.
//
// Block 40's input projection, the kept rows, one guess a step and the batched attention branch.
// Split out of model/qwen4.cpp with every body verbatim (owner order 2026-12-09).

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
    // S9 in block 40: block_attend's fused write-back (when it ran) already computed this read's grouped
    // norm and its Q8_1 image, named through hc_tail_il_ == n_layer_ (never a trunk layer: the trunk loop
    // stops below n_layer_).  A refusal left the flag cleared, so this read runs today's norm unchanged.
    const bool ffn_normed = hc_tail_il_ == n_layer_ && hc_tail_rows_ == 1;
    hc_tail_il_ = -1;
    hc_tail_rows_ = 0;
    hc_mix(mtp_x_, B.hc_ffn_norm, B.hc_ffn_down_inject, B.hc_ffn_up, hc_b_ffn_, xn_, 1, xq_,
           ffn_normed ? hc_xh_ : nullptr);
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
    // S9 (HYPER_QWEN4_HC_MERGE_INJECT): the fused write-back first when this read's raw gate rows are live
    // in hc_u_ - it forms b from them and runs the head mixer's grouped norm in the same launch, which the
    // mixer below then reads instead of recomputing.  Every refusal (arm off, shape, a fused read that
    // claimed no raw rows) runs today's hc_combine on the stored b, and the mixer its own norm.
    bool head_normed = false;
    if (hc_raw_ok_ && hc_raw_rows_ == 1)
        head_normed = qwen4::hc_merge_inject_norm(mtp_x_, fo_, hc_u_, hc_raw_stride_, shape_.hc_lr,
                                                  fp(B.nextn_hc_norm), hc_xh_, xq_, hc, e, 1, rms_eps_, st_);
    if (!head_normed) qwen4::hc_combine(mtp_x_, fo_, hc_b_ffn_, hc, e, 1, st_);
    // The block's own head mixer (nextn.hc_head_*), no inject: the analogue of the trunk's final mixer.
    hc_mix(mtp_x_, B.nextn_hc_norm, B.nextn_hc_down, B.nextn_hc_up, nullptr, xn_, 1, nullptr,
           head_normed ? hc_xh_ : nullptr);
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    // The draft head over a candidate row set.  output.weight is 540 MB read in full a token, and every guess pays
    // it again; a guess only has to propose, and the accepted token is still sampled by the full head in eval(), so
    // scoring a bounded set of the conversation's own recent tokens cannot change the model's output distribution.
    // The set is the PLE position ring's tokens for this sequence, newest first, plus the token this step feeds.
    // HYPER_QWEN4_HEAD_SUBSET: on unless =0, so it arms the bounded head by default; a set below kHeadSubsetMin,
    // a head the kernel cannot take (not Q8_0, a scaled view), or a vocabulary no larger than the cap all take the
    // full head for that step.
    constexpr uint32_t kQ8_0 = 8;
    int32_t cand[qwen4::kHeadSubsetCap];
    int n_cand = 0;
    if (qwen4::head_subset_enabled() && head.type == kQ8_0 && head.scale == 1.0f && head.n_in % 32 == 0) {
        // A ring slot is a real token only when its tag is its position; a stale slot is skipped.  A run without
        // PLE has no ring, so it has no candidate set and takes the full head.
        int32_t recent[kPleRingRows];
        int n_recent = 0;
        const int s = bound();
        if (s >= 0 && (size_t) s < ple_ring_seq_.size()) {
            const PleRing& R = ple_ring_seq_[(size_t) s];
            if (R.tag.size() == (size_t) kPleRingRows) {
                for (int k = 1; k <= kPleRingRows; ++k) {
                    const int64_t p = pos - k;
                    if (p < 0) break;
                    const size_t slot = (size_t) (p % kPleRingRows);
                    if (R.tag[slot] != p) continue;
                    recent[n_recent++] = R.tok[slot];
                }
            }
        }
        n_cand = qwen4::head_subset_build(recent, n_recent, token, head.n_out, qwen4::kHeadSubsetCap, cand);
    }
    bool subset = qwen4::head_subset_ready(n_cand) && head.n_out > qwen4::kHeadSubsetCap;
    if (subset) {
        // The mask makes every row this step will not score -INFINITY, so an untouched row cannot win the sample;
        // the subset kernel then writes only the candidate rows.  The row ids travel through mtp_cat_, which
        // nextn.eh_proj finished with earlier in this step, so no new scratch is allocated a guess.
        quant_xn(1);
        ck(cudaMemcpyAsync(mtp_cat_, cand, (size_t) n_cand * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 head subset rows");
        qwen4::mtp_head_mask(logits_, head.n_out, st_);
        subset = qwen4::mtp_head_subset(head.p, xq_, (const int32_t*) mtp_cat_, logits_, head.n_in, head.n_out, n_cand,
                                        st_);
    }
    if (!subset) lin(head, xn_, logits_, 1);   // the full head, exactly as before the flag existed
    finish_logits(logits_, 1);
    // The block's four-stream state for the next guess of this round.
    ck(cudaMemcpyAsync(mtp_own_, mtp_x_, hce * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
       "qwen4 mtp state");
}

// Block 40's attention branch for n rows, the batched form of the stage draft_step() runs for one.  mtp_x_ holds
// the block's input rows (mtp_input() leaves one hc * n_embd four-stream residual a row): hc_mix reads them to the
// branch input, attn() attends the block's own KV and indexer caches at pos .. pos+n-1, and hc_combine writes the
// branch back into mtp_x_.  attn() applies the same rule here as for a trunk attention layer, so block 40 stays
// dense below the QSA budget and sparse above it.  When the rows belong to different sequences, the call runs
// a row at a time with that row's sequence bound and its own position, so no two sequences' draft rows collide;
// one sequence (or one row) keeps the single batched call.  The MoE, the nextn.hc_head mixer and the logits
// stay a row at a time in draft_step(): the engine's batch draft hook is still the single-stream nextn path,
// so a batched guess is not wired end to end yet.
void Qwen4::block_attend(int64_t pos, int n) {
    if (n <= 0) return;
    if (mtp_x_ == nullptr)
        throw std::logic_error("qwen4exp: block_attend was called without the drafter's scratch (--no-draft?)");
    Block& B = blocks_[(size_t) n_layer_];
    const int hc = shape_.hc, e = n_embd_;
    // A step's draft rows may belong to different sequences (Engine::rows_of_): one bound call at rows[0].pos
    // would write every row's KV and indexer entry into the one sequence the engine holds and read one
    // sequence's prefix, so two sequences' guesses collide.  When the rows cross sequences, run block 40 once a
    // row with that row's sequence bound and its own position, so each row's attention rows land in its own
    // sequence and its branch output comes back to its own row of mtp_x_.  One sequence, one row keeps the
    // single call below, byte for byte.
    bool cross = false;
    if (rows_of_ != nullptr && n_rows_of_ == n && n > 1) {
        for (int r = 1; r < n; ++r)
            if (rows_of_[r].seq != rows_of_[0].seq) {
                cross = true;
                break;
            }
    }
    if (!cross) {
        hc_mix(mtp_x_, B.hc_attn_norm, B.hc_attn_down_inject, B.hc_attn_up, hc_b_attn_, xn_, n, xq_);
        mtp_dense_ = true;
        attn(B, pos, n);
        mtp_dense_ = false;
        // S9 (HYPER_QWEN4_HC_MERGE_INJECT): the fused write-back first when this read's raw gate rows are
        // live in hc_u_, running the FFN read's grouped norm in the same launch; hc_tail_il_ == n_layer_
        // names it for draft_step(), the one caller that reads it (a batched caller ignores the flag and
        // recomputes its norm, so a stale flag is overwritten here or cleared at the trunk's first layer).
        // Every refusal runs today's hc_combine on the stored b.
        bool normed = false;
        if (hc_raw_ok_ && hc_raw_rows_ == n)
            normed = qwen4::hc_merge_inject_norm(mtp_x_, ao_, hc_u_, hc_raw_stride_, shape_.hc_lr,
                                                 fp(B.hc_ffn_norm), hc_xh_, xq_, hc, e, n, rms_eps_, st_);
        if (!normed) qwen4::hc_combine(mtp_x_, ao_, hc_b_attn_, hc, e, n, st_);
        hc_tail_il_ = normed ? n_layer_ : -1;
        hc_tail_rows_ = normed ? n : 0;
        return;
    }
    const size_t hce = (size_t) hc * (size_t) e;
    const int home = bound();
    for (int r = 0; r < n; ++r) {
        // Bind this row's sequence: attn() then stores the row's KV and indexer key in that sequence at its
        // own position and reads that sequence's prefix, exactly as the single-row draft does for one.
        hold(rows_of_[r].seq);
        float* const row = mtp_x_ + (size_t) r * hce;
        hc_mix(row, B.hc_attn_norm, B.hc_attn_down_inject, B.hc_attn_up, hc_b_attn_, xn_, 1, xq_);
        mtp_dense_ = true;
        attn(B, rows_of_[r].pos, 1);
        mtp_dense_ = false;
        // Fold the row's branch output back into its own mtp_x_ row before the next row binds its sequence.
        // S9: the fused form first on this row's raw gate rows; its norm lands in hc_xh_'s first row and the
        // next row's read overwrites it, and no caller reads it (the batched hook recomputes its norm), so
        // the cross-sequence path claims no precomputed norm.  Every refusal runs today's hc_combine.
        bool normed = false;
        if (hc_raw_ok_ && hc_raw_rows_ == 1)
            normed = qwen4::hc_merge_inject_norm(row, ao_, hc_u_, hc_raw_stride_, shape_.hc_lr,
                                                 fp(B.hc_ffn_norm), hc_xh_, xq_, hc, e, 1, rms_eps_, st_);
        if (!normed) qwen4::hc_combine(row, ao_, hc_b_attn_, hc, e, 1, st_);
    }
    hc_tail_il_ = -1;
    hc_tail_rows_ = 0;
    // Leave the sequence the call found bound, so the caller's remaining rows (embedding, MoE, head) still
    // run against the buffers it staged them in.
    hold(home);
}

}  // namespace hyper
