// src/hyper/arch/qwen4/drafter/qwen4_mtp.hpp - the one packing step block 40 needs and the base has no kernel for.
//
// Block 40's input projection (nextn.eh_proj, [4096, 2048]) takes the concatenation of the normed token
// embedding and one normed hyper-connection stream, per stream.  The two halves are produced by rms_norm and
// hc_norm into separate buffers, so one small kernel interleaves them into the rows lin() reads.  This is the
// unit's own file (owner decision 2026-12-04); it is not the inherited PLE or MTP code.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace hyper::qwen4 {

#if defined(__CUDACC__)
#define QWEN4_MTP_HD __host__ __device__
#else
#define QWEN4_MTP_HD
#endif

/// How many floats the pack writes for `rows` tokens: rows*hc rows of 2e each, never more.
QWEN4_MTP_HD inline long long mtp_pack_total(int e, int hc, int rows) {
    return (long long) rows * hc * 2LL * e;
}

/// One float of the pack.  Row (t*hc + s) is [enorm(embedding t) ; hnorm(stream s of token t)]: the first
/// e lanes read the token embedding (the same for every stream), the next e read that stream's residual.
QWEN4_MTP_HD inline float mtp_pack_value(const float* en, const float* hn, long long row, int lane, int e,
                                         int hc) {
    if (lane < e) return en[(row / hc) * e + lane];
    return hn[row * e + (lane - e)];
}

/// cat[(t*hc + s) * 2e + i] = i < e ? en[t*e + i] : hn[(t*hc + s)*e + (i - e)], for rows tokens.
void mtp_pack(const float* en, const float* hn, float* cat, int e, int hc, int rows, void* stream);

// The draft head's candidate row set (HYPER_QWEN4_HEAD_SUBSET=1, off by default).
//
// output.weight is 540 MB read in full for every token, and a draft step reads it again for every guess.  The
// drafter proposes a token, it never appends one: a guess is checked by the full head on the verify pass, and the
// accepted token's own sample is the trunk's full head, so scoring a candidate set here cannot change the model's
// output distribution.  Only the rows in the set are read; every other row is masked to -inf so it can never win
// the sample.  The set is the conversation's own recent tokens (the PLE position ring, newest first) plus the token
// this step feeds, capped; with no draft-vocabulary tensor in the file that is the whole source.  Fewer than
// kHeadSubsetMin known tokens is not a candidate set at all, so that step takes the full head unchanged.
constexpr int kHeadSubsetMin = 8;    ///< below this many known rows, the step reads the full head
constexpr int kHeadSubsetCap = 64;   ///< the most rows one draft step may score

/// The flag's value, read once and cached.  "1" arms the subset; unset or anything else keeps today's full head.
inline bool head_subset_on(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
inline bool head_subset_enabled() {
    static const bool on = head_subset_on(std::getenv("HYPER_QWEN4_HEAD_SUBSET"));
    return on;
}
/// A step may take the subset only when the set is at least kHeadSubsetMin and no more than the cap.
inline bool head_subset_ready(int n_rows) { return n_rows >= kHeadSubsetMin && n_rows <= kHeadSubsetCap; }

/// Build the candidate rows, newest first: `add_tok` (the token this step feeds) then `recent[0..n_recent)`, with
/// duplicates and ids outside [0, max_row) dropped.  Returns the rows written, at most `cap`.  A row id is the
/// token id: the head's row i scores token i, so the scatter writes logit i.
inline int head_subset_build(const int32_t* recent, int n_recent, int32_t add_tok, int max_row, int cap, int32_t* out) {
    int n = 0;
    const auto push = [&](int32_t t) {
        if (t < 0 || t >= max_row || n >= cap) return;
        for (int i = 0; i < n; ++i)
            if (out[i] == t) return;
        out[n++] = t;
    };
    push(add_tok);
    for (int i = 0; i < n_recent; ++i) push(recent[i]);
    return n;
}

/// The host mirror of the two device calls, for the numeric test: copy the candidate rows' scores to `out` and
/// mark every other row -inf.  An untouched row is -INFINITY, which no sampler can pick over a finite score.
inline void head_subset_keep(const float* full, float* out, int n_out, const int32_t* rows, int n_rows) {
    for (int i = 0; i < n_out; ++i) out[i] = -INFINITY;
    for (int c = 0; c < n_rows; ++c) {
        const int r = rows[c];
        if (r >= 0 && r < n_out) out[r] = full[r];
    }
}

/// The first of the largest, as likeliest() takes it.  -1 when the buffer is empty.
inline int head_subset_argmax(const float* v, int n) {
    int at = -1;
    float best = -INFINITY;
    for (int i = 0; i < n; ++i)
        if (at < 0 || v[i] > best) at = i, best = v[i];
    return at;
}

/// Score `n_rows` candidate weight rows (Q8_0) against the Q8_1 image, writing logits[row] for each.  The rows may
/// be in any order; every other logit is left as the caller's mask wrote it.  False when the shape cannot take the
/// kernel, so the caller falls back to the full head for that step.  A row outside the matrix is skipped by the
/// kernel (the host builder already filtered the set), never scored into a neighbouring logit.
bool mtp_head_subset(const void* weights, const void* x_q8_1, const int32_t* rows, float* logits, int n_in, int n_out,
                     int n_rows, void* stream);

/// Set the first n_out logits to -INFINITY: the untouched rows of a subset step.
void mtp_head_mask(float* logits, int n_out, void* stream);

#ifndef __CUDACC__
/// A host reference over explicit arrays, for the numeric test.  Not used by the engine.
inline void mtp_pack_ref(const float* en, const float* hn, float* cat, int e, int hc, int rows) {
    const long long total = mtp_pack_total(e, hc, rows);
    for (long long i = 0; i < total; ++i) {
        const long long row = i / (2LL * e);
        const int lane = (int) (i - row * 2LL * e);
        cat[i] = mtp_pack_value(en, hn, row, lane, e, hc);
    }
}
#endif

}  // namespace hyper::qwen4
