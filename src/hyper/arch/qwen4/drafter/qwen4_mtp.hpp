// src/hyper/arch/qwen4/drafter/qwen4_mtp.hpp - the one packing step block 40 needs and the base has no kernel for.
//
// Block 40's input projection (nextn.eh_proj, [4096, 2048]) takes the concatenation of the normed token
// embedding and one normed hyper-connection stream, per stream.  The two halves are produced by rms_norm and
// hc_norm into separate buffers, so one small kernel interleaves them into the rows lin() reads.  This is the
// unit's own file (owner decision 2026-12-04); it is not the inherited PLE or MTP code.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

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

// The draft head's candidate row set (on by default; HYPER_QWEN4_HEAD_SUBSET=0 turns it off).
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

/// The flag's value, read once and cached.  On unless the value is an explicit off word: unset, empty and every
/// other word arm the subset; only "0", "off" and "no" keep today's full head.
inline bool head_subset_on(const char* v) {
    if (v == nullptr || v[0] == '\0') return true;
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
}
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

// The MTP drafter's own sampler.  A draft is a guess, never a token: the verify pass checks it with the full head
// before anything is written, so the draft may be filtered harder than the answer's sampler.  It is deterministic:
// the pick is the argmax of the filtered logits (a random draft lowers acceptance, and the owner asked for settings,
// not noise).  Temperature, top-p and min-p shape the distribution the confidence is taken over, and min-p is also
// the rejection gate: a draft whose top token holds under `min_p` of it is dropped, which is what keeps a row the
// block is unsure of out of the window.  The defaults are the recommended ones; the target's sampling is untouched.
struct MtpDraftPick {
    int32_t token;   ///< the guess; 0 when the logits hold no finite value, with prob 0 so the row is dropped
    float prob;      ///< its share of the filtered draft distribution; 0 when min-p rejected the draft
};

constexpr float kMtpDraftMinP = 0.05f;    ///< --mtp-min-p default: a guess under 5 percent is not worth a row
constexpr float kMtpDraftTopP = 0.95f;    ///< --mtp-top-p default: the nucleus the confidence is taken over
constexpr float kMtpDraftTemp = 0.7f;     ///< --mtp-temperature default: under 1 sharpens a guess
constexpr int kMtpDraftMaxDepth = 3;      ///< --mtp-max-depth default and hard ceiling: 4 is never proposed

// b75c4e75b2 (Niko1221/Strata, 2026-12-06): that engine defaults --draft-conf to 0.35 on the Ampere consumer lane
// (sm_86).  This engine's draft-confidence knob is --mtp-min-p, and its unit differs: it is a share of the draft's
// own top token, not the product of a selector's probabilities over a window.  The compiled constant is OFF, so
// every run keeps kMtpDraftMinP; set it to true to try the sm_86 value on lane 86 only.  The reader is
// runtime/cli/{defaults.hpp,main.cpp}, and mtp_min_p_default_for_lane() is the one rule both use.
inline constexpr bool kMtpSm86DraftConfDefault = false;
inline constexpr float kMtpDraftConfSm86 = 0.35f;   ///< the b75c4e75b2 value, used only when the constant above is true

// DFlash2 (TODO.md R2, slice 1): Strata's opt-in GGUF drafter (RadixArk/Qwen4-35B-A3B-Dflash2, 81 tensors,
// pack 405.4 MB q4_0 / 222.7 MB q4_0+selector; upstream GGUF default --spec 6 --draft-conf 0.35, sm_75+).
// Its tap is block-input (post-HC-mix, pre-attention), not this unit's mtp_h_ pre-final-mixer residual.
// Slice 1 carried the arm and the session seam only; slice 2c adds the tap capture below (loader in
// model/loader.cpp), but no forward or confidence gate exists yet, so an armed run still drafts through
// block 40 exactly as today (runtime/cli/session.hpp, the DFlash2 seam).  --draft-conf is a product of selector probabilities
// over the draft window; it is not kMtpDraftMinP above, whose unit is a share of the draft's own top
// token (the note above makes the same distinction for the sm_86 value), so the gate lands with the
// forward, not here.  Exact missing pieces are named at the seam.
inline constexpr int kDflash2Spec = 6;        ///< upstream GGUF --spec default, for the later forward
inline constexpr float kDflash2Conf = 0.35f;   ///< upstream --draft-conf default, product unit (see above)
/// The DFlash2 arm: only the exact word "1" arms it; unset, empty and every other word keep block 40.
inline bool dflash2_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
inline bool dflash2_enabled() {
    static const bool on = dflash2_armed(std::getenv("HYPER_QWEN4_DFLASH2"));
    return on;
}

/// The pinned tap targets (slice 2c; dflash2-targets-check.md): RadixArk/Qwen4-35B-A3B-Dflash2
/// config.json at rev e2d573467f835d61d460885e34eb2b0fdd52f187 names target_layer_ids
/// [19, 23, 27, 31, 35], N=5. The fc.weight header shape ([2048, 10240]) is still unverified from the
/// checkpoint header, so the loader's fc-count gate protects the tap (model/qwen4.cpp, dflash2_tap()).
inline constexpr int kDflash2Count = 5;
inline constexpr int kDflash2Targets[kDflash2Count] = {19, 23, 27, 31, 35};
static_assert(kDflash2Targets[0] == 19 && kDflash2Targets[kDflash2Count - 1] == 35,
              "the DFlash2 tap targets are the pinned-rev list [19, 23, 27, 31, 35]");

/// The fc column a trunk layer taps, derived at the copy site: the tap is the post-HC-mix block input
/// of layer t+1, so slot k iff il == kDflash2Targets[k] + 1. -1 for every other layer. No second
/// (tap) list is stored anywhere; this derivation is the only +1.
inline int dflash2_tap_slot(int il) {
    for (int k = 0; k < kDflash2Count; ++k)
        if (il == kDflash2Targets[k] + 1) return k;
    return -1;
}

/// The top-p nucleus is found on a histogram of -log2(p / p_max), so one pass over the vocabulary suffices and no
/// per-token sort is allocated.  A bin is kMtpBinWidth log2 units wide; a draft is therefore filtered to a bin, not
/// to the token.  The host mirror below uses the same bins, so the test pins the rule the kernel implements.
constexpr int kMtpBins = 64;
constexpr float kMtpBinWidth = 0.5f;

/// Pick the draft from `n` logits in device memory, filtered by the three settings.  Writes the pick to `out` (pinned
/// host memory is fine, as likeliest() takes it).  One block, one pass for the maximum, one for the mass: no
/// allocation, so it may run per guess.
void mtp_draft_pick(const float* logits, int n, float temperature, float top_p, float min_p, MtpDraftPick* out,
                    void* stream);

#ifndef __CUDACC__
/// A host reference of mtp_draft_pick over explicit arrays, for the numeric test.  Not used by the engine.  The
/// top-p nucleus is found on the same kMtpBins log2 bins as the kernel, so the two implement one rule.
inline MtpDraftPick mtp_draft_pick_ref(const float* logits, int n, float temperature, float top_p, float min_p,
                                       float* bin_mass = nullptr) {
    const float temp = temperature > 0.f ? temperature : 1.f;   // 0 would divide by zero; greed is temp-invariant
    int top = -1;
    float lmax = -INFINITY;
    for (int i = 0; i < n; ++i)
        if (top < 0 || logits[i] > lmax) top = i, lmax = logits[i];
    if (top < 0 || !std::isfinite(lmax)) return {0, 0.f};
    float mass[kMtpBins] = {};
    double z = 0.0;
    for (int i = 0; i < n; ++i) {
        const float l = logits[i];
        if (!std::isfinite(l)) continue;
        const float q = std::exp((l - lmax) / temp);
        z += q;
        int b = (int) (-std::log2((double) q) / (double) kMtpBinWidth);
        b = std::clamp(b, 0, kMtpBins - 1);
        mass[b] += q;
    }
    if (z <= 0.0) return {top, 0.f};
    const float p_top = (float) (1.0 / z);
    if (min_p > 0.f && p_top < min_p) return {top, 0.f};   // the draft's own floor: drop the row
    // The nucleus: the smallest run of bins from the top whose mass reaches top_p of z.
    const double need = (double) std::clamp(top_p, 0.f, 1.f) * z;
    double kept = 0.0;
    for (int b = 0; b < kMtpBins; ++b) {
        kept += mass[b];
        if (kept >= need) break;
    }
    if (bin_mass) std::copy(mass, mass + kMtpBins, bin_mass);
    if (kept <= 0.0) return {top, p_top};
    return {top, (float) (1.0 / kept)};
}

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
