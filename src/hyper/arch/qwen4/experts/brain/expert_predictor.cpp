// src/hyper/arch/qwen4/experts/brain/expert_predictor.cpp - the transition model behind the expert predictor.
//
// Two operations, both bounded by the caller's pick count and the fixed 256-expert table:
//
//   observe: at most 8 touched rows.  A touched row pays a lazy halving (256 shifts) if its generation is old,
//            then 8 annual increments.  Worst case about 8 * (256 + 8) = 2,112 operations.
//   predict: at most 8 source picks.  Each pays 256 adds for its row total and 256 multiply-adds for the score,
//            then a 256-wide top-k insertion at out_cap entries.  Worst case about 8 * 512 + 256 * 8 = 6,144
//            operations.
//
// Together about 8,300 simple integer/float operations a layer at 8 picks.  At a conservative 2 ns an operation
// that is roughly 17 microseconds and in practice a few hundred nanoseconds; it clears the owner's 20
// microsecond budget with no set, no map and no allocation.
//
// The arithmetic is a probability, not a score: for a source expert p the row's total is the evidence for p, and
// cell(p, e) / total is the estimated chance the next layer picks e.  A picked expert's score is that chance
// averaged over the call's source picks, so one source sums to 1 over the row and several sum to 1 over the
// weight, and every returned expert is already in the 0..1 band a caller's threshold expects.
#include "experts/brain/expert_predictor.hpp"

namespace hyper::expert_brain {
namespace {

// Whether a cell's count and its generation are both usable.  A row total of zero means no evidence: the caller
// gets nothing rather than a uniform guess over 256 experts.
inline bool better(float score, int expert, float best_score, int best_expert) {
    if (score != best_score) return score > best_score;
    return expert < best_expert;   // a tie is deterministic: the lower id is the same on every run
}

}  // namespace

ExpertPredictor::ExpertPredictor(int n_layer, bool on) {
    n_pair_ = n_layer > 0 ? n_layer : 1;
    on_ = on;
    // The one allocation in the object's life.  A hot call never reaches it.
    cell_.assign((std::size_t) n_pair_ * (std::size_t) kPredictExperts * (std::size_t) kPredictExperts, 0);
    stamp_.assign((std::size_t) n_pair_ * (std::size_t) kPredictExperts, 0);
}

void ExpertPredictor::reset() {
    for (unsigned char& c : cell_) c = 0;
    for (unsigned int& s : stamp_) s = 0;
    obs_ = 0;
    gen_ = 0;
    prev_layer_ = -1;
    prev_n_ = 0;
    for (int& p : prev_picks_) p = 0;
    for (float& s : score_) s = 0.f;
    clear_pending();
    for (AccSlot& a : ring_) a = AccSlot{};
    ring_at_ = 0;
    acc_hits_ = 0;
    acc_total_ = 0;
}

// Halve one source row if a generation has passed since it was last written.  The halving is lazy so the cadence
// costs 256 shifts on the rows actually touched, not a 2.5 MiB sweep on every decay tick.
void ExpertPredictor::touch_row(int pair, int prev) {
    const std::size_t si = (std::size_t) pair * (std::size_t) kPredictExperts + (std::size_t) prev;
    if (stamp_[si] == gen_) return;
    unsigned int gap = gen_ - stamp_[si];
    if (gap > 8u) gap = 8u;   // a shift past 7 is zero anyway; cap so a long idle row is still one pass
    unsigned char* row = &cell_[(std::size_t) pair * (std::size_t) kPredictExperts * (std::size_t) kPredictExperts +
                                (std::size_t) prev * (std::size_t) kPredictExperts];
    if (gap != 0u)
        for (int e = 0; e < kPredictExperts; ++e) row[e] = (unsigned char) (row[e] >> gap);
    stamp_[si] = gen_;
}

void ExpertPredictor::observe(int layer, const int* picks, const float* weights, int n) {
    if (!on_) return;

    int cur[kPredictMaxPicks];
    int cn = 0;
    if (picks != nullptr && n > 0) {
        for (int i = 0; i < n && cn < kPredictMaxPicks; ++i) {
            const int e = picks[i];
            if (e < 0 || e >= kPredictExperts) continue;
            if (weights != nullptr && !(weights[i] > 0.f)) continue;   // a zeroed entry is not a choice
            cur[cn++] = e;
        }
    }

    // An empty pick list is a no-op: it neither teaches a transition nor judges the pending prediction.
    if (cn == 0) return;

    // The last prediction named layer `pend_target_`; this call's routing is its verdict, hit or miss.
    evaluate_pending(cur, cn);

    // Learn L-1 -> L only when this call really is the next layer after the last observe.  A jump (a non-MoE
    // block between, a new request) teaches nothing; it only resets the previous picks, so no correlation is
    // invented across a gap.
    if (prev_layer_ >= 0 && layer == prev_layer_ + 1 && prev_n_ > 0 && cn > 0 && prev_layer_ < n_pair_) {
        const std::size_t base = (std::size_t) prev_layer_ * (std::size_t) kPredictExperts *
                                 (std::size_t) kPredictExperts;
        for (int a = 0; a < prev_n_; ++a) {
            const int p = prev_picks_[a];
            if (p < 0 || p >= kPredictExperts) continue;
            touch_row(prev_layer_, p);
            unsigned char* row = &cell_[base + (std::size_t) p * (std::size_t) kPredictExperts];
            for (int b = 0; b < cn; ++b) {
                const int e = cur[b];
                if (row[e] < 255u) ++row[e];   // saturate: a capped belief, never a wrap into a cold count
            }
        }
    }

    // The generation advances on observations, so a quiet layer's old counts fade without a busy layer's help.
    ++obs_;
    if (obs_ % (unsigned long long) kPredictDecayEvery == 0ull) ++gen_;

    prev_layer_ = layer;
    prev_n_ = cn;
    for (int i = 0; i < cn; ++i) prev_picks_[i] = cur[i];
}

int ExpertPredictor::predict(int layer, const int* picks, int n, PredictedExpert* out, int out_cap) {
    return predict(layer, picks, nullptr, n, out, out_cap);
}

int ExpertPredictor::predict(int layer, const int* picks, const float* weights, int n, PredictedExpert* out,
                             int out_cap) {
    if (!on_ || picks == nullptr || n <= 0 || out == nullptr || out_cap <= 0) {
        clear_pending();
        return 0;
    }
    if (layer < 0 || layer >= n_pair_) {
        clear_pending();
        return 0;
    }

    int use[kPredictMaxPicks];
    float uw[kPredictMaxPicks];
    int m = 0;
    for (int i = 0; i < n && m < kPredictMaxPicks; ++i) {
        const int e = picks[i];
        if (e < 0 || e >= kPredictExperts) continue;
        const float w = weights != nullptr ? weights[i] : 1.f;
        if (!(w > 0.f)) continue;
        use[m] = e;
        uw[m] = w;
        ++m;
    }
    if (m == 0) {
        clear_pending();
        return 0;
    }

    for (int e = 0; e < kPredictExperts; ++e) score_[e] = 0.f;
    const std::size_t base = (std::size_t) layer * (std::size_t) kPredictExperts * (std::size_t) kPredictExperts;
    float wsum = 0.f;
    for (int j = 0; j < m; ++j) {
        const unsigned char* row = &cell_[base + (std::size_t) use[j] * (std::size_t) kPredictExperts];
        unsigned int total = 0;
        for (int e = 0; e < kPredictExperts; ++e) total += row[e];
        if (total == 0u) continue;   // this pick has no history: it contributes no belief
        const float inv = 1.f / (float) total;
        const float w = uw[j];
        wsum += w;
        for (int e = 0; e < kPredictExperts; ++e) score_[e] += w * (float) row[e] * inv;
    }
    if (!(wsum > 0.f)) {
        clear_pending();
        return 0;
    }
    const float invsum = 1.f / wsum;
    for (int e = 0; e < kPredictExperts; ++e) score_[e] *= invsum;

    // Top out_cap by descending score, without a sort and without allocating: an insertion into a fixed array
    // of kPredictMaxOut entries, scanned over the 256 columns once.
    PredictedExpert best[kPredictMaxOut];
    const int cap = out_cap < kPredictMaxOut ? out_cap : kPredictMaxOut;
    int cnt = 0;
    for (int e = 0; e < kPredictExperts; ++e) {
        const float s = score_[e];
        if (!(s > 0.f)) continue;   // a cold expert is not predicted; only evidence is returned
        if (cnt < cap) {
            int p = cnt;
            while (p > 0 && better(s, e, best[p - 1].score, best[p - 1].expert)) {
                best[p] = best[p - 1];
                --p;
            }
            best[p].expert = e;
            best[p].score = s;
            ++cnt;
        } else if (better(s, e, best[cap - 1].score, best[cap - 1].expert)) {
            int p = cap - 1;
            while (p > 0 && better(s, e, best[p - 1].score, best[p - 1].expert)) {
                best[p] = best[p - 1];
                --p;
            }
            best[p].expert = e;
            best[p].score = s;
        }
    }

    for (int i = 0; i < cnt; ++i) out[i] = best[i];
    // The prediction is the next layer's expected set; the next observe of layer+1 is its verdict.
    pend_n_ = cnt < kPredictMaxOut ? cnt : kPredictMaxOut;
    for (int i = 0; i < pend_n_; ++i) pend_ids_[i] = best[i].expert;
    pend_target_ = layer + 1;
    return cnt;
}

void ExpertPredictor::evaluate_pending(const int* picks, int n) {
    if (pend_target_ >= 0 && pend_n_ > 0) {
        int hits = 0;
        for (int i = 0; i < pend_n_; ++i) {
            const int want = pend_ids_[i];
            for (int k = 0; k < n; ++k)
                if (picks[k] == want) {
                    ++hits;
                    break;
                }
        }
        push_acc(hits, pend_n_);
    }
    // Any pending prediction is now stale: either it was just checked, or the layer it named did not come next.
    clear_pending();
}

void ExpertPredictor::clear_pending() {
    pend_n_ = 0;
    pend_target_ = -1;
}

void ExpertPredictor::push_acc(int hits, int total) {
    AccSlot& slot = ring_[ring_at_];
    acc_hits_ -= slot.hits;
    acc_total_ -= slot.total;
    slot.hits = (std::uint16_t) (hits < 0 ? 0 : hits);
    slot.total = (std::uint16_t) (total < 0 ? 0 : total);
    acc_hits_ += slot.hits;
    acc_total_ += slot.total;
    ring_at_ = (ring_at_ + 1) % kPredictWindow;
}

float ExpertPredictor::accuracy() const {
    if (acc_total_ == 0ull) return 0.f;   // no checked prediction: no evidence, not a perfect score
    return (float) acc_hits_ / (float) acc_total_;
}

}  // namespace hyper::expert_brain
