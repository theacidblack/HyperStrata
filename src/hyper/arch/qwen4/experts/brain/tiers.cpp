// src/hyper/arch/qwen4/experts/brain/tiers.cpp - the expert residency state machine.
//
// See tiers.hpp for the model.  This file is the state machine itself: advance() decays heat and moves the
// clock and half-life, observe_layer() records one layer's hits, predict() installs a probation set, adapt()
// runs one pass of scoring, promotion, demotion, eviction intent and exploration.  Nothing here allocates after
// the constructor, touches a card or reads a wall clock.
#include "tiers.hpp"

#include <algorithm>
#include <cmath>

namespace hyper::expert_brain {

namespace {

// How many consecutive adaptation passes a Working expert's score must stay above c_hi before it is trusted as
// Corpus.  A "sustained window" as passes rather than tokens: the caller decides how often it adapts, so a pass
// count is the one unit this file can honour without inventing a cadence.
constexpr int kSustainPasses = 3;

// The reuse-gap EWMA's weight for one new gap, and the most one hit may move the half-life.  The half-life is
// four typical gaps, matching core/expert_policy.hpp (kPolicyGapPerHalf), and steps at most a quarter a hit.
constexpr float kGapAlpha = 0.20f;
constexpr float kGapPerHalf = 4.f;
constexpr float kHalfStep = 0.25f;

// std::clamp is undefined when lo > hi, so the bounds are ordered before they are used.  A non-positive floor
// falls back to 1 token, below which every decay factor would be zero.
float clamp_half(float v, const Weights& w) {
    const float lo = std::min(w.half_min, w.half_max);
    const float hi = std::max(w.half_min, w.half_max);
    if (!(lo > 0.f)) return hi > 0.f ? hi : 1.f;
    return std::clamp(v, lo, hi);
}

}  // namespace

Brain::Brain(int n_layer, int n_expert, Weights w) {
    n_layer_ = n_layer > 0 ? n_layer : 0;
    n_expert_ = n_expert > 0 ? n_expert : 0;
    w_ = w;
    const std::size_t n = (std::size_t) n_layer_ * (std::size_t) n_expert_;
    slot_.assign(n, Slot{});
    scratch_.assign(n, 0);
    pred_members_.assign(n, 0);
    seen_.reserve(n);
    layer_visits_.assign((std::size_t) n_layer_, 0);
    pred_n_.assign((std::size_t) n_layer_, 0);
    pred_at_.assign((std::size_t) n_layer_, 0);
    pred_live_.assign((std::size_t) n_layer_, 0);
    half_ = clamp_half(256.f, w_);
}

int Brain::index_of(int layer, int expert) const {
    return layer * n_expert_ + expert;
}

float Brain::score_slot(const Slot& s, int layer) const {
    if (!(s.heat > 0.f)) return 0.f;
    const long long lv = layer >= 0 && layer < n_layer_ ? layer_visits_[(std::size_t) layer] : 0;
    // visits(l)^visit_exp; a layer with no routed tokens yet carries no weight rather than 0^negative.
    const float weight = lv > 0 ? std::pow((float) lv, w_.visit_exp) : 1.f;
    return s.heat * weight;
}

Sub Brain::tier_of(int layer, int expert) const {
    if (layer < 0 || layer >= n_layer_ || expert < 0 || expert >= n_expert_) return Sub::Out;
    return slot_[(std::size_t) index_of(layer, expert)].tier;
}

float Brain::score_of(int layer, int expert) const {
    if (layer < 0 || layer >= n_layer_ || expert < 0 || expert >= n_expert_) return 0.f;
    return score_slot(slot_[(std::size_t) index_of(layer, expert)], layer);
}

void Brain::observe(int layer, const int* ids, int n, int rows) {
    if (layer < 0 || layer >= n_layer_) return;
    advance(rows);
    observe_layer(layer, ids, n, rows);
}

void Brain::advance(int rows) {
    // 1. decay every tracked expert's heat by this call's written tokens: one factor, one sweep.
    if (rows > 0) {
        const float factor = std::exp2(-(float) rows / std::max(half_, 1.f));
        for (int idx : seen_) slot_[(std::size_t) idx].heat *= factor;
        // 2. advance the written-token clock.
        clock_ += (long long) rows;
    }
    // 3. Half-life follows the session, one move per advance rather than one per hit: the gap EWMA the cheap
    //    half recorded since the last advance names four typical gaps, and H steps at most a quarter of the way.
    if (gap_dirty_ && ewma_gap_ > 0.f) {
        const float target = clamp_half(kGapPerHalf * ewma_gap_, w_);
        half_ = clamp_half(half_ + kHalfStep * (target - half_), w_);
        gap_dirty_ = false;
    }
}

void Brain::observe_layer(int layer, const int* ids, int n, int rows) {
    if (layer < 0 || layer >= n_layer_) return;
    // The layer's routed-token count and the total visit count move per layer; they cost no sweep.
    if (rows > 0) layer_visits_[(std::size_t) layer] += (long long) rows;
    if (n > 0) total_visits_ += (long long) n;
    // This observation's hits.
    for (int k = 0; k < n; ++k) {
        const int e = ids ? ids[k] : -1;
        if (e < 0 || e >= n_expert_) continue;
        const int idx = index_of(layer, e);
        Slot& s = slot_[(std::size_t) idx];
        if (!s.seen) {
            s.seen = 1;
            seen_.push_back(idx);
        }
        // The reuse gap is measured against the clock the last advance left, so two hits inside one token
        // group see a zero gap and do not feed the EWMA; a real gap is at least one token, which is the unit
        // the half-life speaks.
        if (s.last_hit >= 0) {
            const long long d = clock_ - s.last_hit;
            if (d > 0) {
                const float fd = (float) d;
                ewma_gap_ = ewma_gap_ > 0.f ? ewma_gap_ * (1.f - kGapAlpha) + fd * kGapAlpha : fd;
                gap_dirty_ = true;
            }
        }
        s.heat += 1.f;
        if (s.visits < 0x3fffffff) ++s.visits;
        s.last_hit = clock_;
        if (s.hit_since_pass < 255) ++s.hit_since_pass;
    }
}

void Brain::predict(int layer, const int* ids, int n) {
    if (layer < 0 || layer >= n_layer_) return;
    // A new set replaces the old one as a whole only once the old one has had its probation; before that the
    // old set is still on trial and the new proposal is ignored.
    if (pred_live_[(std::size_t) layer] && clock_ - pred_at_[(std::size_t) layer] < (long long) w_.probation) return;
    // The old set (if any) returns to Out as a whole: it was not confirmed.
    const int base = layer * n_expert_;
    for (int k = 0; k < pred_n_[(std::size_t) layer]; ++k) {
        Slot& o = slot_[(std::size_t) (base + pred_members_[(std::size_t) (base + k)])];
        if (o.tier == Sub::Predict) {
            o.tier = Sub::Out;
            o.buffer_hits = 0;
            o.above_hi = 0;
        }
    }
    int count = 0;
    for (int k = 0; k < n; ++k) {
        const int e = ids ? ids[k] : -1;
        if (e < 0 || e >= n_expert_) continue;
        const int idx = index_of(layer, e);
        Slot& s = slot_[(std::size_t) idx];
        if (!s.seen) {
            s.seen = 1;
            seen_.push_back(idx);
        }
        // A resident higher than Predict is already here; a prediction never pulls it down.
        if (s.tier == Sub::Out || s.tier == Sub::Predict) {
            s.tier = Sub::Predict;
            s.predict_at = clock_;
            s.hit_since_pass = 0;
            s.buffer_hits = 0;
            s.above_hi = 0;
            pred_members_[(std::size_t) (base + count)] = e;
            ++count;
        }
    }
    pred_n_[(std::size_t) layer] = count;
    pred_at_[(std::size_t) layer] = clock_;
    pred_live_[(std::size_t) layer] = count > 0 ? 1 : 0;
}

int Brain::adapt(Decision* out, int out_cap) {
    int written = 0;
    const long long window = w_.probation > 0 ? (long long) w_.probation : 1;
    auto emit = [&](int layer, int expert, Sub tier, float score, bool load, bool evict, bool explore) {
        if (written >= out_cap) return;
        Decision& d = out[written++];
        d.layer = layer;
        d.expert = expert;
        d.tier = tier;
        d.score = score;
        d.load = load;
        d.evict = evict;
        d.explore = explore;
    };

    for (int idx : seen_) {
        Slot& s = slot_[(std::size_t) idx];
        s.dirty = 0;
        const int layer = idx / (n_expert_ > 0 ? n_expert_ : 1);
        const int expert = n_expert_ > 0 ? idx % n_expert_ : 0;
        const Sub before = s.tier;
        const float score = score_slot(s, layer);
        int h = s.hit_since_pass;
        bool load = false;
        bool evict = false;

        // Predict / Out: a hit brings the expert into the buffer; a stale prediction no hit returns to Out.
        if (s.tier == Sub::Predict) {
            if (h > 0) {
                s.tier = Sub::Buffer;
                s.buffer_hits = 1;
                s.above_hi = 0;
                --h;
                load = true;
            } else if (s.predict_at >= 0 && clock_ - s.predict_at >= window) {
                s.tier = Sub::Out;
                s.buffer_hits = 0;
                s.above_hi = 0;
            }
        } else if (s.tier == Sub::Out) {
            if (h > 0) {
                s.tier = Sub::Buffer;
                s.buffer_hits = 1;
                s.above_hi = 0;
                --h;
                load = true;
            }
        }

        // Buffer: a hit keeps it here, a second hit inside the window lifts it to Working.
        if (s.tier == Sub::Buffer) {
            if (h > 0) {
                s.buffer_hits = (unsigned char) std::min(255, (int) s.buffer_hits + h);
                h = 0;
                if (s.buffer_hits >= 2) {
                    s.tier = Sub::Working;
                    s.above_hi = 0;
                    load = true;
                }
            } else if (clock_ - s.last_hit >= window) {
                s.tier = Sub::Out;
                s.buffer_hits = 0;
                evict = true;
            } else if (score < w_.c_lo) {
                evict = true;
            }
        } else if (s.tier == Sub::Working) {
            if (h > 0) {
                h = 0;
            } else if (clock_ - s.last_hit >= window) {
                s.tier = Sub::Buffer;
                s.buffer_hits = 0;
                s.above_hi = 0;
                evict = true;
            } else if (score < w_.c_lo) {
                evict = true;
            }
            if (s.tier == Sub::Working) {
                if (score > w_.c_hi) {
                    if (s.above_hi < 255) ++s.above_hi;
                } else {
                    s.above_hi = 0;
                }
                if (s.above_hi >= kSustainPasses) {
                    s.tier = Sub::Corpus;
                    load = true;
                }
            }
        } else if (s.tier == Sub::Corpus) {
            if (h > 0) {
                h = 0;
            } else if (clock_ - s.last_hit >= window) {
                s.tier = Sub::Working;
                s.above_hi = 0;
                evict = true;
            } else if (score < w_.c_lo) {
                evict = true;
            }
        }

        s.hit_since_pass = 0;

        if (before != s.tier || load || evict) {
            s.dirty = 1;
            emit(layer, expert, s.tier, score, load, evict, false);
        }
    }

    // Exploration: a bounded share of the preload candidates (Out and Predict) is tried by upper confidence
    // bound rather than raw score.  The choice is deterministic: UCB descending, then (layer, expert) ascending.
    int nc = 0;
    for (int idx : seen_) {
        Slot& s = slot_[(std::size_t) idx];
        if (!s.dirty && (s.tier == Sub::Out || s.tier == Sub::Predict)) scratch_[(std::size_t) nc++] = idx;
    }
    if (nc > 0 && w_.explore_share > 0.f) {
        const double share = (double) w_.explore_share * (double) nc;
        int explore_n = (int) std::floor(share);
        if (explore_n > nc) explore_n = nc;
        if (explore_n > 0) {
            // One fixed LCG step per pass: the only carrier of chance in the file, and it touches the
            // exploration choice alone.
            seed_ = seed_ * 6364136223846793005ull + 1442695040888963407ull;
            const float ln_n = total_visits_ > 1 ? std::log((float) total_visits_) : 0.f;
            // A per-candidate tie value keyed by the slot index and this pass's seed, never by address order.
            auto tie_of = [&](int idx) -> unsigned long long {
                unsigned long long z = (unsigned long long) (unsigned int) idx + seed_;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
                return z ^ (z >> 31);
            };
            auto ucb_of = [&](int idx) -> float {
                const Slot& s = slot_[(std::size_t) idx];
                const int layer = idx / (n_expert_ > 0 ? n_expert_ : 1);
                const float base = score_slot(s, layer);
                const float n_visits = s.visits > 0 ? (float) s.visits : 1.f;
                return base + w_.ucb_c * std::sqrt(ln_n / n_visits);
            };
            std::sort(scratch_.begin(), scratch_.begin() + nc, [&](int a, int b) {
                const float ua = ucb_of(a);
                const float ub = ucb_of(b);
                if (ua != ub) return ua > ub;
                const unsigned long long ta = tie_of(a);
                const unsigned long long tb = tie_of(b);
                if (ta != tb) return ta < tb;
                return a < b;
            });
            for (int k = 0; k < explore_n; ++k) {
                const int idx = scratch_[(std::size_t) k];
                Slot& s = slot_[(std::size_t) idx];
                const int layer = idx / (n_expert_ > 0 ? n_expert_ : 1);
                const int expert = n_expert_ > 0 ? idx % n_expert_ : 0;
                s.tier = Sub::Predict;
                s.predict_at = clock_;
                s.buffer_hits = 0;
                s.above_hi = 0;
                emit(layer, expert, Sub::Predict, score_slot(s, layer), true, false, true);
            }
        }
    }

    return written;
}

}  // namespace hyper::expert_brain
