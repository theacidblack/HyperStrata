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

// The reuse-gap EWMA's weight for one new gap.  The half-life itself is four typical gaps
// (kHalfGapPerHalf, matching core/expert_policy.hpp) and steps at most a quarter a pass; both live in
// tiers.hpp so a host test can pin them.
constexpr float kGapAlpha = 0.20f;

// The per-step correction's own numbers.  The probability EWMA is bounded (a is 1/64, so one hit moves it
// by at most 1/64) and the precision window decays 1/16 a layer, about sixteen layers of memory: fast
// enough to follow a conversation, cheap enough to run every layer.
constexpr float kProbAlpha = 1.0f / 64.0f;
constexpr float kPrecDecay = 1.0f / 16.0f;

// std::clamp is undefined when lo > hi, so the bounds are ordered before they are used.  A non-positive floor
// falls back to 1 token, below which every decay factor would be zero.
void half_bounds(const Weights& w, float& lo, float& hi) {
    lo = std::min(w.half_min, w.half_max);
    hi = std::max(w.half_min, w.half_max);
    if (!(lo > 0.f)) lo = 1.f;
    if (hi < lo) hi = lo;
}

float clamp_half(float v, const Weights& w) {
    float lo = 0.f, hi = 0.f;
    half_bounds(w, lo, hi);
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
    prob_.assign(n, 0.f);
    use_.assign(n, 0.f);
    in_flight_.assign(n, -1);
    seen_.reserve(n);
    layer_visits_.assign((std::size_t) n_layer_, 0);
    pred_n_.assign((std::size_t) n_layer_, 0);
    pred_at_.assign((std::size_t) n_layer_, 0);
    pred_live_.assign((std::size_t) n_layer_, 0);
    pred_hits_.assign((std::size_t) n_layer_, 0);
    gap_scratch_.reserve(n);   // the half-life pass's median buffer: reserved once, never grown on the hot path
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

float Brain::decay_use(int layer, int expert) const {
    if (!w_.decay) return 0.f;
    if (layer < 0 || layer >= n_layer_ || expert < 0 || expert >= n_expert_) return 0.f;
    return use_[(std::size_t) index_of(layer, expert)];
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
        // The decay arm ages its own score at the half-life it was given, independent of the adaptive heat
        // half-life: a fixed 32-token window is the point of the arm, so it must not inherit a 2,048-token half.
        if (w_.decay) {
            const float df = std::exp2(-(float) rows / std::max(w_.decay_half_life, 1.f));
            for (int idx : seen_) use_[(std::size_t) idx] *= df;
        }
        // 2. advance the written-token clock.
        clock_ += (long long) rows;
    }
    // 3. Half-life: the set's own rhythm, one median pass a cadence, never per token.  The target is four
    //    times the median per-expert reuse gap.  Why not the mean: every routed expert is a hit whether it
    //    is resident or not, so a hit-weighted mean gap is exactly experts/top_k - 256/8 = 32 written tokens
    //    at this model - in every workload.  4 * 32 = 128, the floor, every run: the one-way ratchet the
    //    adaptive audit found (2026-12-10) and the recorded hit collapse it caused.  The median gap is the
    //    set's rhythm and does not move with the hit rate; half_life_step() keeps the move clamped and holds
    //    a warm cache's value, so steady 85% hits can only hold or lengthen the memory.
    if (rows > 0) half_adapt_at_ += (long long) rows;
    if (gap_dirty_ && half_adapt_at_ >= kHalfAdaptEvery) {
        half_adapt_at_ = 0;
        move_half_life();
    }
}

// One half-life pass.  gap_scratch_ is reserved in the constructor, so this allocates nothing and runs once
// per kHalfAdaptEvery written tokens: the pass cost is amortised to a fraction of an operation a token.
void Brain::move_half_life() {
    gap_dirty_ = false;
    gap_scratch_.clear();
    for (int idx : seen_) {
        const float g = slot_[(std::size_t) idx].gap;
        if (g > 0.f) gap_scratch_.push_back(g);
    }
    const int n = (int) gap_scratch_.size();
    if (n < kHalfMinSamples) return;   // a handful of gaps is not a rhythm: leave the half-life where it is
    const float target = kHalfGapPerHalf * median_gap(gap_scratch_.data(), n);
    float lo = 0.f, hi = 0.f;
    half_bounds(w_, lo, hi);
    const bool warm = precision() >= kHalfWarmHit;
    half_ = half_life_step(half_, target, lo, hi, warm);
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
        // the half-life speaks.  It is kept per expert, so the half-life pass can take its median: one global
        // mean over all hits is degenerate (every route is a hit, so the mean is experts/top_k in every
        // workload) and pinned the half-life at the floor.
        if (s.last_hit >= 0) {
            const long long d = clock_ - s.last_hit;
            if (d > 0) {
                const float fd = (float) d;
                s.gap = s.gap > 0.f ? s.gap * (1.f - kGapAlpha) + fd * kGapAlpha : fd;
                gap_dirty_ = true;
            }
        }
        s.heat += 1.f;
        if (w_.decay) use_[(std::size_t) idx] += 1.f;
        if (s.visits < 0x3fffffff) ++s.visits;
        s.last_hit = clock_;
        if (s.hit_since_pass < 255) ++s.hit_since_pass;
        // The tiered arm scores a live prediction set by how many of its members were hit before its window
        // ends: a set that scores under half its expected hits is replaced as a whole in adapt().
        if (enabled_ && s.tier == Sub::Predict && pred_live_[(std::size_t) layer]) {
            if (pred_hits_[(std::size_t) layer] < 0x3fffffff) ++pred_hits_[(std::size_t) layer];
        }
    }
}

int Brain::correct_layer(int layer, const int* ids, int n, const unsigned char* resident) {
    last_touched_ = 0;
    predicted_sum_ = 0.f;
    int hits = 0;
    int touched = 0;
    float sum = 0.f;
    if (layer >= 0 && layer < n_layer_ && n > 0) {
        const int base = layer * n_expert_;
        for (int k = 0; k < n; ++k) {
            const int e = ids ? ids[k] : -1;
            if (e < 0 || e >= n_expert_) continue;
            const float hit = (resident && resident[base + e]) ? 1.f : 0.f;
            float& p = prob_[(std::size_t) (base + e)];
            p += kProbAlpha * (hit - p);   // (1-a)*p + a*hit, one multiply-add, bounded in [0,1]
            sum += p;
            hits += (int) hit;
            ++touched;
        }
    }
    // The precision window: decay once a layer, then add this layer's counts.  O(1), no sweep.
    prec_hit_ = prec_hit_ * (1.f - kPrecDecay) + (float) hits;
    prec_pred_ = prec_pred_ * (1.f - kPrecDecay) + (float) touched;
    predicted_sum_ = sum;
    last_touched_ = touched;
    return touched;
}

float Brain::prob_of(int layer, int expert) const {
    if (layer < 0 || layer >= n_layer_ || expert < 0 || expert >= n_expert_) return 0.f;
    return prob_[(std::size_t) index_of(layer, expert)];
}

float Brain::precision() const {
    return prec_pred_ > 0.f ? prec_hit_ / prec_pred_ : 0.f;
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
    pred_hits_[(std::size_t) layer] = 0;
}

int Brain::adapt(Decision* out, int out_cap) {
    if (enabled_) return adapt_enabled(out, out_cap);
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

// The tiered arm: the C/W/B/P ladder of task T103-T110.  Off by default; adapt() only reaches this when the
// caller turned the arm on, so the pre-tier policy above stays bit for bit what the conductor already runs.
int Brain::adapt_enabled(Decision* out, int out_cap) {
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

    // Whole-set replacement first (T106): an expired prediction set that scored under half its expected hits
    // (one hit a member) is dropped as a whole, even the members that were hit, rather than entry by entry.
    for (int layer = 0; layer < n_layer_; ++layer) {
        if (!pred_live_[(std::size_t) layer]) continue;
        if (clock_ - pred_at_[(std::size_t) layer] < window) continue;
        const int expected = pred_n_[(std::size_t) layer];
        const int base = layer * n_expert_;
        if (expected > 0 && (long long) pred_hits_[(std::size_t) layer] * 2 < (long long) expected) {
            for (int k = 0; k < expected; ++k) {
                const int e = pred_members_[(std::size_t) (base + k)];
                Slot& o = slot_[(std::size_t) (base + e)];
                if (o.tier == Sub::Predict) {
                    o.tier = Sub::Out;
                    o.buffer_hits = 0;
                    o.above_hi = 0;
                    o.hit_since_pass = 0;
                }
                emit(layer, e, Sub::Out, score_slot(o, layer), false, true, false);
            }
        }
        pred_live_[(std::size_t) layer] = 0;
        pred_n_[(std::size_t) layer] = 0;
    }

    // The ladder: a hit promotes one level; a miss (a full window with no hit) demotes one level, floored at
    // B (Buffer), which stays the backup tier.  An in-flight prefetch is never demoted or evicted (T108).
    for (int idx : seen_) {
        Slot& s = slot_[(std::size_t) idx];
        s.dirty = 0;
        const int layer = idx / (n_expert_ > 0 ? n_expert_ : 1);
        const int expert = n_expert_ > 0 ? idx % n_expert_ : 0;
        const Sub before = s.tier;
        const float score = score_slot(s, layer);
        const bool flying = in_flight(layer, expert, clock_);
        const int h = (int) s.hit_since_pass;
        const bool expired = s.last_hit >= 0 && clock_ - s.last_hit >= window;
        bool load = false;
        bool evict = false;

        if (s.tier == Sub::Predict) {
            if (h > 0) {
                s.tier = Sub::Buffer;
                s.buffer_hits = 1;
                s.above_hi = 0;
                load = true;
            } else if (s.predict_at >= 0 && clock_ - s.predict_at >= window) {
                s.tier = Sub::Out;   // P is transient; its promise window ended with no hit
                s.buffer_hits = 0;
                s.above_hi = 0;
            }
        } else if (s.tier == Sub::Out) {
            if (h > 0) {
                s.tier = Sub::Buffer;
                s.buffer_hits = 1;
                s.above_hi = 0;
                load = true;
            }
        } else if (s.tier == Sub::Buffer) {
            if (h > 0) {
                s.tier = Sub::Working;   // promote one level
                s.above_hi = 0;
                load = true;
            } else if (!flying && expired) {
                evict = true;            // floored at B: the backup stays, the residency drops
            } else if (!flying && score < w_.c_lo) {
                evict = true;
            }
        } else if (s.tier == Sub::Working) {
            if (h > 0) {
                s.tier = Sub::Corpus;    // promote one level
                load = true;
            } else if (!flying && expired) {
                s.tier = Sub::Buffer;    // demote one level
                s.buffer_hits = 0;
                s.above_hi = 0;
                evict = true;
            } else if (!flying && score < w_.c_lo) {
                evict = true;
            }
        } else if (s.tier == Sub::Corpus) {
            if (h == 0) {
                if (!flying && expired) {
                    s.tier = Sub::Working;   // demote one level
                    s.above_hi = 0;
                    evict = true;
                } else if (!flying && score < w_.c_lo) {
                    evict = true;
                }
            }
        }

        s.hit_since_pass = 0;
        if (before != s.tier || load || evict) {
            s.dirty = 1;
            emit(layer, expert, s.tier, score, load, evict, false);
        }
    }

    // UCB exploration: the same deterministic arm as the pre-tier path, its share explicit at 5 percent by
    // default and its tie-break drawn from the stored seed.  In-flight entries are never re-proposed.
    int nc = 0;
    for (int idx : seen_) {
        Slot& s = slot_[(std::size_t) idx];
        if (s.dirty || (s.tier != Sub::Out && s.tier != Sub::Predict)) continue;
        const int layer = idx / (n_expert_ > 0 ? n_expert_ : 1);
        const int expert = n_expert_ > 0 ? idx % n_expert_ : 0;
        if (in_flight(layer, expert, clock_)) continue;
        scratch_[(std::size_t) nc++] = idx;
    }
    if (nc > 0 && w_.explore_share > 0.f) {
        const double share = (double) w_.explore_share * (double) nc;
        int explore_n = (int) std::floor(share);
        if (explore_n > nc) explore_n = nc;
        if (explore_n > 0) {
            seed_ = seed_ * 6364136223846793005ull + 1442695040888963407ull;
            const float ln_n = total_visits_ > 1 ? std::log((float) total_visits_) : 0.f;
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

long long Brain::mark_in_flight(int layer, int expert, long long until_epoch) {
    if (layer < 0 || layer >= n_layer_ || expert < 0 || expert >= n_expert_) return -1;
    const std::size_t idx = (std::size_t) index_of(layer, expert);
    in_flight_[idx] = until_epoch;
    return until_epoch;
}

bool Brain::in_flight(int layer, int expert, long long now) const {
    if (!enabled_) return false;
    if (layer < 0 || layer >= n_layer_ || expert < 0 || expert >= n_expert_) return false;
    const long long until = in_flight_[(std::size_t) index_of(layer, expert)];
    return until >= 0 && now < until;
}

int Brain::priority_of(int layer, int expert) const {
    if (!enabled_) return 0;
    if (layer < 0 || layer >= n_layer_ || expert < 0 || expert >= n_expert_) return 0;
    if (in_flight(layer, expert, clock_)) return 5;   // an in-flight prefetch outranks C
    switch (slot_[(std::size_t) index_of(layer, expert)].tier) {
        case Sub::Corpus: return 4;
        case Sub::Working: return 3;
        case Sub::Buffer: return 2;
        case Sub::Predict: return 1;
        default: return 0;
    }
}

float Brain::layer_bias(int layer) const {
    if (!enabled_ || n_layer_ <= 1) return 0.f;
    if (layer < 0) layer = 0;
    if (layer >= n_layer_) layer = n_layer_ - 1;
    // +half at the first layer (keep resident) down to -half at the last (prefer prefetch), monotone.
    const float t = (float) layer / (float) (n_layer_ - 1);
    return 0.5f * (1.f - 2.f * t);
}

int Brain::replay(const std::vector<ObservedRow>& rows) {
    if (!enabled_) return 0;
    std::vector<Decision> buf;
    const std::size_t n = (std::size_t) n_layer_ * (std::size_t) n_expert_;
    buf.assign(n, Decision{});
    int applied = 0;
    for (const ObservedRow& r : rows) {
        if (!r.predict.empty()) predict(r.layer, r.predict.data(), (int) r.predict.size());
        const int* ids = r.ids.empty() ? nullptr : r.ids.data();
        observe(r.layer, ids, (int) r.ids.size(), r.rows);
        if (r.adapt) adapt(buf.data(), (int) buf.size());
        ++applied;
    }
    return applied;
}

}  // namespace hyper::expert_brain
