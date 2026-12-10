// src/hyper/arch/qwen4/experts/brain/tiers.hpp - the expert C/W/B/P residency state machine, as pure logic.
//
// The expert brain answers one question for every routed expert: which sub-tier does it deserve right now, and
// should it be brought up a level or dropped one?  It is a state machine over the routing stream and nothing
// else - no CUDA, no Engine, no model, no I/O, no allocation after the constructor - so a replay test can feed
// the same observe/predict stream twice and pin every decision bit for bit.
//
// The four sub-tiers inside one physical tier (VRAM holds the top three, host the rest):
//
//   P predicted   a guess, on probation, no evidence yet
//   B buffer      one confirmed use; the entry pool
//   W working     recurring use inside the window
//   C corpus      sustained hot use; the compute corpus
//
// scoring and decay are the numbers core/expert_policy.hpp already uses (score = heat * visits(l)^visit_exp,
// heat decayed by exp2(-rows/H) per call, H adapted in [half_min, half_max] from observed reuse), so the brain
// speaks the same units as the rest of the cache policy.  Weights carries them; a caller that wants the policy
// defaults passes nothing.
//
// Determinism: no wall clock, no address order, no unordered container, no rand().  The only carrier of chance
// is the UCB exploration arm, and its seed is advanced by one fixed LCG step inside adapt(), so the same stream
// and the same seed produce the same Decision array.  Ties are broken by (layer, expert) ascending.
#ifndef HYPER_QWEN4_EXPERTS_BRAIN_TIERS_HPP
#define HYPER_QWEN4_EXPERTS_BRAIN_TIERS_HPP

#include <algorithm>
#include <cstddef>
#include <vector>

#include "brain_tuned.hpp"

namespace hyper::expert_brain {

/// The four living sub-tiers plus the out-of-cache state.
///
/// The task names them C/W/B/P; the enum keeps the descriptive names and the mapping is fixed:
///   Predict = P (predicted, transient), Buffer = B (cold / backup), Working = W (warm), Corpus = C
/// (hot / confirmed).  Out is "not tracked".  The tier lives on the seen Slot beside heat and visits.
enum class Sub : unsigned char { Out = 0, Predict = 1, Buffer = 2, Working = 3, Corpus = 4 };

/// The explicit UCB default: 5 percent of the preload candidates are tried by exploration, not by raw score.
constexpr float kDefaultExploreShare = 0.05f;

/// The brain's own policy numbers.  Every default is the one core/expert_policy.hpp already uses, so a caller
/// that sets nothing runs exactly the policy the rest of the cache speaks.
struct Weights {
    float half_min = 128.f;      // kPolicyHalfMin
    float half_max = 4096.f;     // kPolicyHalfMax
    float visit_exp = -0.75f;    // visits(layer)^visit_exp
    float c_hi = 0.66f;          // W -> C sustained threshold (kPolicyHotAt)
    float c_lo = 0.20f;          // below this, demote / evict (kPolicyWarmAt)
    float margin = 1.25f;        // kPolicyMargin
    float stage_grace = 0.70f;   // kPolicyStageGrace
    float explore_share = kDefaultExploreShare;  // UCB share of preloads, 5 percent by default
    float ucb_c = 1.0f;          // UCB constant under the sqrt
    int probation = 256;         // written tokens a P prediction gets before its set is replaced
    int adapt_every = brain_tuned().adapt_every;  // tokens between adaptation passes (256 today; see brain_tuned.hpp)
    // HYPER_QWEN4_CACHE_DECAY: a second, faster score beside heat.  It is off by default, so every existing
    // caller keeps the pre-decay behaviour bit for bit.  The half-life is 32 tokens: at 30-50 t/s that is
    // 0.6-1.0 s, the scale at which a conversation's layer routing shifts, so the latest 32-token window holds
    // about half the score and a discarded expert is forgotten instead of counting for the whole request.
    bool decay = false;
    float decay_half_life = 32.f;
};

/// The half-life law, as pure functions so a host test can pin every case without a card.
///
/// The defect this replaces (adaptive audit #2, 2026-12-10): the target was four times a hit-weighted mean
/// reuse gap.  Every routed expert is a hit whether it is resident or not, so that mean is exactly
/// experts / top_k - 256 / 8 = 32 written tokens at this model - in every workload, warm or cold.  The
/// target was therefore 4 * 32 = 128, the half_min floor, for the whole life of a run: the recorded harm
/// (hit 83-87% -> 53-56%, decode 38.8 -> 26.2 t/s) at a steady 85% hit rate.  The law below speaks the
/// same units core/expert_policy.hpp's target_half_life() speaks: the median of the per-expert reuse gaps,
/// which is the set's own rhythm and does not move with the hit rate.
inline constexpr float kHalfGapPerHalf = 4.f;    ///< kPolicyGapPerHalf: the half-life is this many typical gaps
inline constexpr float kHalfStepShare = 0.25f;   ///< kPolicyHalfStep: the most one pass may move it
/// The pass runs once this many written tokens (kPolicyAdaptEvery), never per token, and needs this many
/// measured per-expert gaps before it may move: a handful of gaps is not a rhythm.
inline constexpr long long kHalfAdaptEvery = 256;
inline constexpr int kHalfMinSamples = 8;
/// At or above this measured hit rate the cache is warm, and a half-life that is being hit is not a
/// half-life to shorten: a warm target is never below the current value.  Steady hits can now only hold
/// or lengthen the memory, never walk it to the floor.
inline constexpr float kHalfWarmHit = 0.75f;

/// One half-life step, pure.  The target is clamped into [lo, hi]; a warm cache never targets below its
/// current value; and the step is at most kHalfStepShare of the current value, so one pass cannot jump.
inline float half_life_step(float half, float target, float lo, float hi, bool warm) {
    const float l = lo <= hi ? lo : hi;
    const float h = lo <= hi ? hi : lo;
    float t = std::clamp(target, l, h);
    if (warm && t < half) t = half;
    const float most = half * kHalfStepShare;
    const float step = std::clamp(t - half, -most, most);
    return std::clamp(half + step, l, h);
}

/// The median of n > 0 floats, in place through nth_element: no allocation, no full sort, and one
/// deterministic answer for any input including duplicates.
inline float median_gap(float* v, int n) {
    if (v == nullptr || n <= 0) return 0.f;
    const int mid = n / 2;
    std::nth_element(v, v + mid, v + n);
    return v[mid];
}

/// One expert's verdict for one adaptation pass.
struct Decision {
    int layer = 0;
    int expert = 0;
    Sub tier = Sub::Out;
    float score = 0.f;
    bool load = false;    // intend to bring into the next tier up
    bool evict = false;   // intend to drop one level
    bool explore = false; // chosen by the UCB arm, not by raw score
};

/// One observed row of a replay stream: one call's routing, optionally preceded by a prediction set and
/// followed by one adaptation pass.  replay() applies these with the same calls a live caller makes, so a
/// stream fed twice with the same seed lands on the same tier state.
struct ObservedRow {
    int layer = 0;
    int rows = 1;                // written tokens this observation carried
    std::vector<int> ids;        // routed expert ids this observation saw
    std::vector<int> predict;    // non-empty: install this prediction set before observing
    bool adapt = true;           // run one adaptation pass after observing
};

/// The expert brain's state.  Sized once at construction; every table is one std::vector so nothing allocates
/// on the hot path.
class Brain {
public:
    Brain(int n_layer, int n_expert, Weights w = {});

    /// One call's full observation: advance(rows) then observe_layer(layer, ids, n, rows).  Identical to the
    /// pre-split behaviour, kept for callers that observe once per token.  A per-layer caller must use the two
    /// halves instead, so the clock and the decay run once a token rather than once a layer.
    void observe(int layer, const int* ids, int n, int rows);

    /// The cheap half: this layer's routed experts for this observation.  Records hits, visits, last_hit,
    /// heat and each expert's own reuse gap (an EWMA in written tokens).  It does NOT advance the clock,
    /// decay heat, move the half-life or adapt, so calling it once per routed layer (40 a token) costs
    /// O(routed) a call, not O(seen) a call.  `rows` is the token count this layer carried, used only for
    /// the layer's routed-token count.
    void observe_layer(int layer, const int* ids, int n, int rows);

    /// The expensive half: advance the written-token clock by `rows`, decay every tracked expert's heat
    /// once by that many rows, and - once kHalfAdaptEvery written tokens with a fresh gap sample - move
    /// the half-life one clamped step toward four times the median per-expert gap (see move_half_life()).
    /// Call it once per token (or per call that is a token), never once per layer.
    void advance(int rows);

    /// Set a prediction set for a layer: experts to try next, moved to Predict.  A new set replaces the old one
    /// as a whole only when the old one has had its probation with no hits; until then the call is ignored.
    void predict(int layer, const int* ids, int n);

    /// One adaptation pass: scoring, promotions, demotions, eviction intent and exploration.  Writes at most
    /// `out_cap` decisions into `out` and returns how many.  No allocation.
    ///
    /// This call is immediate by contract: it always runs the pass.  The cadence belongs to the caller - the
    /// Conductor owns it, and honours Weights::adapt_every (tokens between passes) in its per-layer mode - so a
    /// caller that wants a token cadence gates this call, it does not rely on adapt() to gate itself.  That
    /// keeps the existing replay/tests exact, where one adapt() per observation is the pinned behaviour.
    int adapt(Decision* out, int out_cap);

    /// The cheap per-step correction, one routed layer at a time.  For each routed expert e it moves a
    /// bounded EWMA probability toward `hit` (1 when e was resident/preloaded, else 0) with alpha = 1/64,
    /// and folds this layer's hit/prediction counts into a decayed precision window.  O(routed): no pow,
    /// no sort, no sweep of the seen set, no allocation.  `resident` is indexed layer * n_expert + expert
    /// (null means every hit is 0).  Returns the number of routed experts touched.
    int correct_layer(int layer, const int* ids, int n, const unsigned char* resident);

    /// One expert's predicted-residency probability (the EWMA above).  0 until it is corrected.
    float prob_of(int layer, int expert) const;

    /// The rolling precision of the correction: decayed hits / decayed predictions, 0 when empty.
    float precision() const;

    /// Sum of the probabilities of the experts the last correct_layer() saw (the predicted mass).
    float predicted_sum() const { return predicted_sum_; }

    /// How many experts the last correct_layer() touched (O(n_used), never a sweep).
    int last_touched() const { return last_touched_; }

    Sub tier_of(int layer, int expert) const;
    float score_of(int layer, int expert) const;
    long long clock() const { return clock_; }
    /// The adaptive heat half-life in written tokens: one clamped step per kHalfAdaptEvery written tokens
    /// toward four times the median per-expert reuse gap.  The brain is its sole writer when armed;
    /// residency reads it as the pool's swap half-life.
    float half_life() const { return half_; }
    const char* name() const { return "brain"; }

    /// HYPER_QWEN4_CACHE_DECAY: the decayed usage score of one expert, 0 while the arm is off or the expert
    /// was never routed.  It is bumped once a routed id in observe_layer() and decays by exp2(-rows/half_life)
    /// in advance(), so it is current on the token that routes and never needs an end-of-request pass.
    float decay_use(int layer, int expert) const;
    /// The arm's on state and half-life in written tokens, for the caller's cadence arithmetic.
    bool decay_on() const { return w_.decay; }
    float decay_half_life() const { return w_.decay_half_life; }
    void set_decay(bool on) { w_.decay = on; }

    /// The policy numbers this brain was built with (read-only).  The Conductor reads adapt_every from here.
    const Weights& weights() const { return w_; }

    /// The UCB arm's tie-break seed.  Same stream + same seed => same decisions, bit for bit.  The seed is
    /// advanced by a fixed LCG inside adapt().
    void set_seed(unsigned long long seed) { seed_ = seed; }

    /// The seed the exploration arm last used (read-only).  The arm is deterministic from this value alone.
    unsigned long long seed() const { return seed_; }

    /// The UCB exploration share actually in force (Weights::explore_share, 5 percent by default).
    float explore_share() const { return w_.explore_share; }

    /// The tiered-brain arm.  Off (the default) keeps every existing accessor at its pre-tier behaviour and
    /// every new accessor at its default: in_flight false, priority 0, layer_bias 0, replay a no-op.
    void set_enabled(bool on) { enabled_ = on; }
    bool enabled() const { return enabled_; }

    /// Mark one expert's prefetch in flight until `until_epoch` (the brain clock).  While in flight it ranks
    /// above Corpus (C) in priority_of() and adapt() never demotes or evicts it.  Returns the epoch stored.
    long long mark_in_flight(int layer, int expert, long long until_epoch);

    /// Whether (layer, expert) has an unexpired in-flight mark at brain clock `now`.  False while the arm is off.
    bool in_flight(int layer, int expert, long long now) const;

    /// A victim/priority rank: in-flight (5) outranks Corpus C (4), then W (3), B (2), P (1), Out (0).
    /// Returns 0 while the arm is off, so every new accessor keeps its default.
    int priority_of(int layer, int expert) const;

    /// The per-layer residency weight: positive early (keep resident), negative late (prefer prefetch), monotone
    /// decreasing in the layer index over [0, n_layer - 1].  Zero (the default) while the arm is off.
    float layer_bias(int layer) const;

    /// Apply a recorded stream with the same updates a live caller makes (predict then observe, then adapt).
    /// Returns the number of rows applied.  A no-op returning 0 while the arm is off.
    int replay(const std::vector<ObservedRow>& rows);

private:
    struct Slot {
        float heat = 0.f;
        float gap = 0.f;          // this expert's own reuse gap, an EWMA in written tokens (0 = never seen twice)
        long long last_hit = -1;
        long long predict_at = -1;
        int visits = 0;
        Sub tier = Sub::Out;
        unsigned char hit_since_pass = 0;
        unsigned char buffer_hits = 0;
        unsigned char above_hi = 0;
        unsigned char seen = 0;
        unsigned char dirty = 0;
    };

    int index_of(int layer, int expert) const;
    float score_slot(const Slot& s, int layer) const;
    int adapt_enabled(Decision* out, int out_cap);
    /// One half-life pass: median of the measured per-expert gaps, one clamped step, warm caches never
    /// shrink.  Called from advance() at kHalfAdaptEvery written tokens, so it never runs per token.
    void move_half_life();

    int n_layer_ = 0;
    int n_expert_ = 0;
    Weights w_{};

    std::vector<Slot> slot_;                 // n_layer * n_expert, indexed layer * n_expert + expert
    std::vector<int> seen_;                  // expert slots first observed, in observe order
    std::vector<long long> layer_visits_;    // routed tokens through each layer
    std::vector<int> pred_n_;                // members per layer's live prediction set
    std::vector<long long> pred_at_;         // start clock per layer's prediction set
    std::vector<unsigned char> pred_live_;   // whether a layer's prediction set is still on probation
    std::vector<int> pred_members_;          // n_layer * n_expert flat storage for every set
    std::vector<int> scratch_;               // n_layer * n_expert, the exploration sort buffer
    std::vector<float> prob_;                // n_layer * n_expert, the per-expert residency EWMA
    std::vector<float> use_;                 // n_layer * n_expert, HYPER_QWEN4_CACHE_DECAY's decayed usage score
    std::vector<long long> in_flight_;       // n_layer * n_expert, an in-flight prefetch's expiry epoch, -1 = none
    std::vector<int> pred_hits_;             // hits seen by each layer's live prediction set

    long long clock_ = 0;
    long long total_visits_ = 0;
    float half_ = 256.f;
    long long half_adapt_at_ = 0;   // written tokens since the last half-life pass (kHalfAdaptEvery, never per token)
    bool gap_dirty_ = false;   // a reuse gap was recorded since the last pass, so half_ owes a move
    std::vector<float> gap_scratch_;   // n_layer * n_expert, reserved once: the pass's median buffer
    unsigned long long seed_ = 0x9E3779B97F4A7C15ull;
    float prec_hit_ = 0.f;      // decayed hits in the precision window
    float prec_pred_ = 0.f;     // decayed predictions in the precision window
    float predicted_sum_ = 0.f;
    int last_touched_ = 0;
    bool enabled_ = false;      // the C/W/B/P arm; off keeps every accessor at its default
};

}  // namespace hyper::expert_brain

#endif  // HYPER_QWEN4_EXPERTS_BRAIN_TIERS_HPP
