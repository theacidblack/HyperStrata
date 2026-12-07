// include/hyper/core/expert_policy.hpp - the adaptive expert-cache policy.
//
// WHAT THIS IS.  One expert-cache policy for the three families.  It scores every routed expert from what the
// session has actually done and from what a miss actually costs, and answers three questions:
//
//   1. how much VRAM does this expert deserve now          (residency),
//   2. is a copy worth making, or is CPU work cheaper      (miss handling),
//   3. should a predicted expert be let in early            (staging).
//
// It decides placement only.  It never drops an expert, and it never changes routing, sampling or which
// experts a token uses: a miss is computed on the CPU, exactly as before.  It can change which experts the
// CPU serves, and a CPU and a card add a layer's sums in a different order, so output is not guaranteed
// bit-identical.  Quality-reducing expert dropping stays a separate, explicit behaviour (tail_policy.hpp).
// With the flag off the engine never constructs a policy, so the old path is the old path.
//
// WHY NOT ONE DECAYED COUNT.  A single count cannot separate three different facts:
//
//   * what the current generation is routing (changes in tens of tokens),
//   * what this conversation keeps routing (changes in hundreds),
//   * what this model routes in general (the saved profile, thousands),
// and a count alone cannot say whether a miss is expensive.
//
// THE MODEL.  Three tracked counts per expert, decayed in place, plus two shares from history:
//
//   f_i    fast   track, half-life 16 tokens     what is hot right now
//   c_i    medium track, half-life H = 128..4096 the conversation's rhythm
//   s_i    slow   track, half-life 4096 tokens   the model's habit
//   g_i    EWMA of the token gap between two uses (0: not seen twice)
//   l_i    lifetime share from the saved profile, 0..1
//   p_i    co-activation share from the partner table, 0..1
//
//   value_i = 0.35*share(f) + 0.35*share(c) + 0.15*share(s) + 0.05*l_i + 0.10*p_i, clamped to 0..1
//
// p_i is the larger of the partner table's co-activation share and the drafter's guessed-row share.  The two never
// add: one is a measured history, the other an exact expert id at a flat share that fades.
//
// Every share is taken within the expert's OWN LAYER, so a busy layer cannot make another layer's experts look
// hot, and a slot decision inside one layer compares like with like.  The totals are rebuilt by refresh() from
// the decayed counts; they are never held across a clock move, so no expert is scored against a stale sum.
//
// DECAY IS IN PLACE.  advance() multiplies the three tables by one factor each, computed once per call.  A
// per-token sweep therefore costs three multiplies per expert and one exp2 per track, not one exp2 per expert
// per track.  That is the difference between about 0.6 ms and about 0.02 ms a token on a 12288-expert model.
//
// THE MISS PENALTY IS MEASURED, NOT ASSUMED.  The card's own compute time for one expert is paid on both the
// resident and the copied path, so it cancels:
//
//   C = min(T_cpu, T_copy)                    ms a resident expert saves over serving it elsewhere
//
// C is one number for the whole table, so it cannot reorder two experts of the same family.  What it does
// decide is the placement veto: when the CPU serves an expert more cheaply than a copy, moving it up buys
// nothing, and swap_wins() refuses.  That is the honest use of the sample, and the only one.
//
// v2 ADMISSION (HYPER_EXPERT_ADMIT=v2) states the same trade as expected value instead of a veto.  An expert
// is worth keeping or fetching when the host milliseconds it is expected to save - probability of use times
// measured ms per CPU serve times expected uses - exceed the measured copy cost of its bytes, and when that
// net value per byte beats the resident's by a margin that narrows as the request's measured hit rate rises.
// It needs both measured samples; before they exist it is the rule below, exactly.  Off by default.
//
// Residency is a gradient, not buckets.  Within a layer r_i = value_i / max_j value_j, and
//
//   warmth_i = smoothstep(WARM_AT, HOT_AT, r_i)        cold 0 ... hot 1
//   evict_i  = 0.85 + 0.45 * warmth_i                  a cold slot goes at 0.85x, a hot one needs 1.30x
//
// so a newcomer must beat a resident by 1.25 * evict_i * damper on value per byte.  A staged-but-unused
// resident is the first to go (0.70x): it holds a slot on a prediction, not on evidence.
//
// THE FOUR STATES, ONE POOL.
//
//   HOT   sustained value, defended by the eviction multiplier.
//   WARM  recurring, close to the line, promoted by evidence.
//   STAGE a predicted expert let in early at a lower margin, on probation, inside a byte budget.  A use
//         confirms the prediction and the expert becomes ordinary evidence; no use before its window drops it
//         cheaply and lowers the stage confidence, which shrinks the budget.  Off unless a budget is set.
//   COLD  host RAM, served on the CPU or copied when the copy is worth it.
//
// EXECUTION ORDER.  Layers run 0..N-1 every token, so an expert used by the token now being written is the
// likeliest next-token reuse.  The engine calls begin_pass() once per written token and mark_pass() for each
// routed expert; such a resident is never a swap victim.  This is the Least-Stale rule.
//
// The half-life follows the session: H -> 4 * median(reuse gap of every expert seen twice), moved at most 25%
// per request and clamped to 128..4096 tokens.  A task that reuses its experts quickly gets a short memory.
//
// The damper counts experts that came back shortly after they left and raises the margin while that happens.
//
// The policy is architecture-blind: it sees an expert index, a byte size, a clock and a cost.  Each family
// supplies those through the engine's registry row, so one policy serves Qwen3.6, Flint and Inkling 2 and no
// arch unit gains a branch.  Nothing allocates after resize() except the scratch vector reused by
// target_half_life().
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hyper::core {

/// The weights of the five terms.  The session leads (fast + medium), the model's habit corrects, and
/// co-activation predicts.  They sum to 1.
inline constexpr float kPolicyFastWeight = 0.35f;
inline constexpr float kPolicyMidWeight = 0.35f;
inline constexpr float kPolicySlowWeight = 0.15f;
inline constexpr float kPolicyUsedWeight = 0.05f;    // the saved profile's lifetime share
inline constexpr float kPolicyPredictWeight = 0.10f; // the partner table's co-activation share

/// A resident this close to its layer's best is hot; below the warm line it is cold.
inline constexpr float kPolicyHotAt = 0.66f;
inline constexpr float kPolicyWarmAt = 0.20f;

/// A newcomer must beat a resident's value per byte by this much.
inline constexpr float kPolicyMargin = 1.25f;
/// The eviction multiplier at the cold end and at the hot end.  The gradient between them is smoothstep.
inline constexpr float kPolicyColdGrace = 0.85f;
inline constexpr float kPolicyHotGuard = 1.30f;
/// A staged-but-unused resident holds its slot on a guess: it goes this much more readily.
inline constexpr float kPolicyStageGrace = 0.70f;

/// v2 admission (HYPER_EXPERT_ADMIT=v2): the bar an incoming expert's net expected value per byte must clear
/// over the resident's.  It is wide when the request has few measured hits and narrows to a bare tie as the
/// measured hit rate rises: with few hits the value and rhythm samples on both sides are noisy, so a wide guard
/// band is needed; as hits accumulate the estimates are better conditioned and the band can shrink.  It never
/// falls below 1, so a newcomer must always be strictly better than the resident it displaces.
inline constexpr float kPolicyAdmitMarginMin = 1.00f;
inline constexpr float kPolicyAdmitMarginMax = kPolicyMargin;

/// The half-life's range and the most one request may move it, as a share of its current value.
inline constexpr float kPolicyHalfMin = 128.f;
inline constexpr float kPolicyHalfMax = 4096.f;
inline constexpr float kPolicyHalfStep = 0.25f;
/// The half-life is this many typical reuse gaps.
inline constexpr float kPolicyGapPerHalf = 4.f;
/// The half-life also adapts on its own cadence inside one long answer: one bounded step per this many written
/// tokens, so an answer that never reaches a request boundary still follows its own rhythm.  Same cadence idea
/// as the transition table, and it costs one median pass every 256 tokens, not one per token.
inline constexpr std::int64_t kPolicyAdaptEvery = 256;

/// The fast and slow tracks' own half-lives, in tokens.
inline constexpr float kPolicyFastHalf = 16.f;
inline constexpr float kPolicySlowHalf = 4096.f;

/// A copy is worth making when this many uses are expected over one half-life.
inline constexpr float kPolicyPayback = 2.f;

/// A resident whose own measured rhythm puts its next use within this share of a gap is not a swap
/// victim: moving it out now turns a hit into a miss.
inline constexpr float kPolicyImminentShare = 0.5f;

/// The reuse-gap average's weight for one new gap.
inline constexpr float kPolicyGapAlpha = 0.20f;

/// The thrash damper: this much margin per recent return, up to this much in total.
inline constexpr float kPolicyThrashGain = 0.05f;
inline constexpr float kPolicyThrashMax = 0.50f;

/// Staging: a predicted share below this is not worth a probation slot.  The confidence moves between these
/// bounds from confirmed and dropped predictions, and it scales the byte budget.
inline constexpr float kPolicyStageAt = 0.05f;
inline constexpr float kPolicyStageConfMin = 0.25f;
inline constexpr float kPolicyStageConfMax = 1.00f;
/// A staged expert is dropped after this many tokens without a use.
inline constexpr float kPolicyStageWindow = 256.f;

/// A drafter's guessed-row prediction: the flat share an exact expert id carries (an id, not a measured weight),
/// and the half-life its own channel fades by.  A guess is about the next row; after a few half-lives it is only a
/// memory and must not hold a slot.
inline constexpr float kPolicyGuessShare = 0.50f;
inline constexpr float kPolicyGuessHalf = 32.f;

/// The cross-layer transition predictor (v2 only).  One row per expert of layer L holds the next-layer experts that
/// token routed after it.  Four slots is the partner table's width, so a stable pair survives a stream of one-off
/// tokens.  The share a pair carries is kPolicyLayerShare * count / (count + kPolicyLayerSupport): a pair seen once
/// is weak and a stable pair approaches the full share, with no cap to tune.  Counts halve every kPolicyLayerHalf
/// tokens, the same cadence idea as the partner table, so a pattern the workload left behind fades.
inline constexpr int kPolicyLayerSlots = 4;
inline constexpr int kPolicyLayerRows = 8;      ///< rows of one call the memory holds; a larger call is not learned
inline constexpr int kPolicyLayerMax = 8;       ///< experts of one row it remembers
inline constexpr float kPolicyLayerShare = 0.35f;
inline constexpr float kPolicyLayerSupport = 4.f;
inline constexpr float kPolicyLayerHalf = 256.f;

/// The context-path predictor (v2 only).  The last kPolicyContextIds accepted token ids key one window, the table
/// holds kPolicyContextCap windows (direct-mapped, and the stored window is compared, so a hash collision can never
/// serve a wrong set), and a window last used more than kPolicyContextHalf tokens ago is a miss.  A repeated window
/// is an exact id memory, like a captured guess, so it carries one flat share just above kPolicyGuessShare: eight
/// exact ids are stronger evidence than one captured row, and both are ids, not measured weights.
inline constexpr int kPolicyContextIds = 8;
inline constexpr int kPolicyContextCap = 4096;
inline constexpr float kPolicyContextShare = 0.55f;
inline constexpr float kPolicyContextHalf = 8192.f;

/// The prediction term's gain (v2 only).  It starts below one because a prediction has no confirmation yet, rises by
/// one step per confirmed prediction to 1.0 and falls by one step per dropped one to the floor.  The five value
/// weights then sum to 0.90..1.00 and value() stays inside 0..1 without renormalising.  v1 keeps the flat 0.10 term.
inline constexpr float kPolicyPredictGainStart = 0.75f;
inline constexpr float kPolicyPredictGainMin = 0.50f;
inline constexpr float kPolicyPredictGainStep = 0.01f;

/// The cost sample's weight for one measurement, and the penalty's clamp.  The penalty is in ms per miss;
/// 1 ms is the neutral value before any sample exists.
inline constexpr float kPolicyCostAlpha = 0.20f;
inline constexpr float kPolicyCostMin = 0.01f;
inline constexpr float kPolicyCostMax = 64.f;
inline constexpr float kPolicyCostNeutral = 1.f;

/// A resident's place in the gradient.  Reporting only; every decision uses the continuous warmth.
enum class Residency : std::uint8_t { cold = 0, warm = 1, hot = 2, stage = 3 };

/// Hermite smoothstep: 0 below a, 1 above b, C1 in between.
inline float policy_smoothstep(float a, float b, float x) {
    if (!(b > a)) return x >= a ? 1.f : 0.f;
    if (x <= a) return 0.f;
    if (x >= b) return 1.f;
    const float t = (x - a) / (b - a);
    return t * t * (3.f - 2.f * t);
}

/// True when a newcomer of this value per byte may take this resident's slot.  Split out so a caller that
/// already knows the three numbers does not reach into the class.
inline bool policy_swap_wins(float in_density, float out_density, float out_multiplier, float damper,
                             float margin = kPolicyMargin) {
    if (!(in_density > 0.f) || !(out_density > 0.f)) return in_density > 0.f && !(out_density > 0.f);
    return in_density >= margin * out_multiplier * damper * out_density;
}

/// Per-layer hot fraction for one report: the smallest, middle and largest share of a layer's experts that
/// are resident.  `shares` is one value per MoE layer, 0..1.  Reporting only; sorts its own copy.
struct HotFraction {
    float min = 0.f;
    float median = 0.f;
    float max = 0.f;
};

inline HotFraction policy_hot_fraction(std::vector<float> shares) {
    HotFraction h;
    if (shares.empty()) return h;
    std::sort(shares.begin(), shares.end());
    h.min = shares.front();
    h.max = shares.back();
    const std::size_t mid = shares.size() / 2;
    h.median = shares.size() % 2u ? shares[mid] : 0.5f * (shares[mid - 1] + shares[mid]);
    return h;
}

/// The adaptive policy's state: one table of counts, gaps and shares, sized once by resize().
///
/// Threading: the engine owns one and calls it from the routing path and the request boundary under its own
/// serialisation.  Nothing here allocates after resize().
class ExpertPolicy {
public:
    /// `experts` is the whole table; `per_layer` lets every share be taken inside one layer.  When
    /// `per_layer` is 0 the table behaves as one layer, which is the safe fallback for a caller that does
    /// not know the geometry.
    void resize(std::size_t experts, std::size_t per_layer = 0) {
        count_.assign(experts, 0.f);
        fast_.assign(experts, 0.f);
        slow_.assign(experts, 0.f);
        gap_.assign(experts, 0.f);
        lifetime_.assign(experts, 0.f);
        predict_.assign(experts, 0.f);
        predicted_.assign(experts, 0.f);
        last_.assign(experts, -1);
        evicted_.assign(experts, -1);
        protect_.assign(experts, 0u);
        staged_.assign(experts, -1);
        staged_bytes_.assign(experts, 0.f);
        layer_ = per_layer > 0 ? per_layer : (experts > 0 ? experts : 1);
        const std::size_t layers = experts > 0 ? (experts + layer_ - 1) / layer_ : 1;
        total_.assign(layers, 0.f);
        fast_total_.assign(layers, 0.f);
        slow_total_.assign(layers, 0.f);
        // The inner half-life cadence runs inside advance(), so the scratch vector target_half_life() sorts must
        // already own its capacity: one reserve here keeps the hot path allocation-free from the first step.
        gaps_.reserve(experts);
        // A resize is a fresh table: every derived value goes with the old geometry.  Leaving the clock, the
        // half-life, the cost sample or a staged byte behind would score new experts against a previous model's
        // measurements, and a second resize (a new geometry, a test, a multi-card trim) would inherit them.
        clock_ = 0;
        half_ = 256.f;
        thrash_ = 0.f;
        pass_gen_ = 0u;
        pred_layer_ = pred_context_ = pred_partner_ = pred_gain_on_ = false;
        admit_v2_ = false;
        predict_gain_ = 1.f;
        layer_decay_ = 0.f;
        adapt_at_ = 0;
        prev_layer_ = -1;
        id_ring_at_ = id_ring_len_ = 0;
        layer_tab_.clear();
        context_.clear();
        penalty_ = kPolicyCostNeutral;
        cpu_ms_ = copy_ms_ = 0.f;
        cost_samples_ = 0.f;
        stage_budget_ = 0.f;
        staged_total_ = 0.f;
        stage_conf_ = 0.5f;
        stage_hits_ = stage_misses_ = 0.f;
        hits_ = misses_ = swaps_in_ = evictions_out_ = stage_admissions_ = 0;
        host_serves_ = 0;
        copied_bytes_ = 0.0;
        host_ms_ = 0.f;
        copy_rate_ = 0.f;
        guess_noted_ = guess_hit_ = 0;
    }

    std::size_t size() const { return count_.size(); }
    bool empty() const { return count_.empty(); }
    std::size_t layer_size() const { return layer_; }

    /// The token clock.  It moves forward only; every decay is measured against it.
    void set_clock(std::int64_t written) {
        const std::int64_t next = written > 0 ? written : 0;
        if (next > clock_) advance(next - clock_);
    }
    std::int64_t clock() const { return clock_; }

    /// Move the clock and decay all three tracks in place: one exp2 per track, not one per expert.
    void advance(std::int64_t written) {
        if (written <= 0) return;
        const float ff = std::exp2(-(float) written / kPolicyFastHalf);
        const float fm = std::exp2(-(float) written / std::max(half_, 1.f));
        const float fs = std::exp2(-(float) written / kPolicySlowHalf);
        // One pass over the table, not three: the three factors are already known and an expert's three tracks are
        // independent of every other expert's, so interleaving the same three multiplies changes no arithmetic
        // result - only the number of sweeps over the vectors.
        const std::size_t n = count_.size();
        for (std::size_t i = 0; i < n; ++i) {
            fast_[i] *= ff;
            count_[i] *= fm;
            slow_[i] *= fs;
        }
        clock_ += written;
        // The transition table ages on a coarse cadence, never per token: a pass over it every kPolicyLayerHalf
        // written tokens, so a pattern the workload left behind fades without a hot-loop sweep.
        if (pred_layer_ && !layer_tab_.empty()) {
            layer_decay_ += (float) written;
            // Count the whole half-lives that elapsed once, then apply them as one closed form per slot instead of
            // sweeping the whole table once per half-life.  The accumulator keeps only the sub-half residue, so a
            // big jump (a prefill, a test) cannot leave a residue that re-triggers a sweep on every later token.
            const std::int64_t halves = (std::int64_t) (layer_decay_ / kPolicyLayerHalf);
            layer_decay_ -= (float) halves * kPolicyLayerHalf;
            // A uint16 count reaches 1 after at most 16 halvings (65535 / 2^16 < 1), and every later halving is
            // the identity on 0 and 1, so clamping the applied work at 16 is exact, not an approximation.
            const int rounds = halves > 16 ? 16 : (int) halves;
            if (rounds > 0) {
                const std::uint32_t div = (std::uint32_t) 1u << rounds;   // 2^rounds, rounds in 1..16
                for (LayerSlot& s : layer_tab_) {
                    if (s.count > 1) {
                        // ceil(count / 2^rounds), the closed form of `rounds` applications of (count + 1) >> 1.
                        // Proof: (c + 1) >> 1 == ceil(c / 2) for every integer c >= 0, and
                        // ceil(ceil(c / 2^k) / 2) == ceil(c / 2^(k+1)), so by induction k rounds of the step equal
                        // one ceil(c / 2^k).  For c > 1 that value is at least 1, so max(1, ...) only restates the
                        // old guard (a count of 1 was never halved further).
                        const std::uint32_t q = ((std::uint32_t) s.count + div - 1u) / div;
                        s.count = (std::uint16_t) (q > 0u ? q : 1u);
                    }
                }
            }
        }
        // Adapt inside one long answer, not only at a request boundary: every kPolicyAdaptEvery written tokens the
        // session's own rhythm gets one bounded step.  On an empty table there is nothing to measure.  This does
        // not allocate on the hot path: target_half_life() reuses gaps_, whose capacity survives the first call.
        // One step per advance(), never one per elapsed period: a 131072-token prefill jump would otherwise run 512
        // full-table median passes in one call.  The step is still bounded by kPolicyHalfStep, and the request
        // boundary takes its own step, so a large jump converges over the next few calls without a stall.
        if (count_.empty()) return;
        adapt_at_ += written;
        if (adapt_at_ >= adapt_every_) {
            adapt_at_ %= adapt_every_;
            adapt_half_life();
        }
    }

    void set_half_life(float tokens) {
        half_ = std::clamp(tokens, half_min_, half_max_);
    }
    float half_life() const { return half_; }

    // ---- the tunables ---------------------------------------------------------------------------------
    //
    // Every knob below is inert until a caller sets it: the defaults are the constants at the top of this
    // file, so an arch that sets none of them runs exactly the cache it always ran.  The engine exposes them
    // on the command line (and in the run config) so one operator can make one model's cache react faster
    // and admit more hot experts without moving another model's numbers.

    /// The half-life's range.  A lower floor lets a short, fast-moving task forget in tens of tokens.
    void set_half_bounds(float lo, float hi) {
        const float a = std::clamp(lo > 0.f ? lo : kPolicyHalfMin, 16.f, 16384.f);
        const float b = std::clamp(hi > 0.f ? hi : kPolicyHalfMax, a, 65536.f);
        half_min_ = a;
        half_max_ = b;
        half_ = std::clamp(half_, half_min_, half_max_);
    }
    float half_min() const { return half_min_; }
    float half_max() const { return half_max_; }

    /// The most one step may move the half-life, as a share of its current value.  The default is a quarter;
    /// a bigger step converges sooner and can overshoot, a smaller one is smoother.
    void set_half_step(float share) {
        half_step_ = std::clamp(share > 0.f ? share : kPolicyHalfStep, 0.01f, 1.f);
    }
    float half_step() const { return half_step_; }

    /// How many written tokens between two inner adaptation steps.  The request boundary always takes one.
    void set_adapt_every(std::int64_t tokens) {
        adapt_every_ = tokens > 0 ? tokens : kPolicyAdaptEvery;
    }
    std::int64_t adapt_every() const { return adapt_every_; }

    /// A fixed v2 admission margin, 0 for the hit-rate-driven one.  Clamped to [1, 4]: a tie never evicts.
    void set_admit_margin(float margin) {
        admit_margin_ = margin > 0.f ? std::clamp(margin, 1.f, 4.f) : 0.f;
    }
    float admit_margin_setting() const { return admit_margin_; }

    /// The v1 eviction margin.  Default kPolicyMargin.
    void set_margin(float margin) {
        margin_ = margin >= 1.f ? std::min(margin, 8.f) : kPolicyMargin;
    }
    float margin_setting() const { return margin_; }

    /// Multiply the half-life by one factor, clamped to the range.  The engine's hit-rate controller steers
    /// the memory with this: a low hit rate asks for a longer memory, a high one lets it follow the workload.
    void nudge_half_life(float factor) {
        if (!(factor > 0.f)) return;
        half_ = std::clamp(half_ * factor, half_min_, half_max_);
    }

    /// A profile's hot count for an expert, as of now.  Used once at load, so a cold start is the profile order.
    void seed(std::size_t i, float hot) {
        if (i >= size()) return;
        const float v = hot > 0.f ? hot : 0.f;
        count_[i] = v;
        fast_[i] = v;
        slow_[i] = v;
        last_[i] = clock_;
        gap_[i] = 0.f;
    }

    /// One use at the current clock.  `n` uses in the same call share one gap update, as one routing event.
    void observe(std::size_t i, int n = 1) {
        if (i >= size() || n <= 0) return;
        if (predicted_[i] > 0.f) {   // the pass routed a guessed expert: one confirmation, then ordinary evidence
            predicted_[i] = 0.f;
            ++guess_hit_;
            // A prediction the pass confirmed buys the prediction term a little more weight, up to its full 0.10.
            if (pred_gain_on_)
                predict_gain_ = std::min(1.f, predict_gain_ + kPolicyPredictGainStep);
        }
        const float add = (float) n;
        if (last_[i] >= 0) {
            const float d = (float) (clock_ - last_[i]);
            if (d > 0.f) gap_[i] = gap_[i] > 0.f ? gap_[i] * (1.f - kPolicyGapAlpha) + d * kPolicyGapAlpha : d;
        }
        count_[i] += add;
        fast_[i] += add;
        slow_[i] += add;
        last_[i] = clock_;
        if (staged_[i] >= 0) note_stage_used(i);
    }

    /// The profile's long-run share for an expert, 0..1.  The engine refreshes it at a request boundary.
    void set_lifetime(std::size_t i, float share) {
        if (i < size()) lifetime_[i] = share > 0.f ? std::min(share, 1.f) : 0.f;
    }

    /// The partner table's co-activation share for an expert, 0..1.
    void set_prediction(std::size_t i, float share) {
        if (i < size()) predict_[i] = share > 0.f ? std::min(share, 1.f) : 0.f;
    }

    /// A drafter's guess that the next pass will route this expert: exact ids only, at one flat share, held in its
    /// own channel so it never adds to the partner table's and never looks like evidence.  `observe()` consumes it.
    void note_prediction(std::size_t i, float share) {
        if (i >= size() || !(share > 0.f)) return;
        const float v = std::min(share, 1.f);
        if (!(predicted_[i] > 0.f)) ++guess_noted_;
        predicted_[i] = std::max(predicted_[i], v);
    }

    /// Age the guessed-row channel: a prediction no pass confirms fades by its own half-life.  A share that has
    /// faded below the staging floor is dropped to zero: below that floor it cannot buy a probation slot, and a
    /// residue would keep note_prediction() from counting the next guess at the same expert, which biases the
    /// session's measured guess recall upward.
    void fade_prediction(std::int64_t written) {
        if (written <= 0) return;
        const float f = std::exp2(-(float) written / kPolicyGuessHalf);
        for (float& v : predicted_) {
            v *= f;
            if (v < kPolicyStageAt) v = 0.f;
        }
    }

    /// The guess channel's share for an expert, 0 when nothing predicted it.
    float predicted(std::size_t i) const { return i < size() ? predicted_[i] : 0.f; }

    // ---- v2 statistical predictors ---------------------------------------------------------------------
    //
    // Three sources feed the one prediction channel above: the cross-layer transition table, the token-window
    // memory, and the engine's widened partner share (set_prediction()).  Every source writes through
    // note_prediction()/set_prediction(), so the strongest per expert wins and no sum can exceed 1.  All three are
    // off until enable_predictors(), which only the v2 engine path calls; v1 and classic never allocate them.

    /// Turn the predictors on.  `layer` sizes the transition table, `context` the token-window table; `partner` only
    /// makes refresh_partners() feed the extra follower terms.  Called once after resize(), never per token.
    void enable_predictors(bool layer, bool context, bool partner) {
        pred_layer_ = layer;
        pred_context_ = context;
        pred_partner_ = partner;
        if (layer && layer_tab_.size() != size() * (std::size_t) kPolicyLayerSlots)
            layer_tab_.assign(size() * (std::size_t) kPolicyLayerSlots, LayerSlot{});
        if (context && context_.size() != (std::size_t) kPolicyContextCap)
            context_.assign((std::size_t) kPolicyContextCap, ContextEntry{});
        pred_gain_on_ = layer || context || partner;
        if (pred_gain_on_) predict_gain_ = kPolicyPredictGainStart;
        prev_layer_ = -1;
        for (int r = 0; r < kPolicyLayerRows; ++r) prev_n_[r] = 0;
    }
    bool layer_predictor() const { return pred_layer_; }
    bool context_predictor() const { return pred_context_; }
    bool partner_predictor() const { return pred_partner_; }

    /// The prediction term's gain: 1.00 when no predictor is on, else the session's own 0.50..1.00.
    float predict_gain() const { return pred_gain_on_ ? predict_gain_ : 1.f; }

    /// The cross-layer predictor: at the start of `layer`, propose the experts the last token's experts of the
    /// previous MoE layer led to.  Reads only what layer_learn_row() stored; never touches the model.
    void layer_predict(int layer) {
        if (!pred_layer_ || layer_tab_.empty() || layer < 0 || prev_layer_ < 0 || prev_layer_ >= layer) return;
        if ((std::size_t) prev_layer_ >= layers()) return;
        for (int r = 0; r < kPolicyLayerRows; ++r) {
            for (int k = 0; k < prev_n_[r]; ++k) {
                const std::size_t base =
                    (std::size_t) prev_layer_ * layer_ + (std::size_t) prev_ids_[r][k];
                if (base * (std::size_t) kPolicyLayerSlots + kPolicyLayerSlots > layer_tab_.size()) continue;
                const LayerSlot* s = &layer_tab_[base * (std::size_t) kPolicyLayerSlots];
                for (int q = 0; q < kPolicyLayerSlots; ++q) {
                    if (s[q].count == 0 || s[q].id >= layer_) continue;
                    const float c = (float) s[q].count;
                    const float share = kPolicyLayerShare * (c / (c + kPolicyLayerSupport));
                    note_prediction((std::size_t) layer * layer_ + (std::size_t) s[q].id, share);
                }
            }
        }
    }

    /// One routed row of `layer`: remember its expert ids for the next layer, and, when `learn`, count the pairs
    /// (previous layer's expert -> this layer's expert) for the same row.  Rows above kPolicyLayerRows are ignored.
    void layer_learn_row(int layer, int row, const int* ids, int n, bool learn) {
        if (!pred_layer_ || layer < 0 || row < 0 || row >= kPolicyLayerRows || !ids || n <= 0) return;
        if (n > kPolicyLayerMax) n = kPolicyLayerMax;
        const int prev = prev_layer_;
        const int prev_n = prev_n_[row];
        std::uint16_t old[kPolicyLayerMax];
        for (int k = 0; k < prev_n; ++k) old[k] = prev_ids_[row][k];
        int m = 0;
        for (int k = 0; k < n; ++k) {
            if (ids[k] < 0 || ids[k] >= (int) layer_) continue;
            prev_ids_[row][m++] = (std::uint16_t) ids[k];
        }
        prev_n_[row] = (std::uint8_t) m;
        prev_layer_ = layer;
        if (!learn || prev < 0 || prev >= (int) layers() || prev == layer || layer >= (int) layers()) return;
        for (int pk = 0; pk < prev_n; ++pk) {
            const int e = old[pk];
            if (e < 0 || e >= (int) layer_) continue;
            LayerSlot* out = &layer_tab_[((std::size_t) prev * layer_ + (std::size_t) e) *
                                         (std::size_t) kPolicyLayerSlots];
            for (int k = 0; k < n; ++k) {
                if (ids[k] < 0 || ids[k] >= (int) layer_) continue;
                bump_slot(out, (std::uint16_t) ids[k]);
            }
        }
    }

    /// Count (previous layer expert -> this layer expert) pairs for one row.  Public so keep() can feed the rows the
    /// window kept from its capture, where the previous layer's set is explicit.
    void layer_learn_pair(int prev_layer, const int* prev_ids, int prev_n, int layer, const int* ids, int n) {
        if (!pred_layer_ || layer_tab_.empty()) return;
        if (prev_layer < 0 || prev_layer >= layer || prev_layer >= (int) layers() || layer >= (int) layers() ||
            !prev_ids || !ids || n <= 0) return;
        if (n > kPolicyLayerMax) n = kPolicyLayerMax;
        if (prev_n > kPolicyLayerMax) prev_n = kPolicyLayerMax;
        for (int pk = 0; pk < prev_n; ++pk) {
            const int e = prev_ids[pk];
            if (e < 0 || e >= (int) layer_) continue;
            LayerSlot* out = &layer_tab_[((std::size_t) prev_layer * layer_ + (std::size_t) e) *
                                         (std::size_t) kPolicyLayerSlots];
            for (int k = 0; k < n; ++k) {
                if (ids[k] < 0 || ids[k] >= (int) layer_) continue;
                bump_slot(out, (std::uint16_t) ids[k]);
            }
        }
    }

    /// Diagnostic: the transition count from expert e of prev_layer to expert target of the next layer.
    int layer_count(int prev_layer, int e, int target) const {
        if (layer_tab_.empty() || prev_layer < 0 || prev_layer >= (int) layers() || e < 0 || e >= (int) layer_) return 0;
        const LayerSlot* row = &layer_tab_[((std::size_t) prev_layer * layer_ + (std::size_t) e) *
                                            (std::size_t) kPolicyLayerSlots];
        for (int q = 0; q < kPolicyLayerSlots; ++q)
            if (row[q].count != 0 && row[q].id == target) return row[q].count;
        return 0;
    }

    /// The tokens of the pass about to run, so a window key can be built without a copy.  Valid until the next call.
    void context_begin(const std::int32_t* tokens, int n) {
        ctx_tokens_ = tokens;
        ctx_tokens_n_ = tokens ? (n > 0 ? n : 0) : 0;
    }

    /// The accepted ids of a finished call, oldest first.  Only the last kPolicyContextIds matter.
    void context_accept(const std::int32_t* tokens, int n) {
        if (!pred_context_ || !tokens || n <= 0) return;
        for (int k = std::max(0, n - kPolicyContextIds); k < n; ++k) {
            id_ring_[id_ring_at_] = tokens[k];
            id_ring_at_ = (id_ring_at_ + 1) % kPolicyContextIds;
            if (id_ring_len_ < kPolicyContextIds) ++id_ring_len_;
        }
    }

    /// Propose the experts a repeated token window routed last time, one lookup per layer for the first row.
    void context_predict() {
        if (!pred_context_ || context_.empty()) return;
        std::uint32_t win[kPolicyContextIds];
        context_window(0, win);
        context_predict_window(win);
    }

    /// The same for a window given outright.  Public so a test can drive exact ids without a token stream.
    void context_predict_window(const std::uint32_t* win) {
        if (!pred_context_ || context_.empty() || !win) return;
        const std::size_t nl = layers();
        for (std::size_t il = 0; il < nl; ++il) {
            const std::uint64_t key = context_key(win, (int) il);
            const ContextEntry& e = context_[context_slot(key)];
            if (e.key != key || (float) (clock_ - e.at) > kPolicyContextHalf) continue;
            for (std::uint16_t q = 0; q < e.n && q < (std::uint16_t) kPolicyLayerMax; ++q) {
                const std::size_t i = il * layer_ + (std::size_t) e.ids[q];
                if (i < size()) note_prediction(i, kPolicyContextShare);
            }
        }
    }

    /// Count the expert set of one routed row against the window of ids that ends at that row.
    void context_learn_row(int layer, int row, const int* ids, int n) {
        if (!pred_context_ || context_.empty() || layer < 0 || layer >= (int) layers() || !ids || n <= 0) return;
        if (row < 0) return;
        if (n > kPolicyLayerMax) n = kPolicyLayerMax;
        std::uint32_t win[kPolicyContextIds];
        context_window(row, win);
        context_learn_window(win, layer, ids, n);
    }

    /// The same for a window given outright.  `ids` are the layer's expert ids.
    void context_learn_window(const std::uint32_t* win, int layer, const int* ids, int n) {
        if (!pred_context_ || context_.empty() || !win || !ids || n <= 0) return;
        if (layer < 0 || layer >= (int) layers()) return;
        if (n > kPolicyLayerMax) n = kPolicyLayerMax;
        const std::uint64_t key = context_key(win, layer);
        ContextEntry& e = context_[context_slot(key)];
        if (e.key != key) {
            e = ContextEntry{};
            e.key = key;
        }
        e.at = clock_;
        e.n = 0;
        for (int k = 0; k < n && e.n < (std::uint16_t) kPolicyLayerMax; ++k) {
            if (ids[k] < 0 || ids[k] >= (int) layer_) continue;
            e.ids[e.n++] = (std::uint16_t) ids[k];
        }
        for (int k = 0; k < kPolicyContextIds; ++k) e.win[k] = win[k];
    }

    /// Forget every learned window.  A new workload's ids say nothing about the old one's routing.
    void context_clear() {
        for (ContextEntry& e : context_) e = ContextEntry{};
        id_ring_at_ = 0;
        id_ring_len_ = 0;
    }

    /// Diagnostic: the hash of one window and layer, so a colliding pair can be built in a test.
    std::uint64_t context_key(const std::uint32_t* win, int layer) const {
        std::uint64_t h = 1469598103934665603ull;   // FNV-1a
        for (int k = 0; k < kPolicyContextIds; ++k) {
            h ^= (std::uint64_t) win[k];
            h *= 1099511628211ull;
        }
        h ^= (std::uint64_t) (std::uint32_t) layer;
        h *= 1099511628211ull;
        return h ? h : 1ull;
    }
    static std::size_t context_slot(std::uint64_t key) {
        return (std::size_t) (key % (std::uint64_t) kPolicyContextCap);
    }

    /// The decayed counts.  Decay happens in advance(), so these are plain reads.
    float frequency(std::size_t i) const { return i < size() ? count_[i] : 0.f; }
    float fast_frequency(std::size_t i) const { return i < size() ? fast_[i] : 0.f; }
    float slow_frequency(std::size_t i) const { return i < size() ? slow_[i] : 0.f; }

    /// Tokens since the expert was last routed; -1 when it never was.
    float age(std::size_t i) const {
        if (i >= size() || last_[i] < 0) return -1.f;
        return (float) (clock_ - last_[i]);
    }

    /// The average token gap between two uses; 0 when it has not been seen twice.
    float reuse_gap(std::size_t i) const { return i < size() ? gap_[i] : 0.f; }

    /// One pass over the table: the per-layer totals that turn counts into shares, and each layer's best
    /// value's denominator.  No transcendental, no allocation.
    void refresh() {
        std::fill(total_.begin(), total_.end(), 0.f);
        std::fill(fast_total_.begin(), fast_total_.end(), 0.f);
        std::fill(slow_total_.begin(), slow_total_.end(), 0.f);
        for (std::size_t i = 0; i < size(); ++i) {
            const std::size_t l = layer_index(i);
            total_[l] += count_[i];
            fast_total_[l] += fast_[i];
            slow_total_[l] += slow_[i];
        }
    }

    /// The session's total medium demand.  Reporting.
    float total() const {
        float t = 0.f;
        for (float v : total_) t += v;
        return t;
    }

    /// The multi-timescale share of demand inside the expert's own layer, 0..1.
    float value(std::size_t i) const {
        if (i >= size()) return 0.f;
        const std::size_t l = layer_index(i);
        const float tf = fast_total_[l], tm = total_[l], ts = slow_total_[l];
        const float hf = tf > 0.f ? fast_[i] / tf : 0.f;
        const float hm = tm > 0.f ? count_[i] / tm : 0.f;
        const float hs = ts > 0.f ? slow_[i] / ts : 0.f;
        const float guess = std::max(predict_[i], predicted_[i]) * predict_gain();
        const float v = kPolicyFastWeight * hf + kPolicyMidWeight * hm + kPolicySlowWeight * hs +
                        kPolicyUsedWeight * lifetime_[i] + kPolicyPredictWeight * guess;
        return std::clamp(v, 0.f, 1.f);
    }

    /// The measured miss penalty, in ms.  One number for the table: within a family every expert is one size,
    /// so a cost cannot rank two of them.  It decides the placement veto in swap_wins().
    float miss_penalty() const { return penalty_; }
    float cpu_ms() const { return cpu_ms_; }
    float copy_ms() const { return copy_ms_; }
    bool cost_known() const { return cost_samples_ > 0.5f; }

    /// One measurement, in milliseconds per expert.  Non-positive or non-finite values are ignored: an infinite
    /// sample would drive the stored cost to infinity and make every later veto a NaN comparison.
    void note_cost(float cpu_ms, float copy_ms) {
        if (!(cpu_ms > 0.f) || !(copy_ms > 0.f)) return;
        if (!std::isfinite(cpu_ms) || !std::isfinite(copy_ms)) return;
        const float p = std::clamp(std::min(cpu_ms, copy_ms), kPolicyCostMin, kPolicyCostMax);
        penalty_ += kPolicyCostAlpha * (p - penalty_);
        cost_samples_ += 1.f;
        cpu_ms_ += kPolicyCostAlpha * (cpu_ms - cpu_ms_);
        copy_ms_ += kPolicyCostAlpha * (copy_ms - copy_ms_);
    }

    /// Is running this expert on the CPU cheaper than copying it up?  `upload_queue` is the number of copies
    /// already waiting: a saturated queue pushes the answer toward the CPU.  The card's compute time is on
    /// both paths, so beating the copy alone is enough.
    bool serve_on_cpu(std::size_t i, int upload_queue = 0) const {
        if (i >= size() || !cost_known()) return false;
        const float queued = copy_ms_ * (1.f + 0.25f * (float) std::max(0, upload_queue));
        return cpu_ms_ <= queued;
    }

    // ---- the score ------------------------------------------------------------------------------------

    /// Value per byte of VRAM.  This is the number every placement decision compares.
    float residency_score(std::size_t i, float bytes) const {
        return bytes > 0.f ? value(i) / bytes : 0.f;
    }

    /// The same number under its older name.
    float density(std::size_t i, float bytes) const { return residency_score(i, bytes); }

    /// Where the expert sits between its layer's cold line and hot line, 0..1.
    float warmth(std::size_t i, float layer_best) const {
        if (!(layer_best > 0.f)) return 0.f;
        const float r = value(i) / layer_best;
        return policy_smoothstep(kPolicyWarmAt, kPolicyHotAt, r);
    }

    /// The named state, for a report.  Never used to decide a swap.
    Residency tier(std::size_t i, float layer_best) const {
        if (staged(i)) return Residency::stage;
        if (!(layer_best > 0.f)) return Residency::cold;
        const float r = value(i) / layer_best;
        if (r >= kPolicyHotAt) return Residency::hot;
        if (r >= kPolicyWarmAt) return Residency::warm;
        return Residency::cold;
    }

    /// The multiplier on a resident's score before a newcomer may take its slot: 0.85 cold .. 1.30 hot,
    /// and 0.70 for a staged expert that has not earned its slot yet.
    float evict_multiplier(std::size_t i, float layer_best) const {
        const float base = kPolicyColdGrace + (kPolicyHotGuard - kPolicyColdGrace) * warmth(i, layer_best);
        return staged(i) ? std::min(base, kPolicyStageGrace) : base;
    }

    /// Uses expected over one half-life if the expert keeps its rhythm.  0 when never routed; the neutral
    /// value when the rhythm is not known.  Staleness is already in the decayed count.
    float payback(std::size_t i) const {
        if (i >= size() || last_[i] < 0) return 0.f;
        const float g = gap_[i];
        if (!(g > 0.f)) return kPolicyPayback;
        return half_ / std::max(g, 1.f);
    }

    /// A copy is worth making: the expert recurs inside the half-life.
    bool worth_swap(std::size_t i) const {
        if (i >= size() || last_[i] < 0) return false;
        return payback(i) >= kPolicyPayback;
    }

    /// Tokens until the expert's own average gap says it is due again; negative when overdue, -1 when
    /// its rhythm is not known.  Measured, not tuned: it is the same gap payback() uses.
    float next_use_gap(std::size_t i) const {
        if (i >= size() || last_[i] < 0 || !(gap_[i] > 0.f)) return -1.f;
        return gap_[i] - (float) (clock_ - last_[i]);
    }

    /// The resident is due again inside half its own gap: it is about to be a hit, so it is not evicted.
    bool imminent(std::size_t i) const {
        const float g = next_use_gap(i);
        return g >= 0.f && g <= kPolicyImminentShare * gap_[i];
    }

    /// The swap rule: value per byte, against the resident's, its state and the damper.  A resident the
    /// current pass is using is never a victim, nor is one its own rhythm says is due again now.  A miss
    /// the CPU serves more cheaply than a copy is not moved.  With no `swap_slots` (--expert-swaps 0) the
    /// cache is frozen and this answers no for every pair.
    ///
    /// v2 admission (`HYPER_EXPERT_ADMIT=v2`) replaces the density margin and its two vetoes with the
    /// expected-value rule below; the default, v1 and a cold start all take v1_swap_wins() unchanged.
    bool swap_wins(std::size_t in, float in_bytes, std::size_t out, float out_bytes, float out_layer_best,
                   int swap_slots = 1) const {
        if (swap_slots <= 0) return false;
        if (in >= size() || out >= size()) return false;
        if (is_protected(out)) return false;
        if (imminent(out)) return false;
        if (admit_v2_ && admit_ready()) return admit_v2_wins(in, in_bytes, out, out_bytes, out_layer_best);
        return v1_swap_wins(in, in_bytes, out, out_bytes, out_layer_best);
    }

    /// Today's rule, unchanged.  The default and the cold-start fallback: value per byte against the
    /// resident's, the copy veto and the payback veto.
    bool v1_swap_wins(std::size_t in, float in_bytes, std::size_t out, float out_bytes,
                      float out_layer_best) const {
        if (in >= size() || out >= size()) return false;
        if (!worth_swap(in)) return false;
        if (serve_on_cpu(in) && !staged(out)) return false;
        return policy_swap_wins(residency_score(in, in_bytes), residency_score(out, out_bytes),
                                evict_multiplier(out, out_layer_best), damper(), margin_);
    }

    // ---- v2 admission: the trade in the engine's own units ----------------------------------------------
    //
    // Every number below is measured or is a count of tokens the engine already tracks.  `cpu_ms()` is the
    // measured CPU time of one host-served expert (note_cost()'s sample, from stats_.cpu_ms / stats_.cpu_experts);
    // `copy_rate()` is the engine's timed pinned copy in ms per byte; the use count comes from the expert's own
    // decayed rhythm (gap_ and half_); the prediction share is the one channel the predictors fill, discounted
    // by the staged precision and the prediction gain the policy measures.  No latency is assumed.

    /// Turn the v2 admission rule on.  Off by default, so v1 and the default v2 cache keep today's rule.
    void set_admission(bool v2) { admit_v2_ = v2; }
    bool admission_v2() const { return admit_v2_; }

    /// The samples the value rule needs.  Until they exist it falls back to v1 exactly.
    bool admit_ready() const { return cost_known() && copy_rate_ > 0.f && cpu_ms_ > 0.f; }

    /// What a prediction is worth after its own measured accuracy: the prediction share, times the staged
    /// precision and the prediction gain.  A predictor that has been dropped lately carries less, and one that
    /// has never been right carries nothing.  Only a prediction buys an admission this way; an expert with its
    /// own routing history is justified by that history, not by the guess.
    float prediction_credit(std::size_t i) const {
        if (i >= size()) return 0.f;
        const float share = std::max(predict_[i], predicted_[i]);
        if (!(share > 0.f)) return 0.f;
        return share * stage_precision() * predict_gain();
    }

    /// Expected uses of one expert inside one residency horizon.  Its own measured rhythm when known, else one
    /// (a single predicted or first use), capped at one use per token.
    float expected_uses(std::size_t i) const {
        if (i >= size()) return 0.f;
        if (last_[i] >= 0 && gap_[i] > 0.f) return std::min(half_, half_ / std::max(gap_[i], 1.f));
        return last_[i] >= 0 ? 1.f : (prediction_credit(i) > 0.f ? 1.f : 0.f);
    }

    /// Expected host milliseconds an expert that comes in saves over one horizon:
    ///   (probability it is used) * (measured host ms per serve) * (expected uses)
    /// The probability is 1 for an expert with routing history and the prediction credit for one that only a
    /// prediction names.
    float saved_ms(std::size_t i) const {
        if (i >= size() || !admit_ready()) return 0.f;
        const float p = last_[i] >= 0 ? 1.f : prediction_credit(i);
        return p * cpu_ms_ * expected_uses(i);
    }

    /// Expected host milliseconds a resident is worth keeping over one horizon: the same saved_ms() for the
    /// resident, plus its imminent-reuse guard.  A resident due again inside its own measured gap is worth one
    /// more expected use to keep (the hard half-gap guard still refuses the swap outright).  Its tier multiplier
    /// and the thrash damper are the engine's existing defence of a resident and stay applied.
    float keep_ms(std::size_t i, float out_layer_best) const {
        if (i >= size() || !admit_ready()) return 0.f;
        const float p = last_[i] >= 0 ? 1.f : prediction_credit(i);
        if (!(p > 0.f)) return 0.f;
        float uses = expected_uses(i);
        const float due = next_use_gap(i);
        if (due >= 0.f && due <= gap_[i]) uses += 1.f;
        return p * cpu_ms_ * uses * evict_multiplier(i, out_layer_best) * damper();
    }

    /// Net expected value per byte of letting an expert in: saved ms per byte, minus the measured copy cost of
    /// a byte.  Size weighting lives here, not in the numerator: the same saved milliseconds on a bigger expert
    /// is worth less per byte, so a layer whose experts are larger must clear a higher bar.  (Each supported
    /// family gives every MoE layer one expert size; the code does not assume that.)
    float admit_value_per_byte(std::size_t i, float bytes) const {
        if (i >= size() || !(bytes > 0.f)) return 0.f;
        return saved_ms(i) / bytes - copy_rate_;
    }

    /// The admission margin at the request's measured hit rate: kPolicyAdmitMarginMax with no hits, narrowing to
    /// kPolicyAdmitMarginMin as the hit rate rises.  A tie never evicts.
    float admit_margin() const {
        if (admit_margin_ > 0.f) return admit_margin_;
        const std::int64_t n = hits_ + misses_;
        const float hit = n > 0 ? (float) hits_ / (float) n : 0.f;
        return kPolicyAdmitMarginMin + (kPolicyAdmitMarginMax - kPolicyAdmitMarginMin) * (1.f - hit);
    }

    /// The v2 decision: the incoming expert's net value per byte must be positive and beat the resident's keep
    /// value per byte by the measured margin.  A resident worth nothing is taken for any positive value, as in v1.
    bool admit_v2_wins(std::size_t in, float in_bytes, std::size_t out, float out_bytes,
                       float out_layer_best) const {
        const float in_v = admit_value_per_byte(in, in_bytes);
        if (!(in_v > 0.f)) return false;
        const float out_v = out_bytes > 0.f ? keep_ms(out, out_layer_best) / out_bytes : 0.f;
        if (!(out_v > 0.f)) return true;
        return in_v >= admit_margin() * out_v;
    }

    // ---- execution order (Least-Stale) ----------------------------------------------------------------

    /// A new written token: everything marked before this belongs to a pass that has finished.
    void begin_pass() { ++pass_gen_; }
    /// The pass now running routed this expert; it is the likeliest next reuse and is never a victim.
    void mark_pass(std::size_t i) {
        if (i < size()) protect_[i] = pass_gen_;
    }
    bool is_protected(std::size_t i) const {
        return pass_gen_ != 0u && i < size() && protect_[i] == pass_gen_;
    }

    // ---- staging --------------------------------------------------------------------------------------

    /// A byte budget for predictions.  0 leaves staging off, which is the default.
    void set_stage_budget(float bytes) { stage_budget_ = bytes > 0.f ? bytes : 0.f; }
    float stage_budget() const { return stage_budget_; }
    /// The smallest share of the stage budget that stays usable whatever the measured prediction confidence.
    /// Default kPolicyStageConfMin, which stage_conf() can never fall below anyway.
    void set_stage_min_share(float share) { stage_min_share_ = std::clamp(share, 0.f, 1.f); }
    float stage_min_share() const { return stage_min_share_; }
    /// Bytes the budget may still spend: the budget scaled by how well predictions have gone.
    float stage_room() const { return stage_budget_ > 0.f ? std::max(0.f, stage_budget_ * std::max(stage_conf(), stage_min_share_) - staged_total_) : 0.f; }

    /// Would this expert earn a probation slot?  The budget is the sum of staged bytes, so it binds.
    bool stage_candidate(std::size_t i, float bytes) const {
        if (!(stage_budget_ > 0.f) || bytes <= 0.f || i >= size()) return false;
        if (staged(i)) return false;
        const float p = std::max(predict_[i], predicted_[i]);
        return p >= kPolicyStageAt && bytes <= stage_room();
    }

    bool staged(std::size_t i) const { return i < size() && staged_[i] >= 0; }
    float staged_bytes() const { return staged_total_; }

    /// The expert went in on a prediction: it holds its slot on probation, and its bytes count against the
    /// budget until it is confirmed or dropped.
    void note_staged(std::size_t i, float bytes) {
        if (i >= size() || staged_[i] >= 0) return;
        staged_[i] = clock_;
        staged_bytes_[i] = bytes > 0.f ? bytes : 0.f;
        staged_total_ += staged_bytes_[i];
        ++stage_admissions_;
    }

    /// The prediction came true: the expert is ordinary evidence now.
    void note_stage_used(std::size_t i) {
        if (i >= size() || staged_[i] < 0) return;
        staged_[i] = -1;
        staged_total_ = std::max(0.f, staged_total_ - staged_bytes_[i]);
        staged_bytes_[i] = 0.f;
        ++stage_hits_;
        stage_conf_ = std::min(kPolicyStageConfMax, stage_conf_ + 0.02f);
    }

    /// The prediction was wrong: drop the probation slot cheaply and trust predictions a little less.
    void note_stage_dropped(std::size_t i) {
        if (i >= size() || staged_[i] < 0) return;
        staged_[i] = -1;
        staged_total_ = std::max(0.f, staged_total_ - staged_bytes_[i]);
        staged_bytes_[i] = 0.f;
        ++stage_misses_;
        stage_conf_ = std::max(kPolicyStageConfMin, stage_conf_ - 0.02f);
        if (pred_gain_on_)
            predict_gain_ = std::max(kPolicyPredictGainMin, predict_gain_ - kPolicyPredictGainStep);
    }

    /// A staged expert that has gone this long without a use is a wrong prediction.
    void expire_staged() {
        for (std::size_t i = 0; i < size(); ++i)
            if (staged_[i] >= 0 && (float) (clock_ - staged_[i]) > kPolicyStageWindow) note_stage_dropped(i);
    }

    /// Share of staged experts that were used, 0..1.  Reporting.
    float stage_precision() const {
        const float n = stage_hits_ + stage_misses_;
        return n > 0.f ? stage_hits_ / n : 1.f;
    }
    float stage_conf() const { return stage_conf_; }
    float stage_hits() const { return stage_hits_; }
    float stage_misses() const { return stage_misses_; }

    /// The guessed-row channel: experts a drafter named, and how many of those the next pass actually routed.
    std::int64_t guess_notes() const { return guess_noted_; }
    std::int64_t guess_hits() const { return guess_hit_; }
    /// Confirmed guesses as a share of the experts guessed, 0..1.  Reporting only.
    float guess_recall() const {
        return guess_noted_ > 0 ? (float) guess_hit_ / (float) guess_noted_ : 0.f;
    }

    // ---- the half-life ---------------------------------------------------------------------------------

    /// The half-life the session's own reuse rhythm asks for.
    float target_half_life() const {
        if (size() == 0) return half_;
        gaps_.clear();
        for (std::size_t i = 0; i < size(); ++i)
            if (gap_[i] > 0.f) gaps_.push_back(gap_[i]);
        if (gaps_.empty()) return half_;
        const std::size_t mid = gaps_.size() / 2;
        std::nth_element(gaps_.begin(), gaps_.begin() + (std::ptrdiff_t) mid, gaps_.end());
        return std::clamp(kPolicyGapPerHalf * gaps_[mid], half_min_, half_max_);
    }

    /// One continuous step toward the target: never a doubling, never more than a half-step of the way.
    void adapt_half_life() {
        const float target = target_half_life();
        const float most = half_ * half_step_;
        const float step = std::clamp(target - half_, -most, most);
        half_ = std::clamp(half_ + step, half_min_, half_max_);
    }

    /// A prompt of a batch or more: the old rhythm says nothing about the new task.
    void note_workload_shift() {
        for (float& g : gap_) g *= 0.5f;
        // The token-window memory is keyed on ids, so a new workload's ids must not propose the old one's experts.
        // The transition table is per model and ages by its own decay, so it stays.
        if (pred_context_) context_clear();
    }

    /// The expert left VRAM.  A return before its own rhythm has passed counts as thrash.  A staged resident
    /// that leaves is a wrong prediction: it frees its staged bytes and lowers the confidence, so no exit path
    /// can leak budget.
    void note_evicted(std::size_t i) {
        if (i >= size()) return;
        if (staged_[i] >= 0) note_stage_dropped(i);
        evicted_[i] = clock_;
        ++evictions_out_;
    }

    /// The expert came back into VRAM.
    void note_admitted(std::size_t i) {
        if (i >= size() || evicted_[i] < 0) return;
        const float g = gap_[i] > 0.f ? gap_[i] : half_;
        if ((float) (clock_ - evicted_[i]) < g) thrash_ += 1.f;
        evicted_[i] = -1;
    }

    /// The thrash count fades by half per request, so a burst does not set the margin for the session.
    void end_request() {
        thrash_ *= 0.5f;
        if (thrash_ < 0.5f) thrash_ = 0.f;
        expire_staged();
    }

    float thrash() const { return thrash_; }

    /// The damper on every admission: 1.00 quiet .. 1.50 on a burst of returns.
    float damper() const { return 1.f + std::min(kPolicyThrashMax, thrash_ * kPolicyThrashGain); }

    // ---- second-generation counters (HYPER_EXPERT_CACHE=v2) -----------------------------------------
    //
    // Reporting only: no decision reads these.  They are plain integer adds on the routing path and are fed
    // only when the engine runs v2, so a v1 run pays nothing.  reset_request_counters() clears the
    // per-request ones at the request boundary, after the trace line has read them.

    /// One routed expert was resident in VRAM.
    void note_hit() { ++hits_; }
    /// One routed expert was not resident: it is served from host memory.
    void note_miss() { ++misses_; }
    /// Expert copies that actually reached the copy site: `swaps` of them replaced a resident, and all of
    /// them moved `bytes` from host memory to the card.
    void note_copy_in(std::int64_t swaps, double bytes) {
        if (swaps > 0) swaps_in_ += swaps;
        if (bytes > 0.0) copied_bytes_ += bytes;
    }
    /// Expert-token serves on the CPU, and the measured CPU time they took.
    void note_host_serve(std::int64_t n, float ms) {
        if (n > 0) host_serves_ += n;
        if (ms > 0.f) host_ms_ += ms;
    }
    /// The measured host-to-device rate, ms per byte, from the engine's own timed copy.
    void set_copy_rate(float ms_per_byte) { copy_rate_ = ms_per_byte > 0.f ? ms_per_byte : 0.f; }

    std::int64_t hits() const { return hits_; }
    std::int64_t misses() const { return misses_; }
    /// Hits as a share of the lookups in the current request, 0..100.
    float hit_percent() const {
        const std::int64_t n = hits_ + misses_;
        return n > 0 ? 100.f * (float) hits_ / (float) n : 0.f;
    }
    std::int64_t swaps_in() const { return swaps_in_; }
    std::int64_t evictions_out() const { return evictions_out_; }
    std::int64_t stage_admissions() const { return stage_admissions_; }
    double copied_bytes() const { return copied_bytes_; }
    std::int64_t host_serves() const { return host_serves_; }
    float host_ms() const { return host_ms_; }
    float host_ms_per_serve() const { return host_serves_ > 0 ? host_ms_ / (float) host_serves_ : 0.f; }
    float copy_rate() const { return copy_rate_; }
    /// Total measured copy time this request, from the bytes moved and the engine's measured rate.
    float copy_ms_total() const { return (float) (copied_bytes_ * (double) copy_rate_); }

    /// Start a fresh request's counters.  The lifetime staged precision is deliberately not touched.
    void reset_request_counters() {
        hits_ = 0;
        misses_ = 0;
        swaps_in_ = 0;
        copied_bytes_ = 0.0;
        evictions_out_ = 0;
        stage_admissions_ = 0;
        host_serves_ = 0;
        host_ms_ = 0.f;
        guess_noted_ = 0;
        guess_hit_ = 0;
    }

private:
    std::size_t layers() const { return total_.empty() ? 1 : total_.size(); }

    struct LayerSlot {
        std::uint16_t id = 0;
        std::uint16_t count = 0;
    };
    struct ContextEntry {
        std::uint64_t key = 0;
        std::int64_t at = 0;
        std::uint32_t win[kPolicyContextIds] = {};
        std::uint16_t ids[kPolicyLayerMax] = {};
        std::uint16_t n = 0;
    };

    // Same slot rule as the partner table: a known target gains one; an unknown one takes an empty or weakest
    // slot when that slot's count is 1, else the weakest loses one, so a stable pair survives a stream of one-offs
    // and no count is ever corrupted by a collision (each slot keeps its own id).
    static void bump_slot(LayerSlot* s, std::uint16_t other) {
        for (int i = 0; i < kPolicyLayerSlots; ++i) {
            if (s[i].count != 0 && s[i].id == other) {
                if (s[i].count != 0xFFFF) ++s[i].count;
                return;
            }
        }
        int m = 0;
        for (int i = 1; i < kPolicyLayerSlots; ++i)
            if (s[i].count < s[m].count) m = i;
        if (s[m].count <= 1) {
            s[m].id = other;
            s[m].count = 1;
        } else {
            --s[m].count;
        }
    }

    // The id at window place k of `row` (k = 0 is seven tokens back): the call's own tokens when the row is on
    // them, else the accepted-id ring.  0 stands in for an id the session never saw, which matches nothing.
    std::uint32_t ctx_id_at(int row, int k) const {
        const int at = row - (kPolicyContextIds - 1) + k;
        if (at >= 0) return at < ctx_tokens_n_ ? (std::uint32_t) ctx_tokens_[at] : 0u;
        const int back = -at;   // 1 = the newest accepted id
        if (back > id_ring_len_) return 0u;
        const int pos = (id_ring_at_ - back + kPolicyContextIds * 2) % kPolicyContextIds;
        return (std::uint32_t) id_ring_[pos];
    }

    void context_window(int row, std::uint32_t* out) const {
        for (int k = 0; k < kPolicyContextIds; ++k) out[k] = ctx_id_at(row, k);
    }

    std::size_t layer_index(std::size_t i) const {
        const std::size_t l = i / std::max<std::size_t>(layer_, 1);
        return l < total_.size() ? l : total_.size() - 1;
    }

    std::vector<float> count_;      ///< medium decayed uses, decayed in advance()
    std::vector<float> fast_;       ///< fast decayed uses
    std::vector<float> slow_;       ///< slow decayed uses
    std::vector<float> gap_;        ///< EWMA token gap between two uses, 0 = unknown
    std::vector<float> lifetime_;   ///< the profile's long-run share, 0..1
    std::vector<float> predict_;    ///< the partner table's co-activation share, 0..1
    std::vector<float> predicted_;  ///< a drafter's guessed-row share, 0..1, decayed by fade_prediction()
    std::vector<std::int64_t> last_;      ///< the clock of the last use, -1 = never
    std::vector<std::int64_t> evicted_;   ///< the clock the expert left VRAM, -1 = resident or never
    std::vector<std::int64_t> staged_;    ///< the clock the expert went in on a prediction, -1 = not staged
    std::vector<float> staged_bytes_;     ///< the bytes a staged expert holds against the budget
    std::vector<std::uint32_t> protect_;  ///< the pass that last routed this expert
    std::vector<float> total_;            ///< per-layer medium totals
    std::vector<float> fast_total_;       ///< per-layer fast totals
    std::vector<float> slow_total_;       ///< per-layer slow totals
    mutable std::vector<float> gaps_;     ///< scratch for target_half_life(), reused
    std::size_t layer_ = 1;
    std::int64_t clock_ = 0;
    std::uint32_t pass_gen_ = 0;
    float half_ = 256.f;
    // The tunables.  The defaults reproduce the shipped constants exactly, so every caller that sets none
    // of these sees the cache it always saw.
    float half_min_ = kPolicyHalfMin;
    float half_max_ = kPolicyHalfMax;
    float half_step_ = kPolicyHalfStep;
    std::int64_t adapt_every_ = kPolicyAdaptEvery;
    float admit_margin_ = 0.f;
    float margin_ = kPolicyMargin;
    float thrash_ = 0.f;
    float penalty_ = kPolicyCostNeutral;
    float cpu_ms_ = 0.f;
    float copy_ms_ = 0.f;
    float cost_samples_ = 0.f;
    float stage_budget_ = 0.f;
    float stage_min_share_ = kPolicyStageConfMin;
    float staged_total_ = 0.f;
    float stage_conf_ = 0.5f;
    float stage_hits_ = 0.f;
    float stage_misses_ = 0.f;
    // v2 request counters, cleared by reset_request_counters().
    std::int64_t hits_ = 0;
    std::int64_t misses_ = 0;
    std::int64_t swaps_in_ = 0;
    std::int64_t evictions_out_ = 0;
    std::int64_t stage_admissions_ = 0;
    std::int64_t host_serves_ = 0;
    double copied_bytes_ = 0.0;
    float host_ms_ = 0.f;
    float copy_rate_ = 0.f;
    std::int64_t guess_noted_ = 0;   ///< experts a guessed row named, per request
    std::int64_t guess_hit_ = 0;     ///< of those, the ones the next pass routed
    // v2 statistical predictors: off, and empty, until enable_predictors().
    bool pred_layer_ = false;
    bool pred_context_ = false;
    bool pred_partner_ = false;
    bool pred_gain_on_ = false;
    bool admit_v2_ = false;   ///< HYPER_EXPERT_ADMIT=v2: the expected-value admission, off by default
    float predict_gain_ = 1.f;
    float layer_decay_ = 0.f;
    std::int64_t adapt_at_ = 0;                      ///< tokens accumulated toward the next inner half-life step
    int prev_layer_ = -1;                            ///< the layer layer_learn_row() stored the previous set of
    std::uint16_t prev_ids_[kPolicyLayerRows][kPolicyLayerMax] = {};
    std::uint8_t prev_n_[kPolicyLayerRows] = {};
    std::vector<LayerSlot> layer_tab_;               ///< [previous global expert][slot] -> next-layer expert, count
    std::vector<ContextEntry> context_;              ///< [hash of the last ids, layer] -> the experts it routed
    const std::int32_t* ctx_tokens_ = nullptr;       ///< the call's own tokens, borrowed for the call
    int ctx_tokens_n_ = 0;
    std::int32_t id_ring_[kPolicyContextIds] = {};   ///< the last accepted ids, oldest first, ring order
    int id_ring_at_ = 0;
    int id_ring_len_ = 0;
};

}  // namespace hyper::core
