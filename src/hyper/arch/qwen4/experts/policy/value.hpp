// experts/policy/value.hpp - the adaptive expert-cache policy: value and expected-value math.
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
// supplies those through the engine's registry row, so one policy serves every engine and no
// arch unit gains a branch.  Nothing allocates after resize() except the scratch vector reused by
// target_half_life().
//
// SPLIT.  The class declaration is here, whole, because C++ declares one class in one place.  The method
// bodies are grouped by domain in the sibling translation units: value.cpp (this file's math), admit.cpp
// (admission decisions), evict.cpp (eviction and victim choice), predictors.cpp (the four predictors).
// core/expert_policy.hpp is the umbrella that includes all four.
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

/// THE LOW-RESIDENCY RULES (LEVER-cache-policy.md).  Below a quarter residency the cache cannot hold the session's
/// working set, so two rules keep it from thrashing, copied from the reference engine's low-VRAM block: the swap pace
/// is damped, and the adaptive memory is held short so an unreachable hit target cannot lengthen it into a frozen hot
/// set.  Both are compiled constants, and both are inert AT OR ABOVE 25% RESIDENCY: with resident*4 >= total every
/// function below returns its input unchanged, so the shipped behaviour above the line is exactly today's, byte for
/// byte, and no call site pays more than one integer compare for them.
inline constexpr int kPolicyLowResidencySwapCap = 32;       ///< swaps a token while under a quarter residency
inline constexpr int kPolicyLowResidencySwapCapTight = 16;  ///< swaps a token while under an eighth
inline constexpr float kPolicyLowResidencyHalfMin = 128.f;  ///< the adaptive half-life's low-residency floor
inline constexpr float kPolicyLowResidencyHalfMax = 256.f;  ///< and its low-residency ceiling

/// Is the cache under a quarter residency?  Integer arithmetic: no division, so a per-token caller pays two multiplies
/// at most.  A total of 0 (the shape has not been read yet) answers false, so the rules stay off.
inline bool policy_low_residency(int resident, int total) {
    return total > 0 && resident * 4 < total;
}

/// The swap pace a token may keep at this residency.  Below a quarter it is capped at 32, below an eighth at 16, and
/// at zero slots the cache stops moving entirely, matching the reference engine's low_vram_adapt_swaps().  The cap
/// never widens a budget that is already tighter.  At or above a quarter `cap` is returned unchanged.
inline int policy_low_residency_swap_cap(int cap, int resident, int total) {
    if (total <= 0) return cap;
    if (resident <= 0) return 0;
    if (resident * 8 < total)
        return cap < kPolicyLowResidencySwapCapTight ? cap : kPolicyLowResidencySwapCapTight;
    if (resident * 4 < total) return cap < kPolicyLowResidencySwapCap ? cap : kPolicyLowResidencySwapCap;
    return cap;
}

/// The adaptive half-life at this residency.  Below a quarter it is held inside 128..256 tokens, so a hit target the
/// cache cannot reach no longer buys a longer window; at or above a quarter the value is returned as it came in.
inline float policy_low_residency_half_life(float half, int resident, int total) {
    if (!policy_low_residency(resident, total)) return half;
    return half < kPolicyLowResidencyHalfMin
               ? kPolicyLowResidencyHalfMin
               : (half > kPolicyLowResidencyHalfMax ? kPolicyLowResidencyHalfMax : half);
}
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

/// POLICY V3 (HYPER_QWEN4_POLICY_V3).  The residency policy that completes layers and keeps a share for each
/// live sequence.  The compiled default is the constant below; HYPER_QWEN4_POLICY_V3=0 arms the policy exactly as
/// it ran before this arm existed, byte for byte, because every V3 term is behind one bool test.
inline constexpr bool kEnvPolicyV3Default = true;

/// The last missing slot of a near-complete layer carries this bonus.  A complete layer removes every CPU miss of
/// that layer and lets its grouped card lane run, so its final slot is worth more than a marginal expert of a
/// layer that will stay partial either way.  The bonus is a constant, not a share: any partial layer's expert
/// whose own value exceeds the final slot's value by this much still wins, so a genuinely hot partial layer is
/// never starved, and a layer with no routing mass gets no bonus at all (the eligibility test is in value()).
inline constexpr float kPolicyV3CompletionBonus = 0.20f;

/// A sequence's own last-pass experts carry this bonus, so eight concurrent requests cannot evict each other's
/// working set.  It is smaller than the completion bonus on purpose: keeping a layer whole still comes first, a
/// client's own recent set second, and the global ranking third.  A sequence that has routed nothing for
/// kPolicyV3SeqIdle tokens is idle and its experts lose the bonus, which gives its share back.
inline constexpr float kPolicyV3SeqBonus = 0.12f;
inline constexpr std::int64_t kPolicyV3SeqIdle = 256;

/// The re-rank cost budget.  V3 re-ranks on every written token instead of eight slots every 64 tokens, but a
/// call may still move at most this many experts, because each move costs one expert copy (~0.25 ms measured) and
/// a token's budget cannot pay for more.  The scan that ranks them is one pass over the table (layers * experts,
/// 10,240 for Qwen4) and is already paid by follow(); only the copies are bounded here.
inline constexpr int kPolicyV3ReRankSlots = 4;

/// Is a re-rank due?  V3: every written token, so a layer's working set settles in one pass of the answer rather
/// than over eight 64-token windows.  The old arm: on the accumulated cadence.  Pure so the caller and its test
/// read one rule.
inline bool policy_rerank_due(bool v3, int written, int accumulated, int every) {
    if (v3) return written > 0;
    return accumulated >= every;
}

/// How many pairs one re-rank may move.  V3 ignores the old per-cadence ceiling and caps by the fixed cost
/// budget; the old arm keeps its caller's ceiling exactly.  `old_max` is passed in so the old number still has
/// one owner (decode.cpp) and this header does not carry a second copy of it.
inline int policy_rerank_cap(bool v3, int free_slots, int old_max) {
    if (free_slots <= 0) return 0;
    const int most = v3 ? kPolicyV3ReRankSlots : old_max;
    return free_slots < most ? free_slots : most;
}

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
///
/// The bodies live in the policy translation units; the declaration is here as the one definition point.
class ExpertPolicy {
public:
    // ---- lifecycle and clock -----------------------------------------------------------------------

    /// `experts` is the whole table; `per_layer` lets every share be taken inside one layer.  When
    /// `per_layer` is 0 the table behaves as one layer, which is the safe fallback for a caller that does
    /// not know the geometry.
    void resize(std::size_t experts, std::size_t per_layer = 0);

    std::size_t size() const;
    bool empty() const;
    std::size_t layer_size() const;

    /// The token clock.  It moves forward only; every decay is measured against it.
    void set_clock(std::int64_t written);
    std::int64_t clock() const;

    /// Move the clock and decay all three tracks in place: one exp2 per track, not one per expert.
    void advance(std::int64_t written);

    void set_half_life(float tokens);
    float half_life() const;

    // ---- the tunables ------------------------------------------------------------------------------
    //
    // Every knob below is inert until a caller sets it: the defaults are the constants at the top of this
    // file, so an arch that sets none of them runs exactly the cache it always ran.  The engine exposes them
    // on the command line (and in the run config) so one operator can make one model's cache react faster
    // and admit more hot experts without moving another model's numbers.

    /// The half-life's range.  A lower floor lets a short, fast-moving task forget in tens of tokens.
    void set_half_bounds(float lo, float hi);
    float half_min() const;
    float half_max() const;

    /// The most one step may move the half-life, as a share of its current value.  The default is a quarter;
    /// a bigger step converges sooner and can overshoot, a smaller one is smoother.
    void set_half_step(float share);
    float half_step() const;

    /// How many written tokens between two inner adaptation steps.  The request boundary always takes one.
    void set_adapt_every(std::int64_t tokens);
    std::int64_t adapt_every() const;

    // ---- policy v3: layer budget, completion, sequence share ---------------------------------------
    //
    // Turn the v3 terms on or off.  resize() arms kEnvPolicyV3Default unless HYPER_QWEN4_POLICY_V3=0, and a
    // caller that sets it explicitly (a test, a lab control) overrides both, exactly as heat_gate() does.
    void set_policy_v3(bool on);
    bool policy_v3() const;

    /// The slots the whole cache holds.  The per-layer budget is this number split in proportion to each layer's
    /// routed picks (the medium decayed totals refresh() rebuilds); 0 leaves the budget unset and inert.
    void set_slot_budget(std::size_t slots);
    std::size_t slot_budget() const;

    /// This layer's share of the slot budget, by largest remainder: a layer picked twice as often gets twice the
    /// slots.  Before a budget is set, or while every layer is cold, these answer 0 / a uniform split.
    std::size_t layer_quota(std::size_t layer) const;
    bool quota_known() const;
    float layer_mass(std::size_t layer) const;

    /// The engine's own residency map, fed once a re-rank from the slots it is holding.  value() reads the
    /// per-layer count to price a near-complete layer's last slot.  O(1) a call; a changed flag moves the count.
    void set_resident(std::size_t i, bool on);
    std::size_t layer_residents(std::size_t layer) const;
    std::size_t layer_slots() const;

    /// One expert a sequence routed in its last pass.  The most recent sequence to route an expert owns it, which
    /// is the per-sequence working set the share protects.  An expert untouched for kPolicyV3SeqIdle tokens is
    /// idle and gives its bonus back.
    void note_sequence_expert(int seq, std::size_t i);
    std::size_t active_sequences() const;
    /// The slots one active sequence is guaranteed: half the budget split equally across the active sequences,
    /// so the other half stays globally shared.
    std::size_t sequence_share(int seq) const;

    /// Multiply the half-life by one factor, clamped to the range.  The engine's hit-rate controller steers
    /// the memory with this: a low hit rate asks for a longer memory, a high one lets it follow the workload.
    void nudge_half_life(float factor);

    // ---- evidence ----------------------------------------------------------------------------------

    /// A profile's hot count for an expert, as of now.  Used once at load, so a cold start is the profile order.
    void seed(std::size_t i, float hot);

    /// One use at the current clock.  `n` uses in the same call share one gap update, as one routing event.
    void observe(std::size_t i, int n = 1);

    /// The profile's long-run share for an expert, 0..1.  The engine refreshes it at a request boundary.
    void set_lifetime(std::size_t i, float share);

    /// The partner table's co-activation share for an expert, 0..1.
    void set_prediction(std::size_t i, float share);

    // ---- predictors (bodies in predictors.cpp) -----------------------------------------------------

    /// A drafter's guess that the next pass will route this expert: exact ids only, at one flat share, held in its
    /// own channel so it never adds to the partner table's and never looks like evidence.  `observe()` consumes it.
    void note_prediction(std::size_t i, float share);

    /// Age the guessed-row channel: a prediction no pass confirms fades by its own half-life.
    void fade_prediction(std::int64_t written);

    /// The guess channel's share for an expert, 0 when nothing predicted it.
    float predicted(std::size_t i) const;

    /// Turn the predictors on.  `layer` sizes the transition table, `context` the token-window table; `partner` only
    /// makes refresh_partners() feed the extra follower terms.  Called once after resize(), never per token.
    void enable_predictors(bool layer, bool context, bool partner);
    bool layer_predictor() const;
    bool context_predictor() const;
    bool partner_predictor() const;

    /// The prediction term's gain: 1.00 when no predictor is on, else the session's own 0.50..1.00.
    float predict_gain() const;

    /// The cross-layer predictor: at the start of `layer`, propose the experts the last token's experts of the
    /// previous MoE layer led to.  Reads only what layer_learn_row() stored; never touches the model.
    void layer_predict(int layer);

    /// One routed row of `layer`: remember its expert ids for the next layer, and, when `learn`, count the pairs
    /// (previous layer's expert -> this layer's expert) for the same row.  Rows above kPolicyLayerRows are ignored.
    void layer_learn_row(int layer, int row, const int* ids, int n, bool learn);

    /// Count (previous layer expert -> this layer expert) pairs for one row.  Public so keep() can feed the rows the
    /// window kept from its capture, where the previous layer's set is explicit.
    void layer_learn_pair(int prev_layer, const int* prev_ids, int prev_n, int layer, const int* ids, int n);

    /// Diagnostic: the transition count from expert e of prev_layer to expert target of the next layer.
    int layer_count(int prev_layer, int e, int target) const;

    /// The tokens of the pass about to run, so a window key can be built without a copy.  Valid until the next call.
    void context_begin(const std::int32_t* tokens, int n);

    /// The accepted ids of a finished call, oldest first.  Only the last kPolicyContextIds matter.
    void context_accept(const std::int32_t* tokens, int n);

    /// Propose the experts a repeated token window routed last time, one lookup per layer for the first row.
    void context_predict();

    /// The same for a window given outright.  Public so a test can drive exact ids without a token stream.
    void context_predict_window(const std::uint32_t* win);

    /// The same for the window that ends at token `row` of the call armed by context_begin().  A verify
    /// window's draft tokens are future rows, so a caller that has them before the router runs (decode.cpp)
    /// can propose their experts here.  It only reads the table and writes the guessed-row channel; it never
    /// stores a row, so an unconfirmed draft can never teach the table.
    void context_predict_row(int row);

    /// Count the expert set of one routed row against the window of ids that ends at that row.
    void context_learn_row(int layer, int row, const int* ids, int n);

    /// The same for a window given outright.  `ids` are the layer's expert ids.
    void context_learn_window(const std::uint32_t* win, int layer, const int* ids, int n);

    /// Forget every learned window.  A new workload's ids say nothing about the old one's routing.
    void context_clear();

    /// Diagnostic: the hash of one window and layer, so a colliding pair can be built in a test.
    std::uint64_t context_key(const std::uint32_t* win, int layer) const;
    static std::size_t context_slot(std::uint64_t key);

    // ---- the score ---------------------------------------------------------------------------------

    /// The decayed counts.  Decay happens in advance(), so these are plain reads.
    float frequency(std::size_t i) const;
    float fast_frequency(std::size_t i) const;
    float slow_frequency(std::size_t i) const;

    /// Tokens since the expert was last routed; -1 when it never was.
    float age(std::size_t i) const;

    /// The average token gap between two uses; 0 when it has not been seen twice.
    float reuse_gap(std::size_t i) const;

    /// One pass over the table: the per-layer totals that turn counts into shares, and each layer's best
    /// value's denominator.  No transcendental, no allocation.
    void refresh();

    /// The session's total medium demand.  Reporting.
    float total() const;

    /// The multi-timescale share of demand inside the expert's own layer, 0..1.
    float value(std::size_t i) const;

    /// The measured miss penalty, in ms.  One number for the table: within a family every expert is one size,
    /// so a cost cannot rank two of them.  It decides the placement veto in swap_wins().
    float miss_penalty() const;
    float cpu_ms() const;
    float copy_ms() const;
    bool cost_known() const;

    /// One measurement, in milliseconds per expert.  Non-positive or non-finite values are ignored: an infinite
    /// sample would drive the stored cost to infinity and make every later veto a NaN comparison.
    void note_cost(float cpu_ms, float copy_ms);

    /// Is running this expert on the CPU cheaper than copying it up?  `upload_queue` is the number of copies
    /// already waiting: a saturated queue pushes the answer toward the CPU.  The card's compute time is on
    /// both paths, so beating the copy alone is enough.
    bool serve_on_cpu(std::size_t i, int upload_queue = 0) const;

    /// HYPER_QWEN4_EXPERT_FETCH: when armed, an expert the CPU serves cheaply may
    /// still be admitted to VRAM by the ordinary worth/margin rules - the PCIe/CPU share fills the card
    /// tier instead of being refused for being cheap to serve. The reference defaults it on for cc86/89 cards
    /// with <=13 GiB (measured hit 54->62% on 2x5060 Ti 16 GB, decode +4..43% by kind); here it ships
    /// off behind the arm until a same-binary A/B on this engine says it wins. Body in value.cpp.
    bool fetch_armed() const;

    /// Value per byte of VRAM.  This is the number every placement decision compares.
    float residency_score(std::size_t i, float bytes) const;

    /// The same number under its older name.
    float density(std::size_t i, float bytes) const;

    /// Where the expert sits between its layer's cold line and hot line, 0..1.
    float warmth(std::size_t i, float layer_best) const;

    // ---- eviction and victim choice (bodies in evict.cpp) ------------------------------------------

    /// The named state, for a report.  Never used to decide a swap.
    Residency tier(std::size_t i, float layer_best) const;

    /// The multiplier on a resident's score before a newcomer may take its slot: 0.85 cold .. 1.30 hot,
    /// and 0.70 for a staged expert that has not earned its slot yet.
    float evict_multiplier(std::size_t i, float layer_best) const;

    /// Uses expected over one half-life if the expert keeps its rhythm.  0 when never routed; the neutral
    /// value when the rhythm is not known.  Staleness is already in the decayed count.
    float payback(std::size_t i) const;

    /// A copy is worth making: the expert recurs inside the half-life.
    bool worth_swap(std::size_t i) const;

    /// Tokens until the expert's own average gap says it is due again; negative when overdue, -1 when
    /// its rhythm is not known.  Measured, not tuned: it is the same gap payback() uses.
    float next_use_gap(std::size_t i) const;

    /// The resident is due again inside half its own gap: it is about to be a hit, so it is not evicted.
    bool imminent(std::size_t i) const;

    /// The swap rule: value per byte, against the resident's, its state and the damper.  A resident the
    /// current pass is using is never a victim, nor is one its own rhythm says is due again now.  A miss
    /// the CPU serves more cheaply than a copy is not moved.  With no `swap_slots` (--expert-swaps 0) the
    /// cache is frozen and this answers no for every pair.
    ///
    /// v2 admission (`HYPER_EXPERT_ADMIT=v2`) replaces the density margin and its two vetoes with the
    /// expected-value rule below; the default, v1 and a cold start all take v1_swap_wins() unchanged.
    bool swap_wins(std::size_t in, float in_bytes, std::size_t out, float out_bytes, float out_layer_best,
                   int swap_slots = 1) const;

    /// Today's rule, unchanged.  The default and the cold-start fallback: value per byte against the
    /// resident's, the copy veto and the payback veto.
    bool v1_swap_wins(std::size_t in, float in_bytes, std::size_t out, float out_bytes,
                      float out_layer_best) const;

    /// The v1 eviction margin.  Default kPolicyMargin.
    void set_margin(float margin);
    float margin_setting() const;

    // ---- execution order (Least-Stale) -------------------------------------------------------------

    /// A new written token: everything marked before this belongs to a pass that has finished.
    void begin_pass();
    /// The pass now running routed this expert; it is the likeliest next reuse and is never a victim.
    void mark_pass(std::size_t i);
    bool is_protected(std::size_t i) const;

    // ---- staging -----------------------------------------------------------------------------------

    /// A byte budget for predictions.  0 leaves staging off, which is the default.
    void set_stage_budget(float bytes);
    float stage_budget() const;
    /// The smallest share of the stage budget that stays usable whatever the measured prediction confidence.
    /// Default kPolicyStageConfMin, which stage_conf() can never fall below anyway.
    void set_stage_min_share(float share);
    float stage_min_share() const;
    /// Bytes the budget may still spend: the budget scaled by how well predictions have gone.
    float stage_room() const;

    /// Would this expert earn a probation slot?  The budget is the sum of staged bytes, so it binds.
    bool stage_candidate(std::size_t i, float bytes) const;

    bool staged(std::size_t i) const;
    float staged_bytes() const;

    /// The expert went in on a prediction: it holds its slot on probation, and its bytes count against the
    /// budget until it is confirmed or dropped.
    void note_staged(std::size_t i, float bytes);

    /// The prediction came true: the expert is ordinary evidence now.
    void note_stage_used(std::size_t i);

    /// The prediction was wrong: drop the probation slot cheaply and trust predictions a little less.
    void note_stage_dropped(std::size_t i);

    /// A staged expert that has gone this long without a use is a wrong prediction.
    void expire_staged();

    /// Share of staged experts that were used, 0..1.  Reporting.
    float stage_precision() const;
    float stage_conf() const;
    float stage_hits() const;
    float stage_misses() const;

    /// The guessed-row channel: experts a drafter named, and how many of those the next pass actually routed.
    std::int64_t guess_notes() const;
    std::int64_t guess_hits() const;
    /// Confirmed guesses as a share of the experts guessed, 0..1.  Reporting only.
    float guess_recall() const;

    // ---- admission (bodies in admit.cpp) -----------------------------------------------------------

    /// Turn the v2 admission rule on.  Off by default, so v1 and the default v2 cache keep today's rule.
    void set_admission(bool v2);
    bool admission_v2() const;

    /// A fixed v2 admission margin, 0 for the hit-rate-driven one.  Clamped to [1, 4]: a tie never evicts.
    void set_admit_margin(float margin);
    float admit_margin_setting() const;

    /// The samples the value rule needs.  Until they exist it falls back to v1 exactly.
    bool admit_ready() const;

    /// What a prediction is worth after its own measured accuracy: the prediction share, times the staged
    /// precision and the prediction gain.
    float prediction_credit(std::size_t i) const;

    /// Expected uses of one expert inside one residency horizon.
    float expected_uses(std::size_t i) const;

    /// Expected host milliseconds an expert that comes in saves over one horizon.
    float saved_ms(std::size_t i) const;

    /// Expected host milliseconds a resident is worth keeping over one horizon.
    float keep_ms(std::size_t i, float out_layer_best) const;

    /// Net expected value per byte of letting an expert in.
    float admit_value_per_byte(std::size_t i, float bytes) const;

    /// The admission margin at the request's measured hit rate.
    float admit_margin() const;

    /// The v2 decision: the incoming expert's net value per byte must be positive and beat the resident's keep
    /// value per byte by the measured margin.
    bool admit_v2_wins(std::size_t in, float in_bytes, std::size_t out, float out_bytes,
                       float out_layer_best) const;

    // ---- the heat gate (bodies in admit.cpp) -------------------------------------------------------

    /// HYPER_EXPERT_HEAT_GATE: a host miss that has been touched once is not admitted on the resident's tier
    /// grace. It must beat the resident's own value per byte; a second touch takes the ordinary rule. Off by
    /// default, so the default cache is the cache it always was; the environment is read once.
    void set_heat_gate(bool on);
    bool heat_gate() const;

    /// A newcomer seen once: value per byte against the resident's own, with no eviction grace. One ranking,
    /// read twice, never a second score.
    bool first_touch_wins(std::size_t in, float in_bytes, std::size_t out, float out_bytes,
                          float out_layer_best) const;

    // ---- the half-life -----------------------------------------------------------------------------

    /// The half-life the session's own reuse rhythm asks for.
    float target_half_life() const;

    /// One continuous step toward the target: never a doubling, never more than a half-step of the way.
    void adapt_half_life();

    /// A prompt of a batch or more: the old rhythm says nothing about the new task.
    void note_workload_shift();

    // ---- eviction bookkeeping ----------------------------------------------------------------------

    /// The expert left VRAM.  A return before its own rhythm has passed counts as thrash.
    void note_evicted(std::size_t i);

    /// The expert came back into VRAM.
    void note_admitted(std::size_t i);

    /// The thrash count fades by half per request, so a burst does not set the margin for the session.
    void end_request();

    float thrash() const;

    /// The damper on every admission: 1.00 quiet .. 1.50 on a burst of returns.
    float damper() const;

    // ---- second-generation counters (HYPER_EXPERT_CACHE=v2) -----------------------------------------
    //
    // Reporting only: no decision reads these.

    /// One routed expert was resident in VRAM.
    void note_hit();
    /// One routed expert was not resident: it is served from host memory.
    void note_miss();
    /// Expert copies that actually reached the copy site.
    void note_copy_in(std::int64_t swaps, double bytes);
    /// Expert-token serves on the CPU, and the measured CPU time they took.
    void note_host_serve(std::int64_t n, float ms);
    /// The measured host-to-device rate, ms per byte, from the engine's own timed copy.
    void set_copy_rate(float ms_per_byte);

    std::int64_t hits() const;
    std::int64_t misses() const;
    /// Hits as a share of the lookups in the current request, 0..100.
    float hit_percent() const;
    std::int64_t swaps_in() const;
    std::int64_t evictions_out() const;
    std::int64_t stage_admissions() const;
    double copied_bytes() const;
    std::int64_t host_serves() const;
    float host_ms() const;
    float host_ms_per_serve() const;
    float copy_rate() const;
    /// Total measured copy time this request, from the bytes moved and the engine's measured rate.
    float copy_ms_total() const;

    /// Start a fresh request's counters.  The lifetime staged precision is deliberately not touched.
    void reset_request_counters();

private:
    std::size_t layers() const;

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
    // slot when that slot's count is 1, else the weakest loses one.
    static void bump_slot(LayerSlot* s, std::uint16_t other);

    // The id at window place k of `row` (k = 0 is seven tokens back): the call's own tokens when the row is on
    // them, else the accepted-id ring.  0 stands in for an id the session never saw, which matches nothing.
    std::uint32_t ctx_id_at(int row, int k) const;
    void context_window(int row, std::uint32_t* out) const;

    std::size_t layer_index(std::size_t i) const;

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
    // v3: residency, the proportional layer budget and the per-sequence working sets.  All inert (sized, zero,
    // unread) while policy_v3_ is false, so the old path pays one branch and changes no arithmetic.
    std::vector<std::uint8_t> resident_;   ///< 1 when the engine holds this expert in a slot
    std::vector<std::uint32_t> residents_; ///< per layer, the count of resident_ set in it
    std::vector<std::uint32_t> quota_;     ///< per layer, its share of slot_budget_, by largest remainder
    std::vector<std::int32_t> seq_owner_;  ///< the sequence that last routed this expert, -1 for none
    std::vector<std::int64_t> seq_at_;     ///< the clock of that routing
    std::size_t budget_ = 0;               ///< the slots split across layers; 0 = unset
    std::size_t active_ = 0;               ///< sequences with a fresh set, rebuilt by refresh()
    bool policy_v3_ = kEnvPolicyV3Default;
    // v2 statistical predictors: off, and empty, until enable_predictors().
    bool pred_layer_ = false;
    bool pred_context_ = false;
    bool pred_partner_ = false;
    bool pred_gain_on_ = false;
    bool admit_v2_ = false;   ///< HYPER_EXPERT_ADMIT=v2: the expected-value admission, off by default
    int heat_gate_ = -1;      ///< HYPER_EXPERT_HEAT_GATE: -1 read the environment once, 0 off, 1 on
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
