// include/strata/core/expert_policy.hpp - the adaptive expert-cache policy.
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

namespace strata::core {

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

/// The half-life's range and the most one request may move it, as a share of its current value.
inline constexpr float kPolicyHalfMin = 128.f;
inline constexpr float kPolicyHalfMax = 4096.f;
inline constexpr float kPolicyHalfStep = 0.25f;
/// The half-life is this many typical reuse gaps.
inline constexpr float kPolicyGapPerHalf = 4.f;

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
inline bool policy_swap_wins(float in_density, float out_density, float out_multiplier, float damper) {
    if (!(in_density > 0.f) || !(out_density > 0.f)) return in_density > 0.f && !(out_density > 0.f);
    return in_density >= kPolicyMargin * out_multiplier * damper * out_density;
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
        thrash_ = 0.f;
        pass_gen_ = 0u;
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
        for (float& v : fast_) v *= ff;
        for (float& v : count_) v *= fm;
        for (float& v : slow_) v *= fs;
        clock_ += written;
    }

    void set_half_life(float tokens) {
        half_ = std::clamp(tokens, kPolicyHalfMin, kPolicyHalfMax);
    }
    float half_life() const { return half_; }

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
        const float v = kPolicyFastWeight * hf + kPolicyMidWeight * hm + kPolicySlowWeight * hs +
                        kPolicyUsedWeight * lifetime_[i] + kPolicyPredictWeight * predict_[i];
        return std::clamp(v, 0.f, 1.f);
    }

    /// The measured miss penalty, in ms.  One number for the table: within a family every expert is one size,
    /// so a cost cannot rank two of them.  It decides the placement veto in swap_wins().
    float miss_penalty() const { return penalty_; }
    float cpu_ms() const { return cpu_ms_; }
    float copy_ms() const { return copy_ms_; }
    bool cost_known() const { return cost_samples_ > 0.5f; }

    /// One measurement, in milliseconds per expert.  Non-positive values are ignored.
    void note_cost(float cpu_ms, float copy_ms) {
        if (!(cpu_ms > 0.f) || !(copy_ms > 0.f)) return;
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
    /// the CPU serves more cheaply than a copy is not moved.
    bool swap_wins(std::size_t in, float in_bytes, std::size_t out, float out_bytes, float out_layer_best) const {
        if (in >= size() || out >= size()) return false;
        if (is_protected(out)) return false;
        if (imminent(out)) return false;
        if (!worth_swap(in)) return false;
        if (serve_on_cpu(in) && !staged(out)) return false;
        return policy_swap_wins(residency_score(in, in_bytes), residency_score(out, out_bytes),
                                evict_multiplier(out, out_layer_best), damper());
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
    /// Bytes the budget may still spend: the budget scaled by how well predictions have gone.
    float stage_room() const { return stage_budget_ > 0.f ? std::max(0.f, stage_budget_ * stage_conf() - staged_total_) : 0.f; }

    /// Would this expert earn a probation slot?  The budget is the sum of staged bytes, so it binds.
    bool stage_candidate(std::size_t i, float bytes) const {
        if (!(stage_budget_ > 0.f) || bytes <= 0.f || i >= size()) return false;
        if (staged(i)) return false;
        return predict_[i] >= kPolicyStageAt && bytes <= stage_room();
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
        return std::clamp(kPolicyGapPerHalf * gaps_[mid], kPolicyHalfMin, kPolicyHalfMax);
    }

    /// One continuous step toward the target: never a doubling, never more than a quarter of the way.
    void adapt_half_life() {
        const float target = target_half_life();
        const float most = half_ * kPolicyHalfStep;
        const float step = std::clamp(target - half_, -most, most);
        half_ = std::clamp(half_ + step, kPolicyHalfMin, kPolicyHalfMax);
    }

    /// A prompt of a batch or more: the old rhythm says nothing about the new task.
    void note_workload_shift() {
        for (float& g : gap_) g *= 0.5f;
    }

    /// The expert left VRAM.  A return before its own rhythm has passed counts as thrash.
    void note_evicted(std::size_t i) {
        if (i < size()) evicted_[i] = clock_;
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

private:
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
    float thrash_ = 0.f;
    float penalty_ = kPolicyCostNeutral;
    float cpu_ms_ = 0.f;
    float copy_ms_ = 0.f;
    float cost_samples_ = 0.f;
    float stage_budget_ = 0.f;
    float staged_total_ = 0.f;
    float stage_conf_ = 0.5f;
    float stage_hits_ = 0.f;
    float stage_misses_ = 0.f;
};

}  // namespace strata::core
