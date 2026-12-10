// experts/policy/value.cpp - the adaptive expert-cache policy: value, decay, score and cost math.
//
// DECAY IS IN PLACE.  advance() multiplies the three tables by one factor each, computed once per call, so a
// per-token sweep is three multiplies per expert and one exp2 per track.
//
// value() is the sum of five shares, each taken inside the expert's own layer, plus the clamped result.
// refresh() rebuilds the per-layer totals the shares divide by, every call, never held across a clock move.
//
// The half-life follows the session: H -> 4 * median(reuse gap), one bounded step at a time.
#include "experts/policy/value.hpp"

#include <cstdlib>

namespace hyper::core {

void ExpertPolicy::resize(std::size_t experts, std::size_t per_layer) {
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
    // v3 state: one flag a byte, one count a layer, one quota a layer, one owner and stamp an expert.  Sized with
    // the table so no v3 method allocates later.
    resident_.assign(experts, 0);
    residents_.assign(layers, 0u);
    quota_.assign(layers, 0u);
    seq_owner_.assign(experts, -1);
    seq_at_.assign(experts, -1);
    budget_ = 0;
    active_ = 0;
    // The environment is read here, once, where every other arm of this policy is sized: HYPER_QWEN4_POLICY_V3=0
    // is the control arm and restores the old policy byte for byte.
    policy_v3_ = kEnvPolicyV3Default;
    if (const char* v = std::getenv("HYPER_QWEN4_POLICY_V3")) {
        if (v[0] == '0' && v[1] == '\0') policy_v3_ = false;
    }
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

std::size_t ExpertPolicy::size() const { return count_.size(); }
bool ExpertPolicy::empty() const { return count_.empty(); }
std::size_t ExpertPolicy::layer_size() const { return layer_; }

void ExpertPolicy::set_clock(std::int64_t written) {
    const std::int64_t next = written > 0 ? written : 0;
    if (next > clock_) advance(next - clock_);
}
std::int64_t ExpertPolicy::clock() const { return clock_; }

void ExpertPolicy::advance(std::int64_t written) {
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

void ExpertPolicy::set_half_life(float tokens) {
    half_ = std::clamp(tokens, half_min_, half_max_);
}
float ExpertPolicy::half_life() const { return half_; }

void ExpertPolicy::set_half_bounds(float lo, float hi) {
    const float a = std::clamp(lo > 0.f ? lo : kPolicyHalfMin, 16.f, 16384.f);
    const float b = std::clamp(hi > 0.f ? hi : kPolicyHalfMax, a, 65536.f);
    half_min_ = a;
    half_max_ = b;
    half_ = std::clamp(half_, half_min_, half_max_);
}
float ExpertPolicy::half_min() const { return half_min_; }
float ExpertPolicy::half_max() const { return half_max_; }

void ExpertPolicy::set_half_step(float share) {
    half_step_ = std::clamp(share > 0.f ? share : kPolicyHalfStep, 0.01f, 1.f);
}
float ExpertPolicy::half_step() const { return half_step_; }

void ExpertPolicy::set_adapt_every(std::int64_t tokens) {
    adapt_every_ = tokens > 0 ? tokens : kPolicyAdaptEvery;
}
std::int64_t ExpertPolicy::adapt_every() const { return adapt_every_; }

void ExpertPolicy::nudge_half_life(float factor) {
    if (!(factor > 0.f)) return;
    half_ = std::clamp(half_ * factor, half_min_, half_max_);
}

void ExpertPolicy::seed(std::size_t i, float hot) {
    if (i >= size()) return;
    const float v = hot > 0.f ? hot : 0.f;
    count_[i] = v;
    fast_[i] = v;
    slow_[i] = v;
    last_[i] = clock_;
    gap_[i] = 0.f;
}

void ExpertPolicy::observe(std::size_t i, int n) {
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

void ExpertPolicy::set_lifetime(std::size_t i, float share) {
    if (i < size()) lifetime_[i] = share > 0.f ? std::min(share, 1.f) : 0.f;
}

void ExpertPolicy::set_prediction(std::size_t i, float share) {
    if (i < size()) predict_[i] = share > 0.f ? std::min(share, 1.f) : 0.f;
}

float ExpertPolicy::frequency(std::size_t i) const { return i < size() ? count_[i] : 0.f; }
float ExpertPolicy::fast_frequency(std::size_t i) const { return i < size() ? fast_[i] : 0.f; }
float ExpertPolicy::slow_frequency(std::size_t i) const { return i < size() ? slow_[i] : 0.f; }

float ExpertPolicy::age(std::size_t i) const {
    if (i >= size() || last_[i] < 0) return -1.f;
    return (float) (clock_ - last_[i]);
}

float ExpertPolicy::reuse_gap(std::size_t i) const { return i < size() ? gap_[i] : 0.f; }

void ExpertPolicy::refresh() {
    std::fill(total_.begin(), total_.end(), 0.f);
    std::fill(fast_total_.begin(), fast_total_.end(), 0.f);
    std::fill(slow_total_.begin(), slow_total_.end(), 0.f);
    for (std::size_t i = 0; i < size(); ++i) {
        const std::size_t l = layer_index(i);
        total_[l] += count_[i];
        fast_total_[l] += fast_[i];
        slow_total_[l] += slow_[i];
    }
    if (!policy_v3_) return;
    // The slot budget, split by routing mass.  Each layer's share is budget * mass / total mass, floored, and the
    // slots the floors leave over go one each to the layers with the largest fractional part (ties to the lower
    // layer index, so the split is the same on every run).  A table with no mass yet splits uniformly, which is
    // the only sane cold-start reading of "proportional to what it receives".
    if (quota_.size() != total_.size()) quota_.assign(total_.size(), 0u);
    std::fill(quota_.begin(), quota_.end(), 0u);
    if (budget_ > 0 && !total_.empty()) {
        double sum = 0.0;
        for (float v : total_) sum += (double) v;
        const std::size_t n = total_.size();
        if (!(sum > 0.0)) {
            const std::size_t each = budget_ / n;
            for (std::size_t l = 0; l < n; ++l) quota_[l] = (std::uint32_t) each;
            for (std::size_t l = 0; l < n && budget_ % n > l; ++l) ++quota_[l];
        } else {
            std::size_t used = 0;
            for (std::size_t l = 0; l < n; ++l) {
                const double q = (double) budget_ * (double) total_[l] / sum;
                const std::size_t f = (std::size_t) q;
                quota_[l] = (std::uint32_t) f;
                used += f;
            }
            // The slots the floors leave go one each to the largest remaining fractional part.  A layer that has
            // already taken a leftover is still a candidate for the next one through its recorded award count,
            // so this terminates and never reads a routing total it has written.
            std::vector<std::uint32_t> given(n, 0u);
            std::size_t left = budget_ > used ? budget_ - used : 0;
            while (left > 0) {
                std::size_t best = n;
                double best_frac = -1.0;
                for (std::size_t l = 0; l < n; ++l) {
                    const double q = (double) budget_ * (double) total_[l] / sum;
                    const double frac = q - (double) (std::size_t) q - (double) given[l];
                    if (frac > best_frac) {
                        best_frac = frac;
                        best = l;
                    }
                }
                if (best >= n) break;
                ++quota_[best];
                ++given[best];
                --left;
            }
        }
    }
    // The active sequences: each distinct live owner.  O(experts), on the re-rank cadence, never per token.
    std::int32_t seen[16];
    std::size_t n_seen = 0;
    for (std::size_t i = 0; i < size(); ++i) {
        const std::int32_t s = seq_owner_[i];
        if (s < 0 || clock_ - seq_at_[i] > kPolicyV3SeqIdle) continue;
        bool known = false;
        for (std::size_t k = 0; k < n_seen; ++k) known = known || seen[k] == s;
        if (!known && n_seen < 16) seen[n_seen++] = s;
    }
    active_ = n_seen;
}

float ExpertPolicy::total() const {
    float t = 0.f;
    for (float v : total_) t += v;
    return t;
}

float ExpertPolicy::value(std::size_t i) const {
    if (i >= size()) return 0.f;
    const std::size_t l = layer_index(i);
    const float tf = fast_total_[l], tm = total_[l], ts = slow_total_[l];
    const float hf = tf > 0.f ? fast_[i] / tf : 0.f;
    const float hm = tm > 0.f ? count_[i] / tm : 0.f;
    const float hs = ts > 0.f ? slow_[i] / ts : 0.f;
    const float guess = std::max(predict_[i], predicted_[i]) * predict_gain();
    const float v = kPolicyFastWeight * hf + kPolicyMidWeight * hm + kPolicySlowWeight * hs +
                    kPolicyUsedWeight * lifetime_[i] + kPolicyPredictWeight * guess;
    if (!policy_v3_) return std::clamp(v, 0.f, 1.f);
    // V3 adds two bounded reasons on top, never instead of, the measured value: the last slot of a layer that is
    // one expert from whole, and an expert a live sequence routed in its own last pass.  Both are constants, so
    // the clamp is the only ceiling and an expert with enough measured value still outranks either bonus.
    float add = 0.f;
    if (!resident_.empty() && i < resident_.size() && resident_[i] == 0 && layer_ > 1) {
        const std::size_t have = l < residents_.size() ? residents_[l] : 0;
        // "One slot short": the layer is missing exactly its last expert and the layer is actually being routed.
        // A layer with no mass is not completed on a bonus; that would buy a slot no token asks for.
        if (have + 1 == layer_ && tm > 0.f) add += kPolicyV3CompletionBonus;
    }
    if (!seq_owner_.empty() && i < seq_owner_.size() && seq_owner_[i] >= 0 && active_ > 0 &&
        clock_ - seq_at_[i] <= kPolicyV3SeqIdle)
        add += kPolicyV3SeqBonus;
    return std::clamp(v + add, 0.f, 1.f);
}

void ExpertPolicy::set_policy_v3(bool on) { policy_v3_ = on; }
bool ExpertPolicy::policy_v3() const { return policy_v3_; }

void ExpertPolicy::set_slot_budget(std::size_t slots) {
    budget_ = slots;
    if (quota_.size() != total_.size()) quota_.assign(total_.size(), 0u);
    std::fill(quota_.begin(), quota_.end(), 0u);
}
std::size_t ExpertPolicy::slot_budget() const { return budget_; }

bool ExpertPolicy::quota_known() const { return policy_v3_ && budget_ > 0 && quota_.size() == total_.size(); }

std::size_t ExpertPolicy::layer_quota(std::size_t layer) const {
    return layer < quota_.size() ? (std::size_t) quota_[layer] : 0u;
}

float ExpertPolicy::layer_mass(std::size_t layer) const {
    return layer < total_.size() ? total_[layer] : 0.f;
}

void ExpertPolicy::set_resident(std::size_t i, bool on) {
    if (i >= resident_.size()) return;
    const std::uint8_t v = on ? 1u : 0u;
    if (resident_[i] == v) return;
    const std::size_t l = layer_index(i);
    resident_[i] = v;
    if (l >= residents_.size()) residents_.resize(l + 1, 0u);
    if (on) {
        ++residents_[l];
    } else if (residents_[l] > 0) {
        --residents_[l];
    }
}

std::size_t ExpertPolicy::layer_residents(std::size_t layer) const {
    return layer < residents_.size() ? (std::size_t) residents_[layer] : 0u;
}

std::size_t ExpertPolicy::layer_slots() const { return layer_; }

void ExpertPolicy::note_sequence_expert(int seq, std::size_t i) {
    if (seq < 0 || i >= seq_owner_.size()) return;
    seq_owner_[i] = (std::int32_t) seq;
    seq_at_[i] = clock_;
}

std::size_t ExpertPolicy::active_sequences() const { return policy_v3_ ? active_ : 0u; }

std::size_t ExpertPolicy::sequence_share(int seq) const {
    if (!policy_v3_ || budget_ == 0 || active_ == 0) return 0;
    (void) seq;   // the share is equal across the active sequences; the id only names whose it is
    return budget_ / (2u * active_);
}

float ExpertPolicy::miss_penalty() const { return penalty_; }
float ExpertPolicy::cpu_ms() const { return cpu_ms_; }
float ExpertPolicy::copy_ms() const { return copy_ms_; }
bool ExpertPolicy::cost_known() const { return cost_samples_ > 0.5f; }

void ExpertPolicy::note_cost(float cpu_ms, float copy_ms) {
    if (!(cpu_ms > 0.f) || !(copy_ms > 0.f)) return;
    if (!std::isfinite(cpu_ms) || !std::isfinite(copy_ms)) return;
    const float p = std::clamp(std::min(cpu_ms, copy_ms), kPolicyCostMin, kPolicyCostMax);
    penalty_ += kPolicyCostAlpha * (p - penalty_);
    cost_samples_ += 1.f;
    cpu_ms_ += kPolicyCostAlpha * (cpu_ms - cpu_ms_);
    copy_ms_ += kPolicyCostAlpha * (copy_ms - copy_ms_);
}

bool ExpertPolicy::fetch_armed() const {
    static const bool on = [] {
        // ON by default (2026-12-10 speed pass, Strata ADAPT_FETCH): a CPU-served expert may be
        // admitted to VRAM on the ordinary rules instead of refused by serve_on_cpu. The refusal
        // in admit.cpp/evict.cpp is the =0 control, byte for byte.
        const char* v = std::getenv("HYPER_QWEN4_EXPERT_FETCH");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

bool ExpertPolicy::serve_on_cpu(std::size_t i, int upload_queue) const {
    if (i >= size() || !cost_known()) return false;
    const float queued = copy_ms_ * (1.f + 0.25f * (float) std::max(0, upload_queue));
    return cpu_ms_ <= queued;
}

float ExpertPolicy::residency_score(std::size_t i, float bytes) const {
    return bytes > 0.f ? value(i) / bytes : 0.f;
}

float ExpertPolicy::density(std::size_t i, float bytes) const { return residency_score(i, bytes); }

float ExpertPolicy::warmth(std::size_t i, float layer_best) const {
    if (!(layer_best > 0.f)) return 0.f;
    const float r = value(i) / layer_best;
    return policy_smoothstep(kPolicyWarmAt, kPolicyHotAt, r);
}

float ExpertPolicy::target_half_life() const {
    if (size() == 0) return half_;
    gaps_.clear();
    for (std::size_t i = 0; i < size(); ++i)
        if (gap_[i] > 0.f) gaps_.push_back(gap_[i]);
    if (gaps_.empty()) return half_;
    const std::size_t mid = gaps_.size() / 2;
    std::nth_element(gaps_.begin(), gaps_.begin() + (std::ptrdiff_t) mid, gaps_.end());
    return std::clamp(kPolicyGapPerHalf * gaps_[mid], half_min_, half_max_);
}

void ExpertPolicy::adapt_half_life() {
    const float target = target_half_life();
    const float most = half_ * half_step_;
    const float step = std::clamp(target - half_, -most, most);
    half_ = std::clamp(half_ + step, half_min_, half_max_);
}

void ExpertPolicy::note_workload_shift() {
    for (float& g : gap_) g *= 0.5f;
    // The token-window memory is keyed on ids, so a new workload's ids must not propose the old one's experts.
    // The transition table is per model and ages by its own decay, so it stays.
    if (pred_context_) context_clear();
}

std::size_t ExpertPolicy::layers() const { return total_.empty() ? 1 : total_.size(); }

std::size_t ExpertPolicy::layer_index(std::size_t i) const {
    const std::size_t l = i / std::max<std::size_t>(layer_, 1);
    return l < total_.size() ? l : total_.size() - 1;
}

}  // namespace hyper::core
