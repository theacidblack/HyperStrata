// experts/policy/evict.cpp - the adaptive expert-cache policy: eviction and victim choice.
//
// Residency is a gradient, not buckets.  Within a layer r_i = value_i / max_j value_j, and
//
//   warmth_i = smoothstep(WARM_AT, HOT_AT, r_i)        cold 0 ... hot 1
//   evict_i  = 0.85 + 0.45 * warmth_i                  a cold slot goes at 0.85x, a hot one needs 1.30x
//
// so a newcomer must beat a resident by 1.25 * evict_i * damper on value per byte.  A staged-but-unused
// resident is the first to go (0.70x): it holds a slot on a prediction, not on evidence.
//
// EXECUTION ORDER.  Layers run 0..N-1 every token, so an expert used by the token now being written is the
// likeliest next-token reuse.  begin_pass() marks a new token and mark_pass() each routed expert; such a
// resident is never a swap victim.  This is the Least-Stale rule.
//
// STAGING.  A predicted expert is let in early at a lower margin, on probation, inside a byte budget.  A use
// confirms the prediction and it becomes ordinary evidence; no use before its window drops it cheaply and
// lowers the stage confidence, which shrinks the budget.  Off unless a budget is set.
#include "experts/policy/evict.hpp"

namespace hyper::core {

Residency ExpertPolicy::tier(std::size_t i, float layer_best) const {
    if (staged(i)) return Residency::stage;
    if (!(layer_best > 0.f)) return Residency::cold;
    const float r = value(i) / layer_best;
    if (r >= kPolicyHotAt) return Residency::hot;
    if (r >= kPolicyWarmAt) return Residency::warm;
    return Residency::cold;
}

float ExpertPolicy::evict_multiplier(std::size_t i, float layer_best) const {
    const float base = kPolicyColdGrace + (kPolicyHotGuard - kPolicyColdGrace) * warmth(i, layer_best);
    return staged(i) ? std::min(base, kPolicyStageGrace) : base;
}

float ExpertPolicy::payback(std::size_t i) const {
    if (i >= size() || last_[i] < 0) return 0.f;
    const float g = gap_[i];
    if (!(g > 0.f)) return kPolicyPayback;
    return half_ / std::max(g, 1.f);
}

bool ExpertPolicy::worth_swap(std::size_t i) const {
    if (i >= size() || last_[i] < 0) return false;
    return payback(i) >= kPolicyPayback;
}

float ExpertPolicy::next_use_gap(std::size_t i) const {
    if (i >= size() || last_[i] < 0 || !(gap_[i] > 0.f)) return -1.f;
    return gap_[i] - (float) (clock_ - last_[i]);
}

bool ExpertPolicy::imminent(std::size_t i) const {
    const float g = next_use_gap(i);
    return g >= 0.f && g <= kPolicyImminentShare * gap_[i];
}

bool ExpertPolicy::swap_wins(std::size_t in, float in_bytes, std::size_t out, float out_bytes,
                             float out_layer_best, int swap_slots) const {
    if (swap_slots <= 0) return false;
    if (in >= size() || out >= size()) return false;
    if (is_protected(out)) return false;
    if (imminent(out)) return false;
    // THE HEAT GATE. A host miss is the only thing that asks for a slot, and its first touch carries no
    // measured rhythm: gap_ stays 0 until the expert has been used twice. Admitting it there lets four
    // sequences with slightly different expert sets trade the same slots every token and never hit. So a
    // first touch must beat the victim's own value per byte (no tier grace); a second touch takes the
    // ordinary rule below. One ranking, residency_score(), decides both.
    if (heat_gate() && !(gap_[in] > 0.f))
        return first_touch_wins(in, in_bytes, out, out_bytes, out_layer_best);
    if (admit_v2_ && admit_ready()) return admit_v2_wins(in, in_bytes, out, out_bytes, out_layer_best);
    return v1_swap_wins(in, in_bytes, out, out_bytes, out_layer_best);
}

bool ExpertPolicy::v1_swap_wins(std::size_t in, float in_bytes, std::size_t out, float out_bytes,
                                float out_layer_best) const {
    if (in >= size() || out >= size()) return false;
    if (!worth_swap(in)) return false;
    // ADAPT_FETCH (HYPER_QWEN4_EXPERT_FETCH=1): the CPU share feeds the VRAM tier - a cheap-to-serve
    // expert is admitted on the ordinary rules instead of refused for being cheap on the host.
    if (!fetch_armed() && serve_on_cpu(in) && !staged(out)) return false;
    return policy_swap_wins(residency_score(in, in_bytes), residency_score(out, out_bytes),
                            evict_multiplier(out, out_layer_best), damper(), margin_);
}

void ExpertPolicy::set_margin(float margin) {
    margin_ = margin >= 1.f ? std::min(margin, 8.f) : kPolicyMargin;
}
float ExpertPolicy::margin_setting() const { return margin_; }

void ExpertPolicy::begin_pass() { ++pass_gen_; }

void ExpertPolicy::mark_pass(std::size_t i) {
    if (i < size()) protect_[i] = pass_gen_;
}

bool ExpertPolicy::is_protected(std::size_t i) const {
    return pass_gen_ != 0u && i < size() && protect_[i] == pass_gen_;
}

void ExpertPolicy::set_stage_budget(float bytes) { stage_budget_ = bytes > 0.f ? bytes : 0.f; }
float ExpertPolicy::stage_budget() const { return stage_budget_; }

void ExpertPolicy::set_stage_min_share(float share) { stage_min_share_ = std::clamp(share, 0.f, 1.f); }
float ExpertPolicy::stage_min_share() const { return stage_min_share_; }

float ExpertPolicy::stage_room() const {
    return stage_budget_ > 0.f
               ? std::max(0.f, stage_budget_ * std::max(stage_conf(), stage_min_share_) - staged_total_)
               : 0.f;
}

bool ExpertPolicy::stage_candidate(std::size_t i, float bytes) const {
    if (!(stage_budget_ > 0.f) || bytes <= 0.f || i >= size()) return false;
    if (staged(i)) return false;
    const float p = std::max(predict_[i], predicted_[i]);
    return p >= kPolicyStageAt && bytes <= stage_room();
}

bool ExpertPolicy::staged(std::size_t i) const { return i < size() && staged_[i] >= 0; }
float ExpertPolicy::staged_bytes() const { return staged_total_; }

void ExpertPolicy::note_staged(std::size_t i, float bytes) {
    if (i >= size() || staged_[i] >= 0) return;
    staged_[i] = clock_;
    staged_bytes_[i] = bytes > 0.f ? bytes : 0.f;
    staged_total_ += staged_bytes_[i];
    ++stage_admissions_;
}

void ExpertPolicy::note_stage_used(std::size_t i) {
    if (i >= size() || staged_[i] < 0) return;
    staged_[i] = -1;
    staged_total_ = std::max(0.f, staged_total_ - staged_bytes_[i]);
    staged_bytes_[i] = 0.f;
    ++stage_hits_;
    stage_conf_ = std::min(kPolicyStageConfMax, stage_conf_ + 0.02f);
}

void ExpertPolicy::note_stage_dropped(std::size_t i) {
    if (i >= size() || staged_[i] < 0) return;
    staged_[i] = -1;
    staged_total_ = std::max(0.f, staged_total_ - staged_bytes_[i]);
    staged_bytes_[i] = 0.f;
    ++stage_misses_;
    stage_conf_ = std::max(kPolicyStageConfMin, stage_conf_ - 0.02f);
    if (pred_gain_on_)
        predict_gain_ = std::max(kPolicyPredictGainMin, predict_gain_ - kPolicyPredictGainStep);
}

void ExpertPolicy::expire_staged() {
    for (std::size_t i = 0; i < size(); ++i)
        if (staged_[i] >= 0 && (float) (clock_ - staged_[i]) > kPolicyStageWindow) note_stage_dropped(i);
}

float ExpertPolicy::stage_precision() const {
    const float n = stage_hits_ + stage_misses_;
    return n > 0.f ? stage_hits_ / n : 1.f;
}
float ExpertPolicy::stage_conf() const { return stage_conf_; }
float ExpertPolicy::stage_hits() const { return stage_hits_; }
float ExpertPolicy::stage_misses() const { return stage_misses_; }

std::int64_t ExpertPolicy::guess_notes() const { return guess_noted_; }
std::int64_t ExpertPolicy::guess_hits() const { return guess_hit_; }
float ExpertPolicy::guess_recall() const {
    return guess_noted_ > 0 ? (float) guess_hit_ / (float) guess_noted_ : 0.f;
}

void ExpertPolicy::note_evicted(std::size_t i) {
    if (i >= size()) return;
    if (staged_[i] >= 0) note_stage_dropped(i);
    evicted_[i] = clock_;
    ++evictions_out_;
}

void ExpertPolicy::note_admitted(std::size_t i) {
    if (i >= size() || evicted_[i] < 0) return;
    const float g = gap_[i] > 0.f ? gap_[i] : half_;
    if ((float) (clock_ - evicted_[i]) < g) thrash_ += 1.f;
    evicted_[i] = -1;
}

void ExpertPolicy::end_request() {
    thrash_ *= 0.5f;
    if (thrash_ < 0.5f) thrash_ = 0.f;
    expire_staged();
}

float ExpertPolicy::thrash() const { return thrash_; }

float ExpertPolicy::damper() const { return 1.f + std::min(kPolicyThrashMax, thrash_ * kPolicyThrashGain); }

// ---- second-generation counters (HYPER_EXPERT_CACHE=v2) ---------------------------------------------

void ExpertPolicy::note_hit() { ++hits_; }
void ExpertPolicy::note_miss() { ++misses_; }
void ExpertPolicy::note_copy_in(std::int64_t swaps, double bytes) {
    if (swaps > 0) swaps_in_ += swaps;
    if (bytes > 0.0) copied_bytes_ += bytes;
}
void ExpertPolicy::note_host_serve(std::int64_t n, float ms) {
    if (n > 0) host_serves_ += n;
    if (ms > 0.f) host_ms_ += ms;
}
void ExpertPolicy::set_copy_rate(float ms_per_byte) { copy_rate_ = ms_per_byte > 0.f ? ms_per_byte : 0.f; }

std::int64_t ExpertPolicy::hits() const { return hits_; }
std::int64_t ExpertPolicy::misses() const { return misses_; }
float ExpertPolicy::hit_percent() const {
    const std::int64_t n = hits_ + misses_;
    return n > 0 ? 100.f * (float) hits_ / (float) n : 0.f;
}
std::int64_t ExpertPolicy::swaps_in() const { return swaps_in_; }
std::int64_t ExpertPolicy::evictions_out() const { return evictions_out_; }
std::int64_t ExpertPolicy::stage_admissions() const { return stage_admissions_; }
double ExpertPolicy::copied_bytes() const { return copied_bytes_; }
std::int64_t ExpertPolicy::host_serves() const { return host_serves_; }
float ExpertPolicy::host_ms() const { return host_ms_; }
float ExpertPolicy::host_ms_per_serve() const {
    return host_serves_ > 0 ? host_ms_ / (float) host_serves_ : 0.f;
}
float ExpertPolicy::copy_rate() const { return copy_rate_; }
float ExpertPolicy::copy_ms_total() const { return (float) (copied_bytes_ * (double) copy_rate_); }

void ExpertPolicy::reset_request_counters() {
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

}  // namespace hyper::core
