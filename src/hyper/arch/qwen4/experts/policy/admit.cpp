// experts/policy/admit.cpp - the adaptive expert-cache policy: admission decisions.
//
// v2 ADMISSION (HYPER_EXPERT_ADMIT=v2) states the placement trade as expected value instead of a veto.  An
// expert is worth keeping or fetching when the host milliseconds it is expected to save - probability of use
// times measured ms per CPU serve times expected uses - exceed the measured copy cost of its bytes, and when
// that net value per byte beats the resident's by a margin that narrows as the request's measured hit rate
// rises.  It needs both measured samples; before they exist it is the rule below, exactly.  Off by default.
//
// Every number below is measured or is a count of tokens the engine already tracks.  `cpu_ms()` is the
// measured CPU time of one host-served expert (note_cost()'s sample, from stats_.cpu_ms / stats_.cpu_experts);
// `copy_rate()` is the engine's timed pinned copy in ms per byte; the use count comes from the expert's own
// decayed rhythm (gap_ and half_); the prediction share is the one channel the predictors fill, discounted
// by the staged precision and the prediction gain the policy measures.  No latency is assumed.
#include "experts/policy/admit.hpp"

#include <cstdlib>

namespace hyper::core {

void ExpertPolicy::set_admission(bool v2) { admit_v2_ = v2; }
bool ExpertPolicy::admission_v2() const { return admit_v2_; }

void ExpertPolicy::set_admit_margin(float margin) {
    admit_margin_ = margin > 0.f ? std::clamp(margin, 1.f, 4.f) : 0.f;
}
float ExpertPolicy::admit_margin_setting() const { return admit_margin_; }

bool ExpertPolicy::admit_ready() const { return cost_known() && copy_rate_ > 0.f && cpu_ms_ > 0.f; }

float ExpertPolicy::prediction_credit(std::size_t i) const {
    if (i >= size()) return 0.f;
    const float share = std::max(predict_[i], predicted_[i]);
    if (!(share > 0.f)) return 0.f;
    return share * stage_precision() * predict_gain();
}

float ExpertPolicy::expected_uses(std::size_t i) const {
    if (i >= size()) return 0.f;
    if (last_[i] >= 0 && gap_[i] > 0.f) return std::min(half_, half_ / std::max(gap_[i], 1.f));
    return last_[i] >= 0 ? 1.f : (prediction_credit(i) > 0.f ? 1.f : 0.f);
}

float ExpertPolicy::saved_ms(std::size_t i) const {
    if (i >= size() || !admit_ready()) return 0.f;
    const float p = last_[i] >= 0 ? 1.f : prediction_credit(i);
    return p * cpu_ms_ * expected_uses(i);
}

float ExpertPolicy::keep_ms(std::size_t i, float out_layer_best) const {
    if (i >= size() || !admit_ready()) return 0.f;
    const float p = last_[i] >= 0 ? 1.f : prediction_credit(i);
    if (!(p > 0.f)) return 0.f;
    float uses = expected_uses(i);
    const float due = next_use_gap(i);
    if (due >= 0.f && due <= gap_[i]) uses += 1.f;
    return p * cpu_ms_ * uses * evict_multiplier(i, out_layer_best) * damper();
}

float ExpertPolicy::admit_value_per_byte(std::size_t i, float bytes) const {
    if (i >= size() || !(bytes > 0.f)) return 0.f;
    return saved_ms(i) / bytes - copy_rate_;
}

float ExpertPolicy::admit_margin() const {
    if (admit_margin_ > 0.f) return admit_margin_;
    const std::int64_t n = hits_ + misses_;
    const float hit = n > 0 ? (float) hits_ / (float) n : 0.f;
    return kPolicyAdmitMarginMin + (kPolicyAdmitMarginMax - kPolicyAdmitMarginMin) * (1.f - hit);
}

bool ExpertPolicy::admit_v2_wins(std::size_t in, float in_bytes, std::size_t out, float out_bytes,
                                 float out_layer_best) const {
    const float in_v = admit_value_per_byte(in, in_bytes);
    if (!(in_v > 0.f)) return false;
    const float out_v = out_bytes > 0.f ? keep_ms(out, out_layer_best) / out_bytes : 0.f;
    if (!(out_v > 0.f)) return true;
    return in_v >= admit_margin() * out_v;
}

void ExpertPolicy::set_heat_gate(bool on) { heat_gate_ = on ? 1 : 0; }

bool ExpertPolicy::heat_gate() const {
    // One getenv, once per process, off unless set: a static local keeps the read off the per-swap path.
    // A caller that sets the member explicitly (a test, a lab control) overrides the environment.
    if (heat_gate_ >= 0) return heat_gate_ != 0;
    static const bool on = [] {
        const char* v = std::getenv("HYPER_EXPERT_HEAT_GATE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

bool ExpertPolicy::first_touch_wins(std::size_t in, float in_bytes, std::size_t out, float out_bytes,
                                    float out_layer_best) const {
    if (in >= size() || out >= size()) return false;
    // The v1 vetoes stay: a copy the host serves more cheaply buys nothing, and an expert with no measured
    // rhythm is refused exactly as v1 refuses it.
    if (!worth_swap(in)) return false;
    if (!fetch_armed() && serve_on_cpu(in) && !staged(out)) return false;   // ADAPT_FETCH: see evict.cpp
    // The victim's OWN value per byte, with the grace it may carry for evidence floored at 1: a cold or
    // staged resident's 0.70..0.85x discount is what a first touch must not get, and a hot resident's
    // guard stands as it always did. One touch is not evidence; the margin and the thrash damper still
    // hold. The one ranking, residency_score(), decides both this and the ordinary second-touch rule.
    return policy_swap_wins(residency_score(in, in_bytes), residency_score(out, out_bytes),
                            std::max(1.f, evict_multiplier(out, out_layer_best)), damper(), margin_);
}

}  // namespace hyper::core
