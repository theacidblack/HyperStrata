// include/hyper/core/logit_guard.hpp - when a logits row cannot be sampled from.
//
// A model's logits are finite in normal operation.  A NaN or a positive infinity means a weight, a cache or a
// kernel has overflowed; a normaliser built from it is NaN, and libstdc++'s discrete_distribution then returns
// one fixed slot for every draw, which reads as a stuck token.  The live engine stops the answer on this and
// drops the state, as the server's #879 path does.  A negative infinity is not poison: a logit bias uses it to
// ban a token, and softmax handles it when at least one finite value remains.
#pragma once

#include <cmath>
#include <limits>

namespace hyper::core {

/// True for a value a distribution cannot be built from: a NaN, or a positive infinity.
inline bool logit_unusable(float v) { return std::isnan(v) || (std::isinf(v) && v > 0.0f); }

/// True when a selection list (the top-k logits, descending) cannot be normalised: no entry, a top that is not a
/// finite number, or any NaN or +inf anywhere in it.  A -inf below the top is a banned token and stays allowed.
inline bool list_unusable(const float* logits, int n) {
    if (n < 1 || logits == nullptr) return true;
    if (!(logits[0] > -std::numeric_limits<float>::infinity())) return true;   // -inf or NaN at the head
    for (int i = 0; i < n; ++i) if (logit_unusable(logits[i])) return true;
    return false;
}

/// The lowest-index finite maximum of a row, or 0 when no value in it is finite.
inline int finite_argmax(const float* logits, int n) {
    float best = -std::numeric_limits<float>::infinity();
    int at = 0;
    for (int i = 0; i < n; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && v > best) { best = v; at = i; }
    }
    return at;
}

}  // namespace hyper::core
