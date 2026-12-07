// include/strata/core/diff_judge.hpp - compare two executions of the same fixed token stream.
//
// A looping answer is a symptom.  The cause is somewhere earlier: a state restored from the wrong place, a
// cache row read at the wrong position, a kernel that rounds one way in prefill and another in decode.  This
// header holds the pure comparisons a judge needs.  It knows no model and touches no device, so the rules can
// be tested on any machine that builds the tree.
//
// The judge feeds the same tokens to two runs (fresh against resumed, unchunked against chunked, MTP against
// no draft, q4_0 against a wider cache) and asks where the rows first differ.  The first difference is the
// defect's address; the first repeated token is only its shadow.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace strata::core {

/// Where two logits rows first disagree.  `at` is -1 when every value is inside the tolerance.
struct Divergence {
    long long at = -1;          ///< the first index outside the tolerance, or -1
    float worst = 0.0f;         ///< the largest absolute difference seen at or before `at`
    long long worst_at = -1;    ///< where that largest difference is
};

/// First index of `a` against `b` where |a-b| > atol + rtol*|b|.  A NaN on either side is a divergence at that
/// index.  `rtol` is measured against `b`, the reference run.  The scan stops at the first divergence but keeps
/// the worst difference found so far, which tells a rounding from a broken row.
inline Divergence first_divergence(const float* a, const float* b, long long n, float atol = 1e-4f,
                                   float rtol = 1e-3f) {
    Divergence d;
    if (a == nullptr || b == nullptr || n < 0) return d;
    for (long long i = 0; i < n; ++i) {
        const float x = a[i], y = b[i];
        // Two -inf values are the same banned token.  A NaN, or a positive infinity on either side, is poison
        // and diverges even against itself: no finite row equals it.
        const bool both_banned = std::isinf(x) && std::isinf(y) && x < 0.0f && y < 0.0f;
        const bool bad = std::isnan(x) || std::isnan(y) || std::isinf(x) || std::isinf(y);
        const float diff = both_banned ? 0.0f
                         : bad ? std::numeric_limits<float>::infinity()
                               : std::fabs(x - y);
        if (diff > d.worst) d.worst = diff, d.worst_at = i;
        if (d.at >= 0) continue;   // the address is already known; keep the worst
        if ((bad && !both_banned) || diff > atol + rtol * std::fabs(y)) d.at = i;
    }
    return d;
}

/// The k best ids of a row, best first, and a tie at equal logits goes to the lower id.  Every id from 0 to
/// k-1 is written when the row holds that many finite values; `-1` fills the rest.  This is the small,
/// deterministic head a judge prints, so two runs can be compared without a full vocabulary dump.
inline int top_head(const float* logits, int n, int k, int32_t* ids, float* vals) {
    if (logits == nullptr || n <= 0 || k <= 0) return 0;
    int kept = 0;
    // ids are visited in increasing order, so an equal logit never displaces an earlier one: strict `>` keeps
    // the tie with the lower id.
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) continue;
        if (kept == k && !(logits[i] > vals[k - 1])) continue;
        int at = kept < k ? kept++ : k - 1;
        while (at > 0 && logits[i] > vals[at - 1]) {
            ids[at] = ids[at - 1];
            vals[at] = vals[at - 1];
            --at;
        }
        ids[at] = i;
        vals[at] = logits[i];
    }
    for (int i = kept; i < k; ++i) ids[i] = -1, vals[i] = 0.0f;
    return std::min(kept, k);
}

/// An exact periodic tail: the last `repeats` copies of `period` tokens are the same tokens in the same order.
/// A loop that the engine causes is exact; text that merely rhymes is not.  `start` is where the tail begins.
struct RepeatTail {
    long long start = -1;   ///< first token of the repeated tail, or -1 when there is none
    int period = 0;         ///< tokens in one copy
    int repeats = 0;        ///< copies seen, at most the limit asked for
};

/// The shortest period in [min_period, max_period] whose last `min_repeats` copies are identical and end at n.
/// A period is preferred over its own multiples, so "abcabcabcabc" reads as period 3, not 6.
inline RepeatTail find_repeat_tail(const int32_t* ids, long long n, int min_period = 8, int max_period = 256,
                                   int min_repeats = 4) {
    if (ids == nullptr || n <= 0 || min_period < 1 || max_period < min_period || min_repeats < 2) return {};
    const long long widest = std::min<long long>(n, (long long) max_period * min_repeats);
    for (int p = min_period; p <= max_period; ++p) {
        const long long need = (long long) p * min_repeats;
        if (need > widest) break;
        bool same = true;
        for (long long i = n - need; i + p < n && same; ++i)
            if (ids[i] != ids[i + p]) same = false;
        if (same) return {n - need, p, min_repeats};
    }
    return {};
}

}  // namespace strata::core
