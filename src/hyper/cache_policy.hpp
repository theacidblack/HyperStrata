// src/hyper/cache_policy.hpp - the conversation cache's defaults.
//
// A checkpoint at the end of an answer is what lets the next turn resume from the answer it just
// received instead of reading it again.  At 835 t/s that costs 0.6 s for 500 answer tokens and
// 2.4 s for 2,000: every agent turn pays it when the checkpoint is off.  The default is on, and
// STRATA_CACHE_AFTER_ANSWER holds an explicit false value as the control arm.
#pragma once

#include <cstring>

namespace strata::poly {

/// On unless the value is an explicit false word.  Unset, empty, 1, on and true are on.
inline bool cache_after_answer_enabled(const char* value) {
    if (value == nullptr) return true;
    char low[8];
    std::size_t n = 0;
    for (; value[n] != '\0' && n + 1 < sizeof low; ++n) {
        const char c = value[n];
        low[n] = (c >= 'A' && c <= 'Z') ? (char) (c - 'A' + 'a') : c;
    }
    low[n] = '\0';
    if (low[0] == '\0') return true;
    return !(std::strcmp(low, "0") == 0 || std::strcmp(low, "off") == 0 || std::strcmp(low, "false") == 0 ||
             std::strcmp(low, "no") == 0);
}

}  // namespace strata::poly
