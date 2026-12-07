// src/hyper/arch/inkling2/runtime/env_policy.hpp - switches that are on unless the user says off.
//
// A default-on arm is the fast path; the environment holds only the control arm so a same-binary
// A/B can turn it off.  The value decides: 0, off, false and no are off, everything else is on.
// Presence alone is never enough (STRATA_WINDOW_HALVES taught that).
#pragma once

#include <cstring>

namespace strata::poly {

/// On unless the value is an explicit false word.  Unset, empty, 1, on and true are on.
inline bool flag_on_by_default(const char* value) {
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
