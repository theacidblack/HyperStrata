// src/hyper/arch/inkling2/cache/cache_policy.hpp - the conversation cache's defaults.
//
// A checkpoint at the end of an answer is what lets the next turn resume from the answer it just
// received instead of reading it again.  At 835 t/s that costs 0.6 s for 500 answer tokens and
// 2.4 s for 2,000: every agent turn pays it when the checkpoint is off.  The default is on, and
// STRATA_CACHE_AFTER_ANSWER holds an explicit false value as the control arm.
#pragma once

#include "runtime/env_policy.hpp"

namespace strata::poly {

/// On unless the value is an explicit false word.  One rule for every default-on arm.
inline bool cache_after_answer_enabled(const char* value) {
    return flag_on_by_default(value);
}

}  // namespace strata::poly
