// experts/expert_policy.hpp - the adaptive expert-cache policy, umbrella header.
//
// The policy is split by domain under experts/policy/:
//
//   experts/policy/value.hpp/.cpp        the value, decay and expected-value math
//   experts/policy/admit.hpp/.cpp        admission decisions
//   experts/policy/evict.hpp/.cpp        eviction and victim choice
//   experts/policy/predictors.hpp/.cpp   the predictors (layer, window, guessed row)
//
// The one class, ExpertPolicy, and its constants and free helpers are declared in value.hpp, because C++
// declares one class in one place.  This header includes all four, so every existing include of
// experts/expert_policy.hpp compiles unchanged.
#pragma once

#include "experts/policy/value.hpp"
#include "experts/policy/admit.hpp"
#include "experts/policy/evict.hpp"
#include "experts/policy/predictors.hpp"
