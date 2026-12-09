// experts/policy/evict.hpp - the adaptive expert-cache policy: eviction and victim choice.
//
// This header is the eviction translation unit's include point.  The class declaration is whole in
// value.hpp (C++ declares one class in one place); the eviction bodies are in evict.cpp: the swap rule,
// the victim's state multiplier, the Least-Stale pass guard, staging bookkeeping and the thrash damper.
#pragma once

#include "experts/policy/value.hpp"
