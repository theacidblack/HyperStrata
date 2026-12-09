// experts/policy/admit.hpp - the adaptive expert-cache policy: admission decisions.
//
// This header is the admission translation unit's include point.  The class declaration is whole in
// value.hpp (C++ declares one class in one place); the admission bodies are in admit.cpp and answer the
// v2 expected-value question: is an expert worth keeping or fetching, given its measured use and the
// measured cost of a copy.
#pragma once

#include "experts/policy/value.hpp"
