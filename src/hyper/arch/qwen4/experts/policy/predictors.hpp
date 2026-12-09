// experts/policy/predictors.hpp - the adaptive expert-cache policy: the predictors.
//
// This header is the predictor translation unit's include point.  The class declaration is whole in
// value.hpp (C++ declares one class in one place); the predictor bodies are in predictors.cpp: the
// cross-layer transition table, the token-window memory and the guessed-row channel, all feeding one
// prediction channel so the strongest per expert wins.
#pragma once

#include "experts/policy/value.hpp"
