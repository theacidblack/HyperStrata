// src/hyper/arch/qwen35/runtime/engine_constants.hpp - the expert-rating and follow() constants
// shared by engine.cpp and engine_follow.cpp (QW-22 extraction).
#pragma once

namespace hyper {
namespace {
// Engine::expert_rating() (EXPERT-RATING.md): R = hot + kRatingUsed * used + kRatingPartner * partner.  hot leads
// (weight 1, implicit), used corrects (0.40), and a partner of a hot expert adds up to 0.25.  An outside expert wins a
// slot when its R beats the resident's by kRatingMargin; a resident in the top kRatingGuardTop of used for its layer
// must be beaten by kRatingGuard more, so one burst does not evict a workhorse.
constexpr double kRatingUsed = 0.40;
constexpr double kRatingPartner = 0.25;
constexpr double kRatingMargin = 1.25;
constexpr double kRatingGuard = 1.15;
constexpr double kRatingGuardTop = 0.10;   // the resident's used share must be under this to be unprotected
// Engine::follow()'s fade-driven re-rank: how often it looks (written tokens) and at most how many pairs it moves a
// call.  A half-life is 128 to 2048 tokens (kHalfMin/kHalfMax), so the old once-a-half-life cadence left a newly hot
// expert outside the card for tens of seconds.  64 tokens is a few seconds of an answer at 30 t/s.
constexpr int kReRankEvery = 64;
constexpr int kReRankMax = 8;
// The live Heat Map's feed: one file a kLiveEvery written tokens (a few seconds), never on the critical path of a
// token - follow() writes it after the cache work, and it never throws.
constexpr int kLiveEvery = 256;
// The profile's hot term is a uint16 scaled by kHotScale; hot above 65535/16 saturates.
constexpr double kHotScale = 16.0;
// The profile's two wall-clock half-lives, in seconds: hot resumes the last task, used ages out slowly.
constexpr double kHotHalfLife = 30.0 * 60.0;
constexpr double kUsedHalfLife = 7.0 * 24.0 * 3600.0;

}  // namespace
}  // namespace hyper
