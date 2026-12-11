// src/hyper/arch/inkling2/experts/session_heat.hpp - the session heat map's two primitives: a per (layer, expert)
// routed-pick count and the written-token counter at its last pick, and the one ranking they define.
//
// Owner plan docs/expert-flow-blueprint-2026-12-11.md §5: coldest = lowest session use count, tie-break oldest
// last-fire; nothing else ranks an expert.  The map is fresh every session (zeroed at load) and never seeded
// from the profile - the persisted map (prior_) only orders the initial fill.  The counting runs by default
// (HYPER_INKLING2_HEAT_EVICT=0 turns it off); follow()'s victim order and admission read this ranking,
// router_cache_ask takes
// its victim by it, and save_profile() folds the counts into the profile's hot term at unload (the live
// counter is never seeded back).  Off: both counting sites are one cached bool and every choice is today's.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace hyper {

/// HYPER_INKLING2_HEAT_EVICT: exact `1` arms the session heat map's coldest-first rule (default OFF,
/// conservative until this engine's own long-prompt A/B - Qwen4's default-ON heat was reverted for word
/// salad on a long prompt).  Unset, any other word, or `0` keeps today's classic rating; unsetting the
/// arm is the bisect control.  Read once for the process.
inline bool inkling2_heat_evict_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_INKLING2_HEAT_EVICT");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

/// Per (layer, expert), indexed layer * n_expert_ + expert like use_ and age_:
///   use_       routed picks this process.  Both legs count one - a GPU hit and a copy-in alike, the prompt path
///              and the decode path - at the engine's own two use_ choke points, so one pick is one increment.
///   last_fire_ the written-token counter (answer_written_) at the last pick; kNeverFired before the first one.
/// Fresh every session: reset() at load zeroes both, so the live session learns from zero.  Never seeded from the
/// profile.  At unload the counts fold into the profile's hot term (save_profile()); the live counter itself is
/// never seeded back from the persisted map, which only orders the initial fill.
class SessionHeat {
 public:
    static constexpr std::size_t kNone = (std::numeric_limits<std::size_t>::max)();
    static constexpr std::int64_t kNeverFired = (std::numeric_limits<std::int64_t>::min)();

    /// Size the map for `experts` (layer, expert) places, every count and stamp zeroed.  Called once, at load.
    void reset(std::size_t experts) {
        use_.assign(experts, 0u);
        last_fire_.assign(experts, kNeverFired);
    }

    bool empty() const { return use_.empty(); }
    std::size_t size() const { return use_.size(); }
    std::uint32_t use(std::size_t i) const { return i < use_.size() ? use_[i] : 0u; }
    std::int64_t last_fire(std::size_t i) const { return i < last_fire_.size() ? last_fire_[i] : kNeverFired; }

    /// One routed pick: the count rises once and the stamp becomes this pick's written-token counter.
    void note_pick(std::size_t i, std::int64_t written) {
        if (i >= use_.size()) return;
        ++use_[i];
        last_fire_[i] = written;
    }

    /// The one ranking: fewer picks is colder; on a tie the older last-fire is colder, and a never-fired expert
    /// is the oldest there is.  Two never-fired experts tie here, so the first a scan meets keeps the place.
    bool colder(std::size_t a, std::size_t b) const {
        const std::uint32_t ha = use(a), hb = use(b);
        if (ha != hb) return ha < hb;
        return last_fire(a) < last_fire(b);
    }

    /// The coldest of the `n` (layer, expert) places named by `slots`, or kNone when the map holds none of them.
    /// The caller does the excluding - a slot this call holds, a protected resident, one already on its way -
    /// before it names its candidates; this answers the one question those candidates leave.
    std::size_t coldest(const std::size_t* slots, std::size_t n) const {
        std::size_t best = kNone;
        for (std::size_t k = 0; k < n; ++k) {
            if (slots[k] >= use_.size()) continue;
            if (best == kNone || colder(slots[k], best)) best = slots[k];
        }
        return best;
    }

 private:
    std::vector<std::uint32_t> use_;
    std::vector<std::int64_t> last_fire_;
};

}  // namespace hyper
