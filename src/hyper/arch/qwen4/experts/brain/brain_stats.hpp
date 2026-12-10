// src/hyper/arch/qwen4/experts/brain/brain_stats.hpp - the brain's per-request counters, as pure data.
//
// HYPER_QWEN4_BRAIN_STATS=1 makes the conductor keep the counts below for one request and print them on one
// line at the request's end (Conductor::activation_request_end, the boundary the engine already calls once,
// runtime/engine/decode.cpp:193).  Off (the default) every site that fills one of these is one bool test on
// `stats_on_`, the struct is never written, and the conductor's order, values and return are unchanged: this
// arm measures, it never plans.
//
// Why it exists: HYPER_BRAIN has never had an isolated same-binary A/B, and the line the engine already
// prints for it (HYPER_POLICY_STATS's "brain card ... preloads N") counts what the conductor ASKED for, not
// what landed.  This arm makes the asked side and the outcome side visible in one line a request: the routed
// uses and how many were in VRAM when their layer routed (the engine's own hit rate, read from the engine's
// own resident map), the preloads and evicts asked, the decay swaps, and the adapt passes that ran.
//
// Ask and outcome: the conductor emits the preloads/evicts above (asked); the net-load executor carries
// them out inside brain_netload() (runtime/engine/experts/pool.cpp:405, runtime/net_load/executor.hpp) and
// returns its ExecResult - completed (granted), deferred, refused, stale, bytes moved.  That result is now
// handed back to note_netload() below, so the line counts what LANDED and what the copy path said no to
// beside what was asked.  add_netload() is the one writer of both, and only under the same arm as every
// other fill.
//
// Every number is a count over the conductor's own arrays: no clock, no card, no allocation, and no
// environment read on the hot path (the arm is read once, in the conductor's constructor).
#ifndef HYPER_QWEN4_EXPERTS_BRAIN_BRAIN_STATS_HPP
#define HYPER_QWEN4_EXPERTS_BRAIN_BRAIN_STATS_HPP

#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace hyper::expert_brain {

/// One request's counts.  Default-constructed is "nothing measured", so a reset is an assignment.
struct RequestStats {
    long long ticks = 0;         // decision points: one a routed layer of this request
    long long routed = 0;        // routed expert uses observed at those points
    long long hits = 0;          // ... that already had a VRAM slot on the engine's map
    long long preloads = 0;      // Preload actions emitted (asked); granted below is what landed
    long long evicts = 0;        // Evict actions emitted after the room rule
    long long granted = 0;       // ExecResult.completed: moves the net-load executor applied this request
    long long refused = 0;       // ExecResult.refused: moves the copy path said no to (left queued)
    long long decay_acts = 0;    // decay_round()'s actions, two (a preload and the evict it funds) a swap
    long long adapt_passes = 0;  // brain_.adapt() passes that ran

    /// The net-load executor's outcome for one tick: what it applied (granted) and what the copy path
    /// refused.  Called from brain_netload() with the ExecResult the executor already returns; the guard
    /// lives in Conductor::note_netload(), so this is pure arithmetic with no card, clock or allocation.
    void add_netload(long long granted_n, long long refused_n) {
        granted += granted_n;
        refused += refused_n;
    }

    /// One decision point's routing.  `resident` is the engine's map (layer * n_expert + expert, 1 = VRAM),
    /// the same array brain_fill_resident() rewrites before the conductor steps, so the hit is the engine's.
    void add_routing(int layer, int n_expert, const unsigned char* resident, const int* ids, int n) {
        if (!ids || layer < 0 || n_expert <= 0 || n <= 0) return;
        const std::size_t base = (std::size_t) layer * (std::size_t) n_expert;
        for (int k = 0; k < n; ++k) {
            const int e = ids[k];
            if (e < 0 || e >= n_expert) continue;
            ++routed;
            if (resident && resident[base + (std::size_t) e]) ++hits;
        }
    }

    void reset() { *this = RequestStats{}; }
};

/// The arm's rule: only 1/on/yes arms it, so unset, empty, 0, off and no all keep today's path.
inline bool parse_stats_armed(const char* v) {
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "yes") == 0;
}

/// Read once per process, the same idiom as the other arms: a run cannot change it between two layers.
inline bool stats_on() {
    static const bool on = parse_stats_armed(std::getenv("HYPER_QWEN4_BRAIN_STATS"));
    return on;
}

}  // namespace hyper::expert_brain

#endif  // HYPER_QWEN4_EXPERTS_BRAIN_BRAIN_STATS_HPP
