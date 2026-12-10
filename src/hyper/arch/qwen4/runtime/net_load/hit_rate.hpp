// runtime/net_load/hit_rate.hpp - the KPI the net-load system is judged by.
//
// A hit is an expert use served from VRAM; a miss is a use that had to come from host RAM or NVMe,
// or run on the CPU because the card did not hold it.  The owner's bar (2026-12-09): above 80
// percent is winning, 80-90 is the standard band, below 80 means the system is failing.  The
// planner reads this counter back after each window and, if the rate is low, spends the next
// window's budget on the experts it missed rather than on the ones it already holds.
//
// The counter is O(1) a use and allocates nothing: one hit or miss is two increments, and a window
// close is a store.  A window is kWindow tokens long, so the report names a window, not a run, and
// a bad window cannot hide behind a good one.  Host only: no CUDA, no Engine, no model.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_HIT_RATE_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_HIT_RATE_HPP_

namespace hyper::net_load {

class HitRate {
public:
    /// Tokens one window spans.  A decode step's routed set is about 328 uses (41 MoE layers x 8
    /// routed experts), so a window holds several steps: long enough to see a trend, short enough
    /// to report it while the answer is still being written.
    static constexpr long long kWindow = 128;

    /// One expert use.  Both are two increments; neither reads the clock or allocates.
    void note_hit() {
        ++hits_;
        ++uses_;
    }
    void note_miss() { ++uses_; }
    void note(bool hit) {
        if (hit)
            note_hit();
        else
            note_miss();
    }

    /// Advance the token clock.  Each full kWindow closes the window: the counts start again and
    /// the window number rises, so hit_percent() always describes the window in progress.
    void advance(long long tokens);

    unsigned long long hits() const { return hits_; }
    unsigned long long misses() const { return uses_ - hits_; }
    unsigned long long uses() const { return uses_; }
    /// Hits as a percentage of uses.  A window with no use reads 100.0: nothing was missed, and a
    /// step that routed no expert must not pull the rate down.
    double hit_percent() const;
    /// 1-based: the window the counters describe now.
    long long window() const { return window_; }
    /// Tokens seen inside the current window.
    long long window_tokens() const { return tokens_; }

    /// The one report line: "expert hit rate: 79.9% (window 1, 262 of 328 uses)".  Writes into the
    /// caller's buffer because the hot path may not allocate; returns the characters written, or 0
    /// when the buffer is too small.
    int report(char* out, int cap) const;

    void reset();

private:
    unsigned long long hits_ = 0;
    unsigned long long uses_ = 0;
    long long tokens_ = 0;
    long long window_ = 1;
};

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_HIT_RATE_HPP_
