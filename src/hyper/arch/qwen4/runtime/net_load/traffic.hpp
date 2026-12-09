// runtime/net_load/traffic.hpp - the byte budget of one step, and what is riding it.
//
// VRAM is a rotating set of slots: traffic moves in every step and out again, and
// the controller must keep the lane busy without letting a copy arrive after the
// launch that needs it.  This file is that ledger.  It books copies against one
// direction's budget for the current step, counts what is still in flight, retires
// a copy when the caller says it landed, and reports a stall when it landed after
// its deadline.
//
// A step is one direction only: H2D fills VRAM, D2H drains it.  begin_step() opens
// the step and clears its committed bytes; end_step() closes it.  Both directions
// never share a step on this rig.
//
// It is arithmetic over fixed arrays: no CUDA, no Engine, no I/O, no model, no
// threads and no clock.  The caller passes every timestamp.  Nothing allocates
// after construction except the report string in explain().
//
// Units: bytes, milliseconds and bytes a second throughout.  A zero bandwidth is
// "unknown", so its per-step budget is zero and a copy is refused rather than
// divided by zero.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_TRAFFIC_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_TRAFFIC_HPP_

#include <string>

#include "runtime/net_load/schedule.hpp"

namespace hyper::net_load {

/// "H2D" | "D2H" | "NVMe" | "unknown"; the traffic lane names.
const char* dir_name(Direction dir);

/// The lane speed and the step it must fit in.  bytes_per_step() is the whole
/// budget for one direction in one step; the caller keeps step_ms current from
/// the measured layer time, because a slower layer buys more bytes a step and a
/// faster one buys fewer.
struct Budget {
    double h2d_bps = 0.0;
    double d2h_bps = 0.0;
    double step_ms = 20.0;

    /// bps * step_ms / 1000, in bytes.  Zero for an unknown lane, a zero step or
    /// NVMe, which is not a VRAM lane here.
    double bytes_per_step(Direction dir) const;

    /// Replace the step length.  A non-positive value is refused by name and the
    /// previous value is kept, because a zero step would make every budget zero.
    bool set_step_ms(double ms);
};

/// One step's ledger.  Deterministic; the same calls in the same order give the
/// same numbers on any machine.
class Traffic {
public:
    /// Copies that may be in flight at once.  Past this a new copy is refused
    /// rather than grow a queue inside a step.
    static constexpr int kMaxInflight = 512;
    /// Retire outcomes in the throttle window.  64 steps is long enough to see a
    /// stall rate settle and short enough to react inside a few tokens.
    static constexpr int kWindow = 64;
    /// EWMA weight of the newest achieved-rate sample.
    static constexpr double kAlpha = 0.25;

    Traffic() = default;
    explicit Traffic(const Budget& budget);

    void set_budget(const Budget& b);
    const Budget& budget() const { return budget_; }

    /// Update the step length from the measured layer time.  False and a named
    /// refusal when ms is not positive.
    bool set_step_ms(double ms);

    /// Open a step for one direction at now_ms.  Clears the step's committed
    /// bytes, the closed flag and the refusal text.  The direction owns the step
    /// until end_step(); issuing the other way is refused by name.
    void begin_step(Direction dir, double now_ms);
    void end_step();
    bool step_open() const { return step_open_; }
    Direction step_dir() const { return step_dir_; }

    /// True when this copy may be booked now: a step is open, it runs the same
    /// direction, the direction's budget still covers the bytes, and the copy
    /// finishes inside the step window starting at now_ms.  Never books anything.
    bool can_issue(unsigned long long bytes, Direction dir, double now_ms) const;

    /// Book a copy that must land by arrive_by_ms.  The copy is modelled as
    /// starting at the step's begin time.  Refuses by name (stderr and
    /// last_refusal()) and books nothing when no step is open, the direction is
    /// wrong, the budget is exhausted, the copy cannot land by its deadline, the
    /// inflight table is full, or the tag is already in flight.
    void issue(unsigned long long bytes, Direction dir, double arrive_by_ms, int tag);

    /// Finish the copy with this tag at now_ms.  Updates the achieved-rate EWMA
    /// (bytes over the time it was in flight) and counts a stall when now_ms is
    /// past the copy's arrive_by_ms.  A tag not in flight is refused by name.
    void retire(int tag, double now_ms);

    /// Bytes still riding the lane in one direction.
    double inflight(Direction dir) const;
    /// Achieved rate in bytes a second, EWMA over retires.  Zero until the first
    /// copy of that direction retires.
    double rate(Direction dir) const;
    /// Retires that landed after their deadline since reset().
    int stalls() const { return stalls_; }

    /// Milliseconds of this step still uncommitted, as the smaller of the bytes
    /// left on the direction's budget at its rate and the time left in the step.
    /// Zero when no step is open or the budget is unknown.  Falls as bytes are
    /// committed.
    double slack_ms(double now_ms) const;

    /// 0..1 back-pressure from the stall rate over the last kWindow retires: 0
    /// when nothing or nothing late landed in the window, 1 when all of it was
    /// late.  The caller shrinks its prefetch depth by this.
    double throttle() const;

    /// Return every counter, entry, rate and window slot to zero and close the
    /// step.  The budget is configuration and is kept.
    void reset();

    /// The exact text of the last refusal, "" after a successful issue.  Fixed
    /// storage, so reading it never allocates.
    const char* last_refusal() const { return refusal_; }

    /// One line: the step, its budget and committed bytes, inflight, both rates,
    /// the stall count and the throttle.
    std::string explain() const;

private:
    struct Entry {
        int tag = 0;
        Direction dir = Direction::H2d;
        unsigned long long bytes = 0;
        double issue_ms = 0.0;
        double arrive_by_ms = 0.0;
    };

    double bps(Direction dir) const;
    void refuse(const char* fmt, ...);
    int find_tag(int tag) const;

    Budget budget_{};
    bool step_open_ = false;
    Direction step_dir_ = Direction::H2d;
    double step_start_ms_ = 0.0;
    unsigned long long committed_ = 0;

    Entry entries_[kMaxInflight]{};
    int n_ = 0;

    double rate_[2] = {0.0, 0.0};   // indexed by the H2d / D2h slot
    bool have_rate_[2] = {false, false};
    int stalls_ = 0;

    bool window_[kWindow]{};        // true = that retire was late
    int window_pos_ = 0;
    int window_n_ = 0;

    char refusal_[192] = "";
};

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_TRAFFIC_HPP_
