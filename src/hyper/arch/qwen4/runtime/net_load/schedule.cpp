// runtime/net_load/schedule.cpp - see schedule.hpp.
//
// One lane, one pass.  Every plan builds a permutation of the transfer indices and
// walks it in order, so what was placed is exactly what the order says and nothing
// depends on the sort's internals.  The comparator is a total order (class, deadline,
// insertion index), which is what makes two plans of the same input bit-identical;
// std::sort is used rather than std::stable_sort because it allocates nothing.
#include "runtime/net_load/schedule.hpp"

#include <algorithm>

namespace hyper::net_load {
namespace {

constexpr int kNoSlot = -1;

// A refused lookup returns this; it is const so a caller can never write through it.
const Transfer& missing_transfer() {
    static const Transfer none{};
    return none;
}

}  // namespace

Scheduler::Scheduler(double bytes_per_ms) : bytes_per_ms_(bytes_per_ms) {
    transfers_.reserve(static_cast<std::size_t>(kCapacity));
    order_.reserve(static_cast<std::size_t>(kCapacity));
}

int Scheduler::add(const Transfer& t) {
    if (static_cast<int>(transfers_.size()) >= kCapacity) return kNoSlot;
    Transfer copy = t;
    copy.start_ms = 0.0;
    copy.done_ms = 0.0;
    copy.issued = false;
    copy.dropped = false;
    transfers_.push_back(copy);
    return static_cast<int>(transfers_.size()) - 1;
}

int Scheduler::size() const {
    return static_cast<int>(transfers_.size());
}

const Transfer& Scheduler::at(int index) const {
    if (index < 0 || index >= size()) return missing_transfer();
    return transfers_[static_cast<std::size_t>(index)];
}

const SchedulerStats& Scheduler::stats() const {
    return stats_;
}

void Scheduler::reset() {
    transfers_.clear();
    order_.clear();
    stats_ = SchedulerStats{};
}

void Scheduler::set_safety_fraction(double f) {
    // A reserve outside [0, 1] is not a reserve.  Clamp rather than refuse: the
    // knob is a tuning value, and a clamp keeps determinism simple.
    if (f < 0.0) f = 0.0;
    if (f > 1.0) f = 1.0;
    safety_fraction_ = f;
}

void Scheduler::set_bandwidth(double bytes_per_ms) {
    bytes_per_ms_ = bytes_per_ms;
}

double Scheduler::duration_of(const Transfer& t) const {
    // A lane with no bandwidth moves nothing in finite time; the arithmetic cannot
    // express that as a copy duration, so it is reported as zero rather than a
    // division by zero.  Callers treat that as "this window is meaningless".
    if (bytes_per_ms_ <= 0.0) return 0.0;
    return static_cast<double>(t.size) / bytes_per_ms_;
}

double Scheduler::plan(double now_ms) {
    stats_ = SchedulerStats{};
    order_.clear();

    const int n = size();
    for (int i = 0; i < n; ++i) order_.push_back(i);

    // TransferClass first, then earliest deadline, then insertion order.  Insertion order
    // as the final key is what makes the plan a total order and therefore
    // reproducible bit for bit.
    std::sort(order_.begin(), order_.end(), [this](int a, int b) {
        const Transfer& ta = transfers_[static_cast<std::size_t>(a)];
        const Transfer& tb = transfers_[static_cast<std::size_t>(b)];
        if (ta.cls != tb.cls) return static_cast<int>(ta.cls) < static_cast<int>(tb.cls);
        if (ta.deadline_ms != tb.deadline_ms) return ta.deadline_ms < tb.deadline_ms;
        return a < b;
    });

    // The lane starts at now and is busy until the last copy it has placed.  A copy
    // may only start once its address is known, so it waits for ready_ms as well.
    double lane_ms = now_ms;
    bool any = false;

    for (std::size_t k = 0; k < order_.size(); ++k) {
        Transfer& t = transfers_[static_cast<std::size_t>(order_[k])];
        const double duration = duration_of(t);

        if (t.cls == TransferClass::Guess) {
            // Earliest possible done is now plus its own copy time (the guess is
            // last in class order, but its own transfer is what it is judged on).
            // It must then keep the safety reserve before the deadline.  A guess
            // that cannot is not worth a byte of the lane.
            const double window = t.deadline_ms - now_ms;
            const double earliest_done = now_ms + duration + safety_fraction_ * window;
            if (earliest_done > t.deadline_ms) {
                t.issued = false;
                t.dropped = true;
                t.start_ms = 0.0;
                t.done_ms = 0.0;
                ++stats_.dropped;
                continue;
            }
        }

        double start = lane_ms;
        if (t.ready_ms > start) start = t.ready_ms;
        const double done = start + duration;

        if (start > lane_ms) stats_.idle_ms += start - lane_ms;

        t.start_ms = start;
        t.done_ms = done;
        t.issued = true;
        t.dropped = false;

        ++stats_.issued;
        stats_.bytes += t.size;

        if (done > t.deadline_ms) {
            if (t.cls == TransferClass::Mandatory) {
                stats_.exposed_ms += done - t.deadline_ms;
            } else {
                // Warm and Guess: issued anyway, but the deadline was missed.
                ++stats_.late;
            }
        }

        lane_ms = done;
        any = true;
    }

    return any ? lane_ms : now_ms;
}

}  // namespace hyper::net_load
