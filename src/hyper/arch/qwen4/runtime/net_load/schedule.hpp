// runtime/net_load/schedule.hpp - the net-load transfer scheduler.
//
// Every token, every layer, the engine holds a queue of copies it could issue: dense
// weights, the selected KV slab, the pooled indexer, GDN state, expert and KV blocks
// that would be a hit, and guesses the heat map preloaded.  This file decides which
// of them are issued, in what order, and when each one starts and finishes on the
// modelled single copy lane, so the consuming launch never waits on a guess.
//
// It is arithmetic over a fixed vector of transfers: no CUDA, no Engine, no I/O, no
// model.  The scheduler clock is a double in milliseconds and the bandwidth is
// bytes/ms measured by the caller; nothing here reads a wall clock.
//
// Order is class first (Mandatory, then Warm, then Guess), earliest deadline first
// within a class, ties by insertion order.  A guess that cannot finish before its
// deadline, inside the safety reserve, is dropped and counted; a warm copy that
// misses is still issued and counted late; a mandatory copy is always issued and its
// overrun is counted exposed.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_SCHEDULE_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_SCHEDULE_HPP_

#include <vector>

namespace hyper::net_load {

/// What a late copy costs.  Mandatory stalls the token, Warm turns a hit into a
/// miss, Guess is free to drop.
enum class TransferClass : unsigned char { Mandatory = 0, Warm = 1, Guess = 2 };

/// One copy the caller wants placed in the window.  id is the caller's handle (a
/// block id, an expert id); the scheduler never interprets it.
struct Transfer {
    int id = 0;
    TransferClass cls = TransferClass::Guess;
    unsigned long long size = 0;   // bytes
    double deadline_ms = 0.0;      // when the consuming launch starts
    double ready_ms = 0.0;         // when the address was known; may be after now
    // filled by the scheduler:
    double start_ms = 0.0;
    double done_ms = 0.0;
    bool issued = false;
    bool dropped = false;
};

/// What one planning window did.  late counts issued Warm and Guess copies that
/// finished past their deadline; exposed_ms is the Mandatory overrun only.
struct SchedulerStats {
    int issued = 0, dropped = 0, late = 0;
    double exposed_ms = 0.0;
    double idle_ms = 0.0;
    unsigned long long bytes = 0;
};

class Scheduler {
public:
    /// Bytes a millisecond on the modelled lane; 12 GB/s effective H2D.
    static constexpr double kDefaultBytesPerMs = 12000.0;
    /// Slots reserved in the constructor.  add() past this refuses rather than
    /// allocate inside a planning window.
    static constexpr int kCapacity = 4096;

    /// bytes_per_ms: measured effective bandwidth (e.g. H2D ~12 bytes/us).
    explicit Scheduler(double bytes_per_ms);

    /// Add a transfer for this planning window.  Returns its stable index, or -1
    /// when the reserved slots are full.  The output fields are reset here.
    int add(const Transfer& t);

    /// Plan the window starting at now_ms: earliest-deadline-first within class,
    /// class order Mandatory > Warm > Guess, one transfer in flight at a time on
    /// the modelled single lane.  Fills start_ms/done_ms/issued/dropped on each
    /// Transfer, updates the counters and returns the time the window is clear
    /// (the last done_ms, or now_ms when nothing was issued).
    double plan(double now_ms);

    /// Deadline reserve as a fraction of (deadline - now).  Default 0.10.
    void set_safety_fraction(double f);
    void set_bandwidth(double bytes_per_ms);

    const SchedulerStats& stats() const;
    const Transfer& at(int index) const;
    int size() const;
    void reset();

private:
    double duration_of(const Transfer& t) const;

    std::vector<Transfer> transfers_;
    std::vector<int> order_;  // the class/deadline permutation, reserved once
    double bytes_per_ms_ = kDefaultBytesPerMs;
    double safety_fraction_ = 0.10;
    SchedulerStats stats_{};
};

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_SCHEDULE_HPP_
