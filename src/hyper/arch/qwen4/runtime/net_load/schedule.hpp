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
// misses is still issued and counted late; a mandatory copy is always issued in the
// plan and its overrun is counted exposed.  The window's one dropped figure is split
// by cause (cap, deadline, safety, capacity) in SchedulerStats, and the Scheduler
// keeps the same split as run totals for the engine's printed line.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_SCHEDULE_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_SCHEDULE_HPP_

#include <vector>

#include "experts/brain/brain_tuned.hpp"

namespace hyper::net_load {

/// What a late copy costs.  Mandatory stalls the token, Warm turns a hit into a
/// miss, Guess is free to drop.
enum class TransferClass : unsigned char { Mandatory = 0, Warm = 1, Guess = 2 };

/// Which way a byte moves.  H2d is the copy lane into the card, D2h the way back,
/// Nvme a read from disk.  The three cost different milliseconds a byte.
enum class Direction : unsigned char { H2d = 0, D2h = 1, Nvme = 2 };

/// The measured bandwidth of each lane, in bytes a second.  A zero means the
/// caller could not measure that lane; cost_ms then reports zero for it, never a
/// division by zero.
struct Link {
    double h2d_bps = 0.0;
    double d2h_bps = 0.0;
    double nvme_bps = 0.0;
};

/// Milliseconds to move bytes over one lane.  Monotone in bytes for a fixed link:
/// twice the bytes is twice the time.  A lane with no bandwidth costs nothing to
/// model (the caller treats that as "this lane is meaningless"), never infinity.
double cost_ms(unsigned long long bytes, Direction dir, const Link& link);

/// Why add_checked() took or refused a copy.  Issued means it joined this window.
/// DroppedLate means it could not finish before its deadline.  DroppedCap means its
/// lead is more layers than its class is allowed.  DroppedFull means the reserved
/// slots were exhausted (the int-returning add() reports the same as -1).
enum class AddResult : unsigned char {
    Issued = 0,
    DroppedLate = 1,
    DroppedCap = 2,
    DroppedFull = 3,
};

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
/// finished past their deadline; exposed_ms is the Mandatory overrun only, as wall
/// time the engine can still act on: the share of the overrun past the later of the
/// copy's deadline and the window's `now`, never the time already spent past the
/// deadline (that was the queue model's 6.25e6 ms, not a stall).
struct SchedulerStats {
    int issued = 0, dropped = 0, late = 0;
    int dropped_cap = 0;          // refused for exceeding its class's layer cap
    int dropped_late = 0;         // add_checked: could not reach a deadline still ahead of now
    int dropped_safety = 0;       // plan(): a Guess refused by the safety reserve
    int dropped_full = 0;         // add_checked: the reserved slots were exhausted
    double exposed_ms = 0.0;
    double idle_ms = 0.0;
    unsigned long long bytes = 0;
};

class Scheduler {
public:
    /// Bytes a millisecond on the modelled lane.  This is the engine's own copy timing, not a guess:
    /// one routed expert of this file is 1.75 MiB and the timed host-to-device copy of one slot is
    /// about 0.146 ms (experts/pool.cpp's measured fallback), so 1,835,008 bytes / 0.146 ms is
    /// 12.57e6 bytes a ms.  The old 12000 was 12 MB/s, a thousand times under the lane, and it
    /// modelled every expert copy as a thousand-token stall.  The engine overrides this with its
    /// measured rate the moment it has one (copy_ms_per_byte_, timed in load/alloc.cpp).
    static constexpr double kDefaultBytesPerMs = 12570000.0;
    /// One layer's time, ESTIMATE until the measured feed below runs: the decode
    /// profile's wall was 32.247 ms a call over rows=1 (hyper-lab
    /// qwen4-kill1.engine.log:265 header, :284 sum line), and one profile frame
    /// spans the 40 trunk blocks (model/block.cpp layer_head opens it at the
    /// first layer, layer_tail closes it at the last), so 32.247 / 40 = 0.806 ms
    /// a layer.  That frame ran ungraphed (the profile disarms capture), so the
    /// graphed decode layer is expected shorter: a named estimate, bounded, and
    /// tuned by HYPER_SCHEDULE_LAYER_MS.  The old 0.250 priced a copy's lead at
    /// about a third of its real layers.
    static constexpr double kEstimatedLayerMs = 0.806;
    /// Bounds for a measured sample fed to note_layer_sample(): clamped into
    /// [kLayerMsMin, kLayerMsMax], never trusted raw, so one poisoned frame (a
    /// cold first call, a wide batch) cannot price every copy after it.
    static constexpr double kLayerMsMin = 0.05;
    static constexpr double kLayerMsMax = 5.0;
    /// Slots reserved in the constructor.  add() past this refuses rather than
    /// allocate inside a planning window.
    static constexpr int kCapacity = 4096;

    /// bytes_per_ms: measured effective bandwidth (e.g. H2D ~12 bytes/us).
    explicit Scheduler(double bytes_per_ms);

    /// Add a transfer for this planning window.  Returns its stable index, or -1
    /// when the reserved slots are full.  The output fields are reset here.
    int add(const Transfer& t);

    /// Add with the two refusal rules applied, against now_ms.  A copy whose
    /// predicted completion is past a deadline still ahead of now is DroppedLate; a
    /// copy already due (deadline at or behind now) is not refused, because the lane
    /// cannot start it earlier and refusing it only hides a demand copy.  A copy
    /// whose lead is more layers than its class cap is DroppedCap.  A refused copy
    /// never joins the window and is counted in stats() (dropped, plus its own cause:
    /// dropped_cap, dropped_late or dropped_full).  Existing add() above stays the
    /// unconditional path.
    AddResult add_checked(const Transfer& t, double now_ms);

    /// Layers of lead this class is allowed to plan ahead: experts 4, KV 2,
    /// drafter 1.  Mandatory carries the expert pool, Warm the KV, Guess the
    /// drafter.  A transfer planned further ahead than this is not issued.
    static int cap(TransferClass cls);

    /// Milliseconds a copy of bytes costs on dir under the calibrated link.
    double predict_ms(unsigned long long bytes,
                      Direction dir = Direction::H2d) const;

    /// How many layers of lead a copy of bytes needs: ceil(predict_ms / layer_ms).
    /// This is the number the prefetch distance is built from.
    int predict_layers(unsigned long long bytes,
                       Direction dir = Direction::H2d) const;

    /// Warm-up calibration.  Stores the measured lane bandwidths and the measured
    /// layer time (ms); predict_ms() and predict_layers() read them from then on.
    void calibrate(const Link& link, double layer_ms);

    /// The calibrated layer time, ms.  Default kEstimatedLayerMs until
    /// calibrate(), set_layer_ms() or note_layer_sample() runs.
    double layer_ms() const;

    /// Set the layer time alone, in ms, leaving the link as it is.  A caller that
    /// builds its deadlines from a measured layer time must hand the same number
    /// here, or the cap (layers of lead) and the deadline are in different units:
    /// a 0.25 ms deadline read against a 0.2 ms layer counted 1.25 layers of lead.
    /// A value not positive is ignored.
    void set_layer_ms(double ms);

    /// Feed one measured layer time, ms (a profile frame's wall over its trunk
    /// layers): clamp it to [kLayerMsMin, kLayerMsMax], EWMA-blend layer_ms_
    /// toward it with retune_alpha_, and return the new layer_ms_.  A sample
    /// that is not positive and finite is ignored.  The engine feeds this only
    /// from its scheduler seam, so with the scheduler off no sample is taken.
    double note_layer_sample(double sample_ms);

    /// Reference size the prefetch distance is re-derived from.  Default one MiB,
    /// one routed expert block on this engine.
    void set_prefetch_bytes(unsigned long long bytes);
    unsigned long long prefetch_bytes() const;

    /// Re-derive the prefetch distance as an EWMA of the predicted layers.  Only
    /// recomputes once at least 256 tokens have passed since the last retune; the
    /// scheduler does not count tokens, the caller passes how many it has seen.
    /// Returns true when this call actually re-derived the distance.
    bool retune(long long token_count);

    /// The current prefetch distance in layers (0 until the first retune).
    double prefetch_layers() const;

    /// Back-pressure for the brain, 0..1.  The ratio of DroppedLate to issued
    /// copies in the current window; 1 when every attempt was dropped late, 0 when
    /// none was.  The brain reads this to slow its guesses.
    double late_feedback() const;

    /// Transactional window.  begin_window() snapshots the transfers, order and
    /// counters; commit() keeps the result; abort() restores the snapshot, so a
    /// rejected plan leaves stats unchanged.  plan() itself is unchanged and may be
    /// called between begin_window() and commit()/abort().
    void begin_window(double now_ms);
    void commit();
    void abort();
    bool window_open() const;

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

    /// Run totals for the four drop causes, accumulated across every window this
    /// scheduler has planned and never cleared by reset() (reset clears one window's
    /// stats).  The engine's run line reads these so one printed "dropped" number is
    /// split into the rule that refused each copy: cap, deadline, safety, full.
    long long run_dropped_cap() const;
    long long run_dropped_late() const;
    long long run_dropped_safety() const;
    long long run_dropped_full() const;

private:
    double duration_of(const Transfer& t) const;
    static Direction dir_for(TransferClass cls);

    std::vector<Transfer> transfers_;
    std::vector<int> order_;  // the class/deadline permutation, reserved once
    double bytes_per_ms_ = kDefaultBytesPerMs;
    double safety_fraction_ = hyper::expert_brain::brain_tuned().schedule_safety_fraction;
    SchedulerStats stats_{};

    // Calibrated model, and the prefetch distance it drives.
    Link link_{};
    double layer_ms_ = kEstimatedLayerMs;       // estimated layer time until calibrated or measured
    unsigned long long prefetch_bytes_ = 1ull << 20;  // one routed expert block
    double prefetch_layers_ = 0.0;              // EWMA, 0 until the first retune
    long long last_retune_tokens_ = -1;         // -1 = never retuned
    double retune_alpha_ = 0.25;                // EWMA weight of the newest sample

    // Back-pressure window counters (not reset by plan()): every attempt through
    // add_checked() lands in exactly one of these.
    int issued_window_ = 0;
    int dropped_late_window_ = 0;

    // Run totals by drop cause.  Cumulative for the life of the scheduler: reset()
    // and plan() clear one window, never these, so the run line can split its one
    // dropped figure without the engine keeping a second copy of the rule.
    long long run_dropped_cap_ = 0;
    long long run_dropped_late_ = 0;
    long long run_dropped_safety_ = 0;
    long long run_dropped_full_ = 0;

    // The transactional snapshot; only held while window_open_ is true.
    bool window_open_ = false;
    double window_now_ms_ = 0.0;
    std::vector<Transfer> saved_transfers_;
    std::vector<int> saved_order_;
    SchedulerStats saved_stats_{};
    int saved_issued_window_ = 0;
    int saved_dropped_late_window_ = 0;
    long long saved_run_dropped_cap_ = 0;
    long long saved_run_dropped_late_ = 0;
    long long saved_run_dropped_safety_ = 0;
    long long saved_run_dropped_full_ = 0;
};

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_SCHEDULE_HPP_
