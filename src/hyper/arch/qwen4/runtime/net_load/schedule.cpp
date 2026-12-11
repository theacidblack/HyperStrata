// runtime/net_load/schedule.cpp - see schedule.hpp.
//
// One lane, one pass.  Every plan builds a permutation of the transfer indices and
// walks it in order, so what was placed is exactly what the order says and nothing
// depends on the sort's internals.  The comparator is a total order (class, deadline,
// insertion index), which is what makes two plans of the same input bit-identical;
// std::sort is used rather than std::stable_sort because it allocates nothing.
#include "runtime/net_load/schedule.hpp"

#include <algorithm>
#include <cmath>

namespace hyper::net_load {
namespace {

constexpr int kNoSlot = -1;
constexpr long long kRetuneTokens = 256;

// A refused lookup returns this; it is const so a caller can never write through it.
const Transfer& missing_transfer() {
    static const Transfer none{};
    return none;
}

}  // namespace

double cost_ms(unsigned long long bytes, Direction dir, const Link& link) {
    double bps = 0.0;
    switch (dir) {
        case Direction::H2d: bps = link.h2d_bps; break;
        case Direction::D2h: bps = link.d2h_bps; break;
        case Direction::Nvme: bps = link.nvme_bps; break;
    }
    // An unmeasured lane is modelled as free rather than infinite cost, matching
    // duration_of(): the caller treats zero as "this window is meaningless".
    if (bps <= 0.0) return 0.0;
    return static_cast<double>(bytes) / bps * 1000.0;
}

Scheduler::Scheduler(double bytes_per_ms) : bytes_per_ms_(bytes_per_ms) {
    transfers_.reserve(static_cast<std::size_t>(kCapacity));
    order_.reserve(static_cast<std::size_t>(kCapacity));
    saved_transfers_.reserve(static_cast<std::size_t>(kCapacity));
    saved_order_.reserve(static_cast<std::size_t>(kCapacity));
    // Until warm-up calibration measures the lanes, model H2D and D2H as the lane
    // the constructor was given; NVMe stays unknown so it costs nothing.
    link_.h2d_bps = bytes_per_ms * 1000.0;
    link_.d2h_bps = bytes_per_ms * 1000.0;
}

Direction Scheduler::dir_for(TransferClass cls) {
    // A mandatory copy and a warm copy both ride H2D; a guess is a disk read first.
    return cls == TransferClass::Guess ? Direction::Nvme : Direction::H2d;
}

int Scheduler::cap(TransferClass cls) {
    switch (cls) {
        case TransferClass::Mandatory: return 4;  // expert pool: 4 layers
        case TransferClass::Warm: return 2;       // KV: 2 layers
        case TransferClass::Guess: return 1;      // drafter: 1 layer
    }
    return 1;
}

double Scheduler::predict_ms(unsigned long long bytes, Direction dir) const {
    return cost_ms(bytes, dir, link_);
}

int Scheduler::predict_layers(unsigned long long bytes, Direction dir) const {
    if (layer_ms_ <= 0.0) return 0;
    const double layers = predict_ms(bytes, dir) / layer_ms_;
    return static_cast<int>(std::ceil(layers));
}

void Scheduler::calibrate(const Link& link, double layer_ms) {
    link_ = link;
    if (layer_ms > 0.0) layer_ms_ = layer_ms;
}

double Scheduler::layer_ms() const { return layer_ms_; }

void Scheduler::set_layer_ms(double ms) {
    if (ms > 0.0) layer_ms_ = ms;
}

double Scheduler::note_layer_sample(double sample_ms) {
    if (!(sample_ms > 0.0) || !std::isfinite(sample_ms)) return layer_ms_;
    double clamped = sample_ms;
    if (clamped < kLayerMsMin) clamped = kLayerMsMin;
    if (clamped > kLayerMsMax) clamped = kLayerMsMax;
    layer_ms_ = retune_alpha_ * clamped + (1.0 - retune_alpha_) * layer_ms_;
    return layer_ms_;
}

void Scheduler::set_prefetch_bytes(unsigned long long bytes) {
    prefetch_bytes_ = bytes;
}

unsigned long long Scheduler::prefetch_bytes() const { return prefetch_bytes_; }

bool Scheduler::retune(long long token_count) {
    // The scheduler never counts tokens.  The caller says how many it has seen; a
    // retune inside the 256-token window is a no-op, so a per-token caller cannot
    // make the EWMA chase noise.
    if (last_retune_tokens_ >= 0 && token_count - last_retune_tokens_ < kRetuneTokens)
        return false;

    const double sample = static_cast<double>(predict_layers(prefetch_bytes_, Direction::H2d));
    if (last_retune_tokens_ < 0) {
        prefetch_layers_ = sample;
    } else {
        prefetch_layers_ = retune_alpha_ * sample + (1.0 - retune_alpha_) * prefetch_layers_;
    }
    last_retune_tokens_ = token_count;
    return true;
}

double Scheduler::prefetch_layers() const { return prefetch_layers_; }

double Scheduler::late_feedback() const {
    const long long attempts = static_cast<long long>(issued_window_) +
                               static_cast<long long>(dropped_late_window_);
    if (attempts <= 0) return 0.0;
    const double pressure =
        static_cast<double>(dropped_late_window_) / static_cast<double>(attempts);
    if (pressure < 0.0) return 0.0;
    if (pressure > 1.0) return 1.0;
    return pressure;
}

void Scheduler::begin_window(double now_ms) {
    // Nested begin_window() is a caller bug; keep the outer snapshot rather than
    // losing it, and refresh only the clock.
    if (!window_open_) {
        saved_transfers_ = transfers_;
        saved_order_ = order_;
        saved_stats_ = stats_;
        saved_issued_window_ = issued_window_;
        saved_dropped_late_window_ = dropped_late_window_;
        saved_run_dropped_cap_ = run_dropped_cap_;
        saved_run_dropped_late_ = run_dropped_late_;
        saved_run_dropped_safety_ = run_dropped_safety_;
        saved_run_dropped_full_ = run_dropped_full_;
        window_open_ = true;
    }
    window_now_ms_ = now_ms;
}

void Scheduler::commit() {
    window_open_ = false;
    saved_transfers_.clear();
    saved_order_.clear();
}

void Scheduler::abort() {
    if (!window_open_) return;
    transfers_ = saved_transfers_;
    order_ = saved_order_;
    stats_ = saved_stats_;
    issued_window_ = saved_issued_window_;
    dropped_late_window_ = saved_dropped_late_window_;
    run_dropped_cap_ = saved_run_dropped_cap_;
    run_dropped_late_ = saved_run_dropped_late_;
    run_dropped_safety_ = saved_run_dropped_safety_;
    run_dropped_full_ = saved_run_dropped_full_;
    window_open_ = false;
    saved_transfers_.clear();
    saved_order_.clear();
}

bool Scheduler::window_open() const { return window_open_; }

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

AddResult Scheduler::add_checked(const Transfer& t, double now_ms) {
    if (static_cast<int>(transfers_.size()) >= kCapacity) {
        ++stats_.dropped;
        ++stats_.dropped_full;
        ++run_dropped_full_;
        return AddResult::DroppedFull;
    }

    // A copy whose lead is further ahead than its class may plan is refused by the
    // cap before anything else.  The lead is in layers, the same unit as cap().
    if (layer_ms_ > 0.0) {
        const double lead_layers = (t.deadline_ms - now_ms) / layer_ms_;
        if (lead_layers > static_cast<double>(cap(t.cls))) {
            ++stats_.dropped;
            ++stats_.dropped_cap;
            ++run_dropped_cap_;
            return AddResult::DroppedCap;
        }
    }

    // A copy that cannot finish before its deadline on the modelled lane is not
    // issued.  Start at the later of now and the address-ready time.
    //
    // Only a deadline still AHEAD of now can be helped by leaving the byte out.  A
    // deadline at or behind now is a copy that is already due: the lane cannot start
    // it earlier than `start`, and refusing it changes nothing but the count.  That
    // case is the demand ask for the layer being computed (deadline_of(now, 0) is
    // now), and it was every miss of every layer: the whole window read as dropped
    // while the follower copied it anyway, so the printed drop figure was an
    // artefact of the admission rule, not lanes left unused.  It now joins the
    // window and shows up as issued (and, for Mandatory, as exposed time), which is
    // what actually happens to the token.
    if (t.deadline_ms > now_ms) {
        const double start = t.ready_ms > now_ms ? t.ready_ms : now_ms;
        const double done = start + predict_ms(t.size, dir_for(t.cls));
        if (done > t.deadline_ms) {
            ++stats_.dropped;
            ++stats_.dropped_late;
            ++dropped_late_window_;
            ++run_dropped_late_;
            return AddResult::DroppedLate;
        }
    }

    const int index = add(t);
    if (index < 0) {
        ++stats_.dropped;
        ++stats_.dropped_full;
        ++run_dropped_full_;
        return AddResult::DroppedFull;
    }
    ++issued_window_;
    return AddResult::Issued;
}

const Transfer& Scheduler::at(int index) const {
    if (index < 0 || index >= size()) return missing_transfer();
    return transfers_[static_cast<std::size_t>(index)];
}

const SchedulerStats& Scheduler::stats() const {
    return stats_;
}

long long Scheduler::run_dropped_cap() const { return run_dropped_cap_; }
long long Scheduler::run_dropped_late() const { return run_dropped_late_; }
long long Scheduler::run_dropped_safety() const { return run_dropped_safety_; }
long long Scheduler::run_dropped_full() const { return run_dropped_full_; }

void Scheduler::reset() {
    transfers_.clear();
    order_.clear();
    stats_ = SchedulerStats{};
    issued_window_ = 0;
    dropped_late_window_ = 0;
    if (window_open_) {
        saved_transfers_.clear();
        saved_order_.clear();
        window_open_ = false;
    }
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
    // The caller just measured the H2D lane; keep the transfer model on the same
    // number the planner uses.  A later calibrate() overrides all three lanes.
    if (link_.h2d_bps <= 0.0 || link_.h2d_bps == link_.d2h_bps) {
        link_.h2d_bps = bytes_per_ms * 1000.0;
        link_.d2h_bps = bytes_per_ms * 1000.0;
    }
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
                ++stats_.dropped_safety;
                ++run_dropped_safety_;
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
                // Wall time the engine can act on.  A deadline that is already behind `now` means the
                // copy is late when the window starts; only the part of it still ahead of `now` is a
                // stall this window can avoid.  Counting from the deadline adds history the engine
                // can no longer touch, which is how a 12 MB/s lane produced an exposed figure of
                // millions of milliseconds instead of one copy's cost.
                const double from = t.deadline_ms > now_ms ? t.deadline_ms : now_ms;
                if (done > from) stats_.exposed_ms += done - from;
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
