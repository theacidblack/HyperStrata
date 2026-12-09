// runtime/net_load/arbiter.hpp - which class may leave VRAM this step, and where it goes.
//
// The policy decides the total VRAM, the balancer divides it across the classes and
// the scheduler places the copies.  This file answers the question that is left when
// VRAM is short: which class gives its bytes back now.
//
// One law: a block may leave VRAM only when the copy that brings it back can still
// finish before the layer that needs it.  An item whose copy back would land late is
// kept however cold it is, and something warmer is evicted in its place.  Freeing is
// then ordered by the caller's value per byte, lowest first, RAM before disk, ties by
// ClassId, so two runs on the same input agree.
//
// It is arithmetic over a fixed list: no CUDA, no Engine, no model, no clock.  The
// decisions are written into a buffer the caller owns at construction, so decide()
// allocates nothing.  explain() builds one report string, like every other report
// builder in this folder, and is not a hot path.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_ARBITER_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_ARBITER_HPP_

#include <string>

#include "runtime/net_load/classes.hpp"

namespace hyper::net_load {

/// Which way one class moves this step.  Keep stays where it is; the two offload
/// actions leave VRAM for the next tier down; BringBack is the reverse move for a
/// class that is not resident and is needed inside its copy window.
enum class Action : unsigned char {
    Keep = 0,
    OffloadToRam = 1,
    OffloadToNvme = 2,
    BringBack = 3,
};

/// "keep" | "offload_ram" | "offload_nvme" | "bring_back"; "unknown" off the end.
const char* action_name(Action a);

/// One class as the caller sees it this step.  vram_bytes is what the class holds in
/// VRAM now (0 = not resident); next_use_ms is the absolute time on the caller's
/// clock the layer needs it (compared against the now_ms decide() receives);
/// copy_back_ms is how long a RAM copy needs to return to VRAM; value_per_byte is
/// the caller's value model and is only ever compared, never interpreted; and
/// read_this_step marks a class the current step already reads.
struct Item {
    ClassId id = ClassId::Dense;
    unsigned long long vram_bytes = 0;
    double next_use_ms = 0.0;
    double copy_back_ms = 0.0;
    double value_per_byte = 0.0;
    bool read_this_step = false;
};

/// One row of the plan.  why points at a static literal, so a decision never owns
/// or frees text.
struct Decision {
    ClassId id = ClassId::Dense;
    Action action = Action::Keep;
    const char* why = "";
};

/// The caller's value model as one number: milliseconds saved a use, times uses a
/// step, per byte held.  Monotone in ms saved and in uses, inverse in bytes.  A
/// zero-byte class, a non-positive input or a NaN reads as 0, never infinity; the
/// arbiter compares the result and never invents a value.
double offload_value(double ms_saved_per_use, double uses_per_step, unsigned long long bytes);

/// The aggressive-offload arbiter.  Construct it once with the decision buffer the
/// caller owns; decide() then writes into that buffer and allocates nothing.
class Arbiter {
public:
    /// One slot per class in the engine's class table.  A plan never holds more rows
    /// than the caller's buffer holds, and never more than this.
    static constexpr int kMax = Table::kMax;

    Arbiter(Decision* out, int capacity);

    /// Plan one step against a deficit.  free_bytes is the number of bytes VRAM must
    /// give back this step, not the free pool: 0 means nothing has to move.  Fills
    /// the decision buffer with one row per item and returns that row count, or -1
    /// with refusal() naming the bad argument and no decision written.
    int decide(const Item* items, int n, unsigned long long free_bytes, double now_ms);

    int count() const { return n_; }
    const Decision& at(int index) const;

    /// True when even every legal eviction could not cover free_bytes; shortfall_bytes
    /// is what remained and shortfall_name is the coldest class that had to stay.
    bool shortfall() const { return shortfall_bytes_ != 0; }
    unsigned long long shortfall_bytes() const { return shortfall_bytes_; }
    const char* shortfall_name() const { return shortfall_name_; }

    /// "none" after a good call; otherwise the bad argument that made decide() refuse.
    const char* refusal() const { return refusal_; }

    /// One line a decision: "name action why", no trailing newline.  Empty when the
    /// last plan held no items.
    std::string explain() const;

    /// True when a ranks before b for eviction: lower value per byte, then a class
    /// that can come back before one that is parked, then lower ClassId.
    bool ranks_before(const Item& a, const Item& b, double now_ms) const;

private:
    void reset();
    void emit(ClassId id, Action action, const char* why);
    const char* coldest_kept(const Item* items, int n, double now_ms) const;

    Decision* out_ = nullptr;
    int capacity_ = 0;
    int n_ = 0;

    // Scratch, fixed: eviction candidates by item index, and which of them left.
    int evict_[kMax]{};
    int nevict_ = 0;
    bool offloaded_[kMax]{};

    unsigned long long shortfall_bytes_ = 0;
    const char* shortfall_name_ = "none";
    const char* refusal_ = "none";
};

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_ARBITER_HPP_
