// src/hyper/arch/qwen4/experts/policy/layer_bands.hpp - per-layer admission bands for the expert slot pool.
//
// Slots handed out first-come let the layers the start touches first take most of the cache, and the later layers
// are starved until the hit rate collapses.  This module is the admission policy that fixes it, as pure arithmetic
// so a host test can pin every law without a card, a model or a file:
//
//   band(l) = [floor(l * slots / n), floor((l + 1) * slots / n))   for l in [0, n), n = the layers that carry experts
//
// q = slots / n is a real quotient: every band is the floor or the ceiling of q and the last one ends exactly at
// `slots`, so the total is exactly `slots` and no band is more than one slot from q.  When slots < n some bands are
// empty (begin == end); a layer with an empty band admits nothing and is served through the mapping, never another
// layer's slot.
//
// Two more mechanisms share this policy:
//   * no eviction inside a step.  One step keeps every slot's owner until it ends; an admission that would need an
//     eviction is deferred to the next step boundary, and the boundary is StepGate::begin_step(), called before the
//     step's routing starts.  Nothing is evicted between begin_step() and the next one.
//   * ranked fill.  A band is filled in the saved profile's routing-frequency order when one exists, else by the
//     heat map (higher heat first).  band_fill_order() is that order and place_bands() is the placement; neither
//     moves a candidate into another layer's band.
//
// Arm off (the default) leaves the old first-come policy untouched: StepGate(false) never defers and never bands.
#ifndef HYPER_QWEN4_EXPERTS_POLICY_LAYER_BANDS_HPP
#define HYPER_QWEN4_EXPERTS_POLICY_LAYER_BANDS_HPP

#include <cstddef>
#include <unordered_set>
#include <vector>

namespace hyper::core {

/// The arm's compiled default: off.  HYPER_QWEN4_LAYER_BANDS=1 is the only value that turns it on.
/// (Remediation 2026-12-10: this read true while the comment said off; banding partitions the slot pool
/// a layer and defers evictions to the step boundary - the same hit-rate harm measured for the brain.)
inline constexpr bool kLayerBandsDefault = false;

/// A half-open range of pool slot numbers: [begin, end).
struct Band {
    int begin = 0;
    int end = 0;
    int slots() const { return end - begin; }
};

/// One layer's band in a space of `slots` slots shared by `n_layers` expert-carrying layers.  `rank` is the
/// layer's position among those layers, 0 first.  Never negative; `end` never exceeds `slots`; rank >= n_layers
/// yields an empty band at `slots`.
Band band_of(int rank, int n_layers, int slots);

/// The bands of every expert-carrying layer, in the pool's own slot numbers.  The pool keeps its slots in one
/// class per expert size, so a model with more than one size adds one class at a time; each class partitions its
/// own range by the same formula, over the layers of that class.
class LayerBands {
public:
    /// Partition [first, first + slots) over `layers` (count `n`), which must be the layers of one slot class in
    /// ascending order.  Adds the class's bands to any already recorded.  A negative `slots` or `n` adds nothing.
    void add_class(int first, int slots, const int* layers, int n);

    bool has(int layer) const;
    Band band(int layer) const;
    bool contains(int layer, int slot) const;
    /// The number of layers with a band.
    int layers() const { return n_layers_; }

private:
    std::vector<Band> band_;
    std::vector<unsigned char> have_;
    int n_layers_ = 0;
};

/// One (layer, expert) pair, the unit an admission, a deferral or a fill rank speaks of.
struct Key {
    int layer = 0;
    int expert = 0;
    bool operator==(const Key& o) const { return layer == o.layer && expert == o.expert; }
};

/// One admission's verdict under the policy.
enum class BandVerdict {
    Free,      ///< the band has a free slot: admit now, no eviction
    Evict,     ///< no free slot, and the step is not running: the band's victim may change owner
    Deferred,  ///< no free slot inside a step: queue it for the step boundary, change nothing now
    Refused,   ///< the band is empty: this layer never admits, the mapping serves it
};

/// The step gate: a step is opened at its boundary and closed by the next begin_step().  While a step is open an
/// admission that would need an eviction is deferred, never executed.  Arm off: nothing is ever deferred.
class StepGate {
public:
    static constexpr int kMaxDeferred = 4096;  ///< the queue's cap; beyond it a request is dropped, not grown

    explicit StepGate(bool armed) : armed_(armed) {}

    bool armed() const { return armed_; }
    void set_armed(bool on) { armed_ = on; }
    bool in_step() const { return in_step_; }

    /// The exact deferral point: the step boundary.  Returns the admissions the step before deferred, for the
    /// caller to execute here with eviction allowed, before this step's routing begins.  Opens this step.
    std::vector<Key> begin_step();

    /// Decide one admission.  band_slots is the layer's band size in slots, band_free how many of them are free;
    /// a layer with no band is passed band_slots = 0.  A deferred admission is recorded here; the caller must not
    /// touch any slot's owner for it.
    BandVerdict decide(int band_slots, int band_free, int layer, int expert);

    /// Queue one demand admission for the next boundary without a free-slot question (pool_take()'s miss).
    void defer(int layer, int expert);

    int deferred() const { return (int) deferred_.size(); }
    int dropped() const { return dropped_; }
    void reset();

private:
    bool armed_ = false;
    bool in_step_ = false;
    std::vector<Key> deferred_;
    std::unordered_set<unsigned long long> queued_;   ///< the same key is queued once, however often it misses
    int dropped_ = 0;
};

/// The fill order of a band.  With a non-empty profile (a list of (layer, expert) in routing-frequency order) the
/// candidates are taken in that order; without one, by `heat` descending, ties (layer, expert) ascending.  A
/// profile key not among the candidates is ignored; the candidates the profile did not name follow, by heat.
/// `heat` may be null (none) and is parallel to `cands`.  Returns the number written, at most out_cap.
int band_fill_order(const Key* profile, int n_profile, const Key* cands, int n_cands, const float* heat,
                    Key* out, int out_cap);

/// One placed candidate: its slot is inside its own layer's band.
struct Slotted {
    int layer = 0;
    int expert = 0;
    int slot = 0;
};

/// Place `order` into the layers' bands, first fit inside each band.  `taken` is per slot (1 = already held) and
/// is updated for every placement; slots past `n_slots` or outside the layer's band are never used.  A candidate
/// whose layer has no band, or whose band is full, is skipped, never moved.  Returns the number placed.
int place_bands(const LayerBands& bands, const Key* order, int n, unsigned char* taken, int n_slots, Slotted* out,
                int out_cap);

/// The arm: HYPER_QWEN4_LAYER_BANDS=1, read once.  Off unless exactly "1" (the engine's other arms' spelling).
bool layer_bands_armed();

}  // namespace hyper::core

#endif  // HYPER_QWEN4_EXPERTS_POLICY_LAYER_BANDS_HPP
