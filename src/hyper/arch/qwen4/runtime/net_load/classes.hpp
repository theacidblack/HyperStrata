// src/hyper/arch/qwen4/runtime/net_load/classes.hpp - what holds memory, how much, and how it is counted.
//
// The net-load balancer needs one thing before it can move a byte: a list of every class of memory the
// engine holds, which tier it lives in, how many bytes it has and the floor it may never go under.
// This file is that list.  It is arithmetic and a fixed array: no CUDA, no Engine, no model, no
// allocation in the counter accessors.  Whether a class may be reclaimed, whether a call is currently
// using it and the counters a copy updates are flags and numbers the caller owns; nothing here
// measures anything.  The one place that builds text (line(), detail(), json()) allocates a string
// and does no other work; it is a report, not a hot path.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_CLASSES_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_CLASSES_HPP_

#include <string>

namespace hyper::net_load {

/// Where a class's bytes live.  Three tiers, cheapest to reach first.
enum class Tier : unsigned char { Vram, Ram, Nvme };

/// One class of memory the engine holds.  The set is closed: a new consumer adds a row here and a
/// name below, never a runtime string.  The first twenty are the census the engine shipped with;
/// the rest are the net-load model's own consumers, split so a movable expert page and a resident
/// trunk byte never hide behind one number.
enum class ClassId : unsigned char {
    Dense,               // trunk weights that live in VRAM, read every token
    GlobalDense,         // head and global dense weights
    RoutedExpert,        // the routed expert weights, wherever they currently are
    RoutedExpertVram,    // the resident expert arena in VRAM
    RoutedExpertRam,     // the expert pool held in host RAM
    SharedExpert,        // the shared expert, read every token
    ExpertPageCache,     // expert pages the OS keeps warm
    Ple,                 // the PLE table mapping, never resident
    PleCache,            // the PLE row cache
    KvMain,              // the main KV cache
    KvIndexerRaw,        // the QSA indexer's raw keys
    KvIndexerPooled,     // the QSA indexer's pooled block keys
    KvDraft,             // the drafter's own KV
    KvHostRam,           // KV kept in host RAM
    KvSlabVram,          // the KV slab reserved in VRAM
    MtpWeights,          // block 40 and any external draft head
    DraftVocab,          // the drafter's vocabulary and bias tables
    Vision,              // the mmproj encoder
    GdnState,            // the GDN recurrent state
    Scratch,             // activation scratch, call shaped
    GraphScratch,        // graph capture and workspace buffers
    Staging,             // the prompt read buffer
    ExpertStaging,       // the expert copy staging buffer
    PinnedHost,          // pinned host buffers, unswappable
    PageCache,           // the OS page cache, reported and trimmed
    ColdExpertDisk,      // cold experts only on disk
    ParkedConversation,  // saved conversations parked on disk
    CudaContext,         // the driver's context, modules and graphs
    Process,             // the engine process and its server
    Tokenizer,           // tokenizer, template and small tables
};

/// The counters a class carries.  hits/misses are lookups served without and with a load, evictions
/// are releases the balancer made, preloads are loads made before the call that needed them.
struct Stats {
    unsigned long long hits = 0, misses = 0, evictions = 0, preloads = 0;
    double copy_ms = 0.0, saved_ms = 0.0;
};

/// One class's row.  bytes is what it holds now; floor is what it may never drop below; cap is the
/// most it may grow to (0 = no cap); pinned_bytes is the part of bytes that cannot be swapped.
/// reclaimable false marks a "must" reservation the balancer cannot take.  in_use is bracketed by
/// one token or one call and is never preempted while true.
struct Class {
    ClassId id;
    Tier tier;
    unsigned long long bytes = 0, floor = 0, cap = 0, pinned_bytes = 0;
    bool reclaimable = false;
    bool in_use = false;
    Stats stats;

    /// The field names the accounting contract uses; floor and cap keep their short names so the
    /// existing readers (report.cpp, census) do not move.
    unsigned long long floor_bytes() const { return floor; }
    unsigned long long cap_bytes() const { return cap; }
};

/// The three tier totals, in bytes.
struct TierTotals {
    unsigned long long vram = 0, ram = 0, nvme = 0;
    unsigned long long all() const { return vram + ram + nvme; }
};

/// A fixed table of classes.  kMax is headroom above the enumerator count, so every class fits and
/// an out-of-range cast in a loop still has somewhere to land.
struct Table {
    static constexpr int kMax = 32;
    Class entries[kMax]{};
    int n = 0;

    /// Append a row.  Returns the new entry, or nullptr when the table is full or the id is already
    /// present; a refused add leaves n and every entry untouched.  add() records the row's bytes as
    /// accounted, so verify() can tell a class that grew through set_bytes() from one that was
    /// edited behind the table's back.
    Class* add(ClassId id, Tier tier, unsigned long long bytes, bool reclaimable);

    /// The full row, so the census and the loader can pass the floor, the cap and the reclaim flag
    /// in one call.  Same refusal rules as the short overload.
    Class* add(ClassId id, Tier tier, unsigned long long bytes, unsigned long long floor,
               unsigned long long cap, bool reclaimable);

    Class* find(ClassId id);
    const Class* find(ClassId id) const;

    /// Sum of bytes over one tier's entries.
    unsigned long long bytes_of(Tier t) const;
    /// Sum of floors over one tier's entries.
    unsigned long long floors_of(Tier t) const;
    /// Sum of pinned bytes over one tier's entries.
    unsigned long long pinned_of(Tier t) const;

    /// The three tier totals, computed fresh from the rows, so they always equal the per-class sum.
    TierTotals total_by_tier() const;

    // Per-class counters.  add_* accumulate; the read forms return 0 / 0.0 for an absent class and
    // never allocate or scan past n.  These are the only hot accessors and they do O(n) on <= kMax.
    void add_hit(ClassId id);
    void add_miss(ClassId id);
    void add_copy_ms(ClassId id, double ms);
    void add_saved_ms(ClassId id, double ms);
    unsigned long long hits(ClassId id) const;
    unsigned long long misses(ClassId id) const;
    double copy_ms(ClassId id) const;
    double saved_ms(ClassId id) const;

    /// Set a row's live bytes and record them as accounted in one step.  A caller that grows or
    /// shrinks a class must use this, not a bare entries[i].bytes write, or verify() will report it.
    bool set_bytes(ClassId id, unsigned long long bytes);
    /// Re-record every row's current bytes as accounted.  For a caller that had to write bytes
    /// directly; after it, verify() is true again.
    void recount();

    /// True when every row's bytes still equals what the table last accounted, which is the law
    /// that makes the printed totals equal the per-class sum.  On false, when who is not null, *who
    /// names the first class whose accounted bytes disagrees with its live bytes.
    bool verify(const char** who = nullptr) const;

    /// One line a class: "name tier used/total MiB", then a totals line whose three tier numbers are
    /// the sums of the rows above.  No trailing newline.
    std::string line() const;
    /// One line a class with its counters (hits, misses, copy_ms, saved_ms), for -v 2.  No trailing
    /// newline.
    std::string detail() const;
    /// The serve-metrics shape: {"vram":..,"ram":..,"nvme":..,"classes":[{"id":..,"tier":..,
    /// "used":..,"total":..}]}.  Bytes, integers, no escaping needed for the fixed names.
    std::string json() const;

private:
    // What each row's bytes was when the table last accounted it.  A stale slot past n is ignored.
    unsigned long long accounted_[kMax] = {};
};

/// Whether extra_bytes can be added to a tier without wrapping.  Capacity against floors is the
/// caller's check; this answers only "valid tier, sum does not overflow".
bool fits(const Table& table, Tier t, unsigned long long extra_bytes);

/// "vram" | "ram" | "nvme"; "unknown" for a value outside the enum.
const char* tier_name(Tier t);

/// A stable lowercase name per ClassId; "unknown" for a value outside the enum.
const char* class_name(ClassId id);

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_CLASSES_HPP_
