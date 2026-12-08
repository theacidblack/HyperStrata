// src/hyper/arch/qwen4/runtime/net_load/classes.hpp - what holds memory, how much, and how it is counted.
//
// The net-load balancer needs one thing before it can move a byte: a list of every class of memory the
// engine holds, which tier it lives in, how many bytes it has and the floor it may never go under.
// This file is that list.  It is arithmetic and a fixed array: no CUDA, no Engine, no model, no
// allocation.  Whether a class may be reclaimed, whether a call is currently using it and the
// counters a copy updates are flags and numbers the caller owns; nothing here measures anything.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_CLASSES_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_CLASSES_HPP_

namespace hyper::net_load {

/// Where a class's bytes live.  Three tiers, cheapest to reach first.
enum class Tier : unsigned char { Vram, Ram, Nvme };

/// One class of memory the engine holds.  The set is closed: a new consumer adds a row here and a
/// name below, never a runtime string.
enum class ClassId : unsigned char {
    Dense,
    GlobalDense,
    RoutedExpert,
    SharedExpert,
    Ple,
    KvMain,
    KvIndexerRaw,
    KvIndexerPooled,
    KvDraft,
    MtpWeights,
    Vision,
    GdnState,
    Scratch,
    Staging,
    ExpertStaging,
    CudaContext,
    PinnedHost,
    PageCache,
    Process,
    Tokenizer,
};

/// The counters a class carries.  hits/misses are lookups served without and with a load, evictions
/// are releases the balancer made, preloads are loads made before the call that needed them.
struct Stats {
    unsigned long long hits = 0, misses = 0, evictions = 0, preloads = 0;
    double copy_ms = 0.0, saved_ms = 0.0;
};

/// One class's row.  bytes is what it holds now; floor is what it may never drop below; cap is the
/// most it may grow to (0 = no cap).  reclaimable false marks a "must" reservation the balancer
/// cannot take.  in_use is bracketed by one token or one call and is never preempted while true.
struct Class {
    ClassId id;
    Tier tier;
    unsigned long long bytes = 0, floor = 0, cap = 0;
    bool reclaimable = false;
    bool in_use = false;
    Stats stats;
};

/// A fixed table of classes.  kMax is one more than the enumerator count, so every class fits.
struct Table {
    static constexpr int kMax = 24;
    Class entries[kMax]{};
    int n = 0;

    /// Append a row.  Returns the new entry, or nullptr when the table is full or the id is already
    /// present; a refused add leaves n and every entry untouched.
    Class* add(ClassId id, Tier tier, unsigned long long bytes, bool reclaimable);
    Class* find(ClassId id);
    const Class* find(ClassId id) const;

    /// Sum of bytes over one tier's entries.
    unsigned long long bytes_of(Tier t) const;
    /// Sum of floors over one tier's entries.
    unsigned long long floors_of(Tier t) const;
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
