// src/hyper/arch/qwen4/cache/host/expert_complement.hpp - the pinned host complement of the VRAM expert cache.
//
// WHAT THIS IS.  The VRAM expert cache holds one expert slot per resident (layer, expert); every other expert is
// read from the model's file mapping on a miss, which is a page fault a token at a time once the file cache has
// let the pages go.  This module keeps the bytes of every expert the cache does NOT hold in one contiguous pinned
// arena, indexed flat by (layer, expert), so a miss is one pointer dereference and a length instead of file work.
//
// WHAT IT IS NOT.  It never decides which expert is admitted to VRAM.  It is handed the cache's own resident map
// (the same bits the fill wrote) and computes the complement:
//
//     complement_bytes = expert_total_bytes - cache_fill_bytes
//
// The bytes come from the model file, once, per layer, in the order the slots are laid out, straight into the
// arena.  Nothing is read twice: the fill reads each non-resident expert exactly once, and the miss path reads
// the arena, never the file.
//
// TWO ACCESSORS.  The miss path sees blob(layer, expert) -> const void* and bytes(layer, expert) -> size_t and
// nothing else.  A resident pair, an absent layer or an out-of-range pair answers null / 0, so a caller cannot
// mistake "not in the complement" for a valid blob.  A blob is laid out exactly like a VRAM slot: gate at offset
// 0, up at gu_bytes, down at gu2(), the tail zeroed.
//
// HINT ONLY.  hint()/hint_many() ask the OS to bring a predicted miss's arena span into the working set.  A hint
// copies nothing through this module (copies() stays 0) and is refused silently when there is nothing to ask:
// an inactive complement, a resident pair, an out-of-range pair, or a platform with no hint API.  A refused hint
// is not an error and is never counted as a copy.
//
// ARM.  Off by default: HYPER_QWEN4_EXPERT_COMPLEMENT=1 turns it on.  Off, build() is never called and today's
// path is unchanged.  On, a pin failure or an arena past the named cap falls back to today's path and says why;
// it never returns a silent zero and never lets an allocation kill the process.
//
// HOST ONLY.  No CUDA, no Engine, no Layer.  The caller supplies the shape, the resident map and a reader; the
// test supplies a synthetic reader, so the laws above run with no card and no model.
#ifndef HYPER_QWEN4_CACHE_HOST_EXPERT_COMPLEMENT_HPP
#define HYPER_QWEN4_CACHE_HOST_EXPERT_COMPLEMENT_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace hyper::qwen4::host {

/// The compiled default: off.  Only HYPER_QWEN4_EXPERT_COMPLEMENT=1 arms the complement.
/// (Remediation 2026-12-10: this read true while the comment said off, pinning a 6 GiB host copy of
/// the experts at load on every run - dead weight beside the file mapping it duplicates.)
inline constexpr bool kExpertComplementDefault = false;

/// The named cap: the complement arena may not be larger than this many bytes.  Twelve GiB is a host budget the
/// rig can hold beside the dense weights and the file cache; it is a policy constant, not a measurement.
inline constexpr std::uint64_t kExpertComplementCapDefault = 6ull << 30;

/// Free RAM the complement must leave alone, the same 1024 MiB floor the expert hold keeps.  A host budget that
/// leaves less than this refuses the arena rather than pinning the machine out of memory.
inline constexpr std::uint64_t kExpertComplementFloorDefault = 1ull << 30;

/// The arm's rule: unset or empty is the compiled default (off); 1/on/true/yes arms it; anything else is off.
inline bool expert_complement_armed(const char* value) {
    if (value == nullptr || value[0] == '\0') return kExpertComplementDefault;
    char low[8];
    std::size_t n = 0;
    for (; value[n] != '\0' && n + 1 < sizeof low; ++n) {
        const char c = value[n];
        low[n] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    }
    low[n] = '\0';
    return std::string(low) == "1" || std::string(low) == "on" || std::string(low) == "true" ||
           std::string(low) == "yes";
}

/// What a pin attempt found.  `ok` means the whole request was locked; `locked_bytes` is what the system really
/// held (partial success is reported, never hidden).  `note` is the one line the fallback prints.
struct PinResult {
    bool ok = false;
    std::uint64_t locked_bytes = 0;
    std::string note;
};

/// Locks [p, p + bytes) into physical memory.  Empty in ComplementParams means the platform's own lock
/// (hyper::platform::lock_resident); the test injects a fake so it needs no privilege and no card.
using PinFn = std::function<PinResult(void*, std::uint64_t)>;

/// Asks the OS for [p, p + bytes).  Empty means the platform's own hint.  It copies nothing.
using HintFn = std::function<void(const void*, std::size_t)>;

/// One MoE layer's slot geometry.  `slot_bytes` is the whole expert block as the cache lays it out (gate, up,
/// down, rounded up with a zeroed tail); the three components say where each matrix sits inside it.  A non-MoE
/// layer has slot_bytes 0 and is skipped.
struct LayerSpan {
    std::uint32_t slot_bytes = 0;
    std::uint32_t gu_bytes = 0;
    std::uint32_t u_bytes = 0;
    std::uint32_t d_bytes = 0;
};

/// The model file's bytes for one expert, in a slot's layout.  The caller implements it over the mapped shards;
/// the test implements it over a synthetic pattern.  read() must write exactly `bytes` bytes into `dst`, laid out
/// gate | up | down | zero tail, and return false (with `err` set) on a short read.  It is called once per
/// non-resident pair, on the fill thread, before the complement is active.
class ComplementSource {
public:
    virtual ~ComplementSource() = default;
    virtual bool read(int layer, int expert, void* dst, std::size_t bytes, std::string& err) const = 0;
};

/// Everything build() reads.  `resident` is layer * experts bytes, 1 = the VRAM cache holds that pair.
struct ComplementParams {
    int layers = 0;
    int experts = 0;
    const LayerSpan* span = nullptr;
    const unsigned char* resident = nullptr;
    std::uint64_t cap_bytes = kExpertComplementCapDefault;
    std::uint64_t floor_bytes = kExpertComplementFloorDefault;
    /// Free host RAM in bytes at the decision; 0 disables the RAM term and leaves only cap_bytes.
    std::uint64_t ram_available = 0;
    PinFn pin = {};
    HintFn hint = {};
    /// Print the one load-time line.  The test turns it off; a run leaves it on.
    bool log = true;
};

/// The load-time account: what the shape totals, what VRAM holds, what the complement is, and what the pin held.
struct ComplementReport {
    std::uint64_t total_bytes = 0;
    std::uint64_t resident_bytes = 0;
    std::uint64_t complement_bytes = 0;
    std::uint64_t pinned_bytes = 0;
    int total_experts = 0;
    int resident_experts = 0;
    int complement_experts = 0;
    bool active = false;
    std::string pin_note;
    /// Empty when active; the named reason the arm fell back to today's path otherwise.
    std::string why;
};

/// One pinned arena and its flat index.  One instance per engine; build() once at the first admission decision.
class ExpertComplement {
public:
    ExpertComplement() = default;
    ~ExpertComplement();
    ExpertComplement(const ExpertComplement&) = delete;
    ExpertComplement& operator=(const ExpertComplement&) = delete;

    /// Compute the complement, allocate one arena, fill it once from `src`, and pin it.  Returns true when the
    /// arm is active.  On false nothing is held: the arena is freed, the index is cleared and report().why names
    /// the reason (a cap, an allocation, a read or a pin).  A build on an active instance first releases it, so a
    /// resize may rebuild; the fill is still one read per non-resident pair.
    bool build(const ComplementParams& params, const ComplementSource& src);

    /// Free the arena and forget the index.  Safe to call at any time; today's path is then the only one.
    void release();

    bool active() const { return active_; }
    const ComplementReport& report() const { return report_; }

    /// The one line the engine prints: total, resident, complement, pinned, and the pin request's result.
    std::string report_line() const;

    // ---- the two accessors the miss path uses; nothing else ------------------------------------------------
    /// The arena bytes of a non-resident (layer, expert), in slot layout.  Null when the arm is off, the pair is
    /// resident or absent, or the pair is out of range.
    const void* blob(int layer, int expert) const;
    /// The length of blob(), or 0 where blob() is null.
    std::size_t bytes(int layer, int expert) const;

    // ---- hint-only read-ahead -------------------------------------------------------------------------------
    /// Ask the OS for one predicted miss's arena span.  Copies nothing.  False when there is no span to ask for,
    /// which is a refusal, not an error.
    bool hint(int layer, int expert) const;
    /// hint() over pairs[layer, expert] interleaved.  Returns how many were delivered.
    int hint_many(const int* pairs, int n) const;

    // ---- counters, for the test and the one trace line ------------------------------------------------------
    std::uint64_t copies() const { return copies_; }        ///< bytes moved by a hint: always 0
    std::uint64_t hints() const { return hints_; }          ///< delivered hints
    std::uint64_t file_reads() const { return file_reads_; }  ///< fill reads: one per non-resident pair

private:
    static constexpr std::uint64_t kNoEntry = ~std::uint64_t(0);

    std::uint64_t index_of(int layer, int expert) const;

    std::uint8_t* arena_ = nullptr;
    std::size_t arena_bytes_ = 0;
    std::vector<std::uint64_t> offset_;   // layer * experts + expert -> arena offset, or kNoEntry
    std::vector<std::uint32_t> len_;      // layer * experts + expert -> slot bytes, or 0
    int layers_ = 0;
    int experts_ = 0;
    ComplementReport report_;
    HintFn hint_;
    bool active_ = false;
    std::uint64_t copies_ = 0;
    mutable std::uint64_t hints_ = 0;
    std::uint64_t file_reads_ = 0;
};

}  // namespace hyper::qwen4::host

#endif  // HYPER_QWEN4_CACHE_HOST_EXPERT_COMPLEMENT_HPP
