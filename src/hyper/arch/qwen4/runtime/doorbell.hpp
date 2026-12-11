// src/hyper/arch/qwen4/runtime/doorbell.hpp - the router doorbell: mapped pinned router output and a bounded wait.
//
// Why this exists.  Our decode path waits on a host event once a MoE layer (moe()'s fence over ev_) so it can read
// the router's scores and the experts' input.  That is forty event synchronisations a token.  The reference never takes
// one: its router launch writes its picks and weights into mapped pinned memory and raises a sense word, and the
// host reads them by polling that word ("THE DOORBELL"; elementwise.cu doorbell_publish_kernel /
// doorbell_wait_kernel).  The q4lite form reaches the same
// shape the cheap way, one sync and one int per token (the plan record, D1).
//
// What this engine takes from them: the structure (a mapped pinned block published by the router launch, a sense
// word after a system fence) and a bounded wait that gives up into the existing copy2 + ev_ path.  It takes no
// constant from either: the block is sized by this engine's own n_expert_/n_embd_ and the row cap below.
//
// This header is deliberately free of CUDA types.  The state machine, the flag parse and the bounded poll are
// plain host code so tests/engines/qwen4/host/doorbell_test.cpp can pin them without a card.  The allocation and
// the kernels live in doorbell.cu.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hyper::doorbell {

// The doorbell is the default: the fast path runs unasked.  HYPER_QWEN4_DOORBELL=0 (or off/no) is the control arm
// and leaves the engine on the copy2 + ev_ path it always ran, byte-identical.  Read once at load.
inline bool parse_armed(const char* value) {
    if (value == nullptr || value[0] == '\0') return true;
    return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0);
}

// The largest router call the mapped block publishes for.  A decode step carries at most Options::batch + 1 rows
// (kMaxRows is that bound); a larger call, a prompt chunk, keeps the streaming copy2 because the mapped block is
// sized once for this cap and a prompt batch would need megabytes of mapped pinned memory.
constexpr int kMaxRows = 16;

// The bounded wait, in poll iterations, on both ends.  The device spins this many reads of the host's consumed word
// before it writes its give-up word and publishes nothing; the host spins this many reads of the device's ready
// word before it stops trusting the doorbell and falls back to the event.  A publication that needs a wait at all
// is already late (the host consumes before the next layer rings), so the bound only has to outlast a scheduling
// hiccup: 65536 relaxes are well under a millisecond on the reference rig.
constexpr unsigned kSpinBound = 1u << 16;

// HYPER_QWEN4_DOORBELL_BOUND=<n>: the host poll's cut arm (the 2026-12-11 A/B: bell_bound 32 of 73 polled
// fences exhausted the bound and then took the same event fallback, so the full spin was pure wait).  Exact
// digits 0..kSpinBound only: 0 keeps the closing read and falls back at once, a smaller value reaches that
// same single ev_ fallback sooner.  Unset or empty is kSpinBound, today's poll statement for statement; junk
// and a value above kSpinBound are refused by name and keep kSpinBound - this arm only cuts the bound, it
// never raises it.  Read once, at the first engaged fence.
inline constexpr const char* kEnvSpinBound = "HYPER_QWEN4_DOORBELL_BOUND";

struct SpinBoundDecision {
    unsigned bound = kSpinBound;
    const char* refusal = nullptr;
};

inline SpinBoundDecision parse_spin_bound(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return {};
    unsigned n = 0;
    bool over = false;
    for (const char* p = value; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9')
            return {kSpinBound, "HYPER_QWEN4_DOORBELL_BOUND is refused: an exact poll count 0..65536 "
                                "(unset keeps 65536)"};
        if (n > kSpinBound)
            over = true;   // past the bound already: keep checking digits, never multiply unbounded
        else
            n = n * 10u + (unsigned) (*p - '0');
    }
    if (over || n > kSpinBound)
        return {kSpinBound, "HYPER_QWEN4_DOORBELL_BOUND is refused: above 65536 polls; this arm only cuts "
                            "today's bound, never raises it"};
    return {n, nullptr};
}

inline unsigned spin_bound() noexcept {
    static const unsigned bound = [] {
        const SpinBoundDecision d = parse_spin_bound(std::getenv(kEnvSpinBound));
        if (d.refusal != nullptr)
            std::fprintf(stderr, "hyper: qwen4 doorbell: %s; keeping %u polls\n", d.refusal, d.bound);
        return d.bound;
    }();
    return bound;
}

// The device's bound, deliberately smaller.  A device read of a mapped host word crosses PCIe (about a microsecond),
// so a long spin here is a visible stall on the compute stream; the only case it waits at all is the host's own
// fallback, which acks the word before it returns.  1024 reads is a few milliseconds at worst and normally zero.
constexpr unsigned kDeviceSpinBound = 1u << 10;

// Host-side accounting for one engine.  Kept apart from the CUDA block so a test can drive it directly.
struct State {
    bool armed = false;         ///< the doorbell is on (unset or any word but 0/off/no) and a mapped block exists
    unsigned step = 0;          ///< publications rung since load
    unsigned consumed = 0;      ///< the last step the host has read or discarded
    unsigned giveups = 0;       ///< bounded waits that gave up (the fallback path ran)
};

// The mapped pinned block.  Host pointers are what the CPU reads and writes; device pointers are the same bytes as
// the card sees them.  rl/x are the router's scores and the experts' input.  sense/ready/giveup are the three words
// of the protocol: the host writes consumed (sense), the device writes ready and giveup.
struct Block {
    void* h_rl = nullptr;         ///< rows * n_expert floats
    void* h_x = nullptr;          ///< rows * n_embd floats
    void* d_rl = nullptr;
    void* d_x = nullptr;
    uint32_t* h_sense = nullptr;  ///< host: consumed step (the device waits on this)
    uint32_t* h_ready = nullptr;  ///< device: published step (the host waits on this)
    uint32_t* h_giveup = nullptr; ///< device: 1 when its bounded wait gave up
    void* d_sense = nullptr;
    void* d_ready = nullptr;
    void* d_giveup = nullptr;
    // The fused router's picks (experts/router_fused.cu): rows * top_k expert ids and the weights the softmax
    // gave them.  They are the same mapped block and the same ready word; only when create() is asked for a
    // top_k (kMaxRows rows of them) are they allocated.  A publication without them (the copy path) ignores
    // them, and a caller that never arms the fused router never touches them.
    int32_t* h_idx = nullptr;
    int32_t* d_idx = nullptr;
    float* h_w = nullptr;
    float* d_w = nullptr;
    uint32_t* h_fb = nullptr;   ///< device sets 1 when a probability was not finite: the host runs route()
    uint32_t* d_fb = nullptr;
    int rows = 0;
    int n_expert = 0;
    int n_embd = 0;
    int top_k = 0;   ///< 0: no fused router regions
    bool ok = false;
};

// True when a call of n rows should publish instead of copy2.  A block pass and any call above the cap do not:
// they are not a decode step, and their bytes do not fit the block.
inline bool engaged(const State& s, const Block& b, int n) {
    return s.armed && b.ok && n > 0 && n <= kMaxRows && n <= b.rows;
}

// The full selection the engine uses.  Kept here, not inline in moe.cpp, so the test can pin every arm it turns
// down: flag off, a block pass, a recorded (captured) launch whose `want` would be baked, and a call above the
// cap.  Each of those keeps copy2 + ev_, byte for byte.
//
// A router read-ahead (prefetch_k > 0, the pool's next layer) no longer turns publication down
// (2026-12-10 latency audit): with the pool armed prefetch_k was 8 on every layer, so the doorbell and
// the fused router never ran at all and every layer paid lin + copy2 + ev_ fence.  The read-ahead copy
// is queued after the publication on the same stream, and moe()'s fence now also waits ev_ before
// pool_ahead() reads h_ahead_ (moe.cpp fence), which is the ordering the old gate existed to protect.
// prefetch_k stays in the signature so the call sites name it; the fence reads it itself.
inline bool should_publish(const State& s, const Block& b, int n, bool block_pass, bool recording, int prefetch_k) {
    (void) prefetch_k;
    return !block_pass && !recording && engaged(s, b, n);
}

// The host's bounded poll: true when the device has published `want`.  tick() runs between reads; the engine passes
// platform::cpu_relax().  A test passes its own, so no wall clock is involved.  Same budget as the device wait.
template <class Tick>
bool wait_ready(volatile uint32_t* word, uint32_t want, unsigned bound, Tick tick) {
    for (unsigned i = 0; i < bound; ++i) {
        if (*word == want) return true;
        tick();
    }
    return *word == want;
}

// Allocate the block once.  CUDA in doorbell.cu.  False (and the caller clears armed) when the card cannot map host
// memory or an allocation fails; every path then keeps copy2 + ev_.  A top_k above 0 also allocates the fused
// router's picks (rows * top_k ids and weights) and its fallback word; 0 leaves them null and the block is exactly
// the copy path's block.
bool create(Block& b, int rows, int n_expert, int n_embd, int top_k = 0);
void destroy(Block& b);

// Enqueue the publish on `stream`: a device-side bounded wait on the host's consumed word (want), then the scores
// and the input copied into the mapped block, a system fence, and ready = step.  If the wait gives up the kernel
// writes giveup and publishes nothing, so the host's own poll times out and takes the fallback.
void publish_router(Block& b, const void* d_rl, const void* d_x, int n, void* stream, uint32_t want, uint32_t step);

// ---------------------------------------------------------------------------------------------------------------
// The CPU expert rows' doorbell: a ring of pinned, device-mapped result slots, one release word a slot.
//
// A layer whose experts miss VRAM is computed on the host and its float rows have to reach the card.  Today
// they are copied out of a host buffer with a cudaMemcpyAsync a layer, and the host waits on an event: that is
// the 16.5 ms fence.  This ring is the other end of the same doorbell.  The CPU path writes its rows STRAIGHT
// into a mapped, page-locked slot (host_rows() at the layer's slot), so there is no staging copy; the host then
// rings that slot's word once with a release store (publish()); a one-block wait kernel on the consumer's
// stream polls the word and takes one system acquire fence when it sees it.  The card reads the same bytes the
// host wrote, with no event, no cudaMemcpy and no per-layer allocation.
//
// Visibility contract.  The host's release store is the publication: every row store before it is ordered ahead
// of it (C++ release, plus x86 store order for the mapped bytes).  The device's acquire is the
// __threadfence_system the wait kernel takes after it observes the word (rows_wait_kernel in doorbell.cu); it
// keeps the consumer's later reads from being hoisted above the observation.  So an observed word means the
// rows are visible.  The region is cudaHostAlloc'd with cudaHostAllocMapped, so the pages are locked before
// first use: on WDDM a pageable mapped read faults a page, which is a stall per row.
//
// HYPER_QWEN4_CPU_MAPPED=1 arms it.  Unset, 0, off or no keeps today's copy2 + ev_ path, byte for byte.  This
// half is CUDA-free so tests/engines/qwen4/host/doorbell_ring_test.cpp pins the protocol without a card; the
// allocation and the kernel live in doorbell.cu.
namespace cpu_rows {

// Off unless the word arms it.  The opposite default to the router doorbell above, because this one changes
// where the CPU path writes.  Default off: the mapped ring has no caller in the product path yet, so claiming
// it on would lie (doorbell_ring_test pins off); HYPER_QWEN4_CPU_MAPPED=1 arms it once wired.
inline bool parse_armed(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return false;
    return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0);
}

inline bool enabled() noexcept {
    static const bool on = parse_armed(std::getenv("HYPER_QWEN4_CPU_MAPPED"));
    return on;
}

// A slot a layer in flight.  The consumer waits on one layer before it reads it, so a decode step never has
// more than a couple unmatched; 16 leaves room without letting a stale slot's word alias a live one.
constexpr int kSlots = 16;

// The host's poll of a word, in iterations.  Only the tests take it: the engine's wait is the device kernel.
constexpr unsigned kSpinBound = 1u << 16;

// The device kernel's bound: 1 << 20 checks at 32 ns is about 33 ms, long enough for a layer's CPU rows to
// land under a scheduler hiccup, and finite so a lost word can never hang the card.  A give-up raises the
// slot's giveup word and returns without the fence, so the consumer sees it and takes its fallback.
constexpr unsigned kDeviceSpinBound = 1u << 20;

// __nanosleep between checks on a lane that has it (sm_70 and up); the guard is in the kernel.
constexpr unsigned kSleepNs = 32;

// One slot the ring holds.  h_rows/d_rows and the two words are aliases of the same pinned bytes, host and
// device.  row_bytes is rows * n_embd * sizeof(float), the layer's worth of CPU rows a slot carries.
struct Ring {
    void* h_rows = nullptr;        ///< host alias: kSlots * row_bytes of CPU expert rows
    void* d_rows = nullptr;        ///< device alias of the same bytes
    uint32_t* h_door = nullptr;    ///< host alias: one release word a slot (the layer's sequence number)
    uint32_t* d_door = nullptr;    ///< device alias of the words the wait kernel polls
    uint32_t* h_giveup = nullptr;  ///< host alias: one word a slot, the device sets 1 if its wait gave up
    uint32_t* d_giveup = nullptr;  ///< device alias of the give-up words
    int slots = 0;
    int rows = 0;                  ///< rows a slot carries (the call's tokens)
    int n_embd = 0;
    size_t row_bytes = 0;          ///< rows * n_embd * sizeof(float)
    bool ok = false;
};

// Host-side accounting for one engine, kept apart from the CUDA block so a test can drive it directly.
struct State {
    unsigned published = 0;  ///< release stores rung
    unsigned waits = 0;      ///< wait kernels launched
    unsigned skipped = 0;    ///< layers with no CPU entry (or a ring that could not be used): no launch
    unsigned timeouts = 0;   ///< host polls that gave up (diagnostic and test only)
};

// The bytes a slot's rows take.
inline size_t slot_bytes(int rows, int n_embd) noexcept {
    return (size_t) (rows > 0 ? rows : 0) * (size_t) (n_embd > 0 ? n_embd : 0) * sizeof(float);
}

// The slot a sequence number lands in.  A negative or zero slot count reads slot 0, never a fault.
inline int slot_of(uint32_t seq, int slots) noexcept { return slots > 0 ? (int) (seq % (uint32_t) slots) : 0; }

// The slot's rows, host end: the pointer the CPU expert path writes its `out` rows into.
inline float* host_rows(const Ring& r, int slot) noexcept {
    if (r.h_rows == nullptr || slot < 0 || slot >= r.slots) return nullptr;
    return (float*) ((char*) r.h_rows + (size_t) slot * r.row_bytes);
}

// The same rows, device end: what the consumer's kernels read.
inline void* device_rows(const Ring& r, int slot) noexcept {
    if (r.d_rows == nullptr || slot < 0 || slot >= r.slots) return nullptr;
    return (char*) r.d_rows + (size_t) slot * r.row_bytes;
}

// The slot's release word (host end) and its give-up word (both ends).
inline uint32_t* door_word(const Ring& r, int slot) noexcept {
    return r.h_door != nullptr && slot >= 0 && slot < r.slots ? r.h_door + slot : nullptr;
}
inline uint32_t* giveup_word(const Ring& r, int slot) noexcept {
    return r.h_giveup != nullptr && slot >= 0 && slot < r.slots ? r.h_giveup + slot : nullptr;
}

// The host's publication: one release store of the layer's sequence number.  Every row store before it is
// ordered ahead of it, which is the whole reason the device's later fence makes the rows visible.
inline void publish(uint32_t* door, uint32_t seq) noexcept {
    if (door != nullptr) std::atomic_ref<uint32_t>(*door).store(seq, std::memory_order_release);
}

// The matching load on the observing end (the host tests and the host side of a handoff).
inline uint32_t consume(const uint32_t* door) noexcept {
    return door != nullptr ? std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(door)).load(std::memory_order_acquire)
                           : 0u;
}

// The decision: a layer with no CPU entry needs no doorbell at all, so no kernel is launched for it.
inline bool needs_wait(int cpu_entries) noexcept { return cpu_entries > 0; }

// The host's bounded poll: true when `want` is observed, false after exactly `bound` reads.  `Tick` runs
// between reads (the engine passes platform::cpu_relax(); a test passes its own, so no wall clock is involved).
template <class Tick>
bool wait_word(const uint32_t* door, uint32_t want, unsigned bound, Tick tick) {
    for (unsigned i = 0; i < bound; ++i) {
        if (consume(door) == want) return true;
        tick();
    }
    return consume(door) == want;
}

// Allocate the ring once.  CUDA in doorbell.cu; it asserts the region is pinned and mapped before it is used.
// False (and the caller leaves the arm off) when the card cannot map host memory or an allocation fails.
bool create_ring(Ring& r, int slots, int rows, int n_embd);
void destroy_ring(Ring& r);

// Enqueue the layer's wait on `stream`: one block polls the slot's word until it carries `seq`, then takes one
// __threadfence_system.  A layer with no CPU entry is NOT launched at all: it returns false and counts a skip.
// `seq` is the publication the host already rung with publish(); the slot is slot_of(seq, r.slots).  A device
// give-up raises the slot's giveup word and returns without the fence; the caller falls back.
bool wait_layer(Ring& r, State& st, uint32_t seq, int cpu_entries, void* stream);

}  // namespace cpu_rows

}  // namespace hyper::doorbell
