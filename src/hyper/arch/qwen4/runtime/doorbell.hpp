// src/hyper/arch/qwen4/runtime/doorbell.hpp - the router doorbell: mapped pinned router output and a bounded wait.
//
// Why this exists.  Our decode path waits on a host event once a MoE layer (moe()'s fence over ev_) so it can read
// the router's scores and the experts' input.  That is forty event synchronisations a token.  Basalt never takes
// one: its router launch writes its picks and weights into mapped pinned memory and raises a sense word, and the
// host reads them by polling that word (artifacts/engines/basalt/src/src/models/qwen4exp/decode/layer.cpp,
// "THE DOORBELL"; elementwise.cu doorbell_publish_kernel / doorbell_wait_kernel).  Strata q4lite reaches the same
// shape the cheap way, one sync and one int per token (RAW/plan/qwen4-basalt-q4lite-2026-12-09/PLAN.md D1).
//
// What this engine takes from them: the structure (a mapped pinned block published by the router launch, a sense
// word after a system fence) and a bounded wait that gives up into the existing copy2 + ev_ path.  It takes no
// constant from either: the block is sized by this engine's own n_expert_/n_embd_ and the row cap below.
//
// This header is deliberately free of CUDA types.  The state machine, the flag parse and the bounded poll are
// plain host code so tests/engines/qwen4/host/doorbell_test.cpp can pin them without a card.  The allocation and
// the kernels live in doorbell.cu.
#pragma once

#include <cstddef>
#include <cstdint>

namespace hyper::doorbell {

// HYPER_QWEN4_DOORBELL=1 arms the doorbell.  Read once at load.  Any other value, and unset, leaves the engine on
// the copy2 + ev_ path it always ran, byte-identical (the A/B fallback arm).
inline bool parse_armed(const char* value) {
    if (value == nullptr) return false;
    char low[8];
    std::size_t n = 0;
    for (; value[n] != '\0' && n + 1 < sizeof low; ++n) {
        const char c = value[n];
        low[n] = (c >= 'A' && c <= 'Z') ? (char) (c - 'A' + 'a') : c;
    }
    low[n] = '\0';
    return low[0] == '1' && low[1] == '\0';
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

// The device's bound, deliberately smaller.  A device read of a mapped host word crosses PCIe (about a microsecond),
// so a long spin here is a visible stall on the compute stream; the only case it waits at all is the host's own
// fallback, which acks the word before it returns.  1024 reads is a few milliseconds at worst and normally zero.
constexpr unsigned kDeviceSpinBound = 1u << 10;

// Host-side accounting for one engine.  Kept apart from the CUDA block so a test can drive it directly.
struct State {
    bool armed = false;         ///< HYPER_QWEN4_DOORBELL=1 and a mapped block exists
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
    int rows = 0;
    int n_expert = 0;
    int n_embd = 0;
    bool ok = false;
};

// True when a call of n rows should publish instead of copy2.  A block pass and any call above the cap do not:
// they are not a decode step, and their bytes do not fit the block.
inline bool engaged(const State& s, const Block& b, int n) {
    return s.armed && b.ok && n > 0 && n <= kMaxRows && n <= b.rows;
}

// The full selection the engine uses.  Kept here, not inline in moe.cpp, so the test can pin every arm it turns
// down: flag off, a block pass, a recorded (captured) launch whose `want` would be baked, a layer with a read-ahead
// copy that only ev_ orders, and a call above the cap.  Each of those keeps copy2 + ev_, byte for byte.
inline bool should_publish(const State& s, const Block& b, int n, bool block_pass, bool recording, int prefetch_k) {
    return !block_pass && !recording && prefetch_k <= 0 && engaged(s, b, n);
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
// memory or an allocation fails; every path then keeps copy2 + ev_.
bool create(Block& b, int rows, int n_expert, int n_embd);
void destroy(Block& b);

// Enqueue the publish on `stream`: a device-side bounded wait on the host's consumed word (want), then the scores
// and the input copied into the mapped block, a system fence, and ready = step.  If the wait gives up the kernel
// writes giveup and publishes nothing, so the host's own poll times out and takes the fallback.
void publish_router(Block& b, const void* d_rl, const void* d_x, int n, void* stream, uint32_t want, uint32_t step);

}  // namespace hyper::doorbell
