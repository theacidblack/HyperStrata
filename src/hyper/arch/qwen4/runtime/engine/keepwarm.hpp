// src/hyper/arch/qwen4/runtime/engine/keepwarm.hpp - the idle keep-warm of the Qwen4 engine.
//
// WHY.  A request sent straight after the load prefill runs at full speed; the same request sent
// after the server sat idle for about ten seconds spends its first six or seven seconds at 0 t/s.
// That is the shape of the Windows display driver model demoting a process's VRAM allocations while
// it is idle, and the first request paying to re-commit them.  Nothing in this engine drops its own
// VRAM: the code that trims the working set (drop_pages(), drop_images(), lock_outside() in
// experts/residency.cpp and load.cpp) touches host pages only, and to give host RAM back, never the
// card.  So the fix belongs on the card's side: while the engine is idle, touch one page of each
// resident allocation often enough that the driver never counts it cold.
//
// WHAT IT IS.  One background thread, started by load().  It asks a gate every kPollMs; the gate
// opens only when the engine's own compute has been quiet for kIdleMs and the compute stream has
// no work queued.  The rules live here, inline, so a host test can drive them with no card; the
// thread and its CUDA calls live in runtime/engine.cpp, the one compiled file this change may
// touch (BUILD.txt and engine.hpp belong to other work this tree cannot edit).
//
// WHAT IT IS NOT.  No copy into VRAM, no allocation, no free, no write of any kind: every wake reads
// back one page of each allocation into a pinned host buffer and drops it.  Answers cannot change,
// because nothing the model reads is written.  With HYPER_QWEN4_KEEPWARM=0 no thread is created and
// no wake runs.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hyper::keepwarm {

/// The idle interval: the engine must have computed nothing for this long before a wake.
inline constexpr std::int64_t kIdleMs = 3000;
/// How often the thread asks the gate.  A request's first matmul closes the gate within this.
inline constexpr std::int64_t kPollMs = 500;
/// The most bytes one wake reads back, across every region together.
inline constexpr std::size_t kTouchMib = 4;
/// Bytes read back from one region: one page, which is what marks the allocation recently used.
inline constexpr std::size_t kTouchPage = 4096;
/// The most regions one wake touches, so the list is bounded by construction.
inline constexpr std::size_t kMaxRegions = 96;

enum class Flag { kOn, kOff };

/// HYPER_QWEN4_KEEPWARM: absent is ON, exactly "0" is OFF, anything else is ON.  Read once, at load.
inline Flag flag_from_env(const char* value) {
    if (value == nullptr) return Flag::kOn;
    if (value[0] == '0' && value[1] == '\0') return Flag::kOff;
    return Flag::kOn;
}

/// One resident allocation, as the load left it: a device address and its bytes.
struct Region {
    std::uint64_t base = 0;
    std::size_t bytes = 0;
};

/// One wake's work, decided before any CUDA call so the bound is testable without a card.
struct Plan {
    std::size_t count = 0;   ///< regions touched, at most kMaxRegions
    std::size_t bytes = 0;   ///< bytes read back, at most kTouchMib MiB
};

/// The bounded touch list for `n_regions` allocations of `region_bytes` each, one page a region.
inline Plan plan_regions(std::size_t n_regions, std::size_t region_bytes) {
    Plan p;
    const std::size_t per = region_bytes < kTouchPage ? region_bytes : kTouchPage;
    if (per == 0) return p;
    std::size_t n = n_regions < kMaxRegions ? n_regions : kMaxRegions;
    const std::size_t cap = kTouchMib << 20;
    if (n * per > cap) n = cap / per;
    p.count = n;
    p.bytes = n * per;
    return p;
}

/// The gate.  True only when no work is queued on the compute stream and the engine's last compute
/// is at least kIdleMs behind now.  `last_compute_ns` 0 means "never computed", which is idle.
inline bool wake_due(std::int64_t now_ns, std::int64_t last_compute_ns, bool stream_busy) {
    if (stream_busy) return false;
    if (last_compute_ns <= 0) return true;   // nothing computed yet: idle since the load
    return now_ns - last_compute_ns >= kIdleMs * 1000000;
}

/// The engine computed (one matmul).  A relaxed store: a hint for the gate, never a barrier.
/// Nothing is stored when the flag is off, so the off arm adds no memory traffic.
void note_compute();

/// Start the thread for `engine`.  `compute_stream` is the engine's compute stream, asked whether it
/// has work; `device` is set on the thread before any CUDA call.  False (with a line naming why) when
/// the flag is off, the regions are empty, one keeper already runs, or the thread could not be made.
/// Never throws.
bool start(void* engine, const std::vector<Region>& regions, void* compute_stream, int device);

/// Stop the thread for `engine` and join it.  A no-op when it is not running.
void stop(void* engine);

}  // namespace hyper::keepwarm
