// src/hyper/arch/qwen4/runtime/engine/experts.cpp - the expert scheduler glue of the Qwen4 engine, split out of engine.cpp.
#include "runtime/engine.hpp"
#include "runtime/draft_sync.hpp"
#include "runtime/env_policy.hpp"
#include "runtime/net_load/report.hpp"
#include "runtime/halves_policy.hpp"
#include "runtime/read_policy.hpp"
#include "runtime/router_ahead.hpp"
#include "runtime/net_load/policy.hpp"
#include "experts/stage_copy.hpp"
#include "experts/stage_plan.hpp"
#include "experts/moe_group.hpp"
#include "experts/qwen4_row_table.hpp"
#include "experts/brain/heat_map.hpp"

#include "vision/vision_registry.hpp"
#include "kernels/mmq/mmq.hpp"
#include "qwen4.hpp"
#include "model/qwen4_profile.hpp"
#include "runtime/runtime.hpp"
#include "kernels/misc/kernels.hpp"
#include "runtime/batch_rows.hpp"
#include "runtime/family_split.hpp"
#include "runtime/hold_quota.hpp"
#include "runtime/tail_policy.hpp"
#include "runtime/window_budget.hpp"
#include "kernels/native/native_mmvq.hpp"
#include "platform/memory.hpp"
#include "platform/utf8_path.hpp"

#include "ggml.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <platform/cpu_relax.hpp>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

#ifdef __linux__
#include <sched.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <immintrin.h>
#include <psapi.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#endif

namespace hyper {

static_assert(kMaxUsed == kQwen4MaxUsed, "runtime.hpp kMaxUsed must equal the shape reader's kQwen4MaxUsed");


// One expert on its way into the cache.  The engine's thread asks, the follower copies and sends, and the engine's
// thread gives it the slot once the upload has arrived.
struct Engine::Swap {
    enum { kFree, kAsked, kSent, kReserved };
    std::atomic<int> at{kFree};
    int il = 0, e = 0;
    uint8_t* slot = nullptr;       // where it goes in VRAM: the slot of the expert it replaces
    bool adds = false;             // the slot was empty (grow_cache()): the cache holds one more
    cudaEvent_t done = nullptr;    // marks its upload
    int32_t from = -1;             // the pool_ slot it is copied from, held (pool_pin_) until it has arrived
    bool mapped = true;            // else read from the files
    int64_t takes = -1;            // the expert (layer * n_expert + expert) given its place in kept_, or -1
    int64_t gets = -1;             // the expert given `from` once it has arrived, or -1
    int pin = -1;                  // R04: its entry in prefetch_pin_/prefetch_st_, or -1 for the old path
    bool ahead = false;            // R04: a predicted expert, so its copy may take a pool entry
    double sched_start = -1.0;     // HYPER_SCHEDULE=1: the planner's start for it; -1 when the arm is off
};

namespace {

// The profile's hot term is a uint16 scaled by kHotScale; hot above 65535/16 saturates.
constexpr double kHotScale = 16.0;

// The RAM the OS says it can give out now.  0 means it did not answer: the runtime
// rebalance then leaves the pool as it is rather than act on a guess.  This is the
// same reading load() sizes the auto pool from, kept local because that helper is
// private to load.cpp.
size_t free_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (size_t) ms.ullAvailPhys : 0;
#else
    const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? (size_t) pages * (size_t) page : 0;
#endif
}

// HYPER_QWEN4_ROUTER_CACHE=1 (exact `1` only, DEFAULT OFF - reverted 2026-12-11: on = word salad on
// the real RTS prompt in same-binary bisect, brain exonerated; the short-prompt t/s win was loop-text
// draft acceptance).  Read once in this file's own spelling (moe.cpp's router_cache_arm() mirrors it).  On: start_swaps()
// also starts the two host-read lanes below and the follower runs follow_loop_lanes() instead of
// follow_loop().  Off: no lane thread, no lane buffer, and the follower is the single thread.
bool router_cache_armed() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_ROUTER_CACHE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// HYPER_QWEN4_ROUTER_LANES=0: ask at pick time (router cache) but copy through today's single
// follower instead of the two host-read lanes (bisect control added 2026-12-11: router-on output
// degraded with lanes; this separates the ask from the lane follower).  Unset: lanes follow the
// router arm as before.
bool router_lanes_armed() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_ROUTER_LANES");
        return router_cache_armed() && !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

// Experts [e0, e1) of L in the mapped file, to f(start, bytes): their gates and ups (one span where the file keeps
// an expert's two in one tensor), and their downs.
template <class F> void expert_bytes(const Layer& L, int e0, int e1, F&& f) {
    const size_t n = (size_t) (e1 - e0);
    f(L.exp_gate + (size_t) e0 * L.gu_stride, n * L.gu_stride);
    if (L.gu_stride == L.gu_bytes) f(L.exp_up + (size_t) e0 * L.u_stride, n * L.u_stride);
    f(L.exp_down + (size_t) e0 * L.d_bytes, n * L.d_bytes);
}

// HYPER_QWEN4_CPU_PREWARM=1 exact only, OFF by default (reverted with router cache 2026-12-11; it only
// enqueues from router_cache_ask, so it rides that arm's verdict): CPU+PCIe+NVMe overlap - fault an expert's
// mapped pages on a dedicated thread while the follower copies the same expert, so the follower's
// mapping memcpy finds the faults already paid.
bool cpu_prewarm_armed() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_CPU_PREWARM");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// One volatile byte a page (4096: pool.cpp touch_pages' stride, and the PLE pf_worker touch_page
// idiom in ple/prefetch/qwen4_ple_prefetch.cpp): the read faults the page in on THIS thread.  Read
// only: it writes nothing, into no buffer and no slot.
void cpu_prewarm_touch_span(const uint8_t* p, size_t n) {
    volatile uint8_t seen = 0;
    for (size_t at = 0; at < n; at += 4096) seen = (uint8_t) (seen + p[at]);
    if (n > 0) seen = (uint8_t) (seen + p[n - 1]);   // its last page, when it starts in one
}

// HYPER_QWEN4_ROUTER_CACHE capture legality (live crash 2026-12-11: prefill completes, then the first decode
// reports "native MMVQ launch: operation failed due to a previous error during capture" / a gdn_project_qkv_z
// 901): the slot-overwrite guard at the three upload sites records its event on st_ from the follower thread,
// but st_ is the stream the engine thread captures whole graphs on (graphs.cpp record(), ThreadLocal mode).
// Pushing any operation onto a capturing stream invalidates the capture (901), and the next launch inside
// that capture takes the error. Waiting on the capture_open_ flag alone did not close it: a follower can
// load false, the engine thread then sets the flag and begins the capture, and the follower's record still
// lands mid-capture (the TOCTOU that survived the flag+status-query version, wave3). So check-and-record is
// made atomic against BeginCapture under capture_m_ (engine.hpp): record() holds it only across set+begin
// and across each clear after EndCapture, this helper holds it across check+record, and neither side holds
// it across capture work - a capture's work never waits on the follower (moe_card_pre and friends launch
// only; moe() takes swap_m_ inside work), so the spin ends and capture_m_ stays a leaf lock. The cheap flag
// spin runs outside the lock first so a capture in progress costs the follower yields, not lock contention.
// The guard's ordering (record on st_, the copy stream waits it) is unchanged once the stream is free again.
// Arm off: the guard event is null, no site reaches here.
cudaError_t record_swap_guard(cudaStream_t st, const std::atomic<bool>& capture_open, std::mutex& capture_m,
                              cudaEvent_t ev) {
    while (capture_open.load(std::memory_order_acquire)) std::this_thread::yield();
    for (;;) {
        {
            std::lock_guard<std::mutex> cap(capture_m);
            if (!capture_open.load(std::memory_order_acquire)) return cudaEventRecord(ev, st);
        }
        while (capture_open.load(std::memory_order_acquire)) std::this_thread::yield();
    }
}

// Pin-reuse wait for follower/lane threads: cudaEventSynchronize is a synchronizing call and is
// prohibited from ANY thread while a ThreadLocal capture is open (901 invalidates the graph; the
// error then surfaces later at an unrelated launch). cudaEventQuery is a non-blocking status read
// and is legal during capture and from foreign threads, so spin on it instead.
cudaError_t wait_event_polite(cudaEvent_t ev) {
    for (;;) {
        const cudaError_t q = cudaEventQuery(ev);
        if (q == cudaSuccess || q != cudaErrorNotReady) return q;
        std::this_thread::yield();
    }
}
}  // namespace

// HYPER_QWEN4_ROUTER_CACHE lanes: what each lane really copied this request, added at the copy site in
// lane_loop() and taken and cleared by the per-request line in residency.cpp, which declares these extern the way
// it already declares moe.cpp's overlap book.  An ask is not a copy: a refused or deduped ask moves nothing, and
// the ask counters pool.cpp keeps (router_ram_copies_/router_nvme_copies_) count grants, so this is the byte
// truth the blueprint's "lane MiB/s from counters" is read from.  File statics rather than Engine members because
// engine.hpp is another change's file this session.  The nanos are that lane's own copy time, so bytes / nanos is
// that lane's rate; the two lanes' times overlap, so the two rates are per lane and never summed.
std::atomic<unsigned long long> g_lane_copy_bytes[2] = {0, 0};   // [0] RAM lane (pool_ slot), [1] NVMe lane
std::atomic<unsigned long long> g_lane_copy_nanos[2] = {0, 0};   // steady_clock ns that lane spent on its copies

namespace {
// HYPER_POLICY_STATS=1, the request line's own arm (residency.cpp reads the same word): the lane counters exist
// only for that line, so with the arm off a copy pays one cached bool read and reads no clock and adds nothing -
// the instrument is free, which is what the workspace rule asks of every timer.
bool lane_stats_armed() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_POLICY_STATS");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
}  // namespace

namespace net_load {
// runtime/net_load/balancer.cpp: one bounded step of the auto RAM pool (see there).
unsigned long long step_ram_pool_mib(unsigned long long current_mib, unsigned long long ram_free_mib,
                                     unsigned long long margin_mib, unsigned long long floor_mib,
                                     unsigned long long total_mib, unsigned long long step_mib);
}  // namespace net_load

// The auto RAM expert pool is sized once at load.  The host is not a constant, so every
// HYPER_RAM_REBALANCE tokens (default 256, 0 off) the engine re-reads free RAM and asks
// balancer.cpp for one bounded step of a new budget.  The budget is the whole pool: the
// private slots (pool_) plus kept_, the experts the process keeps mapped.  Shrinking
// lowers the budget and lets rekeep() drop the coldest rated experts; growing raises it
// and rekeep() re-admits from the same rating, through the read threads it already uses.
// No copy path is added, and the PLE table is never a candidate: it is not in kept_,
// not in pool_, and holds no slot.
// A pool the operator sized by hand is left alone: only an auto pool carries a plan
// size in policy_ram_pool_mib_, which load() settles into Options::ram_experts_mib.
void Engine::settle_swaps() {
    const auto rebalance = [this] {
        if (!pool_ || policy_ram_pool_mib_ <= 0 || opt_.ram_experts_mib < 0) return;
        if (freeze_experts_) return;   // a frozen answer's expert split stays as it was
        static const long long every = [] {
            const char* v = std::getenv("HYPER_RAM_REBALANCE");
            return v ? std::atoll(v) : 256LL;
        }();
        if (every <= 0) return;
        // stats_.tokens is the run's written-token clock, so the check is one per interval
        // and not one per call: a bucket change is the turn the interval came round.
        static thread_local std::unordered_map<const Engine*, long long> bucket_of;
        const long long bucket = stats_.tokens / every;
        auto it = bucket_of.find(this);
        if (it == bucket_of.end()) {   // first sight: keep the load-time sizing until one full interval
            bucket_of.emplace(this, bucket);
            return;
        }
        if (it->second == bucket) return;
        it->second = bucket;

        const size_t free_b = free_ram_bytes();
        if (free_b == 0) return;
        long long margin = 1024;   // the balancer's default; the floor is 512
        if (const char* m = std::getenv("HYPER_RAM_MARGIN_MIB")) {
            const long long v = std::atoll(m);
            margin = v >= 512 ? v : 1024;
        }
        // One full routed working set is the floor: every MoE layer's n_used experts.  The
        // pool's own private slots are also a floor, since a budget below them cannot be
        // applied without reallocating the slots (a header-sized change, named in the report).
        unsigned long long working_set = 0, outside = 0;
        for (const Layer& L : layers_) {
            if (!L.moe) continue;
            const unsigned long long bytes = (unsigned long long) (L.gu2() + L.d_bytes);
            working_set += (unsigned long long) n_used_ * bytes;
            for (int e = 0; e < n_expert_; ++e)
                if (!L.slot[(size_t) e]) outside += bytes;
        }
        const unsigned long long mib = 1ull << 20;
        const unsigned long long floor_mib =
            std::max<unsigned long long>(working_set >> 20, ((unsigned long long) pool_bytes_ + mib - 1) / mib);
        unsigned long long current = (unsigned long long) opt_.ram_experts_mib;
        const unsigned long long total_mib = outside >> 20;
        // A budget above every expert outside VRAM holds nothing extra: the plan may
        // have sized for bytes the card has since taken.  Correct it at once; the held
        // set does not change, so this is not a cache move.
        const unsigned long long cap = std::max<unsigned long long>(total_mib, floor_mib);
        if (current > cap) current = cap;
        // One step a check, a sixteenth of the pool, clamped so a small pool still moves and
        // a large one cannot jump: the cache's contents are what is being changed.
        unsigned long long step = current / 16ull;
        if (step < 32) step = 32;
        if (step > 256) step = 256;
        const unsigned long long next = net_load::step_ram_pool_mib(
            current, (unsigned long long) free_b >> 20, (unsigned long long) margin, floor_mib, total_mib, step);
        if (current != (unsigned long long) opt_.ram_experts_mib) opt_.ram_experts_mib = (int64_t) current;
        if (next == current) return;
        opt_.ram_experts_mib = (int64_t) next;
        // The existing admission: ram_keep() ranks what the budget can hold and rekeep()
        // drops the rest and reads the new ones through the read threads.  No copy path.
        rekeep();
        std::fprintf(stderr,
                     "hyper: ram rebalance: %llu to %llu MiB of experts (free %llu MiB, margin %lld MiB, floor "
                     "%llu MiB)\n",
                     current, next, (unsigned long long) free_b >> 20, margin, floor_mib);
    };
    rebalance();

// Every expert on its way into the cache arrives and takes its slot.
//
// The settle is owed only for copies that are really on their way.  The table is scanned for a non-free entry
// first: a call that asked nothing pays the scan and no device wait at all, where this used to drain the swap
// stream and every prefetch stream on every call - once a token on the recorded decode path (graphs.cpp calls
// this before a replay).  When a copy did go out, each live one is joined on its own event, in table order, so
// the fixed-order arrival discipline is the one the follower published in and does not depend on which event
// fires first.  A failed copy leaves its entry non-free, so it still counts as live and the throw stays.
    int live = 0;
    for (int j = 0; j < n_swap_; ++j)
        if (swap_[(size_t) j]->at.load() != Swap::kFree) ++live;
    if (live == 0) return;
    const auto failed = [&] {
        std::lock_guard<std::mutex> l(swap_m_);
        return !swap_error_.empty();
    };
    for (int j = 0; j < n_swap_; ++j)
        while (swap_[(size_t) j]->at.load() == Swap::kAsked && !failed()) std::this_thread::yield();
    if (failed()) throw std::runtime_error("expert upload: " + swap_error_);
    // R04: a predicted copy records its done event on its own prefetch stream, so this one wait covers both
    // paths.  The wait is what makes the slot safe to unmap in a shrink or a resize: a slot a copy is still
    // writing must not move.  After it every sent entry is claimable by follow(0) below.
    //
    // A copy the last token asked for has nearly always landed by the time this runs, so the event is asked
    // first and blocked on only when it is really still on its way.  A satisfied event costs a query; the
    // blocking call it replaces is a driver round trip on the engine's thread, once an entry, every token.
    // The sweep still walks the table in order, so the fixed-order arrival discipline does not move.
    for (int j = 0; j < n_swap_; ++j) {
        const Swap& s = *swap_[(size_t) j];
        if (s.at.load() != Swap::kSent) continue;
        if (cudaEventQuery(s.done) == cudaSuccess) continue;
        ck(cudaEventSynchronize(s.done), "expert upload");
    }
    follow(0);
}

uint64_t Engine::profile_sum() const {
    uint64_t h = 1469598103934665603ull;   // FNV-1a
    const auto mix = [&h](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    for (size_t i = 0; i < use_.size(); ++i) {
        const int64_t p = i < prior_.size() ? prior_[i] : 0;
        mix((uint64_t) std::max<int64_t>(0, p + use_[i]));
    }
    for (size_t i = 0; i < recent_.size(); ++i)
        mix((uint64_t) std::lround(std::max(0.0, (double) recent_[i]) * kHotScale));
    return h;
}

// Uncapped swap bookkeeping (owner law 2026-12-11: no entry depth is a throttle).  Acquisition
// scans for a kFree entry and CASes it to kReserved - the caller fills the fields and publishes
// kAsked, the only state the follower acts on, so a reserved entry is invisible to it - and when
// none is free it appends one.  Each entry is its own heap object, so a Swap* the follower or a
// lane holds stays valid across growth, and claim_swap() returns the entry to the free list
// (kFree).  An ask refuses only for a physical reason at its own site (no victim slot, a margin,
// recording), never for entry shortage: this never returns nullptr for a count reason, and a CUDA
// event failure on growth throws through ck(), as at load.  Callers hold swap_m_ (the _locked
// form) or take it here (swap_acquire()); growth appends under it, as the follower's scans assume.
void Engine::swap_grow_to_locked(int n) {
    while ((int) swap_.size() < n) {
        auto np = std::make_unique<Swap>();
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        np->done = ev;
        swap_.push_back(std::move(np));
    }
    n_swap_.store((int) swap_.size(), std::memory_order_release);
}

Engine::Swap* Engine::swap_acquire_locked() {
    for (const auto& e : swap_) {
        Swap* s = e.get();
        int want = Swap::kFree;
        if (s->at.compare_exchange_strong(want, Swap::kReserved, std::memory_order_acq_rel))
            return s;
    }
    swap_grow_to_locked((int) swap_.size() + 1);
    Swap* s = swap_.back().get();
    s->at.store(Swap::kReserved, std::memory_order_release);
    return s;
}

Engine::Swap* Engine::swap_acquire() {
    std::lock_guard<std::mutex> l(swap_m_);
    return swap_acquire_locked();
}

// The thread and the stream that bring experts into the cache while an answer is written (follow()).
void Engine::start_swaps() {
    if (!swap_.empty()) {
        // A second load()/resize on this Engine: slot_max_ only grows (fill_expert_cache()), so the pins the
        // first start_swaps() sized can be too small for a larger expert.  Drain first - no kAsked left for
        // the follower, no lane reading, every copy stream and pin event waited out (resize_card_cache()'s
        // settle) - then reallocate every pin that exists to the new slot_max_.  This thread is the only
        // asker, and it is busy here, so no new ask can land between the drain and the pointer swap;
        // swap_m_ is held across the swap so the follower cannot dispatch under it either.  A second load
        // whose slot_max_ did not grow past the pins' capacity returns exactly as before, apart from the
        // table floor below: entries only append (pointer-stable), so preallocating to a larger floor
        // from the new load moves nothing the follower holds.
        if (slot_max_ <= swap_pin_bytes_) {
            const int floor_n = std::max(1, opt_.expert_swaps < 0 ? kSwapPins : opt_.expert_swaps);
            std::lock_guard<std::mutex> l(swap_m_);
            swap_grow_to_locked(floor_n);
            return;
        }
        const auto failed = [&] {
            std::lock_guard<std::mutex> l(swap_m_);
            return !swap_error_.empty();
        };
        for (int j = 0; j < n_swap_; ++j)   // one that is asked for is the follower's, now or in a moment
            while (swap_[(size_t) j]->at.load() == Swap::kAsked && !failed()) std::this_thread::yield();
        if (failed()) throw std::runtime_error("expert upload: " + swap_error_);
        for (;;) {   // no lane may be reading into its pin while the pins move
            bool busy = false;
            {
                std::lock_guard<std::mutex> l(swap_m_);
                for (int lane = 0; lane < kFollowerLanes; ++lane) busy = busy || lane_state_[lane] != 0;
            }
            if (!busy) break;
            if (failed()) throw std::runtime_error("expert upload: " + swap_error_);
            std::this_thread::yield();
        }
        if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "second load pin resize");
        for (int k = 0; k < prefetch_slots_; ++k)
            if (prefetch_st_[k]) ck(cudaStreamSynchronize(cs(prefetch_st_[k])), "second load pin resize");
        for (int b = 0; b < kSwapPins; ++b)
            if (swap_pin_ev_[b])
                ck(cudaEventSynchronize((cudaEvent_t) swap_pin_ev_[b]), "second load pin resize");
        if (lanes_on_) {
            for (int lane = 0; lane < kFollowerLanes; ++lane)
                if (lane_ev_[lane])
                    ck(cudaEventSynchronize((cudaEvent_t) lane_ev_[lane]), "second load pin resize");
        }
        {
            std::lock_guard<std::mutex> l(swap_m_);
            for (int b = 0; b < kSwapPins; ++b) {
                if (swap_pin_[b]) hfree(swap_pin_[b]);
                swap_pin_[b] = nullptr;
                swap_pin_[b] = (uint8_t*) hmalloc(slot_max_, "pinned memory");
            }
            for (int lane = 0; lane < kFollowerLanes; ++lane) {
                if (lane_pin_[lane] == nullptr) continue;   // only pins the first start allocated move
                hfree(lane_pin_[lane]);
                lane_pin_[lane] = nullptr;
                lane_pin_[lane] = (uint8_t*) hmalloc(slot_max_, "pinned memory");
            }
            for (int k = 0; k < prefetch_slots_; ++k) {
                if (prefetch_pin_[k] == nullptr) continue;
                hfree(prefetch_pin_[k]);
                prefetch_pin_[k] = nullptr;
                prefetch_pin_[k] = (uint8_t*) hmalloc(slot_max_, "pinned memory");
            }
            if (prefetch_on_) {   // the book's byte bound follows its pins; no entry survives the drain
                for (int j = 0; j < n_swap_; ++j) swap_[(size_t) j]->pin = -1;
                prefetch_book_.resize(prefetch_slots_, slot_max_);
            }
            // The table follows the pins on a second load: reserve capacity for the new geometry's
            // experts (one entry per expert is the most the ask sites' coming_ dedup can hold at
            // once, so growth does not reallocate the vector under a scan; storage, not a bound -
            // growth past the reserve still appends under swap_m_) and preallocate the new floor.
            // Entries append only; the drain above waited every kAsked and lane read out.
            swap_.reserve(std::max(swap_.capacity(), layers_.size() * (size_t) n_expert_));
            swap_grow_to_locked(std::max(1, opt_.expert_swaps < 0 ? kSwapPins : opt_.expert_swaps));
            swap_pin_bytes_ = slot_max_;
        }
        return;
    }
    if (cached_ == 0) return;
    // --expert-swaps is a preallocation floor only (engine.hpp): the table grows past it in
    // swap_acquire_locked(), so no value of it caps experts in flight, and 0 (the seed entry only)
    // still starts the follower.  The floor is at least one entry, so the armed checks that read
    // n_swap_ > 0 stay true whenever the follower runs.  Capacity is reserved for one entry per
    // expert (the most copies the ask sites' coming_ dedup can hold at once) so growth does not
    // reallocate the vector under a scan; storage, not a bound.
    {
        const int floor_n = std::max(1, opt_.expert_swaps < 0 ? kSwapPins : opt_.expert_swaps);
        std::lock_guard<std::mutex> l(swap_m_);
        swap_.reserve(std::max<size_t>((size_t) floor_n, layers_.size() * (size_t) n_expert_));
        swap_grow_to_locked(floor_n);
    }
    cudaStream_t up = nullptr;
    ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
    swap_st_ = up;
    for (int b = 0; b < kSwapPins; ++b) {
        swap_pin_[b] = (uint8_t*) hmalloc(slot_max_, "pinned memory");
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        swap_pin_ev_[b] = ev;
    }
    // Slot-overwrite guard event, created unconditionally in start_swaps (arm-independent, audit C1): every
    // ask site hands a victim slot to the follower while queued compute may still read it, including the
    // window-ahead ask in decode.cpp, which stores kAsked under every arm combination.  Ordering all three
    // upload sites on one guard event costs one event record per upload and changes no follower behaviour
    // otherwise: the record+wait pair only orders the H2D after the compute queued to that point on st_.
    {
        cudaEvent_t gev = nullptr;
        ck(cudaEventCreateWithFlags(&gev, cudaEventDisableTiming), "cudaEventCreate");
        ev_swap_guard_ = gev;
    }
    // HYPER_QWEN4_ROUTER_CACHE lanes: one pinned buffer and its last-upload event a lane, allocated once here
    // beside the rotating pins and only when the arm is on (engine.hpp lane members).  The buffers are freed by
    // the destructor's host_allocs_ sweep like swap_pin_; the events are destroyed by follow_loop_lanes() after
    // it joins the lanes, before the follower it runs on returns.
    lanes_on_ = router_lanes_armed();
    if (lanes_on_) {
        for (int lane = 0; lane < kFollowerLanes; ++lane) {
            lane_pin_[lane] = (uint8_t*) hmalloc(slot_max_, "pinned memory");
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            lane_ev_[lane] = ev;
            lane_job_[lane] = nullptr;
            lane_state_[lane] = 0;
        }
        lane_stop_ = false;
    }
    // R04: the predicted-copy pool, inside v2 only and off unless HYPER_EXPERT_PREFETCH=1.  Allocated here, once
    // per cache lifetime; a resize releases the entries before the slots move (resize_card_cache()).  The count is
    // HYPER_EXPERT_PREFETCH_SLOTS, clamped to 1..kPrefetchMaxEntries; the bound is slots * slot_max_ bytes.
    prefetch_on_ = false;
    if (cache_gen_ >= 2) {
        const char* v = std::getenv("HYPER_EXPERT_PREFETCH");
        prefetch_on_ = v && v[0] == '1' && v[1] == '\0';
    }
    if (prefetch_on_) {
        int slots = hyper::core::kPrefetchDefaultEntries;
        if (const char* v = std::getenv("HYPER_EXPERT_PREFETCH_SLOTS")) slots = std::atoi(v);
        slots = std::clamp(slots, 1, hyper::core::kPrefetchMaxEntries);
        prefetch_slots_ = slots;
        prefetch_book_.resize(slots, slot_max_);
        // The trace's wait timings are allocated only when the flag that prints them is on: the flag-off path
        // records no event at all.
        prefetch_trace_ = [] {
            const char* t = std::getenv("HYPER_EXPERT_TRACE");
            return t && t[0] == '1';
        }();
        for (int k = 0; k < slots; ++k) {
            prefetch_pin_[k] = (uint8_t*) hmalloc(slot_max_, "pinned memory");
            cudaStream_t pst = nullptr;
            ck(cudaStreamCreateWithFlags(&pst, cudaStreamNonBlocking), "cudaStreamCreate");
            prefetch_st_[k] = pst;
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            prefetch_ev_[k] = ev;
        }
        if (prefetch_trace_) {
            for (int k = 0; k < kPrefetchTimePairs; ++k) {
                cudaEvent_t a = nullptr, b = nullptr;
                ck(cudaEventCreate(&a), "cudaEventCreate");
                ck(cudaEventCreate(&b), "cudaEventCreate");
                prefetch_w0_[k] = a;
                prefetch_w1_[k] = b;
            }
        }
    }
    swap_pin_bytes_ = slot_max_;   // every pin above holds this many bytes; a later growth reallocs (top)
    const size_t ne_all = (size_t) layers_.size() * (size_t) n_expert_;
    if (recent_.size() != ne_all) recent_.assign(ne_all, 0.f);   // keep the hot the profile seeded at load
    coming_.assign(ne_all, 0);
    router_mark_.assign(ne_all, 0);   // HYPER_QWEN4_ROUTER_CACHE leases (engine.hpp); zero: no lease outstanding
    router_until_.assign(ne_all, 0);
    router_live_ = 0;
    age_.assign(ne_all, 0);
    init_policy();
    fade_at_ = 0;
    partner_at_ = 0;
    // HYPER_QWEN4_CPU_PREWARM=1 (exact 1, default off): dedicated touch thread(s), started here beside
    // the lanes and joined in the destructor (engine.cpp), so their life is the follower pool's life.
    // Threads: HYPER_QWEN4_CPU_PREWARM_THREADS, default 1 - unset, junk, trailing junk or <= 0 keep 1
    // (the named parse refusal), a larger word clamps to kCpuPrewarmMaxThreads and then to the spare
    // (a quarter of the hardware threads, at least 1): latency hidden, never CPU saturated.  Arm off:
    // no thread, no state, and cpu_prewarm_enqueue() returns on prewarm_on_ alone.
    prewarm_on_ = cpu_prewarm_armed();
    if (prewarm_on_) {
        int want = 1;
        if (const char* v = std::getenv("HYPER_QWEN4_CPU_PREWARM_THREADS")) {
            char* end = nullptr;
            const long parsed = std::strtol(v, &end, 10);
            if (end != v && *end == '\0' && parsed > 0) want = (int) parsed;
        }
        want = std::clamp(want, 1, kCpuPrewarmMaxThreads);
        const unsigned hw = std::thread::hardware_concurrency();
        const int spare = hw ? std::max(1, (int) hw / 4) : 1;
        prewarm_threads_ = std::min(want, spare);
        prewarm_state_.assign(ne_all, 0);   // sized here beside coming_, never at ask time
        prewarm_quit_ = false;
        for (int t = 0; t < prewarm_threads_; ++t)
            prewarm_thr_.emplace_back([this] { cpu_prewarm_loop(); });
    }
    if (lanes_on_) {   // the lanes first: the dispatcher may hand a lane a copy the moment it starts
        lane_thr_[0] = std::thread([this] { lane_loop(0); });   // RAM lane: Swap::from >= 0 copies
        lane_thr_[1] = std::thread([this] { lane_loop(1); });   // NVMe lane: mapping / read_file() copies
    }
    follower_ = std::thread([this] {
        if (lanes_on_) follow_loop_lanes();
        else follow_loop();   // arm off: today's single-thread follower, statement for statement
    });
}

// HYPER_SCHEDULE=1: the planner's clock, its add() with the fields this engine sets, and the two seams that
// frame a window.  steady_clock because a deadline is a duration from now; the absolute value never enters a
// decision, only differences do.  All four run on the engine's thread - follow(), pool_ahead() and
// prefetch_ahead() are called there and never nest - so one Scheduler is reused window after window with no
// lock, and its per-window Stats are folded into the run totals at the close of each.
double Engine::sched_now_ms() const {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sched_t0_).count();
}

int Engine::sched_add(int id, hyper::net_load::TransferClass cls, unsigned long long bytes, double deadline, double now) {
    hyper::net_load::Transfer t;
    t.id = id;
    t.cls = cls;
    t.size = bytes;
    t.deadline_ms = deadline;
    t.ready_ms = now;   // the address is known now: nothing here waits on a later release
    // The lane's real rate, from the copy this engine timed at load (load/alloc.cpp's copy_ms_per_byte_):
    // the inverse of ms a byte is bytes a ms.  schedule.hpp's built-in rate is only a fallback for a run
    // whose sample failed, so a plan is never modelled on a guessed lane while a measured one exists.
    if (copy_ms_per_byte_ > 0.0) sched_.set_bandwidth(1.0 / copy_ms_per_byte_);
    // The scheduler's layer time stays the engine's own (sched_layer_ms_): the callers build their
    // deadlines from it, and the measured feed below EWMA-blends the scheduler's copy toward each
    // profile frame, so the two numbers cannot drift into different units again.
    sched_.set_layer_ms(sched_layer_ms_);
    // Measured feed: when the decode profile is armed, its last completed
    // rows=1 frame's wall over the trunk layers is a real layer time.  EWMA it
    // (bounded and blended in note_layer_sample()) into the one number the
    // deadlines are built from, so they cannot drift into different units
    // again.  No completed frame (profile off, or a prompt/multi-row frame)
    // leaves sched_layer_ms_ at its env value or the Scheduler estimate.
    // sched_add is reached only with the scheduler on, so the arm-off path
    // reads no profile frame at all.
    {
        const hyper::qwen4::BatchTally& fr = hyper::qwen4::Profile::get().frame();
        if (fr.wall_ms > 0.0 && fr.rows == 1 && n_layer_ > 0) {
            sched_layer_ms_ = sched_.note_layer_sample(fr.wall_ms / (double) n_layer_);
        }
    }
    // Admission is by physical slots only: Scheduler::add() refuses at its reserved capacity
    // (Scheduler::kCapacity transfers), never for a layer-lead count or a modelled arrival.  An ask
    // the window cannot hold waits for the lane behind the copies already queued; the follower still
    // copies it.  add_checked()'s class cap and late rule stay Scheduler-local unit law with no
    // engine caller: a live run dropped 9514 of 9997 asks by that cap while the copies happened
    // anyway, unordered - the refusal removed the plan entry, never the copy.
    const int idx = sched_.add(t);
    if (idx >= 0) return idx;
    ++sched_dropped_;   // the window's reserved slots are full: the one structural refusal, by slot count
    return -1;
}

void Engine::sched_close() {
    if (!schedule_on_) return;
    const hyper::net_load::SchedulerStats& st = sched_.stats();
    sched_issued_ += st.issued;
    sched_dropped_ += st.dropped;
    sched_late_ += st.late;
    sched_exposed_ms_ += st.exposed_ms;
    sched_idle_ms_ += st.idle_ms;
}

// One planning window over the swaps follow() just asked for.  A swap for an expert the token routed to is
// Mandatory - it stalls the token - and one on the prediction channel (s->ahead) is Warm: late turns a hit
// into a miss, never a stall, so it is still issued.  No swap is a Guess, so this window never drops; it only
// orders.  The deadline's origin is the nearest layer any asked swap belongs to, so the current layer's
// copies carry a deadline of now and a later layer's carries one layer-time for each layer of distance.
void Engine::sched_plan_swaps() {
    if (!schedule_on_) return;
    if (recording_) return;   // a capture is open: the plan's host work (sched_add growth) waits for the next eager call
    int base = -1;
    for (int j = 0; j < n_swap_; ++j) {
        const Swap& s = *swap_[(size_t) j];
        if (s.at.load() != Swap::kAsked) continue;
        if (base < 0 || s.il < base) base = s.il;
    }
    if (base < 0) return;
    sched_.reset();
    const double now = sched_now_ms();
    const auto size_of = [this](int il) {
        const Layer& L = layers_[(size_t) il];
        return (unsigned long long) (L.gu2() + L.d_bytes);
    };
    for (int j = 0; j < n_swap_; ++j) {
        Swap& s = *swap_[(size_t) j];
        if (s.at.load() != Swap::kAsked) continue;
        // Cleared before the plan: a copy the window had no reserved slot for has no Transfer to read
        // a start from.  It must not keep an older window's start, or the follower would order it by a
        // plan that never placed it.
        s.sched_start = -1.0;
        const hyper::net_load::TransferClass cls = hyper::net_load::class_of(false, s.ahead);
        const double deadline = hyper::net_load::deadline_of(now, s.il - base, sched_layer_ms_);
        sched_add(j, cls, size_of(s.il), deadline, now);
    }
    sched_.plan(now);
    for (int k = 0; k < sched_.size(); ++k) {
        const hyper::net_load::Transfer& t = sched_.at(k);
        Swap& s = *swap_[(size_t) t.id];
        // A Mandatory and a Warm are always issued; a hypothetical unissued swap sorts last rather than first.
        s.sched_start = t.issued ? t.start_ms : 1e30;
    }
    sched_close();
}

// The follower: an asked-for expert goes from the mapped file to a pinned buffer, and from there to its slot.
// The file may have to be read for it, which is why this is not the engine's thread.  The pinned buffers
// rotate (kSwapPins, engine.hpp: one per host-read lane per prefetch-pool in-flight slot): an expert is
// copied into one while an earlier one uploads, so a host read never waits on a buffer still draining
// its previous upload while the next copy could already be filling.
//
// R04: under HYPER_EXPERT_PREFETCH=1 a copy takes a pool entry of its own - a pinned buffer, a copy stream and an
// event - so several copies are in flight at once and one slow copy does not hold the others up.  The entry is held
// until the engine claims the slot (claim_swap()).  A full pool, or a key already in flight, falls back to the
// rotating pins: the pool is an accelerator, never a reason to stop the follower.
void Engine::follow_loop() {
    cudaSetDevice(device_);   // a thread starts on card 0
    std::unique_lock<std::mutex> lk(swap_m_);
    for (int b = 0;; b = (b + 1) % kSwapPins) {
        Swap* s = nullptr;
        swap_cv_.wait(lk, [&] {
            for (int j = 0; j < n_swap_ && !s; ++j)
                if (swap_[(size_t) j]->at.load() == Swap::kAsked) s = swap_[(size_t) j].get();
            return swap_quit_ || s;
        });
        if (swap_quit_) return;
        // HYPER_SCHEDULE=1: of the copies asked for, start the one the plan placed earliest; equals keep their
        // ask order, so the pick is still a total order.  Arm off: sched_start is -1 on every swap and s is the
        // first asked entry the wait above found, exactly as before.
        if (schedule_on_) {
            Swap* first = nullptr;
            for (int j = 0; j < n_swap_; ++j) {
                Swap& c = *swap_[(size_t) j];
                if (c.at.load() != Swap::kAsked) continue;
                if (!first || c.sched_start < first->sched_start) first = &c;
            }
            if (first) s = first;
        }
        // R04: try the pool first.  acquire() dedupes a key already in flight; the engine's coming_ flag means
        // that cannot happen, and the fallback below keeps it safe if it ever does.
        int pin = hyper::core::kPrefetchNone;
        if (prefetch_on_ && s->ahead) {
            pin = prefetch_book_.acquire(s->il, s->e);
            if (pin < 0) pin = hyper::core::kPrefetchNone;   // kPrefetchNone or kPrefetchDup: use the old path
        }
        s->pin = pin;
        // Under the RAM budget an expert comes from its pool_ slot, or else from the files: through the mapping its
        // pages stayed in the working set.  A copy from RAM is many times faster than a read: with every one read,
        // the cache kept up with an answer after a 32K prompt so much more slowly that the CPU computed 14%
        // more experts.
        const int32_t from = s->from;
        const bool mapped = s->mapped;
        const bool refill = s->adds;   // an empty slot filled, not a resident replaced
        const int64_t takes = s->takes;
        lk.unlock();
        const Layer& L = layers_[(size_t) s->il];
        const size_t e = (size_t) s->e, gu = L.gu_bytes, gu2 = L.gu2();
        const int buf = pin >= 0 ? pin : b;
        uint8_t* const h = pin >= 0 ? prefetch_pin_[pin] : swap_pin_[buf];
        const cudaStream_t cp = pin >= 0 ? cs(prefetch_st_[pin]) : cs(swap_st_);
        const cudaEvent_t left = (cudaEvent_t) (pin >= 0 ? prefetch_ev_[pin] : swap_pin_ev_[buf]);
        cudaError_t err = wait_event_polite(left);   // h's last upload has left it (query-spin: sync calls are illegal during capture)
        if (err == cudaSuccess) {
            const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n) {
                if (mapped || !read_file(dst, src, n)) std::memcpy(dst, src, n);
            };
            if (from >= 0) {
                std::memcpy(h, pool_at((size_t) from), gu2 + L.d_bytes);
            } else {
                get(h, L.exp_gate + e * L.gu_stride, gu);
                get(h + gu, L.exp_up + e * L.u_stride, L.u_bytes);
                get(h + gu2, L.exp_down + e * L.d_bytes, L.d_bytes);
            }
            // Router-cache slot-overwrite guard: pick-time asks hand the slot over while earlier queued
            // compute-stream kernels may still read the victim.  Record on st_ now and make the copy
            // stream wait it, so the H2D lands only after every kernel queued to this point has passed.
            if (err == cudaSuccess && ev_swap_guard_) {
                err = record_swap_guard(cs(st_), capture_open_, capture_m_, (cudaEvent_t) ev_swap_guard_);
                if (err == cudaSuccess) err = cudaStreamWaitEvent(cp, (cudaEvent_t) ev_swap_guard_, 0);
            }
            if (err == cudaSuccess) err = cudaMemcpyAsync(s->slot, h, gu2 + L.d_bytes, cudaMemcpyHostToDevice, cp);
            // HYPER_EXPERT_CACHE=v2: the copy itself, counted here rather than at arrival, so the trace's
            // swap and byte numbers are copies that really happened.  Plain atomic adds, no timer.
            if (err == cudaSuccess && cache_gen_ >= 2) {
                if (!refill) trace_swaps_in_.fetch_add(1, std::memory_order_relaxed);
                trace_copy_bytes_.fetch_add((std::uint64_t) (gu2 + L.d_bytes), std::memory_order_relaxed);
            }
            if (takes >= 0) {
                // Its pages are copied: they go, and those of the expert that takes its place come, by the read
                // threads.  Here they held the uploads up while the cache was busiest, in the first answer.
                const Layer& T = layers_[(size_t) takes / (size_t) n_expert_];
                const int te = (int) (takes % n_expert_);
                std::vector<PoolJob> jobs;
                const auto as = [&](int32_t k) {
                    return [&jobs, k](const uint8_t* p, size_t n) { jobs.push_back({nullptr, p, n, k}); };
                };
                expert_bytes(L, (int) e, (int) e + 1, as(kDrop));
                expert_bytes(T, te, te + 1, as(kTouch));
                {
                    std::lock_guard<std::mutex> l(pool_m_);
                    pool_pages_.insert(pool_pages_.end(), jobs.begin(), jobs.end());
                    pool_n_.fetch_add((int) jobs.size(), std::memory_order_release);
                }
                pool_cv_.notify_all();
            }
        }
        if (err == cudaSuccess) err = cudaEventRecord(s->done, cp);
        if (err == cudaSuccess) err = cudaEventRecord(left, cp);
        lk.lock();
        if (err != cudaSuccess) {
            // A copy that failed releases its entry here; the error stops the follower and follow() throws it.
            if (pin >= 0) prefetch_book_.release(pin);
            s->pin = -1;
            swap_error_ = cudaGetErrorString(err); std::fprintf(stderr, "hyper: swap copy failed in %s: %d %s\n", __func__, (int) err, cudaGetErrorString(err));
            return;
        }
        s->at.store(Swap::kSent);
    }
}

// HYPER_QWEN4_ROUTER_CACHE=1: one host-read lane (engine.hpp: lane 0 RAM, lane 1 NVMe).  It reads the copy the
// follower dispatched to it - state 1 under swap_m_ - into its own pinned buffer, unlocks for the read exactly as
// the follower does above, syncs only its own buffer's last upload before rewriting it, and publishes state 2
// (read done, awaiting its upload turn) under the lock before waking the follower.  The source branch is the
// follower's own: from >= 0 is the pool slot's memcpy (its slot stays pinned until claim_swap(), so the RAM lane
// reads the same protection today), else get(): the mapping when mapped, read_file() from the files when not.
// One NVMe lane means read_file() is never called concurrently here, and the RAM lane never touches the files.
void Engine::lane_loop(int lane) {
    cudaSetDevice(device_);   // a thread starts on card 0
    std::unique_lock<std::mutex> lk(swap_m_);
    for (;;) {
        lane_cv_[lane].wait(lk, [&] { return lane_stop_ || lane_state_[lane] == 1; });
        if (lane_stop_) return;
        Swap* s = lane_job_[lane];
        const int32_t from = s->from;
        const bool mapped = s->mapped;
        lk.unlock();
        // HYPER_POLICY_STATS=1: the counter below counts the copy this lane makes, never the ask that caused it.
        // Off, the clock is never read and nothing is added: one cached bool a copy.
        const bool counted = lane_stats_armed();
        const std::chrono::steady_clock::time_point copy_t0 =
            counted ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        cudaError_t err = wait_event_polite((cudaEvent_t) lane_ev_[lane]);   // its last upload has left the buffer (query-spin: sync calls are illegal during capture)
        if (err == cudaSuccess) {
            const Layer& L = layers_[(size_t) s->il];
            const size_t e = (size_t) s->e, gu = L.gu_bytes, gu2 = L.gu2();
            uint8_t* const h = lane_pin_[lane];
            if (from >= 0) {
                std::memcpy(h, pool_at((size_t) from), gu2 + L.d_bytes);
            } else {
                const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n) {
                    if (mapped || !read_file(dst, src, n)) std::memcpy(dst, src, n);
                };
                get(h, L.exp_gate + e * L.gu_stride, gu);
                get(h + gu, L.exp_up + e * L.u_stride, L.u_bytes);
                get(h + gu2, L.exp_down + e * L.d_bytes, L.d_bytes);
            }
            if (counted) {
                // Both branches move the same expert span - the RAM lane's one memcpy of the pool slot, the NVMe
                // lane's gate/up/down reads - so the count is the bytes that really landed in this lane's buffer.
                const auto copy_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - copy_t0).count();
                g_lane_copy_bytes[lane].fetch_add((unsigned long long) (gu2 + L.d_bytes), std::memory_order_relaxed);
                g_lane_copy_nanos[lane].fetch_add((unsigned long long) copy_ns, std::memory_order_relaxed);
            }
        }
        lk.lock();
        if (err != cudaSuccess) {
            // The error stops the follower and follow() throws it, exactly as a failed follower copy does.
            swap_error_ = cudaGetErrorString(err); std::fprintf(stderr, "hyper: swap copy failed in %s: %d %s\n", __func__, (int) err, cudaGetErrorString(err));
            swap_cv_.notify_one();   // in lanes mode the follower is the only waiter on swap_cv_
            return;
        }
        lane_state_[lane] = 2;   // read done: the buffer is the follower's to upload, in fifo order
        swap_cv_.notify_one();
    }
}

// HYPER_QWEN4_CPU_PREWARM=1: queue one expert's page touch.  Called from router_cache_ask (pool.cpp)
// under swap_m_ (lock order swap_m_ -> prewarm_m_; the loop below never takes swap_m_) BEFORE that
// ask's kAsked store and wakeup, so the touch starts with the copy, not after the follower wakes.
// Dedup, in order: coming_/in_flight_swap already refused a second ask for this expert at the ask
// site; prewarm_state_ refuses a second queueing while one touch is queued or running.  A full queue
// refuses the NEW job (prewarm_refused_full_): the queued oldest ask is needed soonest, so nothing
// queued is ever dropped.  Never blocks the engine thread: one lock, one push, one notify.
void Engine::cpu_prewarm_enqueue(int il, int e) {
    if (!prewarm_on_ || il < 0 || (size_t) il >= layers_.size() || e < 0 || e >= n_expert_) return;
    if (recording_) return;   // never grow the touch queue (or wake its thread) while a graph is being captured
    const size_t x = (size_t) il * (size_t) n_expert_ + (size_t) e;
    {
        std::lock_guard<std::mutex> l(prewarm_m_);
        if (prewarm_quit_ || x >= prewarm_state_.size()) return;
        if (prewarm_state_[x] != 0) {
            ++prewarm_dedup_skipped_;
            return;
        }
        if (prewarm_q_.size() >= (size_t) kCpuPrewarmQueueCap) {
            ++prewarm_refused_full_;
            return;
        }
        prewarm_state_[x] = 1;
        prewarm_q_.push_back((int64_t) x);
        ++prewarm_enqueued_;
    }
    prewarm_cv_.notify_one();
}

// HYPER_QWEN4_CPU_PREWARM=1: fault one queued expert's mapped gate/up/down spans (expert_bytes, as
// the follower reads them) and move on.  Ordering safety, stated once: this thread only READS the
// read-only mapping - it writes no slot, no pinned buffer and no shared state but its own queue
// marks - so it cannot race the follower copy, which writes the pinned buffer and the VRAM slot
// while reading that same const mapping; concurrent const reads of a mapping are safe and the
// kernel coalesces the duplicate faults to one read a page.  The follower is unchanged: its NVMe
// lane get() (`if (mapped || !read_file(dst, src, n)) std::memcpy(dst, src, n);` in lane_loop)
// degenerates to a warm memcpy exactly when these touches landed first.  Dedicated thread(s) on
// their own queue: a touch never queues ahead of CPU expert compute, and never holds prewarm_m_
// across the faults (popped under the lock, cleared under the lock, faults between).
void Engine::cpu_prewarm_loop() {
    for (;;) {
        int64_t x = -1;
        {
            std::unique_lock<std::mutex> lk(prewarm_m_);
            prewarm_cv_.wait(lk, [&] { return prewarm_quit_ || !prewarm_q_.empty(); });
            if (prewarm_quit_) return;
            x = prewarm_q_.front();
            prewarm_q_.pop_front();
        }
        const Layer& L = layers_[(size_t) x / (size_t) n_expert_];
        const int e = (int) ((size_t) x % (size_t) n_expert_);
        expert_bytes(L, e, e + 1, [](const uint8_t* p, size_t n) { cpu_prewarm_touch_span(p, n); });
        {
            std::lock_guard<std::mutex> l(prewarm_m_);
            if ((size_t) x < prewarm_state_.size() && prewarm_state_[(size_t) x] == 1)
                prewarm_state_[(size_t) x] = 0;   // free to queue again on a later miss of this expert
            ++prewarm_done_;
        }
    }
}

// HYPER_QWEN4_ROUTER_CACHE=1: the follower as dispatcher and uploader over the two lanes.  It picks undispatched
// copies in follow_loop()'s own order (first kAsked by slot, or the scheduler's earliest start when HYPER_SCHEDULE
// plans them), hands each to the lane its from names when that lane is free, and uploads the dispatched copies
// from fifo front in dispatch order - a fast RAM read that finishes before an earlier NVMe read waits at the head
// of the fifo for its upload turn, its bytes safe in its lane's pinned buffer.  Upload order is therefore the
// slot-claim (dispatch) order, never completion order, and kAsked -> kSent is published here exactly as above:
// done event recorded on the copy stream before the store, trace counters at the copy, takes jobs queued to the
// pool readers before the store.  A copy the prefetch pool serves (ahead, pin acquired) never enters a lane: the
// follower reads and uploads it itself below, today's segment unchanged, and only once the fifo ahead of it has
// uploaded, so its place in the order does not move either.  swap_m_ is held only to pick, dispatch and publish,
// never across a host read or an upload enqueue.  On quit or error the follower stops and joins its lanes before
// returning, so no lane thread outlives the pool: the destructor sets swap_quit_ and joins follower_
// (engine.cpp), and this join is inside that.
void Engine::follow_loop_lanes() {
    cudaSetDevice(device_);
    static_assert(kFollowerLanes == 2,
                  "the lane byte/time counters in this file have one slot a lane: add a slot when a lane is added");
    struct Queued {
        Swap* s;
        int lane;
    };
    std::deque<Queued> fifo;   // dispatch order, which is the upload order
    const auto stop_lanes = [&] {   // called unlocked: set the stop, wake both lanes, join them, free their events
        {
            std::lock_guard<std::mutex> l(swap_m_);
            lane_stop_ = true;
        }
        for (int lane = 0; lane < kFollowerLanes; ++lane) lane_cv_[lane].notify_all();
        swap_cv_.notify_all();
        for (int lane = 0; lane < kFollowerLanes; ++lane)
            if (lane_thr_[lane].joinable()) lane_thr_[lane].join();
        for (int lane = 0; lane < kFollowerLanes; ++lane)
            if (lane_ev_[lane]) {
                cudaEventDestroy((cudaEvent_t) lane_ev_[lane]);
                lane_ev_[lane] = nullptr;
            }
    };
    std::unique_lock<std::mutex> lk(swap_m_);
    for (;;) {
        if (swap_quit_ || !swap_error_.empty()) {
            lk.unlock();
            stop_lanes();
            return;
        }
        // The fifo head, read done, uploads now: its turn, whatever finished behind it.
        if (!fifo.empty() && lane_state_[fifo.front().lane] == 2 &&
            lane_job_[fifo.front().lane] == fifo.front().s) {
            const Queued q = fifo.front();
            fifo.pop_front();
            Swap* s = q.s;
            const bool refill = s->adds;
            const int64_t takes = s->takes;
            lk.unlock();
            const Layer& L = layers_[(size_t) s->il];
            const size_t e = (size_t) s->e, gu2 = L.gu2();
            uint8_t* const h = lane_pin_[q.lane];
            const cudaStream_t cp = cs(swap_st_);
            const cudaEvent_t left = (cudaEvent_t) lane_ev_[q.lane];
            cudaError_t err = cudaSuccess;
            if (ev_swap_guard_) {   // slot-overwrite guard, as follow_loop (see there)
                err = record_swap_guard(cs(st_), capture_open_, capture_m_, (cudaEvent_t) ev_swap_guard_);
                if (err == cudaSuccess) err = cudaStreamWaitEvent(cp, (cudaEvent_t) ev_swap_guard_, 0);
            }
            if (err == cudaSuccess) err = cudaMemcpyAsync(s->slot, h, gu2 + L.d_bytes, cudaMemcpyHostToDevice, cp);
            if (err == cudaSuccess && cache_gen_ >= 2) {
                if (!refill) trace_swaps_in_.fetch_add(1, std::memory_order_relaxed);
                trace_copy_bytes_.fetch_add((std::uint64_t) (gu2 + L.d_bytes), std::memory_order_relaxed);
            }
            if (err == cudaSuccess && takes >= 0) {
                const Layer& T = layers_[(size_t) takes / (size_t) n_expert_];
                const int te = (int) (takes % n_expert_);
                std::vector<PoolJob> jobs;
                const auto as = [&](int32_t k) {
                    return [&jobs, k](const uint8_t* p, size_t n) { jobs.push_back({nullptr, p, n, k}); };
                };
                expert_bytes(L, (int) e, (int) e + 1, as(kDrop));
                expert_bytes(T, te, te + 1, as(kTouch));
                {
                    std::lock_guard<std::mutex> l(pool_m_);
                    pool_pages_.insert(pool_pages_.end(), jobs.begin(), jobs.end());
                    pool_n_.fetch_add((int) jobs.size(), std::memory_order_release);
                }
                pool_cv_.notify_all();
            }
            if (err == cudaSuccess) err = cudaEventRecord(s->done, cp);
            if (err == cudaSuccess) err = cudaEventRecord(left, cp);
            lk.lock();
            if (err != cudaSuccess) {
                swap_error_ = cudaGetErrorString(err); std::fprintf(stderr, "hyper: swap copy failed in %s: %d %s\n", __func__, (int) err, cudaGetErrorString(err));
                lane_state_[q.lane] = 0;
                lane_job_[q.lane] = nullptr;
                lk.unlock();
                lane_cv_[q.lane].notify_one();
                stop_lanes();
                return;
            }
            s->at.store(Swap::kSent);
            lane_state_[q.lane] = 0;   // buffer released: the lane may be dispatched again (it syncs `left` first)
            lane_job_[q.lane] = nullptr;
            lk.unlock();
            lane_cv_[q.lane].notify_one();
            lk.lock();
            continue;
        }
        // The next dispatchable undispatched copy, in follow_loop()'s pick order over the copies no lane
        // holds.  Dispatchable now (audit S2): an ordinary copy whose lane is free, or a prefetch-pool copy
        // with an empty fifo (the follower reads that one itself, below).  A copy behind a busy lane, and a
        // prefetch copy behind a non-empty fifo, are skipped for this pass instead of waited on, so the idle
        // lane starts a later copy rather than idling until the busy lane finishes.  The fifo law is
        // untouched: a copy joins the fifo at dispatch and only the fifo head uploads, so already-dispatched
        // copies still upload first, in dispatch order, and a skipped copy's read could not have started on
        // its busy lane anyway.  Slots are distinct and each claim waits its own done event, so starting the
        // idle lane's read earlier crosses no dependency.  Wakeups cover every skip: a finishing lane and
        // every ask notify swap_cv_, and the head upload above releases its lane in this loop.
        Swap* pick = nullptr;
        for (int j = 0; j < n_swap_; ++j) {
            Swap& c = *swap_[(size_t) j];
            if (c.at.load() != Swap::kAsked) continue;
            if (lane_job_[0] == &c || lane_job_[1] == &c) continue;
            if (prefetch_on_ && c.ahead) {
                if (!fifo.empty()) continue;   // the follower's own copy waits its upload turn, as today
            } else if (lane_state_[c.from >= 0 ? 0 : 1] != 0) {
                continue;   // its lane is reading: the free lane may take a later copy this pass
            }
            if (!pick || (schedule_on_ && c.sched_start < pick->sched_start)) pick = &c;
        }
        if (!pick) {
            swap_cv_.wait(lk);
            continue;
        }
        // A prefetch-pool copy (ahead) keeps today's path whole, and only once the fifo ahead of it has uploaded.
        int pin = hyper::core::kPrefetchNone;
        bool prefetch_copy = prefetch_on_ && pick->ahead;
        if (prefetch_copy && fifo.empty()) {
            pin = prefetch_book_.acquire(pick->il, pick->e);
            if (pin < 0) {
                pin = hyper::core::kPrefetchNone;   // kPrefetchNone or kPrefetchDup: the rotating path, here a lane
                prefetch_copy = false;
            }
        }
        if (pin >= 0) {
            pick->pin = pin;
            Swap* s = pick;
            const int32_t from = s->from;
            const bool mapped = s->mapped;
            const bool refill = s->adds;
            const int64_t takes = s->takes;
            lk.unlock();
            const Layer& L = layers_[(size_t) s->il];
            const size_t e = (size_t) s->e, gu = L.gu_bytes, gu2 = L.gu2();
            uint8_t* const h = prefetch_pin_[pin];
            const cudaStream_t cp = cs(prefetch_st_[pin]);
            const cudaEvent_t left = (cudaEvent_t) prefetch_ev_[pin];
            cudaError_t err = wait_event_polite(left);   // h's last upload has left it (query-spin: sync calls are illegal during capture)
            if (err == cudaSuccess) {
                const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n) {
                    if (mapped || !read_file(dst, src, n)) std::memcpy(dst, src, n);
                };
                if (from >= 0) {
                    std::memcpy(h, pool_at((size_t) from), gu2 + L.d_bytes);
                } else {
                    get(h, L.exp_gate + e * L.gu_stride, gu);
                    get(h + gu, L.exp_up + e * L.u_stride, L.u_bytes);
                    get(h + gu2, L.exp_down + e * L.d_bytes, L.d_bytes);
                }
                // Slot-overwrite guard, the same fence the lane upload above and follow_loop() take.  A
                // prefetch-pool copy fills a slot an ask already handed over (pool.cpp detaches the victim the
                // moment it grants), so without it this third upload site could overwrite a victim a kernel
                // queued on st_ still reads.  Record on st_ now, make the copy stream wait it, then send.
                if (err == cudaSuccess && ev_swap_guard_) {
                    err = record_swap_guard(cs(st_), capture_open_, capture_m_, (cudaEvent_t) ev_swap_guard_);
                    if (err == cudaSuccess) err = cudaStreamWaitEvent(cp, (cudaEvent_t) ev_swap_guard_, 0);
                }
                if (err == cudaSuccess) err = cudaMemcpyAsync(s->slot, h, gu2 + L.d_bytes, cudaMemcpyHostToDevice, cp);
                if (err == cudaSuccess && cache_gen_ >= 2) {
                    if (!refill) trace_swaps_in_.fetch_add(1, std::memory_order_relaxed);
                    trace_copy_bytes_.fetch_add((std::uint64_t) (gu2 + L.d_bytes), std::memory_order_relaxed);
                }
                if (takes >= 0) {
                    const Layer& T = layers_[(size_t) takes / (size_t) n_expert_];
                    const int te = (int) (takes % n_expert_);
                    std::vector<PoolJob> jobs;
                    const auto as = [&](int32_t k) {
                        return [&jobs, k](const uint8_t* p, size_t n) { jobs.push_back({nullptr, p, n, k}); };
                    };
                    expert_bytes(L, (int) e, (int) e + 1, as(kDrop));
                    expert_bytes(T, te, te + 1, as(kTouch));
                    {
                        std::lock_guard<std::mutex> l(pool_m_);
                        pool_pages_.insert(pool_pages_.end(), jobs.begin(), jobs.end());
                        pool_n_.fetch_add((int) jobs.size(), std::memory_order_release);
                    }
                    pool_cv_.notify_all();
                }
            }
            if (err == cudaSuccess) err = cudaEventRecord(s->done, cp);
            if (err == cudaSuccess) err = cudaEventRecord(left, cp);
            lk.lock();
            if (err != cudaSuccess) {
                prefetch_book_.release(pin);
                s->pin = -1;
                swap_error_ = cudaGetErrorString(err); std::fprintf(stderr, "hyper: swap copy failed in %s: %d %s\n", __func__, (int) err, cudaGetErrorString(err));
                lk.unlock();
                stop_lanes();
                return;
            }
            s->pin = pin;
            s->at.store(Swap::kSent);
            continue;
        }
        if (prefetch_copy) {   // the fifo ahead of it has not uploaded yet: it waits its turn, undispatched
            swap_cv_.wait(lk);
            continue;
        }
        const int lane = pick->from >= 0 ? 0 : 1;   // the ask's own source choice names the lane
        if (lane_state_[lane] != 0) {               // that lane is reading: later copies wait behind this one
            swap_cv_.wait(lk);
            continue;
        }
        lane_job_[lane] = pick;
        lane_state_[lane] = 1;
        fifo.push_back({pick, lane});
        lk.unlock();
        lane_cv_[lane].notify_one();   // targeted: only this lane's thread waits on its own cv
        lk.lock();
    }
}

// R04: one arrived expert takes its slot, returns the expert it displaced to the CPU's pool, and releases its
// pinned buffer and its pool entry.  This is the single arrival path: follow() calls it for an ordinary claim,
// moe() calls it at the expert's point of use after the main stream has waited on the copy's event.  The state goes
// kSent -> kFree here, so a second call finds nothing to claim and a double free cannot happen.
void Engine::claim_swap(Swap& s) {
    if (s.at.load() != Swap::kSent) return;
    const size_t ne = (size_t) n_expert_;
    layers_[(size_t) s.il].slot[(size_t) s.e] = s.slot;
    if (!age_.empty()) age_[(size_t) s.il * ne + (size_t) s.e] = 0;
    coming_[(size_t) s.il * ne + (size_t) s.e] = 0;
    if (policy_) policy_->note_admitted((size_t) s.il * ne + (size_t) s.e);
    if (prefetch_on_ && s.pin >= 0) {
        // The copy's event is done (or the main stream has waited on it): the slot is claimed, so the pinned
        // buffer and the in-flight key are free.  Released exactly once, under the follower's lock.
        std::lock_guard<std::mutex> l(swap_m_);
        prefetch_book_.mark_ready(s.pin);
        prefetch_book_.release(s.pin);
        s.pin = -1;
    }
    if (s.from >= 0) {   // the card has it now: its pool_ slot is free for another
        const size_t v = (size_t) s.from;
        --pool_pin_[v];
        pool_sizes_[pool_size_of_[(size_t) s.il]].nprot -= pool_prot_[v];
        pool_prot_[v] = 0;
        pool_of_[(size_t) s.il * ne + (size_t) s.e] = -1;
        pool_who_[v] = -1;
        s.from = -1;
        // the expert the cache gave up for it, if it is still the CPU's and of the slot's size
        const int64_t g = s.gets;
        if (g >= 0 && pool_of_[(size_t) g] < 0 && !kept_[(size_t) g] &&
            !layers_[(size_t) g / ne].slot[(size_t) g % ne] &&
            pool_size_of_[(size_t) g / ne] == pool_size_of_[(size_t) s.il] &&
            (!band_gate_.armed() || band_map_.contains((int) ((size_t) g / ne), (int) v))) {
            pool_who_[v] = g;
            pool_of_[(size_t) g] = (int32_t) v;
            pool_tick_[v] = pool_now_;
            pool_queue(layers_[(size_t) g / ne], (size_t) g % ne, (int32_t) v, false);
        }
        s.gets = -1;
    }
    cached_ += s.adds;
    s.adds = false;
    s.at.store(Swap::kFree);
    ++stats_.swapped_experts;
    staged_il_ = -1;   // the staging buffer holds what was not cached
}

// R04: the copy on its way for (layer, expert), or nullptr.  A kSent copy has its event recorded; a kAsked one is
// still queued in the follower and has no event yet, but it is on its way all the same.  Both are returned: the
// layer that needs the expert waits for the copy it already paid for instead of finding nothing in flight, falling
// back to the CPU path, and reading those same bytes a second time while its own upload queues behind them.
Engine::Swap* Engine::in_flight_swap(int il, int e) {
    for (int j = 0; j < n_swap_; ++j) {
        Swap& s = *swap_[(size_t) j];
        const int at = s.at.load();
        if ((at == Swap::kSent || at == Swap::kAsked) && s.il == il && s.e == e) return &s;
    }
    return nullptr;
}

// R04: wait on the copy's event where the expert's weights are read, never earlier.  The wait is on the card's own
// stream, so it costs nothing when the copy has already landed.  The trace's wait is measured with two CUDA events
// around it, never a CPU clock, and only when HYPER_EXPERT_TRACE=1: the flag-off path records no event.
void Engine::wait_and_claim(Swap& s) {
    // A copy still queued in the follower has no event to wait on yet.  Waiting for the follower to send it is the
    // point of use's wait, not the token's: the copy was issued for this expert k layers back and the layers in
    // between are the hiding, so only the remainder of its transfer is exposed here.  This spin ends: the follower
    // either sends the entry (kSent, below) or stops with swap_error_ set, which follow() raises.
    for (;;) {
        if (s.at.load() != Swap::kAsked) break;
        {
            std::lock_guard<std::mutex> l(swap_m_);
            if (!swap_error_.empty()) throw std::runtime_error("expert upload: " + swap_error_);
        }
        std::this_thread::yield();
    }
    if (s.at.load() != Swap::kSent) return;
    if (prefetch_trace_) {
        const int t = prefetch_w_next_++ % kPrefetchTimePairs;
        ck(cudaEventRecord((cudaEvent_t) prefetch_w0_[t], cs(st_)), "expert prefetch");
        ck(cudaStreamWaitEvent(cs(st_), s.done, 0), "expert prefetch");
        ck(cudaEventRecord((cudaEvent_t) prefetch_w1_[t], cs(st_)), "expert prefetch");
        prefetch_w_used_[t] = true;
    } else {
        ck(cudaStreamWaitEvent(cs(st_), s.done, 0), "expert prefetch");
    }
    // The event wait orders the slot's bytes before every later read on st_; the claim marks the copy ready and
    // releases its pool entry once.
    claim_swap(s);
}

// HYPER_FREEZE_EXPERTS: the freeze is for the engine's whole run, not one request - a greedy answer
// has to be a function of the request alone, and with a cache that changes between requests it is
// not.  The followers' uploads pile up in their slots (kSent) and are claimed by the one call below,
// which the operator's VRAM resize makes between requests; after it, unfreeze stays off and the
// cache is as the resize left it for every request after.
void Engine::unfreeze_experts() {
    freeze_experts_ = false;
    if (next_) next_->unfreeze_experts();
}

void Engine::refreeze_experts() {
    if (!freeze_experts_asked_) return;
    freeze_experts_ = true;
    if (next_) next_->refreeze_experts();
}

// HYPER_SPEC_FIXED asks for the freeze rather than reading HYPER_FREEZE_EXPERTS: the same greedy answer beside
// the fixed speculative policy needs the expert split held still too.  Nothing changes when neither is set.
void Engine::ask_freeze_experts() {
    freeze_experts_asked_ = true;
    freeze_experts_ = true;
    if (next_) next_->ask_freeze_experts();
}

// HYPER_EXPERT_FLOOR is inert by owner doctrine (2026-12-11): no expert slot is protected between
// turns - no floor, reserve, keep-warm, pin or lease exempts a slot from the coldest law (lowest
// session use count, tie-break oldest last fire).  The only guard a slot may hold is the in-flight
// one: a copy landing on it, or the current token's compute reading it until that compute's event
// completes (the ev_swap_guard_ law).  floor_init() therefore reads the arm once and forces it off;
// floor_note()/floor_remark() stay as no-ops under it, so their callers (moe.cpp, decode.cpp,
// graphs.cpp) keep compiling unchanged and protect nothing.
void Engine::floor_init() {
    if (floor_ready_) return;
    floor_ready_ = true;
    expert_floor_ = false;   // doctrine above: a protected set between turns is a violation, arm or no arm
}

// One routed expert of a sequence used to be recorded as the newest of its protected set.  Nothing is
// remembered now (floor_init above): between turns no set protects any slot.
void Engine::floor_note(int seq, int x) {
    (void) seq;
    (void) x;
    floor_init();   // reads the (inert) arm once; records nothing - see floor_init
}

// The start of a sequence's pass used to re-mark everything it routed on its last pass, so the policy's
// in-use rule kept it resident while the other sequences routed.  That protection is removed (floor_init
// above): a pass boundary grants no exemption, and every slot is again evictable by the coldest law.
void Engine::floor_remark(int seq) {
    (void) seq;
    floor_init();   // reads the (inert) arm once; marks nothing - see floor_init
}

}  // namespace hyper
