// src/hyper/arch/qwen4/runtime/engine/experts/moe.cpp - the MoE launch path of the Qwen4 engine, split out of experts.cpp.
#include "runtime/engine.hpp"
#include "runtime/draft_sync.hpp"
#include "runtime/env_policy.hpp"
#include "runtime/net_load/report.hpp"
#include "runtime/halves_policy.hpp"
#include "runtime/read_policy.hpp"
#include "runtime/router_ahead.hpp"
#include "runtime/net_load/policy.hpp"
#include "experts/router_fused.hpp"
#include "kernels/prefill/prefill_stats.hpp"
#include "experts/stage_copy.hpp"
#include "experts/stage_plan.hpp"
#include "experts/moe_group.hpp"
#include "runtime/engine/experts/card_route.hpp"
#include "runtime/engine/experts/cpu_post.hpp"
#include "runtime/engine/experts/device_hits.hpp"
#include "runtime/engine/graph_split.hpp"
#include "experts/qwen4_row_table.hpp"
#include "experts/brain/heat_map.hpp"
#include "runtime/cli/defaults.hpp"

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
#include "kernels/verify/verify_kernels.hpp"
#include "kernels/native/native_mmvq.hpp"
#include "kernels/moe/moe_persistent.hpp"   // the k_fused persistent layer, ported in-tree (kernels/moe/)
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

namespace {

// HYPER_QWEN4_MISS_PROMOTE: the compiled default, on, kept in runtime/cli/defaults.hpp.  =0 restores the old
// behaviour, where a miss is only asked for at the next eval's follow() and the copy can never hide under the
// layer that missed it.
bool miss_promote_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_MISS_PROMOTE");
        return cli::kEnvMissPromoteDefault && !(v != nullptr && v[0] == '0');
    }();
    return on;
}

// HYPER_QWEN4_MOE_OVERLAP_MISS (exact `1` only, off by default): in moe()'s classification loop an expert
// whose VRAM copy is already in flight used to be waited on inline (wait_and_claim at the point of use),
// so a kAsked copy's host spin - and even a kSent claim's host work - sat BEFORE any of this chunk's
// cached hits were launched and before the CPU misses were dispatched, while the card ran only the
// shared expert the caller had already queued.  Armed, the pick is recorded as pending instead, the
// resident hits launch on st_ and the CPU misses are posted, and only then is the copy waited on and
// claimed and its group launched.  Unset (or any other word) keeps today's inline wait statement for
// statement.  Ordering proof and the guards that refuse the deferral where it cannot be proven are at
// the pending record in moe().
bool moe_overlap_miss_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_MOE_OVERLAP_MISS");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// HYPER_QWEN4_ROUTER_CACHE=1 (exact `1` only, DEFAULT OFF - reverted 2026-12-11, salad bisect;
// mirrored in experts.cpp's router_cache_armed()): a non-resident pick's copy is asked at pick
// time - in moe()'s pre-pass right after the router fence, before this call's hits launch and before the
// miss-promote ask at the call's end - into a router-cache lease (pool.cpp's router_cache_ask: short TTL in
// written tokens, expired leases are the first victims, the split and floor refusals by name).  The follower
// copies while this layer's hits and CPU misses run; with MOE_OVERLAP_MISS the claim waits behind them as
// any in-flight copy does, without it the host serves this touch and the copy lands for the next.  Unset (or
// any other word) asks nothing here: today's statement-for-statement path, promo ask included.
bool router_cache_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_ROUTER_CACHE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// follow()'s admission margins, repeated because they live in decode.cpp's anonymous namespace and a promotion
// made at the miss must reach the same decision follow() would reach one step later, or the two paths disagree.
constexpr double kPromoteRatingMargin = 1.25;   // follow()'s kRatingMargin
constexpr double kPromoteRatingGuard = 1.15;    // follow()'s kRatingGuard against a workhorse resident

}  // namespace

// HYPER_QWEN4_CPU_POST is read once here, when the engine's code loads, so no token loop ever
// calls getenv.  Off (the default) leaves the deferred post in its old place, byte for byte.
[[maybe_unused]] const bool kCpuPostRead = cpu_post::enabled();

// HYPER_QWEN4_CPU_PIPE is read once too.  On, a posted job writes one of two pinned host sums, alternating the
// job; moe_add() then copies the layer before's slot while the next layer's workers fill the other one.  Off,
// every job writes h_cpu_ as it always did, and the sums are the same bytes.
[[maybe_unused]] const bool kCpuPipeRead = cpu_pipe::enabled();

// The second host sum a piped job may write.  Slot 0 is the engine's h_cpu_ row, slot 1 this buffer.  It is the
// thread's, because an engine's layers run on one thread and a split card has a thread of its own; it lives as
// long as the process.  A raw cudaHostAlloc is used on purpose (MixedBufs below): hmalloc() registers it with
// the engine that made it and the destructor's sweep would free it under a later engine on this thread.
struct CpuPipeSums {
    float* second = nullptr;   ///< slot 1's buffer; slot 0 is h_cpu_ itself
    size_t rows = 0;           ///< the rows it holds
    int slot = 0;              ///< the slot the last posted job wrote
    cudaEvent_t ev[2] = {nullptr, nullptr};   ///< what each slot's last copy has done: a slot is not written twice
};
static thread_local CpuPipeSums g_pipe_sums;

// The mixed lane's own small buffers: one device row of residency scales, the pinned copy of a layer's picks, and
// the pinned list the host dispatches from.  They are the thread's (an engine's layers run on one thread) and are
// not engine members because the lane must not change Engine's layout; each is grown once, is a few kilobytes, and
// lives for the process.  A raw allocation is used on purpose: hmalloc()/dmalloc() are freed when an engine unloads,
// and a pointer this table keeps would then point at memory the next load has already given back.
struct MixedBufs {
    float* d_scale = nullptr;      ///< device: one scale an expert, 1 resident, 0 a miss the CPU serves
    int n_scale = 0;               ///< the experts d_scale holds
    float* h_scale = nullptr;      ///< pinned: the row uploaded to d_scale
    int32_t* h_ids = nullptr;      ///< pinned: a layer's picks, as the card wrote them
    float* h_w = nullptr;          ///< pinned: their weights, before the misses are zeroed on the card
    int32_t* h_list = nullptr;     ///< pinned: [count][id, weight bits, row]..., the list the host dispatches
    int cap = 0;                   ///< the picks h_ids/h_w hold; the list holds 1 + 3 * cap words
    cudaEvent_t landed = nullptr;  ///< the small copy: the only thing this lane ever waits for
};
static thread_local MixedBufs g_mixed;

// HYPER_QWEN4_PREFILL_DEVICE_ROUTE's pinned picks: one layer's card-routed ids and weights, grown once to
// the largest prompt call (rows * n_used_ a side: 64 KiB at 1,024 rows, host RAM, no VRAM).  Thread-local
// like the mixed lane's buffers, for the same reason: an engine's layers run on one thread.
struct DeviceRouteBufs {
    int32_t* h_ids = nullptr;   ///< pinned: the device route's picks, as route_card() wrote them
    float* h_w = nullptr;       ///< pinned: their weights
    int cap = 0;                ///< the picks both buffers hold
    int rows = 0;               ///< the call the valid picks belong to
    int il = -1;                ///< the layer they belong to
    bool valid = false;         ///< moe_router() filled them and moe() has not consumed them yet
};
static thread_local DeviceRouteBufs g_dev_route;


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

// HYPER_SPLIT_MOE=1: the experts outside VRAM that one decode group stages to VRAM and computes on the card, beside
// the CPU's (moe()).  Bounded by the lane's buffers and by one add_scaled()'s rows.
constexpr int kSplitRows = 8;

// Owner order 2026-12-11: the CPU is the compensation lane, not a second compute lane.  At most this share of a
// token's routed expert touches may be computed on the host; the rest of the misses are left to the copy-first
// queue (their miss was already recorded for the follower at its miss site, moe.cpp's promo_e) and, when no copy
// arrives this call, to the weight-ranked tail-skip rule the layer already runs.  A routed touch is one token times
// one of its n_used picks, so a decode token has 40 layers x 8 = 320 touches and lands about 16 of them here.
// DISABLED BY DEFAULT since 2026-12-11 (owner rig A/B): with --tail-skip 2 the quota dropped enough routed
// experts to rot output within 200 tokens, while tail-skip 0 stayed coherent. Opt-in only:
// HYPER_QWEN4_CPU_QUOTA=1. The share is deliberately well under a layer's GPU time so a host product can never
// become the token's critical path (the join is moe_add()'s cpu_experts_join).
constexpr double kCpuCompShare = 0.05;

// The quota's carry: `frac` is the sub-one credit that crosses layers so 5% accumulates instead of rounding to zero
// every layer, and `last_il` spots a new forward when the layer index goes back to 0.  Thread-local because an
// engine's layers run on one thread (the same rule the pipe sums above follow).
struct CpuCompCredit {
    double frac = 0.0;   ///< whole CPU assignments already spent; the fraction rides to the next layer
    int last_il = -1;    ///< the layer of the last moe() call, to reset at a forward's first layer
};
static thread_local CpuCompCredit g_cpu_comp;

// This call's whole CPU assignments: the 5% credit plus the sub-one fraction the last layer did not spend.  A
// forward's layers ascend, so a first layer, il == 0, or an il that went backwards starts a new forward.  Only
// the fraction (< 1) crosses a layer, so a late layer cannot bank a burst and the host can never spike above the
// share on one token.
bool cpu_comp_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_CPU_QUOTA");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

int cpu_comp_budget(int il, int n, int n_used) {
    if (!cpu_comp_on()) return 1 << 28;   // quota off: the caps below keep every miss, as before this slice
    if (g_cpu_comp.last_il < 0 || il == 0 || il < g_cpu_comp.last_il) g_cpu_comp.frac = 0.0;
    g_cpu_comp.last_il = il;
    const double credit = g_cpu_comp.frac + kCpuCompShare * (double) n * (double) n_used;
    const int whole = credit > 0.0 ? (int) credit : 0;   // floor: a partial credit never rounds up
    g_cpu_comp.frac = credit - (double) whole;
    return whole;
}

// Keep the highest-weighted `quota` entries of a CPU set and return the new count; the rest are the lowest and the
// caller counts them as tail drops.  The order kept is the order the set already had, so a revert-and-control run
// that keeps everything sees the same order.  `quota` is spent by the number actually assigned.
int cpu_comp_cap(CpuExpert* host, int n_host, int& quota) {
    const int allowed = std::min(n_host, quota);
    quota -= allowed;
    if (allowed >= n_host) return n_host;
    bool keep[kCpuRows * kMaxUsed] = {};
    for (int q = 0; q < allowed; ++q) {
        int best = -1;
        for (int i = 0; i < n_host; ++i) {
            if (keep[i]) continue;
            if (best < 0 || host[i].weight > host[best].weight) best = i;
        }
        if (best < 0) break;
        keep[best] = true;
    }
    int kept = 0;
    for (int i = 0; i < n_host; ++i)
        if (keep[i]) host[kept++] = host[i];
    return kept;
}

// The mixed card lane's CPU set is its miss list, in the router's own order; keep the highest weighted `quota` of
// it and let the caller count the rest as tail drops.  Bounded by the lane's own rr = rows * picks (card_rows(),
// never above kCpuRows * kMaxUsed).
int cpu_comp_cap_miss(qwen4::MixedMiss* miss, int n_miss, int& quota) {
    const int allowed = std::min(n_miss, quota);
    quota -= allowed;
    if (allowed >= n_miss) return n_miss;
    bool keep[kCpuRows * kMaxUsed] = {};
    for (int q = 0; q < allowed; ++q) {
        int best = -1;
        for (int i = 0; i < n_miss; ++i) {
            if (keep[i]) continue;
            if (best < 0 || miss[i].w > miss[best].w) best = i;
        }
        if (best < 0) break;
        keep[best] = true;
    }
    int kept = 0;
    for (int i = 0; i < n_miss; ++i)
        if (keep[i]) miss[kept++] = miss[i];
    return kept;
}

// HYPER_MOE_TIME=1: a decode step's host time inside moe(), split into the launch lane and the rest, printed once a
// request.  It is a diagnostic only: unset, none of it runs (the flag is read once at start-up).
bool moe_time_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_MOE_TIME");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

std::atomic<long long> g_moe_launch_ns{0};

std::atomic<long long> g_moe_launches{0};

namespace {

// HYPER_QWEN4_MOE_FUSED=1 (off by default): the grouped expert path's fused pair (kernels/misc/kernels.cu) in place of
// the gate+up, activation, Q8_1 image and down launches of a batch of cached experts.  One launch for gate+up+SwiGLU+
// Q8_1 and one for down, grouped by expert, whose every row is native_mmvq()'s bits (the arm's test, moe_fused_parity).
// Every layer the pair does not take - a mixed gate/up layer, weights that are not Q8_0 - keeps today's sequence
// byte for byte, so =0 is the control arm and an unset variable costs one bool a group.
bool moe_fused_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_MOE_FUSED");
        if (!v || !*v) return false;
        return (v[0] == '1' && !v[1]) || (v[0] == 'o' && v[1] == 'n' && !v[2]) ||
               (v[0] == 'y' && v[1] == 'e' && v[2] == 's' && !v[3]) ||
               (v[0] == 't' && v[1] == 'r' && v[2] == 'u' && v[3] == 'e' && !v[4]);
    }();
    return on;
}

// S10 (qwen4-upstream/q81-epilogue-s10-design.md): the routed MoE act and Q8_1 image in one launch.
// HYPER_QWEN4_Q81_EPILOGUE=1 exactly (off by default): the fused kernel writes the Q8_1 image directly and h_ is not
// written; a GELU layer and a width that is not a multiple of 32 keep today's act + quantize pair byte for byte, as
// does an unset variable (one cached bool a call).
bool q81_epilogue_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_Q81_EPILOGUE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// The pair's group table: one block of small arrays, laid out the way kernels.cu's moe_fused_q8_0() reads them and
// copied in one transfer.  `per` is at most kSlots (32), so 64 entries a group is never reached by a decode group;
// the block is the thread's (an engine's layers run on one thread) and lives as long as the process.
constexpr int kMoeFusedSlots = 64;
struct MoeFusedHost {
    const void* ptr[kMoeFusedSlots];          ///< the entry's expert blob, its gate at +0
    int32_t grp_expert[kMoeFusedSlots];       ///< the group's expert id: here the entry's index in `table`
    int32_t grp_start[kMoeFusedSlots + 1];    ///< the group's first entry
    int32_t ent_tok[kMoeFusedSlots];          ///< the entry's token row
    int32_t ent_slot[kMoeFusedSlots];         ///< the entry's row in q8_ and in the down output
};

struct MoeFusedTable {
    MoeFusedHost* d = nullptr;   ///< the block on the card; null when its one allocation failed
};

MoeFusedTable& moe_fused_table() {
    static thread_local MoeFusedTable t;
    if (t.d == nullptr) {
        void* p = nullptr;
        if (cudaMalloc(&p, sizeof(MoeFusedHost)) == cudaSuccess) t.d = static_cast<MoeFusedHost*>(p);
        else (void) cudaGetLastError();
    }
    return t;
}

// The persistent layer's own scratch (k_fused, ported): the device queue counters (zeroed once at
// alloc; the kernel's last block resets them to zero after every launch) and the per-entry down outputs.
// Allocated lazily on the engine thread, grown when a wider group needs more; never per launch.
struct MoePersistentScratch {
    int32_t* ctr = nullptr;    ///< moe_persistent_ctr_words(kMoeFusedSlots) words, zero on entry
    float* out = nullptr;      ///< kMoeFusedSlots entries x n_embd down rows
    size_t out_floats = 0;     ///< floats the out buffer currently holds
    int sm_count = 0;          ///< resolver-free SM count, read once (cudaDevAttrMultiProcessorCount)
    int device = -1;           ///< the card ctr/out/sm_count belong to; a second card must never inherit them
};

MoePersistentScratch& moe_persistent_scratch(int device, int n_embd) {
    static thread_local MoePersistentScratch s;
    if (s.device != device) {
        // The thread served another card before: free its buffers on that card, then start clean on this one.
        if (s.device >= 0 && (s.ctr != nullptr || s.out != nullptr)) {
            int cur = -1;
            (void) cudaGetDevice(&cur);
            if (cudaSetDevice(s.device) == cudaSuccess) {
                if (s.ctr != nullptr) cudaFree(s.ctr);
                if (s.out != nullptr) cudaFree(s.out);
            }
            if (cur >= 0) (void) cudaSetDevice(cur);
        }
        s.ctr = nullptr;
        s.out = nullptr;
        s.out_floats = 0;
        s.sm_count = 0;
        s.device = device;
    }
    if (s.ctr == nullptr) {
        if (cudaMalloc(&s.ctr, sizeof(int32_t) * (size_t) qwen4::moe_persistent_ctr_words(kMoeFusedSlots)) == cudaSuccess)
            cudaMemset(s.ctr, 0, sizeof(int32_t) * (size_t) qwen4::moe_persistent_ctr_words(kMoeFusedSlots));
        else { (void) cudaGetLastError(); s.ctr = nullptr; }
        int sm = 0;
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device) == cudaSuccess) s.sm_count = sm;
        else (void) cudaGetLastError();
    }
    const size_t need = (size_t) kMoeFusedSlots * (size_t) n_embd;
    if (s.out_floats < need) {
        if (s.out != nullptr) cudaFree(s.out);
        s.out = nullptr;
        s.out_floats = 0;
        if (cudaMalloc(&s.out, need * sizeof(float)) == cudaSuccess) s.out_floats = need;
        else (void) cudaGetLastError();
    }
    return s;
}

}  // namespace

// HYPER_MOE_TIME=1: the router fence of one layer, summed for the request, so the line names the layers that wait.
// Nothing touches it unless that flag was set at start-up.
std::atomic<long long> g_fence_ns[128];

// HYPER_EXPERT_OVERLAP=1 (default): moe() issues the next MoE layer's read-ahead from the lookahead scores
// moe_router() already copied to h_ahead_, so those bytes travel while this layer's card work runs, instead of
// blocking the pass when the next layer arrives.  It uses only pool_claim(), which skips a resident/kept/claimed
// expert and otherwise takes a victim slot and queues the read; a predicted or an actual miss still blocks in
// pool_take()'s wait (pool_state_ != 0), so the arm cannot change an answer, only when a byte moves.  The block it
// gates is the existing pool_ahead()/prefetch_ahead() path, so the default (on) is exactly today's behaviour and
// nothing regresses; HYPER_EXPERT_OVERLAP=0 is the serial control that A/B prices the overlap.  The seam is dormant
// when prefetch_k_ == 0 (no RAM pool and --ram-experts-mib held): that is the arming point, set in load.cpp.
bool expert_overlap_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_EXPERT_OVERLAP");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}

// HYPER_MOE_TIME=1: the read-ahead's own outcome over the request.  overlap_hit is a layer's host expert whose pool
// slot was already filled by an earlier layer's read-ahead (the read hid under card compute); overlap_miss is one
// still being read when the layer arrived, so the pass pays the wait, whose wall time is overlap_wait_us.  Updated
// only when the diagnostic flag is set; the counters cost a few relaxed adds otherwise, and nothing reads them.
// Defined with external linkage (outside this anonymous namespace) so adapt_half() in residency.cpp can print them.
}  // namespace

std::atomic<long long> g_overlap_hit{0};
std::atomic<long long> g_overlap_miss{0};
std::atomic<long long> g_overlap_wait_us{0};

// HYPER_MOE_TIME=1: the router doorbell poll's outcome over the request (doorbell fence audit 78d9fcdbd: a
// route_wait/fence near the 65536-poll bound's wall time proves nothing until the giveup/fallback frequency
// is known).  bell_fences counts fences that ran the bounded poll; of those, bell_ready served the fence from
// the mapped block, bell_bound exhausted the spin bound (closing read missed too) and took the event fallback,
// and bell_giveup took that fallback on the device give-up word (the cut-1 early exit).  A pending fence the
// block never engaged takes the fallback with no poll and is in none of them (router_fences still counts it).
// bell_max_poll is the most loop iterations one fence ran (the bound means the bound was reached, ready or
// not).  Plain integers, incremented only under moe()'s timed gate at sites the fence already takes - no
// atomics, no new syncs - and reset by the per-request print in residency.cpp, which declares them extern the
// same way it does the overlap book above.  State::giveups still lumps bound and giveup together; this split
// is the discriminator that lump cannot give.
long long g_bell_fences = 0;
long long g_bell_ready = 0;
long long g_bell_bound = 0;
long long g_bell_giveup = 0;
long long g_bell_max_poll = 0;

namespace {

// HYPER_QWEN4_DEVICE_ROUTE: the compiled default of the device-side grouped lane.  A decode layer whose every
// routed expert already has a VRAM slot keeps its routing on the card: route_card() writes the picks and weights
// into d_ids_/d_wts_, moe_card() dispatches the layer's experts from the card's own slot table, and moe_sum() sums
// them there.  The host reads no id inside such a pass and takes no fence on it.
//
// A layer one expert short keeps today's host route and today's fence.  That split is the slot table's, decided
// on the card by card_route_layer(): a null slot means a possible pick the CPU must serve, so the ids are needed
// on the host and the layer is demoted before a single launch.  No copy of ids comes back to decide it.
//
// =0 restores today's host routing byte for byte, the A/B's control arm.  The one compiled default is
// hyper::cli::kEnvDeviceRouteDefault in runtime/cli/defaults.hpp.
bool device_route_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_DEVICE_ROUTE");
        if (v != nullptr) return !(v[0] == '0' && v[1] == '\0');   // =0 is the control arm
        return cli::kEnvDeviceRouteDefault;
    }();
    return on;
}

// HYPER_QWEN4_CARD_ROUTE=1 is the older, explicit spelling of the same lane.  It stays so an operator's existing
// A/B still turns the lane on, and so the route_card truth test's source half keeps the flag it pins.
bool legacy_card_route() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_CARD_ROUTE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// Whether a layer may keep its routing on the card: the device lane's compiled default, or the old flag's ask.
bool card_route_arm() { return device_route_arm() || legacy_card_route(); }

// Whether the card has an id kernel for each of a layer's three expert formats: moe_card() routes with picks, so a
// format without one cannot be routed there at all.  Asked once a layer at the pass's gate, so an unsupported layer
// is not retried (and not counted) every call.
bool card_types_ok(const Layer& L) {
    return kernels::native_mmvq_ids_supported((int) L.gu_type) && kernels::native_mmvq_ids_supported((int) L.u_type) &&
           kernels::native_mmvq_ids_supported((int) L.d_type);
}

// HYPER_QWEN4_MIXED_ROUTE: the compiled default of the mixed lane.  The device route above still asks for a layer
// whose every expert is in VRAM, and on this 8 GB card no layer ever is - the cache holds a few dozen experts of a
// layer's 256 - so the gate was false for every layer and the card path never ran: 41 router fences a token at
// 11.2 ms of route wait.  The mixed lane keeps the picks and the weights on the card for every layer that has one
// resident expert, dispatches the resident picks from the card's own slot table, and hands the host only the picks
// that are not resident (the compaction in card_route.hpp), so the CPU serves those while the card computes the
// rest.  =0 restores today's host route and its fence byte for byte, the A/B's control arm.  The one compiled
// default is hyper::cli::kEnvMixedRouteDefault in runtime/cli/defaults.hpp.
bool mixed_route_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_MIXED_ROUTE");
        if (v != nullptr) return !(v[0] == '0' && v[1] == '\0');   // =0 is the control arm
        return cli::kEnvMixedRouteDefault;
    }();
    return on;
}

// The options whose answer the mixed lane would not reproduce, each of which keeps today's moe() path instead: a
// cache bias that changes the scores the host routes on, a block of guesses (its weights are the block's own), a
// split lane that moves host experts to the card, and a graph capture (host work under a capture is illegal).  The
// tail options are not among them any more: mixed_tail_plan() (card_route.hpp) applies the host path's own rule,
// from the same policy header moe() calls, to the picks the card cannot serve, so --tail-skip, --tail-skip auto and
// --skip-weight give this lane the answer moe() gives - residents exempt exactly as they are on the host, and a
// dropped pick left out of the host's list.  None of the refusals is on in the default decode, so the lane is the
// default and they are the fallback.  A RAM pool is not one of them: the lane takes a miss's bytes from the pool
// when its slot is ready and from the mapping when it is not, as the prompt path's row loop does.
bool mixed_options_ok(const Options& o, bool block, bool recording, bool split, bool split_stage) {
    if (block || recording || split || split_stage) return false;
    if (o.dump || o.cache_bias > 0.f) return false;
    return true;
}

// HYPER_QWEN4_ROUTER_FUSED_AHEAD=1 (exact 1 only, default OFF): with the one-launch router, keep the
// next layer's read-ahead alive.  router_fused_for() already passes prefetch_k_ > 0 (should_publish
// ignores it since 2026-12-10), but a successful fused launch returned from moe_router() before the
// read-ahead lin() below, so pool_ahead()/brain_prefetch() in moe() read a stale h_ahead_.  Armed, the
// fused launch publishes picks, weights, scores and input through the doorbell exactly as today, and
// moe_router() then runs only the read-ahead tail (its own lin() + async copy on st_, ordered by ev_
// as the unfused path is).  Unset, any other word: moe_router() returns from the fused launch exactly
// as it always did.  The next layer's gate keeps lin()'s own types: no fused-kernel refusal is added.
bool router_fused_ahead_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_ROUTER_FUSED_AHEAD");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
}  // namespace

void Engine::router_scores(const Layer& L, int n) { lin(L.gate_inp, xn_, rl_, n, xq_); }

void Engine::experts_act(const float* gu, float* h, int n_ff, int rows, float limit,
                         const ExpertScales* es) const {
    if (gelu_) geglu_rows(gu, h, n_ff, rows, st_, es);
    else swiglu_clamp_rows(gu, h, n_ff, rows, limit, st_, es);
}

namespace {
// HYPER_QWEN4_MMQ_ROWS=<n>: the owner's control arm for the batched MMQ path at a small row count.  kStageRows
// (32) is a legacy threshold, not a tile limit: it came from the prompt path, and a decode step carries at most
// Options::batch + 1 rows, so it never took MMQ and nobody knows whether MMQ wins there.  Set to 2 or more, the
// gate is also admitted at n >= that value, with every other condition batched() checks unchanged; unset keeps
// today's gate exactly, and n == 1 stays on the per-row path.  No row buffer here breaks below 32: the scratch,
// the row table, the q8_1 images and d_ids_/d_wts_ are all sized by rows_ (>= kStageRows), and the MMQ tile pads
// any row count, so the arm serves n from 2 up to rows_.  It is inert unless the load set L.mmq and mmq_
// (prompt_batch >= kStageRows).  A value past kStageRows changes nothing: n >= 32 already passed.
bool mmq_small_rows(int n) {
    static const int rows = [] {
        const char* v = std::getenv("HYPER_QWEN4_MMQ_ROWS");
        if (v == nullptr) return 0;
        char* end = nullptr;
        const long r = std::strtol(v, &end, 10);
        return end != v && r >= 2 && r <= 4096 ? (int) r : 0;
    }();
    return rows >= 2 && n >= rows;
}
}  // namespace

bool Engine::batched(const Layer& L, int n) const {
    // A batched decode call's rows are the step's published Row list (rows_of_), one row a sequence, so with two
    // or more runners active the call crosses sequences.  kStageRows (32) is never reached at concurrency, so the
    // grouped twin never fired there; admit it at 4 such rows - the point the per-(row,expert) read stops paying.
    // The term uses only what this call already carries: n, the published list and rows_cross().  It cannot admit
    // n == 1 (a single row never crosses), nor a prompt/window call (rows_of_ is null or one sequence's), so the
    // per-row path and the n >= kStageRows term are unchanged; mmq_small_rows() stays the owner's control arm.
    const bool multi_seq = n >= 4 && rows_of_ != nullptr && n_rows_of_ == n && qwen4::rows_cross(rows_of_, n);
    return mmq_ && L.mmq && (n >= kStageRows || multi_seq || mmq_small_rows(n));
}

int Engine::card_rows() const { return block_guess_ ? std::max(kSumRows, opt_.window * n_used_) : kSumRows; }

// HYPER_QWEN4_ROUTER_FUSED=1: the one-launch router (experts/router_fused.hpp).  It asks for everything the
// publication already asked for - an armed, engaged doorbell block and an eager call - and for the pieces the
// fused rule cannot reproduce: a cache bias that changes the scores the pick is made on, and a score dump.  A
// read-ahead (prefetch_k_ > 0) does not refuse it: should_publish() ignores prefetch_k_ (doorbell.hpp) and
// moe()'s fence waits ev_ before pool_ahead() reads h_ahead_.  The fused launch's early return used to skip
// the read-ahead tail below; HYPER_QWEN4_ROUTER_FUSED_AHEAD=1 keeps it (router_fused_ahead_on()).
bool Engine::router_fused_for(const Layer& L, int n) const {
    return router_fused::ready(doorbell_, doorbell_block_, n, n_expert_, n_embd_, n_used_, L.gate_inp.type) &&
           doorbell::should_publish(doorbell_, doorbell_block_, n, block_pass_, recording_, prefetch_k_) &&
           opt_.cache_bias <= 0.f && !opt_.dump;
}

// The router's scores, and the copies of them and of the experts' input to the host.
void Engine::moe_router(const Layer& L, int n) {
    g_dev_route.valid = false;   // a new routing: last layer's device picks are nobody's now
    // HYPER_SCHEDULE=1: the layer a preload is issued for, so pool_ahead()/prefetch_ahead() can turn "layer j,
    // d layers from here" into a deadline.  Arm off: not written, because nothing reads it.
    if (schedule_on_) sched_layer_ = (int) (&L - layers_.data());
    // HYPER_QWEN4_ROUTER_FUSED=1: one launch does the matvec, the softmax, the top-k and the publication.  A
    // refused launch falls through to the sequence below, which is unchanged for the off arm.  Armed with
    // HYPER_QWEN4_ROUTER_FUSED_AHEAD=1, a landed launch instead sets fused_done: the scores sequence below is
    // skipped and only the read-ahead tail at the end of this function runs, as it does unfused.
    bool fused_done = false;
    if (router_fused_for(L, n)) {
        if (doorbell_pending_ != 0) {   // release a publication moe() never consumed, as the block below does
            *doorbell_block_.h_sense = doorbell_pending_;
            *doorbell_block_.h_giveup = 0;
            doorbell_.consumed = doorbell_pending_;
            doorbell_pending_ = 0;
        }
        doorbell_.step += 1;
        *doorbell_block_.h_giveup = 0;
        *doorbell_block_.h_fb = 0;
        if (router_fused::launch(L.gate_inp.p, L.gate_inp.type, xn_, rl_, doorbell_block_, n, n_expert_, n_embd_,
                                 n_used_, doorbell_.consumed, doorbell_.step, st_)) {
            doorbell_pending_ = doorbell_.step;
            fused_step_ = doorbell_.step;
            if (!router_fused_ahead_on()) return;   // arm off: today's fused return, read-ahead skipped
            fused_done = true;   // armed: the doorbell carries this layer; fall to the read-ahead tail
        }
    }
    if (!fused_done) router_scores(L, n);   // the fused kernel already wrote rl_
    // HYPER_QWEN4_DOORBELL=1: the router's scores and the experts' input go to mapped pinned memory and moe()'s
    // fence polls one word instead of synchronising ev_.  Only a decode-sized, eager call publishes:
    // a prompt batch does not fit the mapped block, a recorded launch would bake one step's `want`, and the
    // read-ahead copy below is ordered by ev_ alone, so its layer keeps the event.  Everything else is copy2, as
    // today.  Structure from the reference decode/layer.cpp "THE DOORBELL"; the give-up arm is this engine's.
    bool published = false;
    if (!fused_done && doorbell::should_publish(doorbell_, doorbell_block_, n, block_pass_, recording_, prefetch_k_)) {
        // A publication moe() never consumed (the layer routed on the card) is released here, before the next ring,
        // so the device does not wait for a reader that will never come.
        if (doorbell_pending_ != 0) {
            *doorbell_block_.h_sense = doorbell_pending_;
            *doorbell_block_.h_giveup = 0;
            doorbell_.consumed = doorbell_pending_;
            doorbell_pending_ = 0;
        }
        doorbell_.step += 1;
        const uint32_t want = doorbell_.consumed;
        *doorbell_block_.h_giveup = 0;
        doorbell::publish_router(doorbell_block_, rl_, xn_, n, st_, want, doorbell_.step);
        doorbell_pending_ = doorbell_.step;
        published = true;
    }
    // HYPER_QWEN4_PREFILL_DEVICE_ROUTE=1: a prompt-sized call (above the doorbell block's 16 rows, so no
    // publication can take it) routes on the card and copies back only the picks and weights - at 1,024
    // rows 64 KiB against the 9,437,184 bytes of scores plus input the copy below moves - and moe() reads
    // them where it reads the fused router's picks.  route_card() is the prompt batch path's own device
    // route (rows.cpp: rl_ in, d_ids_/d_wts_ out, top-k and renormalise on the card), so the picks and
    // weights are the ones route() over the copied scores gives.  The input rows still come back whenever
    // an expert without a VRAM slot may fall to the CPU, whose experts read h_x_; with every expert
    // resident moe() builds no CPU entry and the copy is skipped.  A cache bias (it changes the scores
    // the pick is made on), a dump, a block pass and a recording keep the copy below byte for byte, as
    // does a refused allocation: the arm falls through and says so by copying exactly as today.
    bool device_routed = false;
    if (!fused_done && !published && qwen4::prefill_device_route_on() && n > doorbell::kMaxRows && n <= rows_ &&
        d_ids_ != nullptr && d_wts_ != nullptr && opt_.cache_bias <= 0.f && !opt_.dump && !block_pass_ &&
        !recording_) {
        const int il = (int) (&L - layers_.data());
        const int rr = n * n_used_;
        if (g_dev_route.cap < rr) {
            if (g_dev_route.h_ids) cudaFreeHost(g_dev_route.h_ids);
            if (g_dev_route.h_w) cudaFreeHost(g_dev_route.h_w);
            g_dev_route.h_ids = nullptr;
            g_dev_route.h_w = nullptr;
            g_dev_route.cap = 0;
            void* pi = nullptr;
            void* pw = nullptr;
            if (cudaHostAlloc(&pi, (size_t) rr * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
                cudaHostAlloc(&pw, (size_t) rr * sizeof(float), cudaHostAllocDefault) == cudaSuccess) {
                g_dev_route.h_ids = (int32_t*) pi;
                g_dev_route.h_w = (float*) pw;
                g_dev_route.cap = rr;
            } else {
                (void) cudaGetLastError();
                if (pi) cudaFreeHost(pi);
                if (pw) cudaFreeHost(pw);
            }
        }
        if (g_dev_route.cap >= rr && route_card(il, n, d_ids_, d_wts_)) {
            copy2(d_ids_, g_dev_route.h_ids, rr, d_wts_, g_dev_route.h_w, rr, st_);
            if (!all_cached()) copy2(xn_, h_x_, n * n_embd_, nullptr, nullptr, 0, st_);
            g_dev_route.rows = n;
            g_dev_route.il = il;
            g_dev_route.valid = true;
            device_routed = true;
        }
    }
    if (!fused_done && !published && !device_routed) copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
    if (prefetch_k_ <= 0 || block_pass_ || n > 16) return;
    size_t part = 0;
    for (size_t q = 0; q < 8; ++q)
        if (ev_ == ev_row_[q]) part = q;
    const size_t ne = (size_t) n_expert_;
    // the next MoE layer's router on this layer's input, for pool_ahead()
    int j = (int) (&L - layers_.data()) + 1;
    while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
    if (j >= n_layer_) return;
    float* d = ahead_dev_ + part * 16 * ne;
    lin(layers_[(size_t) j].gate_inp, xn_, d, n, xq_);
    ck(cudaMemcpyAsync(h_ahead_ + part * 16 * ne, d, (size_t) n * ne * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "read ahead");
}

// The routed experts of tokens that come a few at a time.  moe_router() is on its way, with ev_ behind it.  True
// when experts were computed on the CPU: their sum waits in h_cpu_ for moe_add().  `first` is run once, by the
// thread that hands the cached experts to the card and ahead of them.
bool Engine::moe(Layer& L, int il, int n, const std::function<void()>* first) {
    const size_t e_row = (size_t) n_embd_;
    const bool timed = moe_time_on();
    // kFamilies moe_pipeline: the CPU experts are posted here and joined in moe_add(), so this thread is free to
    // enqueue what comes next.  A window's halves take moe() on two threads at once and a prompt batch goes through
    // moe_rows(); both keep the blocking path.  HYPER_QWEN4_CPU_POST=1 asks for the post at the earliest point the
    // layer's ids and rows exist (cpu_post.hpp); unset keeps the deferred point below.
    const cpu_post::Plan post_plan = cpu_post::plan(moe_pipeline_, block_pass_, first != nullptr, n, kCpuRows,
                                                    windowed_ && halves_, kCpuPostRead);
    const bool pipe = post_plan.defer;
    const bool early_post = post_plan.early;
    moe_pipeline_drain();   // the layer before's posted job, if a caller ever left one: no-op in the ordinary flow
    // HYPER_EXPERT_FLOOR: the call's first MoE layer opens the bound sequence's routing pass, so re-mark its
    // remembered set before any expert of this pass is chosen.  The floor has to hold on every MoE path, or a
    // non-captured step (a halves window, a step without a capture) loses it.  A later layer is the same pass and
    // already re-marked; a halves window runs moe() on two threads and run() has re-marked it for both.
    {
        bool first_moe = true;
        for (int j = lo_; j < il; ++j)
            if (layers_[(size_t) j].moe) {
                first_moe = false;
                break;
            }
        if (first_moe && !(windowed_ && halves_)) floor_remark(bound_);
    }
    Clock::time_point t0 = Clock::now();
    const Clock::time_point host0 = t0;
    // The router fence polls its event instead of letting the driver block on it.  A blocking wait that is not
    // already satisfied costs a scheduler quantum on Windows, and this fence runs once a layer; the poll keeps the
    // thread awake for the microseconds the queue needs, then yields after 20,000 pauses.  HYPER_ROUTER_SPIN=0 is
    // the control arm that goes back to the blocking wait.
    static const bool router_spin = hyper::flag_on_by_default(std::getenv("HYPER_ROUTER_SPIN"));
    // HYPER_ROUTER_JOIN=0 is the control: the fence is taken here, at the top of moe(), as it always was.  On (the
    // default) it is taken at the first host read of what ev_ ordered - h_rl_ for the route, h_ahead_ for the
    // read-ahead - because nothing in between reads a card result: the drain of the layer before, the prompt
    // re-seed and the policy's prediction are host work, and the router's copy to the host lands under them.  The
    // arm moves when the host blocks, never what it reads: same scores, same ids, same weights.
    static const bool router_join = hyper::flag_on_by_default(std::getenv("HYPER_ROUTER_JOIN"));
    bool fenced = false;
    // HYPER_MOE_GUARD (2026-12-10): the bound is the array's own size, not n_layer_.  Block 40, the MTP
    // drafter, lives at index n_layer_ (layers_ has n_layer_ + 1 entries, clamp_exp_ too) and mtp.cpp calls
    // moe(L, n_layer_, 1) for it every draft step.  Refusing il >= n_layer_ silently dropped the drafter's
    // experts: expert_added stayed false, moe_add(1) was skipped, and the draft acceptance fell to ~14
    // percent, which is most of the decode slowdown.  Report an out-of-range layer once, not per step.
    if (il < 0 || il >= (int) layers_.size()) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "hyper: qwen4: moe: il=%d >= %d, refusing\n", il, (int) layers_.size());
        }
        return false;
    }
    const auto fence = [&]() {
        if (fenced) return;
        fenced = true;
        // HYPER_QWEN4_DOORBELL=1: the router published its scores and the experts' input into the mapped block, so
        // there is no copy on ev_ to wait for and no cudaEventSynchronize.  The host polls the device's ready word,
        // bounded; a give-up (or a block that was never eligible) falls back to the event and a plain D2H copy, the
        // exact bytes copy2 would have left.  Either way the consumed word is raised so the device may reuse the
        // block.  See runtime/doorbell.hpp.
        bool served = false;
        bool ev_done = false;   // the fallback below synchronised ev_ already: the poll after it would only re-ask
        if (doorbell_pending_ != 0) {
            const uint32_t want = doorbell_pending_;
            bool got = false;
            bool polled = false;    // HYPER_MOE_TIME book: the bounded poll below ran (the block was engaged)
            unsigned polls = 0;     // its iteration count, kept only under timed; the loop's i is the count
            if (doorbell::engaged(doorbell_, doorbell_block_, n)) {
                polled = true;
                // wait_ready()'s bounded poll, plus the device give-up word: publish_kernel writes giveup=1 and
                // returns without writing ready (doorbell.cu), so a giveup seen here means this step will never
                // publish and the rest of the bound is spin spent proving nothing.  Ready is still read first
                // every iteration (already published costs exactly wait_ready's first read), giveup only every
                // 16th, and the closing read matches wait_ready's.  Exiting here takes the same event fallback
                // below, earlier: ev_'s own synchronise still orders the device buffers it copies from.
                // HYPER_QWEN4_DOORBELL_BOUND (doorbell.hpp): the cut arm.  Unset, spin_bound() is kSpinBound, so
                // the loop is today's statement for statement; a smaller bound only reaches the closing read and
                // the single ev_ fallback below sooner - no second spin loop, no new sync, give-up word untouched.
                const unsigned spin_bound = doorbell::spin_bound();
                for (unsigned i = 0; i < spin_bound; ++i) {
                    if (timed) polls = i + 1;
                    if (*doorbell_block_.h_ready == want) {
                        got = true;
                        break;
                    }
                    if ((i & 15u) == 15u && *doorbell_block_.h_giveup != 0) break;
                    hyper::platform::cpu_relax();
                }
                if (!got) got = *doorbell_block_.h_ready == want;
            }
            // HYPER_MOE_TIME: the bell book for this fence.  The give-up word is the classifier below: the host
            // cleared it when the block was rung, so set here means the device gave up (the early exit, or the
            // word landing as the bound ran out); clear with a poll that ran means the bound was exhausted.
            if (timed && polled) {
                ++g_bell_fences;
                if ((long long) polls > g_bell_max_poll) g_bell_max_poll = (long long) polls;
            }
            if (got && *doorbell_block_.h_giveup == 0) {
                if (timed) ++g_bell_ready;
                std::memcpy(h_rl_, doorbell_block_.h_rl, (size_t) n * n_expert_ * sizeof(float));
                std::memcpy(h_x_, doorbell_block_.h_x, (size_t) n * n_embd_ * sizeof(float));
            } else {
                ++doorbell_.giveups;   // the bounded wait missed, or the device gave up: take the event arm
                if (timed) {
                    if (*doorbell_block_.h_giveup != 0)
                        ++g_bell_giveup;
                    else if (polled)
                        ++g_bell_bound;
                }
                ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
                ev_done = true;   // ev_ stays complete until moe_router's next layer re-records it (decode.cpp)
                ck(cudaMemcpy(h_rl_, rl_, (size_t) n * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost), "router");
                ck(cudaMemcpy(h_x_, xn_, (size_t) n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost), "router");
            }
            *doorbell_block_.h_giveup = 0;
            *doorbell_block_.h_sense = want;   // consumed: the device may ring the block again
            doorbell_.consumed = want;
            doorbell_pending_ = 0;
            served = true;
        }
        // A read-ahead copy was queued after the publication on the same stream (moe_router): the ready
        // word does not order it, and pool_ahead() below reads h_ahead_ right after this fence, so the
        // fence waits ev_ as well on that path (2026-12-10: publication with read-ahead ungated).
        if (!ev_done && (!served || (prefetch_k_ > 0 && !block_pass_ && n <= 16))) {
            if (router_spin) {
                for (unsigned long spins = 0; cudaEventQuery((cudaEvent_t) ev_) == cudaErrorNotReady; ++spins) {
                    if (spins < 20000ul) {
                        _mm_pause();
                    } else {
                        SwitchToThread();
                    }
                }
                (void) cudaGetLastError();   // cudaErrorNotReady from a poll is not an error
            } else {
                ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
            }
        }
        // Measured from the top of moe(), not from this call, so the wait figure stays comparable between the
        // arm and its control: both report how long the host was stalled after the router's copy was enqueued.
        const double fence_ms = ms_since(t0);
        ++stats_.router_fences;   // a fence taken: with HYPER_QWEN4_CARD_ROUTE this is the count a pass keeps
        stats_.route_wait_ms += fence_ms;
        if (timed) {
            const int slot = il >= 0 && il < 128 ? il : 127;
            g_fence_ns[slot].fetch_add((long long) (fence_ms * 1e6), std::memory_order_relaxed);
        }
    };
    // block_pass_ is the one caller that reads the scores in its very next statement; the arm off keeps the old
    // place for a same-binary A/B, and every other path defers the fence to the read that needs it.
    if (!router_join || block_pass_) fence();
    if (block_pass_) route_block(il, h_rl_, n);
    if (pool_ && prompt_rows_ >= 4096 && !block_pass_) {
        rekeep();
        pool_reseed();
    }
    // With the brain on (HYPER_BRAIN unset arms it, =0 disarms), the conductor decides the pool's preload/evict set at every routed layer and
    // replaces the stock top-k.  It is cheap per layer because its own cadence (set_layer_cadence, set at load)
    // records this layer's hits only; the clock, the heat decay and adapt() run once per token group.  Off, the
    // stock pool_ahead()/prefetch_ahead() block below is the old block unchanged - one bool test is the whole cost.
    // HYPER_EXPERT_OVERLAP=0 is the control: the block is skipped, so no layer's bytes move until the layer that
    // needs them asks, and the host read and the card compute stay serial as they were.
    // HYPER_MOE_GUARD (2026-12-10): prevent crash when n is invalid.
    if (n < 0 || n > rows_) {
        std::fprintf(stderr, "hyper: qwen4: moe: n=%d, rows_=%d, refusing\n", n, rows_);
        return false;
    }
    if (prefetch_k_ > 0 && !block_pass_ && n <= 16 && expert_overlap_on()) {   // as moe_router() asked for it
        // brain_prefetch() and pool_ahead() read h_ahead_, which was copied after the scores on the same stream,
        // so this is the first read that needs ev_: the host work above ran while the copy was landing.
        fence();
        size_t part = 0;
        for (size_t q = 0; q < 8; ++q)
            if (ev_ == ev_row_[q]) part = q;
        if (brain_on_) {
            brain_prefetch(il, n, part);   // the conductor's set, in its own order
        } else {
            int j = il + 1;
            while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
            if (j < n_layer_) {   // into slots, or with no pool into the file cache (HYPER_PREFETCH=1).
                if (pool_) pool_ahead(j, n, part, prefetch_k_);
                else prefetch_ahead(j, n, part, prefetch_k_);
            }
        }
    }

    // HYPER_EXPERT_CACHE=v2: the cross-layer predictor proposes this layer's experts from the previous MoE layer's
    // experts for the same rows.  It reads a host table only and is fed by layer_learn_row() below.
    if (policy_ && cache_gen_ >= 2 && pred_layer_ && !block_pass_ && n <= hyper::core::kPolicyLayerRows)
        policy_->layer_predict(il);

    // route() reads h_rl_ from here on, so this is the last point the fence can wait: everything between ev_ and
    // this line is host work, and the scores landed under it, so the wait is usually already satisfied.
    fence();
    // HYPER_QWEN4_VERIFY_DEVICE_HITS=1 (off by default; runtime/engine/experts/device_hits.hpp): the group's
    // resident hits are about to be planned here, on the host.  Ask whether the plan could be the device's
    // instead.  With the arm off this is skipped and the plan below is today's, byte for byte; with it on the
    // decision still keeps today's plan and names the blocker that keeps it there.  Nothing reads the answer
    // yet: C-2a's producer writes a plan on the card and compares it, and the launches that consume one read this
    // file's Cached array by pointer.
    if (qwen4::device_hits::armed()) {
        qwen4::device_hits::Facts facts;
        facts.rows = n;
        facts.top_k = n_used_;
        facts.expert_count = n_expert_;
        for (int e = 0; e < n_expert_; ++e)
            if (L.slot[(size_t) e] != nullptr) ++facts.resident_experts;
        facts.slot_table = d_slots_ != nullptr;
        facts.plan_ring = d_plan_ring_ != nullptr;   // C-2a allocates it armed-only at load (load/alloc.cpp)
        facts.all_resident = all_cached();
        facts.published = doorbell_pending_ != 0;
        facts.windowed = windowed_;
        facts.recording = recording_;
        facts.block_pass = block_pass_;
        const qwen4::device_hits::Decision hit_plan = qwen4::device_hits::decide(facts);
        static bool hit_plan_noted = false;   // a diagnostic arm until its consumer lands: say it once, not a layer
        if (!hit_plan_noted) {
            hit_plan_noted = true;
            std::fprintf(stderr,
                         "hyper: qwen4: device hits: layer %d stays on the host plan (%d of %d experts resident): "
                         "%s\n",
                         il, facts.resident_experts, n_expert_, hit_plan.blocker);
        }
    }
    // HYPER_QWEN4_ROUTER_FUSED=1: the picks and weights are already in the mapped block (router_fused_for() in
    // moe_router() launched them and the fence above has consumed the publication), so the loop below reads them
    // instead of running route() on the scores.  The device's fallback word takes today's route() when a probability
    // was not finite, so the arm can never order a score the old search would not have ordered the same way.
    const bool fused_picks = doorbell_block_.h_fb != nullptr && *doorbell_block_.h_fb == 0 &&
                             fused_step_ != 0 && fused_step_ == doorbell_.consumed && router_fused_for(L, n);
    // HYPER_QWEN4_PREFILL_DEVICE_ROUTE: moe_router() routed this layer on the card for a prompt-sized call
    // and copied only the picks (and, when a CPU expert may need them, the input rows).  The fence above
    // has ordered that copy - ev_ is recorded after moe_router() on the same stream - so the loop below
    // reads the picks where it read the fused router's.  Consumed once, by this layer: the next
    // moe_router() clears the mark before it refills the buffers, and no other layer reads them.
    const bool device_picks = qwen4::prefill_device_route_on() && g_dev_route.valid && g_dev_route.rows == n &&
                              g_dev_route.il == il && g_dev_route.h_ids != nullptr && g_dev_route.h_w != nullptr &&
                              opt_.cache_bias <= 0.f;
    if (device_picks) g_dev_route.valid = false;
    const float limit = clamp_exp_[(size_t) il];
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_);
    bool any_host = false;
    // A window's tokens together: the CPU reads an expert that several of them chose once.
    // HYPER_EXPERT_FLOOR: the sequence a row belongs to.  A step tags its rows (rows_of_); any other call has one
    // bound sequence.  The floor has to hold on every MoE path, or a non-captured step loses it.
    const auto floor_seq = [&](int row) -> int {
        if (rows_of_ && row < n_rows_of_) return rows_of_[row].seq;
        return bound_;
    };
    // HYPER_QWEN4_MISS_PROMOTE (default on): an expert this call must serve on the CPU is asked for at its own
    // miss, so its copy travels while the rest of this layer still runs instead of waiting for the next eval.
    // Only the miss is recorded in the row loop; the slot changes hands after it, so no row of this call moves
    // to another path and the answer keeps the bits it would have had.  Off (=0) asks nothing here and the next
    // eval's follow() decides, exactly as before.
    // A read keeps its slots still (a move inside its layer loop cost 3% of the reading speed, measured), and a
    // freeze or a speculative hold is an identity run: those three take today's next-eval ask.
    // Capture legality (2026-12-11, heat-on crash): a recording also takes the next-eval ask.  The end-of-call
    // promo grant below (heat scan included) mutates a slot, stores kAsked and wakes the follower; inside a
    // capture that races the graph being recorded, and promo_used's assign would allocate under it.  The
    // router pre-pass below already refuses recording by this same law; the promo now joins it.
    // HYPER_MOE_GUARD (2026-12-10): prevent crash when miss_promote state is invalid.
    const bool miss_promote = miss_promote_arm() && n_swap_ > 0 && !swap_.empty() && !block_pass_ &&
                              !freeze_experts_ && !spec_hold_ && !read_active_ && !recording_;
    // This call's routed experts, so their slots are never the ones handed over: a slot no launch of this layer
    // reads can be overwritten under it by the follower without racing the card.  Sized only with the arm on.
    std::vector<uint8_t> promo_used;
    int promo_e[kCpuRows * kMaxUsed];
    int n_promo = 0;
    if (miss_promote) promo_used.assign((size_t) n_expert_, 0);
    // HYPER_QWEN4_ROUTER_CACHE=1: ask for every distinct non-resident pick NOW, before a single hit launches
    // or waits.  Legality, from source: no earlier site can read the picks.  In moe_router() the fused
    // kernel writes them on st_ into the doorbell block and the unfused scores copy async (copy2) - the host
    // reads either only after this call's fence() above has consumed the publication / waited ev_ (the fence
    // at "route() reads h_rl_ from here on"); the card/mixed lanes never reach moe().  So the pre-pass sits
    // here, after that fence, and reads the picks from the same three sources the classification loop below
    // reads (fused doorbell words, device-route picks, route() over the scores - cache bias included), over
    // the WHOLE call: the victim scan needs the complete routed set, because a slot this call reads must
    // never be handed over, in any chunk.  Whole-call is why the arm is decode-sized only (n <= 16, the
    // doorbell cap): a prompt batch keeps today's end-of-call promo ask and pays no second routing pass.
    // The pre-pass observes nothing - no use_/recent_/policy counters move here; the loop below is their
    // only writer, so arm-on classification counts exactly what arm-off counts.  Refusals by name, each
    // keeping today's path: recording (a captured graph reads no new slot), freeze/speculative/read-active
    // (the miss-promote gates, shared), no swap table.  A router copy this touch does not wait for inline:
    // the classification below serves it on the host, or defers its claim behind the hits under
    // MOE_OVERLAP_MISS, exactly as a predicted copy is served.
    const bool router_cache = router_cache_arm() && miss_promote && !recording_ && n >= 1 && n <= 16 &&
                              n_used_ > 0 && n_used_ <= kMaxUsed;
    if (router_cache) {
        std::vector<uint8_t> router_used((size_t) n_expert_, 0);
        int router_cand[16 * kMaxUsed];
        int n_router_cand = 0;
        for (int t = 0; t < n; ++t) {
            int ids[kMaxUsed];
            float rw[kMaxUsed];
            if (fused_picks) {
                const size_t pk = (size_t) t * n_used_;
                for (int k = 0; k < n_used_; ++k) ids[k] = doorbell_block_.h_idx[pk + (size_t) k];
            } else if (device_picks) {
                const size_t pk = (size_t) t * n_used_;
                for (int k = 0; k < n_used_; ++k) ids[k] = g_dev_route.h_ids[pk + (size_t) k];
            } else {
                const float* scores = h_rl_ + (size_t) t * n_expert_;
                route(il, opt_.cache_bias > 0.f ? biased(L, scores) : scores, tok_ ? tok_[t] : -1, ids, rw,
                      route_tmp_.data());
            }
            for (int k = 0; k < n_used_; ++k) {
                const int e = ids[k];
                if (e < 0 || e >= n_expert_ || block_pass_) continue;
                if (router_used[(size_t) e] != 0) continue;
                router_used[(size_t) e] = 1;
                if (L.slot[(size_t) e] == nullptr && n_router_cand < 16 * kMaxUsed)
                    router_cand[n_router_cand++] = e;
            }
        }
        bool router_asked_any = false;
        for (int q = 0; q < n_router_cand; ++q)
            if (router_cache_ask(il, router_cand[q], router_used.data())) router_asked_any = true;
        if (router_asked_any) sched_plan_swaps();   // HYPER_SCHEDULE=1's window over these asks, as promo's
    }
    // HYPER_QWEN4_HEAT_EVICT: the session stamp every pick of this call takes.  One advance a call, by the call's
    // own token count, so the stamp is a written-token clock and not a pick counter: the picks of one call are one
    // moment (a genuine tie the coldest rule settles by rating), and a later call always outranks an earlier one.
    const int64_t heat_now = qwen4_heat_evict_arm() ? (heat_clock_ += n) : 0;
    // Owner order 2026-12-11: this call's CPU-compensation quota, in whole expert assignments.  The helper drips
    // 5% of a layer's routed touches in and carries only the sub-one fraction to the next layer.
    int cpu_quota = cpu_comp_budget(il, n, n_used_);
    for (int at = 0; at < n; at += kCpuRows) {
        const int m = std::min(kCpuRows, n - at);
        struct Cached {
            const uint8_t* slot;
            float w;
            int row;
            int e;
        };
        CpuExpert host[kCpuRows * kMaxUsed];
        Cached cached[kCpuRows * kMaxUsed];
        int32_t host_e[kCpuRows * kMaxUsed], host_k[kCpuRows * kMaxUsed];   // a host entry's expert and its place
        float host_rel[kCpuRows * kMaxUsed];   // and its weight's share of its token's experts' weight
        int n_host = 0, n_cached = 0;
        // The post's late marks and the pool wait.  Declared here because the early arm builds
        // them before the split lane; the off arm still builds them after the launches.
        uint8_t late[kCpuRows * kMaxUsed];
        bool any_late = false;
        // HYPER_QWEN4_MOE_OVERLAP_MISS: this chunk's in-flight picks, held out of cached[]/host[] until
        // their copies are claimed after the hits launch and the CPU post (claim_pending below).  The
        // deferral is refused by name where its ordering cannot be proven, and every refusal keeps
        // today's inline wait: off the pipe path the cached launch belongs to a CPU worker thread
        // (`meanwhile`) or to the `first` hook's half, a halves window claims from two threads at once,
        // a recording may not take the claim's stream ops late, and a freeze/speculative hold is an
        // identity split whose claim timing is part of its contract.  `pipe` already excludes the
        // block pass, a `first` hook, halves and rows past kCpuRows (cpu_post::plan).
        struct PendPick {
            float w;
            int row;
            int e;
        };
        struct PendClaim {
            Swap* s;
            int e;
        };
        PendPick pend_picks[kCpuRows * kMaxUsed];
        PendClaim pend_claims[kCpuRows * kMaxUsed];
        Cached pcached[kCpuRows * kMaxUsed];
        int n_pend_picks = 0, n_pend_claims = 0, n_pcached = 0;
        const bool overlap_miss = moe_overlap_miss_arm() && pipe && prefetch_on_ && !freeze_experts_ &&
                                  !spec_hold_ && !recording_;
        for (int t = 0; t < m; ++t) {
            int ids[kMaxUsed];
            float w[kMaxUsed];
            const float* scores = h_rl_ + (size_t) (at + t) * n_expert_;
            if (fused_picks) {
                const size_t pk = (size_t) (at + t) * n_used_;
                for (int k = 0; k < n_used_; ++k) {
                    ids[k] = doorbell_block_.h_idx[pk + (size_t) k];
                    w[k] = doorbell_block_.h_w[pk + (size_t) k];
                }
            } else if (device_picks) {
                const size_t pk = (size_t) (at + t) * n_used_;
                for (int k = 0; k < n_used_; ++k) {
                    ids[k] = g_dev_route.h_ids[pk + (size_t) k];
                    w[k] = g_dev_route.h_w[pk + (size_t) k];
                }
            } else {
                route(il, opt_.cache_bias > 0.f ? biased(L, scores) : scores, tok_ ? tok_[at + t] : -1, ids, w,
                      route_tmp_.data());
            }
            if (opt_.cache_bias > 0.f) {
                // --cache-bias: the biased scores chose the experts; the weights are the router's own, a softmax of
                // the scores it gave the chosen ones
                float mx = scores[ids[0]], sum = 0.f;
                for (int k = 1; k < n_used_; ++k) mx = std::max(mx, scores[ids[k]]);
                for (int k = 0; k < n_used_; ++k) sum += w[k] = std::exp(scores[ids[k]] - mx);
                for (int k = 0; k < n_used_; ++k) w[k] /= sum;
            }
            float w_all = 0.f;
            for (int k = 0; k < n_used_; ++k) w_all += w[k];
            // The partner memory: one observe per routed token per layer, here where the routing is already on the
            // host, and only while some expert is outside the cache (an all-resident cache needs no hint).
            if (!block_pass_ && !all_cached()) {
                uint16_t he[ExpertHint::kMaxN];
                const int hn = std::min(n_used_, ExpertHint::kMaxN);
                for (int k = 0; k < hn; ++k) he[k] = (uint16_t) ids[k];
                hint_.observe(il, he, hn);
            }
            // HYPER_EXPERT_CACHE=v2: the cross-layer table learns this row's pairs.  During a window the rows are
            // captures and teach nothing until keep() accepts them, but the row's ids are remembered so the next
            // layer can predict within the same window.  The token-window table learns a plain call's rows here;
            // a window's accepted rows are learned in keep(), where the kept count is known.
            if (policy_ && cache_gen_ >= 2 && !block_pass_) {
                if (n <= hyper::core::kPolicyLayerRows)
                    policy_->layer_learn_row(il, at + t, ids, n_used_, !spec_hold_);
                if (pred_context_ && !windowed_ && !spec_hold_)
                    policy_->context_learn_row(il, at + t, ids, n_used_);
            }
            for (int k = 0; k < n_used_; ++k) {
                // a block of guesses routed among fewer experts than a token takes: the rest weigh nothing
                if (block_pass_ && w[k] == 0.f) continue;
                // HYPER_MOE_GUARD (2026-12-10): prevent crash when ids are invalid.
                if (ids[k] < 0 || ids[k] >= n_expert_) continue;
                host_rel[n_host] = w_all > 0.f ? w[k] / w_all : 1.f;
                const size_t e = (size_t) ids[k];
                if (miss_promote) {
                    promo_used[e] = 1;   // the slot, if it is resident, is read by this layer and is no victim
                }
                // a block's guesses are not the answer's tokens: the cache is not filled by them
                if (!block_pass_) {
                    ++use_[(size_t) il * n_expert_ + e];
                    if (n_swap_ > 0) recent_[(size_t) il * n_expert_ + e] += 1.f;
                    // HYPER_QWEN4_HEAT_EVICT=1: session heat at the use_ site - one increment per routed
                    // touch, GPU hit and CPU serve alike (this loop precedes that split).  A spec capture
                    // counts here exactly as use_ does; keep()'s policy replay does not count again.  The
                    // stamp beside it is this call's heat_now: the coldest rule's tie-break reads the two.
                    if (qwen4_heat_evict_arm() && (size_t) il * n_expert_ + e < heat_use_.size() &&
                        (size_t) il * n_expert_ + e < last_fire_.size()) {
                        ++heat_use_[(size_t) il * n_expert_ + e];
                        last_fire_[(size_t) il * n_expert_ + e] = heat_now;
                    }
                    if (policy_) {
                        if (spec_capture_) {   // a guess's row: kept in a capture, observed only if keep() keeps it
                            const size_t si = ((size_t) il * (size_t) spec_rows_ + (size_t) (at + t)) * (size_t) n_used_ +
                                              (size_t) k;
                            if (si < spec_ids_.size()) spec_ids_[si] = (int32_t) e;
                            spec_valid_ = true;
                        } else if (!spec_hold_) {
                            policy_->observe((size_t) il * n_expert_ + e);
                            policy_->mark_pass((size_t) il * n_expert_ + e);
                            // HYPER_EXPERT_FLOOR: record the same expert for the sequence, so the non-captured
                            // MoE path keeps its floor too; the captured paths note it in keep()/keep_step().
                            floor_note(floor_seq(at + t), (int) ((size_t) il * n_expert_ + e));
                        }
                    }
                }
                // NVFP4's down scale goes on the weight (ExpertScales)
                const float we = L.h_s_down.empty() ? w[k] : w[k] * L.h_s_down[e];
                // R04: a predicted copy still on its way for this expert is waited on here, the first place its
                // weights are read, and nowhere earlier.  A copy that has already landed makes the wait free.
                // HYPER_QWEN4_MOE_OVERLAP_MISS: the wait moves behind the launches instead (claim_pending,
                // after the cached hits are on st_ and the CPU misses are posted).  The pick keeps the weight
                // and row it would have carried into cached[] today, one claim per distinct expert, and the
                // hit is still counted here exactly as the claimed slot below counts it.  Safe because the
                // only thread that can claim or reuse a swap entry during this call is this one (pipe
                // excludes the two-thread halves window; the follower only sends kAsked -> kSent), so the
                // recorded Swap* still names this expert's copy when it is waited on, and wait_and_claim's
                // stream wait on its done event is enqueued before the pending group's launches read the
                // slot - stream order, never a host read of the bytes.
                if (prefetch_on_ && !block_pass_ && !recording_ && !L.slot[e]) {
                    if (Swap* ps = in_flight_swap(il, (int) e)) {
                        if (overlap_miss && n_pend_picks < kCpuRows * kMaxUsed) {
                            if (!block_pass_ && cache_gen_ >= 2 && policy_) policy_->note_hit();
                            pend_picks[n_pend_picks++] = {we, at + t, (int) e};
                            bool seen = false;
                            for (int q = 0; q < n_pend_claims; ++q) seen = seen || pend_claims[q].e == (int) e;
                            if (!seen) pend_claims[n_pend_claims++] = {ps, (int) e};
                            continue;
                        }
                        // HYPER_QWEN4_ROUTER_CACHE (fixed 2026-12-11): a copy this call's pre-pass asked
                        // for is waited on and claimed exactly like a predicted copy.  The earlier
                        // exemption skipped the wait and host-served the touch on CPU while the follower
                        // wrote the slot - slow (26 t/s) and degraded output on the rig.  The win that
                        // remains is the ask itself: the copy starts at pick time, before classification,
                        // instead of at the end-of-call miss-promote.  MOE_OVERLAP_MISS still defers the
                        // claim behind the hits where eligible (the pending record above).
                        wait_and_claim(*ps);
                    }
                }
                if (const uint8_t* s = L.slot[e]) {
                    if (!block_pass_ && cache_gen_ >= 2 && policy_) policy_->note_hit();
                    // HYPER_QWEN4_ROUTER_CACHE: a resident hit on a leased slot is the counter the split
                    // controller reads (PENDING sim formula, pool.cpp).  The lease is not renewed here.
                    if (router_cache) {
                        const size_t hx = (size_t) il * (size_t) n_expert_ + e;
                        if (hx < router_mark_.size() && router_mark_[hx] != 0) ++router_hits_;
                    }
                    cached[n_cached++] = {s, we, at + t, (int) e};
                    continue;
                }
                if (!block_pass_ && cache_gen_ >= 2 && policy_) policy_->note_miss();
                host_e[n_host] = (int32_t) e;
                host_k[n_host] = k;
                host[n_host++] = {L.exp_gate + e * L.gu_stride, L.exp_up + e * L.u_stride, L.exp_down + e * L.d_bytes,
                                  we, t, L.h_s_gate.empty() ? 1.f : L.h_s_gate[e], L.h_s_up.empty() ? 1.f : L.h_s_up[e]};
                // The miss site: this expert is not resident and this call pays for it on the CPU either way, so
                // asking for its copy now costs the call nothing it was not already spending.
                if (miss_promote) {
                    const size_t px = (size_t) il * n_expert_ + e;
                    if (!coming_[px] && in_flight_swap(il, (int) e) == nullptr && n_promo < kCpuRows * kMaxUsed)
                        promo_e[n_promo++] = (int) e;
                }
            }
        }
        // Hyper's HYPER_ROUTE_TAIL_SKIP: an expert outside VRAM that every token here ranks at tail_skip or later
        // adds little to any of them, so it is not computed.  The others keep the weights the router gave them.
        // Options::skip_weight in place of the places: one whose weight is under that share of its token's experts'
        // weight, for every token here.  It keeps an expert the router weighs high at any place, and leaves out one it
        // weighs low at any place, so for the same change of the answers it leaves out more (docs/BACKENDS.md).
        const bool split_sel = split_moe_ && !block_pass_ && !pool_ && split_stage_ != nullptr;
        // HYPER_MOE_GUARD (2026-12-10): prevent crash when host arrays are invalid.
        if (n_host < 0 || n_host > kCpuRows * kMaxUsed) {
            std::fprintf(stderr, "hyper: qwen4: moe: tail guard n_host=%d\n", n_host);
            n_host = 0;
        }
        if (opt_.skip_weight > 0.f) {
            int kept = 0;
            int keep_i[kCpuRows * kMaxUsed];
            for (int i = 0; i < n_host; ++i) {
                // HYPER_MOE_GUARD: validate host_e before access.
                if (host_e[i] < 0 || host_e[i] >= n_expert_) continue;
                bool low = true;
                for (int j = 0; j < n_host && low; ++j) low = host_e[j] != host_e[i] || host_rel[j] < opt_.skip_weight;
                if (low) ++stats_.tail_experts;
                else {
                    keep_i[kept] = i;   // HYPER_SPLIT_MOE: the lane orders host[] by the router's place
                    host[kept++] = host[i];
                }
            }
            if (split_sel)
                for (int q = 0; q < kept; ++q) {
                    host_e[q] = host_e[keep_i[q]];
                    host_k[q] = host_k[keep_i[q]];
                    host_rel[q] = host_rel[keep_i[q]];
                }
            n_host = kept;
        } else if (opt_.tail_skip > 0 || opt_.tail_skip_auto) {
            int kept = 0;
            int keep_i[kCpuRows * kMaxUsed];
            hyper::core::TailDrop probe;
            probe.auto_mode = opt_.tail_skip_auto;
            probe.rows = n;
            probe.requested = opt_.tail_skip;
            for (int i = 0; i < n_host; ++i) {
                const bool low = hyper::core::tail_drops_all(probe, n_host, [&](int j, int& place, float& share) {
                    if (host_e[j] != host_e[i]) return false;   // another expert's entry for another token
                    place = host_k[j];
                    share = host_rel[j];
                    return true;
                });
                if (low) ++stats_.tail_experts;
                else {
                    keep_i[kept] = i;   // HYPER_SPLIT_MOE: the lane orders host[] by the router's place
                    host[kept++] = host[i];
                }
            }
            if (split_sel)
                for (int q = 0; q < kept; ++q) {
                    host_e[q] = host_e[keep_i[q]];
                    host_k[q] = host_k[keep_i[q]];
                    host_rel[q] = host_rel[keep_i[q]];
                }
            n_host = kept;
        }
        if (pool_) pool_take(L, il, host, n_host);
        // HYPER_MOE_GUARD (2026-12-10): prevent crash when host/expert pointers are invalid.
        if (n_host < 0 || n_host > kCpuRows * kMaxUsed) {
            std::fprintf(stderr, "hyper: qwen4: moe: pool guard n_host=%d\n", n_host);
            n_host = 0;
        }
        // HYPER_SPLIT_MOE: the lane takes the entries the router placed highest, up to kSplitRows, and the CPU
        // computes the rest.  The share is of host[]'s entries, rounded down and at least one, and the CPU keeps
        // one, so its array is never empty.  This is why the answer can move in the last bits: h_cpu_ now holds a
        // smaller group than it did.
        int n_split = 0;
        CpuExpert split_ex[kSplitRows];
        if (split_sel && n_host >= 2) {
            n_split = std::max(1, std::min(kSplitRows, (int) (split_share_ * (float) n_host)));
            if (n_split >= n_host) n_split = n_host - 1;
            bool taken[kCpuRows * kMaxUsed] = {};
            for (int j = 0; j < n_split; ++j) {
                int best = -1;
                for (int i = 0; i < n_host; ++i) {
                    if (taken[i]) continue;
                    if (best < 0 || host_k[i] < host_k[best] ||
                        (host_k[i] == host_k[best] && host_rel[i] > host_rel[best]))
                        best = i;
                }
                taken[best] = true;
                split_ex[j] = host[best];
            }
            int kept = 0;
            for (int i = 0; i < n_host; ++i)
                if (!taken[i]) host[kept++] = host[i];
            n_host = kept;
        }
        // Owner order 2026-12-11: cap the CPU compensation.  The split lane has already moved its experts to the
        // card, so host[] is now the CPU set and only this call's quota may run there.  The kept entries are the
        // router's highest weighted, so the dropped ones are the lowest - the weight-ranked rule tail_skip already
        // runs.  A dropped miss is not lost: it was recorded for the follower at its miss site (promo_e), so the
        // copy that makes it a GPU hit on its next touch is already asked; the drop only refuses to also pay for its
        // bytes on the host this call.  That is copy-first escalation, never an unbounded CPU queue.
        // The bound rides the tail rule, it does not replace it: an exact run (--tail-skip 0, no skip-weight) drops
        // nothing by contract, so the quota stands down there and the CPU computes every miss as it always did.
        const bool tail_drops = opt_.tail_skip > 0 || opt_.tail_skip_auto || opt_.skip_weight > 0.f;
        if (!block_pass_ && n_host > 0 && tail_drops) {
            const int kept = cpu_comp_cap(host, n_host, cpu_quota);
            stats_.tail_experts += n_host - kept;   // the named tail counter: a quota drop is a tail drop
            n_host = kept;
        }
        stats_.gpu_experts += n_cached + n_split;
        if (overlap_miss) stats_.gpu_experts += n_pend_picks;   // deferred picks are GPU experts, counted here as the claimed slot counts them below
        stats_.cpu_experts += n_host;
        // HYPER_MOE_GUARD (2026-12-10): prevent crash when stats are invalid.
        if (n_cached < 0 || n_cached > kCpuRows * kMaxUsed || n_split < 0 || n_split > kSplitRows) {
            std::fprintf(stderr, "hyper: qwen4: moe: stats guard n_cached=%d, n_split=%d\n", n_cached, n_split);
            n_cached = 0;
            n_split = 0;
        }
        // The post's inputs: the read-ahead queue for every routed expert whose bytes are still in
        // flight, and the late marks that decide which products go last.  Nothing here reads a card
        // result, so the early arm may build them before the split lane and the launches.
        const auto prepare = [&]() -> std::function<void(const uint8_t*)> {
            for (const PoolRead& r : pool_reads_) pool_queue(L, r.e, r.s, true);
            any_late = false;
            for (int i = 0; i < n_host && pool_; ++i) {
                const size_t v = pool_slot_of(il, host[i].gate);
                late[i] = v != SIZE_MAX && pool_state_[v].load(std::memory_order_acquire) != 0;
                any_late = any_late || late[i];
                // HYPER_MOE_TIME: the overlap book.  A host expert whose pool slot is already filled (state 0) was read
                // ahead by an earlier layer's pool_ahead() or is still resident from an earlier token, so its bytes hid
                // under card compute: an overlap_hit.  One whose slot is still being read (state 1/2), whether from the
                // read-ahead or from pool_take()'s own fresh claim this layer, makes the pass wait: an overlap_miss.
                if (timed && v != SIZE_MAX) {
                    if (late[i]) g_overlap_miss.fetch_add(1, std::memory_order_relaxed);
                    else g_overlap_hit.fetch_add(1, std::memory_order_relaxed);
                }
            }
            // A read that failed is made once more by one of the waiting threads, then through the mapping.  il is
            // taken by value: the pipeline keeps this lambda past this call, and the parameter would be gone.
            return std::function<void(const uint8_t*)>([&, il, timed](const uint8_t* gate) {
                const size_t v = pool_slot_of(il, gate);
                uint8_t st;
                const bool timing = timed && pool_state_[v].load(std::memory_order_acquire) != 0;
                const Clock::time_point w0 = timing ? Clock::now() : Clock::time_point{};
                while ((st = pool_state_[v].load(std::memory_order_acquire)) != 0) {
                    if (st == 2 && pool_state_[v].compare_exchange_strong(st, 3)) {
                        const size_t x = (size_t) pool_who_[v], e = x % (size_t) n_expert_;
                        PoolRead r{e, (int32_t) v, false};
                        pool_read(L, r);
                        if (!r.ok) {
                            uint8_t* p = pool_at(v);
                            std::memcpy(p, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                            std::memcpy(p + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                            std::memcpy(p + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
                        }
                        pool_state_[v].store(0, std::memory_order_release);
                        break;
                    }
                    if (!pool_help()) std::this_thread::yield();
                }
                // HYPER_MOE_TIME: the wall a pass waited on this expert's bytes after it was needed: the exposed host
                // read that the read-ahead was meant to hide.
                if (timing)
                    g_overlap_wait_us.fetch_add((long long) (ms_since(w0) * 1e3), std::memory_order_relaxed);
            });
        };
        const auto do_post = [&](const std::function<void(const uint8_t*)>& wait, Clock::time_point start) {
            // The job outlives this call: it owns copies of host[] and late[], and the wait lambda (which reads only
            // engine state and the gate pointer it is handed).  h_x_ and cpu are not touched again before moe_add().
            // HYPER_QWEN4_CPU_PIPE: the sum goes to a slot of its own, so the copy moe_add() queued for the layer
            // before (still reading its own slot) never meets this job's writes.  One buffer would have the next
            // layer's workers overwrite a cudaMemcpyAsync's source while the DMA engine reads it.
            // HYPER_MOE_GUARD (2026-12-10): prevent crash when h_cpu_ is invalid.
            if (h_cpu_ == nullptr) {
                std::fprintf(stderr, "hyper: qwen4: moe: h_cpu_ is null, refusing post\n");
                return;
            }
            float* out = h_cpu_ + (size_t) at * e_row;
            if (kCpuPipeRead) {
                if (g_pipe_sums.rows < (size_t) n) {
                    // Both slots may still be the source of an in-flight cudaMemcpyAsync from moe_add(): wait
                    // both slot events before the old pinned buffer goes back, never free under a live DMA read.
                    for (int b = 0; b < 2; ++b) {
                        if (g_pipe_sums.ev[b])
                            ck(cudaEventSynchronize((cudaEvent_t) g_pipe_sums.ev[b]), "cpu experts sum");
                    }
                    if (g_pipe_sums.second) {
                        ck(cudaFreeHost(g_pipe_sums.second), "cpu experts sum");
                        g_pipe_sums.second = nullptr;
                    }
                    ck(cudaHostAlloc((void**) &g_pipe_sums.second, (size_t) n * e_row * sizeof(float),
                                     cudaHostAllocDefault),
                       "cpu experts sum");
                    g_pipe_sums.rows = (size_t) n;
                }
                const int slot = cpu_pipe::next_slot(g_pipe_sums.slot);
                // The device may still be behind the copy this slot's last job fed: writing its rows now would hand
                // the DMA engine bytes from another layer.  The event is the copy's, so the wait is the copy's own
                // short read of 73 KiB, and usually already satisfied.
                if (!g_pipe_sums.ev[slot]) {
                    ck(cudaEventCreateWithFlags(&g_pipe_sums.ev[slot], cudaEventDisableTiming), "cpu experts sum");
                } else {
                    // Polled, not synchronised, as the router fence and the landed waits poll theirs: the same
                    // event (this slot's last copy, recorded in moe_add) waited to the same completion before
                    // the slot is written again.  A blocking wait costs a scheduler quantum on Windows when the
                    // short copy is still in flight; a landed copy answers the first query at once either way.
                    cudaError_t copied = cudaEventQuery((cudaEvent_t) g_pipe_sums.ev[slot]);
                    for (unsigned long spins = 0; copied == cudaErrorNotReady; ++spins) {
                        if (spins < 20000ul) {
                            _mm_pause();
                        } else {
                            SwitchToThread();
                        }
                        copied = cudaEventQuery((cudaEvent_t) g_pipe_sums.ev[slot]);
                    }
                    (void) cudaGetLastError();   // cudaErrorNotReady from a poll is not an error
                    ck(copied, "cpu experts sum");
                }
                g_pipe_sums.slot = slot;
                out = cpu_pipe::pick(slot, h_cpu_, g_pipe_sums.second) + (size_t) at * e_row;
            }
            pipe_out_ = out;
            pipe_t0_ = start;
            pipe_job_ = cpu_experts_post(*workers_, host, n_host, m, (int) L.gu_type, (int) L.u_type, (int) L.d_type,
                                         n_embd_, n_ff_exp_, h_x_ + (size_t) at * e_row, limit, gelu_, pipe_out_,
                                         any_late ? late : nullptr, wait, 0.f, 0.f);
        };
        // HYPER_QWEN4_CPU_POST=1: the layer's ids and its input rows exist here, so the workers start
        // while this thread still copies the split experts and hands the cached experts to the card.
        // HYPER_QWEN4_MOE_OVERLAP_MISS with a pending pick: the post moves to the launch site below,
        // after the hits are handed to the card and before the in-flight wait, so neither lane waits
        // on the follower while the other could be running.
        const bool overlap_pending = overlap_miss && n_pend_picks > 0;
        std::function<void(const uint8_t*)> wait;
        if (early_post && n_host > 0 && !overlap_pending) do_post(prepare(), Clock::now());
        // The launches cost this thread more than they cost the card, so each one less counts.  The cached experts
        // go kSlots at a time, a launch a stage for all of them: gate and up, the activation, its quantization,
        // down.  Then one launch adds up to kSumRows of them into their tokens' rows, in the order they came.  A
        // format without a kernel for several matrices gets the four launches an expert.
        // HYPER_MOE_GUARD (2026-12-10): prevent crash when launches are invalid.
        if (xq_ == nullptr || q8_ == nullptr || g_ == nullptr || h_ == nullptr || d_ == nullptr || fo_ == nullptr) {
            std::fprintf(stderr, "hyper: qwen4: moe: launch guard null check: xq=%p q8=%p g=%p h=%p d=%p fo=%p\n",
                        (void*)xq_, (void*)q8_, (void*)g_, (void*)h_, (void*)d_, (void*)fo_);
        }
        // Nothing else goes to the stream until the CPU experts are done, so one of their threads hands these to
        // the card meanwhile: on this thread they held the CPU experts up.
        const auto launch_some = [&](Cached* list, int count, bool run_first) {
            const Clock::time_point l0 = Clock::now();
            const int launch_n = 1;
            if (split_) cudaSetDevice(device_);   // one of the experts' threads, which every card's engine shares
            if (run_first && first && at == 0) (*first)();
            int n_cached = count;
            const size_t ff = (size_t) n_ff_exp_, q8_row = kernels::native_q8_1_bytes(n_ff_exp_);
            // the scratch holds rows_ experts' values, and a launch's down rows stay inside one add_scaled's kSumRows
            // HYPER_QWEN4_GEMV_GROUP: force per>=1 to avoid the 1-row-per-block occupancy trap at decode (87 GB/s
            // of 448). The native_mmvq_slots_warp_kernel uses ROWS=2 in the kernel, and per>=1 gives 1-2 output
            // rows a block. At decode rows_=1, per=1 is the occupancy problem: 1-row per block = 1-2 warps active
            // = 87 GB/s. The card gets more occupancy with ROWS=2. The xq_/q8_ reads are pointer arithmetic, not
            // buffer bounds; d_ is card_rows()*n_embd_ which is kSumRows=32. Safe at decode: per cannot exceed
            // rows_ because gate_up.x[j] = xq_ + c.row * xq_row and xq_ is sized from rows_.
            // HYPER_SLOTS_WARP occupancy fix (2026-12-10): the ROWS=2 kernel in native_mmvq.cu widened the
            // wide-path condition to work<=2*WARP, so gate/up (work=64) now uses ROWS=2 instead of falling
            // to ROWS=1. This doubles occupancy from ~150 MB to ~300 MB active.
            // HYPER_QWEN4_GEMV_GROUP v3 (2026-12-10 audit): default 32 = kSlots when the wide kernel is
            // present (most caps it to 8 otherwise), so a verify window's cached experts go through one
            // slots launch a stage instead of four groups of eight.  =1 is the old per-entry control.
            static const int gemv_group = [] {
                const char* v = std::getenv("HYPER_QWEN4_GEMV_GROUP");
                if (!v) return 32;
                const int n = std::atoi(v);
                return n >= 1 ? n : 32;
            }();
            const int most = kernels::native_mmvq_slots_wide() ? kSlots : 8;
            // per cannot exceed rows_ because the xq_ buffer is sized from rows_: at decode rows_=1, per stays 1.
            // The ROWS=2 occupancy win from SLOTS_WARP still applies even at per=1 (2 output rows a block).
            const int per = gemv_group >= most ? most : gemv_group >= 1 ? gemv_group : 1;
            // Grouped decode (2026-12-10): per_eff is NOT clamped to rows_. The group buffers are sized by
            // ENTRIES (rows_ x n_used_ experts) in alloc.cpp - g_/h_ above, q8_ at its alloc - while xq_ stays
            // per token row and is indexed by c.row, which repeats across one token's experts. The old rows_
            // clamp forced per_eff=1 at decode rows_=1, so native_mmvq_slots (m>1) never fired: 8 experts a
            // layer took 8 lonely launches instead of one slots launch, the 87 GB/s occupancy wall. Now a
            // token's 8 cached experts ride one launch (m = min(per, remaining)), the column-major sibling of
            // the prompt path's grouping. HYPER_QWEN4_GEMV_GROUP=1 is the per-entry control arm.
            const int per_eff_real = per < 1 ? 1 : per;
            ScaledRows sum{};
            // HYPER_MOE_GUARD (2026-12-10): prevent crash when n_cached is invalid.
            if (n_cached < 0 || n_cached > kCpuRows * kMaxUsed) {
                std::fprintf(stderr, "hyper: qwen4: moe: cached guard n_cached=%d\n", n_cached);
                n_cached = 0;
            }
            // An eviction (the phase swap's shrink_cache) nulls slots after this call's cached list was
            // built.  Compact the list first: a null slot skipped mid-group (the old continue) left that
            // group member's pointers zero while m still counted it, and the slots launch dereferenced
            // null on device (0xC0000005 after a phase swap, 2026-12-10).  Evicted entries drop out of
            // the cached lane; their rows contribute nothing this step rather than crashing the process.
            {
                int kept = 0;
                for (int i = 0; i < n_cached; ++i)
                    if (list[i].slot != nullptr) list[kept++] = list[i];
                if (kept < n_cached) {
                    std::fprintf(stderr, "hyper: qwen4: moe: dropped %d evicted cached experts\n",
                                 n_cached - kept);
                    n_cached = kept;
                }
            }
            for (int i0 = 0; i0 < n_cached; i0 += per_eff_real) {
                const int m = std::min(per_eff_real, n_cached - i0);
                kernels::MmvqSlots gate_up{}, up{}, down{};
                for (int j = 0; j < m; ++j) {
                    const Cached& c = list[i0 + j];
                    if (c.slot == nullptr) continue;  // unreachable after the compaction above
                    gate_up.w[j] = c.slot;
                    gate_up.x[j] = (const uint8_t*) xq_ + (size_t) c.row * xq_row;
                    gate_up.y[j] = g_ + (size_t) j * 2 * ff;
                    up.w[j] = c.slot + L.gu_bytes;
                    up.x[j] = gate_up.x[j];
                    up.y[j] = gate_up.y[j] + ff;
                    down.w[j] = c.slot + L.gu2();
                    down.x[j] = (const uint8_t*) q8_ + (size_t) j * q8_row;
                    down.y[j] = d_ + (size_t) ((i0 + j) % kSumRows) * e_row;
                }
                // HYPER_QWEN4_MOE_FUSED=1: the group's gate+up+SwiGLU+Q8_1 and its down in two launches, grouped by
                // expert, each row native_mmvq's bits (kernels/misc/kernels.cu).  A group is one entry an expert here:
                // a decode call's cached experts are one token each, so deduplicating two tokens that share an expert
                // is a device grouping pass this arm does not have yet (TODO).  Everything else - a mixed gate/up
                // layer, a type the pair does not carry (moe_fused_supported), an NVFP4 expert's scales - keeps the
                // sequence below unchanged.
                bool fused = false;
                float* pers_out = nullptr;   // the persistent layer's per-entry down rows, when it ran
                // HYPER_QWEN4_MOE_PERSISTENT (k_fused, ported in kernels/moe/moe_persistent.cu): the whole
                // group - gate/up, SwiGLU+Q8_1, down - in ONE persistent launch over a device work queue; the grid is
                // min(units, 4 CTAs/SM). On by default (=0/off/no; moe_persistent.hpp); a refused shape or failed scratch keeps
                // the sequence below byte for byte. The group table reuses MoeFusedHost's arrays: entry j's
                // expert slot is table[j], so ent_expert[j] = j exactly as the fused pair reads grp_expert.
                if (qwen4::moe_persistent_on() && !L.mixed() && L.h_s_gate.empty() && L.h_s_up.empty() && m >= 1 &&
                    m <= kMoeFusedSlots &&
                    qwen4::moe_persistent_supported(n_embd_, n_ff_exp_, (uint32_t) L.gu_type, (uint32_t) L.d_type)) {
                    MoePersistentScratch& ps = moe_persistent_scratch(device_, n_embd_);
                    if (ps.ctr != nullptr && ps.out != nullptr && ps.sm_count >= 1) {
                        if (MoeFusedHost* d = moe_fused_table().d) {
                            MoeFusedHost h{};
                            for (int j = 0; j < m; ++j) {
                                h.ptr[j] = list[i0 + j].slot;
                                h.grp_expert[j] = j;
                                h.ent_tok[j] = list[i0 + j].row;
                                h.ent_slot[j] = j;
                            }
                            ck(cudaMemcpyAsync(d, &h, sizeof(MoeFusedHost), cudaMemcpyHostToDevice, cs(st_)),
                               "moe persistent group table");
                            qwen4::MoePersistentArgs pa;
                            pa.gu_type = (int) L.gu_type;
                            pa.d_type = (int) L.d_type;
                            pa.table = d->ptr;
                            pa.ent_expert = d->grp_expert;
                            pa.ent_tok = d->ent_tok;
                            pa.ent_slot = d->ent_slot;
                            pa.xq = xq_;
                            pa.hq = q8_;            // one Q8_1 image an entry (n_ff/32 blocks x 36 B), ent_slot-strided
                            pa.out = ps.out;        // one n_embd down row an entry, ent_slot-strided
                            pa.ctr = ps.ctr;
                            pa.n_entries = m;
                            pa.n_embd = n_embd_;
                            pa.n_ff = n_ff_exp_;
                            pa.sm_count = ps.sm_count;
                            pa.up_off = L.gu_bytes;
                            pa.gu_row = L.gu_bytes / (size_t) n_ff_exp_;
                            pa.down_off = L.gu2();
                            pa.d_row = L.d_bytes / (size_t) n_embd_;
                            pa.limit = limit;
                            if (qwen4::moe_persistent_launch(pa, st_)) {
                                pers_out = ps.out;
                                fused = true;   // the group is done; the !fused sequence below is skipped
                            }
                        }
                    }
                }
                if (!fused && moe_fused_arm() && !L.mixed() && L.h_s_gate.empty() && L.h_s_up.empty() && m >= 1 &&
                    m <= kMoeFusedSlots &&
                    moe_fused_supported((int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_)) {
                    if (MoeFusedHost* d = moe_fused_table().d) {
                        MoeFusedHost h{};
                        for (int j = 0; j < m; ++j) {
                            h.ptr[j] = list[i0 + j].slot;
                            h.grp_expert[j] = j;
                            h.grp_start[j] = j;
                            h.ent_tok[j] = list[i0 + j].row;
                            h.ent_slot[j] = j;
                        }
                        h.grp_start[m] = m;
                        ck(cudaMemcpyAsync(d, &h, sizeof(MoeFusedHost), cudaMemcpyHostToDevice, cs(st_)),
                           "moe fused group table");
                        MoeFusedArgs fa;
                        fa.gu_type = (int) L.gu_type;
                        fa.d_type = (int) L.d_type;
                        fa.table = d->ptr;
                        fa.grp_expert = d->grp_expert;
                        fa.grp_start = d->grp_start;
                        fa.ent_tok = d->ent_tok;
                        fa.ent_slot = d->ent_slot;
                        fa.xq = xq_;
                        fa.hq = q8_;
                        fa.out = d_ + (size_t) (i0 % kSumRows) * e_row;
                        fa.n_groups = m;
                        fa.n_embd = n_embd_;
                        fa.n_ff = n_ff_exp_;
                        fa.up_off = L.gu_bytes;
                        // A ROW of each matrix, not the matrix: see the prompt site in rows.cpp (410 refusals a
                        // request until 2026-12-10, because the matrix size was passed as the row stride).
                        fa.gu_row = L.gu_bytes / (size_t) n_ff_exp_;
                        fa.down_off = L.gu2();
                        fa.d_row = L.d_bytes / (size_t) n_embd_;
                        fa.limit = limit;
                        fused = moe_fused_q8_0(fa, st_);
                    }
                }
                if (!fused) {
                // a mixed layer's gate and up are each a matrix of n_ff rows of its own type, up's into the second half
                const int gu_rows = L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_;
                const bool one = m > 1 && kernels::native_mmvq_slots((int) L.gu_type, gate_up, m, n_embd_, gu_rows, st_);
                // HYPER_QWEN4_SPLITK=<n>: one entry is one output row's dot over a whole expert matrix, so the
                // single-kernel GEMV leaves most of the card idle (measured 87 GB/s of 448 on sm_86).  The arm
                // splits that dot across n blocks and joins the partials in one fixed tree; a refused shape or
                // format enqueues nothing and the sequence below runs exactly as before.
                const bool split_armed = !one && kernels::native_mmvq_splitk() > 1;
                for (int j = 0; j < m && !one; ++j) {
                    if (split_armed &&
                        kernels::native_mmvq_splitk_run((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j],
                                                        n_embd_, gu_rows, 1, splitk_, splitk_floats_, st_))
                        continue;
                    kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], n_embd_, gu_rows, 1,
                                         st_);
                }
                if (L.mixed()) {
                    const bool one_u = m > 1 && kernels::native_mmvq_slots((int) L.u_type, up, m, n_embd_, n_ff_exp_, st_);
                    for (int j = 0; j < m && !one_u; ++j) {
                        if (split_armed &&
                            kernels::native_mmvq_splitk_run((int) L.u_type, up.w[j], up.x[j], up.y[j],
                                                            n_embd_, n_ff_exp_, 1, splitk_, splitk_floats_, st_))
                            continue;
                        kernels::native_mmvq((int) L.u_type, up.w[j], up.x[j], up.y[j], n_embd_, n_ff_exp_, 1, st_);
                    }
                }
                ExpertScales es = expert_scales(L);
                for (int j = 0; j < m && (es.gate || es.up); ++j) es.e[j] = list[i0 + j].e;
                // S10 (q81-epilogue-s10-design.md section 3), site 2: the same gate as site 1 - the arm set, a SwiGLU
                // layer and a width that is whole 32-value blocks.  Otherwise today's act + quantize pair byte for byte.
                const bool q81_epi = q81_epilogue_arm() && !gelu_ && n_ff_exp_ % 32 == 0;
                if (q81_epi)
                    experts_act_q8_1(g_, nullptr, q8_, n_ff_exp_, m, limit, es, false, st_);
                else
                    experts_act(g_, h_, n_ff_exp_, m, limit, &es);
                if (!q81_epi)
                    kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_, m, st_);
                if (!(m > 1 && kernels::native_mmvq_slots((int) L.d_type, down, m, n_ff_exp_, n_embd_, st_)))
                    for (int j = 0; j < m; ++j) {
                        if (split_armed &&
                            kernels::native_mmvq_splitk_run((int) L.d_type, down.w[j], down.x[j], down.y[j],
                                                            n_ff_exp_, n_embd_, 1, splitk_, splitk_floats_, st_))
                            continue;
                        kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_exp_, n_embd_, 1,
                                             st_);
                    }
                }   // !fused
                for (int j = 0; j < m; ++j) {
                    const Cached& c = list[i0 + j];
                    const int k = (i0 + j) % kSumRows;
                    // HYPER_MOE_GUARD: validate cached pointer before access.
                    if (c.slot == nullptr) continue;
                    sum.x[k] = pers_out != nullptr ? pers_out + (size_t) j * e_row : down.y[j];
                    sum.acc[k] = fo_ + (size_t) c.row * e_row;
                    sum.w[k] = c.w;
                    if (k == kSumRows - 1 || i0 + j == n_cached - 1) add_scaled(sum, k + 1, n_embd_, st_);
                }
            }
            if (timed) {
                g_moe_launch_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - l0).count(),
                                          std::memory_order_relaxed);
                g_moe_launches.fetch_add(1, std::memory_order_relaxed);
            }
        };
        const std::function<void()> launch = [&] { launch_some(cached, n_cached, true); };
        // HYPER_QWEN4_MOE_OVERLAP_MISS: wait on and claim each distinct in-flight copy once, then build
        // the pending group from the slots the claims installed.  Called only after the resident hits
        // are enqueued on st_ and the CPU post is out, so the follower's remaining transfer and the
        // kAsked spin run under card and worker work already issued.  wait_and_claim enqueues the
        // copy's done event on st_ before claim_swap, and the pending launches below enqueue after it,
        // so no launch reads a slot ahead of its copy in stream order; the hits launched before the
        // wait read only slots that were resident at classification, which no swap in flight targets
        // (a victim's slot is cleared when its copy is asked, before any of those slots was read).
        // A claimed expert with no slot would mean the entry changed hands under the deferral - the
        // gates above exclude every thread that could claim or reuse it - so refuse by name instead of
        // letting the launch compaction below drop the pick in silence.
        const auto claim_pending = [&]() {
            for (int q = 0; q < n_pend_claims; ++q) {
                wait_and_claim(*pend_claims[q].s);
                if (L.slot[(size_t) pend_claims[q].e] == nullptr)
                    throw std::runtime_error(
                        "hyper: qwen4: moe overlap-miss: claimed expert has no slot");
            }
            for (int q = 0; q < n_pend_picks; ++q)
                pcached[n_pcached++] = {L.slot[(size_t) pend_picks[q].e], pend_picks[q].w, pend_picks[q].row,
                                        pend_picks[q].e};
        };

        // The next layer's router wait is what makes h_cpu_ free to write again.
        float* cpu = h_cpu_ + (size_t) at * e_row;
        if (n_host == 0) {
            if (overlap_pending) {
                if (n_cached > 0) launch_some(cached, n_cached, true);
                claim_pending();
                if (n_pcached > 0) launch_some(pcached, n_pcached, false);
            } else {
                launch();
            }
            std::fill(cpu, cpu + (size_t) m * e_row, 0.f);
            continue;
        }
        any_host = true;
        // HYPER_MOE_GUARD (2026-12-10): prevent crash when host experts are invalid.
        if (n_host < 0 || n_host > kCpuRows * kMaxUsed) {
            std::fprintf(stderr, "hyper: qwen4: moe: host guard n_host=%d\n", n_host);
            n_host = 0;
        }
        // Everything is on st_, so it is in order with the cached experts' launches and with moe_add(), which call()
        // runs after moe() returns.  The lane has its own scratch, so it never reads a row the cached lane is
        // writing on its worker thread.
        if (n_split > 0) {
            // HYPER_MOE_GUARD (2026-12-10): prevent crash when split experts are invalid.
            if (n_split < 0 || n_split > kSplitRows) {
                std::fprintf(stderr, "hyper: qwen4: moe: split guard n_split=%d\n", n_split);
                n_split = 0;
            }
            const size_t step = L.gu_step, down_at = pad((size_t) kSplitRows * step);
            const size_t ff = (size_t) n_ff_exp_, q8_row = kernels::native_q8_1_bytes(n_ff_exp_);
            // The wait here is for reuse of h_split_, not for a result: the previous group's copies only have to
            // finish before this thread writes the buffer again, and by then they usually have.  The event is
            // polled, as the router fence polls ev_, and the thread waits only while a copy is really still
            // reading it; pool_ is null here, so the bytes come from the mapping, as stage()'s get() takes them.
            cudaError_t split_ready = cudaEventQuery((cudaEvent_t) ev_split_);
            for (unsigned long spins = 0; split_ready == cudaErrorNotReady; ++spins) {
                if (spins < 20000ul) {
                    _mm_pause();
                } else {
                    SwitchToThread();
                }
                split_ready = cudaEventQuery((cudaEvent_t) ev_split_);
            }
            (void) cudaGetLastError();   // cudaErrorNotReady from a poll is not an error
            ck(split_ready, "split experts");
            for (int j = 0; j < n_split; ++j) {
                const CpuExpert& x = split_ex[j];
                const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n) {
                    if (!read_file(dst, src, n)) std::memcpy(dst, src, n);
                };
                get(h_split_ + (size_t) j * step, x.gate, L.gu_bytes);
                get(h_split_ + (size_t) j * step + L.gu_bytes, x.up, L.u_bytes);
                get(h_split_ + down_at + (size_t) j * L.d_bytes, x.down, L.d_bytes);
            }
            ck(cudaMemcpyAsync(split_stage_, h_split_, (size_t) n_split * step, cudaMemcpyHostToDevice, cs(st_)),
               "split experts");
            ck(cudaMemcpyAsync(split_stage_ + down_at, h_split_ + down_at, (size_t) n_split * L.d_bytes,
                               cudaMemcpyHostToDevice, cs(st_)), "split experts");
            ck(cudaEventRecord((cudaEvent_t) ev_split_, cs(st_)), "split experts");
            // No cudaStreamWaitEvent on ev_split_ here: the copies above and every launch below are on cs(st_)
            // (cs() is the identity cast, runtime.hpp), so stream order already runs them after the copies.  The
            // recorded event is for the next group's host-side reuse guard above, not for this stream.
            kernels::MmvqSlots gate_up{}, up{}, down{};
            for (int j = 0; j < n_split; ++j) {
                gate_up.w[j] = split_stage_ + (size_t) j * step;
                gate_up.x[j] = (const uint8_t*) xq_ + (size_t) (at + split_ex[j].row) * xq_row;
                gate_up.y[j] = g_split_ + (size_t) j * 2 * ff;
                up.w[j] = split_stage_ + (size_t) j * step + L.gu_bytes;
                up.x[j] = gate_up.x[j];
                up.y[j] = gate_up.y[j] + ff;
                down.w[j] = split_stage_ + down_at + (size_t) j * L.d_bytes;
                down.x[j] = (const uint8_t*) q8_split_ + (size_t) j * q8_row;
                down.y[j] = d_split_ + (size_t) j * e_row;
            }
            // as the cached lane builds them: one launch for several matrices where the card has the kernel, else one
            // a matrix
            const int gu_rows = L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_;
            const bool one = n_split > 1 && kernels::native_mmvq_slots((int) L.gu_type, gate_up, n_split, n_embd_,
                                                                       gu_rows, st_);
            for (int j = 0; j < n_split && !one; ++j)
                kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], n_embd_, gu_rows, 1,
                                     st_);
            if (L.mixed()) {
                const bool one_u = n_split > 1 && kernels::native_mmvq_slots((int) L.u_type, up, n_split, n_embd_,
                                                                             n_ff_exp_, st_);
                for (int j = 0; j < n_split && !one_u; ++j)
                    kernels::native_mmvq((int) L.u_type, up.w[j], up.x[j], up.y[j], n_embd_, n_ff_exp_, 1, st_);
            }
            ExpertScales es = expert_scales(L);
            for (int j = 0; j < n_split && (es.gate || es.up); ++j)
                es.e[j] = (int32_t) ((split_ex[j].gate - L.exp_gate) / (std::ptrdiff_t) L.gu_stride);
            // The gate|up rows keep their 2 * n_ff_exp_ layout; the activated rows are the n_ff_exp_ block after them.
            float* act = g_split_ + (size_t) kSplitRows * 2 * ff;
            // S10 (q81-epilogue-s10-design.md section 3), site 3: the same gate as site 1 - the arm set, a SwiGLU
            // layer and a width that is whole 32-value blocks.  Otherwise today's act + quantize pair byte for byte.
            const bool q81_epi = q81_epilogue_arm() && !gelu_ && n_ff_exp_ % 32 == 0;
            if (q81_epi)
                experts_act_q8_1(g_split_, nullptr, q8_split_, n_ff_exp_, n_split, limit, es, false, st_);
            else
                experts_act(g_split_, act, n_ff_exp_, n_split, limit, &es);
            if (!q81_epi)
                kernels::native_quantize_q8_1(act, q8_split_, n_ff_exp_, n_split, st_);
            if (!(n_split > 1 && kernels::native_mmvq_slots((int) L.d_type, down, n_split, n_ff_exp_, n_embd_, st_)))
                for (int j = 0; j < n_split; ++j)
                    kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_exp_, n_embd_, 1, st_);
            ScaledRows sum{};
            for (int j = 0; j < n_split; ++j) {
                sum.x[j] = down.y[j];
                sum.acc[j] = fo_ + (size_t) (at + split_ex[j].row) * e_row;
                sum.w[j] = split_ex[j].weight;
            }
            add_scaled(sum, n_split, n_embd_, st_);
        }
        t0 = Clock::now();
        // In the deferred path the launches are handed to the card here, on this thread, before the CPU work is
        // posted: everything on st_ is then in order, and the cached experts' kernels run beside the workers'
        // products.  The early arm has already posted, ahead of the split lane.
        // HYPER_QWEN4_MOE_OVERLAP_MISS with a pending pick: the resident hits go to the card first, the CPU
        // post goes out next (the early post above stood down for this chunk), and only then is the
        // in-flight copy waited on and claimed and its group launched behind them on st_.
        if (!overlap_pending && pipe && n_cached > 0) launch();
        const std::function<void()>* meanwhile =
            pipe ? nullptr : (n_cached > 0 || (first && at == 0) ? &launch : nullptr);
        // HYPER_MOE_GUARD (2026-12-10): prevent crash when launch is invalid.
        if (m < 0 || m > kCpuRows || h_cpu_ == nullptr) {
            std::fprintf(stderr, "hyper: qwen4: moe: launch guard m=%d, kCpuRows=%d\n", m, kCpuRows);
            if (overlap_pending) {
                if (n_cached > 0) launch_some(cached, n_cached, true);
                claim_pending();
                if (n_pcached > 0) launch_some(pcached, n_pcached, false);
            } else if (n_cached > 0) {
                launch();
            }
            continue;
        }
        if (overlap_pending) {
            if (n_cached > 0) launch_some(cached, n_cached, true);
            wait = prepare();
            do_post(wait, t0);
            claim_pending();
            if (n_pcached > 0) launch_some(pcached, n_pcached, false);
        } else if (!early_post) {
            wait = prepare();
            if (pipe) {
                do_post(wait, t0);
            } else {
                cpu_experts(*workers_, host, n_host, m, (int) L.gu_type, (int) L.u_type, (int) L.d_type, n_embd_,
                            n_ff_exp_, h_x_ + (size_t) at * e_row, limit, gelu_, cpu, meanwhile,
                            any_late ? late : nullptr, &wait, expert_situ_b_, expert_situ_lb_);
                stats_.cpu_ms += ms_since(t0);
            }
        }
        pool_reads_.clear();
    }
    if (n_promo > 0) {
        // The miss was decided in the loop above; the slot changes hands here, after every row of this call has
        // been launched, so the answer of this call is the one it would have had either way.  A copy is asked for
        // by acquiring a swap-table entry (growing the table when none is free - bookkeeping never bounds this
        // ask) and the victim's slot: the physical budget is the victim slot, and no VRAM is allocated.
        // Under swap_m_ so two engine threads (a halves window) and the follower cannot hand over the same
        // slot twice.
        bool asked = false;
        {
            std::lock_guard<std::mutex> l(swap_m_);
            const size_t ne_p = (size_t) n_expert_;
            for (int q = 0; q < n_promo; ++q) {
                const int e = promo_e[q];
                const size_t x = (size_t) il * ne_p + (size_t) e;
                if (L.slot[(size_t) e] != nullptr || coming_[x] != 0) continue;
                // First touch is the point.  follow()'s floor (`recent_[x] < kSwapMin`, 2) skipped a first
                // touch, because the miss site already raised recent_ to 1 by the time the ask is made; that
                // is why only a second miss ever got a copy asked, and the first touch stayed cold.  This list
                // holds only experts THIS call missed and computed on the CPU, so every entry has already
                // paid for its bytes once and its copy is the one that makes the next touch a GPU hit.  The
                // floor stays where it guards a general admission (follow() in decode.cpp, the cache-size
                // pass in cache_size.cpp); it is not applied to this path.
                //
                // Thrash bound, stated honestly: with no reuse every miss asks one copy and evicts the
                // least-rated resident, so a streaming workload pays one slot's copy bandwidth per miss.
                // That bandwidth is the brake's cost, never unbounded: victim = least-rated (promo_used keeps
                // every expert this call routed, is_protected() and imminent() keep the protected and the
                // due-again-now), worth_swap() may refuse the copy, and swap_wins() (or the 1.25x/1.15x
                // classic rule) may refuse the replacement.  The bookkeeping entry is acquired grow-on-
                // demand below, so it never refuses: an expert that cannot justify a replacement still
                // fails worth_swap()/swap_wins() and is not copied.
                if (policy_ && !policy_->worth_swap(x)) continue;
                // The least rated resident this call did not route, never one the pass protects and never one its
                // own rhythm says is due again now.  HYPER_QWEN4_ROUTER_CACHE: an expired router lease (mark
                // set, TTL out - pool.cpp) goes before every other resident here too; the exclusions above
                // still bind it, and the arm off keeps no marks, so this scan is today's statement for it.
                // HYPER_QWEN4_HEAT_EVICT=1: the same coldest rule the pool.cpp ask scans run - session count
                // ascending, then the older last fire, then the least rating - inside each class (an expired
                // lease first, then the ordinary resident).  One law picks every VRAM victim this engine takes;
                // this scan was the one ranking that still answered to rating alone.  Arm off: statement for
                // statement the least-rated scan this site has always run.
                int victim = -1;
                double best = 0.0;
                int victim_exp = -1;
                double best_exp = 0.0;
                const bool heat_on = qwen4_heat_evict_arm() && !heat_use_.empty();
                uint32_t heat_best = (std::numeric_limits<uint32_t>::max)();
                uint32_t heat_best_exp = (std::numeric_limits<uint32_t>::max)();
                int64_t fire_best = (std::numeric_limits<int64_t>::max)();
                int64_t fire_best_exp = (std::numeric_limits<int64_t>::max)();
                for (int o = 0; o < n_expert_; ++o) {
                    const size_t xo = (size_t) il * ne_p + (size_t) o;
                    if (L.slot[(size_t) o] == nullptr || coming_[xo] != 0 || promo_used[(size_t) o] != 0) continue;
                    if (policy_ && (policy_->is_protected(xo) || policy_->imminent(xo))) continue;
                    const double r = expert_rating(il, xo);
                    if (!heat_on) {
                        if (xo < router_mark_.size() && router_mark_[xo] != 0 &&
                            router_until_[xo] <= answer_written_ && (victim_exp < 0 || r < best_exp)) {
                            victim_exp = o;
                            best_exp = r;
                        }
                        if (victim < 0 || r < best) {
                            victim = o;
                            best = r;
                        }
                        continue;
                    }
                    const uint32_t h = xo < heat_use_.size() ? heat_use_[xo] : 0u;
                    const int64_t f = xo < last_fire_.size() ? last_fire_[xo] : 0;
                    const bool expired_lease = xo < router_mark_.size() && router_mark_[xo] != 0 &&
                                               router_until_[xo] <= answer_written_;
                    if (expired_lease && (victim_exp < 0 || h < heat_best_exp ||
                                          (h == heat_best_exp &&
                                           (f < fire_best_exp || (f == fire_best_exp && r < best_exp))))) {
                        victim_exp = o;
                        best_exp = r;
                        heat_best_exp = h;
                        fire_best_exp = f;
                    }
                    if (victim < 0 || h < heat_best ||
                        (h == heat_best && (f < fire_best || (f == fire_best && r < best)))) {
                        victim = o;
                        best = r;
                        heat_best = h;
                        fire_best = f;
                    }
                }
                if (victim_exp >= 0) {
                    victim = victim_exp;
                    best = best_exp;
                }
                if (victim < 0) continue;
                const size_t xo = (size_t) il * ne_p + (size_t) victim;
                if (victim_exp >= 0) {
                    // An expired router lease: releasable here first, no admission margin.  Its mark is
                    // swept by the next router ask for this layer (pool.cpp).
                } else if (heat_on && heat_best == 0) {
                    // HYPER_QWEN4_HEAT_EVICT: never used this session, dies margin-free (ask_vram's rule).
                } else if (policy_) {
                    const float b = (float) L.slot_bytes;
                    if (!policy_->swap_wins(x, b, xo, b, best_il_.empty() ? 0.f : best_il_[(size_t) il], n_swap_))
                        continue;
                } else {
                    // the classic rule follow() runs without a policy: 1.25x the resident's rating, and 1.15x more
                    // against a workhorse in the layer's top used slice
                    double need = kPromoteRatingMargin;
                    if ((size_t) il < used_thresh_.size() && used_raw(il, xo) > used_thresh_[(size_t) il])
                        need *= kPromoteRatingGuard;
                    if (expert_rating(il, x) < need * best) continue;
                }
                Swap* s = swap_acquire_locked();   // grows when none is free; swap_m_ held above
                s->il = il;
                s->e = e;
                uint8_t*& given = L.slot[(size_t) victim];
                s->slot = given;
                given = nullptr;
                staged_il_ = -1;   // the staging buffer holds what was not cached
                coming_[x] = 1;
                s->from = -1;
                if (!pool_of_.empty()) {
                    const int32_t v = pool_of_[x];
                    if (v >= 0 && pool_state_[(size_t) v].load(std::memory_order_acquire) == 0) {
                        s->from = v;
                        ++pool_pin_[(size_t) v];
                    }
                }
                s->takes = -1;
                s->gets = -1;
                s->pin = -1;
                s->ahead = false;        // a miss is not a prediction: the copy goes through the rotating buffers
                s->sched_start = -1.0;   // ordered below when HYPER_SCHEDULE is on
                s->mapped = !pool_ || (x < kept_.size() && kept_[x] != 0);
                if (policy_) policy_->note_evicted(xo);
                // The pool handover the follower completes, the same three fields follow() sets: the resident given
                // up becomes the CPU's, and the one that comes in leaves kept_ for it.
                if (pool_ && s->from >= 0 && xo < kept_.size() && kept_[xo] == 0) s->gets = (int64_t) xo;
                if (pool_ && x < kept_.size() && kept_[x] != 0) {
                    kept_[x] = 0;
                    kept_[xo] = 1;
                    s->takes = (int64_t) xo;
                }
                s->at.store(Swap::kAsked);
                asked = true;
            }
            if (asked) swap_cv_.notify_all();   // lanes mode: wakes the dispatcher, which hands copies to their own lane cv
        }
        // HYPER_SCHEDULE=1: plan this window with the copies just asked for, so add_checked() counts a copy the
        // lane cannot place.  Arm off it is one false test; nothing reads the plan.
        if (asked) sched_plan_swaps();
    }
    if (timed) {
        stats_.moe_host_ms += ms_since(host0);
        stats_.moe_launch_ms += (double) g_moe_launch_ns.exchange(0, std::memory_order_relaxed) / 1e6;
        stats_.moe_launches += g_moe_launches.exchange(0, std::memory_order_relaxed);
    }
    return any_host;
}

// The CPU's experts of n tokens into the routed experts' sum, joined first when moe() posted them.  The join is the
// deferred one: it sits at the point the buffer is consumed, so the axpy never reads the job's slot while the
// workers write it.  That point is here and not one layer on, because layer_tail() of this same layer is what
// consumes fo_ (hc_combine(r_, fo_, ...)), so the sum must be on st_ before that launch is queued.  What the pipe
// arm can defer is the buffer's reuse: moe()'s next post takes the other slot, and the slot's copy event is waited
// on before that buffer is written again, so a cudaMemcpyAsync never reads rows a worker is writing.
void Engine::moe_add(int n) {
    const float* src = h_cpu_;
    int copied_slot = -1;
    if (pipe_job_ != 0) {
        src = pipe_out_;
        copied_slot = g_pipe_sums.slot;
        cpu_experts_join(*workers_, pipe_job_);
        pipe_job_ = 0;
        pipe_out_ = nullptr;
        stats_.cpu_ms += ms_since(pipe_t0_);
    }
    // The sum goes up as an async copy, not as a kernel reading pinned host memory: a zero-copy read costs a PCIe
    // round trip a load, measured at 1.9 ms for a row on the reference rig, against about 10 us for the copy.
    if (n > 0 && d_cpu_ != nullptr) {
        ck(cudaMemcpyAsync(d_cpu_, src, (size_t) n * (size_t) n_embd_ * sizeof(float), cudaMemcpyHostToDevice,
                           cs(st_)),
           "cpu experts");
        // The copy is the only reader of that slot once the job is joined; the event says when it is done, so the
        // pipe's next post may not write the rows under it (moe() waits on it before reusing the slot).
        if (kCpuPipeRead && copied_slot >= 0 && g_pipe_sums.ev[copied_slot])
            ck(cudaEventRecord((cudaEvent_t) g_pipe_sums.ev[copied_slot], cs(st_)), "cpu experts sum");
        src = d_cpu_;
    }
    axpy(src, 1.f, fo_, n * n_embd_, true, st_);
}

void Engine::moe_pipeline_drain() {
    if (pipe_job_ != 0) {
        cpu_experts_join(*workers_, pipe_job_);
        pipe_job_ = 0;
        pipe_out_ = nullptr;
        stats_.cpu_ms += ms_since(pipe_t0_);
    }
}

// With every routed expert in VRAM, a few tokens' experts are routed on the card and found there by its picks
// (moe_card()), so a layer never waits for the host.  The cache's slots go to the card again when they changed.
bool Engine::card_moe(int n) {
    const bool arm = card_route_arm();
    if ((!all_cached() && !arm) || !d_slots_ || n * n_used_ > card_rows() || opt_.dump) return false;
    // HYPER_CARD_ROUTING: one call in 128 copies its routing back; fold_card_ids() feeds it to the policy once,
    // at the next run() or step(), after the sync that has already ordered the copies.  -1 marks the slots no layer
    // wrote, so a layer that routes on the host this call is not fed a stale expert.
    card_learn_now_ = false;
    if (policy_ && card_route_learn_ && !spec_hold_ && !block_pass_) {
        card_learn_now_ = (++card_seen_ % 128) == 0;
        if (card_learn_now_ && h_card_ids_)
            std::fill(h_card_ids_, h_card_ids_ + (size_t) n_layer_ * kStageRows * n_used_, (int32_t) -1);
    }
    // HYPER_QWEN4_DEVICE_ROUTE (or the old HYPER_QWEN4_CARD_ROUTE): not every layer is resident.  A wholly resident
    // layer takes the old whole-layer lane (L.card = 1, and the graph paths above ask for exactly that).  A layer
    // with some of its experts in VRAM takes the mixed lane (HYPER_QWEN4_MIXED_ROUTE, L.card = 2): the card routes
    // it, the resident picks run there and the misses are the CPU's list.  A layer with no resident expert, or one
    // an option the lane cannot reproduce covers, keeps the host route and its fence.  With neither lane available
    // the call falls back to the old path before a single launch is made.
    if (!all_cached()) {
        int resident = 0;
        const bool mixed_arm = mixed_route_arm();
        const bool mixed_ok = mixed_options_ok(opt_, block_pass_, recording_, split_moe_,
                                              split_stage_ != nullptr);
        for (int il = lo_; il < hi_; ++il) {
            Layer& L = layers_[(size_t) il];
            if (!L.moe) continue;
            const bool ok = qwen4::card_route_layer(arm, n_expert_, L.slot.data(), n, n_used_, card_rows(), true) &&
                            card_types_ok(L);
            // The mixed lane's own gate: one resident expert is enough, and the picks that are not resident are the
            // CPU's list.  A layer with none has nothing for the card to compute and keeps the host path.
            int have = 0;
            for (int e = 0; e < n_expert_; ++e)
                if (L.slot[(size_t) e] != nullptr) ++have;
            const bool part =
                !ok && mixed_arm && card_types_ok(L) && mixed_ok &&
                qwen4::mixed_route_layer(true, d_slots_ != nullptr, n_expert_, n, n_used_,
                                         std::min(card_rows(), kMaxUsed), have);
            if (!ok && !part) {
                if (L.card == 1 || L.card == 2) L.card = -1;
                continue;
            }
            if (part) {
                // No slot row is uploaded here: moe_card() rebuilds it for this layer, because a miss needs a
                // resident slot to read (its weight is zero, so the bytes do not matter) and card_moe() does not
                // know which resident slot moe_card() will pick.  L.card = 2 is the mixed lane's mark, and it is
                // deliberately not 1: every graph path above asks for 1, so a layer whose CPU work is host work
                // never enters a recording.
                if (L.card == 1) L.card = -1;
                if (L.card != 2) L.card = 2;
                ++resident;
                continue;
            }
            // the card's row of the table must hold this layer's slots before any launch reads it
            if (h_slots_.empty()) h_slots_.assign((size_t) (n_layer_ + 1) * n_expert_, nullptr);
            void** row = h_slots_.data() + (size_t) il * n_expert_;
            if (!std::equal(L.slot.begin(), L.slot.end(), row)) {
                std::copy(L.slot.begin(), L.slot.end(), row);
                ck(cudaMemcpy(d_slots_ + (size_t) il * n_expert_, row, (size_t) n_expert_ * sizeof(void*),
                              cudaMemcpyHostToDevice),
                   "expert slots");
            }
            if (L.card != 1) L.card = 1;
            ++resident;
        }
        stats_.card_layers += resident;
        return resident > 0;
    }
    bool same = !h_slots_.empty();
    for (int il = lo_; il < hi_ && same; ++il) {
        const Layer& L = layers_[(size_t) il];
        for (int e = 0; e < n_expert_ && same && L.moe; ++e)
            same = h_slots_[(size_t) il * n_expert_ + e] == L.slot[(size_t) e];
    }
    if (!same) {
        h_slots_.assign((size_t) (n_layer_ + 1) * n_expert_, nullptr);
        for (int il = lo_; il < hi_; ++il)
            if (layers_[(size_t) il].moe)
                std::copy(layers_[(size_t) il].slot.begin(), layers_[(size_t) il].slot.end(),
                          h_slots_.begin() + (ptrdiff_t) il * n_expert_);
        ck(cudaMemcpy(d_slots_, h_slots_.data(), h_slots_.size() * sizeof(void*), cudaMemcpyHostToDevice),
           "expert slots");
    }
    stats_.card_layers += n_moe_;
    return true;
}

// The host half of the graph split (HYPER_QWEN4_GRAPH_SPLIT, runtime/engine/graph_split.hpp): the class gate, the
// slot row upload, the mixed lane's pinned buffer growth and residency row.  Never captured; kNone means this
// layer keeps moe() and its fence, and every branch that refuses here is today's path byte for byte.
Engine::CardCut Engine::moe_card_plan(Layer& L, int il, int n) {
    if (L.card == 0) return CardCut::kNone;
    const int rr = n * n_used_;
    const bool whole = all_cached();
    bool mixed = false;
    if (!whole) {
        if (!qwen4::card_route_layer(card_route_arm(), n_expert_, L.slot.data(), n, n_used_, card_rows(),
                                     d_slots_ != nullptr)) {
            int have = 0;
            for (int e = 0; e < n_expert_; ++e)
                if (L.slot[(size_t) e] != nullptr) ++have;
            if (!mixed_route_arm() ||
                !qwen4::mixed_route_layer(true, d_slots_ != nullptr, n_expert_, n, n_used_,
                                          std::min(card_rows(), kMaxUsed), have) ||
                !mixed_options_ok(opt_, block_pass_, recording_, split_moe_, split_stage_ != nullptr))
                return CardCut::kNone;
            mixed = true;
        }
        if (mixed) {
            // The card's row of the slot table: a resident expert's own slot, and for a miss the slot of the
            // layer's first resident expert.  A miss's weight is zero, so its product is an exact zero whatever it
            // read; one spare slot for every miss keeps that read inside a range the layer already touches.
            if (h_slots_.empty()) h_slots_.assign((size_t) (n_layer_ + 1) * n_expert_, nullptr);
            void** row = h_slots_.data() + (size_t) il * n_expert_;
            void* spare = nullptr;
            for (int e = 0; e < n_expert_ && spare == nullptr; ++e) spare = L.slot[(size_t) e];
            if (spare == nullptr) return CardCut::kNone;   // mixed_route_layer() asked for one
            bool same = true;
            for (int e = 0; e < n_expert_ && same; ++e)
                same = row[e] == (L.slot[(size_t) e] != nullptr ? (void*) L.slot[(size_t) e] : spare);
            if (!same) {
                for (int e = 0; e < n_expert_; ++e)
                    row[e] = L.slot[(size_t) e] != nullptr ? (void*) L.slot[(size_t) e] : spare;
                ck(cudaMemcpy(d_slots_ + (size_t) il * n_expert_, row, (size_t) n_expert_ * sizeof(void*),
                              cudaMemcpyHostToDevice),
                   "expert slots");
            }
            // The lane's buffers, grown once to card_rows() so a recorded pre graph's pointers do not move under
            // it.  A later growth (a wider window than this engine loaded for) would invalidate every captured pre:
            // the sticky poison takes the eager lane for the rest of the process instead, never a stale graph.
            const int grow = std::max(card_rows(), rr);
            if (g_mixed.cap < grow) {
                if (g_mixed.cap > 0) {
                    card_split_poisoned_ = true;
                    return CardCut::kNone;
                }
                ck(cudaHostAlloc((void**) &g_mixed.h_ids, (size_t) grow * sizeof(int32_t), cudaHostAllocDefault),
                   "mixed route");
                ck(cudaHostAlloc((void**) &g_mixed.h_w, (size_t) grow * sizeof(float), cudaHostAllocDefault),
                   "mixed route");
                ck(cudaHostAlloc((void**) &g_mixed.h_list, (size_t) qwen4::mixed_list_words(grow) * sizeof(int32_t),
                                 cudaHostAllocDefault),
                   "mixed route");
                g_mixed.cap = grow;
            }
            if (g_mixed.n_scale < n_expert_) {
                if (g_mixed.d_scale) cudaFree(g_mixed.d_scale);
                if (g_mixed.h_scale) cudaFreeHost(g_mixed.h_scale);
                ck(cudaMalloc((void**) &g_mixed.d_scale, (size_t) n_expert_ * sizeof(float)), "mixed route");
                ck(cudaHostAlloc((void**) &g_mixed.h_scale, (size_t) n_expert_ * sizeof(float),
                                 cudaHostAllocDefault),
                   "mixed route");
                g_mixed.n_scale = n_expert_;
            }
            if (g_mixed.landed == nullptr)
                ck(cudaEventCreateWithFlags(&g_mixed.landed, cudaEventDisableTiming), "mixed route");
            for (int e = 0; e < n_expert_; ++e) g_mixed.h_scale[e] = L.slot[(size_t) e] != nullptr ? 1.f : 0.f;
            ck(cudaMemcpyAsync(g_mixed.d_scale, g_mixed.h_scale, (size_t) n_expert_ * sizeof(float),
                               cudaMemcpyHostToDevice, cs(st_)),
               "mixed route");
        }
    }
    if (!card_types_ok(L)) {
        L.card = 0;
        return CardCut::kNone;
    }
    return mixed ? CardCut::kMixed : CardCut::kWhole;
}

namespace {
// C-2a (qwen4-upstream/device-hits-c2-design.md section 3): the plan resident_plan() wrote,
// word for word against the host's own rule - the groups are the distinct experts in routing order, a group's
// entries ascend by entry index, and a group's pointer is its expert's slot (upstream device_hits_plan.hpp:44-47).
// Returns the number of words that differ and the index of the first, and changes nothing: OBSERVE ONLY, the host
// plan is still the answer's plan.
int device_hits_plan_parity(const int32_t* ids, int n, int k, const std::vector<uint8_t*>& slot, const int32_t* pl,
                            long long capx, int* first_bad) {
    *first_bad = -1;
    if (n <= 0 || n > (int) qwen4::device_hits::kPlanCap) return 0;
    const int32_t* counts = pl;
    const int32_t* start = pl + 4;
    const int32_t* dst = start + capx + 1;
    const int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const unsigned long long* ptr = (const unsigned long long*) (pl + ptr_off);
    const long long ent_off = ptr_off + 4 * capx + (capx + 1);
    const int32_t* ent = pl + ent_off;
    int32_t h_start[128];
    unsigned long long h_ptr[128];
    int32_t h_dst[128];
    int g = 0, nb = 0;
    for (int i = 0; i < n; ++i) {
        bool seen = false;
        for (int j = 0; j < i && !seen; ++j) seen = ids[j] == ids[i];
        if (seen) continue;
        const int32_t e = ids[i];
        h_start[g] = i;
        h_ptr[g] = (e >= 0 && (size_t) e < slot.size()) ? (unsigned long long) (uintptr_t) slot[(size_t) e] : 0ull;
        ++g;
    }
    for (int gi = 0; gi < g; ++gi)
        for (int i = h_start[gi]; i < n; ++i)
            if (ids[i] == ids[h_start[gi]]) h_dst[nb++] = i;
    int bad = 0;
    const auto cmp = [&](long long word, bool same) {
        if (same) return;
        if (*first_bad < 0) *first_bad = (int) word;
        ++bad;
    };
    cmp(0, counts[0] == g);
    cmp(1, counts[1] == n);
    for (int gi = 0; gi < g; ++gi) {
        cmp(4 + gi, start[gi] == h_start[gi]);
        cmp(ptr_off + gi, ptr[gi] == h_ptr[gi]);
    }
    cmp(4 + g, start[g] == n);
    for (int i = 0; i < nb; ++i) {
        cmp(4 + (capx + 1) + i, dst[i] == h_dst[i]);
        cmp(4 + (capx + 1) + capx + i, tok[i] == h_dst[i] / k);
        cmp(ent_off + i, ent[i] == h_dst[i]);
    }
    return bad;
}
}  // namespace

// C-2a: the producer.  One resident_plan() launch after the route kernel that put this call's picks on the card,
// into this layer's group of the mapped ring (device_hits::kPlanRingInts), then the host reads the mapped error
// word and compares the plan to its own rule.  OBSERVE ONLY - no launch below reads a plan word, so the layer
// computes and answers exactly what it did before - and eager only: the ring counter is a kernel argument by
// value, so a captured replay would bake one value into the graph (design B3).  The guards are decide()'s order;
// a refused shape launches nothing and the host plan stays the path, byte for byte.
void Engine::device_hits_produce(Layer& L, int il, int n) {
    if (!qwen4::device_hits::armed() || d_plan_ring_ == nullptr || d_slots_ == nullptr || h_ids_ == nullptr ||
        d_res_idx_ == nullptr)
        return;
    if (recording_ || block_pass_ || doorbell_pending_ != 0 || windowed_) return;
    // kWhole: every expert is resident, so the whole lane already plans on the card, and upstream refuses
    // device_plan_ for exactly this shape (verify.cpp:1566).  A second plan would add a launch and save nothing.
    if (all_cached()) return;
    const int rr = n * n_used_;
    if (rr <= 0 || rr > (int) qwen4::device_hits::kPlanCap) return;
    // The residency word resident_plan() indexes: an expert's slot id is its own place in this layer's row of
    // d_slots_, and -1 makes the kernel refuse instead of planning a group with no address.  That row holds
    // absolute addresses, so cache_base is null and the row is the offset table itself (device_hits.hpp's note).
    std::vector<int32_t> res((size_t) n_expert_);
    for (int e = 0; e < n_expert_; ++e) res[(size_t) e] = L.slot[(size_t) e] != nullptr ? e : -1;
    ck(cudaMemcpyAsync(d_res_idx_, res.data(), (size_t) n_expert_ * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
       "device hits residency");
    const uint32_t ring = ++plan_ring_ring_;   // the ring starts zeroed, so every raised value is >= 1
    const int grp = (int) (ring % (uint32_t) qwen4::device_hits::kPlanGroups);
    const long long group_words = qwen4::device_hits::kPlanWordsPerGroup;
    int32_t* plan = h_plan_ring_ + (long long) grp * group_words;
    int32_t* plan_d = d_plan_ring_ + (long long) grp * group_words;
    *h_plan_err_ = 0;
    // The host reference's input lands BEFORE the plan's launch: the completion marker is written by the kernel,
    // so with this order the marker also proves h_ids_ landed (the stream runs the copy first and the kernel's
    // system fence publishes the plan after it).  The parity compare below would otherwise read a stale h_ids_.
    copy2(d_ids_, h_ids_, rr, nullptr, nullptr, 0, st_);   // the host reference's input
    kernels::resident_plan(d_ids_, rr, n_used_, d_res_idx_, n_expert_, nullptr,
                           (const unsigned long long*) (d_slots_ + (size_t) il * n_expert_), 0, plan_d,
                           qwen4::device_hits::kPlanCap, d_skip_ + grp, ring, st_, d_plan_err_);
    // C-2c: the bounded completion wait, in place of a full stream drain.  The producer writes this call's ring
    // stamp and then its disposition (kPlanMarkerOk / kPlanMarkerRefused) into the two marker words appended
    // after the plan's ent tail, so the host has a mapped completion signal it can poll.  The wait is BOUNDED:
    // each iteration reads the marker and asks the stream's health with cudaStreamQuery, and the loop leaves on
    // the marker, on a drained stream, on a stream error, or at kPlanPollIters.  It never spins unbounded.
    // A cap or a stream error falls back to today's cudaStreamSynchronize and then treats the plan as refused:
    // *h_plan_err_ is raised (the word the gates below read), so no consumer is enqueued on an unverified plan
    // and the ids launches stay.  Arm off never reaches this function (armed() is its first guard), so that
    // path is today's byte for byte and reads no marker.
    volatile uint32_t* const dh_stamp = (volatile uint32_t*) (plan + qwen4::device_hits::kPlanStampOff);
    volatile uint32_t* const dh_marker = (volatile uint32_t*) (plan + qwen4::device_hits::kPlanMarkerOff);
    bool dh_complete = false;   // this call's marker was read
    bool dh_refused = false;    // and it said the producer refused
    for (int it = 0; it < qwen4::device_hits::kPlanPollIters; ++it) {
        if (*dh_stamp == ring) {
            const uint32_t dh_mark = *dh_marker;
            if (*dh_stamp == ring) {   // the stamp did not move while the disposition was read
                dh_complete = true;
                dh_refused = dh_mark == qwen4::device_hits::kPlanMarkerRefused;
                break;
            }
        }
        const cudaError_t q = cudaStreamQuery(cs(st_));
        if (q == cudaSuccess) {   // drained: the marker is final, so read it now
            dh_complete = *dh_stamp == ring;
            dh_refused = dh_complete && *dh_marker == qwen4::device_hits::kPlanMarkerRefused;
            break;
        }
        if (q != cudaErrorNotReady) break;   // a stream error: the fallback below is the only safe read
    }
    if (!dh_complete) {
        // The one wait, kept as it was for the case the marker does not come: a cap or a stream error.
        ck(cudaStreamSynchronize(cs(st_)), "device hits plan");
        *h_plan_err_ = 1;   // the producer's fallback word, the same word a device refusal raises
        dh_refused = true;
    }
    ++stats_.device_plan_launches;
    if (dh_refused) {
        ++stats_.device_plan_errors;   // no plan: the host list continues exactly as it would have
        return;
    }
    if (*h_plan_err_ != 0) {
        ++stats_.device_plan_errors;   // no plan: the host list continues exactly as it would have
        return;
    }
    int first_bad = -1;
    const int bad =
        device_hits_plan_parity(h_ids_, rr, n_used_, L.slot, plan, qwen4::device_hits::kPlanCap, &first_bad);
    if (bad == 0) return;
    stats_.device_plan_parity_bad += bad;
    static bool said = false;   // one line a process: a mismatch is a finding, not a per-layer log
    if (!said) {
        said = true;
        std::fprintf(stderr,
                     "hyper: qwen4: device hits: plan parity: %d word(s) differ at layer %d (first word %d); "
                     "the host plan stays the answer's plan\n",
                     bad, il, first_bad);
    }
}

// The captured pre half: route_card(), the mixed D2H copy of the picks and input rows, the `landed` event record
// (the one capture element this tree had not already proven), gate/up, activation, q8_1, down, and moe_sum().  Every
// enqueue the card needs before the host reads the picks is here, and no host code is.
void Engine::moe_card_pre(Layer& L, int il, int n, Engine::CardCut cut) {
    const bool mixed = cut == CardCut::kMixed;
    if (!card_types_ok(L) || !route_card(il, n, d_ids_, d_wts_)) {
        L.card = 0;
        return;
    }
    L.card = mixed ? 2 : 1;
    const int rr = n * n_used_;
    const void* const* table = d_slots_ + (size_t) il * n_expert_;
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_), ff = (size_t) n_ff_exp_;
    if (mixed) {
        // The host's copy first, so it reads the weights the router gave and not the zeros below; then the input
        // rows the CPU experts need; then the misses' weights are zeroed on the card; then one event marks the
        // copy's landing.  All of it is enqueued before the launches, so the host's wait is for the copy and the
        // card is already computing while it lands.  The event is recorded inside the pre graph, so it fires when
        // the small copy lands, not after moe_sum(); the seam's cudaEventQuery stays outside the capture.
        copy2(d_ids_, g_mixed.h_ids, rr, d_wts_, g_mixed.h_w, rr, st_);
        copy2(xn_, h_x_, n * n_embd_, nullptr, nullptr, 0, st_);
        expert_weights(d_wts_, g_mixed.d_scale, d_ids_, rr, st_);
        ck(cudaEventRecord(g_mixed.landed, cs(st_)), "mixed route");
    }
    // a mixed layer's gate and up are each a matrix of n_ff rows of its own type, up's into the second half
    const kernels::MmvqIds gate_up{table, d_ids_, 0, xq_, xq_row, n_used_, g_, 2 * ff};
    kernels::native_mmvq_ids((int) L.gu_type, gate_up, rr, n_embd_, L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_, st_);
    if (L.mixed()) {
        const kernels::MmvqIds up{table, d_ids_, L.gu_bytes, xq_, xq_row, n_used_, g_ + ff, 2 * ff};
        kernels::native_mmvq_ids((int) L.u_type, up, rr, n_embd_, n_ff_exp_, st_);
    }
    const ExpertScales es = expert_scales(L, d_ids_);
    // S10 (q81-epilogue-s10-design.md section 3), site 4: the same gate as site 1 - the arm set, a SwiGLU layer and a
    // width that is whole 32-value blocks.  Otherwise today's act + quantize pair byte for byte.
    const bool q81_epi = q81_epilogue_arm() && !gelu_ && n_ff_exp_ % 32 == 0;
    if (q81_epi)
        experts_act_q8_1(g_, nullptr, q8_, n_ff_exp_, rr, clamp_exp_[(size_t) il], es, false, st_);
    else
        experts_act(g_, h_, n_ff_exp_, rr, clamp_exp_[(size_t) il], &es);
    if (!L.h_s_down.empty()) expert_weights(d_wts_, fp(L.s_down), d_ids_, rr, st_);
    if (!q81_epi)
        kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_ * rr, 1, st_);   // the rows back to back, as one vector
    const kernels::MmvqIds down{table, d_ids_, L.gu2(), q8_, kernels::native_q8_1_bytes(n_ff_exp_), 1, d_,
                                (size_t) n_embd_};
    kernels::native_mmvq_ids((int) L.d_type, down, rr, n_ff_exp_, n_embd_, st_);
    moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_);
}

// The host seam between the two launches: the landed event's poll (the small copy only, never the card's expert
// work), the next layer's prefetch, the miss compaction and tail rule, and the CPU experts.  h_cpu_ is cleared
// first, exactly as the eager mixed lane clears it; the sum's H2D and add are moe_card_post()'s.  Returns the
// misses it ran, so a seam with none launches no post graph and adds no stale row.
int Engine::moe_card_seam(Layer& L, int il, int n) {
    const int rr = n * n_used_;
    // The only wait the mixed lane takes: the small copy's event, polled rather than handed to the driver's
    // blocking wait (a satisfied event answers at once and the busy one costs less than a scheduler quantum on
    // Windows).  The card's expert launches are queued behind the copy on st_ and are not waited for here, so
    // the host's CPU work runs beside them.  This is not the router's fence: no score is copied and no
    // whole-layer result is waited on.
    for (unsigned long spins = 0; cudaEventQuery(g_mixed.landed) == cudaErrorNotReady; ++spins) {
        if (spins < 20000ul) {
            _mm_pause();
        } else {
            SwitchToThread();
        }
    }
    (void) cudaGetLastError();   // cudaErrorNotReady from a poll is not an error
    // The next MoE layer's reads are issued here, under this layer's card work and CPU work, exactly where
    // moe() issues them: the event above orders them after moe_router()'s lookahead copy, so h_ahead_ is
    // landed.  Without this the lane would lose the overlap that hides an expert's bytes.
    if (prefetch_k_ > 0 && n <= 16 && expert_overlap_on()) {
        size_t part = 0;
        for (size_t q = 0; q < 8; ++q)
            if (ev_ == ev_row_[q]) part = q;
        if (brain_on_) {
            brain_prefetch(il, n, part);
        } else {
            int j = il + 1;
            while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
            if (j < n_layer_) {
                if (pool_) pool_ahead(j, n, part, prefetch_k_);
                else prefetch_ahead(j, n, part, prefetch_k_);
            }
        }
    }
    qwen4::MixedMiss miss[kMaxUsed];
    int n_miss = qwen4::mixed_pick_misses(g_mixed.h_ids, g_mixed.h_w, L.slot.data(), rr, n_used_, miss, rr);
    // The host path's tail rule, on the host's side of this lane: moe() skips only an expert it has no slot
    // for, and this lane keeps that line - a resident pick is the card's whatever its place.  A dropped pick is
    // not a miss (it is already an exact zero in the card's sum), so it leaves the list the CPU computes and
    // nothing is zeroed on the card for it.  --tail-skip 0 arms nothing: every flag stays zero and the list is
    // the unskipped one, byte for byte.
    qwen4::MixedTailRule tail;
    tail.tail_skip = opt_.tail_skip;
    tail.tail_skip_auto = opt_.tail_skip_auto;
    tail.skip_weight = opt_.skip_weight;
    tail.rows = n;
    uint8_t drop[kMaxUsed] = {};
    const int n_drop = rr <= kMaxUsed
                           ? qwen4::mixed_tail_plan(g_mixed.h_ids, g_mixed.h_w, L.slot.data(), rr, n_used_, tail,
                                                    drop)
                           : 0;
    if (n_drop > 0) {
        int kept = 0;
        for (int i = 0; i < n_miss; ++i)
            if (!drop[(size_t) miss[i].row * n_used_ + (size_t) miss[i].place]) miss[kept++] = miss[i];
        n_miss = kept;
        stats_.tail_experts += n_drop;
    }
    // Owner order 2026-12-11: this lane's CPU set is its miss list, so it is capped on the same 5% credit moe()
    // uses.  The highest weighted misses stay on the host; the rest are tail drops, and their copy is still
    // queued by the cache's own admission - the join here is the same moe_add() the host path uses.
    int cpu_quota = cpu_comp_budget(il, n, n_used_);
    const bool tail_drops = opt_.tail_skip > 0 || opt_.tail_skip_auto || opt_.skip_weight > 0.f;
    if (tail_drops && n_miss > 0) {
        const int kept = cpu_comp_cap_miss(miss, n_miss, cpu_quota);
        stats_.tail_experts += n_miss - kept;
        n_miss = kept;
    }
    if (n_miss > 0) {
        // The list as the host reads it: the count in the first word, then a miss's id, weight and token.
        qwen4::mixed_write_list(g_mixed.h_list, miss, n_miss);
        CpuExpert host[kMaxUsed];
        uint8_t late[kMaxUsed] = {};
        bool any_late = false;
        int n_host = 0;
        for (int i = 0; i < n_miss; ++i) {
            const int32_t e = g_mixed.h_list[1 + qwen4::kMixedListPerMiss * i];
            int32_t bits = g_mixed.h_list[2 + qwen4::kMixedListPerMiss * i];
            float w = 0.f;
            std::memcpy(&w, &bits, sizeof w);
            const int row = g_mixed.h_list[3 + qwen4::kMixedListPerMiss * i];
            // NVFP4's down scale goes on the weight, exactly as it does in moe()
            const float we = L.h_s_down.empty() ? w : w * L.h_s_down[(size_t) e];
            // The pool's copy of the expert when its slot is ready; one whose slot is still being read joins the
            // wait set instead of falling back (moe()'s late[]/wait() discipline), so the RAM read already in
            // flight is used rather than page-faulting the file mapping on a worker thread.  An expert with no
            // read in flight (no pool, no slot, a dry/record-only pool) still reads through the mapping.
            const uint8_t* p = nullptr;
            if (pool_) {
                const int32_t s = pool_of_[(size_t) il * n_expert_ + (size_t) e];
                if (s >= 0) {
                    p = pool_at((size_t) s);
                    if (pool_state_[(size_t) s].load(std::memory_order_acquire) != 0) {
                        late[n_host] = 1;
                        any_late = true;
                    }
                }
            }
            if (p != nullptr)
                host[n_host++] = {p, p + L.gu_bytes, p + L.gu2(), we, row,
                                  L.h_s_gate.empty() ? 1.f : L.h_s_gate[(size_t) e],
                                  L.h_s_up.empty() ? 1.f : L.h_s_up[(size_t) e]};
            else
                host[n_host++] = {L.exp_gate + (size_t) e * L.gu_stride, L.exp_up + (size_t) e * L.u_stride,
                                  L.exp_down + (size_t) e * L.d_bytes, we, row,
                                  L.h_s_gate.empty() ? 1.f : L.h_s_gate[(size_t) e],
                                  L.h_s_up.empty() ? 1.f : L.h_s_up[(size_t) e]};
        }
        // moe()'s exact wait: a late expert's slot is polled, a failed read is retried once by the first waiter,
        // then through the mapping, and the slot is released.  pool_ non-null is what guarantees a reader exists,
        // which is also where late[] was set, so this wait is bounded exactly as moe()'s is.
        std::function<void(const uint8_t*)> wait;
        if (any_late) {
            wait = std::function<void(const uint8_t*)>([&, il](const uint8_t* gate) {
                const size_t v = pool_slot_of(il, gate);
                uint8_t st;
                while ((st = pool_state_[v].load(std::memory_order_acquire)) != 0) {
                    if (st == 2 && pool_state_[v].compare_exchange_strong(st, 3)) {
                        const size_t x = (size_t) pool_who_[v], e2 = x % (size_t) n_expert_;
                        PoolRead r{e2, (int32_t) v, false};
                        pool_read(L, r);
                        if (!r.ok) {
                            uint8_t* q = pool_at(v);
                            std::memcpy(q, L.exp_gate + e2 * L.gu_stride, L.gu_bytes);
                            std::memcpy(q + L.gu_bytes, L.exp_up + e2 * L.u_stride, L.u_bytes);
                            std::memcpy(q + L.gu2(), L.exp_down + e2 * L.d_bytes, L.d_bytes);
                        }
                        pool_state_[v].store(0, std::memory_order_release);
                        break;
                    }
                    if (!pool_help()) std::this_thread::yield();
                }
            });
        }
        // A token with no miss contributes nothing: its row of the host sum is cleared, as moe() clears it
        // when nothing of the layer is on the CPU.
        std::fill(h_cpu_, h_cpu_ + (size_t) n * n_embd_, 0.f);
        const Clock::time_point c0 = Clock::now();
        cpu_experts(*workers_, host, n_host, n, (int) L.gu_type, (int) L.u_type, (int) L.d_type, n_embd_,
                    n_ff_exp_, h_x_, clamp_exp_[(size_t) il], gelu_, h_cpu_, nullptr,
                    any_late ? late : nullptr, any_late ? &wait : nullptr, expert_situ_b_, expert_situ_lb_);
        stats_.cpu_ms += ms_since(c0);
        stats_.cpu_experts += n_host;
    }
    return n_miss;
}

// The captured post half: the CPU sum's H2D and its add, nothing else.  Launched only when the seam found a miss,
// so a call with no miss adds no stale h_cpu_ row.
void Engine::moe_card_post(int n) { moe_add(n); }

// The cut's entry point.  The arm off, a poisoned lane, and every refusal (the layer keeps moe(), the lane's
// options refuse, the card lane cannot take it) return moe_card_eager() - today's body, statement for statement.
// Every other call runs plan's host work, the pre launch, the host seam and, only for a miss, the post launch.
bool Engine::moe_card(Layer& L, int il, int n) {
    if (!qwen4::graph_split::armed() || card_split_poisoned_) return moe_card_eager(L, il, n);
    const CardCut cut = moe_card_plan(L, il, n);
    if (cut == CardCut::kNone) return moe_card_eager(L, il, n);
    moe_card_pre(L, il, n, cut);
    if (L.card == 0) return moe_card_eager(L, il, n);
    // The routing back for the policy: never while a graph is being recorded, or the copy would be replayed.
    if (card_learn_now_ && h_card_ids_ && !recording_) {
        const size_t cap = (size_t) kStageRows * (size_t) n_used_;
        ck(cudaMemcpyAsync(h_card_ids_ + (size_t) il * cap, d_ids_, (size_t) (n * n_used_) * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, cs(st_)),
           "card routing");
        card_pending_ = n;
    }
    if (cut == CardCut::kMixed) {
        const int n_miss = moe_card_seam(L, il, n);
        if (n_miss > 0) moe_card_post(n);
    }
    return true;
}

// moe()'s launches for a few tokens whose experts are on the card, routed there: the picks and the weights are the
// card's, an expert's slot is read from d_slots_ by its pick, and the sum is moe_sum()'s.  False, with nothing
// launched: this layer is routed on the host, or its formats have no kernel for picks on the card.
//
// HYPER_QWEN4_MIXED_ROUTE: a layer whose experts are only partly in VRAM used to be demoted here, and the whole
// layer went back to moe() and its fence.  Now the card takes it: the resident picks are dispatched from the slot
// table and summed as they always are, and each pick with no slot has its weight zeroed on the card by
// expert_weights() against a device row of residency scales (1 resident, 0 a miss), so it lands in moe_sum() as an
// exact zero at its own place and the accumulation order is the resident layer's, unchanged.  The host receives
// only the misses: the ids and weights of one layer's picks are copied asynchronously into pinned memory on the
// same stream, and card_route.hpp's mixed_pick_misses() compacts them into the list moe() would have built, in the
// order it would have built it (token, then place).  The host waits on that copy's event alone, not on the card's
// expert work, then runs the CPU experts and adds their sum with moe_add() - the same point and the same order as
// moe()'s: after the card's sum.  A tail rule set (--tail-skip, --skip-weight) is applied here by
// mixed_tail_plan(), the host path's own rule over the misses, so a dropped pick is not in the CPU's list either.
// =0 keeps today's path.
bool Engine::moe_card_eager(Layer& L, int il, int n) {
    if (L.card == 0) return false;
    const int rr = n * n_used_;
    const bool whole = all_cached();
    bool mixed = false;
    if (!whole) {
        // a layer whose every slot is filled is the old, whole-layer lane.  Otherwise the mixed lane, when its arm
        // is on and the options it cannot reproduce are off; a layer it cannot take keeps moe() and its fence,
        // byte for byte.
        if (!qwen4::card_route_layer(card_route_arm(), n_expert_, L.slot.data(), n, n_used_, card_rows(),
                                     d_slots_ != nullptr)) {
            int have = 0;
            for (int e = 0; e < n_expert_; ++e)
                if (L.slot[(size_t) e] != nullptr) ++have;
            if (!mixed_route_arm() ||
                !qwen4::mixed_route_layer(true, d_slots_ != nullptr, n_expert_, n, n_used_,
                                          std::min(card_rows(), kMaxUsed), have) ||
                !mixed_options_ok(opt_, block_pass_, recording_, split_moe_, split_stage_ != nullptr))
                return false;
            mixed = true;
        }
        if (mixed) {
            // The card's row of the slot table: a resident expert's own slot, and for a miss the slot of the
            // layer's first resident expert.  A miss's weight is zero, so its product is an exact zero whatever it
            // read; one spare slot for every miss keeps that read inside a range the layer already touches.
            if (h_slots_.empty()) h_slots_.assign((size_t) (n_layer_ + 1) * n_expert_, nullptr);
            void** row = h_slots_.data() + (size_t) il * n_expert_;
            void* spare = nullptr;
            for (int e = 0; e < n_expert_ && spare == nullptr; ++e) spare = L.slot[(size_t) e];
            if (spare == nullptr) return false;   // mixed_route_layer() asked for one; a cache that emptied keeps moe()
            bool same = true;
            for (int e = 0; e < n_expert_ && same; ++e)
                same = row[e] == (L.slot[(size_t) e] != nullptr ? (void*) L.slot[(size_t) e] : spare);
            if (!same) {
                for (int e = 0; e < n_expert_; ++e)
                    row[e] = L.slot[(size_t) e] != nullptr ? (void*) L.slot[(size_t) e] : spare;
                ck(cudaMemcpy(d_slots_ + (size_t) il * n_expert_, row, (size_t) n_expert_ * sizeof(void*),
                              cudaMemcpyHostToDevice),
                   "expert slots");
            }
            // The lane's buffers, grown once and kept for the thread.
            if (g_mixed.cap < rr) {
                if (g_mixed.h_ids) cudaFreeHost(g_mixed.h_ids);
                if (g_mixed.h_w) cudaFreeHost(g_mixed.h_w);
                if (g_mixed.h_list) cudaFreeHost(g_mixed.h_list);
                ck(cudaHostAlloc((void**) &g_mixed.h_ids, (size_t) rr * sizeof(int32_t), cudaHostAllocDefault),
                   "mixed route");
                ck(cudaHostAlloc((void**) &g_mixed.h_w, (size_t) rr * sizeof(float), cudaHostAllocDefault),
                   "mixed route");
                ck(cudaHostAlloc((void**) &g_mixed.h_list, (size_t) qwen4::mixed_list_words(rr) * sizeof(int32_t),
                                 cudaHostAllocDefault),
                   "mixed route");
                g_mixed.cap = rr;
            }
            if (g_mixed.n_scale < n_expert_) {
                if (g_mixed.d_scale) cudaFree(g_mixed.d_scale);
                if (g_mixed.h_scale) cudaFreeHost(g_mixed.h_scale);
                ck(cudaMalloc((void**) &g_mixed.d_scale, (size_t) n_expert_ * sizeof(float)), "mixed route");
                ck(cudaHostAlloc((void**) &g_mixed.h_scale, (size_t) n_expert_ * sizeof(float),
                                 cudaHostAllocDefault),
                   "mixed route");
                g_mixed.n_scale = n_expert_;
            }
            if (g_mixed.landed == nullptr)
                ck(cudaEventCreateWithFlags(&g_mixed.landed, cudaEventDisableTiming), "mixed route");
            for (int e = 0; e < n_expert_; ++e) g_mixed.h_scale[e] = L.slot[(size_t) e] != nullptr ? 1.f : 0.f;
            ck(cudaMemcpyAsync(g_mixed.d_scale, g_mixed.h_scale, (size_t) n_expert_ * sizeof(float),
                               cudaMemcpyHostToDevice, cs(st_)),
               "mixed route");
        }
    }
    if (!card_types_ok(L) || !route_card(il, n, d_ids_, d_wts_)) {
        L.card = 0;
        return false;
    }
    L.card = mixed ? 2 : 1;
    const uint32_t dh_ring_before = plan_ring_ring_;
    device_hits_produce(L, il, n);   // C-2a: right after the route kernel, before the first expert launch
    // C-2 consumer switch (qwen4-upstream/device-hits-c2-design.md section 2,
    // consumer): wait the group's skip word (wait_flag_ge_or(d_skip_ + grp, ring)), then launch the
    // plan-driven consumer.  wait_flag_ge_or is the device wait that text names
    // (kernels/verify/verify_kernels.cu:1485): d_skip_ is device memory (load/alloc.cpp dmalloc), so
    // there is no mapped host skip word to spin on -- the mapped words are the plan ring and plan_err.
    // Enqueued on st_ here, it is stream-ordered before the first expert launch below.
    // ONLY the gate/up routed GEMV is replaced: the planned launch reads dst/tok/ptr from this group's
    // plan word (device ring pointer; counts from the mapped host view) with the same x/y strides the
    // native_mmvq_ids gate_up below uses, so its answer is that launch's answer.  The up (mixed) ids
    // launch stays; down's planned twin is below, after act+quantize, sourcing ent[e] not tok[e].
    // Any refusal (false) keeps the ids gate_up launch below byte for byte.  Host plan construction
    // in moe() stays (C-2c deletes it later).  Eager only (design B3): the ring counter is a kernel
    // argument by value, and the producer's capture guards still gate production itself.
    // C-2c: this enqueue also waits on the producer's completion marker, through the gates below and
    // at no extra cost - a plan the marker did not confirm is a plan the producer refused, and a
    // refusal raises *h_plan_err_, which the gate reads.  Gate order is unchanged.
    bool dh_gu_done = false;
    if (qwen4::device_hits::armed() && d_plan_ring_ != nullptr && h_plan_ring_ != nullptr &&
        d_skip_ != nullptr && h_plan_err_ != nullptr && plan_ring_ring_ != dh_ring_before &&
        *h_plan_err_ == 0 && stats_.device_plan_parity_bad == 0) {
        const uint32_t dh_ring = plan_ring_ring_;
        const int dh_grp = (int) (dh_ring % (uint32_t) qwen4::device_hits::kPlanGroups);
        kernels::wait_flag_ge_or(d_skip_ + dh_grp, dh_ring, d_skip_ + dh_grp, st_);
        const int32_t* dh_plan = h_plan_ring_ + (long long) dh_grp * qwen4::device_hits::kPlanWordsPerGroup;
        const int32_t dh_groups = dh_plan[0];    // counts[0]: the groups in the plan this call waited for
        const int32_t dh_entries = dh_plan[1];   // counts[1]: its entries
        const kernels::MmvqPlanned dh_gu{d_plan_ring_ + (long long) dh_grp * qwen4::device_hits::kPlanWordsPerGroup,
                                         (int) qwen4::device_hits::kPlanCap, (int) dh_groups, (int) dh_entries,
                                         0, xq_, kernels::native_q8_1_bytes(n_embd_), g_,
                                         2 * (size_t) n_ff_exp_};
        dh_gu_done = kernels::native_mmvq_slots_planned((int) L.gu_type, dh_gu, n_embd_,
                                                        L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_, st_);
    }
    const void* const* table = d_slots_ + (size_t) il * n_expert_;
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_), ff = (size_t) n_ff_exp_;
    if (mixed) {
        // The host's copy first, so it reads the weights the router gave and not the zeros below; then the input
        // rows the CPU experts need; then the misses' weights are zeroed on the card; then one event marks the
        // copy's landing.  All of it is enqueued before the launches, so the host's wait is for the copy and the
        // card is already computing while it lands.
        copy2(d_ids_, g_mixed.h_ids, rr, d_wts_, g_mixed.h_w, rr, st_);
        copy2(xn_, h_x_, n * n_embd_, nullptr, nullptr, 0, st_);
        expert_weights(d_wts_, g_mixed.d_scale, d_ids_, rr, st_);
        ck(cudaEventRecord(g_mixed.landed, cs(st_)), "mixed route");
    }
    // a mixed layer's gate and up are each a matrix of n_ff rows of its own type, up's into the second half
    const kernels::MmvqIds gate_up{table, d_ids_, 0, xq_, xq_row, n_used_, g_, 2 * ff};
    if (!dh_gu_done)
        kernels::native_mmvq_ids((int) L.gu_type, gate_up, rr, n_embd_, L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_, st_);
    if (L.mixed()) {
        const kernels::MmvqIds up{table, d_ids_, L.gu_bytes, xq_, xq_row, n_used_, g_ + ff, 2 * ff};
        kernels::native_mmvq_ids((int) L.u_type, up, rr, n_embd_, n_ff_exp_, st_);
    }
    const ExpertScales es = expert_scales(L, d_ids_);
    // S10 (q81-epilogue-s10-design.md section 3): with the arm set and a multiple of 32 a row, the fused kernel writes
    // the same Q8_1 image the act + quantize pair writes, one launch instead of two, and h_ is not written.  A GELU
    // layer and a width that is not whole blocks keep today's pair byte for byte.
    const bool q81_epi = q81_epilogue_arm() && !gelu_ && n_ff_exp_ % 32 == 0;
    if (q81_epi)
        experts_act_q8_1(g_, nullptr, q8_, n_ff_exp_, rr, clamp_exp_[(size_t) il], es, false, st_);
    else
        experts_act(g_, h_, n_ff_exp_, rr, clamp_exp_[(size_t) il], &es);
    if (!L.h_s_down.empty()) expert_weights(d_wts_, fp(L.s_down), d_ids_, rr, st_);
    if (!q81_epi)
        kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_ * rr, 1, st_);   // the rows back to back, as one vector
    const kernels::MmvqIds down{table, d_ids_, L.gu2(), q8_, kernels::native_q8_1_bytes(n_ff_exp_), 1, d_,
                                (size_t) n_embd_};
    // T2-3 slice 3 (entry-major-down-design.md section 4.3): planned down over the q8_ rows just written,
    // ent[e] sourcing.  Same C-2 gates as gate/up plus the planned gate/up done this call and !L.mixed()
    // (a mixed layer's plan ptr is a gate-only base); the largest group is host-read from start[].
    // Any refusal keeps the ids down launch below byte for byte.
    bool dh_down_done = false;
    if (qwen4::device_hits::armed() && d_plan_ring_ != nullptr && h_plan_ring_ != nullptr &&
        d_skip_ != nullptr && h_plan_err_ != nullptr && plan_ring_ring_ != dh_ring_before &&
        *h_plan_err_ == 0 && stats_.device_plan_parity_bad == 0 && dh_gu_done && !L.mixed()) {
        const uint32_t dh_ring = plan_ring_ring_;
        const int dh_grp = (int) (dh_ring % (uint32_t) qwen4::device_hits::kPlanGroups);
        const int32_t* dh_plan = h_plan_ring_ + (long long) dh_grp * qwen4::device_hits::kPlanWordsPerGroup;
        const int32_t dh_groups = dh_plan[0];
        const int32_t dh_entries = dh_plan[1];
        if (dh_groups >= 1 && dh_groups <= kernels::kMmvqPlannedGroupsMax) {
            const int32_t* dh_start = dh_plan + 4;
            int dh_max_group = 0;
            for (int32_t g = 0; g < dh_groups; ++g) {
                const int sz = dh_start[g + 1] - dh_start[g];
                if (sz > dh_max_group) dh_max_group = sz;
            }
            if (dh_max_group >= 1 && dh_max_group <= kernels::kMmvqPlannedDownGroupMax) {
                const kernels::MmvqPlanned dh_down{
                    d_plan_ring_ + (long long) dh_grp * qwen4::device_hits::kPlanWordsPerGroup,
                    (int) qwen4::device_hits::kPlanCap, (int) dh_groups, (int) dh_entries, L.gu2(), q8_,
                    kernels::native_q8_1_bytes(n_ff_exp_), d_, (size_t) n_embd_, dh_max_group};
                dh_down_done = kernels::native_mmvq_down_planned((int) L.d_type, dh_down, n_ff_exp_, n_embd_, st_);
            }
        }
    }
    if (!dh_down_done)
        kernels::native_mmvq_ids((int) L.d_type, down, rr, n_ff_exp_, n_embd_, st_);
    moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_);
    // The routing back for the policy: never while a graph is being recorded, or the copy would be replayed.
    if (card_learn_now_ && h_card_ids_ && !recording_) {
        const size_t cap = (size_t) kStageRows * (size_t) n_used_;
        ck(cudaMemcpyAsync(h_card_ids_ + (size_t) il * cap, d_ids_, (size_t) rr * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, cs(st_)),
           "card routing");
        card_pending_ = n;
    }
    if (mixed) {
        // The only wait the mixed lane takes: the small copy's event, polled rather than handed to the driver's
        // blocking wait (a satisfied event answers at once and the busy one costs less than a scheduler quantum on
        // Windows).  The card's expert launches are queued behind the copy on st_ and are not waited for here, so
        // the host's CPU work runs beside them.  This is not the router's fence: no score is copied and no
        // whole-layer result is waited on.
        for (unsigned long spins = 0; cudaEventQuery(g_mixed.landed) == cudaErrorNotReady; ++spins) {
            if (spins < 20000ul) {
                _mm_pause();
            } else {
                SwitchToThread();
            }
        }
        (void) cudaGetLastError();   // cudaErrorNotReady from a poll is not an error
        // The next MoE layer's reads are issued here, under this layer's card work and CPU work, exactly where
        // moe() issues them: the event above orders them after moe_router()'s lookahead copy, so h_ahead_ is
        // landed.  Without this the lane would lose the overlap that hides an expert's bytes.
        if (prefetch_k_ > 0 && n <= 16 && expert_overlap_on()) {
            size_t part = 0;
            for (size_t q = 0; q < 8; ++q)
                if (ev_ == ev_row_[q]) part = q;
            if (brain_on_) {
                brain_prefetch(il, n, part);
            } else {
                int j = il + 1;
                while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
                if (j < n_layer_) {
                    if (pool_) pool_ahead(j, n, part, prefetch_k_);
                    else prefetch_ahead(j, n, part, prefetch_k_);
                }
            }
        }
        qwen4::MixedMiss miss[kMaxUsed];
        int n_miss = qwen4::mixed_pick_misses(g_mixed.h_ids, g_mixed.h_w, L.slot.data(), rr, n_used_, miss, rr);
        // The host path's tail rule, on the host's side of this lane: moe() skips only an expert it has no slot
        // for, and this lane keeps that line - a resident pick is the card's whatever its place.  A dropped pick is
        // not a miss (it is already an exact zero in the card's sum), so it leaves the list the CPU computes and
        // nothing is zeroed on the card for it.  --tail-skip 0 arms nothing: every flag stays zero and the list is
        // the unskipped one, byte for byte.
        qwen4::MixedTailRule tail;
        tail.tail_skip = opt_.tail_skip;
        tail.tail_skip_auto = opt_.tail_skip_auto;
        tail.skip_weight = opt_.skip_weight;
        tail.rows = n;
        uint8_t drop[kMaxUsed] = {};
        const int n_drop = rr <= kMaxUsed
                               ? qwen4::mixed_tail_plan(g_mixed.h_ids, g_mixed.h_w, L.slot.data(), rr, n_used_, tail,
                                                        drop)
                               : 0;
        if (n_drop > 0) {
            int kept = 0;
            for (int i = 0; i < n_miss; ++i)
                if (!drop[(size_t) miss[i].row * n_used_ + (size_t) miss[i].place]) miss[kept++] = miss[i];
            n_miss = kept;
            stats_.tail_experts += n_drop;
        }
        // Owner order 2026-12-11: this lane's CPU set is its miss list, so it is capped on the same 5% credit
        // moe() uses.  The highest weighted misses stay on the host; the rest are tail drops, and their copy is
        // still queued by the cache's own admission - the join here is the same moe_add() the host path uses.
        int cpu_quota = cpu_comp_budget(il, n, n_used_);
        const bool tail_drops = opt_.tail_skip > 0 || opt_.tail_skip_auto || opt_.skip_weight > 0.f;
        if (tail_drops && n_miss > 0) {
            const int kept = cpu_comp_cap_miss(miss, n_miss, cpu_quota);
            stats_.tail_experts += n_miss - kept;
            n_miss = kept;
        }
        if (n_miss > 0) {
            // The list as the host reads it: the count in the first word, then a miss's id, weight and token.
            qwen4::mixed_write_list(g_mixed.h_list, miss, n_miss);
            CpuExpert host[kMaxUsed];
            uint8_t late[kMaxUsed] = {};
            bool any_late = false;
            int n_host = 0;
            for (int i = 0; i < n_miss; ++i) {
                const int32_t e = g_mixed.h_list[1 + qwen4::kMixedListPerMiss * i];
                int32_t bits = g_mixed.h_list[2 + qwen4::kMixedListPerMiss * i];
                float w = 0.f;
                std::memcpy(&w, &bits, sizeof w);
                const int row = g_mixed.h_list[3 + qwen4::kMixedListPerMiss * i];
                // NVFP4's down scale goes on the weight, exactly as it does in moe()
                const float we = L.h_s_down.empty() ? w : w * L.h_s_down[(size_t) e];
                // The pool's copy of the expert when its slot is ready; one whose slot is still being read joins
                // the wait set instead of falling back (moe()'s late[]/wait() discipline), so the RAM read already
                // in flight is used rather than page-faulting the file mapping on a worker thread.  An expert with
                // no read in flight (no pool, no slot, a dry/record-only pool) still reads through the mapping.
                const uint8_t* p = nullptr;
                if (pool_) {
                    const int32_t s = pool_of_[(size_t) il * n_expert_ + (size_t) e];
                    if (s >= 0) {
                        p = pool_at((size_t) s);
                        if (pool_state_[(size_t) s].load(std::memory_order_acquire) != 0) {
                            late[n_host] = 1;
                            any_late = true;
                        }
                    }
                }
                if (p != nullptr)
                    host[n_host++] = {p, p + L.gu_bytes, p + L.gu2(), we, row,
                                      L.h_s_gate.empty() ? 1.f : L.h_s_gate[(size_t) e],
                                      L.h_s_up.empty() ? 1.f : L.h_s_up[(size_t) e]};
                else
                    host[n_host++] = {L.exp_gate + (size_t) e * L.gu_stride, L.exp_up + (size_t) e * L.u_stride,
                                      L.exp_down + (size_t) e * L.d_bytes, we, row,
                                      L.h_s_gate.empty() ? 1.f : L.h_s_gate[(size_t) e],
                                      L.h_s_up.empty() ? 1.f : L.h_s_up[(size_t) e]};
            }
            // moe()'s exact wait: a late expert's slot is polled, a failed read is retried once by the first
            // waiter, then through the mapping, and the slot is released.  pool_ non-null is what guarantees a
            // reader exists, which is also where late[] was set, so this wait is bounded exactly as moe()'s is.
            std::function<void(const uint8_t*)> wait;
            if (any_late) {
                wait = std::function<void(const uint8_t*)>([&, il](const uint8_t* gate) {
                    const size_t v = pool_slot_of(il, gate);
                    uint8_t st;
                    while ((st = pool_state_[v].load(std::memory_order_acquire)) != 0) {
                        if (st == 2 && pool_state_[v].compare_exchange_strong(st, 3)) {
                            const size_t x = (size_t) pool_who_[v], e2 = x % (size_t) n_expert_;
                            PoolRead r{e2, (int32_t) v, false};
                            pool_read(L, r);
                            if (!r.ok) {
                                uint8_t* q = pool_at(v);
                                std::memcpy(q, L.exp_gate + e2 * L.gu_stride, L.gu_bytes);
                                std::memcpy(q + L.gu_bytes, L.exp_up + e2 * L.u_stride, L.u_bytes);
                                std::memcpy(q + L.gu2(), L.exp_down + e2 * L.d_bytes, L.d_bytes);
                            }
                            pool_state_[v].store(0, std::memory_order_release);
                            break;
                        }
                        if (!pool_help()) std::this_thread::yield();
                    }
                });
            }
            // A token with no miss contributes nothing: its row of the host sum is cleared, as moe() clears it
            // when nothing of the layer is on the CPU.
            std::fill(h_cpu_, h_cpu_ + (size_t) n * n_embd_, 0.f);
            const Clock::time_point c0 = Clock::now();
            cpu_experts(*workers_, host, n_host, n, (int) L.gu_type, (int) L.u_type, (int) L.d_type, n_embd_,
                        n_ff_exp_, h_x_, clamp_exp_[(size_t) il], gelu_, h_cpu_, nullptr,
                        any_late ? late : nullptr, any_late ? &wait : nullptr, expert_situ_b_, expert_situ_lb_);
            stats_.cpu_ms += ms_since(c0);
            stats_.cpu_experts += n_host;
            // The same point and the same order as moe()'s: the card's sum is queued, the CPU's joins it here.
            moe_add(n);
        }
        // The routing's bookkeeping is the whole-layer card lane's, not moe()'s: the per-expert counters the cache
        // policy learns from are fed by the existing learn window (card_learn_now_, fold_card_ids()), one call in
        // 128, exactly as a resident layer's are.  A per-token host loop here would put the ids back on the host
        // every step, which is the cost this lane exists to remove.
    }
    return true;
}

}  // namespace hyper
