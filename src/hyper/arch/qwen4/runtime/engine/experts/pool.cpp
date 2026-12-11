// src/hyper/arch/qwen4/runtime/engine/experts/pool.cpp - the host expert pool, the prefetch and the brain of the Qwen4 engine, split out of experts.cpp.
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
#include "runtime/engine/experts/brain_slot_gate.hpp"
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

namespace {

// A byte of every page of a span of the mapped files, read: its pages come into this process.
void touch_pages(const uint8_t* p, size_t n);

// A byte of every page of a span of the mapped files, read: its pages come into this process.
void touch_pages(const uint8_t* p, size_t n) {
    volatile uint8_t seen = 0;
    for (size_t at = 0; at < n; at += 4096) seen = (uint8_t) (seen + p[at]);
    if (n > 0) seen = (uint8_t) (seen + p[n - 1]);   // its last page, when it starts in one
}

// The whole pages of a span of the mapped files leave this process's memory, for what the card has a copy of and
// the CPU does not read.  The file cache keeps them (the standby list on Windows, the page cache on Linux): the
// machine counts them as available and takes them for whatever needs memory, and a read that comes after finds
// them there without the disk.  After a 32K prompt on the laptop the engine held all 15.9 GiB of the file,
// 4.2 GiB of it dense weights and experts the card had; with those dropped, the 11.7 GiB of experts the CPU reads.
size_t page_bytes() {
    static const size_t page = [] {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
#else
        return (size_t) sysconf(_SC_PAGESIZE);
#endif
    }();
    return page;
}

void drop_pages(const uint8_t* p, size_t n) {
    const size_t page = page_bytes();
    const uintptr_t a = ((uintptr_t) p + page - 1) / page * page, b = ((uintptr_t) p + n) / page * page;
    if (!p || b <= a) return;
#ifdef _WIN32
    VirtualUnlock((void*) a, b - a);   // pages that are not locked leave the working set (and it returns FALSE)
#else
    madvise((void*) a, b - a, MADV_DONTNEED);   // a private mapping that is never written reads the file again
#endif
}

// Experts [e0, e1) of L in the mapped file, to f(start, bytes): their gates and ups (one span where the file keeps
// an expert's two in one tensor), and their downs.
template <class F> void expert_bytes(const Layer& L, int e0, int e1, F&& f) {
    const size_t n = (size_t) (e1 - e0);
    f(L.exp_gate + (size_t) e0 * L.gu_stride, n * L.gu_stride);
    if (L.gu_stride == L.gu_bytes) f(L.exp_up + (size_t) e0 * L.u_stride, n * L.u_stride);
    f(L.exp_down + (size_t) e0 * L.d_bytes, n * L.d_bytes);
}

// follow()'s admission margins, repeated here for the reason moe.cpp repeats them: they live in
// runtime/engine/decode.cpp's anonymous namespace, and a brain fill must reach the same decision a
// demand miss reaches, or the two claimants disagree about one slot and thrash it between them.
constexpr double kBrainPromoteRatingMargin = 1.25;   // follow()'s kRatingMargin
constexpr double kBrainPromoteRatingGuard = 1.15;    // follow()'s kRatingGuard against a workhorse resident

// PRIORITY, stated once.  A demand miss-promote is the critical path: its bytes have already been paid
// for on the CPU and its copy makes the next touch a GPU hit.  A brain fill is a prediction, so it is
// second in the follower's pick order.  No entry reserve guards that priority any more: the swap
// table is uncapped bookkeeping (swap_acquire_locked() grows it), so a brain fill taking an entry
// cannot deny the demand ask later in this call one.  A brain fill still refuses on its own physical
// gates below (no victim slot, the margins, the pass gate, recording) and falls back to the host-pool
// claim then.

// HYPER_QWEN4_ROUTER_CACHE=1 (exact 1, default off): the router cache is the filler of free VRAM - a demand
// copy asked at router pick time (moe.cpp) into a leased slot, held only for a short TTL in written tokens, then
// the first victim any later ask takes.  The split is a MECHANISM with named constants and counters
// (router_live_/router_asks_/router_hits_/router_refused_* in engine.hpp); the controller formula that moves
// the split from hit counters is PENDING sim numbers (parallel worker), so the constants below are the whole
// policy until then.  kRouterCacheSplit bounds live leases globally: a lease holds no new VRAM (the victim's
// slot is reused, see router_cache_ask), so the bound caps churn, never allocation, and can never exceed the
// card's free VRAM.  256 leases at this model's ~1.9 MiB slot is ~0.5 GiB of rotating filler - an ESTIMATE,
// labelled PENDING until the owner A/B.
constexpr int kRouterCacheSplit = 256;
constexpr int64_t kRouterCacheTtlDefault = 64;   ///< written tokens a landed router lease holds before it is
                                                 ///< the first victim; sane default, sim-tuned later

// The TTL in written tokens, read once: HYPER_QWEN4_ROUTER_CACHE_TTL_TOKENS=<positive int>, else the default
// above.  A non-positive or unparseable word keeps the default - the arm's own exact-1 gate is in moe.cpp.
int64_t router_cache_ttl_tokens() {
    static const int64_t ttl = [] {
        const char* v = std::getenv("HYPER_QWEN4_ROUTER_CACHE_TTL_TOKENS");
        if (v == nullptr) return kRouterCacheTtlDefault;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        return end != v && parsed > 0 ? (int64_t) parsed : kRouterCacheTtlDefault;
    }();
    return ttl;
}

// The router-cache arm as pool.cpp reads it, for its own bookkeeping only (router_cache_counters(), serve's
// request line): exact `1` only, default OFF, read once for the process.  moe.cpp's pre-pass and experts.cpp's
// lanes keep their own mirrored spellings; this file asks nothing about the arm anywhere else.
bool router_cache_arm_pool() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_ROUTER_CACHE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// Round 2 (2026-12-11): the first refusal of a card fill, one line a process.  A gate that refuses every
// fill must not look like a silent no-op in a run; the one bool is off the token path after the first.
void brain_slot_probe(int il) {
    static bool told = false;
    if (told) return;
    told = true;
    std::fprintf(stderr, "brain: slot fill refused L%d (%s); host pool instead\n", il,
                 hyper::qwen4::brain_slot_refusal_reason());
}

// Round 3 (2026-12-11): the first refusal of the brain's RAM-pool listing, one line a process, beside the
// card-fill probe above.  Same reason string, so a run names one law for both tiers.
void brain_pool_probe(int il) {
    static bool told = false;
    if (told) return;
    told = true;
    std::fprintf(stderr, "brain: pool claim/evict refused L%d (%s); tick predicts only\n", il,
                 hyper::qwen4::brain_slot_refusal_reason());
}
}  // namespace

// One expert on its way into the cache.  The definition is repeated from runtime/engine/experts.cpp
// (the same tokens, the C++ one-definition rule's allowance for a class in several translation units),
// because this file now reads the swap table: the brain's preload asks through it.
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

// The slots grow_cache() left to the follower that it has not asked for yet, filled here: the cache is about to
// be cut or sized again, and an empty slot of it is lost to both.
void Engine::fill_now() {
    for (const Refill& r : refill_) {
        Layer& L = layers_[(size_t) r.il];
        const size_t e = (size_t) r.e;
        h2d(r.slot, L.exp_gate + e * L.gu_stride, L.gu_bytes);
        h2d(r.slot + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
        h2d(r.slot + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
        L.slot[e] = r.slot;
        if (!age_.empty()) age_[(size_t) r.il * n_expert_ + e] = 0;
        coming_[(size_t) r.il * n_expert_ + e] = 0;
        ++cached_;
    }
    refill_.clear();
}

// What a layer copies to the staging buffer ahead of its routing: the experts outside the cache, the most used
// first, as many as the buffer holds.  Worked out when the layer runs: the cache changes (follow()).
void Engine::plan_ahead(Layer& L, int il) {
    L.ahead.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (!L.slot[(size_t) e]) L.ahead.push_back(e);
    if (!prior_.empty()) {
        const int64_t* used = prior_.data() + (size_t) il * n_expert_;
        std::stable_sort(L.ahead.begin(), L.ahead.end(), [used](int32_t a, int32_t b) { return used[a] > used[b]; });
    }
    L.ahead.resize(std::min(L.ahead.size(), stage_bytes_ / (L.gu_step + L.d_bytes)));
}

// A layer's uncached experts, copied into the staging buffer while its attention runs, instead of after it.  moe_rows()
// spawns the same fill after the attention, where it can only overlap the router; here it overlaps the attention,
// which is most of the layer's other work.  The buffer is free at the top of a layer because the layer before recorded
// ev_free_ once its last staged round was read, so no second device buffer and no more VRAM are needed.  A layer-major
// read's calls go through a layer one after the other, so after the first call the buffer already holds the set and
// nothing is copied.  moe_rows() finds the set there and keeps it; st_ waits on ev_ahead_ before the launch that reads
// it because the copy ran on up_.  This moves no bytes between families; it moves when they travel.
void Engine::prefetch_moe_layer(int il, int n) {
    if (il < 0 || il >= (int) layers_.size() || !mmq_) return;
    // The grouped read drives its own lookahead (stage_read_*); a second copy here would overwrite the layer's
    // own slice before moe_rows() reads it.  Outside that read, this is the single-buffer prefetch it always was.
    if (read_lookahead_) return;
    Layer& L = layers_[(size_t) il];
    if (!L.moe || !batched(L, n)) return;
    if (!(opt_.stage_ahead > 0 && (n >= opt_.stage_ahead || shared_ahead_))) return;
    if (all_cached() || stage_th_.joinable()) return;
    plan_ahead(L, il);
    if (L.ahead.empty()) return;
    if (staged_il_ == il && staged_ == L.ahead) return;   // the call before left this very set in the buffer
    if (!stagers_)   // its own pool: the router keeps workers_
        stagers_ = std::make_unique<Workers>(stage_ab_ ? stage_fill_threads(workers_ ? workers_->threads() : 8) : 4);
    stage_ids_.assign(L.ahead.begin(), L.ahead.end());
    const int il_now = il;
    const int slot_now = stage_set_;
    stage_th_ = std::thread([this, il_now, slot_now] {
        cudaSetDevice(device_);
        const Layer& L2 = layers_[(size_t) il_now];
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
        stage(L2, stage_ids_.data(), (int) stage_ids_.size(), up_, true);
        ck(cudaEventRecord((cudaEvent_t) ev_ahead_, cs(up_)), "expert staging");
        // a slice's own event, so moe_rows() can order its read without looking at which path staged it
        if (slot_now >= 0 && slot_now < (int) ev_slot_.size())
            ck(cudaEventRecord((cudaEvent_t) ev_slot_[(size_t) slot_now], cs(up_)), "expert staging");
        staged_ = stage_ids_;
        staged_il_ = il_now;
    });
}

// R04: the trace's stall, at the request boundary.  Each pair of events was recorded back to back around one wait,
// so their elapsed time is what the main stream waited there.  A request with more waits than there are pairs keeps
// the last pair per slot: the number is a floor, printed as such.
void Engine::prefetch_collect_stall() {
    if (!prefetch_trace_ || prefetch_slots_ == 0) return;
    double total = 0.0;
    for (int t = 0; t < kPrefetchTimePairs; ++t) {
        if (!prefetch_w_used_[t]) continue;
        prefetch_w_used_[t] = false;
        ck(cudaEventSynchronize((cudaEvent_t) prefetch_w1_[t]), "expert prefetch");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, (cudaEvent_t) prefetch_w0_[t], (cudaEvent_t) prefetch_w1_[t]),
           "expert prefetch");
        total += (double) ms;
    }
    // The book is the follower's too: its counter add is under the same lock as acquire()/release().
    std::lock_guard<std::mutex> l(swap_m_);
    prefetch_book_.add_stall_ms(total);
}

// HYPER_PREFETCH=1, read once: with no RAM pool, moe_router() also scores the next MoE layer's router and
// prefetch_ahead() reads that layer's likeliest experts through the file cache. Unset or not 1: none of it runs,
// and the decode path is what it was.
bool Engine::prefetch_wanted() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_PREFETCH");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// The net-load executor's copy path (runtime/net_load/executor.hpp): one move, carried by the engine's own
// claim/evict so the lane and the brain share one loader.  A move to VRAM takes a card slot through the SAME
// swap economy a demand miss uses (ask_vram(), below): the layer's least-rated unprotected resident gives its
// slot, the swap table supplies an entry (growing when none is free), and the follower thread does the copy.
// When admission refuses (no worthwhile victim, a frozen/deferred run) the move falls back to today's
// host-pool claim, which still helps: fast CPU compute, and the expert is staged for a later promotion.  An
// eviction is brain_evict()'s pool release.  A refused claim is reported false and stays queued in order.
//
// The path reports where the bytes actually went.  A granted card fill is still in flight when apply() returns,
// so the record keeps its source tier; it flips to Vram at the claim, when tier_now() reads the slot.  Saying
// Vram here would raise the executor's fill tally once per replacing fill and never lower the victim's, and its
// physical-slot check would in time defer every promotion.  The physical bound is the swap economy's victim
// slots (one slot each, entries uncapped), not the executor's tally.  A host claim is recorded as Ram, so the
// record and tier_now() agree (adaptive-systems-audit, F1).
struct BrainCopyPort final : hyper::net_load::CopyPort {
    Engine* e = nullptr;
    double copy_ms = 0.146;
    // The experts this call is about to route, per layer, so a slot the router will read is never the victim:
    // cur_used is this layer's routing (brain_prefetch computed it from the same scores), view_used is the
    // lookahead's predicted routing for the layer after it.  -1/null for any other layer (an adapt or decay
    // intent); that move has no such guarantee and takes the ordinary least-rated victim.
    int cur_il = -1;
    int view_il = -1;
    const uint8_t* cur_used = nullptr;
    const uint8_t* view_used = nullptr;

    // Ask the follower for a VRAM slot for (il, ex) through the swap table the miss-promote path uses.  True
    // when a copy was asked, or was already in flight, or the expert is already resident.  All the admission
    // rules are the demand path's; the entry is acquired grow-on-demand, so no reservation is kept for the
    // demand asks that come later in this same moe() call.  Under swap_m_, exactly like the promo ask; the
    // follower does the copy, so nothing here touches CUDA.
    bool ask_vram(int il, int ex, const uint8_t* used, unsigned long long* bytes) {
        Engine& g = *e;
        if (g.recording_) return false;   // a capture is open: no grant, no follower wake from a brain fill (heat scan included)
        // Round 2, the pass gate: a card fill may not change any layer's slot while a pass is open, because
        // from the first routed layer to the eval boundary `card_moe()`'s uploaded row and the host miss list
        // may already hold the layer the tick calls "ahead".  cur_il is the conductor's layer and is >= 0 from
        // every tick; a negative value is the eval boundary, where no plan exists and a fill is allowed.  See
        // runtime/engine/experts/brain_slot_gate.hpp.
        if (!hyper::qwen4::brain_slot_mutation_allowed(cur_il)) {
            brain_slot_probe(il);
            return false;
        }
        // A card slot is taken only for a layer AHEAD of the tick's own.  On the mixed lane the layer on the
        // stack has its plan fixed before this call: moe_card_plan() uploads its slot row and its d_scale,
        // moe_card_pre() launches the picks, and the host seam then derives the CPU's miss list from
        // layers_[].slot.  Handing over one of its slots here would either drop a pick from the layer's sum (a
        // resident the host stops counting as a miss is also zeroed on the card) or add one the card already
        // computed (a detached victim), and the follower's copy would overwrite that slot under launches the
        // seam never waits for.  Refuse: the caller falls back to the host-pool claim (Ram), which cannot move
        // the card's plan.  A Preload for such a layer is still useful; it is not worth a wrong token.
        if (il <= cur_il) return false;
        const size_t ne = (size_t) g.n_expert_;
        const size_t x = (size_t) il * ne + (size_t) ex;
        const Layer& L = g.layers_[(size_t) il];
        *bytes = (unsigned long long) L.slot_bytes;
        if (L.slot[(size_t) ex] != nullptr) return true;   // already on the card
        std::lock_guard<std::mutex> l(g.swap_m_);
        // Already on its way: that is the answer, not a second copy of the same bytes.
        if (g.coming_[x] != 0 || g.in_flight_swap(il, ex) != nullptr) return true;
        // The least-rated resident this call will not route, never one the pass protects, never one its own
        // rhythm says is due again now, never one already handed over.  Same scan the demand ask runs.
        // HYPER_QWEN4_ROUTER_CACHE: an expired router lease in this layer is taken before any of them - the
        // filler of free VRAM is releasable by this pressure first, and taking it back needs no margin (the
        // lease ran out).  The protected/imminent/used/coming exclusions above still bind it.
        int victim = -1;
        double best = 0.0;
        int victim_exp = -1;
        double best_exp = 0.0;
        // HYPER_QWEN4_HEAT_EVICT=1 (exact 1, default off): rank the same candidates by session use first -
        // coldest (heat_use_) first, oldest last fire (last_fire_, the smaller stamp is the older pick) next,
        // least rated last - inside each class (expired lease, then ordinary), so the lease-first law survives.
        // Arm off, or heat_use_ unsized, is the scan below statement for statement.
        const bool heat_on = qwen4_heat_evict_arm() && !g.heat_use_.empty();
        uint32_t heat_best = (std::numeric_limits<uint32_t>::max)(), heat_best_exp = (std::numeric_limits<uint32_t>::max)();
        int64_t fire_best = (std::numeric_limits<int64_t>::max)(), fire_best_exp = (std::numeric_limits<int64_t>::max)();
        for (int o = 0; o < g.n_expert_; ++o) {
            const size_t xo = (size_t) il * ne + (size_t) o;
            if (L.slot[(size_t) o] == nullptr || g.coming_[xo] != 0) continue;
            if (used != nullptr && used[(size_t) o] != 0) continue;
            if (g.policy_ && (g.policy_->is_protected(xo) || g.policy_->imminent(xo))) continue;
            const double r = g.expert_rating(il, xo);
            if (!heat_on) {
                if (xo < g.router_mark_.size() && g.router_mark_[xo] != 0 &&
                    g.router_until_[xo] <= g.answer_written_ && (victim_exp < 0 || r < best_exp)) {
                    victim_exp = o;
                    best_exp = r;
                }
                if (victim < 0 || r < best) {
                    victim = o;
                    best = r;
                }
                continue;
            }
            const uint32_t h = xo < g.heat_use_.size() ? g.heat_use_[xo] : 0u;
            const int64_t f = xo < g.last_fire_.size() ? g.last_fire_[xo] : 0;
            const bool expired_lease = xo < g.router_mark_.size() && g.router_mark_[xo] != 0 &&
                                       g.router_until_[xo] <= g.answer_written_;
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
        if (victim < 0) return false;
        const size_t xo = (size_t) il * ne + (size_t) victim;
        if (victim_exp >= 0) {
            // An expired router lease: releasable by this pressure first, no admission margin - its TTL ran
            // out.  Its mark is left for router_cache_ask's sweep to clear (the slot is null from here on).
        } else if (heat_on && heat_best == 0) {
            // HYPER_QWEN4_HEAT_EVICT: never used this session, dies margin-free.  A brain preload is a
            // prediction, not a flood, so a warm victim below keeps the swap_wins/classic margin.
        } else if (g.policy_) {
            const float b = (float) L.slot_bytes;
            if (!g.policy_->swap_wins(x, b, xo, b, g.best_il_.empty() ? 0.f : g.best_il_[(size_t) il], g.n_swap_))
                return false;
        } else {
            // The classic rule follow() runs without a policy: 1.25x the resident's rating, and 1.15x more
            // against a workhorse in the layer's top used slice.
            double need = kBrainPromoteRatingMargin;
            if ((size_t) il < g.used_thresh_.size() && g.used_raw(il, xo) > g.used_thresh_[(size_t) il])
                need *= kBrainPromoteRatingGuard;
            if (g.expert_rating(il, x) < need * best) return false;
        }
        Engine::Swap* s = g.swap_acquire_locked();   // grows when none is free; swap_m_ held above
        // The slot changes hands exactly as the demand ask hands it over: the victim leaves layers_[].slot now,
        // the follower's copy fills it, and the claim sets it back.  No VRAM is allocated.
        s->il = il;
        s->e = ex;
        uint8_t*& given = g.layers_[(size_t) il].slot[(size_t) victim];
        s->slot = given;
        given = nullptr;
        s->adds = false;
        g.staged_il_ = -1;   // the staging buffer holds what was not cached
        g.coming_[x] = 1;
        s->from = -1;
        if (!g.pool_of_.empty()) {
            const int32_t v = g.pool_of_[x];
            if (v >= 0 && g.pool_state_[(size_t) v].load(std::memory_order_acquire) == 0) {
                s->from = v;
                ++g.pool_pin_[(size_t) v];
            }
        }
        s->takes = -1;
        s->gets = -1;
        s->pin = -1;
        s->ahead = true;        // a prediction, not a miss: R04 may give its copy a pool entry of its own
        s->sched_start = -1.0;
        s->mapped = !g.pool_ || (x < g.kept_.size() && g.kept_[x] != 0);
        if (g.policy_) g.policy_->note_evicted(xo);
        if (g.pool_ && s->from >= 0 && xo < g.kept_.size() && g.kept_[xo] == 0) s->gets = (int64_t) xo;
        if (g.pool_ && x < g.kept_.size() && g.kept_[x] != 0) {
            g.kept_[x] = 0;
            g.kept_[xo] = 1;
            s->takes = (int64_t) xo;
        }
        s->at.store(Engine::Swap::kAsked);
        g.swap_cv_.notify_one();
        return true;
    }

    bool apply(const hyper::net_load::Move& m, unsigned long long* bytes, double* ms,
               hyper::expert_brain::Home* placed) override {
        using hyper::expert_brain::Home;
        const Layer& L = e->layers_[(std::size_t) m.layer];
        const std::size_t x = (std::size_t) m.layer * (std::size_t) e->n_expert_ + (std::size_t) m.expert;
        Home landed = Home::Nvme;
        if (m.to == Home::Vram) {
            // The card path is off exactly where the demand ask is off (a frozen, speculative or read-active
            // run, or no swap table): there the move keeps today's host-pool claim, so an identity arm moves
            // no expert split and a brain Preload is still a fast CPU read.
            const bool card = e->n_swap_ > 0 && !e->swap_.empty() && !e->freeze_experts_ && !e->spec_hold_ &&
                              !e->read_active_ && !e->block_pass_;
            const uint8_t* used = m.layer == cur_il ? cur_used : (m.layer == view_il ? view_used : nullptr);
            if (card && ask_vram(m.layer, m.expert, used, bytes)) {
                // Asked (the follower will copy it) or already on its way.  While in flight the record stays at
                // its source; tier_now() flips it to Vram at the claim.  See the note above on why Vram here
                // would drift the executor's tally.
                landed = L.slot[(std::size_t) m.expert] ? Home::Vram : m.from;
                *ms = copy_ms;
            } else {
                const Engine::Claim c = e->pool_claim(m.layer, (std::size_t) m.expert);
                if (c == Engine::Claim::NoSlot) return false;
                // The same three facts tier_now() reads: layers_[].slot is the card, kept_ and pool_of_ are RAM.
                landed = L.slot[(std::size_t) m.expert]
                             ? Home::Vram
                             : ((!e->kept_.empty() && e->kept_[x]) || (e->pool_ && e->pool_of_[x] >= 0))
                                   ? Home::Ram
                                   : Home::Nvme;
                *bytes = (unsigned long long) L.slot_bytes;
                *ms = copy_ms;
            }
        } else {
            e->brain_evict(m.layer, m.expert);
            landed = L.slot[(std::size_t) m.expert]
                         ? Home::Vram
                         : ((!e->kept_.empty() && e->kept_[x]) || (e->pool_ && e->pool_of_[x] >= 0)) ? Home::Ram
                                                                                                   : Home::Nvme;
            *bytes = (unsigned long long) L.slot_bytes;
            *ms = 0.0;
        }
        if (placed != nullptr) *placed = landed;
        return true;
    }
};

// HYPER_QWEN4_ROUTER_CACHE=1: one demand copy asked at pick time, into a router-cache lease.  moe.cpp's
// pre-pass (after the router fence, before any launch or wait of this call) calls this for every distinct
// non-resident pick, so the follower's copy starts under this layer's card work instead of after it (the
// miss-promote ask at the end of moe()).  It is the demand path's own economy, never a second allocator:
// one swap-table entry (acquired grow-on-demand), one victim resident's slot reused (no VRAM is allocated,
// so the free-VRAM bound is the victim slot), the follower's copy, claim_swap's arrival.  What is new is
// only the lease: the slot is marked at the ask, holds after landing until its TTL in written tokens
// runs out, and an expired lease is
// the first victim the next ask takes (here, in ask_vram above and in moe()'s promo scan).  Brain pressure
// is not widened: the pass gate (brain_slot_gate.hpp) is untouched - this is a demand ask on the miss-promote
// path's own authority, and its victim scan excludes every pick of this call (used), every coming_ expert,
// and every protected/imminent resident, so no slot a queued launch of this call reads is handed over.
bool Engine::router_cache_ask(int il, int e, const uint8_t* used) {
    // Capture legality (2026-12-11 crash, heat-on): a grant here mutates a slot the captured graph reads,
    // wakes the follower mid-capture (its guard record on st_ then races the open capture) and, on the heat
    // flood path, prints once - all reachable while recording_ when a caller outside moe()'s gated pre-pass
    // asks.  Refused by name before any lock, scan, print, prewarm enqueue or notify: a captured graph reads
    // no new slot (the pre-pass's own law in moe.cpp), and the touch is served on the host this call.
    if (recording_) return false;
    if (il < 0 || (size_t) il >= layers_.size() || e < 0 || e >= n_expert_) return false;
    if (swap_.empty()) return false;   // the follower never started (no cached experts at load)
    const size_t ne = (size_t) n_expert_;
    const size_t x = (size_t) il * ne + (size_t) e;
    if (x >= router_mark_.size() || x >= coming_.size()) return false;
    Layer& L = layers_[(size_t) il];
    if (L.slot[(size_t) e] != nullptr) return false;
    std::lock_guard<std::mutex> l(swap_m_);
    if (coming_[x] != 0 || in_flight_swap(il, e) != nullptr) return false;
    // Sweep this layer's stale leases first: a mark whose expert holds no slot and is not on its way was
    // victimized by a path this file does not own (follow(), the cache-size pass); the lease is gone, and
    // the live count only ever overcounted until here.
    for (int o = 0; o < n_expert_; ++o) {
        const size_t xo = (size_t) il * ne + (size_t) o;
        if (router_mark_[xo] != 0 && L.slot[(size_t) o] == nullptr && coming_[xo] == 0) {
            router_mark_[xo] = 0;
            router_until_[xo] = 0;
            if (router_live_ > 0) --router_live_;
        }
    }
    // The split bound, by name: the router cache never holds more than kRouterCacheSplit live leases, so the
    // expert cache's floor (below) is never competed with by an unbounded filler.  The controller that moves
    // this number from the hit counters is PENDING sim; the refusal is counted for it.  Reclaim first (audit
    // S1): at the cap the sweep above cannot free a held slot's lease (it clears only slot-null marks), so an
    // all-expired lease set would refuse every later ask before the victim scan below could take the expired
    // victim, forever.  An expired lease this layer's scan can take (slot held, not coming/used, not
    // protected/imminent) is taken there and its lease clears at the handover, before the new lease counts.
    // With none here, expired leases elsewhere are cleared (a slot stays resident, unleased) until the count
    // drops below the cap.  The split refusal fires only when no expired lease remains reclaimable anywhere.
    if (router_live_ >= kRouterCacheSplit) {
        bool reclaimable = false;
        for (int o = 0; o < n_expert_ && !reclaimable; ++o) {
            const size_t xo = (size_t) il * ne + (size_t) o;
            if (L.slot[(size_t) o] == nullptr || coming_[xo] != 0) continue;
            if (used != nullptr && used[(size_t) o] != 0) continue;
            if (policy_ && (policy_->is_protected(xo) || policy_->imminent(xo))) continue;
            if (router_mark_[xo] != 0 && router_until_[xo] <= answer_written_) reclaimable = true;
        }
        if (!reclaimable) {
            for (size_t other = 0; other < router_mark_.size() && other < router_until_.size() &&
                                        other < coming_.size();
                 ++other) {
                if (router_mark_[other] == 0 || router_until_[other] > answer_written_ || coming_[other] != 0)
                    continue;
                router_mark_[other] = 0;
                router_until_[other] = 0;
                if (router_live_ > 0) --router_live_;
                if (router_live_ < kRouterCacheSplit) {
                    reclaimable = true;
                    break;
                }
            }
        }
        if (!reclaimable) {
            ++router_refused_split_;
            return false;
        }
    }
    // HYPER_QWEN4_HEAT_EVICT=1 flood rule, named: this ask is a routed pick's copy at pick time, so the
    // worth_swap floor is skipped and the margin below never makes it wait for a slot.  Arm off keeps the
    // gate statement for statement (and the ask works identically with the router arm off its own file).
    const bool heat_on = qwen4_heat_evict_arm() && x < heat_use_.size();
    if (heat_on) {
        // flood never waits for a slot (see the margin below); no worth_swap refusal here
    } else if (policy_ && !policy_->worth_swap(x)) {
        ++router_refused_floor_;
        return false;
    }
    // Victim order: an expired router lease of this layer first (least rated), else the least-rated resident
    // this call did not route - the miss-promote scan verbatim (protected/imminent/coming/used excluded).
    // HYPER_QWEN4_HEAT_EVICT=1 ranks inside each class by session use (coldest first), oldest last fire next,
    // rating last; arm off is the scan statement for statement.
    int victim = -1;
    double best = 0.0;
    int victim_exp = -1;
    double best_exp = 0.0;
    uint32_t heat_best = (std::numeric_limits<uint32_t>::max)(), heat_best_exp = (std::numeric_limits<uint32_t>::max)();
    int64_t fire_best = (std::numeric_limits<int64_t>::max)(), fire_best_exp = (std::numeric_limits<int64_t>::max)();
    for (int o = 0; o < n_expert_; ++o) {
        const size_t xo = (size_t) il * ne + (size_t) o;
        if (L.slot[(size_t) o] == nullptr || coming_[xo] != 0) continue;
        if (used != nullptr && used[(size_t) o] != 0) continue;
        if (policy_ && (policy_->is_protected(xo) || policy_->imminent(xo))) continue;
        const double r = expert_rating(il, xo);
        if (!heat_on) {
            if (router_mark_[xo] != 0 && router_until_[xo] <= answer_written_ && (victim_exp < 0 || r < best_exp)) {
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
        const bool expired_lease = router_mark_[xo] != 0 && router_until_[xo] <= answer_written_;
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
    const bool expired_lease = victim_exp >= 0;
    if (expired_lease) {
        victim = victim_exp;
        best = best_exp;
    }
    if (victim < 0) {
        ++router_refused_floor_;
        return false;
    }
    const size_t xo = (size_t) il * ne + (size_t) victim;
    if (!expired_lease) {
        // The expert-cache floor, by name: a non-lease resident is given up only when this expert beats it by
        // the demand path's own admission (swap_wins, or the 1.25x/1.15x classic rule).  An expired lease
        // needs no margin - its TTL ran out, which is what makes the router cache the filler, not the floor.
        // HYPER_QWEN4_HEAT_EVICT=1 named flood rule: this ask is at pick time for an expert this call routed
        // to, so it never waits for a slot - a count==0 victim dies margin-free, and when every candidate is
        // warm the coldest warm (heat_best) still dies, logged once.  Arm off keeps the floor below intact.
        if (heat_on) {
            if (heat_best > 0 && !heat_evict_preempt_told_) {
                heat_evict_preempt_told_ = true;
                std::fprintf(stderr,
                             "hyper: qwen4: heat evict: router flood preempts coldest warm victim L%d e%d (session uses %u)\n",
                             il, victim, heat_best);
            }
        } else if (policy_) {
            const float b = (float) L.slot_bytes;
            if (!policy_->swap_wins(x, b, xo, b, best_il_.empty() ? 0.f : best_il_[(size_t) il], n_swap_)) {
                ++router_refused_floor_;
                return false;
            }
        } else {
            double need = kBrainPromoteRatingMargin;
            if ((size_t) il < used_thresh_.size() && used_raw(il, xo) > used_thresh_[(size_t) il])
                need *= kBrainPromoteRatingGuard;
            if (expert_rating(il, x) < need * best) {
                ++router_refused_floor_;
                return false;
            }
        }
    }
    // Acquired grow-on-demand: entry shortage is never a refusal here (router_refused_busy_ stays 0
    // for it); the refusals above are the physical ones - no victim slot, the floor/margins, the split.
    Swap* s = swap_acquire_locked();
    // The handover, field for field the miss-promote ask's (moe.cpp): the victim leaves layers_[].slot now,
    // the follower fills it, claim_swap sets it back.  ahead=false: a routed pick is demand, not a guess, so
    // sched_plan_swaps() classes it Mandatory (net_load/schedule_glue.hpp class_of).
    s->il = il;
    s->e = e;
    uint8_t*& given = L.slot[(size_t) victim];
    s->slot = given;
    given = nullptr;
    s->adds = false;
    staged_il_ = -1;   // the staging buffer holds what was not cached
    coming_[x] = 1;
    // Dual-source lane (owner 2026-12-11), decided by residency at this ask, never a fixed ratio: a ready RAM
    // pool slot (pool_state_ == 0; 1 is being read, 2 failed) is the RAM lane - `from` set, held by pool_pin_,
    // the follower's one-span memcpy from pool_at().  Otherwise the NVMe lane: `from` stays -1 and the follower
    // reads the mapping (kept_ pages warm) or read_file()s it from the files.  Counted here, on the granted ask
    // only (every refusal returned above), so the inflow share is read from the counters, never asserted.
    s->from = -1;
    if (!pool_of_.empty()) {
        const int32_t v = pool_of_[x];
        if (v >= 0 && pool_state_[(size_t) v].load(std::memory_order_acquire) == 0) {
            s->from = v;
            ++pool_pin_[(size_t) v];
        }
    }
    if (s->from >= 0) {
        ++router_ram_copies_;
        router_ram_bytes_ += (int64_t) L.slot_bytes;
    } else {
        ++router_nvme_copies_;
        router_nvme_bytes_ += (int64_t) L.slot_bytes;
    }
    s->takes = -1;
    s->gets = -1;
    s->pin = -1;
    s->ahead = false;
    s->sched_start = -1.0;
    s->mapped = !pool_ || (x < kept_.size() && kept_[x] != 0);
    if (policy_) policy_->note_evicted(xo);
    if (pool_ && s->from >= 0 && xo < kept_.size() && kept_[xo] == 0) s->gets = (int64_t) xo;
    if (pool_ && x < kept_.size() && kept_[x] != 0) {
        kept_[x] = 0;
        kept_[xo] = 1;
        s->takes = (int64_t) xo;
    }
    if (router_mark_[xo] != 0) {   // the victim's own lease, if any, ends with its slot
        router_mark_[xo] = 0;
        router_until_[xo] = 0;
        if (router_live_ > 0) --router_live_;
    }
    // HYPER_QWEN4_CPU_PREWARM=1 (experts.cpp; router only by name - the miss-promote ask in moe.cpp
    // carries the same handover fields but its site is outside this slice, so it enqueues nothing):
    // a mapped NVMe copy only - from >= 0 reads a ready RAM slot (no mapping page is faulted by the
    // follower), and !mapped streams through read_file(), whose pages deliberately stay out of this
    // process's working set (rows.cpp), so touching them here would undo that.  Mapped is the warm
    // signal: the NVMe lane's get() then memcpy's the mapping (`mapped || !read_file(...)`), and
    // when the touches landed first that memcpy is RAM speed.  Enqueued BEFORE the kAsked store and
    // the wakeup below, under swap_m_ (lock order swap_m_ -> prewarm_m_ in experts.cpp), so the
    // touch races the copy start instead of following it; the touch only reads the mapping, so it
    // cannot race the follower's writes.  Arm off: cpu_prewarm_enqueue returns on prewarm_on_.
    if (s->from < 0 && s->mapped) cpu_prewarm_enqueue(il, e);
    s->at.store(Swap::kAsked);
    router_mark_[x] = 1;
    router_until_[x] = answer_written_ + router_cache_ttl_tokens();
    ++router_live_;
    ++router_asks_;
    swap_cv_.notify_one();
    return true;
}

// HYPER_QWEN4_ROUTER_CACHE=1: the counters serve's per-request line prints, so both lanes' traffic is read
// from the engine and never assumed.  False with the arm off, which leaves that line byte for byte today's.
// A split's cards each hold their own counters; the line is the model's, so the chain adds.
bool Engine::router_cache_counters(int64_t& asks, int64_t& hits, int64_t& ram, int64_t& nvme, int64_t& ram_bytes,
                                   int64_t& nvme_bytes, int64_t& rsplit, int64_t& rfloor, int64_t& rbusy) const {
    if (!router_cache_arm_pool()) return false;
    asks = hits = ram = nvme = ram_bytes = nvme_bytes = rsplit = rfloor = rbusy = 0;
    for (const Engine* e = this; e != nullptr; e = e->next_.get()) {
        asks += e->router_asks_;
        hits += e->router_hits_;
        ram += e->router_ram_copies_;
        nvme += e->router_nvme_copies_;
        ram_bytes += e->router_ram_bytes_;
        nvme_bytes += e->router_nvme_bytes_;
        rsplit += e->router_refused_split_;
        rfloor += e->router_refused_floor_;
        rbusy += e->router_refused_busy_;
    }
    return true;
}

// With the brain on (HYPER_BRAIN unset arms it, =0 disarms), one conductor decision point.  Called from moe() after the router event is waited on, when h_rl_
// (this layer's scores) and h_ahead_ (the next MoE layer's scores) are both valid host data.  The tick is the
// engine's real state: this layer's routed ids, the one lookahead view this engine predicts, the engine's own
// residency, and the timing the engine measured (one slot's H2D at copy_ms_per_byte_, route_ms_ for a layer).  The
// conductor's actions run in its fixed order - Preloads value-descending, then Evicts value-ascending - and in no
// other order; the net-load executor carries them out, a Preload to VRAM through the card's swap economy (the
// demand miss's own), an Evict through brain_evict().
void Engine::brain_prefetch(int il, int n, size_t part) {
    if (!brain_on_ || !conductor_ || !pool_ || block_pass_ || n <= 0 || n > 16) return;
    if (n_used_ <= 0 || n_used_ > kMaxUsed) return;
    // Capture legality (2026-12-11, heat-on crash): this tick runs inside a recorded moe_card on the first
    // decode (its claim loop queries s.done, its conductor step can grant a heat-ranked ask_vram or a
    // pool_claim, waking the follower mid-capture).  With heat or the router cache armed the tick is refused
    // while recording and runs at the next eager call instead; both arms off keep today's tick statement for
    // statement (prefetch only, never a launch, so the captured graph is unchanged either way).
    if (recording_ && (qwen4_heat_evict_arm() || router_cache_arm_pool())) return;
    // A card slot asked for at an earlier layer, whose upload has already finished, is claimed here, ahead of
    // the layers still to come.  Only a completed upload is taken (cudaEventQuery, never a wait), so no token
    // blocks here and no copy runs on this thread; the follower still does every copy, and follow() claims
    // whatever is left at the eval boundary.  It is the same arrival path, claim_swap().  A frozen run
    // (HYPER_FREEZE_EXPERTS / HYPER_SPEC_FIXED) claims nothing, exactly as follow() claims nothing: the split
    // between the card's experts and the CPU's is that request's first token's, so an identity arm keeps its
    // bits.
    // Only a copy for a layer THIS CALL HAS NOT PLANNED YET is claimed here.  The mixed lane's plan is already
    // fixed when this tick runs (moe_card_plan() uploads the slot row and d_scale, moe_card_pre() launches the
    // picks, and moe_card_seam() reads the picks back and then derives the CPU's miss list from
    // layers_[].slot).  A claim that set a slot for the layer on the stack would make the card's zeroed misses
    // and the host's miss list disagree, so that expert would be computed by neither; a fill that detached one
    // would be computed twice.  So this layer, and every layer behind it, keeps the slot table its plan was
    // made from: follow() claims an arrived copy at the next eval boundary, where no launch is queued to read
    // it, and the prediction lands one token later instead of corrupting this one.
    for (int j = 0; j < n_swap_ && !freeze_experts_; ++j) {
        Swap& s = *swap_[(size_t) j];
        if (s.il <= il || s.at.load() != Swap::kSent) continue;
        // Round 2, the pass gate: an arrived copy is not claimed mid-pass for any layer, the tick's own or one
        // ahead, because a pass's slot rows are already uploaded and a plan may already read this layer.  It
        // waits for follow() at the eval boundary, which claims every arrived copy itself, where no launch or
        // host miss list holds the slot.  The prediction still lands, one token later.
        if (!hyper::qwen4::brain_slot_mutation_allowed(il)) break;
        const cudaError_t arrived = cudaEventQuery(s.done);
        if (arrived == cudaErrorNotReady) continue;
        ck(arrived, "expert upload");
        claim_swap(s);
    }
    const size_t ne = (size_t) n_expert_;
    const int per_row = n_used_;
    float* const tmp = route_tmp_.data();
    int ids[16 * kMaxUsed];
    float wtmp[16 * kMaxUsed];
    // This layer's routed ids, by the rule the row loop below spells out, from the scores already on the host.  The
    // same call the row loop makes, so the brain observes exactly the routing the layer is about to compute.
    for (int r = 0; r < n; ++r)
        route(il, h_rl_ + (size_t) r * ne, tok_ ? tok_[r] : -1, ids + (size_t) r * per_row,
              wtmp + (size_t) r * per_row, tmp);
    // The view: the next MoE layer's router, scored on this layer's input by moe_router(), with the weights route()
    // gives as the planner's score (non-negative, summed per row and capped there, which is what plan_preloads()
    // expects).  part is the ev stream moe() is on, the same one moe_router() wrote.
    hyper::expert_brain::LayerView view;
    int n_views = 0;
    int j = il + 1;
    while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
    if (j < n_layer_) {
        int* const cand = brain_cand_.data();
        float* const score = brain_score_.data();
        for (int r = 0; r < n; ++r)
            route(j, h_ahead_ + part * 16 * ne + (size_t) r * ne, -1, cand + (size_t) r * per_row,
                  score + (size_t) r * per_row, tmp);
        view.layer = j;
        view.distance = 1;
        view.cand = cand;
        view.score = score;
        view.rows = n;
        view.per_row = per_row;
        view.experts = n_expert_;
        // The probation set: the routing this view predicts for the next MoE layer is exactly what the
        // model will ask for next, so the tier machine remembers it as its prediction set (Brain::predict).
        // Until 2026-12-11 predict() had no caller at runtime: the C/W/B/P state machine could promote a
        // confirmed prediction but no site ever installed one. A confirmed member becomes Buffer (and a
        // load intent, wired below in the conductor); a miss returns to Out after Weights::probation, so a
        // wrong guess is bounded by the probation window rather than kept. predict() gates on that same
        // window itself, so the call is cheap and a set is replaced only once it has had its chance.
        conductor_->brain().predict(j, cand, n * per_row);
        ++n_views;
    }
    brain_fill_resident(il);
    if (n_views > 0) {
        brain_fill_resident(j);
        view.resident = brain_resident_.data() + (size_t) j * ne;
    }
    hyper::expert_brain::Tick t;
    t.layer = il;
    t.rows = n;
    t.ids = ids;
    t.per_row = per_row;
    t.views = n_views > 0 ? &view : nullptr;
    t.n_views = n_views;
    t.resident = brain_resident_.data();
    // One expert's H2D at the rate load() measured, else the conductor's documented estimate; one layer's compute
    // from the staging path's own clock, else its estimate.  Both are engine numbers or named estimates, never a
    // second source, and the arm-off path never reads either.
    size_t slot_bytes = 0;
    for (const Layer& M : layers_) if (M.moe) { slot_bytes = M.gu2() + M.d_bytes; break; }
    t.copy_ms = (slot_bytes && copy_ms_per_byte_ > 0.0) ? (double) slot_bytes * copy_ms_per_byte_ : 0.146;
    t.layer_ms = route_ms_ > 0.0 ? route_ms_ : 0.250;
    t.n_expert = n_expert_;
    t.n_layer = n_layer_;
    constexpr int kActs = 64;
    hyper::expert_brain::Action acts[kActs];
    int cap = prefetch_k_ * n;   // the work the stock top-k did: k experts of each row
    if (cap > kActs) cap = kActs;
    const int na = conductor_->step(t, acts, cap);
    // The actions are the planner's move list for this call.  The net-load executor carries them out inside the
    // call's copy budget - a queued claim or an evict release, never a wait - and the hit-rate KPI is fed the
    // result, so one call runs the brain and the lane in the same place.  With HYPER_BRAIN off, brain_prefetch()
    // returned on its first line and none of this runs.
    brain_netload(il, n, ids, per_row, acts, na, t.copy_ms);
    ++brain_ticks_;
    brain_preloads_ += conductor_->last_preloads();
    brain_evicts_ += conductor_->last_evicts();
    brain_depth_ = conductor_->last_depth();
    // HYPER_BRAIN_TRACE=1: one line a decision point, never a token.  Unset (the default) the branch is one bool.
    static const bool trace = [] {
        const char* v = std::getenv("HYPER_BRAIN_TRACE");
        return v && v[0] != '0';
    }();
    if (trace)
        std::fprintf(stderr, "brain: tick L%d rows %d views %d depth %d pre %d ev %d\n", il, n, n_views,
                     conductor_->last_depth(), conductor_->last_preloads(), conductor_->last_evicts());
}

// The brain's net-load lane: this tick's ordered actions are the planner's move list, the executor spends the
// call's copy budget on them in that order (deferring, never waiting), and the hit-rate KPI is fed this layer's
// routed uses.  Called only from brain_prefetch(), so the arm off never reaches it and no lane state is built.
void Engine::brain_netload(int il, int n, const int* ids, int per_row, const hyper::expert_brain::Action* acts,
                           int na, double copy_ms) {
    using hyper::expert_brain::Home;
    const std::size_t ne = (std::size_t) n_expert_;
    const std::size_t cells = (std::size_t) n_layer_ * ne;
    if (!netload_exec_.opened()) {
        netload_exec_.open(n_expert_, hyper::net_load::Executor::kQueueCap);
        netload_rec_.assign(cells, hyper::net_load::LiveRecord{});
        for (int l = 0; l < n_layer_; ++l)
            for (int e = 0; e < n_expert_; ++e) {
                hyper::net_load::LiveRecord& r = netload_rec_[(std::size_t) l * ne + (std::size_t) e];
                r.layer = l;
                r.expert = e;
                r.tier = Home::Nvme;
            }
        netload_exec_.seed(netload_rec_.data(), (int) cells);
    }
    // The engine's residency is the truth (the same three facts brain_fill_resident() reads).  The pair's tier is
    // refreshed before it is priced, so a move the follower or the pool already made is not asked for twice.
    const auto tier_now = [this](int l, int e) {
        const Layer& L = layers_[(std::size_t) l];
        const std::size_t x = (std::size_t) l * (std::size_t) n_expert_ + (std::size_t) e;
        if (L.slot[(std::size_t) e]) return Home::Vram;
        if ((!kept_.empty() && kept_[x]) || (pool_ && pool_of_[x] >= 0)) return Home::Ram;
        return Home::Nvme;
    };
    netload_moves_.clear();
    // Round 3 (2026-12-11): the pass gate reaches the RAM pool.  Round 2 closed the VRAM slot
    // (ask_vram's gate, the claim loop's gate), but a refused card fill falls back in apply() to
    // pool_claim() -- a RAM slot reassigned, its bytes queued for overwrite -- and an Evict move
    // reaches brain_evict(), which frees a RAM slot and drops its pages.  Both ran here at every
    // tick, mid-pass, for the tick's own layer (decay intents), the view layer (planner preloads)
    // and any layer an adapt intent named.  Their safety rested on join timing and on
    // pool_victim()'s trial rule, which clears a protected slot's ref, then its prot mark under
    // pressure, then returns it inside one three-wrap search; brain_evict() never checked
    // pool_tick_ at all, so a slot claimed this pass (tick = pool_now_ + 4, prot untouched) was
    // freed the moment its read completed.  That is the mutation class round 2 proved for VRAM,
    // one tier down.  So no move is listed while a pass is open: apply()'s fallbacks stay the
    // boundary path (tick_layer < 0), the tick predicts and counts, and execute() below still
    // runs on an empty listing, draining stale queue entries.  follow() at the eval boundary
    // still promotes by its own ratings; the demand pool_take still claims on a miss.
    const bool pass_open = !hyper::qwen4::brain_slot_mutation_allowed(il);
    if (pass_open) brain_pool_probe(il);
    for (int i = 0; !pass_open && i < na; ++i) {
        const hyper::expert_brain::Action& a = acts[i];
        if (a.layer < 0 || a.layer >= n_layer_ || a.expert < 0 || a.expert >= n_expert_) continue;
        netload_rec_[(std::size_t) a.layer * ne + (std::size_t) a.expert].tier = tier_now(a.layer, a.expert);
        const Home from = netload_rec_[(std::size_t) a.layer * ne + (std::size_t) a.expert].tier;
        const Home to = a.kind == hyper::expert_brain::ActKind::Preload ? Home::Vram : Home::Nvme;
        if (from == to) continue;
        // A card copy is already on its way (this lane's earlier tick, or the demand miss-promote's ask): listing
        // it again would grade one fill as granted at every tick it stays in flight.  coming_ is set only by the
        // swap ask paths, so it means exactly "on its way into a card slot".
        const std::size_t x = (std::size_t) a.layer * ne + (std::size_t) a.expert;
        if (to == Home::Vram && !coming_.empty() && coming_[x] != 0) continue;
        // This engine has no standalone VRAM evict (the follower's trade owns a card slot), so an evict of a
        // resident card expert is left alone rather than poked into a hole, exactly as brain_evict() does.
        if (a.kind == hyper::expert_brain::ActKind::Evict && from == Home::Vram) continue;
        hyper::net_load::Move m;
        m.layer = a.layer;
        m.expert = a.expert;
        m.from = from;
        m.to = to;
        m.value = a.value;
        netload_moves_.push_back(m);
    }
    // The budget's units are one expert's slot and the conductor's own preload count (what the copy service can
    // hide under this layer).  Only a listed move runs, in the planner's order; NVMe and RAM stay unbounded here
    // because this engine never spills and never evicts a card slot to make room.
    std::size_t slot_bytes = 0;
    for (const Layer& M : layers_)
        if (M.moe) {
            slot_bytes = M.slot_bytes;
            break;
        }
    hyper::net_load::ExecLimits lim;
    lim.ms_budget = (double) std::max(1, conductor_->budget()) * copy_ms;
    // F1 (adaptive-systems-audit): the card's real slot capacity, never -1 ("unbounded").  load/experts_fill.cpp:511
    // is the count site - `cache_experts_ += n_expert_` for every layer whose slots it queues in layers_[].slot,
    // and :560 sets -1 when no arena exists - so this is the number the filler actually sized, not a second count.
    lim.slots.vram_slots = cache_experts_ > 0 ? cache_experts_ : 0;
    lim.slots.ram_slots = -1;
    lim.slots.nvme_slots = -1;
    lim.slot_bytes = (unsigned long long) slot_bytes;
    lim.copy_ms = copy_ms;
    // The experts this call is about to route, so a card slot the router will read is never the victim of a
    // fill: this layer's ids (the same ones brain_prefetch() priced), and the lookahead's predicted routing for
    // the next MoE layer (brain_cand_, filled by the view this tick).  Any other layer an adapt or decay intent
    // names has no such guarantee and takes the ordinary least-rated victim.  Thread-local because the vectors
    // are reused every tick and never outlive this execute() call.
    static thread_local std::vector<uint8_t> used_cur, used_view;
    used_cur.assign(ne, 0);
    for (int r = 0; r < n; ++r)
        for (int k = 0; k < per_row; ++k) {
            const int ex = ids[(std::size_t) r * (std::size_t) per_row + (std::size_t) k];
            if (ex >= 0 && ex < n_expert_) used_cur[(std::size_t) ex] = 1;
        }
    int view_layer = -1;
    used_view.assign(ne, 0);
    {
        int j = il + 1;
        while (j < n_layer_ && !layers_[(std::size_t) j].moe) ++j;
        if (j < n_layer_) {
            view_layer = j;
            const int* cand = brain_cand_.data();
            for (int r = 0; r < n; ++r)
                for (int k = 0; k < per_row; ++k) {
                    const int ex = cand[(std::size_t) r * (std::size_t) per_row + (std::size_t) k];
                    if (ex >= 0 && ex < n_expert_) used_view[(std::size_t) ex] = 1;
                }
        }
    }
    BrainCopyPort port;
    port.e = this;
    port.copy_ms = copy_ms;
    port.cur_il = il;
    port.cur_used = used_cur.data();
    port.view_il = view_layer;
    port.view_used = used_view.data();
    const hyper::net_load::ExecResult netload_res =
        netload_exec_.execute(netload_moves_.data(), (int) netload_moves_.size(), netload_rec_.data(),
                              (int) netload_rec_.size(), lim, port);
    // HYPER_QWEN4_BRAIN_STATS: hand the executor's outcome back to the conductor so the one line counts what
    // LANDED (completed) and what the copy path refused beside what was asked.  note_netload() is one bool
    // test with the arm off, so the run and the line are unchanged then; the ExecResult is the executor's own,
    // never re-derived here.
    conductor_->note_netload(netload_res.completed, netload_res.refused);
    // The KPI the planner reads back: one use a routed id, a hit when the expert sits in VRAM after this call's
    // moves.  O(routed), no allocation, no clock; a step that routed nothing does not pull the rate down.
    for (int r = 0; r < n; ++r)
        for (int k = 0; k < per_row; ++k) {
            const int e = ids[(std::size_t) r * (std::size_t) per_row + (std::size_t) k];
            if (e < 0 || e >= n_expert_) continue;
            netload_kpi_.note(tier_now(il, e) == Home::Vram);
        }
    netload_kpi_.advance(n);
}

// The engine's own residency as the brain reads it, one byte an expert.  layers_[].slot is the card, kept_ the RAM
// working set, pool_of_ the pool's slots: exactly the three facts pool_claim() tests, so a Preload the planner
// believes is missing is one the loader agrees is missing, and a hint can never disagree with the loader.  It is
// rewritten from those arrays at each decision point and never stored back: one residency truth, viewed here.
void Engine::brain_fill_resident(int layer) {
    const Layer& L = layers_[(size_t) layer];
    const size_t base = (size_t) layer * (size_t) n_expert_;
    unsigned char* const row = brain_resident_.data() + base;
    for (int e = 0; e < n_expert_; ++e) {
        // Resident means in VRAM (conductor.hpp contract). RAM/pool experts are a tier below: counting
        // them resident made the planner skip preloads for experts that still cost a CPU miss.
        row[e] = L.slot[(size_t) e] ? 1u : 0u;
    }
}

// One Evict action, on the tier this engine can shrink one expert at a time: a pool slot is released for another
// expert, a kept RAM expert leaves the working set, and the expert's pages go as trim()'s go.  A card slot is left
// alone: this engine has no standalone evict of a VRAM slot - it changes hands only when the follower's trade gives
// it to another expert - so evicting a resident card expert is a no-op here, never a hole written into d_slots_.
void Engine::brain_evict(int layer, int expert) {
    const Layer& L = layers_[(size_t) layer];
    if (L.slot[(size_t) expert]) return;   // the card's: the follower's trade owns it, not this path
    const size_t x = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (pool_) {
        const int32_t v = pool_of_[x];
        if (v >= 0) {
            // A slot being read or copied cannot be handed on; the brain's intent waits for the next tick.
            if (pool_state_[(size_t) v].load(std::memory_order_acquire) != 0 || pool_pin_[(size_t) v]) return;
            // Round 2: nor may a slot this pass still holds.  pool_prot_ is the pool's own "used by this call
            // or the next" mark, and pool_victim() never takes a protected slot until the pressure rule lets it
            // go.  brain_evict() used to clear that mark and free the slot at once, which could overwrite the
            // bytes a posted CPU experts job was still reading (moe.cpp's cpu_experts_post): a wrong expert,
            // never a miss.  Leave the decision to pool_victim(), which owns the pressure rule.
            if (pool_prot_[(size_t) v]) return;
            pool_of_[x] = -1;
            pool_who_[(size_t) v] = -1;
            pool_ref_[(size_t) v] = 0;
        }
    }
    if (!kept_.empty()) kept_[x] = 0;
    expert_bytes(L, expert, expert + 1, drop_pages);
}

// Layer j's likeliest prefetch_k_ experts of each of n tokens, as moe_router() guessed them before ev_: those the CPU
// would read from the files get a slot now, and pool_threads_ read them while this layer is computed, every token's
// best guess first, then every token's second, and so on.  A slot read ahead is held through the calls up to its
// layer's (a window's halves are a call each): held for the next call alone, it could go to the other half's misses
// before its own half came to it.  It is on trial: one its layer does not use goes when the clock comes to it.
void Engine::pool_ahead(int j, int n, size_t part, int k) {
    // Brain-controlled (2026-12-10): the conductor's lookahead preloads own next-layer claims when
    // the brain is on. Two claimants for one slot pool was the thrash: stock top-k here and the
    // conductor's budgeted preloads evicted each other's experts. HYPER_BRAIN=0 restores this path.
    if (brain_on_) return;
    const size_t ne = (size_t) n_expert_;
    k = std::min(k, 16);
    n = std::min(n, 16);
    int32_t top[16][16];
    int m[16];
    for (int r = 0; r < n; ++r) {
        // the k best in one pass: a sort of all of them was a fifth of a millisecond a token on the laptop
        const float* g = h_ahead_ + part * 16 * ne + (size_t) r * ne;
        int32_t* t = top[r];
        float best[16];
        m[r] = 0;
        for (int e = 0; e < (int) ne; ++e) {
            const float s = g[e];
            if (m[r] == k && s <= best[k - 1]) continue;
            int at = m[r] < k ? m[r]++ : k - 1;
            for (; at > 0 && best[at - 1] < s; --at) best[at] = best[at - 1], t[at] = t[at - 1];
            best[at] = s;
            t[at] = e;
        }
    }
    if (!schedule_on_) {   // arm off: the loop this function always ran
        for (int q = 0; q < k; ++q)
            for (int r = 0; r < n; ++r) {
                if (q >= m[r]) continue;
                // no slot to spare: what was queued is still read
                if (pool_claim(j, (size_t) top[r][q]) == Claim::NoSlot) return;
            }
        return;
    }
    // HYPER_SCHEDULE=1: this call's candidates are one window.  They are predictions for layer j, so Warm: a
    // copy that misses its layer is still issued (the CPU reads it then), and only the ones the plan places
    // are claimed.  Nothing is claimed before the plan, so a transfer the plan leaves out moves no pool state.
    sched_.reset();
    const Layer& L = layers_[(size_t) j];
    const double now = sched_now_ms();
    const double deadline = hyper::net_load::deadline_of(now, j - sched_layer_, sched_layer_ms_);
    const unsigned long long bytes = (unsigned long long) (L.gu_bytes + L.u_bytes + L.d_bytes);
    for (int q = 0; q < k; ++q)
        for (int r = 0; r < n; ++r) {
            if (q >= m[r]) continue;
            const size_t e = (size_t) top[r][q], x = (size_t) j * ne + e;
            if (L.slot[e] || kept_[x] || pool_of_[x] >= 0) continue;   // resident or held: no byte to plan
            // kCapacity is 4096 and this window is at most 16 * 16, so add() cannot refuse one here.
            sched_add((int) e, hyper::net_load::TransferClass::Warm, bytes, deadline, now);
        }
    sched_.plan(now);
    for (int a = 0; a < sched_.size(); ++a) {
        if (!sched_.at(a).issued) continue;   // dropped is impossible for Warm; kept for the invariant's sake
        if (pool_claim(j, (size_t) sched_.at(a).id) == Claim::NoSlot) break;
    }
    sched_close();
}

// HYPER_QWEN4_LAYER_BANDS=1: partition each size class's slots over the layers of that class.  The counts are the
// slots the loader just sized and the expert-carrying layers it found; no 37 and no 41 is written anywhere.
void Engine::band_setup() {
    band_gate_.set_armed(core::layer_bands_armed());
    band_map_ = hyper::core::LayerBands{};
    if (!band_gate_.armed()) return;
    for (size_t c = 0; c < pool_sizes_.size(); ++c) {
        std::vector<int> ids;
        for (size_t il = 0; il < pool_size_of_.size(); ++il)
            if (layers_[il].moe && pool_size_of_[il] == c) ids.push_back((int) il);
        if (ids.empty()) continue;
        band_map_.add_class((int) pool_sizes_[c].first, (int) pool_sizes_[c].n, ids.data(), (int) ids.size());
    }
}

void Engine::band_room(int il, int& band_slots, int& band_free) const {
    band_slots = 0;
    band_free = 0;
    if (!band_gate_.armed() || !band_map_.has(il)) return;
    const hyper::core::Band b = band_map_.band(il);
    const int lo = std::max(0, b.begin);
    const int hi = std::min<int>((int) pool_who_.size(), b.end);
    for (int v = lo; v < hi; ++v) {
        ++band_slots;
        if (pool_who_[(size_t) v] < 0) ++band_free;   // no owner: the slot is free
    }
}

// The step boundary this engine's run() and step() call where policy_->begin_pass() is called.  Everything the
// step before deferred is executed here, with eviction allowed, before this step's routing starts; between two
// calls to this function no slot's owner changes.
std::vector<hyper::core::Key> Engine::band_begin_step() {
    std::vector<hyper::core::Key> out = band_gate_.begin_step();
    if (!band_gate_.armed() || !pool_) return out;
    for (const hyper::core::Key& k : out) {
        if (k.layer < 0 || k.layer >= (int) layers_.size() || k.expert < 0 || k.expert >= n_expert_) continue;
        (void) pool_claim_band(k.layer, (size_t) k.expert, true);
    }
    return out;
}

// The next slot of layer il's band: a free one always; an owned one only when allow_evict (the boundary), and
// then by the same hold/trial rule pool_victim() applies, restricted to the band.  Never another layer's band.
size_t Engine::pool_victim_band(int il, bool allow_evict) {
    if (!band_map_.has(il) || pool_who_.empty()) return SIZE_MAX;
    const hyper::core::Band b = band_map_.band(il);
    const size_t lo = (size_t) std::max(0, b.begin);
    const size_t hi = (size_t) std::min<int>((int) pool_who_.size(), b.end);
    if (hi <= lo) return SIZE_MAX;
    for (size_t v = lo; v < hi; ++v) {
        if (pool_who_[v] >= 0) continue;
        if (pool_pin_[v] || pool_state_[v].load(std::memory_order_acquire) != 0) continue;
        return v;
    }
    if (!allow_evict) return SIZE_MAX;   // inside a step: no owner moves
    PoolSize& z = pool_sizes_[pool_size_of_[(size_t) il]];
    // HYPER_QWEN4_HEAT_EVICT=1: inside this band, the coldest session heat first (a free slot reads 0), the
    // older last fire breaking ties (last_fire_, the smaller stamp), from the hand's own place; the
    // exclusions are today's - this call's tick, a pin, a read in flight, a held slot.  No eligible trial
    // slot falls through to the clock below, which keeps its prot pressure rule statement for statement.
    if (qwen4_heat_evict_arm() && !heat_use_.empty() && hi > lo) {
        const size_t band_n = hi - lo;
        const size_t start = lo + z.hand % band_n;
        size_t best_v = SIZE_MAX;
        uint32_t best_heat = (std::numeric_limits<uint32_t>::max)();
        int64_t best_fire = (std::numeric_limits<int64_t>::max)();
        for (size_t k = 0; k < band_n; ++k) {
            const size_t v = lo + (start - lo + k) % band_n;
            if (pool_tick_[v] >= pool_now_ || pool_pin_[v] || pool_state_[v].load(std::memory_order_acquire) == 1)
                continue;
            if (pool_prot_[v]) continue;
            const int64_t who = pool_who_[v];
            const uint32_t h = who >= 0 && (size_t) who < heat_use_.size() ? heat_use_[(size_t) who] : 0u;
            const int64_t f = who >= 0 && (size_t) who < last_fire_.size() ? last_fire_[(size_t) who] : 0;
            if (best_v == SIZE_MAX || h < best_heat || (h == best_heat && f < best_fire)) {
                best_v = v;
                best_heat = h;
                best_fire = f;
                if (h == 0) {
                    z.hand = v - z.first + 1;
                    return v;   // never used this session: dies now, first in hand order
                }
            }
        }
        if (best_v != SIZE_MAX) {
            z.hand = best_v - z.first + 1;
            return best_v;
        }
    }
    for (size_t k = 0; k < 3 * (hi - lo); ++k) {
        const size_t v = lo + z.hand++ % (hi - lo);
        if (pool_tick_[v] >= pool_now_ || pool_pin_[v] || pool_state_[v].load(std::memory_order_acquire) == 1)
            continue;
        if (pool_prot_[v]) {
            if (pool_ref_[v]) {
                pool_ref_[v] = 0;
            } else if (z.nprot > z.prot_max) {
                pool_prot_[v] = 0;
                --z.nprot;
            }
            continue;
        }
        return v;
    }
    return SIZE_MAX;
}

// One claim inside layer j's band.  A frozen or resident expert is a no-op, a band with a free slot takes one, and a
// full band inside a step queues the admission for the boundary instead of evicting (StepGate::decide()).
Engine::Claim Engine::pool_claim_band(int j, size_t e, bool allow_evict) {
    const size_t ne = (size_t) n_expert_;
    if (j < 0 || (size_t) j >= layers_.size() || e >= ne) return Claim::NoSlot;
    const Layer& L = layers_[(size_t) j];
    const size_t x = (size_t) j * ne + e;
    if (L.slot[e] || (!kept_.empty() && kept_[x]) || pool_of_[x] >= 0) return Claim::Skipped;
    const size_t v = pool_victim_band(j, allow_evict);
    if (v == SIZE_MAX) {
        if (!allow_evict) {
            int bs = 0, bf = 0;
            band_room(j, bs, bf);
            (void) band_gate_.decide(bs, bf, j, (int) e);   // records the deferral; changes no owner
        }
        return Claim::NoSlot;
    }
    if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
    pool_who_[v] = (int64_t) x;
    pool_of_[x] = (int32_t) v;
    pool_tick_[v] = pool_now_ + 4;
    pool_queue(L, e, (int32_t) v, false);
    return Claim::Claimed;
}

// One (layer, expert) through the same claim path pool_ahead() takes, so the conductor's Preload actions and the
// stock top-k share one loader and the swap machinery never learns of a second one.  A resident, kept or already
// claimed expert is a no-op; a size whose slots are all held is reported.  pool_ahead() stops on it; the conductor
// goes on to its next action, because a different layer is a different size class with slots of its own.
Engine::Claim Engine::pool_claim(int j, size_t e) {
    if (band_gate_.armed() && pool_) return pool_claim_band(j, e, false);
    const Layer& L = layers_[(size_t) j];
    const size_t ne = (size_t) n_expert_;
    const size_t x = (size_t) j * ne + e;
    if (L.slot[e] || kept_[x] || pool_of_[x] >= 0) return Claim::Skipped;
    const size_t v = pool_victim(j);
    if (v == SIZE_MAX) return Claim::NoSlot;
    if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
    pool_who_[v] = (int64_t) x;
    pool_of_[x] = (int32_t) v;
    pool_tick_[v] = pool_now_ + 4;
    pool_queue(L, e, (int32_t) v, false);
    return Claim::Claimed;
}

// Layer j's likeliest experts of each of n tokens, read through the file cache while this layer is computed, so
// that the CPU's read of them finds their pages warm. The top k are the ones moe_router() scored for this layer.
// Only the experts the CPU would read are taken: not the card's, not one the pages of which are locked in RAM
// (--lock-experts), and not one that is held already. The job is bounded in experts and in bytes, and one is out
// at a time: a newer job replaces the one not started.
void Engine::prefetch_ahead(int j, int n, size_t part, int k) {
    if (!pre_ready_ || pool_ || pre_warmed_.empty()) return;
    // An expert is marked read ahead only once its job has started: the thread adds that job's experts here, and
    // this thread makes them the map's.  A replaced job never marks its experts, so they may be chosen again.
    {
        std::lock_guard<std::mutex> l(pre_m_);
        for (const size_t x : pre_done_)
            if (x < pre_warmed_.size()) pre_warmed_[x] = 1;
        pre_done_.clear();
    }
    const Layer& L = layers_[(size_t) j];
    const size_t ne = (size_t) n_expert_;
    k = std::min(k, 16);
    n = std::min(n, 16);
    int32_t top[16][16];
    int m[16];
    for (int r = 0; r < n; ++r) {
        // the k best in one pass, as pool_ahead() takes them
        const float* g = h_ahead_ + part * 16 * ne + (size_t) r * ne;
        int32_t* t = top[r];
        float best[16];
        m[r] = 0;
        for (int e = 0; e < (int) ne; ++e) {
            const float s = g[e];
            if (m[r] == k && s <= best[k - 1]) continue;
            int at = m[r] < k ? m[r]++ : k - 1;
            for (; at > 0 && best[at - 1] < s; --at) best[at] = best[at - 1], t[at] = t[at - 1];
            best[at] = s;
            t[at] = e;
        }
    }
    constexpr size_t kMost = 6;                      // experts one job reads
    constexpr size_t kMostBytes = size_t(16) << 20;  // and their bytes
    std::vector<std::pair<const uint8_t*, size_t>> job;
    std::vector<size_t> warm;
    size_t bytes = 0, experts = 0;
    for (int q = 0; q < k && experts < kMost; ++q)
        for (int r = 0; r < n && experts < kMost; ++r) {
            if (q >= m[r]) continue;
            const size_t e = (size_t) top[r][q], x = (size_t) j * ne + e;
            if (L.slot[e] || pre_warmed_[x]) continue;
            if (!kept_.empty() && kept_[x]) continue;     // held: its pages are this process's already
            if (!locked_.empty() && locked_[x]) continue;  // --lock-experts: locked in RAM, so read no more
            const size_t add = L.gu_bytes + L.u_bytes + L.d_bytes;
            if (bytes + add > kMostBytes) {
                experts = kMost;   // as large as one job goes
                break;
            }
            bytes += add;
            ++experts;
            warm.push_back(x);
            job.emplace_back(L.exp_gate + e * L.gu_stride, L.gu_bytes);
            job.emplace_back(L.exp_up + e * L.u_stride, L.u_bytes);
            job.emplace_back(L.exp_down + e * L.d_bytes, L.d_bytes);
        }
    if (job.empty()) return;
    // HYPER_SCHEDULE=1: these are file-page warms, the cheapest class there is - a page that arrives late was
    // never going to stall the token, and the CPU's own read takes the file.  One window over this job: the
    // planner drops any read whose bytes cannot arrive before its layer, and the job it hands the thread holds
    // only the ones it placed.  The three spans an expert was pushed as are rebuilt in the same order.
    if (schedule_on_ && !warm.empty()) {
        sched_.reset();
        const double now = sched_now_ms();
        const double deadline = hyper::net_load::deadline_of(now, j - sched_layer_, sched_layer_ms_);
        const unsigned long long bytes = (unsigned long long) (L.gu_bytes + L.u_bytes + L.d_bytes);
        for (size_t i = 0; i < warm.size(); ++i)
            sched_add((int) i, hyper::net_load::TransferClass::Guess, bytes, deadline, now);
        sched_.plan(now);
        std::vector<std::pair<const uint8_t*, size_t>> kept_job;
        std::vector<size_t> kept_warm;
        for (size_t i = 0; i < warm.size(); ++i) {
            if (!sched_.at((int) i).issued) continue;   // dropped: the pages stay cold and that is free
            const size_t e = warm[i] % ne;
            kept_warm.push_back(warm[i]);
            kept_job.emplace_back(L.exp_gate + e * L.gu_stride, L.gu_bytes);
            kept_job.emplace_back(L.exp_up + e * L.u_stride, L.u_bytes);
            kept_job.emplace_back(L.exp_down + e * L.d_bytes, L.d_bytes);
        }
        job.swap(kept_job);
        warm.swap(kept_warm);
        sched_close();
    }
    if (job.empty()) return;
    {
        std::lock_guard<std::mutex> l(pre_m_);
        if (pre_quit_) return;
        // the job not started yet gives way to this one, and its experts are not marked: they were never read
        pre_job_.swap(job);
        pre_job_warm_.swap(warm);
        pre_have_ = true;
    }
    pre_cv_.notify_one();
}

// pre_thread_: one read of the spans prefetch_ahead() named, through read_file(), and then it waits for the next.
// The experts of a job it has started are handed back to prefetch_ahead()'s thread to mark, so the map is written
// by one thread only. The buffer and the file handles are the thread's and go when it does. Nothing is reported:
// a read that fails leaves the pages as they were, and the CPU's own read of the expert then takes the file.
void Engine::prefetch_loop() {
    constexpr size_t kBuf = size_t(4) << 20;
    std::vector<uint8_t> buf(kBuf);
    std::vector<std::pair<const uint8_t*, size_t>> job;
    std::vector<size_t> warm;
    for (;;) {
        {
            std::unique_lock<std::mutex> l(pre_m_);
            pre_cv_.wait(l, [&] { return pre_quit_ || pre_have_; });
            if (pre_quit_) return;
            job.swap(pre_job_);
            warm.swap(pre_job_warm_);
            pre_have_ = false;
            warm.clear();
        }
        for (const auto& s : job)
            for (size_t at = 0; at < s.second; at += kBuf)
                if (!read_file(buf.data(), s.first + at, std::min(kBuf, s.second - at))) break;
        {
            // Only now that the reads have run is a job's experts marked read ahead: one taken and not yet read is
            // not warm.  A replaced job never reaches here, so its experts may be chosen again.
            std::lock_guard<std::mutex> l(pre_m_);
            pre_done_.insert(pre_done_.end(), warm.begin(), warm.end());
        }
        warm.clear();
        job.clear();
    }
}

int Engine::first_moe_layer() const {
    int il = 0;
    while (il < n_layer_ && !layers_[(size_t) il].moe) ++il;
    return il;
}

// After the load: the slots take the experts the profile has used most of those outside kept_ and the card, read
// on every CPU thread, so that the first answer finds them.
void Engine::pool_fill() {
    if (band_gate_.armed()) {
        pool_fill_band();
        return;
    }
    const size_t ne = (size_t) n_expert_;
    std::vector<std::pair<int64_t, size_t>> cands;
    for (size_t il = 0; il < layers_.size(); ++il)
        if (layers_[il].moe)
            for (size_t e = 0; e < ne; ++e)
                if (!layers_[il].slot[e] && !kept_[il * ne + e])
                    cands.push_back({prior_.empty() ? 0 : prior_[il * ne + e], il * ne + e});
    std::sort(cands.rbegin(), cands.rend());
    struct Fill {
        size_t x;
        PoolRead r;
    };
    std::vector<Fill> fills;
    std::vector<size_t> next;   // by size: the next slot to fill
    for (const PoolSize& z : pool_sizes_) next.push_back(z.first);
    for (const auto& cand : cands) {
        const size_t x = cand.second, c = pool_size_of_[x / ne], k = next[c];
        PoolSize& z = pool_sizes_[c];
        if (k == z.first + z.n) continue;
        ++next[c];
        if (pool_who_[k] >= 0) pool_of_[(size_t) pool_who_[k]] = -1;
        pool_who_[k] = (int64_t) x;
        pool_of_[x] = (int32_t) k;
        pool_prot_[k] = k - z.first < z.prot_max;   // the profile's most used start held
        fills.push_back({x, {x % ne, (int32_t) k, false}});
    }
    workers_->run((int) fills.size(), [&](int t) { pool_read(layers_[fills[(size_t) t].x / ne], fills[(size_t) t].r); });
    for (const Fill& f : fills)
        if (!f.r.ok) {
            pool_of_[f.x] = -1;
            pool_who_[(size_t) f.r.s] = -1;
            pool_prot_[(size_t) f.r.s] = 0;
        }
    for (PoolSize& z : pool_sizes_)
        z.nprot = (size_t) std::count(pool_prot_.begin() + (ptrdiff_t) z.first,
                                      pool_prot_.begin() + (ptrdiff_t) (z.first + z.n), 1);
}

// pool_fill() under the arm: the same experts, placed inside their own layer's band, in the saved profile's
// routing-frequency order (prior_) or, with no profile, by the heat map.  A layer whose band is full keeps what it
// has and the candidate is skipped, never moved into another layer's band.
void Engine::pool_fill_band() {
    if (pool_who_.empty() || pool_sizes_.empty()) return;
    const size_t ne = (size_t) n_expert_;
    std::vector<hyper::core::Key> cands;
    std::vector<float> heat;
    std::vector<hyper::core::Key> profile;
    cands.reserve((std::size_t) layers_.size() * (std::size_t) ne);
    heat.reserve(cands.capacity());
    for (size_t il = 0; il < layers_.size(); ++il) {
        if (!layers_[il].moe) continue;
        for (size_t e = 0; e < ne; ++e) {
            const size_t x = il * ne + e;
            if (layers_[il].slot[e] || (!kept_.empty() && kept_[x])) continue;
            const int64_t used = prior_.size() > x ? prior_[x] : 0;
            const float hot = heat_prior_.size() > x ? heat_prior_[x] : 0.f;
            cands.push_back(hyper::core::Key{(int) il, (int) e});
            heat.push_back(prior_.empty() ? hot : (float) used);
            if (used > 0) profile.push_back(hyper::core::Key{(int) il, (int) e});
        }
    }
    if (cands.empty()) return;
    // The profile's keys in routing-frequency order; without one this stays empty and band_fill_order() falls back
    // to the heat map.  A tie keeps (layer, expert) ascending, so the same profile fills the same way every run.
    std::stable_sort(profile.begin(), profile.end(), [&](const hyper::core::Key& a, const hyper::core::Key& b) {
        const int64_t pa = prior_[(size_t) a.layer * ne + (size_t) a.expert];
        const int64_t pb = prior_[(size_t) b.layer * ne + (size_t) b.expert];
        if (pa != pb) return pa > pb;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });

    std::vector<hyper::core::Key> order(cands.size());
    const int n = hyper::core::band_fill_order(profile.empty() ? nullptr : profile.data(), (int) profile.size(),
                                              cands.data(), (int) cands.size(), heat.data(), order.data(),
                                              (int) order.size());
    std::vector<unsigned char> taken(pool_who_.size(), 0);
    for (size_t v = 0; v < pool_who_.size(); ++v)
        if (pool_who_[v] >= 0) taken[v] = 1;
    std::vector<hyper::core::Slotted> placed(order.size());
    const int np = hyper::core::place_bands(band_map_, order.data(), n, taken.data(), (int) pool_who_.size(),
                                            placed.data(), (int) placed.size());
    struct Fill {
        size_t x;
        PoolRead r;
    };
    std::vector<Fill> fills;
    fills.reserve((std::size_t) np);
    for (int i = 0; i < np; ++i) {
        const int il = placed[(std::size_t) i].layer, e = placed[(std::size_t) i].expert;
        const int32_t v = placed[(std::size_t) i].slot;
        const size_t x = (size_t) il * ne + (size_t) e;
        PoolSize& z = pool_sizes_[pool_size_of_[(size_t) il]];
        pool_who_[(size_t) v] = (int64_t) x;
        pool_of_[x] = v;
        pool_prot_[(size_t) v] = (size_t) (v - (int32_t) z.first) < z.prot_max;   // the hottest start held
        pool_tick_[(size_t) v] = 0;
        fills.push_back({x, {(size_t) e, v, false}});
    }
    workers_->run((int) fills.size(), [&](int t) { pool_read(layers_[fills[(size_t) t].x / ne], fills[(size_t) t].r); });
    for (const Fill& f : fills)
        if (!f.r.ok) {
            pool_of_[f.x] = -1;
            pool_who_[(size_t) f.r.s] = -1;
            pool_prot_[(size_t) f.r.s] = 0;
        }
    for (PoolSize& z : pool_sizes_)
        z.nprot = (size_t) std::count(pool_prot_.begin() + (ptrdiff_t) z.first,
                                      pool_prot_.begin() + (ptrdiff_t) (z.first + z.n), 1);
}

// After a prompt of 4,096 tokens or more, at the answer's first call: the held part of each size of slot (prot_max)
// takes the experts the prompt used most, read on every CPU thread; the slots of experts it used less give way.
// The answer to a new document routes to its experts, not to the last answer's: after a 32K prompt the slots
// missed 4.5 experts a token, and waiting for them was the CPU's whole extra time.
void Engine::pool_reseed() {
    // Its placement hands slots to a layer without consulting the bands; under the arm the band fill and the
    // step boundary's drain place instead, so no reseed may move an expert outside its own band.
    if (band_gate_.armed()) return;
    prompt_rows_ = 0;
    const size_t ne = (size_t) n_expert_;
    std::vector<std::pair<float, size_t>> cands;
    for (size_t il = 0; il < layers_.size(); ++il)
        if (layers_[il].moe)
            for (size_t e = 0; e < ne; ++e)
                if (!layers_[il].slot[e] && !kept_[il * ne + e] && prompt_use_[il * ne + e] > 0.f)
                    cands.push_back({prompt_use_[il * ne + e], il * ne + e});
    std::fill(prompt_use_.begin(), prompt_use_.end(), 0.f);
    size_t held = 0;
    for (const PoolSize& z : pool_sizes_) held += z.prot_max;
    const size_t want = std::min(cands.size(), held);
    std::partial_sort(cands.begin(), cands.begin() + (ptrdiff_t) want, cands.end(), std::greater<>());
    std::vector<uint8_t> wanted(layers_.size() * ne, 0);
    for (size_t k = 0; k < want; ++k) wanted[cands[k].second] = 1;
    // by size: the slots that may take them, the last one first, and how many more may be held
    std::vector<std::vector<size_t>> free(pool_sizes_.size());
    std::vector<size_t> room;
    for (size_t c = 0; c < pool_sizes_.size(); ++c) {
        const PoolSize& z = pool_sizes_[c];
        room.push_back(z.prot_max);
        for (size_t v = z.first + z.n; v-- > z.first;)
            if (!pool_pin_[v] && pool_state_[v].load(std::memory_order_acquire) != 1 &&
                (pool_who_[v] < 0 || !wanted[(size_t) pool_who_[v]]))
                free[c].push_back(v);
    }
    struct Fill {
        size_t x;
        PoolRead r;
    };
    std::vector<Fill> fills;
    for (size_t k = 0; k < want; ++k) {
        const size_t x = cands[k].second, c = pool_size_of_[x / ne];
        if (room[c] == 0) continue;
        --room[c];
        if (pool_of_[x] >= 0) {
            pool_prot_[(size_t) pool_of_[x]] = 1;
            continue;
        }
        if (free[c].empty()) continue;
        const size_t v = free[c].back();
        free[c].pop_back();
        if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
        pool_who_[v] = (int64_t) x;
        pool_of_[x] = (int32_t) v;
        pool_prot_[v] = 1;
        pool_tick_[v] = pool_ref_[v] = 0;
        fills.push_back({x, {x % ne, (int32_t) v, false}});
    }
    workers_->run((int) fills.size(), [&](int t) { pool_read(layers_[fills[(size_t) t].x / ne], fills[(size_t) t].r); });
    for (const Fill& f : fills)
        if (!f.r.ok) {
            pool_of_[f.x] = -1;
            pool_who_[(size_t) f.r.s] = -1;
            pool_prot_[(size_t) f.r.s] = 0;
        }
    for (PoolSize& z : pool_sizes_)
        z.nprot = (size_t) std::count(pool_prot_.begin() + (ptrdiff_t) z.first,
                                      pool_prot_.begin() + (ptrdiff_t) (z.first + z.n), 1);
}

uint8_t* Engine::pool_at(size_t v) const {
    size_t c = 0;
    while (v >= pool_sizes_[c].first + pool_sizes_[c].n) ++c;
    return pool_.get() + pool_sizes_[c].at + (v - pool_sizes_[c].first) * pool_sizes_[c].bytes;
}

// The slot of layer il's size that p is in, or SIZE_MAX: p is in the mapping.
size_t Engine::pool_slot_of(int il, const uint8_t* p) const {
    const PoolSize& z = pool_sizes_[pool_size_of_[(size_t) il]];
    const uintptr_t a = (uintptr_t) pool_.get() + z.at, q = (uintptr_t) p;
    if (q < a || q >= a + z.n * z.bytes) return SIZE_MAX;
    return z.first + (size_t) (q - a) / z.bytes;
}

// The slot of layer il's size that the next expert takes: the hand of that size's clock goes past those this call or
// the next one holds, that are being read or that an upload copies, and past the held ones (pool_prot_), clearing
// the mark of those used since it last came by and putting the others back on trial while too many are held.  It
// takes the first trial slot.  A search of every slot for the least lately used one was a few million comparisons a
// step on the thread that computes the CPU's experts.  SIZE_MAX: none after three rounds.
size_t Engine::pool_victim(int il) {
    PoolSize& z = pool_sizes_[pool_size_of_[(size_t) il]];
    // HYPER_QWEN4_HEAT_EVICT=1: the coldest session heat in this size first (a free slot reads 0), the older
    // last fire breaking ties (last_fire_, the smaller stamp), from the hand's own place; today's exclusions
    // bind - this call's tick, a pin, a read in flight, a held slot.  A never-used slot returns at once in hand
    // order.  No eligible trial slot falls through to the clock below, prot pressure rule unchanged.
    if (qwen4_heat_evict_arm() && !heat_use_.empty() && z.n > 0) {
        const size_t start = z.hand % z.n;
        size_t best_v = SIZE_MAX;
        uint32_t best_heat = (std::numeric_limits<uint32_t>::max)();
        int64_t best_fire = (std::numeric_limits<int64_t>::max)();
        for (size_t k = 0; k < z.n; ++k) {
            const size_t v = z.first + (start + k) % z.n;
            if (pool_tick_[v] >= pool_now_ || pool_pin_[v] || pool_state_[v].load(std::memory_order_acquire) == 1)
                continue;
            if (pool_prot_[v]) continue;
            const int64_t who = pool_who_[v];
            const uint32_t h = who >= 0 && (size_t) who < heat_use_.size() ? heat_use_[(size_t) who] : 0u;
            const int64_t f = who >= 0 && (size_t) who < last_fire_.size() ? last_fire_[(size_t) who] : 0;
            if (best_v == SIZE_MAX || h < best_heat || (h == best_heat && f < best_fire)) {
                best_v = v;
                best_heat = h;
                best_fire = f;
                if (h == 0) {
                    z.hand = v - z.first + 1;
                    return v;   // never used this session: dies now, first in hand order
                }
            }
        }
        if (best_v != SIZE_MAX) {
            z.hand = best_v - z.first + 1;
            return best_v;
        }
    }
    for (size_t k = 0; k < 3 * z.n; ++k) {
        const size_t v = z.first + z.hand++ % z.n;
        if (pool_tick_[v] >= pool_now_ || pool_pin_[v] || pool_state_[v].load(std::memory_order_acquire) == 1)
            continue;
        if (pool_prot_[v]) {
            if (pool_ref_[v]) {
                pool_ref_[v] = 0;
            } else if (z.nprot > z.prot_max) {
                pool_prot_[v] = 0;
                --z.nprot;
            }
            continue;
        }
        return v;
    }
    return SIZE_MAX;
}

void Engine::pool_run(const PoolJob& job) {
    if (job.s < 0) {   // the pages of an expert that changed places in kept_ (follow_loop()): read in, or let go
        if (job.s == kTouch) touch_pages(job.src, job.n);
        else drop_pages(job.src, job.n);
        return;
    }
    const size_t v = (size_t) job.s;
    if (!read_file(job.dst, job.src, job.n)) pool_failed_[v].store(1, std::memory_order_relaxed);
    if (pool_pending_[v].fetch_sub(1, std::memory_order_acq_rel) == 1)   // its last piece
        pool_state_[v].store(pool_failed_[v].load(std::memory_order_relaxed) ? 2 : 0, std::memory_order_release);
}

// A read thread without a job spins 2 ms before it sleeps: an answer queues reads every layer, a fraction of a
// millisecond apart.
void Engine::pool_loop() {
    for (;;) {
        const Clock::time_point t0 = Clock::now();
        while (pool_n_.load(std::memory_order_acquire) == 0 && Clock::now() - t0 < std::chrono::milliseconds(2))
            hyper::platform::cpu_relax();
        PoolJob job;
        {
            std::unique_lock<std::mutex> l(pool_m_);
            pool_cv_.wait(l, [&] { return pool_quit_ || !pool_jobs_.empty() || !pool_pages_.empty(); });
            if (pool_quit_) return;
            std::deque<PoolJob>& q = pool_jobs_.empty() ? pool_pages_ : pool_jobs_;
            job = q.front();
            q.pop_front();
            pool_n_.fetch_sub(1, std::memory_order_relaxed);
        }
        pool_run(job);
    }
}

// A thread that waits for a read takes the first piece queued (those of the reads a call waits for are first);
// false when none is.  Spinning, the CPU's threads left a call's few late experts to the read threads alone.
bool Engine::pool_help() {
    PoolJob job;
    {
        std::lock_guard<std::mutex> l(pool_m_);
        if (pool_jobs_.empty()) return false;
        job = pool_jobs_.front();
        pool_jobs_.pop_front();
        pool_n_.fetch_sub(1, std::memory_order_relaxed);
    }
    pool_run(job);
    return true;
}

// Expert e of L into slot s by the read threads, in pieces of 256 KiB: ahead of what is queued with `first`, for a
// call that is about to compute it.  The threads that wait for it share its pieces; in pieces of 64 KiB a piece took
// 89 to 109 us on the laptop while the others read (one of 256 KiB 143 to 154), and the call waited longer.
void Engine::pool_queue(const Layer& L, size_t e, int32_t s, bool first) {
    constexpr int kMost = 64;
    uint8_t* p = pool_at((size_t) s);
    const std::pair<uint8_t*, const uint8_t*> part[3] = {{p, L.exp_gate + e * L.gu_stride},
                                                         {p + L.gu_bytes, L.exp_up + e * L.u_stride},
                                                         {p + L.gu2(), L.exp_down + e * L.d_bytes}};
    const size_t bytes[3] = {L.gu_bytes, L.u_bytes, L.d_bytes};
    // pieces of the larger experts grow so that each matrix takes at most a third of jobs
    const size_t most = (std::max({bytes[0], bytes[1], bytes[2]}) + kMost / 3 - 1) / (kMost / 3);
    const size_t piece = std::max(size_t(256) << 10, (most + 4095) / 4096 * 4096);
    PoolJob jobs[kMost];
    int n = 0;
    for (int k = 0; k < 3; ++k)
        for (size_t at = 0; at < bytes[k]; at += piece)
            jobs[n++] = {part[k].first + at, part[k].second + at, std::min(piece, bytes[k] - at), s};
    pool_failed_[(size_t) s].store(0, std::memory_order_relaxed);
    pool_pending_[(size_t) s].store(n, std::memory_order_relaxed);
    pool_state_[(size_t) s].store(1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> l(pool_m_);
        if (first) pool_jobs_.insert(pool_jobs_.begin(), jobs, jobs + n);
        else pool_jobs_.insert(pool_jobs_.end(), jobs, jobs + n);
        pool_n_.fetch_add(n, std::memory_order_release);
    }
    pool_cv_.notify_all();
}

// One token's router scores with Options::cache_bias added to the ones of the experts in VRAM.
const float* Engine::biased(const Layer& L, const float* scores) {
    for (int e = 0; e < n_expert_; ++e) bias_rl_[(size_t) e] = scores[e] + (L.slot[(size_t) e] ? opt_.cache_bias : 0.f);
    return bias_rl_.data();
}

// The call's experts from pool_'s slots.  One not there takes the slot pool_victim() gives and goes on
// pool_reads_, which moe() hands the read threads ahead of everything else.
void Engine::pool_take(const Layer& L, int il, CpuExpert* host, int n) {
    const size_t ne = (size_t) n_expert_;
    ++pool_now_;
    pool_reads_.clear();
    for (int i = 0; i < n; ++i) {
        const size_t e = (size_t) (host[i].gate - L.exp_gate) / L.gu_stride;
        if (kept_[(size_t) il * ne + e]) continue;   // through the mapping
        int32_t& s = pool_of_[(size_t) il * ne + e];
        if (s >= 0 && !pool_prot_[(size_t) s]) {   // used after it was read: held
            pool_prot_[(size_t) s] = 1;
            ++pool_sizes_[pool_size_of_[(size_t) il]].nprot;
        }
        if (s < 0) {
            // Under the arm, one step may only fill free slots of this layer's band; a full band queues the miss
            // for the step boundary and this call reads the expert through the mapping.
            const size_t v = band_gate_.armed() ? pool_victim_band(il, false) : pool_victim(il);
            if (v == SIZE_MAX) {
                if (band_gate_.armed()) {
                    int bs = 0, bf = 0;
                    band_room(il, bs, bf);
                    (void) band_gate_.decide(bs, bf, il, (int) e);
                }
                continue;   // every slot held by this call or the next: the mapping, then
            }
            if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
            pool_who_[v] = (int64_t) ((size_t) il * ne + e);
            s = (int32_t) v;
            pool_reads_.push_back({e, s, false});
        }
        pool_tick_[(size_t) s] = pool_now_;
        pool_ref_[(size_t) s] = 1;
        uint8_t* p = pool_at((size_t) s);
        host[i].gate = p;
        host[i].up = p + L.gu_bytes;
        host[i].down = p + L.gu2();
    }
}

// Expert e of layer il's bytes in its pool_ slot, or nullptr: none, or still being read.
const uint8_t* Engine::pool_has(int il, int e) const {
    const int32_t v = pool_ ? pool_of_[(size_t) il * n_expert_ + (size_t) e] : -1;
    if (v < 0 || pool_state_[(size_t) v].load(std::memory_order_acquire) != 0) return nullptr;
    return pool_at((size_t) v);
}

void Engine::pool_read(const Layer& L, PoolRead& r) {
    uint8_t* p = pool_at((size_t) r.s);
    r.ok = read_file(p, L.exp_gate + r.e * L.gu_stride, L.gu_bytes) &&
           read_file(p + L.gu_bytes, L.exp_up + r.e * L.u_stride, L.u_bytes) &&
           read_file(p + L.gu2(), L.exp_down + r.e * L.d_bytes, L.d_bytes);
}

}  // namespace hyper
