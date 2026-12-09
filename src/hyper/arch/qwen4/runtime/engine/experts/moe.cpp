// src/hyper/arch/qwen4/runtime/engine/experts/moe.cpp - the MoE launch path of the Qwen4 engine, split out of experts.cpp.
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
#include "runtime/engine/experts/card_route.hpp"
#include "runtime/engine/experts/cpu_post.hpp"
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

// HYPER_QWEN4_CPU_POST is read once here, when the engine's code loads, so no token loop ever
// calls getenv.  Off (the default) leaves the deferred post in its old place, byte for byte.
[[maybe_unused]] const bool kCpuPostRead = cpu_post::enabled();

// HYPER_QWEN4_CPU_PIPE is read once too.  On, a posted job writes one of two pinned host sums, alternating the
// job; moe_add() then copies the layer before's slot while the next layer's workers fill the other one.  Off,
// every job writes h_cpu_ as it always did, and the sums are the same bytes.
[[maybe_unused]] const bool kCpuPipeRead = cpu_pipe::enabled();

// The second host sum a piped job may write.  Slot 0 is the engine's h_cpu_ row, slot 1 this buffer.  It is the
// thread's, because an engine's layers run on one thread and a split card has a thread of its own; it lives as
// long as the process, and hmalloc() registers it with the engine that made it.
struct CpuPipeSums {
    float* second = nullptr;   ///< slot 1's buffer; slot 0 is h_cpu_ itself
    size_t rows = 0;           ///< the rows it holds
    int slot = 0;              ///< the slot the last posted job wrote
    cudaEvent_t ev[2] = {nullptr, nullptr};   ///< what each slot's last copy has done: a slot is not written twice
};
static thread_local CpuPipeSums g_pipe_sums;


// One expert on its way into the cache.  The engine's thread asks, the follower copies and sends, and the engine's
// thread gives it the slot once the upload has arrived.
struct Engine::Swap {
    enum { kFree, kAsked, kSent };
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

namespace {

// HYPER_QWEN4_CARD_ROUTE=1: a decode layer whose every routed expert is already in VRAM keeps its routing on the
// card (moe_card()), so the copy of its scores to the host and the fence that waits for them are not taken.  A layer
// one expert short keeps today's host route and today's fence, unchanged.  Off, card_moe()'s gate is all_cached()
// alone, exactly as it was.
bool card_route_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_CARD_ROUTE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// Whether the card has an id kernel for each of a layer's three expert formats: moe_card() routes with picks, so a
// format without one cannot be routed there at all.  Asked once a layer at the pass's gate, so an unsupported layer
// is not retried (and not counted) every call.
bool card_types_ok(const Layer& L) {
    return kernels::native_mmvq_ids_supported((int) L.gu_type) && kernels::native_mmvq_ids_supported((int) L.u_type) &&
           kernels::native_mmvq_ids_supported((int) L.d_type);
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
    return mmq_ && L.mmq && (n >= kStageRows || mmq_small_rows(n));
}

int Engine::card_rows() const { return block_guess_ ? std::max(kSumRows, opt_.window * n_used_) : kSumRows; }

// The router's scores, and the copies of them and of the experts' input to the host.
void Engine::moe_router(const Layer& L, int n) {
    // HYPER_SCHEDULE=1: the layer a preload is issued for, so pool_ahead()/prefetch_ahead() can turn "layer j,
    // d layers from here" into a deadline.  Arm off: not written, because nothing reads it.
    if (schedule_on_) sched_layer_ = (int) (&L - layers_.data());
    router_scores(L, n);
    // HYPER_QWEN4_DOORBELL=1: the router's scores and the experts' input go to mapped pinned memory and moe()'s
    // fence polls one word instead of synchronising ev_.  Only a decode-sized, eager, non-read-ahead call publishes:
    // a prompt batch does not fit the mapped block, a recorded launch would bake one step's `want`, and the
    // read-ahead copy below is ordered by ev_ alone, so its layer keeps the event.  Everything else is copy2, as
    // today.  Structure from Basalt decode/layer.cpp "THE DOORBELL"; the give-up arm is this engine's.
    bool published = false;
    if (doorbell::should_publish(doorbell_, doorbell_block_, n, block_pass_, recording_, prefetch_k_)) {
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
    if (!published) copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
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
    const auto fence = [&]() {
        if (fenced) return;
        fenced = true;
        // HYPER_QWEN4_DOORBELL=1: the router published its scores and the experts' input into the mapped block, so
        // there is no copy on ev_ to wait for and no cudaEventSynchronize.  The host polls the device's ready word,
        // bounded; a give-up (or a block that was never eligible) falls back to the event and a plain D2H copy, the
        // exact bytes copy2 would have left.  Either way the consumed word is raised so the device may reuse the
        // block.  See runtime/doorbell.hpp.
        bool served = false;
        if (doorbell_pending_ != 0) {
            const uint32_t want = doorbell_pending_;
            bool got = false;
            if (doorbell::engaged(doorbell_, doorbell_block_, n))
                got = doorbell::wait_ready(doorbell_block_.h_ready, want, doorbell::kSpinBound,
                                           [] { hyper::platform::cpu_relax(); });
            if (got && *doorbell_block_.h_giveup == 0) {
                std::memcpy(h_rl_, doorbell_block_.h_rl, (size_t) n * n_expert_ * sizeof(float));
                std::memcpy(h_x_, doorbell_block_.h_x, (size_t) n * n_embd_ * sizeof(float));
            } else {
                ++doorbell_.giveups;   // the bounded wait missed, or the device gave up: take the event arm
                ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
                ck(cudaMemcpy(h_rl_, rl_, (size_t) n * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost), "router");
                ck(cudaMemcpy(h_x_, xn_, (size_t) n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost), "router");
            }
            *doorbell_block_.h_giveup = 0;
            *doorbell_block_.h_sense = want;   // consumed: the device may ring the block again
            doorbell_.consumed = want;
            doorbell_pending_ = 0;
            served = true;
        }
        if (!served) {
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
    // HYPER_BRAIN=1: with the arm on, the conductor decides the pool's preload/evict set at every routed layer and
    // replaces the stock top-k.  It is cheap per layer because its own cadence (set_layer_cadence, set at load)
    // records this layer's hits only; the clock, the heat decay and adapt() run once per token group.  Off, the
    // stock pool_ahead()/prefetch_ahead() block below is the old block unchanged - one bool test is the whole cost.
    // HYPER_EXPERT_OVERLAP=0 is the control: the block is skipped, so no layer's bytes move until the layer that
    // needs them asks, and the host read and the card compute stay serial as they were.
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
        for (int t = 0; t < m; ++t) {
            int ids[kMaxUsed];
            float w[kMaxUsed];
            const float* scores = h_rl_ + (size_t) (at + t) * n_expert_;
            route(il, opt_.cache_bias > 0.f ? biased(L, scores) : scores, tok_ ? tok_[at + t] : -1, ids, w,
                  route_tmp_.data());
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
                host_rel[n_host] = w_all > 0.f ? w[k] / w_all : 1.f;
                const size_t e = (size_t) ids[k];
                // a block's guesses are not the answer's tokens: the cache is not filled by them
                if (!block_pass_) {
                    ++use_[(size_t) il * n_expert_ + e];
                    if (n_swap_ > 0) recent_[(size_t) il * n_expert_ + e] += 1.f;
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
                if (prefetch_on_ && !block_pass_ && !L.slot[e]) {
                    if (Swap* ps = in_flight_swap(il, (int) e)) wait_and_claim(*ps);
                }
                if (const uint8_t* s = L.slot[e]) {
                    if (!block_pass_ && cache_gen_ >= 2 && policy_) policy_->note_hit();
                    cached[n_cached++] = {s, we, at + t, (int) e};
                    continue;
                }
                if (!block_pass_ && cache_gen_ >= 2 && policy_) policy_->note_miss();
                host_e[n_host] = (int32_t) e;
                host_k[n_host] = k;
                host[n_host++] = {L.exp_gate + e * L.gu_stride, L.exp_up + e * L.u_stride, L.exp_down + e * L.d_bytes,
                                  we, t, L.h_s_gate.empty() ? 1.f : L.h_s_gate[e], L.h_s_up.empty() ? 1.f : L.h_s_up[e]};
            }
        }
        // Hyper's HYPER_ROUTE_TAIL_SKIP: an expert outside VRAM that every token here ranks at tail_skip or later
        // adds little to any of them, so it is not computed.  The others keep the weights the router gave them.
        // Options::skip_weight in place of the places: one whose weight is under that share of its token's experts'
        // weight, for every token here.  It keeps an expert the router weighs high at any place, and leaves out one it
        // weighs low at any place, so for the same change of the answers it leaves out more (docs/BACKENDS.md).
        const bool split_sel = split_moe_ && !block_pass_ && !pool_ && split_stage_ != nullptr;
        if (opt_.skip_weight > 0.f) {
            int kept = 0;
            int keep_i[kCpuRows * kMaxUsed];
            for (int i = 0; i < n_host; ++i) {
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
        stats_.gpu_experts += n_cached + n_split;
        stats_.cpu_experts += n_host;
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
            float* out = h_cpu_ + (size_t) at * e_row;
            if (kCpuPipeRead) {
                if (g_pipe_sums.rows < (size_t) n) {
                    if (g_pipe_sums.second) hfree(g_pipe_sums.second);
                    g_pipe_sums.second = (float*) hmalloc((size_t) n * e_row * sizeof(float), "pinned memory");
                    g_pipe_sums.rows = (size_t) n;
                }
                const int slot = cpu_pipe::next_slot(g_pipe_sums.slot);
                // The device may still be behind the copy this slot's last job fed: writing its rows now would hand
                // the DMA engine bytes from another layer.  The event is the copy's, so the wait is the copy's own
                // short read of 73 KiB, and usually already satisfied.
                if (!g_pipe_sums.ev[slot]) {
                    ck(cudaEventCreateWithFlags(&g_pipe_sums.ev[slot], cudaEventDisableTiming), "cpu experts sum");
                } else {
                    const cudaError_t copied = cudaEventQuery((cudaEvent_t) g_pipe_sums.ev[slot]);
                    if (copied == cudaErrorNotReady) {
                        (void) cudaGetLastError();   // cudaErrorNotReady from a query is not an error
                        ck(cudaEventSynchronize((cudaEvent_t) g_pipe_sums.ev[slot]), "cpu experts sum");
                    } else {
                        ck(copied, "cpu experts sum");
                    }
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
        std::function<void(const uint8_t*)> wait;
        if (early_post && n_host > 0) do_post(prepare(), Clock::now());
        // The launches cost this thread more than they cost the card, so each one less counts.  The cached experts
        // go kSlots at a time, a launch a stage for all of them: gate and up, the activation, its quantization,
        // down.  Then one launch adds up to kSumRows of them into their tokens' rows, in the order they came.  A
        // format without a kernel for several matrices gets the four launches an expert.
        // Nothing else goes to the stream until the CPU experts are done, so one of their threads hands these to
        // the card meanwhile: on this thread they held the CPU experts up.
        const std::function<void()> launch = [&] {
            const Clock::time_point l0 = Clock::now();
            const int launch_n = 1;
            if (split_) cudaSetDevice(device_);   // one of the experts' threads, which every card's engine shares
            if (first && at == 0) (*first)();
            const size_t ff = (size_t) n_ff_exp_, q8_row = kernels::native_q8_1_bytes(n_ff_exp_);
            // the scratch holds rows_ experts' values, and a launch's down rows stay inside one add_scaled's kSumRows
            const int most = kernels::native_mmvq_slots_wide() ? kSlots : 8;
            const int per = rows_ >= most ? most : rows_ >= 8 ? 8 : 1;
            ScaledRows sum{};
            for (int i0 = 0; i0 < n_cached; i0 += per) {
                const int m = std::min(per, n_cached - i0);
                kernels::MmvqSlots gate_up{}, up{}, down{};
                for (int j = 0; j < m; ++j) {
                    const Cached& c = cached[i0 + j];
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
                // a mixed layer's gate and up are each a matrix of n_ff rows of its own type, up's into the second half
                const int gu_rows = L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_;
                const bool one = m > 1 && kernels::native_mmvq_slots((int) L.gu_type, gate_up, m, n_embd_, gu_rows, st_);
                for (int j = 0; j < m && !one; ++j)
                    kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], n_embd_, gu_rows, 1,
                                         st_);
                if (L.mixed()) {
                    const bool one_u = m > 1 && kernels::native_mmvq_slots((int) L.u_type, up, m, n_embd_, n_ff_exp_, st_);
                    for (int j = 0; j < m && !one_u; ++j)
                        kernels::native_mmvq((int) L.u_type, up.w[j], up.x[j], up.y[j], n_embd_, n_ff_exp_, 1, st_);
                }
                ExpertScales es = expert_scales(L);
                for (int j = 0; j < m && (es.gate || es.up); ++j) es.e[j] = cached[i0 + j].e;
                experts_act(g_, h_, n_ff_exp_, m, limit, &es);
                kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_, m, st_);
                if (!(m > 1 && kernels::native_mmvq_slots((int) L.d_type, down, m, n_ff_exp_, n_embd_, st_)))
                    for (int j = 0; j < m; ++j)
                        kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_exp_, n_embd_, 1,
                                             st_);
                for (int j = 0; j < m; ++j) {
                    const Cached& c = cached[i0 + j];
                    const int k = (i0 + j) % kSumRows;
                    sum.x[k] = down.y[j];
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

        // The next layer's router wait is what makes h_cpu_ free to write again.
        float* cpu = h_cpu_ + (size_t) at * e_row;
        if (n_host == 0) {
            launch();
            std::fill(cpu, cpu + (size_t) m * e_row, 0.f);
            continue;
        }
        any_host = true;
        // HYPER_SPLIT_MOE: the lane's experts from the mapped file into its pinned buffer, then to VRAM, then the
        // card's MMVQ kernels into the same fo_ the cached experts' add_scaled() and moe_add()'s axpy() write.
        // Everything is on st_, so it is in order with the cached experts' launches and with moe_add(), which call()
        // runs after moe() returns.  The lane has its own scratch, so it never reads a row the cached lane is
        // writing on its worker thread.
        if (n_split > 0) {
            const size_t step = L.gu_step, down_at = pad((size_t) kSplitRows * step);
            const size_t ff = (size_t) n_ff_exp_, q8_row = kernels::native_q8_1_bytes(n_ff_exp_);
            // The wait here is for reuse of h_split_, not for a result: the previous group's copies only have to
            // finish before this thread writes the buffer again, and by then they usually have.  The event is
            // asked first and the thread blocks only when a copy is really still reading it; pool_ is null here,
            // so the bytes come from the mapping, as stage()'s get() takes them.
            const cudaError_t split_ready = cudaEventQuery((cudaEvent_t) ev_split_);
            if (split_ready == cudaErrorNotReady) {
                (void) cudaGetLastError();   // cudaErrorNotReady from a query is not an error
                ck(cudaEventSynchronize((cudaEvent_t) ev_split_), "split experts");
            } else {
                ck(split_ready, "split experts");
            }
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
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_split_, 0), "split experts");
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
            experts_act(g_split_, act, n_ff_exp_, n_split, limit, &es);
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
        if (pipe && n_cached > 0) launch();
        const std::function<void()>* meanwhile =
            pipe ? nullptr : (n_cached > 0 || (first && at == 0) ? &launch : nullptr);
        if (!early_post) {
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
    // HYPER_QWEN4_CARD_ROUTE: not every layer is resident, so the card may route only the layers that are wholly
    // resident; each of those has its slot row refreshed here, because d_slots_ was otherwise written whole, once
    // every layer was.  A layer one expert short is demoted and keeps the host route and its fence this call.  With
    // no layer wholly resident the call falls back to the old path before a single launch is made.
    if (!all_cached()) {
        int resident = 0;
        for (int il = lo_; il < hi_; ++il) {
            Layer& L = layers_[(size_t) il];
            if (!L.moe) continue;
            const bool ok = qwen4::card_route_layer(arm, n_expert_, L.slot.data(), n, n_used_, card_rows(), true) &&
                            card_types_ok(L);
            if (!ok) {
                if (L.card == 1) L.card = -1;
                continue;
            }
            // the card's row of the table must hold this layer's slots before any launch reads it
            if (h_slots_.empty()) h_slots_.assign((size_t) n_layer_ * n_expert_, nullptr);
            void** row = h_slots_.data() + (size_t) il * n_expert_;
            if (!std::equal(L.slot.begin(), L.slot.end(), row)) {
                std::copy(L.slot.begin(), L.slot.end(), row);
                ck(cudaMemcpy(d_slots_ + (size_t) il * n_expert_, row, (size_t) n_expert_ * sizeof(void*),
                              cudaMemcpyHostToDevice),
                   "expert slots");
            }
            if (L.card < 0) L.card = 1;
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
        h_slots_.assign((size_t) n_layer_ * n_expert_, nullptr);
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

// moe()'s launches for a few tokens whose experts are all in VRAM, with the card's picks for the host's: routed on
// the card, an expert's slot read from d_slots_ by its pick.  False, with nothing launched: this layer is routed
// on the host, or its formats have no kernel for picks on the card.
bool Engine::moe_card(Layer& L, int il, int n) {
    if (L.card == 0) return false;
    // HYPER_QWEN4_CARD_ROUTE: a layer with an expert outside VRAM still needs its ids on the host to choose that
    // expert, so it keeps moe() and its fence.  Off, the caller has already proven every expert resident
    // (card_moe()'s all_cached()).
    if (!all_cached() && !qwen4::card_route_layer(card_route_arm(), n_expert_, L.slot.data(), n, n_used_,
                                                  card_rows(), d_slots_ != nullptr))
        return false;
    if (!card_types_ok(L) || !route_card(il, n, d_ids_, d_wts_)) {
        L.card = 0;
        return false;
    }
    L.card = 1;
    const int rr = n * n_used_;
    const void* const* table = d_slots_ + (size_t) il * n_expert_;
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_), ff = (size_t) n_ff_exp_;
    // a mixed layer's gate and up are each a matrix of n_ff rows of its own type, up's into the second half
    const kernels::MmvqIds gate_up{table, d_ids_, 0, xq_, xq_row, n_used_, g_, 2 * ff};
    kernels::native_mmvq_ids((int) L.gu_type, gate_up, rr, n_embd_, L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_, st_);
    if (L.mixed()) {
        const kernels::MmvqIds up{table, d_ids_, L.gu_bytes, xq_, xq_row, n_used_, g_ + ff, 2 * ff};
        kernels::native_mmvq_ids((int) L.u_type, up, rr, n_embd_, n_ff_exp_, st_);
    }
    const ExpertScales es = expert_scales(L, d_ids_);
    experts_act(g_, h_, n_ff_exp_, rr, clamp_exp_[(size_t) il], &es);
    if (!L.h_s_down.empty()) expert_weights(d_wts_, fp(L.s_down), d_ids_, rr, st_);
    kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_ * rr, 1, st_);   // the rows back to back, as one vector
    const kernels::MmvqIds down{table, d_ids_, L.gu2(), q8_, kernels::native_q8_1_bytes(n_ff_exp_), 1, d_,
                                (size_t) n_embd_};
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
    return true;
}

}  // namespace hyper
