// src/hyper/arch/qwen4/runtime/engine/decode.cpp - the decode path of the Qwen4 engine, split out of engine.cpp.
#include "runtime/engine.hpp"
#include "runtime/engine/guesses_gate.hpp"
#include "runtime/draft_sync.hpp"
#include "runtime/env_policy.hpp"
#include "runtime/prompt_event_sync.hpp"
#include "runtime/net_load/report.hpp"
#include "runtime/halves_policy.hpp"
#include "runtime/read_policy.hpp"
#include "runtime/router_ahead.hpp"
#include "runtime/net_load/policy.hpp"
#include "drafter/guesses.hpp"
#include "drafter/qwen4_mtp.hpp"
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
#include "spec/cost_window.hpp"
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

// HYPER_QWEN4_ADAPT_WINDOW=0 restores the fixed pass window, by the --mtp arm's rule: an unset or empty value is
// on, and 0/off/no is off.  Read once, when the engine is built.
bool qwen4_adapt_window_arm() {
    const char* v = std::getenv("HYPER_QWEN4_ADAPT_WINDOW");
    if (!v || !*v) return true;
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
}

// HYPER_QWEN4_DRAFT_MAX=<1..8>: the ceiling on the adaptive draft gear.  Anything else, unset included, keeps the
// default 3 (the proven gear; deeper gears are earned on the clock, never granted by default); a value above 8 is
// clamped to the verify window's row cap (spec::kGearCeil).  The floor stays 1.  Read once per engine, so the run
// never re-reads it.  The older per-pass rule qwen4_next_depth() is kept in engine.hpp for its own test, but the
// engine no longer calls it: the gear is judged on the clock, not a pass.
int qwen4_draft_max_arm() {
    const char* v = std::getenv("HYPER_QWEN4_DRAFT_MAX");
    if (!v || !*v) return 3;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 1) return 3;
    return int(std::min<long>(n, spec::kGearCeil));
}

// HYPER_QWEN4_SPEC_COST arms the cost-aware MTP verify window (TODO.md N4).  On by default (2026-12-10 speed
// pass): an unset, empty or unknown value stays on, and only 0/off/no disarms it, so the acceptance-only gear
// then runs byte for byte.  Read once, when the engine is built; spec/cost_window.hpp holds the rule and the
// policy both this function and --defaults read.
bool qwen4_spec_cost_arm() { return spec::spec_cost_arm(); }

namespace {

// HYPER_QWEN4_DECODE_EVENT_SYNC: the lazy event keep()/keep_step() record on st_ instead of draining it,
// created on first use exactly as ev_hr_ is (draft_input) and as prompt.cpp's prompt_event() is; the
// engine's destroy list drops ev_prompt_ with the other events.  follow() waits it (and nulls the slot)
// only before a slot is handed to the follower thread.
cudaEvent_t decode_event(void** slot, const char* what) {
    if (*slot == nullptr) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), what);
        *slot = ev;
    }
    return (cudaEvent_t) *slot;
}

// Seconds on the steady clock the gear is judged by.  One read a pass, and no allocation: a pass already records
// rows, so the clock is the only thing this adds to the per-pass path.
double qwen4_clock_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// The draft sample: the block's own settings, never the target's.  Temperature, top-p and min-p are the drafter's,
// and a draft under its min-p is a draft the window drops (prob 0).  The pick struct is laid out as Likeliest, so a
// guess array the sampler used before is written in place without a copy.
static_assert(sizeof(Likeliest) == sizeof(qwen4::MtpDraftPick),
              "the draft pick and Likeliest are the same two fields");
static_assert(offsetof(Likeliest, token) == offsetof(qwen4::MtpDraftPick, token) &&
                  offsetof(Likeliest, prob) == offsetof(qwen4::MtpDraftPick, prob),
              "the draft pick and Likeliest are laid out the same");

}  // namespace

// How many tokens this pass may propose.  The gear is the 2-second clock's choice (note_pass_rows()); a request
// starts on the base gear of 1 and climbs to 2, and 3 is only reached from a window whose acceptance was high and
// whose rate held.  HYPER_QWEN4_ADAPT_WINDOW=0 keeps today's fixed number for every pass.
int Engine::propose_window(int fixed) {
    // The activation matrices saw this request repeat itself: one guess is the whole budget left.  The answer is
    // untouched; only the row count a pass may propose is cut, and only for the rest of this request.
    if (conductor_ && conductor_->loop_cut()) return 1;
    if (!adapt_window_) return fixed;   // the arm off: today's number, unchanged for every pass
    // The ceiling is the tighter of the environment's arm and --mtp-max-depth, and never above 3.
    const int ceil = std::clamp(std::min(adapt_max_, opt_.mtp_max_depth), 1, spec::kGearCeil);
    if (adapt_w_ <= 0) adapt_w_ = 1;    // the base gear: 1, then 2 on the clock
    return std::clamp(adapt_w_, 1, ceil);
}

// One pass, as evidence for the gear's window.  A pass never moves the gear: only the 2-second decision clock does,
// so a burst of guesses cannot walk the depth up and down between two tokens.  The window's acceptance is the share
// of its rows that were kept, and its decode rate is the kept tokens over the seconds it took.
void Engine::note_pass_rows(int proposed, int accepted) {
    if (!adapt_window_ || proposed <= 0) return;   // a pass that guessed nothing says nothing
    adapt_prop_ += proposed;
    adapt_acc_ += accepted;
    ++adapt_passes_;
    adapt_win_prop_ += proposed;
    adapt_win_acc_ += accepted;
    const double now = qwen4_clock_s();
    if (adapt_t0_ <= 0.0) {   // the first pass of the request opens the clock and only that
        adapt_t0_ = now;
        return;
    }
    const double dt = now - adapt_t0_;
    if (dt < spec::kGearPeriodS) return;   // the gear may move once a period, not once a pass
    const double share = adapt_win_prop_ > 0 ? double(adapt_win_acc_) / double(adapt_win_prop_) : 0.0;
    const double rate = dt > 0.0 ? double(adapt_win_acc_) / dt : 0.0;
    const int before = adapt_w_ > 0 ? adapt_w_ : 1;
    const int ceil = std::clamp(std::min(adapt_max_, opt_.mtp_max_depth), 1, spec::kGearCeil);
    const int w = spec::draft_gear_tick(before, ceil, share, rate, adapt_prev_rate_);
    adapt_w_ = w;
    // A gear shift is a rare event (at most one a period), so the line costs nothing and a run can be watched live:
    // which gear it is in, and what the window's acceptance and rate were when it moved.
    if (w != before)
        std::fprintf(stderr, "hyper: qwen4 gear %d -> %d (kept %.2f, %.1f t/s, kept %lld of %lld)\n", before, w, share,
                     rate, (long long) adapt_win_acc_, (long long) adapt_win_prop_);
    adapt_prev_rate_ = rate;
    adapt_t0_ = now;
    adapt_win_prop_ = adapt_win_acc_ = 0;
}

// The request's line, not the token's.  Off when the arm is off or no pass guessed, so a run without guesses (and
// the HYPER_QWEN4_ADAPT_WINDOW=0 control arm) prints nothing it did not print before.
void Engine::adapt_request_end() {
    // The heat map's own write, at the turn's end instead of between two tokens (follow() only counts the cadence):
    // the encode and the file replace were a 1-5 ms stall inside a generation.  Same call, same bytes: write_heat_map()
    // builds, trims, encodes and renames exactly as before, it just runs here.  Only the engine's thread reaches this
    // point (Session::generate(), which the serve loop also runs), so one writer, never two.  Before the early return
    // below: the map must not depend on the adaptive window's arm.  A request that throws writes nothing; the next
    // turn's end, or the unload, writes the counter that stayed due.
    if (heat_every_ && heat_at_ >= heat_every_) {
        heat_at_ = 0;
        write_heat_map();
    }
    // The activation matrices' request boundary: remember this request's fingerprint and the depth it settled on,
    // and reset the per-request state.  Before the early return below so the matrices keep their cadence when no
    // pass guessed.  Off (or no conductor), it is one null test.
    if (conductor_) conductor_->activation_request_end(hit_avg_ > 0.f ? hit_avg_ : 0.f, conductor_->last_depth());
    if (!adapt_window_) return;
    if (adapt_passes_ > 0)
        std::fprintf(stderr, "hyper: qwen4 pass window: proposed %lld, accepted %lld, rate %.2f, window %d\n",
                     (long long) adapt_prop_, (long long) adapt_acc_,
                     adapt_prop_ > 0 ? double(adapt_acc_) / double(adapt_prop_) : 0.0, adapt_w_);
    adapt_prop_ = adapt_acc_ = 0;
    adapt_passes_ = 0;
    // A fresh request starts neutral: the window empty and the gear back on the base of 1, so one bad request never
    // starts the next one low and one good request never starts the next one high.  After the line above: that line
    // states what this request settled on, not the neutral start of the next.
    adapt_t0_ = 0.0;
    adapt_win_prop_ = adapt_win_acc_ = 0;
    adapt_prev_rate_ = 0.0;
    adapt_w_ = 1;
}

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

constexpr double kRatingMargin = 1.25;

constexpr double kRatingGuard = 1.15;

// Engine::follow()'s fade-driven re-rank: how often it looks (written tokens) and at most how many pairs it moves a
// call.  A half-life is 128 to 2048 tokens (kHalfMin/kHalfMax), so the old once-a-half-life cadence left a newly hot
// expert outside the card for tens of seconds.  64 tokens is a few seconds of an answer at 30 t/s.
constexpr int kReRankEvery = 64;

constexpr int kReRankMax = 8;

// The live Heat Map's feed: one file a kLiveEvery written tokens (a few seconds), never on the critical path of a
// token - follow() writes it after the cache work, and it never throws.
constexpr int kLiveEvery = 256;

// age_ saturates here (it is a uint16_t).
constexpr int kAgeCap = 60000;

// The draft path runs again and again between two written tokens, and its rows and tokens are the same shape
// every call.  A fresh vector a call is a heap allocation between two tokens; one buffer for the life of the
// thread is not.  Each set is cleared before it is filled, and a call that throws leaves it sized for the next.
std::vector<Engine::Row>& draft_rows_scratch() {
    static thread_local std::vector<Engine::Row> v;
    return v;
}

std::vector<int32_t>& draft_toks_scratch() {
    static thread_local std::vector<int32_t> v;
    return v;
}

std::vector<int>& draft_of_scratch() {
    static thread_local std::vector<int> v;
    return v;
}

// The draft-fed ahead ask diffs the guess channel before and after the draft seed, so it names only the experts
// this call's drafts newly predicted.  One buffer for the thread, never a heap allocation between two tokens.
std::vector<float>& ahead_before_scratch() {
    static thread_local std::vector<float> v;
    return v;
}

// No entry reserve guards the demand path any more: the swap table is uncapped bookkeeping
// (swap_acquire_locked() grows it), so a prediction asked ahead of the pass cannot deny the pass's
// own miss asks an entry.  What remains ahead of the pass is its probation byte budget, below.

// The CUDA calls of a card's engine go to its card: a split's engines share the caller's thread (but in read()),
// and the card is the thread's.  Back to the caller's card at the end.  One engine alone changes nothing.
class OnCard {
public:
    OnCard(int device, bool split) : split_(split) {
        if (!split_) return;
        cudaGetDevice(&was_);
        cudaSetDevice(device);   // a failure shows in the calls that follow
    }
    ~OnCard() {
        if (split_) cudaSetDevice(was_);
    }
    OnCard(const OnCard&) = delete;
    OnCard& operator=(const OnCard&) = delete;

private:
    bool split_;
    int was_ = 0;
};

}  // namespace

// The cache follows what is written.  Called at the start of an eval, where nothing queued reads the cache, with
// the number of tokens the eval writes (0 for a prompt batch).  The experts whose upload has arrived get their
// slots.  Then, for written tokens, the experts used lately that the cache lacks start on their way, each to the
// slot of the cached expert of its size that was used least (among equals, the one the profile ranks last).
//
// A prompt batch neither counts nor moves anything.  What a prompt routes to says no more about the answer than
// the profile does, and moving the cache while the prompt was read cost 3% of the reading speed (measured).
void Engine::follow(int written) {
    {
        std::lock_guard<std::mutex> l(swap_m_);
        if (!swap_error_.empty()) throw std::runtime_error("expert upload: " + swap_error_);
    }
    // HYPER_FREEZE_EXPERTS: the split between the card's experts and the CPU's is the request's first token's
    // for the whole answer, so an arrival claims no slot and no trade is asked while one is being written.  A
    // frozen answer sees a cache that never changes, which makes it a function of the request alone.  The
    // uploads themselves go on: the followers fill their slots, and unfreeze_experts() lets the next request's
    // first token claim them.
    if (freeze_experts_) return;
    // HYPER_QWEN4_DECODE_EVENT_SYNC: keep()/keep_step() recorded ev_prompt_ on st_ instead of draining it.
    // Everything above the first quiet() below is host work that reads no card result - the claim loop
    // (claim_swap writes host pointers only, follow_loop copies only on kAsked), the decay and the victim
    // scan - so the GPU tail runs under it.  quiet() takes the event at the first point a slot is handed
    // to the follower (a refill ask, or a chosen swap's kAsked store): before that store no follower copy
    // can start, and after it the event is complete, so a queued kernel still reading the victim slot has
    // finished - exactly what keep()/keep_step()'s whole-stream drain ordered, later.  Off: keep() already
    // drained, and quiet() is a no-op.  The slot is nulled once waited, so no later follow() can take a
    // stale recording; the next record recreates the event on first use.
    bool quiet_done = false;
    const auto quiet = [&] {
        if (quiet_done || !qwen4::decode_event_sync_on() || ev_prompt_ == nullptr) return;
        quiet_done = true;
        ck(cudaEventSynchronize((cudaEvent_t) ev_prompt_), "keep");
        ev_prompt_ = nullptr;
    };
    const size_t ne = (size_t) n_expert_;
    int n_free = 0;
    for (int j = 0; j < n_swap_; ++j) {
        Swap& s = *swap_[(size_t) j];
        if (s.at.load() == Swap::kSent) {
            const cudaError_t arrived = cudaEventQuery(s.done);
            if (arrived == cudaErrorNotReady) continue;
            ck(arrived, "expert upload");
            claim_swap(s);
        }
        n_free += s.at.load() == Swap::kFree;
    }
    if (written <= 0) {
        return;
    }
    // A window's rows are guesses, not written tokens.  keep() and keep_step() move the clock by the tokens they
    // kept, once, and only their routing ages the cache.  Without this a window of four slides the clock four times
    // for one kept token and asks for swaps the answer never routed to, so the same answer read with a window of 1
    // and of 4 sees a different cache and adds a layer's sums in a different order.
    if (spec_hold_) return;
    if (policy_ && !spec_hold_) policy_->advance(written);   // its own clock; every decay is measured against it
    // v2: a guessed-row prediction fades on the same clock, so one no pass confirmed is a memory, not a slot holder.
    if (policy_ && cache_gen_ >= 2 && !spec_hold_) policy_->fade_prediction(written);
    const float keep = std::exp2(-(float) written / (float) swap_half_);
    for (float& r : recent_) r *= keep;
    hint_.decay(written);   // the partner table ages with the same stream, or a saturated pair would lead forever
    // Fade reaches the card on a cadence: every kReRankEvery written tokens (a few seconds), a clearly hotter outside
    // expert may take a cached one's slot on a smaller margin than an ordinary swap, so a set the workload has moved
    // past is replaced instead of waiting for its experts to be used again.  The partner table, one pass over every
    // expert and its partners, stays on the half-life cadence.
    fade_at_ += written;
    partner_at_ += written;
    answer_written_ += written;
    const int every = std::min(swap_half_, kReRankEvery);
    const bool rerank = fade_at_ >= every;
    const bool deep = partner_at_ >= swap_half_;
    if (rerank) fade_at_ = 0;
    if (deep) partner_at_ = 0;
    // A staged expert that has gone unused past its window was a wrong prediction: drop the probation cheaply.
    if (rerank && policy_) policy_->expire_staged();
    // The per-layer hot and used normalizers, after the decay.  On the adaptive path the rating reads the policy
    // directly, so only a deep refresh (which feeds set_prediction/set_lifetime) needs the O(experts) rebuild.
    // Speed: PENDING.
    refresh_scores(deep || policy_ == nullptr);
    // The partner table and the used guard feed expert_rating() and the classic admission whether or not a
    // policy is in use: with --expert-policy classic policy_ is null and expert_rating() reads partner_ directly.
    // Both are refreshed once a half-life, never per token.
    if (deep) refresh_partners();
    live_at_ += (size_t) written;
    if (live_at_ >= (size_t) kLiveEvery) {
        live_at_ = 0;
        // Only when the heat arm is on: HYPER_HEATMAP=0 is the control arm and must change no byte
        // and no number, but this synchronous 10k-row file write used to run whenever a profile path
        // was set, arm or not.  The load-time write at 4412 stays: it seeds from what was loaded.
        if (heat_on_) write_live_heat();   // the lab's Heat Map: the cache as it is now
        // The brain's file on its own, coarser cadence (HYPER_HEATMAP_EVERY written tokens), counted at this tick so
        // the default (0) costs one compare every kLiveEvery tokens and nothing a token.  The count and its threshold
        // stay here; the write does not.  Building, encoding and atomically replacing a 650 KiB file took 1-5 ms on
        // this thread between two tokens, so a counter at or past the cadence is the "due" mark and
        // adapt_request_end() writes it once the turn is over.  Nothing resets the count here: a request that outruns
        // the cadence is due for its whole remainder and writes once, at its end, so the cadence is unchanged.
        if (heat_every_) heat_at_ += (size_t) kLiveEvery;
    }
    const auto from_pool = [&](Swap& s) {   // the slot follow_loop() copies s from, held until s arrives
        s.from = -1;
        if (!pool_) return;
        const int32_t v = pool_of_[(size_t) s.il * ne + (size_t) s.e];
        if (v < 0 || pool_state_[(size_t) v].load(std::memory_order_acquire) != 0) return;
        s.from = v;
        ++pool_pin_[(size_t) v];
    };
    // The empty slots grow_cache() left to the uploads go first.  Every refill is asked for:
    // acquisition grows the table when no entry is free, so an empty slot never waits for depth.
    bool asked = false;
    if (!refill_.empty()) quiet();   // the first asks this call publishes: the follower may copy at once
    while (!refill_.empty()) {
        Swap* sp = swap_acquire();
        const Refill r = refill_.back();
        refill_.pop_back();
        sp->il = r.il;
        sp->e = r.e;
        sp->slot = r.slot;
        sp->adds = true;
        from_pool(*sp);
        sp->mapped = !pool_ || kept_[(size_t) sp->il * ne + (size_t) sp->e];
        sp->takes = -1;
        sp->ahead = false;   // a refill of an empty slot is not a prediction
        sp->at.store(Swap::kAsked);
        asked = true;
    }
    if (asked) {   // the refills consumed (or grew past) the free entries counted above: recount for the lists
        n_free = 0;
        for (int j = 0; j < n_swap_; ++j) n_free += swap_[(size_t) j]->at.load() == Swap::kFree;
        sched_plan_swaps();   // HYPER_SCHEDULE=1: publish the refills now, as before, then the pairs below
        { std::lock_guard<std::mutex> l(swap_m_); }
        swap_cv_.notify_all();   // lanes mode: wakes the dispatcher, which hands copies to their own lane cv
    }
    if (swap_.empty()) return;   // the follower never started (no cached experts at load): no pair scan
    // No early return when the table is full.  The pair lists below are sized by the free-entry count
    // (at least one, so a saturated table still sizes one pair) as this call's work pacing, and taking
    // a pair acquires - growing the table when none is free - so a chosen pair never refuses for
    // entry shortage; pairs not taken wait on their margins and the next token, not on a depth.

    // One pass over the experts lists, for each slot size, the ones that may come in, the most used first, and
    // the cached ones that may go, the least used first: as many of each as the free-entry count sizes
    // (at least one; taking a pair grows the table), which bounds the pairs below this call can take.
    // A pass for every upload was 0.6 ms of a recorded window.
    const size_t most = (size_t) std::max(n_free, 1);
    in_.assign((size_t) n_trade_ * most, Pick{});
    out_.assign((size_t) n_trade_ * most, Pick{});
    // p to its place in a list, whose last one drops out; equals stay in the order they came
    const auto put = [most](Pick* list, const Pick& p, bool (*before)(const Pick&, const Pick&)) {
        if (list[most - 1].il >= 0 && !before(p, list[most - 1])) return;
        size_t at = most - 1;
        for (; at > 0 && (list[at - 1].il < 0 || before(p, list[at - 1])); --at) list[at] = list[at - 1];
        list[at] = p;
    };
    const auto more = [](const Pick& a, const Pick& b) {
        return a.rating != b.rating ? a.rating > b.rating : (a.recent != b.recent ? a.recent > b.recent : a.prior > b.prior);
    };
    const auto less = [](const Pick& a, const Pick& b) {
        return a.rating != b.rating ? a.rating < b.rating : (a.recent != b.recent ? a.recent < b.recent : a.prior < b.prior);
    };
    // The policy must rank victims by its own value per byte, not only veto the engine's pick: the coldest
    // resident is the one its density puts lowest, and the rating chain only breaks a tie.
    const auto less_dens = [](const Pick& a, const Pick& b) {
        if (a.dens != b.dens) return a.dens < b.dens;
        return a.rating != b.rating ? a.rating < b.rating
                                    : (a.recent != b.recent ? a.recent < b.recent : a.prior < b.prior);
    };
    // Chosen once, off the per-step path: a null policy keeps the rating order exactly.
    bool (*const out_before)(const Pick&, const Pick&) = policy_ ? +less_dens : +less;
    if (policy_) best_il_.assign(layers_.size(), 0.f);   // the adaptive policy's per-layer top value, for its tier gradient
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        Pick* in = in_.data() + (size_t) L.trade * most;
        Pick* out = out_.data() + (size_t) L.trade * most;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * ne + (size_t) e;
            const float r = recent_[i];
            const int64_t p = prior_.empty() ? 0 : prior_[i];
            const double rv = expert_rating(il, i);
            if (policy_) best_il_[(size_t) il] = std::max(best_il_[(size_t) il], (float) rv);
            if (L.slot[(size_t) e]) {
                if (!age_.empty() && age_[i] < kAgeCap)
                    age_[i] = (uint16_t) std::min<int>(kAgeCap, (int) age_[i] + written);
                // a re-rank leaves a slot alone until it has been idle for one cadence, so a swap does not bounce
                if (!rerank || age_.empty() || age_[i] >= every)
                    put(out, {il, e, r, p, rv, policy_ ? policy_->residency_score(i, (float) L.slot_bytes) : 0.f},
                        out_before);
            } else if ((rerank ? r > 0.f : r >= kSwapMin) && !coming_[i]) {
                put(in, {il, e, r, p, rv}, more);
            }
        }
    }

    // An upload goes to the size whose next pair gains most.  A cached expert that has given its slot is no
    // candidate to come in: it was used no more than the cached ones left.
    trade_at_.assign((size_t) n_trade_, 0);
    const int cap = rerank ? std::min(std::max(n_free, 1), kReRankMax) : std::max(n_free, 1);
    int taken = 0;
    for (; taken < cap;) {
        int best = -1;
        double gain = 0.0;
        bool best_probation = false;
        for (int c = 0; c < n_trade_; ++c) {
            const size_t k = (size_t) c * most + trade_at_[(size_t) c];
            const Pick& in = in_[k];
            const Pick& out = out_[k];
            if (in.il < 0 || out.il < 0 || in.rating <= 0.0) continue;
            // A burst of one or two picks does not evict a workhorse: the absolute floor the
            // admission had before the rating rewrite.  read() calls follow(0), so this cannot move prefill.
            if (in.recent < kSwapMin) continue;
            const size_t oi = (size_t) out.il * ne + (size_t) out.e;
            bool probation = false;
            if (policy_) {
                // The adaptive rule: value per byte, the resident's tier, the cost of the copy and the thrash
                // damper.  A predicted expert that would not recur inside the half-life is not moved at all.
                const size_t xi = (size_t) in.il * ne + (size_t) in.e;
                const float xi_bytes = (float) layers_[(size_t) in.il].slot_bytes;
                const float oi_bytes = (float) layers_[(size_t) out.il].slot_bytes;
                if (!policy_->swap_wins(xi, xi_bytes, oi, oi_bytes, best_il_[(size_t) out.il], n_swap_)) {
                    // STAGE: an expert the partner table predicts may take a COLD resident's slot below the
                    // ordinary margin, on probation.  A use promotes it; an unused one goes at the stage grace
                    // and expires on the re-rank cadence.  Off unless --expert-stage-mib sets a budget.
                    if (!policy_->stage_candidate(xi, xi_bytes)) continue;
                    if (policy_->is_protected(oi)) continue;
                    // A probation slot targets a resident the gradient already puts below the warm line.
                    if (policy_->warmth(oi, best_il_[(size_t) out.il]) > 0.f) continue;
                    probation = true;
                }
            } else {
                // R must beat the resident's R by 1.25x; a workhorse in the top slice of used for its layer needs
                // 1.15x more, so one burst does not evict it.  A re-rank uses the same margin on the same rating.
                double need = kRatingMargin;
                // Strictly above the layer's 90th percentile: at a cold start every count is equal, so a tie
                // protects nobody and the base margin stands.
                if ((size_t) out.il < used_thresh_.size() && used_raw(out.il, oi) > used_thresh_[(size_t) out.il])
                    need *= kRatingGuard;
                if (in.rating < need * out.rating) continue;
            }
            if (best < 0 || in.rating - out.rating > gain) {
                best = c;
                gain = in.rating - out.rating;
                best_probation = probation;
            }
        }
        if (best < 0) break;
        ++taken;

        const size_t k = (size_t) best * most + trade_at_[(size_t) best]++;
        const Pick in = in_[k], out = out_[k];
        if (best_probation)   // it went in on a prediction: probation, not evidence
            policy_->note_staged((size_t) in.il * ne + (size_t) in.e,
                                 (float) layers_[(size_t) in.il].slot_bytes);
        Swap* s = swap_acquire();   // grows the table when none is free: a chosen pair never refuses for depth
        uint8_t*& given = layers_[(size_t) out.il].slot[(size_t) out.e];
        s->il = in.il;
        s->e = in.e;
        s->slot = given;
        given = nullptr;
        staged_il_ = -1;
        coming_[(size_t) in.il * ne + (size_t) in.e] = 1;
        from_pool(*s);
        // Under the RAM budget the expert the cache gives up is the CPU's from now on.  The one that comes in leaves
        // kept_, and the one that goes out takes its place there, of the same size: the follower drops the first
        // one's pages once it has copied them and reads the other's in.  Left out of kept_ and the slots, an expert
        // the cache gave up was read from the files by the call that met it: the first answer after the load missed
        // 194 experts with every other one in RAM.
        const size_t xi = (size_t) in.il * ne + (size_t) in.e, xo = (size_t) out.il * ne + (size_t) out.e;
        if (policy_) policy_->note_evicted(xo);
        s->mapped = !pool_ || kept_[xi];
        s->takes = -1;
        s->gets = -1;
        // R04: an expert the prediction channel named goes through the prefetch pool, so its copy is in flight
        // beside the pass; every other copy keeps the two rotating buffers.  The decision is taken here, on the
        // engine's thread, and read by the follower through the swap's own flag (the policy is not shared).
        s->ahead = prefetch_on_ && policy_ &&
                   (policy_->predicted(xi) >= hyper::core::kPolicyStageAt || best_probation || policy_->staged(xi));
        // One that comes from a slot leaves it to the outgoing one, read into it once the upload has arrived.  With
        // only kept_ handed over, the experts the cache gave up for slotted ones were 28% of a short chat's misses
        // after a 32K prompt on lab-pro6000.
        if (pool_ && s->from >= 0 && !kept_[xo]) s->gets = (int64_t) xo;
        if (pool_ && kept_[xi]) {
            kept_[xi] = 0;
            kept_[xo] = 1;
            s->takes = (int64_t) xo;
        }
        quiet();   // the scan above is host work; the stream must be quiet before this store frees the slot
        s->at.store(Swap::kAsked);
        asked = true;
    }
    if (asked) {
        sched_plan_swaps();   // HYPER_SCHEDULE=1: one window over every ask this call made
        { std::lock_guard<std::mutex> l(swap_m_); }
        swap_cv_.notify_all();   // lanes mode: wakes the dispatcher, which hands copies to their own lane cv
    }
}

void Engine::keep_step(const int* kept) {
    if (step_seqs_.empty()) throw std::logic_error("keep_step: no step with guesses to keep");
    OnCard here(device_, split_);
    const int home = bound_;
    const size_t e = (size_t) n_embd_;
    // The draft block's rows of the kept tokens, every sequence's in one pass: token j at the sequence's position
    // + j, with the model's output for the token before it (hn_'s row j).  draft() wrote the first token's already
    // where it guessed from it.
    std::vector<Row>& rows = draft_rows_scratch();   // reused, not allocated: see draft_rows_scratch()
    std::vector<int32_t>& toks = draft_toks_scratch();
    rows.clear();
    toks.clear();
    for (size_t i = 0; i < step_seqs_.size(); ++i) {
        const int k = kept[i], m = step_rows_[i];
        if (k < 1 || k > m) throw std::logic_error("keep_step keeps 1 to the sequence's rows");
        if (!draft_) continue;
        hold(step_seqs_[i]);
        const int32_t* t = step_tok_.data() + 2 * i;
        for (int j = ahead_pos_ == pos_ && t[0] == ahead_tok_ ? 1 : 0; j < k; ++j) {
            ck(cudaMemcpyAsync(step_h_ + rows.size() * e, hn_ + (size_t) j * e, e * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "keep_step");
            rows.push_back({step_seqs_[i], pos_ + j});
            toks.push_back(t[j]);
        }
    }
    if (!rows.empty()) draft_rows_of(rows.data(), toks.data(), (int) rows.size(), nullptr);
    for (size_t i = 0; i < step_seqs_.size(); ++i) {
        const int k = kept[i], m = step_rows_[i];
        hold(step_seqs_[i]);
        // a guess that was wrong: the state after the sequence's first row, which that row left
        if (k < m && rec_n_ > 0)
            ck(cudaMemcpyAsync(state_, step_snap_ + (size_t) step_seqs_[i] * rec_n_, rec_n_ * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "keep_step");
        // the output the next token pairs with
        if (draft_) copy2(hn_ + (size_t) k * e, hn_, n_embd_, nullptr, nullptr, 0, st_);
        pos_ += k;
        ahead_pos_ = -1;
        stats_.tokens += k;
    }
    // The rows each sequence kept, exactly once, then the accepted count.  A row is `base` + its place in the
    // sequence's rows, base the prefix sum of step_rows_: the rejected guesses are left out.  The clock moves by the
    // kept count even when no capture was made (a batched or card-routed step), or the step would hold it still.
    const bool speculative = spec_rows_ > 0;
    int64_t accepted = 0;
    for (size_t i = 0; i < step_seqs_.size(); ++i) accepted += kept[i];
    {
        int proposed = 0;   // every sequence's rows, as window() proposes its own (one decision a step)
        bool guessed = false;
        for (size_t i = 0; i < step_seqs_.size(); ++i) {
            proposed += step_rows_[i];
            guessed = guessed || step_rows_[i] > 1;
        }
        if (guessed) note_pass_rows(proposed, (int) accepted);
    }
    if (policy_ && spec_rows_ > 0) {
        if (spec_valid_) {
            size_t base = 0;
            for (size_t i = 0; i < step_seqs_.size(); ++i) {
                const int k = kept[i], m = step_rows_[i];
                for (size_t il = 0; il < layers_.size(); ++il) {
                    if (!layers_[il].moe) continue;
                    for (int r = 0; r < k; ++r)
                        for (int p = 0; p < n_used_; ++p) {
                            const size_t si = ((il * (size_t) spec_rows_ + base + (size_t) r) * (size_t) n_used_) +
                                              (size_t) p;
                            if (si >= spec_ids_.size()) continue;
                            const int32_t e = spec_ids_[si];
                            if (e < 0 || e >= n_expert_) continue;
                            const size_t x = il * (size_t) n_expert_ + (size_t) e;
                            policy_->observe(x);
                            policy_->mark_pass(x);
                            floor_note(step_seqs_[i], (int) x);   // HYPER_EXPERT_FLOOR: keep this sequence's set
                        }
                }
                base += (size_t) m;
            }
        }
    }
    spec_valid_ = false;
    spec_rows_ = 0;
    step_seqs_.clear();
    // step()'s follow() skipped the clock: a guess is not a written token.  It slides here, once, by the rows this
    // step kept, so a rejected guess neither ages the cache nor asks for a swap.  The stream must be quiet before
    // follow() gives a slot to the follower thread, because keep_step() just issued copies onto the same stream:
    // HYPER_QWEN4_DECODE_EVENT_SYNC records that point on an event here and follow() waits it at its first slot
    // handover, so follow()'s host scan runs under the tail instead of after it (the off arm drains here, as
    // before).  Under a freeze follow() returns before it asks, so no slot is handed over and the wait orders
    // nothing either way.
    if (speculative) {
        if (!freeze_experts_) {
            if (qwen4::decode_event_sync_on())
                ck(cudaEventRecord(decode_event(&ev_prompt_, "keep_step"), cs(st_)), "keep_step");
            else
                ck(cudaStreamSynchronize(cs(st_)), "keep_step");
        }
        follow((int) accepted);
    }
    hold(home);
}

// The draft block over rows of different sequences, as draft_step() and draft_rows() run it for one: row i takes
// tokens[i] at rows[i].pos, with step_h_'s row i (the model's output for the token before it), and keeps its rows
// in its own sequence's caches (the architecture's step() rows, rows_of_).  With `out` the rows go through the
// rest of the block too and out[i] gets row i's guess.  The card is left working.
void Engine::draft_rows_of(const Row* rows, const int32_t* tokens, int n, Likeliest* out) {
    Layer& L = layers_[(size_t) n_layer_];
    const size_t e = (size_t) n_embd_;
    for (int i = 0; i < n; ++i) {
        h_at_[2 * i] = rows[i].pos;
        h_at_[2 * i + 1] = turn(rows[i].pos);
    }
    copy2(h_at_, at_, n * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);
    // draft_input()'s, with each row's own sequence for its embedding (a picture's rows are a sequence's)
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
    }
    for (int i = 0; i < n; ++i) {
        hold(rows[i].seq);
        input(tokens[i], rows[i].pos, h_r_ + (size_t) i * e);
    }
    copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    rms_norm(cur_, fp(d_enorm_), r_, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    rms_norm(step_h_, fp(d_hnorm_), r_ + e, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    float* x = r_ + 2 * (size_t) n * e;
    lin(d_proj_, r_, x, n);
    rms_norm(x, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    struct Clear {
        const Row*& p;
        ~Clear() { p = nullptr; }
    } clear{rows_of_};
    rows_of_ = rows;
    n_rows_of_ = n;
    // The rows may belong to different sequences: block_attend() binds each row's own sequence and position
    // when they cross, so one sequence's guess never writes into another's caches at the first row's place.
    block_attend(rows[0].pos, n);
    rows_of_ = nullptr;
    if (!out) return;
    axpy(ao_, 1.f, x, n * n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    moe_router(L, n);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, n);
    tok_ = nullptr;   // a guess's row has no token of the sequence
    if (moe(L, n_layer_, n)) moe_add(n);
    axpy(fo_, 1.f, x, n * n_embd_, true, st_);
    rms_norm(x, fp(d_head_), step_h_, n_embd_, n, rms_eps_, st_);
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    Qwen4::output_head(*this, head, step_h_, wlogits_, n, true);
    finish_logits(wlogits_, n);
    for (int r = 0; r < n; ++r)   // the drafter's sampler: a draft under its min-p reports prob 0 and is left out
        qwen4::mtp_draft_pick(wlogits_ + (size_t) r * head.n_out, head.n_out, opt_.mtp_temperature, opt_.mtp_top_p,
                              opt_.mtp_min_p, reinterpret_cast<qwen4::MtpDraftPick*>(out + r), st_);
}

void Engine::draft_many(const int* seqs, const int32_t* tokens, int n, int32_t* guesses, float* probs) {
    if (!steps_guesses() || !step_h_ || n < 1 || n > opt_.batch + 1) {
        const auto gate = qwen4::engine::guesses_gate(opt_.batch_mtp, draft_, step_h_ != nullptr,
                                                      block_guess_, next_ != nullptr, pass_ != nullptr, rec_n_ == 0,
                                                      rows_snaps(), step_snap_ != nullptr);
        throw std::logic_error("draft_many: guesses need " +
                               (gate.ok() ? "1 to " + std::to_string(opt_.batch + 1) + " rows" : gate.missing()));
    }
    if (!step_seqs_.empty()) throw std::logic_error("draft_many: the rows of the step before are not kept yet");
    OnCard here(device_, split_);
    end_read();
    const int home = bound_;
    const size_t e = (size_t) n_embd_;
    // a sequence with no room for its token and a guess after it gets no guess
    std::vector<Row>& rows = draft_rows_scratch();   // reused across calls: one allocation, not one a call
    std::vector<int32_t>& toks = draft_toks_scratch();
    std::vector<int>& of = draft_of_scratch();
    rows.clear();
    toks.clear();
    of.clear();
    for (int i = 0; i < n; ++i) {
        guesses[i] = -1;
        if (probs) probs[i] = 0.f;
        hold(seqs[i]);
        if (pos_ + 2 > opt_.max_context) continue;
        cover(pos_ + 1);
        ck(cudaMemcpyAsync(step_h_ + rows.size() * e, hn_, e * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
           "draft");
        rows.push_back({seqs[i], pos_});
        toks.push_back(tokens[i]);
        of.push_back(i);
    }
    if (!rows.empty()) {
        draft_rows_of(rows.data(), toks.data(), (int) rows.size(), h_guesses_);
        ck(cudaStreamSynchronize(cs(st_)), "draft");
        for (size_t r = 0; r < rows.size(); ++r) {
            hold(rows[r].seq);
            ahead_pos_ = rows[r].pos;
            ahead_tok_ = toks[r];
            guesses[of[r]] = h_guesses_[r].token;
            if (probs) probs[of[r]] = h_guesses_[r].prob;
        }
    }
    hold(home);
}

void Engine::shift_rows(ptrdiff_t by) {
    const ptrdiff_t e = n_embd_;
    r_ += by * streams() * e;
    xn_ += by * e;
    fo_ += by * e;
    rl_ += by * n_expert_;
    xq_ = (uint8_t*) xq_ + by * (ptrdiff_t) kernels::native_q8_1_bytes(n_embd_);
    h_rl_ += by * n_expert_;
    h_x_ += by * e;
    h_cpu_ += by * e;
    at_ += by * 2;
    pos_ += by;
    if (tok_) tok_ += by;
}

// Pinned memory for n rows of the residual on their way to the next card.
float* Engine::pass_rows(int n) {
    if (h_pass_rows_ < n) {
        hfree(h_pass_);
        h_pass_ = nullptr;
        h_pass_rows_ = std::max(n, rows_);
        h_pass_ = (float*) hmalloc((size_t) h_pass_rows_ * streams() * n_embd_ * sizeof(float), "pinned memory");
    }
    return h_pass_;
}

// The n rows of the residual a call from `pos` leaves in r_, to the next card, which reads them for its layers.
void Engine::hand_on(int64_t pos, int n, float* h) {
    ck(cudaMemcpyAsync(h, r_, (size_t) n * streams() * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "the next card");
    ck(cudaStreamSynchronize(cs(st_)), "the next card");
    next_->pass_ = h;
    next_->pass_at_ = pos;
}

// A layer for n tokens, as run() hands it to the card when nothing is replayed or printed.
void Engine::layer(int il, int n) {
    Layer& L = layers_[(size_t) il];
    // The layer's experts travel while its attention runs: the buffer is free until this layer's MoE needs it.
    prefetch_moe_layer(il, n);
    layer_head(L, il, n);
    if (!L.moe) return;
    if (batched(L, n)) {
        moe_rows(L, il, n);
    } else {
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        moe_shared(L, il, n);
        if (moe(L, il, n)) moe_add(n);
    }
    layer_tail(L, il, n);
}

// The tokens of a window of t that leave the recurrent state as it is after them: each but the last when there
// is a place for each, else as many as there are places, the first token among them and the others spread over
// the window.
unsigned Engine::snap_tokens(int t) const {
    return hyper::core::window_snap_bits(t, snap_places_);
}

// The recurrent layers are the only ones a wrong guess would spoil: every other layer's row of a position is

// written again when the position gets its real token.  So they leave the state as it was after tokens of the
// window (snap_, snap_tokens()), and keep() puts back the one after the last token that was right.
void Engine::window_fused(const int32_t* tokens, int t, float temperature, float top_p, float min_p, int top_k,
                          const float* uniforms) {
    fused_arm_ = true;
    fused_temp_ = temperature;
    fused_top_p_ = top_p;
    fused_min_p_ = min_p;
    fused_top_k_ = top_k;
    fused_uniforms_ = uniforms;
    window(tokens, t);
}

void Engine::window(const int32_t* tokens, int t) {
    if (t < 1 || t > opt_.window) throw std::logic_error("a window takes 1 to max_window() tokens");
    OnCard here(device_, split_);
    end_read();
    // The fused pick arms one window only (window_fused): consume it here whatever the path below takes,
    // so a split-card window can never inherit it.
    const bool fused = fused_arm_ && h_picks_ != nullptr && fused_uniforms_ != nullptr;
    const float fused_temp = fused_temp_, fused_top_p = fused_top_p_, fused_min_p = fused_min_p_;
    const int fused_top_k = fused_top_k_;
    const float* fused_uniforms = fused_uniforms_;
    fused_arm_ = false;
    fused_uniforms_ = nullptr;
    // the two ways are a choice only with experts on the CPU; a call that records launches says nothing of them
    const bool timed = t > 1 && !all_cached();
    const bool recorded = std::exchange(recorded_, false);
    // Under a freeze the way is the measured times', not the request's: a frozen answer's sums are the ones its
    // first token's way gives, whichever way that was.  An arch whose halves path is not exact says so
    // (window_halves()) and can never be forced into it; HYPER_WINDOW_HALVES=1 is the A/B for the arches
    // that allow the halves.  The arm's value is read, so "=0" is off (presence alone turned it on).
    const bool force_halves = halves_forced(window_halves());
    if (!window_halves() && !force_halves) halves_ = false;
    else if (timed && !freeze_experts_) halves_ = force_halves ? true : pick_way(t);
    const Clock::time_point t0 = Clock::now();
    windowed_ = true;
    snap_bits_ = snap_tokens(t);
    snap_at_ = snap_;
    // The guesses after the first token are not written tokens: the policy must see none of them, and the clock must
    // not move for them.  moe() captures the routing instead, and keep() feeds the rows it keeps, once.
    if (t >= 2 && policy_) {
        spec_hold_ = true;
        spec_capture_ = n_swap_ > 0;
        // The halves path shifts the rows so each half starts at row 0 again: moe() would record one half over the
        // other.  That path keeps its guesses unseen instead of mis-recording them.
        if (t > 1 && !all_cached() && halves_ && visits() == hi_ - lo_) spec_capture_ = false;
        spec_rows_ = t;
        spec_valid_ = false;
        const size_t need = layers_.size() * (size_t) std::max(opt_.window, t) * (size_t) n_used_;
        if (spec_ids_.size() < need) spec_ids_.assign(need, -1);
        else std::fill(spec_ids_.begin(), spec_ids_.begin() + (ptrdiff_t) (layers_.size() * (size_t) t * n_used_), -1);
        // Draft-fed expert preload.  The guesses after row 0 are future token-window inputs: the suffix that
        // ends at each guess is exactly what the token-window predictor keys on, so ask it now, before run()
        // routes the window, which said what followed that suffix the last time it was accepted.  The answer
        // lands in the guessed-row channel (predicted_), the same probation channel the captured next row
        // uses; the copies are asked HERE, at window entry, through the pool-ahead/prefetch path (the ask below
        // sets each swap's `ahead`, and the stage budget bounds how many probation copies may be in flight), so
        // they start beside this verify window instead of after keep().  It stores no table row: keep() is still
        // the only learner, and only for the rows it keeps, so a rejected draft's set merely fades
        // (fade_prediction) and can never teach a later window.
        // Bounded to one verify window: rows 1..t-1 (t <= opt_.window), each proposing what its own layer
        // table holds, so the set is at most (t-1) * layers * kPolicyLayerMax experts, never a deeper guess.
        // HYPER_EXPERT_PREFETCH=1 arms it, because that is the arm that gives a predicted copy the pool's
        // in-flight copy stream; unset keeps today's path byte for byte.
        if (prefetch_on_ && cache_gen_ >= 2 && pred_context_) {
            // Snapshot the guess channel, so the ask below names only the experts this verify window's drafts
            // introduce, not every prediction still decaying from an earlier window.
            std::vector<float>& before = ahead_before_scratch();
            const size_t np = policy_->size();
            before.resize(np);
            for (size_t i = 0; i < np; ++i) before[i] = policy_->predicted(i);
            policy_->context_begin(tokens, t);
            for (int row = 1; row < t; ++row) policy_->context_predict_row(row);
            // Ask the ahead copies HERE, at window entry, instead of leaving them for keep()'s follow().  The
            // predictions above enter the probation channel; the follower starts them beside this verify window,
            // and an expert the window routes is found in flight and claimed at its point of use (moe()).
            // The admission is the promo/follow economy: the probation byte budget first, then the ordinary
            // victim + swap_wins rule.  The entry itself is acquired grow-on-demand below, so no demand
            // reserve is kept for it.  The engine thread issues the ask and touches no CUDA; the follower
            // copies.  A freeze asks nothing, so a frozen answer still sees a cache that never changes.
            // Arm off, none of this is reached.
            //
            // A rejected draft's prediction fades by the existing rule; the copy, already paid for at admission,
            // simply lands as an ordinary cache entry.  Nothing here teaches a table: keep() is still the only
            // learner, and only for the rows it keeps.
            if (!freeze_experts_ && n_swap_ > 0) {
                bool asked = false;
                {
                    std::lock_guard<std::mutex> l(swap_m_);
                    const size_t ne = (size_t) n_expert_;
                    // i ascends layer-major (layer * n_expert_ + expert), the order the whole way runs its layers.
                    for (size_t x = 0; x < np; ++x) {
                        if (!(before[x] <= 0.f) || !(policy_->predicted(x) > 0.f)) continue;
                        const int il = (int) (x / ne), ex = (int) (x % ne);
                        if (il < 0 || il >= (int) layers_.size()) continue;
                        Layer& L = layers_[(size_t) il];
                        if (L.trade < 0 || (size_t) ex >= L.slot.size() || L.slot[(size_t) ex] != nullptr)
                            continue;   // a layer with no trade, or an expert already resident
                        if (coming_[x] != 0) continue;
                        const float b = (float) L.slot_bytes;
                        // Cheap refusal before the victim scan: skip a prediction that none of the three swap
                        // rules could admit even with a victim in hand - the probation budget is spent, the v1
                        // margin needs a history it lacks, the heat gate is off and the v2 expected-value rule
                        // has no measured costs yet.  Keeps an unaffordable window from paying a per-layer scan.
                        const bool stage_now = policy_->stage_candidate(x, b);
                        if (!stage_now && !policy_->worth_swap(x) && !policy_->heat_gate() &&
                            !(policy_->admission_v2() && policy_->admit_ready()))
                            continue;
                        // The least-rated resident this ask may give up: never one the pass protects, never one
                        // its own rhythm says is due again now, and never one this same window predicts.
                        int victim = -1;
                        double best = 0.0;
                        for (int o = 0; o < n_expert_; ++o) {
                            const size_t xo = (size_t) il * ne + (size_t) o;
                            if (L.slot[(size_t) o] == nullptr || coming_[xo] != 0) continue;
                            if (policy_->predicted(xo) > 0.f) continue;
                            if (policy_->is_protected(xo) || policy_->imminent(xo)) continue;
                            const double r = expert_rating(il, xo);
                            if (victim < 0 || r < best) {
                                victim = o;
                                best = r;
                            }
                        }
                        if (victim < 0) continue;
                        const size_t xo = (size_t) il * ne + (size_t) victim;
                        const float layer_best = best_il_.empty() ? 0.f : best_il_[(size_t) il];
                        bool probation = false;
                        if (!policy_->swap_wins(x, b, xo, b, layer_best, n_swap_)) {
                            // STAGE, exactly as follow() admits a prediction below the ordinary margin: while the
                            // probation byte budget has room and the victim is already below the warm line.
                            if (!stage_now) continue;
                            if (policy_->is_protected(xo)) continue;
                            if (policy_->warmth(xo, layer_best) > 0.f) continue;
                            probation = true;
                        }
                        Swap* s = swap_acquire_locked();   // grows when none is free; swap_m_ held above
                        if (probation) policy_->note_staged(x, b);
                        s->il = il;
                        s->e = ex;
                        uint8_t*& given = L.slot[(size_t) victim];
                        s->slot = given;
                        given = nullptr;
                        s->adds = false;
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
                        s->ahead = true;   // a prediction, so R04 may give its copy a pool entry of its own
                        s->sched_start = -1.0;
                        s->mapped = !pool_ || (x < kept_.size() && kept_[x] != 0);
                        policy_->note_evicted(xo);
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
                if (asked) sched_plan_swaps();
            }
        }
    }
    try {
        run(tokens, t);
    } catch (...) {
        windowed_ = false;
        snap_bits_ = 0;
        recorded_ = recorded_ || recorded;
        spec_hold_ = false;
        spec_capture_ = false;
        throw;
    }
    spec_hold_ = false;
    spec_capture_ = false;
    windowed_ = false;
    snap_bits_ = 0;
    std::copy(tokens, tokens + t, win_tok_);
    if (next_) {   // a card's way is timed by its own layers
        hand_on(pos_, t, pass_rows(t));
        if (timed && !recorded_ && !freeze_experts_) took_way(t, ms_since(t0));
        recorded_ = recorded_ || recorded;
        win_ = t;
        next_->window(tokens, t);
        return;
    }
    float* h = draft_ ? hn_ + n_embd_ : xn_;
    // HYPER_QWEN4_HEAD_CAPTURE=1 (exact 1, off by default; graphs.cpp capture_head): the one-row head as a graph
    // ending at wlogits_.  The eager three statements are the arm-off/refusal path, unchanged, and they run
    // whenever capture_head declines.  The logits D2H and its sync below stay outside either way.
    if (!capture_head(h, t)) {
        output_rows(0, t, h);
        lin(output_, h, wlogits_, t);
        finish_logits(wlogits_, t);
    }
    if (fused) {
        // The fused lane: the kernel picks each row on the card; t ids and t maxima cross the bus
        // instead of t vocab rows of floats.  The uniforms ride pinned host memory the kernel reads.
        std::memcpy(h_uniforms_, fused_uniforms, (size_t) t * sizeof(float));
        fused_pick_rows(wlogits_, t, n_vocab_, fused_temp, fused_top_p, fused_min_p, fused_top_k, h_uniforms_,
                        d_picks_, d_pick_max_, st_);
        ck(cudaMemcpyAsync(h_picks_, d_picks_, (size_t) t * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
           "fused picks");
        ck(cudaMemcpyAsync(h_pick_max_, d_pick_max_, (size_t) t * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "fused pick maxima");
    } else {
        ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) t * n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "logits");
    }
    ck(cudaStreamSynchronize(cs(st_)), "window");
    if (timed && !recorded_ && !freeze_experts_) took_way(t, ms_since(t0));
    recorded_ = recorded_ || recorded;
    win_ = t;
}

// How a window of t tokens goes through the layers: in halves, or its tokens together.  Each way is timed a few
// times, then the one that took less is taken.  The other still gets a window now and then: what each takes
// moves with the experts the cache holds and with what else the machine is doing.
bool Engine::pick_way(int t) {
    const Way& whole = way_[0][t];
    const Way& split = way_[1][t];
    if (split.n < kWayFirst || whole.n < kWayFirst) return split.n < whole.n;   // in turn, the whole way first
    const bool halves = split.ms < whole.ms;
    if (++way_calls_[t] < std::min(kWayAgain << way_backoff_[t], kWayAgainMost)) return halves;
    way_calls_[t] = 0;
    if ((kWayAgain << way_backoff_[t]) < kWayAgainMost) ++way_backoff_[t];
    return !halves;
}

void Engine::took_way(int t, double ms) {
    Way& w = way_[halves_ ? 1 : 0][t];
    const Way& other = way_[halves_ ? 0 : 1][t];
    const bool behind = other.n >= kWayFirst && w.ms > other.ms;
    w.ms = w.n < kWayFirst ? (w.ms * w.n + ms) / (w.n + 1) : w.ms + (behind ? kWayBehind : kWayWeight) * (ms - w.ms);
    ++w.n;
    if (behind && w.ms < other.ms) way_calls_[t] = way_backoff_[t] = 0;   // the other way is behind now
}

void Engine::keep(int n) {
    if (n < 1 || n > win_) throw std::logic_error("keep takes 1 to the window's tokens");
    note_pass_rows(win_, n);   // the pass's rows kept, for the adaptive window (one decision a pass)
    OnCard here(device_, split_);
    // The next card reads the window's rows again for the tokens it puts through its layers again: a right token's
    // row is the same, whatever came after it.
    if (n < win_) {
        // The state after the last right token, when that token left it.  Else the one of the last token before
        // it that did, and the right tokens after that one go through the layers again: they come out as they
        // did, and the state with them.
        const int from = hyper::core::window_keep_from(win_, n, snap_places_);   // the tokens the state is after
        const int slot = hyper::core::window_keep_slot(win_, n, snap_places_);
        if (slot < 0) throw std::logic_error("keep: the window left no snapshot to go back to");
        ck(cudaMemcpyAsync(state_, snap_ + size_t(slot) * rec_n_, rec_n_ * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)),
           "keep");
        if (from < n) {
            pos_ += from;
            // The right tokens go through the layers again only to restore the state: they were captured by the
            // window, and feeding them here too would teach the policy twice.
            spec_hold_ = true;
            spec_capture_ = false;
            try {
                run(win_tok_ + from, n - from);
            } catch (...) {
                spec_hold_ = false;
                spec_capture_ = false;
                pos_ -= from;
                throw;
            }
            spec_hold_ = false;
            spec_capture_ = false;
            pos_ -= from;
        }
    }
    if (draft_) draft_rows(win_tok_, ahead_pos_ == pos_ && win_tok_[0] == ahead_tok_ ? 1 : 0, n);
    // The rows the window kept, exactly once: each place of each MoE layer's routing, then the accepted count.  The
    // clock moves by the kept count even when no capture was made (the halves path), or a window would hold it still.
    // It moves in follow() below and not before, because only the kept tokens may age the cache.
    const bool speculative = spec_rows_ > 0;
    if (policy_ && spec_rows_ > 0) {
        if (spec_valid_) {
            for (size_t il = 0; il < layers_.size(); ++il) {
                if (!layers_[il].moe) continue;
                for (int r = 0; r < n; ++r)
                    for (int k = 0; k < n_used_; ++k) {
                        const size_t si = ((il * (size_t) spec_rows_ + (size_t) r) * (size_t) n_used_) + (size_t) k;
                        if (si >= spec_ids_.size()) continue;
                        const int32_t e = spec_ids_[si];
                        if (e < 0 || e >= n_expert_) continue;
                        const size_t x = il * (size_t) n_expert_ + (size_t) e;
                        policy_->observe(x);
                        policy_->mark_pass(x);
                        floor_note(bound_, (int) x);   // HYPER_EXPERT_FLOOR: the window's sequence keeps its set
                    }
            }
            // HYPER_EXPERT_CACHE=v2: the first row the window computed and did not keep is the position the next
            // token will take.  Its router top-k is already on the host (moe() wrote it there for free); the kept
            // rows above are evidence, so only this row is a prediction and nothing is counted twice.
            if (cache_gen_ >= 2 && n < spec_rows_) {
                for (size_t il = 0; il < layers_.size(); ++il) {
                    if (!layers_[il].moe) continue;
                    for (int k = 0; k < n_used_; ++k) {
                        const size_t si = ((il * (size_t) spec_rows_ + (size_t) n) * (size_t) n_used_) + (size_t) k;
                        if (si >= spec_ids_.size()) continue;
                        const int32_t e = spec_ids_[si];
                        if (e < 0 || e >= n_expert_) continue;
                        policy_->note_prediction(il * (size_t) n_expert_ + (size_t) e,
                                                 hyper::core::kPolicyGuessShare);
                    }
                }
            }
            // HYPER_EXPERT_CACHE=v2: the kept rows teach the two tables that need a row's full expert set.  The
            // cross-layer table takes a pair (previous MoE layer's expert, this layer's expert) from the capture;
            // the token-window table takes the layer's set under the window of ids ending at that kept token.
            if (cache_gen_ >= 2 && (pred_layer_ || pred_context_)) {
                if (pred_context_) policy_->context_begin(win_tok_, n);
                int ids[kMaxUsed];
                const int max_il = (int) layers_.size();
                for (int r = 0; r < n; ++r) {
                    int prev_il = -1;
                    int prev_ids[kMaxUsed];
                    int prev_n = 0;
                    for (int il = 0; il < max_il; ++il) {
                        if (!layers_[(size_t) il].moe) continue;
                        int m = 0;
                        for (int k = 0; k < n_used_ && m < hyper::core::kPolicyLayerMax; ++k) {
                            const size_t si =
                                ((size_t) il * (size_t) spec_rows_ + (size_t) r) * (size_t) n_used_ + (size_t) k;
                            const int32_t e = si < spec_ids_.size() ? spec_ids_[si] : -1;
                            if (e >= 0 && e < n_expert_) ids[m++] = (int) e;
                        }
                        if (pred_layer_ && prev_il >= 0)
                            policy_->layer_learn_pair(prev_il, prev_ids, prev_n, il, ids, m);
                        if (pred_context_) policy_->context_learn_row(il, r, ids, m);
                        for (int k = 0; k < m; ++k) prev_ids[k] = ids[k];
                        prev_n = m;
                        prev_il = il;
                    }
                }
            }
        }
        // The window's accepted ids enter the ring on every path, captured or not: the next pass's key must end on
        // the token this window actually accepted.
        if (cache_gen_ >= 2 && pred_context_) policy_->context_accept(win_tok_, n);
        spec_valid_ = false;
        spec_rows_ = 0;
    }
    // The guesses a window threw away did none of this: the clock slides once, by the kept tokens, and their
    // routing alone asks for a swap.  run()'s follow() returned early for the same reason.  The stream must be
    // quiet before follow() hands a slot the cache gave up to the follower thread, or a kernel the window or the
    // restore left reading it would see another expert's weights: HYPER_QWEN4_DECODE_EVENT_SYNC records that
    // point on an event here and follow() waits it at its first slot handover, so follow()'s host scan runs
    // under the tail instead of after it (the off arm drains here, as before).  Under a freeze follow() returns
    // before it asks, so no slot is handed over and the wait orders nothing either way.
    if (speculative) {
        if (!freeze_experts_) {
            if (qwen4::decode_event_sync_on())
                ck(cudaEventRecord(decode_event(&ev_prompt_, "keep"), cs(st_)), "keep");
            else
                ck(cudaStreamSynchronize(cs(st_)), "keep");
        }
        follow(n);
    }
    if (next_) next_->keep(n);
    pos_ += n;
    stats_.tokens += n;
    win_ = 0;
    win_check("keep");
}

// The draft block's input for n tokens: each token's embedding and the model's output for the token before it
// (h, a row a token), each normed, the two side by side through the block's projection.  Returns the block's
// residual, and leaves its normed attention input in xn_ and xq_.  r_ is free between the model's calls, and the
// block works in it: n rows of the two halves, then the residual.
//
// h_r_ is written once the card has read the last copy out of it (ev_hr_): read()'s draft turn calls this for one
// call after another without waiting for the card in between.
float* Engine::draft_input(const int32_t* tokens, int64_t row, const float* h, int n) {
    const size_t e = (size_t) n_embd_, rows = (size_t) n;
    // read()'s draft turn calls this for one call after another without waiting for the card: the copy of the call
    // before may still be reading h_r_, so the host waits for it before writing the next call's rows
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
    }
    for (int t = 0; t < n; ++t) input(tokens[t], row + t, h_r_ + (size_t) t * e);
    if (n < kStageRows) copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
    else ck(cudaMemcpyAsync(cur_, h_r_, rows * e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    rms_norm(cur_, fp(d_enorm_), r_, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    rms_norm(h, fp(d_hnorm_), r_ + e, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    float* x = r_ + 2 * rows * e;
    lin(d_proj_, r_, x, n);
    rms_norm(x, fp(layers_[(size_t) n_layer_].attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    return x;
}

// The rows the draft block's attention keeps for tokens [first, n) of a call that has run: token i is at pos() + i,
// and hn_'s row i is the model's output for the token before it.  A row is all a later guess reads of a token, so
// the rest of the block is not computed for it.  Then the call's last output is the one the next token pairs with.
void Engine::draft_rows(const int32_t* tokens, int first, int n) {
    const size_t e = (size_t) n_embd_;
    if (block_layer_ && first < n) {
        draft_input(tokens + first, pos_ + first, hn_ + (size_t) first * e, n - first);
        block_rows(pos_ + first, n - first);
    }
    copy2(hn_ + (size_t) n * e, hn_, n_embd_, nullptr, nullptr, 0, st_);
    ahead_pos_ = -1;
}

// One token through the draft block, at pos() + i.  The first token's row is then what draft_rows() would leave
// for it, and eval() and keep() skip it; the rows of the guesses after it are written again when the positions get
// their real tokens.
void Engine::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;   // the block's output, which stands in for the model's from the second guess on
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);
    block_attend(pos_ + i, 1);
    axpy(ao_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    moe_router(L, 1);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, 1);
    tok_ = nullptr;   // a guess's row has no token of the sequence
    if (moe(L, n_layer_, 1)) moe_add(1);
    axpy(fo_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    Qwen4::output_head(*this, head, own, logits_, 1, true);
    finish_logits(logits_, 1);
}

// The model's own guesses at what follows `token`, a block at once (block_mask()): the token at pos() and masks
// after it to the window's end, through every layer together and seeing each other, and each mask's own row of
// the output picks the token at its place.  The block changes no recurrent state; the rows it leaves in the
// attention caches are the window's places, which the window writes again.
void Engine::guess_block(int32_t token) {
    const int n = (int) std::min<int64_t>(opt_.window, opt_.max_context - pos_);
    block_n_ = 0;
    if (n < 2) return;
    int32_t tokens[8];
    tokens[0] = token;
    std::fill(tokens + 1, tokens + n, (int32_t) block_mask());
    block_pass_ = true;
    spec_hold_ = true;   // a block of guesses: block_pass_ stops the observation, this stops the clock
    spec_capture_ = false;
    try {
        run(tokens, n);
    } catch (...) {
        block_pass_ = false;
        spec_hold_ = false;
        throw;
    }
    block_pass_ = false;
    spec_hold_ = false;
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    output_rows(1, n - 1, xn_);
    Qwen4::output_head(*this, head, xn_, wlogits_, n - 1, true);
    finish_logits(wlogits_, n - 1);
    for (int r = 0; r < n - 1; ++r)
        qwen4::mtp_draft_pick(wlogits_ + (size_t) r * head.n_out, head.n_out, opt_.mtp_temperature, opt_.mtp_top_p,
                              opt_.mtp_min_p, reinterpret_cast<qwen4::MtpDraftPick*>(h_block_ + r), st_);
    ck(cudaStreamSynchronize(cs(st_)), "draft");
    block_n_ = n - 1;
}

int32_t Engine::draft(int32_t token, int i, float* prob) {
    if (next_) return next_->draft(token, i, prob);   // the last card has the draft block
    OnCard here(device_, split_);
    if (!draft_ && !block_guess_) throw std::logic_error("draft: this model has no block that guesses ahead");
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    if (i < 0 || pos_ + i >= opt_.max_context) throw std::logic_error("draft: the position is outside the context");
    if (block_guess_) {
        if (i == 0) guess_block(token);
        *prob = i < block_n_ ? h_block_[i].prob : 0.f;
        return i < block_n_ ? h_block_[i].token : 0;
    }
    cover(pos_ + i + 1);
    // Two full drains a guess: this one, and the one after likeliest() that puts the guess on the host.  This one
    // is cover()'s: cover() maps the attention caches' rows at a kKvGrow boundary and may shrink the expert cache
    // for the VRAM, and a cache may not map or shrink under work in flight.  The verify pass that built the window
    // already called cover(pos + n), so during the draft chain cover() usually has nothing to map and nothing to
    // shrink; then the drain orders nothing and may be skipped.  HYPER_QWEN4_DRAFT_SYNC=1 arms that skip; a cover()
    // that moved something, or any read in flight, still drains.  Unset is the one-drain-a-guess path.
    if (!draft_pre_drain_skippable(draft_sync_guard_, cover_moved_, read_active_))
        ck(cudaStreamSynchronize(cs(st_)), "draft");
    draft_step(token, i);
    // The guess and its probability are found on the card, with the drafter's own temperature, top-p and min-p.  A
    // vocabulary's softmax on the host takes up to 2 ms where the block is unsure, four times what the block takes.
    qwen4::mtp_draft_pick(logits_, draft_rows(), opt_.mtp_temperature, opt_.mtp_top_p, opt_.mtp_min_p,
                          reinterpret_cast<qwen4::MtpDraftPick*>(h_guess_), st_);
    ck(cudaStreamSynchronize(cs(st_)), "draft");
    if (i == 0) {
        ahead_pos_ = pos_;
        ahead_tok_ = token;
    }
    *prob = h_guess_->prob;
    return h_guess_->token;
}

}  // namespace hyper
