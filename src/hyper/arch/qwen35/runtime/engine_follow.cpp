// src/hyper/arch/qwen35/runtime/engine_follow.cpp - the expert-cache follower: the swap thread,
// claim/wait, follow() and the read folds, extracted from engine.cpp (QW-22b).  No behaviour
// change: same code, same order, its own translation unit.
#include "engine.hpp"
#include "engine_constants.hpp"
#include "env_policy.hpp"
#include "halves_policy.hpp"
#include "dev_instruments.hpp"   // QW-15: HYPER_DEV_INSTRUMENTS gate for the dev instruments
#include "experts/stage_copy.hpp"
#include "experts/stage_plan.hpp"

#include "vision/vision_registry.hpp"
#include "kernels/mmq.hpp"
#include "kernels/mmq_gate.hpp"
#include "model/metadata_gates.hpp"
#include "qwen35.hpp"
#include "runtime.hpp"
#include "kernels/kernels.hpp"
#include "core/batch_rows.hpp"
#include "core/family_split.hpp"
#include "core/hold_quota.hpp"
#include "core/tail_policy.hpp"
#include "core/window_budget.hpp"
#include "kernels/native_mmvq.hpp"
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

// The file may have to be read for it, which is why this is not the engine's thread.  Two buffers take turns: an
// expert is copied into one while the other uploads, and the upload is the quicker of the two.  (A buffer for
// each of the 64 uploads that may be asked at once held 515 MiB of RAM.)
//
// R04: under HYPER_EXPERT_PREFETCH=1 a copy takes a pool entry of its own - a pinned buffer, a copy stream and an
// event - so several copies are in flight at once and one slow copy does not hold the others up.  The entry is held
// until the engine claims the slot (claim_swap()).  A full pool, or a key already in flight, falls back to the two
// rotating buffers: the pool is an accelerator, never a reason to stop the follower.
// HYPER_QWEN35_ROUTER_LANES: the follower as dispatcher only.  It takes asked swaps in ask order and
// hands each to its source's lane queue (RAM when the copy comes from a pool_ slot, NVMe otherwise),
// then immediately takes the next.  It never waits on a read or an upload: the lanes are self-driving
// pipelines (lane_loop) that read into round-robin pinned buffers and issue their own uploads, so
// copies flow continuously at bandwidth while asks pend - reads and uploads of successive experts
// overlap on each lane, and the two lanes overlap each other.
void Engine::follow_loop_lanes() {
    cudaSetDevice(device_);
    std::unique_lock<std::mutex> lk(swap_m_);
    for (;;) {
        Swap* s = nullptr;
        swap_cv_.wait(lk, [&] {
            for (int scanned = 0; scanned < n_swap_ && !s; ++scanned) {
                if (swap_[(size_t) dispatch_cursor_].at.load() == Swap::kAsked) s = &swap_[(size_t) dispatch_cursor_];
                dispatch_cursor_ = (dispatch_cursor_ + 1) % n_swap_;
            }
            return swap_quit_ || s;
        });
        if (swap_quit_) return;
        const int lane = s->from >= 0 ? 0 : 1;   // 0 RAM, 1 NVMe (source chosen at ask time)
        lane_queue_[lane].push_back(s);
        lane_cv_[lane].notify_one();
        // Record the guard here, on the compute stream's tail: any lane upload issued after this waits
        // the compute work queued so far - which is what makes overwriting a handed-over slot safe.
        (void) cudaEventRecord((cudaEvent_t) ev_swap_guard_, cs(st_));
    }
}

void Engine::follow_loop() {
    if (lanes_on_) { follow_loop_lanes(); return; }
    cudaSetDevice(device_);   // a thread starts on card 0
    std::unique_lock<std::mutex> lk(swap_m_);
    for (int b = 0;; b = (b + 1) % kSwapPins) {
        Swap* s = nullptr;
        swap_cv_.wait(lk, [&] {
            for (int scanned = 0; scanned < n_swap_ && !s; ++scanned) {
                if (swap_[(size_t) dispatch_cursor_].at.load() == Swap::kAsked) s = &swap_[(size_t) dispatch_cursor_];
                dispatch_cursor_ = (dispatch_cursor_ + 1) % n_swap_;
            }
            return swap_quit_ || s;
        });
        if (swap_quit_) return;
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
        // Qwen3.6's cache kept up with an answer after a 32K prompt so much more slowly that the CPU computed 14%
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
        cudaError_t err = cudaEventSynchronize(left);   // h's last upload has left it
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
            // The slot-overwrite guard, as the lane path waits it (lane_loop): a slot handed over by follow()
            // is overwritten only after the compute work queued before the hand-over has finished reading it.
            // keep()/keep_step() record the guard on st_ instead of syncing the host stream, so this wait is
            // what orders the overwrite - in stream, not on the host thread.
            if (err == cudaSuccess && ev_swap_guard_)
                err = cudaStreamWaitEvent(cp, (cudaEvent_t) ev_swap_guard_, 0);
            if (err == cudaSuccess)
                err = cudaMemcpyAsync(s->slot, h, gu2 + L.d_bytes, cudaMemcpyHostToDevice, cp);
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
            swap_error_ = cudaGetErrorString(err);
            return;
        }
        s->at.store(Swap::kSent);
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
    if (swap_of_.size() == (size_t) layers_.size() * ne) swap_of_[(size_t) s.il * ne + (size_t) s.e] = nullptr;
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
            pool_size_of_[(size_t) g / ne] == pool_size_of_[(size_t) s.il]) {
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

// R04: the copy on its way for (layer, expert), or nullptr.  Only a copy that has been sent (kSent) can be waited on;
// a kAsked one has no event recorded yet and is still the follower's.
Engine::Swap* Engine::in_flight_swap(int il, int e) {
    // O(1) through the index (engine-thread state: binds and claims both happen here).  The swap's own
    // state stays the authority - only a kSent copy can be waited on, exactly as the scan found.
    if (swap_of_.empty()) return nullptr;
    const size_t xi = (size_t) il * (size_t) n_expert_ + (size_t) e;
    if (xi >= swap_of_.size()) return nullptr;
    Swap* s = swap_of_[xi];
    return (s && s->at.load() == Swap::kSent) ? s : nullptr;
}

// R04: wait on the copy's event where the expert's weights are read, never earlier.  The wait is on the card's own
// stream, so it costs nothing when the copy has already landed.  The trace's wait is measured with two CUDA events
// around it, never a CPU clock, and only when HYPER_EXPERT_TRACE=1: the flag-off path records no event.
void Engine::wait_and_claim(Swap& s) {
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
    const size_t ne = (size_t) n_expert_;
    int n_free = 0;
    // Arrival claims, budgeted: cudaEventQuery is a driver call (~1-2 us), and at the derived (uncapped)
    // bound hundreds of copies can be in flight - querying every one every token was milliseconds of
    // driver time on the engine thread.  At most 64 queries a call, rotating from claim_cursor_; the
    // point-of-use claim in moe() stays instant, so only follow()'s own trade pacing sees the delay
    // (n_free undercounts arrived-but-unqueried slots for a few tokens at saturation).  The at loads
    // cover every slot once either way, so n_free stays exact for what was claimed or still free.
    int queries = 0;
    int resume_at = -1;   // the first kSent the budget skipped: next call's claim window starts there
    for (int scanned = 0; scanned < n_swap_; ++scanned) {
        const int j = (claim_cursor_ + scanned) % n_swap_;
        Swap& s = swap_[(size_t) j];
        const int at = s.at.load();
        if (at == Swap::kSent) {
            if (queries < 64) {
                ++queries;
                const cudaError_t arrived = cudaEventQuery(s.done);
                if (arrived == cudaErrorNotReady) continue;
                ck(arrived, "expert upload");
                claim_swap(s);
            } else if (resume_at < 0) {
                resume_at = j;
            }
        }
        n_free += s.at.load() == Swap::kFree;
    }
    if (resume_at >= 0) claim_cursor_ = resume_at;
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
    recent_pending_ *= keep;   // lazy: one multiply per token, no O(experts) sweep.  fold_recent() applies it
                               // where recent_ is read wholesale (the ranking loop below, refresh_scores).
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
    // The classic path (policy_ null) shared that rebuild with the partner table below: full only on the deep
    // cadence, never per token.  (Was `deep || policy_ == nullptr`: a full layers*experts scan every token on
    // the no-policy path, for normalizers that only move on the half-life the partner table already keeps.)
    refresh_scores(deep);
    // The partner bonus and the guard threshold, once a half-life, never per token.  Not gated on policy_:
    // the classic path reads partner_ in expert_rating() and used_thresh_ in the admission, so both must
    // keep moving when --expert-policy classical leaves policy_ null.
    if (deep) refresh_partners();
    live_at_ += (size_t) written;
    if (live_at_ >= (size_t) kLiveEvery) {
        live_at_ = 0;
        write_live_heat();   // the lab's Heat Map: the cache as it is now
    }
    const auto from_pool = [&](Swap& s) {   // the slot follow_loop() copies s from, held until s arrives
        s.from = -1;
        if (!pool_) return;
        const int32_t v = pool_of_[(size_t) s.il * ne + (size_t) s.e];
        if (v < 0 || pool_state_[(size_t) v].load(std::memory_order_acquire) != 0) return;
        s.from = v;
        ++pool_pin_[(size_t) v];
    };
    // The empty slots grow_cache() left to the uploads go first.
    bool asked = false;
    for (int scanned = 0; scanned < n_swap_ && !refill_.empty(); ++scanned) {
        Swap& s = swap_[(size_t) swap_cursor_];
        swap_cursor_ = (swap_cursor_ + 1) % n_swap_;
        if (s.at.load() != Swap::kFree) continue;
        const Refill r = refill_.back();
        refill_.pop_back();
        s.il = r.il;
        s.e = r.e;
        s.slot = r.slot;
        s.adds = true;
        from_pool(s);
        s.mapped = !pool_ || kept_[(size_t) s.il * ne + (size_t) s.e];
        s.takes = -1;
        s.ahead = false;   // a refill of an empty slot is not a prediction
        const size_t xi = (size_t) s.il * ne + (size_t) s.e;
        if (xi < swap_of_.size()) swap_of_[xi] = &s;   // the in-flight index (cleared at claim)
        s.at.store(Swap::kAsked);
        asked = true;
        --n_free;
    }
    if (n_free == 0) {
        if (asked) {
            { std::lock_guard<std::mutex> l(swap_m_); }
            swap_cv_.notify_one();
        }
        return;
    }

    // One pass over the experts lists, for each slot size, the ones that may come in, the most used first, and
    // the cached ones that may go, the least used first: as many of each as uploads are free, which is all the
    // pairs below can take.  A pass for every upload was 0.6 ms of a window.  The lazy decay folds here, the
    // one place recent_ is read wholesale per token; quiet tokens never reach this (n_free == 0 returned above).
    fold_recent();
    const size_t most = (size_t) n_free;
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
    // HYPER_QWEN35_HEAT_EVICT: the out list is the heat law's order - coldest (fewest session picks, oldest
    // last-fire) first.  The list is still bounded to `most`, so the coldest resident of each size class leads.
    const bool heat_law = qwen35_heat_evict_arm() && !heat_.empty();
    const auto less_heat = [this, ne](const Pick& a, const Pick& b) {
        return heat_.colder((size_t) a.il * ne + (size_t) a.e, (size_t) b.il * ne + (size_t) b.e);
    };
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
                // a re-rank leaves a slot alone until it has been idle for one cadence, so a swap does not bounce.
                // Under the heat law the ranking is the guard (a never-picked resident is coldest at any slot
                // age), so the age gate does not apply - it would only starve the trades the law asks for.
                if (heat_law || !rerank || age_.empty() || age_[i] >= every) {
                    if (heat_law) {
                        const Pick cand{il, e, r, p, rv};
                        if (!(out[most - 1].il >= 0 && !less_heat(cand, out[most - 1]))) {
                            size_t at = most - 1;
                            for (; at > 0 && (out[at - 1].il < 0 || less_heat(cand, out[at - 1])); --at)
                                out[at] = out[at - 1];
                            out[at] = cand;
                        }
                    } else {
                        put(out, {il, e, r, p, rv}, less);
                    }
                }
            } else if (!coming_[i] && (heat_law ? heat_.use(i) > 0 : (rerank ? r > 0.f : r >= kSwapMin))) {
                // Under the heat law an expert that was picked this session is a candidate - the ranking,
                // not a decayed-recent floor, decides.  (recent_ is a rating-era term; heat counts picks.)
                put(in, {il, e, r, p, rv}, more);
            }
        }
    }

    // An upload goes to the size whose next pair gains most.  A cached expert that has given its slot is no
    // candidate to come in: it was used no more than the cached ones left.
    trade_at_.assign((size_t) n_trade_, 0);
    const int cap = rerank ? std::min(n_free, kReRankMax) : n_free;
    int taken = 0;
    for (; n_free > 0 && taken < cap; --n_free) {
        int best = -1;
        double gain = 0.0;
        bool best_probation = false;
        for (int c = 0; c < n_trade_; ++c) {
            const size_t k = (size_t) c * most + trade_at_[(size_t) c];
            const Pick& in = in_[k];
            const Pick& out = out_[k];
            // The rating>0 test is the classic admission's; under the heat law a zero-rating candidate can
            // still win by the ranking (cold start: every rating is ~0 while counts already differ).
            if (in.il < 0 || out.il < 0 || (!heat_law && in.rating <= 0.0)) continue;
            // A burst of one or two picks does not evict a workhorse: the absolute floor the
            // admission had before the rating rewrite.  read() calls follow(0), so this cannot move prefill.
            // Under the heat law the ranking test below is the admission; the floor is a rating-era guard.
            if (!heat_law && in.recent < kSwapMin) continue;
            const size_t oi = (size_t) out.il * ne + (size_t) out.e;
            bool probation = false;
            if (heat_law) {
                // The heat law admits by the ranking itself: in wins only when it is not colder than the coldest
                // resident offered.  No margin, no percentile guard - the count is the whole law (blueprint §5).
                // First: the main system is one ranking, so the policy below never overrides it while heat is on.
                // Anti-churn: a tie (equal count, equal-or-older last-fire) is not a win - swapping equals
                // burns a full copy each way and the two experts can ping-pong forever; in must be strictly
                // warmer in (count, last-fire) order, which a just-picked candidate almost always is.
                const size_t ii = (size_t) in.il * ne + (size_t) in.e;
                if (heat_.colder(ii, oi)) continue;
                if (!heat_.colder(oi, ii) &&
                    heat_.use(ii) == heat_.use(oi) && heat_.last_fire(ii) <= heat_.last_fire(oi))
                    continue;
            } else if (policy_) {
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
        Swap* s = nullptr;
        for (int scanned = 0; scanned < n_swap_ && !s; ++scanned) {
            if (swap_[(size_t) swap_cursor_].at.load() == Swap::kFree) s = &swap_[(size_t) swap_cursor_];
            swap_cursor_ = (swap_cursor_ + 1) % n_swap_;
        }
        if (!s) break;   // n_free said one was free; the scan is the proof - never dereference a miss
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
        if (xi < swap_of_.size()) swap_of_[xi] = s;   // the in-flight index (cleared at claim)
        s->at.store(Swap::kAsked);
        asked = true;
    }
    if (asked) {
        { std::lock_guard<std::mutex> l(swap_m_); }
        swap_cv_.notify_one();
    }
}

// HYPER_QWEN35_ROUTER_CACHE: one demand copy asked at pick time (moe()'s pre-pass), into the coldest resident's
// slot of the same size class.  No lease, no TTL: the heat law is the whole ranking (blueprint §5).  The slot
// handover is follow()'s own discipline - fields written before the kAsked store, the victim's slot nulled at
// ask time, coming_ set so a second pick of the same expert asks nothing.  The follower (or its lanes) copies;
// moe() waits at the point of use (wait_and_claim), exactly as a predicted copy is waited on today.
bool Engine::router_cache_ask(int il, int e) {
    if (!router_cache_on() || il < 0 || il >= (int) layers_.size() || e < 0 || e >= n_expert_) return false;
    const size_t ne = (size_t) n_expert_;
    const size_t xi = (size_t) il * ne + (size_t) e;
    if (coming_.empty() || xi >= coming_.size()) return false;
    if (layers_[(size_t) il].slot[(size_t) e] || coming_[xi]) return false;   // resident, or already coming
    if (in_flight_swap(il, e)) return true;                                    // a copy is already on its way
    // The victim: the coldest resident of the same trade size whose slot is free to hand over - not coming, not
    // in flight, and (heat arm on) ranked by the heat law; the classic rating otherwise.
    const bool heat_law = qwen35_heat_evict_arm() && !heat_.empty();
    int victim_il = -1, victim_e = -1;
    double victim_rating = 0.0;
    {
        std::lock_guard<std::mutex> l(swap_m_);
        Swap* s = nullptr;
        for (int scanned = 0; scanned < n_swap_ && !s; ++scanned) {
            if (swap_[(size_t) swap_cursor_].at.load() == Swap::kFree) s = &swap_[(size_t) swap_cursor_];
            swap_cursor_ = (swap_cursor_ + 1) % n_swap_;
        }
        if (!s) { ++stats_.router_ask_refused; return false; }   // every upload is busy: the pick is served as today
        // Coldest resident of the same trade size.  Same layer first: its residents are the natural victims
        // and the scan stays inside one layer (the common case - a layer with any eligible resident never
        // widens).  Only a layer with nothing eligible widens to the other same-trade layers.  This bounds
        // the pick-time scan to one layer of 256 in the common case instead of the whole cache.
        const auto consider = [&](int vl, int ve) {
            const size_t vi = (size_t) vl * ne + (size_t) ve;
            if (heat_law) {
                if (victim_il < 0 || heat_.colder(vi, (size_t) victim_il * ne + (size_t) victim_e)) {
                    victim_il = vl;
                    victim_e = ve;
                }
            } else {
                const double rv = expert_rating(vl, vi);
                if (victim_il < 0 || rv < victim_rating) {
                    victim_il = vl;
                    victim_e = ve;
                    victim_rating = rv;
                }
            }
        };
        const auto scan_layer = [&](int vl) {
            const Layer& VL = layers_[(size_t) vl];
            for (int ve = 0; ve < n_expert_; ++ve) {
                if (!VL.slot[(size_t) ve]) continue;
                const size_t vi = (size_t) vl * ne + (size_t) ve;
                if (coming_[vi] || in_flight_swap(vl, ve)) continue;
                consider(vl, ve);
            }
        };
        scan_layer(il);
        if (victim_il < 0) {
            for (int vl = 0; vl < (int) layers_.size(); ++vl) {
                if (vl == il) continue;
                const Layer& VL = layers_[(size_t) vl];
                if (VL.trade != layers_[(size_t) il].trade || VL.trade < 0) continue;
                scan_layer(vl);
            }
        }
        if (victim_il < 0) { ++stats_.router_ask_refused; return false; }   // no resident to give up: served as today
        const size_t xo = (size_t) victim_il * ne + (size_t) victim_e;
        uint8_t*& given = layers_[(size_t) victim_il].slot[(size_t) victim_e];
        s->il = il;
        s->e = e;
        s->slot = given;
        given = nullptr;
        staged_il_ = -1;
        coming_[xi] = 1;
        if (policy_) policy_->note_evicted(xo);
        // Source by residency at ask time (blueprint §7): a ready pool_ copy rides the RAM lane, else NVMe.
        s->from = -1;
        if (pool_) {
            const int32_t v = pool_of_[xi];
            if (v >= 0 && pool_state_[(size_t) v].load(std::memory_order_acquire) == 0) {
                s->from = v;
                ++pool_pin_[(size_t) v];
            }
        }
        s->mapped = !pool_ || kept_[xi];
        s->takes = -1;
        s->gets = -1;
        s->ahead = prefetch_on_;   // a demand copy at pick time may take a pool entry like a predicted one
        if (pool_ && s->from >= 0 && !kept_[xo]) s->gets = (int64_t) xo;
        if (pool_ && kept_[xi]) {
            kept_[xi] = 0;
            kept_[xo] = 1;
            s->takes = (int64_t) xo;
        }
        if (xi < swap_of_.size()) swap_of_[xi] = s;   // the in-flight index (cleared at claim)
        s->at.store(Swap::kAsked);
    }
    swap_cv_.notify_one();
    if (cpu_prewarm_on()) cpu_prewarm_touch(il, e);
    return true;
}

// HYPER_QWEN35_CPU_PREWARM: queue one expert's page touch.  Called from router_cache_ask, before the store
// above would be visible to a lane - here just after it, which is the same handover: the touch thread faults
// the mapped copy's pages while the lane reads the first bytes.  Bounded queue, deduped beside coming_.
void Engine::cpu_prewarm_touch(int il, int e) {
    if (layers_[(size_t) il].slot[(size_t) e]) return;
    const size_t xi = (size_t) il * (size_t) n_expert_ + (size_t) e;
    if (xi >= prewarm_state_.size() || prewarm_state_[xi]) return;
    {
        std::lock_guard<std::mutex> l(prewarm_m_);
        if (prewarm_q_.size() >= 64) return;   // refuse-new: the copy still happens, just unfaulted
        prewarm_q_.push_back({il, e});
        prewarm_state_[xi] = 1;
    }
    prewarm_cv_.notify_one();
}

void Engine::cpu_prewarm_loop() {
    cudaSetDevice(device_);
    std::unique_lock<std::mutex> lk(prewarm_m_);
    for (;;) {
        prewarm_cv_.wait(lk, [&] { return prewarm_stop_ || !prewarm_q_.empty(); });
        if (prewarm_stop_ && prewarm_q_.empty()) return;
        const CpuPrewarmJob job = prewarm_q_.front();
        prewarm_q_.pop_front();
        lk.unlock();
        // Touching the mapped expert's pages faults them into the working set ahead of the lane's memcpy.
        const Layer& L = layers_[(size_t) job.il];
        const size_t e = (size_t) job.e;
        volatile uint8_t sink = 0;
        const uint8_t* base = L.exp_gate + e * L.gu_stride;
        const size_t bytes = (L.gu2() + L.d_bytes + 4095) / 4096 * 4096;
        for (size_t off = 0; off < bytes; off += 4096) sink ^= base[off];
        (void) sink;
        lk.lock();
        const size_t xi = (size_t) job.il * (size_t) n_expert_ + (size_t) job.e;
        if (xi < prewarm_state_.size()) prewarm_state_[xi] = 0;
    }
}

// HYPER_QWEN35_ROUTER_LANES: one self-driving lane.  It drains its queue without ever waiting on the
// dispatcher: pop an ask, wait the round-robin buffer's free event, read the source into the buffer,
// issue the upload on the lane's own stream (guard waited first - the compute stream's earlier work on
// the handed-over slot), record done + buffer events, drop/touch pages, count, mark sent, and take the
// next ask.  With kLanePins buffers, read(N+1) starts the moment upload(N) is issued and overlaps it;
// the buffer-free wait only bites when the pipeline is kLanePins deep - i.e. at full bandwidth.
void Engine::lane_loop(int lane) {
    cudaSetDevice(device_);
    const cudaStream_t cp = cs(lane_st_[lane]);
    int buf = 0;
    std::unique_lock<std::mutex> lk(swap_m_);
    for (;;) {
        lane_cv_[lane].wait(lk, [&] { return swap_quit_ || !lane_queue_[lane].empty(); });
        if (swap_quit_ && lane_queue_[lane].empty()) return;
        Swap* s = lane_queue_[lane].front();
        lane_queue_[lane].pop_front();
        const int32_t from = s->from;
        const bool mapped = s->mapped;
        const int il = s->il, e = s->e;
        const int64_t takes = s->takes;
        const bool refill = s->adds;
        lk.unlock();
        const Layer& L = layers_[(size_t) il];
        uint8_t* const h = lane_pin_[lane][buf];
        const cudaEvent_t left = (cudaEvent_t) lane_ev_[lane][buf];
        buf = (buf + 1) % kLanePins;
        cudaError_t err = cudaEventSynchronize(left);   // this buffer's last upload has left it
        if (err == cudaSuccess) {
            const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n) {
                if (mapped || !read_file(dst, src, n)) std::memcpy(dst, src, n);
            };
            if (from >= 0) {
                std::memcpy(h, pool_at((size_t) from), L.gu2() + L.d_bytes);
            } else {
                get(h, L.exp_gate + (size_t) e * L.gu_stride, L.gu_bytes);
                get(h + L.gu_bytes, L.exp_up + (size_t) e * L.u_stride, L.u_bytes);
                get(h + L.gu2(), L.exp_down + (size_t) e * L.d_bytes, L.d_bytes);
            }
            err = cudaStreamWaitEvent(cp, (cudaEvent_t) ev_swap_guard_, 0);
            if (err == cudaSuccess)
                err = cudaMemcpyAsync(s->slot, h, L.gu2() + L.d_bytes, cudaMemcpyHostToDevice, cp);
        }
        if (err == cudaSuccess && cache_gen_ >= 2) {
            if (!refill) trace_swaps_in_.fetch_add(1, std::memory_order_relaxed);
            trace_copy_bytes_.fetch_add((std::uint64_t) (L.gu2() + L.d_bytes), std::memory_order_relaxed);
        }
        if (err == cudaSuccess && takes >= 0) {
            const Layer& T = layers_[(size_t) takes / (size_t) n_expert_];
            const int te = (int) (takes % n_expert_);
            std::vector<PoolJob> jobs;
            const auto as = [&](int32_t k) {
                return [&jobs, k](const uint8_t* p, size_t n) { jobs.push_back({nullptr, p, n, k}); };
            };
            expert_bytes(L, e, e + 1, as(kDrop));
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
            swap_error_ = cudaGetErrorString(err);
            return;
        }
        if (lane == 0) ++stats_.router_ram_copies;
        else ++stats_.router_nvme_copies;
        s->at.store(Swap::kSent);
    }
}

// Phase 2: a completed read's routed experts, folded as if its n tokens had been written.  recent_ decays over the
// read first, then the counts go on top; then follow(0) takes the arrivals the read's own uploads left.  Never called
// while the read runs, so no slot moves inside its layer loop (the 3% the old note measured).
// The grouped read feeds the policy here, once; the non-grouped branch feeds it through moe()/moe_card(), so no read is counted twice.
void Engine::fold_read(int64_t n) {
    read_active_ = false;
    if (!read_use_.empty()) {
        if (policy_) policy_->advance(n);
        const float keep = std::exp2(-(float) n / (float) swap_half_);
        const size_t m = std::min(read_use_.size(), recent_.size());
        for (size_t i = 0; i < m; ++i) {
            const uint32_t c = read_use_[i];
            recent_[i] = recent_[i] * keep + (float) c;
            read_use_[i] = 0;
            if (policy_ && c) policy_->observe(i, (int) c);
        }
        if (read_use_.size() > m) std::fill(read_use_.begin(), read_use_.end(), 0u);
    }
    if (n >= 1024) {                 // a prompt of a batch or more: the workload is new
        workload_changed_ = true;
        if (policy_) policy_->note_workload_shift();
    }
    if (n_swap_ > 0) follow(0);
}

// HYPER_CARD_ROUTING: the routed experts moe_card() copied back, folded at the call boundary once.  The stream sync
// at the top of run()/step() has already ordered every copy, so nothing waits here.  One observe per (layer, place,
// row).  The call that produced the copy already moved the clock through follow(n); moving it again here would count
// the same tokens twice.
void Engine::fold_card_ids() {
    const bool heat = qwen35_heat_evict_arm();
    if ((!policy_ && !heat) || card_pending_ <= 0 || !h_card_ids_) return;
    const int rows = card_pending_;
    card_pending_ = 0;
    const size_t cap = (size_t) kStageRows * (size_t) n_used_;
    const size_t nl = std::min(layers_.size(), (size_t) n_layer_);
    for (size_t il = 0; il < nl; ++il) {
        if (!layers_[il].moe) continue;
        for (int row = 0; row < rows; ++row)
            for (int k = 0; k < n_used_; ++k) {
                const int32_t e = h_card_ids_[il * cap + (size_t) row * (size_t) n_used_ + (size_t) k];
                if (e < 0 || e >= n_expert_) continue;
                // The card-routed path's heat site: moe_card() leaves no host routing to count at, so the
                // copied-back ids are counted here, once, at the call boundary - one pick, one count, the
                // same rule as moe()'s.  stamp answer_written_ of the producing call (already advanced).
                if (heat) heat_.note_pick(il * (size_t) n_expert_ + (size_t) e, answer_written_);
                if (policy_) policy_->observe(il * (size_t) n_expert_ + (size_t) e);
            }
    }
}

}  // namespace hyper
