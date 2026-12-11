// src/hyper/arch/qwen35/runtime/engine_vram.cpp - the VRAM budget cluster: the expert cache's
// reserve, the phase swaps, the staging buffer's width and the cache's growth (extracted from
// engine.cpp, QW-22c).  No behaviour change: same code, same order, its own translation unit.
#include "engine.hpp"
#include "engine_constants.hpp"
#include "platform/page_lock.hpp"
#include "env_policy.hpp"
#include "halves_policy.hpp"
#include "dev_instruments.hpp"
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

// The cache gives up what it has and is filled again for another reserve.  The experts on their way into it
// arrive first: their slots are about to go.
void Engine::resize_cache(int mib) {
    for (Engine* e = this; e; e = e->next_.get()) e->resize_card_cache(mib);
}

// --phase-swap: a prompt read hands the expert cache back to the card, and the answer takes it again.
//
// A read of several calls wants VRAM the cache holds: the staging buffer, the rows' growth, the launches.  The
// cache keeps its least used experts on a card that is full to its reserve, and every one of them is a page the
// driver may take to system RAM, which costs more than the experts are worth: 15,500 tokens read at 464 t/s with
// 177 MiB free and at ~1000 with 1.4 GiB (2026-11-28).  The swap is not a loss: the experts that leave are the
// least used, and end_read() fills the cache again for the answer from the copy in RAM.
void Engine::begin_prefill_phase(int n) {
    if (opt_.phase_prefill_mib < 0 || phase_shrunk_ || freeze_experts_ || !exp_ || n < 2048) return;
    OnCard here(device_, split_);
    // The read's staging buffer grows on the cache's loan (stage_read_mib), and that is not enough on its own: the
    // card is still full to the reserve, so the room the swap makes is what keeps the driver from paging.  Both.
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const int64_t free = (int64_t) (free_b >> 20);
    if (free >= opt_.phase_prefill_mib) return;
    try {
        ck(cudaStreamSynchronize(cs(st_)), "the prefill's shrink");
        shrink_cache(size_t(opt_.phase_prefill_mib - free) << 20);
        held_is_budget();
        phase_shrunk_ = true;
    } catch (const std::exception&) {
        (void) cudaGetLastError();   // a read that could not make room runs as it did before the swap
    }
}

// The answer's share of the card.  A read's staging buffer and its prompt rows are gone by the time the answer
// starts (narrow_stage(), the rows trimmed), so the experts the read pushed out can come back.  Everything free but
// the reserve goes to the cache, and the CPU's share of the answer falls with it: the dashboard showed 6.9 GB during
// a read and 6.0 GB during the answer, with 2 GB of the card doing nothing and a 47% expert hit.
void Engine::grow_after_read() {
    if (!exp_ || freeze_experts_) return;
    // A cache in one allocation cannot grow in place, and rebuilding it here (resize_card_cache) threw away the
    // experts the live conversation had earned and refilled from the stored profile: the hit rate fell and the CPU
    // took the work, for 300 MB of VRAM.  Growth between requests is mind_vram()'s job; a read does not touch the
    // cache, so the policy is exactly what it was before this hook existed.
    if (!vmm_) return;
    OnCard here(device_, split_);
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const int64_t free = (int64_t) (free_b >> 20);
    const int64_t keep = std::max<int64_t>(reserve_mib_, 128);
    if (free <= keep + 64) return;
    try {
        grow_cache(size_t(free - keep) << 20);
    } catch (const std::exception&) {
        (void) cudaGetLastError();   // the answer runs with the experts that are there
    }
}

void Engine::end_prefill_phase() {    phase_shrunk_ = false;
    if (opt_.phase_decode_mib < 0 || freeze_experts_ || !exp_) return;
    OnCard here(device_, split_);
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const int64_t free = (int64_t) (free_b >> 20);
    if (free <= opt_.phase_decode_mib) return;
    try {
        grow_cache(size_t(free - opt_.phase_decode_mib) << 20);
    } catch (const std::exception&) {
        (void) cudaGetLastError();   // the answer runs with the experts that are there
    }
}

void Engine::resize_card_cache(int mib) {
    if (!opt_.gpu_experts || n_moe_ == 0) return;
    // As shrink_cache(): a frozen answer's cache does not change under it (the vram API resizes between
    // requests; unfreeze_experts() ends the freeze before one begins).
    if (freeze_experts_) return;
    OnCard here(device_, split_);
    ck(cudaStreamSynchronize(cs(st_)), "resize");
    const auto failed = [&] {
        std::lock_guard<std::mutex> l(swap_m_);
        return !swap_error_.empty();
    };
    for (int j = 0; j < n_swap_; ++j)   // one that is asked for is the follower's, now or in a moment
        while (swap_[(size_t) j].at.load() == Swap::kAsked && !failed()) std::this_thread::yield();
    if (failed()) throw std::runtime_error("expert upload: " + swap_error_);
    if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "resize");
    // R04: every prefetch copy has landed (settle above) before the slots move; the entries and their keys go with
    // them, and a stale pin index cannot survive the reset.
    if (prefetch_on_) {
        for (int k = 0; k < prefetch_slots_; ++k) ck(cudaStreamSynchronize(cs(prefetch_st_[k])), "resize");
        {
            std::lock_guard<std::mutex> l(swap_m_);
            prefetch_book_.release_all();
        }
        for (int j = 0; j < n_swap_; ++j) swap_[(size_t) j].pin = -1;
    }
    // HYPER_QWEN35_ROUTER_LANES: the lane copies must have landed before the slots move, exactly as the
    // prefetch pool's above; a stale lane assignment cannot survive into the new cache either.
    if (lanes_on_) {
        for (int lane = 0; lane < 2; ++lane) {
            if (lane_st_[lane]) ck(cudaStreamSynchronize(cs(lane_st_[lane])), "resize");
            std::lock_guard<std::mutex> l(swap_m_);
            lane_queue_[lane].clear();   // every queued ask was settled above; nothing stale survives
        }
    }
    for (int j = 0; j < n_swap_; ++j) swap_[(size_t) j].at.store(Swap::kFree);
    std::fill(coming_.begin(), coming_.end(), (uint8_t) 0);
    std::fill(swap_of_.begin(), swap_of_.end(), nullptr);   // the in-flight index goes with coming_
    for (Layer& L : layers_) std::fill(L.slot.begin(), L.slot.end(), nullptr);
    refill_.clear();
    staged_il_ = -1;
    cached_ = 0;
    exp_at_ = 0;
    if (exp_ && vmm_) {
        vmm_unmap(arena_, 0);
        exp_ = nullptr;
    } else if (exp_) {
        dev_allocs_.erase(std::find(dev_allocs_.begin(), dev_allocs_.end(), (void*) exp_));
        ck(cudaFree(exp_), "resize");
        exp_ = nullptr;
    }
    opt_.vram_reserve_mib = mib < 0 ? asked_reserve_mib_ : mib;
    fill_expert_cache();
    ensure_stage();
    start_swaps();
}

// The launches the engine records as it runs take VRAM after the cache was sized: 180 to 200 MiB of an 8 GB card,
// most of it in the first request.  That is what the reserve is for.  From the second request on the cache keeps
// `keep` free: the reserve the caller named, else half the one it was filled for and 128 MiB at least, or the
// whole of it when the PC's RAM is tight for the model (default_reserve_mib(): with the reserve named, the laptop
// read as the release did; with half of it kept, 7% to 14% slower).  It gives back what another program took, its
// least used experts, and takes VRAM that came free again for the most used experts it lacks.  Filled again
// whole it went down with every program that held VRAM a moment, and never came back up.
bool Engine::mind_vram() {
    bool changed = false;
    for (Engine* e = this; e; e = e->next_.get()) changed = e->mind_card_vram() || changed;
    return changed;
}

bool Engine::mind_card_vram() {
    if (!exp_ || reserve_mib_ <= 0) return false;
    // As shrink_cache(): a frozen answer's cache is the one its first token saw.
    if (freeze_experts_) return false;
    OnCard here(device_, split_);
    if (pool_on_) {
        // The pool is the cache's and the rows': what the rows gave back (trim_kv()) goes to the experts the cache
        // lacks that are used most.  Nothing outside the pool is looked at: the margin stays where it was left.
        if (minds_++ == 0) return false;   // nothing is recorded before the first request
        // Two steps of the rows' growth stay in it (kv_step_bytes()), so that an answer that goes on does not take
        // experts out again
        const size_t have = vpool_bytes(), slack = 2 * kv_step_bytes();
        return have >= slack + (16u << 20) && grow_cache(have - slack) > 0;
    }
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const int64_t free = (int64_t) (free_b >> 20);   // this card's
    if (!vmm_) {   // a cache in one allocation is filled again
        if (free >= reserve_mib_ / 4) return false;
        resize_card_cache(opt_.vram_reserve_mib);
        return true;
    }
    if (minds_++ == 0) return false;   // nothing is recorded before the first request
    int64_t keep = opt_.vram_reserve_mib >= 0 || ram_tight_ ? reserve_mib_ : std::max(reserve_mib_ / 2, 128);
    // --phase-swap's room is kept from the start, not made at the first read: a read that has to evict 1.5 GiB
    // before its first token spends the first ten thousand tokens re-uploading what it evicted (measured: 630 t/s
    // warming to 3,400 against 1,000 flat).  A stale run config naming 256 cannot take it away either.
    if (opt_.phase_prefill_mib > keep) keep = opt_.phase_prefill_mib;
    // A shrink costs a re-upload of what it cut and a lower hit rate until the cache refills, so it waits for a real
    // squeeze: free below a quarter of the reserve, as the one-allocation path above tests it.  At half, the KV an
    // answer writes between requests is enough to trip it, and the cache then oscillates: measured 818 ->
    // 434 experts on one request and 434 -> 781 on the next, with the answer on the small cache at 6.6 t/s against
    // 18.6.  The reserve is the read's headroom, not a level to sit at.
    if (free < keep / 4) {
        shrink_cache(size_t(keep - free) << 20);
        held_is_budget();
        return true;
    }
    return free >= keep + (int64_t) (kArenaPiece >> 20) && grow_cache(size_t(free - keep) << 20) > 0;
}

// A read of several calls copies each layer's experts that are not cached through the staging buffer, a round
// at a time, and again for each call: at 1 GiB, a layer of a Q2_K file (about 2.4 GiB) went through in
// three rounds a call.  For the read the buffer grows to stage_wide_, which holds the layer, with VRAM the
// expert cache gives up (its least used experts) when the card has not that much free; narrow_stage() gives it
// back.  VRAM the card does not give leaves the buffer as it was.
void Engine::widen_stage() {
    if (stage_lent_ || stage_wide_ <= stage_narrow_) return;
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
    ck(cudaStreamSynchronize(cs(st_)), "the expert staging buffer");
    const size_t want = up_to(stage_wide_ + 256 + kTail, pool_on_ ? pg_ : grain_) - stage_map_.mapped;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (pool_on_) free_b = vpool_bytes();   // what the card has is the pool's
    const size_t quarter = pool_on_ ? 0 : (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
    stage_cut_ = 0;
    if (exp_ && free_b < want + quarter) {
        const size_t had = arena_.mapped;
        shrink_cache(want + quarter - free_b);
        held_is_budget();
        stage_cut_ = had - arena_.mapped;
    }
    stage_lent_ = true;   // narrow_stage() gives back what was cut even if the map below fails
    try {
        vmm_map(stage_map_, stage_wide_ + 256 + kTail, SIZE_MAX, "the expert staging buffer");
    } catch (const std::runtime_error&) {
        narrow_stage();
        return;
    }
    stage_bytes_ = stage_wide_;
    staged_il_ = -1;
}

// The read is done: the staging buffer goes back to stage_narrow_, and the expert cache takes back what it gave
// up for it, the most used experts it lacks.
void Engine::narrow_stage() {
    if (!stage_lent_) return;
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
    ck(cudaStreamSynchronize(cs(st_)), "the expert staging buffer");
    vmm_unmap(stage_map_, stage_narrow_ + 256 + kTail);
    stage_bytes_ = stage_narrow_;
    staged_il_ = -1;
    stage_lent_ = false;
    if (exp_ && stage_cut_ > 0) grow_cache(stage_cut_, true);
    stage_cut_ = 0;
}

// The cache's VRAM and the attention caches' as they are now become the budget cover() keeps them to.
void Engine::held_is_budget() {
    budget_ = arena_.mapped + other_rows();
    for (const Kv& k : kv_) budget_ += k.mapped;
}

float* Engine::seq_state(int s, const float* p) const {
    const float* base = s == bound_ ? state_ : seqs_[(size_t) s].state;
    return const_cast<float*>(base) + (p - state_);
}

// The buffers of every sequence were asked for in the same order with the same sizes (kv_alloc(), seq_alloc()).
void* Engine::seq_buf(int s, const void* p) const {
    const std::vector<Buf>& to = s == bound_ ? bufs_ : seqs_[(size_t) s].bufs;
    const auto* q = (const uint8_t*) p;
    for (size_t i = 0; i < bufs_.size(); ++i) {
        const Buf& b = bufs_[i];
        const size_t all = b.per ? (size_t) ((opt_.max_context + b.per - 1) / b.per) * b.bytes : b.bytes;
        const auto* at = (const uint8_t*) b.p;
        if (q >= at && q < at + all) {
            return (uint8_t*) to[i].p + (q - at);
        }
    }
    throw std::logic_error("seq_buf: not in a buffer of the sequence");
}

// The VRAM the attention caches of the sequences that are not bound hold.
size_t Engine::other_rows() const {
    size_t b = 0;
    for (const Seq& q : seqs_)
        for (const Kv& k : q.kv) b += k.mapped;
    return b;
}

// `bytes` more VRAM at the cache's end, for the experts it lacks that are used most (use per byte, as
// fill_expert_cache() chooses), side by side by layer.  VRAM the card does not give is not an error: the cache
// keeps what was mapped.  Returns the experts it took.  `later`: the follower uploads them while the answer is
// written (follow()), in place of a wait here: 57 ms for the 148 experts a read's staging buffer lent.
int Engine::grow_cache(size_t bytes, bool later) {
    if (!vmm_ || !exp_) return 0;
    // As shrink_cache(): a frozen answer's cache does not change under it.
    if (freeze_experts_) return 0;
    later = later && n_swap_ > 0;
    settle_swaps();
    ck(cudaStreamSynchronize(cs(st_)), "the expert cache");
    if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "the expert cache");
    refresh_scores();
    refresh_partners();
    struct Cand {
        int il, e;
        double value;
    };
    std::vector<Cand> cands;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * n_expert_ + e;
            if (L.slot[(size_t) e] || (!coming_.empty() && coming_[i])) continue;
            const double used = expert_rating(il, i);
            cands.push_back({il, e, used / (double) L.slot_bytes});
        }
    }
    if (cands.empty()) return 0;
    try {
        vmm_map(arena_, std::min(arena_.mapped + bytes, arena_.reserved), kArenaPiece, "the expert cache");
    } catch (const std::runtime_error&) {
    }
    if (arena_.mapped < exp_at_ + kTail) return 0;
    zero_vram(exp_ + exp_at_, arena_.mapped - exp_at_);   // the new slots' tails
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Cand& a, const Cand& b) { return a.value != b.value ? a.value > b.value : a.e < b.e; });
    std::vector<Cand> taken;
    size_t room = arena_.mapped - kTail - exp_at_;
    for (const Cand& c : cands) {
        const size_t n = layers_[(size_t) c.il].slot_bytes;
        if (n > room) continue;
        room -= n;
        taken.push_back(c);
    }
    std::sort(taken.begin(), taken.end(),
              [](const Cand& a, const Cand& b) { return a.il != b.il ? a.il < b.il : a.e < b.e; });
    for (const Cand& c : taken) {
        Layer& L = layers_[(size_t) c.il];
        uint8_t* s = exp_ + exp_at_;
        exp_at_ += L.slot_bytes;
        if (later) {
            refill_.push_back({c.il, c.e, s});
            coming_[(size_t) c.il * n_expert_ + c.e] = 1;
            continue;
        }
        const size_t e = (size_t) c.e;
        h2d(s, L.exp_gate + e * L.gu_stride, L.gu_bytes);
        h2d(s + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
        h2d(s + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
        L.slot[e] = s;
        if (!age_.empty()) age_[(size_t) c.il * (size_t) n_expert_ + e] = 0;
        ++cached_;
    }
    staged_il_ = -1;
    held_is_budget();
    relock();   // the slots above took experts out of the CPU's set: keep locked_ in step
    return (int) taken.size();
}


}  // namespace hyper
