// src/hyper/arch/qwen4/runtime/engine/prompt.cpp - the prompt path of the Qwen4 engine, split out of engine.cpp.
#include "runtime/engine.hpp"
#include "runtime/cli/defaults.hpp"
#include "runtime/draft_sync.hpp"
#include "runtime/env_policy.hpp"
#include "runtime/prompt_event_sync.hpp"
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
#include "runtime/engine/experts/vram_hysteresis.hpp"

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

size_t up_to(size_t n, size_t grain) { return (n + grain - 1) / grain * grain; }

// HYPER_QWEN4_PROMPT_EVENT_SYNC: one event for the waits this path takes instead of draining a whole
// stream.  Created on first use, exactly as ev_hr_ is (decode.cpp, draft_input), never a call; the engine's
// own destroy list drops it with the other events (engine.cpp).
cudaEvent_t prompt_event(void** slot, const char* what) {
    if (*slot == nullptr) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), what);
        *slot = ev;
    }
    return (cudaEvent_t) *slot;
}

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

// Work on a thread of its own, whose exception wait() throws.  Going out of scope it waits and drops the exception.
class Behind {
public:
    Behind() = default;
    Behind(const Behind&) = delete;
    Behind& operator=(const Behind&) = delete;
    ~Behind() {
        if (th_.joinable()) th_.join();
    }
    void go(std::function<void()> work) {
        th_ = std::thread([this, work = std::move(work)] {
            try {
                work();
            } catch (...) {
                err_ = std::current_exception();
            }
        });
    }
    void wait() {
        if (th_.joinable()) th_.join();
        if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
    }

private:
    std::thread th_;
    std::exception_ptr err_;
};

// HYPER_QWEN4_READ_TRACE=1: one line at each boundary of a prompt read's setup, so a crash that leaves no line
// after a shrink names the step it died in.  The 2026-12-11 crashes die between the last shrink and the first
// layer with nothing printed in between (read_axes, read_ids' PLE queue, ple_early_issue, widen_stage, the slice
// lend, the arena lend, stage_read_start and the first layer are all silent), so the next run must say which.
// Off by default: one cached bool read a read and nothing a token.  It takes no branch the engine decides on, so
// it changes no arithmetic; two same-binary runs still owe the proof that it costs nothing (AGENTS.md).
bool read_trace_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_READ_TRACE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

void read_trace(const char* at, int n, int n_calls, long long a = -1, long long b = -1) {
    if (!read_trace_on()) return;
    std::fprintf(stderr, "hyper: qwen4 read trace: %s n=%d calls=%d a=%lld b=%lld\n", at, n, n_calls, a, b);
}

}  // namespace

// HYPER_QWEN4_PHASE_WARM (default on): a read short enough to be an incremental prompt keeps the
// expert cache it already has.  The phase swap exists for a fresh long prompt, whose staging wants
// the card's room; on an incremental prompt it only pays to evict and refill.  The owner's log of
// 2026-12-09 shows the cost is per request, not per token: 389 rows read in 4633 ms and 517 in
// 5843 ms at 106k context, and 6,846 rows in 25,739 ms at 124k, against 16,384 fresh rows at 532
// t/s.  The line sits between the largest incremental read logged (6,846 rows) and the fresh
// prompt: at 8,192 rows a read is eight batches, half the fresh prompt, and its staging fits the
// lend read() already makes, so the swap buys nothing while the eviction still costs seconds.
// =0 restores the swap for every read of 2,048 rows or more, byte for byte.
constexpr int kPhaseWarmRows = 8192;

// --phase-swap: a prompt read hands the expert cache back to the card, and the answer takes it again.
//
// A read of several calls wants VRAM the cache holds: the staging buffer, the rows' growth, the launches.  The
// cache keeps its least used experts on a card that is full to its reserve, and every one of them is a page the
// driver may take to system RAM, which costs more than the experts are worth: 15,500 tokens read at 464 t/s with
// 177 MiB free and at ~1000 with 1.4 GiB (2026-11-28).  The swap is not a loss: the experts that leave are the
// least used, and end_read() fills the cache again for the answer from the copy in RAM.
void Engine::begin_prefill_phase(int n) {
    static const bool warm_on = [] {
        const char* v = std::getenv("HYPER_QWEN4_PHASE_WARM");
        return !v || !*v ? cli::kEnvPhaseWarmDefault : v[0] != '0';
    }();
    // A warm read below the line is skipped whole.  Decode that later needs the room still gets it:
    // cover() calls shrink_cache() when the attention caches grow, at the first answer token.
    const int swap_from = warm_on ? kPhaseWarmRows : 2048;
    if (opt_.phase_prefill_mib < 0 || phase_shrunk_ || freeze_experts_ || !exp_ || n < swap_from) {
        const bool warm_skip = opt_.phase_prefill_mib >= 0 && !phase_shrunk_ && !freeze_experts_ && exp_ &&
                               n > 0 && n < swap_from;
        if (warm_skip)
            std::fprintf(stderr,
                         "hyper: qwen4 phase swap skipped: %d rows below %d, cache stays %d experts, 0 MiB "
                         "moved\n",
                         n, swap_from, cached_);
        return;
    }
    OnCard here(device_, split_);
    // The read's staging buffer grows on the cache's loan (stage_read_mib), and that is not enough on its own: the
    // card is still full to the reserve, so the room the swap makes is what keeps the driver from paging.  Both.
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const int64_t free = (int64_t) (free_b >> 20);
    if (free >= opt_.phase_prefill_mib) return;
    try {
        // Stays a host drain (HYPER_QWEN4_PROMPT_EVENT_SYNC leaves it): shrink_cache() below hands VRAM back
        // to the driver, so the host itself must know nothing it queued still reads it.  No event proves that.
        ck(cudaStreamSynchronize(cs(st_)), "the prefill's shrink");
        const size_t want = size_t(opt_.phase_prefill_mib - free) << 20;
        const int had = cached_;
        // The floor stands aside for the read (HYPER_QWEN4_PREFILL_ROOM, cache_size.cpp): mark the
        // phase before the shrink so shrink_cache() lets the swap take the room it asks for.
        phase_shrunk_ = true;
        shrink_cache(want);
        held_is_budget();
        std::fprintf(stderr, "hyper: qwen4 phase swap taken: %d rows, %d -> %d experts, %zu MiB moved\n", n, had,
                     cached_, want >> 20);
    } catch (const std::exception&) {
        phase_shrunk_ = false;   // the shrink did not happen: no floor was lent, no end-of-read restore owed
        (void) cudaGetLastError();   // a read that could not make room runs as it did before the swap
    }
}

// The answer's share of the card.  A read's staging buffer and its prompt rows are gone by the time the answer
// starts (narrow_stage(), the rows trimmed), so the experts the read pushed out can come back.  Everything free but
// the reserve goes to the cache, and the CPU's share of the answer falls with it: the dashboard showed 6.9 GB during
// a read and 6.0 GB during the answer, with 2 GB of the card doing nothing and a 47% expert hit.
void Engine::grow_after_read() {
    // The read has been folded; re-rank the residents to its routing before the first answer token.  grow_cache(0)
    // asks no new VRAM: the pairs ride the swap slots the cache already has, so this runs even on a card with no room
    // to grow.  HYPER_CACHE_ON_PROMPT=0 is the control arm inside grow_cache().
    if (workload_changed_) grow_cache(0);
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
    // A read that skipped the phase swap still lent its staging buffer the cache's room, and
    // read_active_ let the floor stand aside for it (HYPER_QWEN4_PREFILL_ROOM).  The floor is applied
    // again here, before decode resumes, even when the cache has no room to grow past it afterwards.
    if (qwen4::prefill_room_on() && exp_ && !freeze_experts_ && cached_ > 0) {
        const size_t owed = qwen4::floor_restore_bytes(arena_.mapped, cached_);
        const int64_t floor_room = free - std::max<int64_t>(reserve_mib_, 128);
        if (owed > 0 && floor_room > 0) {
            try {
                grow_cache(std::min(owed, size_t(floor_room) << 20), true);
            } catch (const std::exception&) {
                (void) cudaGetLastError();   // the answer runs with the experts that are there
            }
        }
    }
    const int64_t keep = std::max<int64_t>(reserve_mib_, 128);
    if (free <= keep + 64) return;
    try {
        grow_cache(size_t(free - keep) << 20);
    } catch (const std::exception&) {
        (void) cudaGetLastError();   // the answer runs with the experts that are there
    }
}

void Engine::end_prefill_phase() {
    // As grow_after_read(): the read is folded here too, so the residents are re-ranked to it first.  Before the
    // phase_decode_mib early return, so the placement happens on a card that has no room left to grow.
    if (workload_changed_) grow_cache(0);
    phase_shrunk_ = false;
    // HYPER_QWEN4_PREFILL_ROOM: the read borrowed the cache's room only for its own length (the phase swap
    // and the staging lend).  The floor that protects decode is applied again here, before the first answer
    // token, so a decode never starts below the 1536 slots the 2026-12-09 run showed it needs.  With the
    // flag off nothing was lent, so nothing is owed and today's path is unchanged.
    if (qwen4::prefill_room_on() && exp_ && vmm_ && !freeze_experts_ && cached_ > 0) {
        const size_t owed = qwen4::floor_restore_bytes(arena_.mapped, cached_);
        if (owed > 0) {
            OnCard floor_card(device_, split_);
            size_t free_b = 0, total_b = 0;
            ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
            const int64_t room = (int64_t) (free_b >> 20) - reserve_mib_;
            if (room > 0) {
                try {
                    grow_cache(std::min(owed, size_t(room) << 20), true);
                } catch (const std::exception&) {
                    (void) cudaGetLastError();   // the answer runs with the experts that are there
                }
            }
        }
    }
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
    if (!policy_ || card_pending_ <= 0 || !h_card_ids_) return;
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
                policy_->observe(il * (size_t) n_expert_ + (size_t) e);
            }
    }
}

void Engine::embed(int32_t token, float* dst) const {
    const uint8_t* row = tok_embd_ + (size_t) token * tok_row_;
    if (tok_type_ == kTypeF32) std::memcpy(dst, row, (size_t) n_embd_ * sizeof(float));
    else ggml_get_type_traits((ggml_type) tok_type_)->to_float(row, dst, n_embd_);
}

void Engine::images(const Image* im, int n) {
    if (n <= 0 || !im) {   // an empty list: no pointer arithmetic on a null one
        images_.clear();
        ++images_set_;
        if (next_) next_->images(im, n);
        return;
    }
    for (int i = 0; i < n; ++i) {
        const Image& a = im[i];
        if (a.n < 1 || a.nx < 1 || a.n % a.nx != 0 || !a.rows || a.at < (i ? im[i - 1].at + im[i - 1].n : 0))
            throw std::logic_error("images: a picture's rows are not a grid, or the pictures are out of order");
    }
    images_.assign(im, im + n);
    ++images_set_;
    if (next_) next_->images(im, n);   // positions and masks depend on where the pictures are
}

const Image* Engine::image_at(int64_t row) const {
    for (const Image& im : images_)
        if (row >= im.at && row < im.at + im.n) return &im;
    return nullptr;
}

// What the model reads at a row of the sequence: a picture's row there, else the token's embedding.  True for a
// picture's row, which goes in as the encoder made it (llama.cpp scales token embeddings only).
bool Engine::input(int32_t token, int64_t row, float* dst) const {
    if (const Image* im = image_at(row)) {
        std::memcpy(dst, im->rows + (size_t) (row - im->at) * n_embd_, (size_t) n_embd_ * sizeof(float));
        return true;
    }
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    embed(token, dst);
    return false;
}

// A prompt's tokens in the calls eval() would get, max_rows() at a time.  With experts outside the cache, each
// call copies every layer's through the staging buffer, which is most of what reading a prompt takes.  So the
// calls go through a layer one after the other before any goes on to the next, and the second one finds the
// layer's experts where the first one's copy left them (moe_rows()).  A call's tokens meet what they met in a
// call of their own, in the same order, so the result is eval()'s.  But a call under stage_ahead tokens takes
// those experts too, which on its own it would not, and its sums are split as a larger call's.  A read of fewer
// than stage_ahead tokens is the calls themselves: the copy of every layer's experts took a second, where its
// calls copy the experts they route to.
//
// A long layer's progress, as a fraction of the layer read() is on.  Scaling both numbers of the turn call keeps
// the layer's base share (k/turns) and adds the part within it, so the caller's done/of arithmetic needs no change.
bool Engine::read_tick(int part, int of_part) {
    if (read_turn_ == nullptr || *read_turn_ == nullptr || of_part <= 0) return true;
    return (*read_turn_)(read_turn_k_ * of_part + part, read_turn_of_ * of_part);
}

// All a call needs kept from one layer to the next is its rows of the residual.  r_ holds two calls' rows.  With
// more calls, a call's rows go to host memory when the card is done with them and come back before the call's
// turn at the next layer, in the half of r_ the call two before it has left: both copies are on a stream of
// their own, beside the card's work on the call between.
//
// A checkpoint inside the read (a mark) is taken a layer at a time: when a layer has run the tokens before it,
// the layer's state is what save_state() would find there, and it is copied before the next call changes it.
bool Engine::read(const int32_t* tokens, int n, const Mark* marks, int n_marks,
                  const std::function<bool(int, int)>* turn) {
    if (n < 1 || n > read_rows_) throw std::logic_error("read takes 1 to max_read() tokens");
    // A picture's row is read here only for a family that builds every row's positions for the whole read
    // (reads_picture_rows(), read_axes()). HYPER_READ_PICTURES=0 is the rollback: it answers no for every family,
    // and the prompt keeps to eval() a call. Unset, or any other value, leaves the family's answer.
    if (!takes_picture_rows())
        for (const Image& im : images_)
            if (im.at < pos_ + n && im.at + im.n > pos_)
                throw std::logic_error("read takes no rows of a picture: eval() does, a picture a call");
    for (int k = 0; k < n_marks; ++k)
        if (marks[k].at <= (k ? marks[k - 1].at : 0) || marks[k].at >= n)
            throw std::logic_error("read: the marks rise, above 0 and below the tokens read");

    read_active_ = false;   // a read that threw before its end leaves no counting on
    // the calls: up to max_rows() tokens each, and none across a mark
    calls_.clear();
    for (int at = 0, k = 0; at < n;) {
        const int m = std::min(rows_, (k < n_marks ? marks[k].at : n) - at);
        const bool ends = k < n_marks && at + m == marks[k].at;
        calls_.push_back({at, m, ends ? k : -1});
        at += m;
        k += ends;
    }
    const int n_calls = (int) calls_.size();
    OnCard here(device_, split_);
    read_trace("enter", n, n_calls);
    cover(pos_ + n);
    read_trace("cover", n, n_calls, (long long) pos_);
    begin_prefill_phase(n);   // --phase-swap: the cache gives the card back for a long prompt
    read_trace("phase", n, n_calls, phase_shrunk_ ? 1 : 0, (long long) cached_);
    read_axes(pos_, n);   // a picture's rows: their rotary positions, once for the whole read
    read_trace("axes", n, n_calls);
    read_ids(tokens, n);  // a streamed table's pages: queued once, for the span the batches will walk
    read_trace("ids", n, n_calls);
    // HYPER_QWEN4_PLE_EARLY_ISSUE=1: the call's own rows start their read here, at the top of the prompt's
    // forward, before the embed and layer 0; the calls the read makes then find them in flight (a span past
    // the block's scratch declines, and read_ids() above has already queued it on the pool).  This is the
    // whole span, so `cover` is true and those calls do not hand the pool a second batch.  Unset, this is a
    // false and the issue stays at layer 0's head, byte for byte.
    (void) ple_early_issue(tokens, n, true);
    read_trace("ple-issue", n, n_calls);
    // On several cards, each reads through its own layers and hands the rows on, and `turn` hears of a card's
    // turns as its share of the model's layers: [lo_, to).
    const std::function<bool(int, int)>* asked = turn;
    std::function<bool(int, int)> share;
    const auto share_to = [&](int to) {
        if (!asked || (lo_ == 0 && to == n_layer_)) return asked;   // all of them
        share = [&, to](int done, int of) { return (*asked)(lo_ * of + done * (to - lo_), n_layer_ * of); };
        return (const std::function<bool(int, int)>*) &share;
    };
    // A family that carries rows from one layer run to the next (carry_rows() > 0) takes a group of calls through
    // each run, in as many groups as the rows fit; the group's calls each keep their own carried rows.  A family
    // without carries, or not read by layer, takes the eval path as before: reads_by_layer() is true and carry_rows()
    // is 0 for them, so this is exactly today's !reads_by_layer().
    if (n_calls == 1 || !mmq_ || all_cached() || n < opt_.stage_ahead ||
        !(reads_by_layer() && (carry_rows() == 0 || (!next_ && (!block_layer_ || !draft_))))) {
        turn = share_to(n_layer_);   // eval() takes the calls through the cards after this one
        read_trace("eval-path", n, n_calls);
        // On several cards the next one takes a call on a thread of its own, while this one runs the call after
        // it.  Each card runs the calls as eval() does, in the same order.
        Behind behind;
        for (int c = 0; c < n_calls; ++c) {
            const Call& call = calls_[(size_t) c];
            if (next_) {
                run(tokens + call.at, call.m);
                behind.wait();
                hand_on(pos_, call.m, pass_rows(call.m));
                behind.go([this, t = tokens + call.at, m = call.m] { next_->eval(t, m, false); });
                pos_ += call.m;
                stats_.tokens += call.m;
            } else {
                eval(tokens + call.at, call.m, false);
            }
            if (call.mark >= 0 && marks[call.mark].state) {
                behind.wait();
                save_state(marks[call.mark].state);
            }
            if (turn && c + 1 < n_calls && !(*turn)(c + 1, n_calls)) {
                behind.wait();
                return false;
            }
        }
        behind.wait();
        return true;
    }
    // Phase 2: this path walks the layers itself and moves no slot inside them, so the experts its tokens route to are
    // counted into read_use_ (moe_rows()) and folded into recent_ once, at the read's end.  The prompt therefore
    // becomes evidence of the workload without the 3% a move during the read cost.
    read_active_ = n_swap_ > 0;
    if (read_active_) {
        const size_t ne_all = layers_.size() * (size_t) n_expert_;
        if (read_use_.size() != ne_all) read_use_.assign(ne_all, 0u);
        else std::fill(read_use_.begin(), read_use_.end(), 0u);
    }
    widen_stage();
    read_trace("widen", n, n_calls, (long long) stage_bytes_, (long long) stage_wide_);
    // A grouped read of a looped model keeps one staging slice a physical layer, so its second and third applications
    // find its experts staged (stage_layer()/stage_layers()).  Slice 0 is the buffer widen_stage() grew; the rest are
    // mapped now, as many as the card has room for, and freed at the read's end.  A family with no keys allocates
    // nothing and keeps stage_set_ = -1, i.e. the single buffer it had.
    const size_t stage_held = stage_bytes_;
    // a slice holds a whole layer's experts: the widened buffer's size, not the narrow one, so its ahead list is all
    // of the layer's uncached experts and one round serves the layer's three applications
    const size_t slice = up_to(stage_wide_ + 256 + kTail, pool_on_ ? pg_ : std::max<size_t>(grain_, 4096));
    const size_t cache_before = arena_.mapped;
    size_t stage_lent = 0;   // VRAM the expert cache lent the slices, given back at the read's end
    size_t stage_lent_arena = 0;   // VRAM the expert cache lent the group arena, given back at the read's end
    float* stage_arena = nullptr;  // a read's group arena: g calls' parts, freed at the read's end
    int stage_group_size = 0;      // the calls in one group of a read, as the info line reports it
    size_t stage_one_expert = 0;   // the largest expert's bytes across the model's layers, for the info line
    int stage_group_cap = 0;       // the staging buffer's cap on a group, as the info line reports it
    const char* stage_group_cap_why = "not computed";  // what set that cap
    bool stage_group_short = false;  // the arena could not hold every call, even after the cache lent it VRAM
    bool stage_group_shrank = false; // the arena ended below what free VRAM alone held: must not happen
    stage_kept_ = stage_recopy_ = stage_copies_ = 0;
    stage_moved_ = 0;
    stage_seen_.assign(layers_.size(), 0);
    stage_calls_ = stage_groups_ = 0;
    // the groups path is the only one that sets up (and restores) the staging slices, so decide before them
    const char* const host_residual = std::getenv("HYPER_PREFILL_HOST_RESIDUAL");
    const bool forced_host = host_residual != nullptr && host_residual[0] != '0';
    const bool grouped_read = prefill_uses_groups(carry_rows(), streams(), n_calls, forced_host);
    if (grouped_read && stage_layers() > 1 && slice > 0) {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const size_t keep = size_t(std::max(reserve_mib_, 0)) << 20;
        const int want = stage_layers() - 1;
        // The extra slices are funded the way the group arena below is: free VRAM above the reserve
        // first, then a lend from this runner's own expert cache under the same floor and 60% cap
        // (qwen4::slice_fund).  Funded from free VRAM alone they almost never existed - the cache takes
        // the card to the reserve at load - so the lookahead below never ran and each layer's copy
        // staged serially between computes.  The lend scales with the cache this runner actually got:
        // at high concurrency or a context that leaves no cache there is nothing to lend and the read
        // keeps one slice and sequential staging, rather than a slice it cannot pay for.  The lend is
        // given back by stage_restore() with the arena's.
        const qwen4::SliceFund fund = qwen4::slice_fund(free_b, keep, slice, want, arena_.mapped);
        if (fund.lend > 0 && arena_.mapped > 0) {
            const size_t had = arena_.mapped;
            shrink_cache(fund.lend);
            stage_lent += had - arena_.mapped;
        }
        while ((int) stage_more_.size() < fund.slices) {
            void* p = nullptr;
            if (cudaMalloc(&p, slice) != cudaSuccess) {
                cudaGetLastError();
                break;
            }
            stage_more_.push_back((uint8_t*) p);
        }
        if (!stage_more_.empty()) {
            stage_set_il_.assign(stage_more_.size() + 1, -1);
            stage_set_ahead_.assign(stage_more_.size() + 1, {});
            staged_il_ = -1;
            stage_events_make((int) stage_more_.size() + 1);
            read_lookahead_ = true;
            if (const char* v = std::getenv("HYPER_STAGE_LOOKAHEAD")) {
                // the same-binary control arm: 0 keeps today's sequential staging on a card that has the slices
                if (std::atoi(v) == 0) read_lookahead_ = false;
            }
        }
    }
    read_trace("slices", n, n_calls, (long long) stage_more_.size(), (long long) stage_lent);
    // HYPER_QWEN4_PROMPT_EVENT_SYNC: read once, ON by default; only the exact word "0" disarms it
    // (runtime/prompt_event_sync.hpp).  Each site below keeps today's call in its own else branch, so =0 is the
    // statement-identical control.
    const bool event_sync = qwen4::prompt_event_sync_on();
    const auto stage_restore = [&] {
        static const bool info = [] {
            const char* v = std::getenv("HYPER_STAGE_INFO");
            return v && v[0] == '1';
        }();
        // the read's copy, then its slice events, before the slices themselves go
        stage_read_join();
        // The staging stream's last copy has to be ordered against the card's work before the host frees the
        // slices, not drained: the wait lands it on st_ and the free path's own drain below proves it, so the
        // arm pays one stream drain where today pays two.  Off, today's drain of up_ stands.
        if (up_ && event_sync) {
            ck(cudaEventRecord(prompt_event(&ev_prompt_, "the expert staging buffer"), cs(up_)),
               "the expert staging buffer");
            ck(cudaStreamWaitEvent(cs(st_), prompt_event(&ev_prompt_, "the expert staging buffer"), 0),
               "the expert staging buffer");
        } else if (up_) {
            ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
        }
        stage_events_free();
        read_lookahead_ = false;
        stage_set_ = -1;
        stage_at_ = nullptr;
        const bool slices_here = !stage_more_.empty();
        if (slices_here) {
            ck(cudaStreamSynchronize(cs(st_)), "the expert staging buffer");
            for (uint8_t* p : stage_more_) cudaFree(p);
            stage_more_.clear();
            stage_bytes_ = stage_held;
        }
        if (stage_arena) {   // the group arena goes after the stream's last use of it
            // The arm: the same stream, and the free in between queues nothing, so the drain above already
            // stands for this one.  Off, today's second drain stands.
            if (!(event_sync && slices_here)) ck(cudaStreamSynchronize(cs(st_)), "the group arena");
            cudaFree(stage_arena);
            stage_arena = nullptr;
        }
        const size_t lent_slices = stage_lent, lent_arena = stage_lent_arena;
        if (stage_lent > 0) {   // the cache takes back what it lent; grow_cache() refills it from the most used
            grow_cache(stage_lent, true);
            stage_lent = 0;
        }
        if (stage_lent_arena > 0) {
            grow_cache(stage_lent_arena, true);
            stage_lent_arena = 0;
        }
        if (info) {
            const size_t lent_total = (lent_slices + lent_arena) >> 20;
            char note[160] = "";
            if (stage_group_short)
                std::snprintf(note + std::strlen(note), sizeof note - std::strlen(note),
                              ", VRAM short: the group could not take every call");
            if (stage_group_shrank)   // the borrow must never end with more groups than free VRAM alone held
                std::snprintf(note + std::strlen(note), sizeof note - std::strlen(note),
                              ", more groups than free VRAM held (must not happen)");
            char line[640];
            const int len = std::snprintf(
                line, sizeof line,
                "hyper: %s stage: calls %d, groups %d, group size %d, cap %d (%s), lent %zu MiB, "
                "slices %d, copies %d, re-copied %d, stage %zu/%zu MiB, layer experts %d x %zu B, picks %zu, "
                "bytes %zu MiB, cache before/after %zu/%zu MiB%s",
                family_log_ && *family_log_ ? family_log_ : "engine",
                stage_calls_, stage_groups_, stage_group_size, stage_group_cap, stage_group_cap_why, lent_total,
                (int) (stage_set_il_.empty() ? 1 : stage_set_il_.size()), stage_copies_, stage_recopy_,
                stage_bytes_ >> 20, stage_wide_ >> 20, n_expert_, stage_one_expert,
                (size_t) stage_group_size * (size_t) rows_ * (size_t) n_used_, stage_moved_ >> 20,
                cache_before >> 20, arena_.mapped >> 20, note);
            if (len > 0) {
                std::fprintf(stderr, "%s\n", line);
                static const char* const log_path = std::getenv("HYPER_STAGE_LOG");
                if (log_path && log_path[0]) {
                    if (FILE* f = std::fopen(log_path, "a")) {
                        std::fwrite(line, 1, (size_t) len, f);
                        std::fputc('\n', f);
                        std::fclose(f);
                    }
                }
            }
        }
        stage_set_il_.clear();
        stage_set_ahead_.clear();
    };
    turn = share_to(hi_);
    if (pos_ + n > opt_.max_context) {
        stage_restore();   // nothing ran: give back the slices and their events
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
    }

    // ---- a family that carries rows between layer runs: any number of calls in a group ----
    // A group is as many calls as its parts fit in VRAM, each call a part of r_'s size (its token rows then its
    // carry_rows() row each).  Every group runs all the visits for its calls, so a call's carried rows never leave
    // its part: the group boundary needs no handoff, only the layer state and caches, which are the sequence's.  The
    // staging slices set up above are kept for the whole read, so a physical layer's experts are staged once even
    // across groups.  A multi-stream family with more calls than the two-call ring holds takes the same path: its
    // four-stream residual would otherwise cross PCIe twice every layer (32.2 GB for a 12k read).  The control arm
    // HYPER_PREFILL_HOST_RESIDUAL keeps the old host path for a same-binary A/B.  Families with one stream and
    // carry_rows() == 0 keep the read they had.
    if (grouped_read) {
        // Stays (a host dependency, not a reuse guard): the host measures free VRAM and lends or mallocs the
        // group arena just below, so the card must be done with the cache it is measuring.
        ck(cudaStreamSynchronize(cs(st_)), "read");
        if (n_swap_ > 0) follow(0);
        const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row, r_bytes = r_row * sizeof(float);
        const size_t part = (size_t) std::max(streams(), draft_ ? 3 : 1) * rows_ * e_row +
                            (size_t) carry_rows() * rows_ * e_row;
        const size_t row_bytes = part * sizeof(float);
        const float scale = embed_scale();
        float* const r0 = r_;
        const int64_t pos0 = pos_;
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const size_t keep = size_t(std::max(reserve_mib_, 0)) << 20;
        int g = n_calls;
        if (free_b > keep) g = std::min(g, std::max(1, (int) ((free_b - keep) / row_bytes)));
        const int g_free = g;   // what free VRAM alone holds, and the floor the borrow must never fall below
        // What the staging buffer holds sets the group's ceiling: one layer's distinct experts, from stage_wide_ and
        // the largest expert.  A group of g calls routes g * rows_ * n_used_ picks over n_expert_ experts, whose
        // expected distinct count is the occupancy estimate below.  The largest g that still fits is the cap.
        for (int il = 0; il < n_layer_; ++il) {
            const Layer& L = layers_[(size_t) il];
            if (L.moe) stage_one_expert = std::max(stage_one_expert, L.gu_step + L.d_bytes);
        }
        const size_t cap_experts = stage_one_expert > 0 ? stage_wide_ / stage_one_expert : (size_t) n_expert_;
        int cap = n_calls;
        stage_group_cap_why = "the staging buffer holds the layer";
        if (n_used_ > 0 && rows_ > 0 && cap_experts < (size_t) n_expert_) {
            const double E = (double) n_expert_, per_call = (double) rows_ * n_used_;
            cap = 1;
            for (int gg = n_calls; gg >= 1; --gg) {
                const double picks = per_call * (double) gg;
                if (E * (1.0 - std::pow(1.0 - 1.0 / E, picks)) <= (double) cap_experts) {
                    cap = gg;
                    break;
                }
            }
            stage_group_cap_why = "the staging buffer's capacity";
        }
        // The read stages a layer's experts once a group, so the number of groups is what the pass costs: at
        // 17,011 tokens one group staged 19 GiB, two 38 GiB, three 57 GiB, and the read's time follows the bytes
        // (measured, 2026-11-28).  So a pass takes the fewest groups the card can hold: the widest even split of
        // the calls that free VRAM plus the cache's loan can take.  The split must stay even: 17 calls in groups
        // of 8 were 8, 8 and 1, and that last group copied every layer again for 1,024 tokens.  The eight-call
        // default this replaces was measured against a one-group read under the old reserve, where WDDM paged
        // device memory and every arm above two groups lost; with the reserve fixed the bytes decide.
        stage_group_cap_why = "the fewest groups the card holds";
        if (const char* v = std::getenv("HYPER_STAGE_GROUP_MAX")) {
            const int forced = std::atoi(v);
            if (forced > 0) {   // a test's hard cap on a group, the A/B control arm
                cap = std::min(cap, std::max(1, forced));
                stage_group_cap_why = "HYPER_STAGE_GROUP_MAX";
            }
        }
        // Free VRAM alone falls short of one group of every call: the expert cache lends the difference, as it lends
        // the staging slices above.  Its least used experts go, with a floor of a quarter of the cache as it is now
        // (and 768 MiB), and it lends at most 60% of itself in one read.  The lend goes back at the read's end.
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const size_t arena_have = free_b > keep ? free_b - keep : 0;
        const size_t cache_now = arena_.mapped;
        const size_t cache_floor = std::max(cache_now / 4, (size_t) 768 << 20);
        const size_t lend_cap = cache_now > cache_floor ? std::min(cache_now - cache_floor, cache_now / 5 * 3) : 0;
        const int widest = std::max(1, std::min(std::min(std::max(1, cap), n_calls),
                                                (int) std::min<size_t>((arena_have + lend_cap) / row_bytes,
                                                                       (size_t) n_calls)));
        int groups = (n_calls + widest - 1) / widest;   // the fewest groups a group of `widest` calls gives
        g = (n_calls + groups - 1) / groups;            // and the even split for that many
        stage_group_cap = widest;
        const size_t arena_need = (size_t) g * row_bytes;
        if (arena_need > arena_have && arena_.mapped > 0) {
            const size_t lend = std::min(arena_need - arena_have, lend_cap);
            if (lend > 0) {
                const size_t had = arena_.mapped;
                shrink_cache(lend);
                stage_lent_arena = had - arena_.mapped;
            }
        }
        while (g > 1) {
            if (cudaMalloc(&stage_arena, (size_t) g * row_bytes) == cudaSuccess) break;
            cudaGetLastError();
            g = (g + 1) / 2;
        }
        if (!stage_arena) g = 1;   // one call a group, in r_'s own part
        read_trace("arena", n, n_calls, (long long) g, (long long) stage_lent_arena);
        groups = (n_calls + g - 1) / g;
        g = (n_calls + groups - 1) / groups;   // the even split again, after any halving
        stage_group_shrank = groups > (n_calls + g_free - 1) / g_free;   // the borrow must not end with more groups
        stage_group_size = g;
        // more than one group: the arena could not take every call, so the info line says VRAM was short
        stage_group_short = groups > 1;
        stage_calls_ = n_calls;
        stage_groups_ = groups;
        const int runs = visits(), turns = runs + (draft_ && block_layer_ ? 1 : 0), steps = groups * turns;
        shared_ahead_ = true;
        // One line a group: the tokens it read, the calls it took, and the wall time the group's whole layer pass
        // took, so a chunk's cost and ms a token can be compared across arms without a profiler.  HYPER_QWEN4_
        // PREFILL_LOG=1 turns it on; the default path reads one bool a read and nothing a group.
        static const bool prefill_log = [] {
            const char* v = std::getenv("HYPER_QWEN4_PREFILL_LOG");
            return v != nullptr && v[0] == '1';
        }();
        try {
            int step = 0;
            bool read_traced_layer = false;
            for (int c0 = 0; c0 < n_calls; c0 += g) {
                const int c1 = std::min(n_calls, c0 + g);
                const auto group_t0 = std::chrono::steady_clock::now();
                // the group restarts the layers: queue the first layer's copy now, and join it at the first turn
                if (read_lookahead_) stage_read_start(lo_, calls_[(size_t) c0].m);
                read_trace("stage-start", n, n_calls, c0, read_lookahead_ ? 1 : 0);
                for (int c = c0; c < c1; ++c) {   // the group's rows, token rows only
                    const Call& call = calls_[(size_t) c];
                    float* dst = stage_arena ? stage_arena + (size_t) (c - c0) * part : r0;
                    // Two pinned buffers take turns: this call's fill runs while the call before's copy
                    // is still in flight on the stream, and the stream is waited on only when a buffer
                    // is about to be refilled (every second call, or every call if the second buffer is
                    // somehow absent).  The copies stay in stream order, and the layer turns below queue
                    // behind the last one on the same stream, so no sync is owed at the group's end.
                    float* hb = ((c - c0) & 1) && h_r2_ != nullptr ? h_r2_ : h_r_;
                    // Stays, and why the arm does not take it: h_r_ is written and copied from outside this loop
                    // too - read()'s own draft turn through draft_input(), and every run()/step() entry - each
                    // guarded by its own whole-stream drain, so "this buffer's last copy" is not provable from
                    // this file.  h_r2_ is this loop's alone; one refill in two is what the double buffer buys.
                    if (c > c0 && (h_r2_ == nullptr || c - c0 >= 2))
                        ck(cudaStreamSynchronize(cs(st_)), "embed");   // hb's last copy has left it
                    if (pass_) {
                        for (int t = 0; t < call.m; ++t)
                            std::memcpy(hb + (size_t) t * r_row,
                                        pass_ + (size_t) (pos0 + call.at + t) * r_row, r_bytes);
                    } else {
                        for (int t = 0; t < call.m; ++t) {
                            float* r = hb + (size_t) t * r_row;
                            if (!input(tokens[call.at + t], pos0 + call.at + t, r) && scale != 1.f)
                                for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
                            for (int h = 1; h < streams(); ++h)
                                std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
                        }
                    }
                    ck(cudaMemcpyAsync(dst, hb, (size_t) call.m * r_bytes, cudaMemcpyHostToDevice, cs(st_)), "embed");
                }
                read_trace("embed", n, n_calls, c0, c1);
                for (int k = 0, il = lo_; k < turns; ++k, il = next_layer(il)) {
                    visit_ = k;
                    if (turn && step > 0 && !(*turn)(step, steps)) {
                        // Stays (the abort path): the caller may ask for a read again at once and stage_restore()
                        // below frees this read's slices.
                        ck(cudaStreamSynchronize(cs(st_)), "read");
                        shared_ahead_ = false;
                        r_ = r0;
                        carry_at(nullptr);
                        stage_restore();
                        pos_ = pos0;
                        return false;
                    }
                    // the slice of the staging area this application of its physical layer uses
                    if (!stage_more_.empty()) {
                        const int key = stage_layer(il);
                        const int slices = (int) stage_more_.size();
                        // Bounded by both tables: an index that names a slice the list does not hold reads
                        // stage_more_ past its end (2026-12-11).  While the read is healthy the two sizes are
                        // stage_more_.size() + 1 and this changes nothing.
                        stage_set_ = key >= 0 && key <= slices && key < (int) stage_set_il_.size() ? key : -1;
                        stage_at_ = stage_set_ > 0 && stage_set_ <= slices ? stage_more_[(size_t) stage_set_ - 1]
                                                                          : nullptr;
                    }
                    // Join this layer's copy (it ran under the layer before) and ask for the next layer's now,
                    // so its copy runs under this one.  A draft turn runs no layer of its own, so it is not queued.
                    if (read_lookahead_)
                        stage_read_next(il, k + 1 < runs ? next_layer(il) : -1, calls_[(size_t) c0].m);
                    for (int c = c0; c < c1; ++c) {
                        const Call& call = calls_[(size_t) c];
                        float* rows = stage_arena ? stage_arena + (size_t) (c - c0) * part : r0;
                        r_ = rows;
                        // the call's carried rows start after its token rows, above any row a token kernel reads
                        if (carry_rows() > 0) carry_at(rows + (size_t) rows_ * r_row);
                        pos_ = pos0 + call.at;
                        tok_ = tokens + call.at;
                        if (k < runs) {
                            read_turn_ = turn; read_turn_k_ = k; read_turn_of_ = turns;
                            if (!read_traced_layer) {
                                read_traced_layer = true;
                                read_trace("layer-enter", n, n_calls, il, call.m);
                            }
                            layer(il, call.m);
                            read_turn_ = nullptr;
                        } else {
                            output_rows(0, call.m, hn_ + n_embd_);
                            draft_rows(tokens + call.at, ahead_pos_ == pos_ && tokens[call.at] == ahead_tok_ ? 1 : 0,
                                       call.m);
                            ++read_draft_calls_;
                        }
                        if (uint8_t* state = call.mark >= 0 ? marks[call.mark].state : nullptr) {
                            // Stays: save_layer() writes this layer's state to the host's checkpoint buffer; only
                            // a host drain proves the layer's last launch landed before that copy.
                            ck(cudaStreamSynchronize(cs(st_)), "read");
                            const int64_t pos = pos_ + call.m;
                            if (k < runs) save_layer(il, pos, state);
                            if (k == turns - 1) {   // what no turn is for: a layer behind the model's, the last output
                                for (int j = n_layer_; j < (int) layers_.size(); ++j) save_layer(j, pos, state);
                                save_last(state);
                            }
                        }
                    }
                    ++step;
                }
                if (prefill_log) {
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - group_t0).count();
                    int rows_g = 0;
                    for (int c = c0; c < c1; ++c) rows_g += calls_[(size_t) c].m;
                    std::fprintf(stderr,
                                 "hyper: qwen4 prefill chunk: rows %d, calls %d, groups %d, %.1f ms, %.3f ms a "
                                 "token, attn launches %d (sparse: one an attention layer, dense: ceil(rows/%d))\n",
                                 rows_g, c1 - c0, groups, ms, rows_g > 0 ? ms / (double) rows_g : 0.0, c1 - c0, 512);
                }
            }
            // Stays: the read returns here and its caller reads the sequence's own state and statistics, so the
            // last layer's launches must have landed (the arm does not take this one).
            ck(cudaStreamSynchronize(cs(st_)), "read");
        } catch (...) {
            shared_ahead_ = false;
            read_active_ = false;
            r_ = r0;
            carry_at(nullptr);
            stage_restore();
            pos_ = pos0;
            throw;
        }
        shared_ahead_ = false;
        r_ = r0;
        carry_at(nullptr);
        stage_restore();
        pos_ = pos0 + n;
        stats_.tokens += n;
        fold_read(n);
        return true;
    }

    // Stays, as the grouped path's first drain: the host sizes the read from free VRAM and fills the pinned
    // buffers just below, and the cache it measures must not still be in use.
    ck(cudaStreamSynchronize(cs(st_)), "read");
    if (n_swap_ > 0) follow(0);
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row, r_bytes = r_row * sizeof(float);
    // a call's rows of r_, then its carry_rows() rows (a family that carries rows between layer runs)
    const size_t part = (size_t) std::max(streams(), draft_ ? 3 : 1) * rows_ * e_row +
                        (size_t) carry_rows() * rows_ * e_row;
    const float scale = embed_scale();
    float* const r0 = r_;
    const int64_t pos0 = pos_;
    const bool host = n_calls > 2;
    if (host && h_res_rows_ < n) {   // for this read's tokens and some more, so that a longer one seldom asks again
        hfree(h_res_);
        h_res_ = nullptr;
        h_res_rows_ = std::min(read_rows_, (n + 4095) / 4096 * 4096);
        h_res_ = (float*) hmalloc((size_t) h_res_rows_ * r_bytes, "pinned memory");
    }
    const auto home = [&](int c) { return h_res_ + (size_t) calls_[(size_t) c].at * r_row; };
    const auto half = [&](int c) { return r0 + (size_t) (host ? c % 2 : c) * part; };
    // call c's rows back into its half of r_, behind whatever the stream has there of the half's last call
    const auto fetch = [&](int c) {
        ck(cudaMemcpyAsync(half(c), home(c), (size_t) calls_[(size_t) c].m * r_bytes, cudaMemcpyHostToDevice,
                           cs(rs_)),
           "read");
        ck(cudaEventRecord((cudaEvent_t) ev_in_[c % 2], cs(rs_)), "read");
    };
    for (int c = 0; c < n_calls; ++c) {
        const Call& call = calls_[(size_t) c];
        // Two pinned buffers take turns (the grouped read's law, 2026-12-10): this call's fill overlaps
        // the call before's copy, and the stream waits only when a buffer is about to be refilled.
        float* hb = ((c & 1) && h_r2_ != nullptr) ? h_r2_ : h_r_;
        float* rows = host ? home(c) : hb;
        // Stays for the grouped loop's reason: h_r_ has writers outside a read, so its last copy is not provable
        // here; this path's own second buffer is the one that halves the refills.
        if (!host && c > 0 && (h_r2_ == nullptr || c >= 2))
            ck(cudaStreamSynchronize(cs(st_)), "embed");   // hb's last copy has left it
        if (pass_)
            std::memcpy(rows, pass_ + (size_t) (pos0 + call.at - pass_at_) * r_row, (size_t) call.m * r_bytes);
        for (int t = 0; t < call.m && !pass_; ++t) {
            float* r = rows + (size_t) t * r_row;
            if (!input(tokens[call.at + t], pos0 + call.at + t, r) && scale != 1.f)
                for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
        if (host) continue;
        ck(cudaMemcpyAsync(half(c), hb, (size_t) call.m * r_bytes, cudaMemcpyHostToDevice, cs(st_)), "embed");
    }
    if (host) {
        fetch(0);
        fetch(1);
    }
    // a turn for each layer run, and one for the model's output, which the draft block keeps a row of
    const int runs = visits();
    const int turns = runs + (draft_ && block_layer_ ? 1 : 0);
    shared_ahead_ = true;
    try {
        for (int k = 0, il = lo_; k < turns; ++k, il = next_layer(il)) {
            visit_ = k;
            // Between two turns the caller may give the read up.  The layers so far have the read's tokens in
            // their state and the others have not: the sequence cannot go on from here, nor from where it was.
            if (turn && k > 0 && !(*turn)(k, turns)) {
                // The rows stream's copies into h_res_ only have to be ordered against the card before the read
                // gives up, not drained: the arm lands them on st_ and the drain below proves them, so the host
                // pays one stream instead of two.  Off, today's drain of rs_ stands.
                if (host && event_sync) {
                    ck(cudaEventRecord(prompt_event(&ev_prompt_, "read"), cs(rs_)), "read");
                    ck(cudaStreamWaitEvent(cs(st_), prompt_event(&ev_prompt_, "read"), 0), "read");
                } else if (host) {
                    ck(cudaStreamSynchronize(cs(rs_)), "read");
                }
                // The arm's drain: it is ordered behind the rs_ wait above, so this one proves both streams.
                ck(cudaStreamSynchronize(cs(st_)), "read");
                shared_ahead_ = false;
                r_ = r0;
                carry_at(nullptr);
                stage_restore();
                pos_ = pos0;
                return false;
            }
            // the slice of the staging area this application of its physical layer uses: one a key while the card
            // has room, never a slice two overlapping layers would need at once
            if (!stage_more_.empty()) {
                const int key = stage_layer(il);
                const int slices = (int) stage_more_.size();
                stage_set_ = key >= 0 && key <= slices && key < (int) stage_set_il_.size() ? key : -1;
                stage_at_ = stage_set_ > 0 && stage_set_ <= slices ? stage_more_[(size_t) stage_set_ - 1] : nullptr;
            }
            for (int c = 0; c < n_calls; ++c) {
                const Call& call = calls_[(size_t) c];
                r_ = half(c);
                // the call's carried rows start after its token rows, above any row a token kernel reads
                if (carry_rows() > 0) carry_at(half(c) + (size_t) rows_ * r_row);
                pos_ = pos0 + call.at;
                tok_ = tokens + call.at;
                if (host) ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_in_[c % 2], 0), "read");
                if (k < runs) {
                    read_turn_ = turn; read_turn_k_ = k; read_turn_of_ = turns;
                    layer(il, call.m);
                    read_turn_ = nullptr;
                } else {
                    output_rows(0, call.m, hn_ + n_embd_);
                    draft_rows(tokens + call.at, ahead_pos_ == pos_ && tokens[call.at] == ahead_tok_ ? 1 : 0, call.m);
                    ++read_draft_calls_;
                }
                if (uint8_t* state = call.mark >= 0 ? marks[call.mark].state : nullptr) {
                    // Stays: as the grouped path's mark, the host copies this layer's state to its checkpoint.
                    ck(cudaStreamSynchronize(cs(st_)), "read");
                    const int64_t pos = pos_ + call.m;
                    if (k < runs) save_layer(il, pos, state);
                    if (k == turns - 1) {   // what no turn is for: a layer behind the model's, the last output
                        for (int j = n_layer_; j < (int) layers_.size(); ++j) save_layer(j, pos, state);
                        save_last(state);
                    }
                }
                // The card's work on the next call starts now.  This call's rows leave beside it, unless this was
                // the last turn, and the half is the next call's that uses it: the one two on, or the one with
                // this half at the next turn.  After the last turn the next card reads them.
                const bool last = k == turns - 1, out = last && next_;
                if (!host || (last && c + 2 >= n_calls && !out)) continue;
                ck(cudaEventRecord((cudaEvent_t) ev_out_[c % 2], cs(st_)), "read");
                ck(cudaStreamWaitEvent(cs(rs_), (cudaEvent_t) ev_out_[c % 2], 0), "read");
                if (!last || out)
                    ck(cudaMemcpyAsync(home(c), half(c), (size_t) call.m * r_bytes, cudaMemcpyDeviceToHost,
                                       cs(rs_)),
                       "read");
                if (!last || c + 2 < n_calls) fetch(c + 2 < n_calls ? c + 2 : c % 2);
            }
        }
        // Stays: the next card reads the rows the host holds in h_res_, so the host must hold every call's copy,
        // not merely the card's ordering of it (next_->read() runs on another card's own stream).
        if (host) ck(cudaStreamSynchronize(cs(rs_)), "read");
        if (next_ && !host) {   // the rows are in r_, a call's in each half
            float* h = pass_rows(n);
            for (int c = 0; c < n_calls; ++c)
                ck(cudaMemcpyAsync(h + (size_t) calls_[(size_t) c].at * r_row, half(c), calls_[(size_t) c].m * r_bytes,
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "the next card");
            // Stays: the rows are handed to next_->read() on another card, which this card's st_ cannot order,
            // so the host itself must have them.
            ck(cudaStreamSynchronize(cs(st_)), "the next card");
        }
    } catch (...) {
        // Stays (the read threw): nothing may still be copying a call's rows out when stage_restore() frees the
        // slices below, and an exception path is where an extra drain costs least.
        if (host) cudaStreamSynchronize(cs(rs_));
        shared_ahead_ = false;
        read_active_ = false;
        r_ = r0;
        carry_at(nullptr);
        stage_restore();
        pos_ = pos0;
        throw;
    }
    shared_ahead_ = false;
    r_ = r0;
    carry_at(nullptr);
    stage_restore();
    pos_ = pos0;
    if (next_) {
        next_->pass_ = host ? h_res_ : h_pass_;
        next_->pass_at_ = pos0;
        std::vector<Mark> on(marks, marks + n_marks);   // the next card's part of each state is after this one's
        for (Mark& m : on)
            if (m.state) m.state += card_state_bytes();
        if (!next_->read(tokens, n, on.data(), n_marks, asked)) {
            read_active_ = false;   // a cancelled read is not folded
            return false;
        }
    }
    pos_ = pos0 + n;
    stats_.tokens += n;
    if (policy_ && cache_gen_ >= 2 && pred_context_) policy_->context_accept(tokens, n);
    fold_read(n);
    return true;
}

}  // namespace hyper
