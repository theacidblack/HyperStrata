// src/hyper/arch/qwen4/runtime/engine/stage.cpp - the stage path of the Qwen4 engine, split out of engine.cpp.
#include "runtime/engine.hpp"
#include "runtime/cli/defaults.hpp"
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

namespace {

size_t up_to(size_t n, size_t grain) { return (n + grain - 1) / grain * grain; }

// HYPER_QWEN4_PREFILL_STAGE: the prompt chunk's staging plan.  Today (arm 0) every layer's copy is
// asked for, computed and joined inside that layer's turn: stage_read_next() joins the copy the layer
// before queued, calls plan_ahead() again, and the layer only then runs.  The chunk's expert set does
// not change inside a chunk -- the expert cache is frozen for the whole read (fold_read()/follow(0)
// run at read()'s ends) -- so the plan can be built once for every layer of the chunk, before the
// layer loop runs the first row, and each layer's copy then comes out of that plan.  A pure
// reordering: the same experts, the same bytes, the same launches, the same arithmetic.  Read once;
// default on; =0 restores today's per-layer ask byte for byte.
bool prefill_stage_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_PREFILL_STAGE");
        return !v || !*v ? cli::kEnvPrefillStageDefault : v[0] != '0';
    }();
    return on;
}

// One chunk's plan: the layer range, and for each layer the misses the copies will carry.  Thread
// local and reused: a chunk builds it in place, so a read allocates once and not once a chunk.
struct ChunkStagePlan {
    int first = -1;
    int last = -1;
    std::vector<std::vector<int32_t>> sets;
};
thread_local ChunkStagePlan t_chunk_plan;

bool plan_has(const ChunkStagePlan& plan, int il) {
    return plan.first >= 0 && il >= plan.first && il < plan.last && (size_t) (il - plan.first) < plan.sets.size();
}

}  // namespace


void Engine::ensure_stage() {
    if (!mmq_ || stage_) return;
    if (stage_wide_ > stage_narrow_) {
        vmm_reserve(stage_map_, stage_wide_ + 256 + kTail);
        // with the pool the buffer comes out of it, and out of the expert cache when the pool lacks the room
        if (pool_on_ && pool_claimed_ && exp_) {
            const size_t need = up_to(stage_narrow_ + 256 + kTail, pg_);
            if (need > vpool_bytes()) shrink_cache(need - vpool_bytes());
        }
        vmm_map(stage_map_, stage_narrow_ + 256 + kTail, SIZE_MAX, "the expert staging buffer");
        stage_ = (uint8_t*) stage_map_.base;
    } else {
        stage_ = (uint8_t*) dmalloc(stage_bytes_ + 256 + kTail, "the expert staging buffer");
    }
    for (int b = 0; b < 2; ++b) h_stage_[b] = (uint8_t*) hmalloc(chunk_bytes_, "pinned memory");
}

// A read of several calls copies each layer's experts that are not cached through the staging buffer, a round
// at a time, and again for each call: at 1 GiB, a layer of a recorded Q2_K (about 2.4 GiB) went through in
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
        // read_active_ is set before this call, so HYPER_QWEN4_PREFILL_ROOM lets the floor stand aside
        // for the read's own lend (cache_size.cpp, shrink_cache()).  The cut is given back by
        // narrow_stage() and the floor is restored before decode (prompt.cpp, end_prefill_phase()).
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

// Waits for the thread the ahead staging runs on: its fill, its copies and its bookkeeping are done when it returns.
void Engine::stage_join() {
    if (stage_th_.joinable()) stage_th_.join();
}

// The read's slices, in order: 0 is the buffer widen_stage() grew; 1.. are the extra slices read() mapped.
uint8_t* Engine::stage_slot_base(int slot) const {
    if (slot <= 0) return stage_;
    return stage_more_[(size_t) slot - 1];
}

void Engine::stage_read_join() {
    if (read_stage_th_.joinable()) read_stage_th_.join();
    read_stage_il_ = -1;
    read_stage_slot_ = -1;
}

// Queue the copy of `il` into its slice.  The caller has written the slice's il and expert list, so the call
// that runs before the copy lands finds them; the copy itself waits only on the slice's last reader, so it
// overlaps whatever the card is already doing on st_ and completes before the layer's own launch needs it.
void Engine::stage_read_queue(int il, int slot, int n) {
    if (slot < 0 || slot >= (int) ev_slot_free_.size()) return;
    Layer& L = layers_[(size_t) il];
    if (!L.moe || !batched(L, n) || all_cached()) return;
    // The chunk's plan, when there is one, stands for plan_ahead(): the cache did not move since it
    // was built, so this layer's misses are the ones it already holds.  Arm 0 recomputes them here,
    // exactly as before.
    if (plan_has(t_chunk_plan, il)) L.ahead = t_chunk_plan.sets[(size_t) (il - t_chunk_plan.first)];
    else plan_ahead(L, il);
    if (L.ahead.empty()) return;
    if (slot >= 0 && slot < (int) stage_set_il_.size()) {
        if (stage_set_il_[(size_t) slot] == il && stage_set_ahead_[(size_t) slot] == L.ahead) return;  // there already
        stage_set_ahead_[(size_t) slot] = L.ahead;
        stage_set_il_[(size_t) slot] = il;
    }
    std::vector<int32_t> ids(L.ahead.begin(), L.ahead.end());
    read_stage_il_ = il;
    read_stage_slot_ = slot;
    read_stage_th_ = std::thread([this, il, slot, ids] {
        cudaSetDevice(device_);   // a thread starts on card 0
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_slot_free_[(size_t) slot]), "expert staging");
        stage(layers_[(size_t) il], ids.data(), (int) ids.size(), up_, true, stage_slot_base(slot), false);
        ck(cudaEventRecord((cudaEvent_t) ev_slot_[(size_t) slot], cs(up_)), "expert staging");
    });
}

// The read's first layer, before the turn loop: its copy runs now and is joined at the first stage_read_next().
// HYPER_QWEN4_PREFILL_STAGE: the whole chunk's plan is built here too, for every layer the read will run,
// while the chunk's first row has not been through a single layer, so no layer computes before its set is
// known.  A layer outside the plan (or arm 0) recomputes its own, as before.
void Engine::stage_read_start(int il, int n) {
    if (!read_lookahead_ || il < 0 || il >= (int) layers_.size()) return;
    if (prefill_stage_on() && hi_ > il) {
        t_chunk_plan.first = il;
        t_chunk_plan.last = std::min(hi_, (int) layers_.size());
        const size_t count = (size_t) (t_chunk_plan.last - il);
        if (t_chunk_plan.sets.size() != count) t_chunk_plan.sets.resize(count);
        for (size_t j = 0; j < count; ++j) {
            const int jl = il + (int) j;
            Layer& P = layers_[(size_t) jl];
            std::vector<int32_t>& set = t_chunk_plan.sets[j];
            set.clear();
            if (!P.moe || !batched(P, n) || all_cached()) continue;
            plan_ahead(P, jl);
            set.assign(P.ahead.begin(), P.ahead.end());
        }
    } else {
        t_chunk_plan.first = -1;
        t_chunk_plan.last = -1;
    }
    stage_read_queue(il, stage_layer(il), n);
}

// The layer about to run has its copy in flight from the layer before; join it so its host bookkeeping is
// visible, then queue the layer after so its copy runs under this one.  A copy still short of the layer's
// launch is waited for by moe_rows() on its slice's event, never here.
void Engine::stage_read_next(int il, int next_il, int n) {
    if (!read_lookahead_) return;
    stage_read_join();
    if (next_il < 0 || next_il >= (int) layers_.size()) return;
    stage_read_queue(next_il, stage_layer(next_il), n);
}

void Engine::stage_events_make(int slots) {
    stage_events_free();
    if (slots < 2) return;
    ev_slot_.assign((size_t) slots, nullptr);
    ev_slot_free_.assign((size_t) slots, nullptr);
    for (int s = 0; s < slots; ++s) {
        ck(cudaEventCreateWithFlags((cudaEvent_t*) &ev_slot_[(size_t) s], cudaEventDisableTiming), "expert staging");
        ck(cudaEventCreateWithFlags((cudaEvent_t*) &ev_slot_free_[(size_t) s], cudaEventDisableTiming),
           "expert staging");
        // a slice never used yet is free, and waiting on a recorded event costs nothing
        ck(cudaEventRecord((cudaEvent_t) ev_slot_[(size_t) s], cs(st_)), "expert staging");
        ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[(size_t) s], cs(st_)), "expert staging");
    }
}

void Engine::stage_events_free() {
    for (void* e : ev_slot_) if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : ev_slot_free_) if (e) cudaEventDestroy((cudaEvent_t) e);
    ev_slot_.clear();
    ev_slot_free_.clear();
}

// m experts from the mapped file into the staging buffer: gate and up of each back to back from the start, the
// downs after them.  The two pinned buffers take turns, so the workers fill one while the other uploads.  `alone`:
// stagers_ fill them, while the workers compute experts.
void Engine::stage(const Layer& L, const int32_t* experts, int m, void* stream, bool alone, uint8_t* dst,
                   bool own) {
    // one pair of pinned buffers: the read's lookahead and a round re-staged by a call must not fill them at once
    std::lock_guard<std::mutex> io(stage_io_m_);
    uint8_t* const base = dst ? dst : stage_base();
    // whatever the buffer (or the read's slice of it) held, it holds other experts now.  A lookahead copy into
    // its own slice leaves the single-buffer bookkeeping to the thread that owns that slice.
    if (own) {
        if (stage_set_ >= 0 && stage_set_ < (int) stage_set_il_.size()) stage_set_il_[(size_t) stage_set_] = -1;
        staged_il_ = -1;
    }
    const int il = (int) (&L - layers_.data());
    const size_t step = L.gu_step, down_at = pad((size_t) m * step);
    const int per = std::max(1, (int) (chunk_bytes_ / (step + L.d_bytes)));
    // HYPER_STAGE_INFO: every staging round, counted wherever it is asked for, and the weight bytes it moves.
    ++stage_copies_;
    if (il >= 0 && il < (int) stage_seen_.size()) {
        if (stage_seen_[(size_t) il]) ++stage_recopy_;
        else stage_seen_[(size_t) il] = 1;
    }
    stage_moved_ += (size_t) m * (step + L.d_bytes);
    for (int j0 = 0; j0 < m; j0 += per) {
        const size_t c = (size_t) std::min(per, m - j0);
        stage_turn_ ^= 1;
        uint8_t* h = h_stage_[stage_turn_];
        const cudaEvent_t left = (cudaEvent_t) ev_stage_[stage_turn_];
        // A round usually finds this buffer's last upload long gone, so the event is asked before it is blocked
        // on: the wait is paid only when the copy is really still writing the buffer that is about to be refilled.
        if (stage_round_wait((int) cudaEventQuery(left)) == StageWait::kBlock) {
            (void) cudaGetLastError();   // cudaErrorNotReady from a query is not an error
            ck(cudaEventSynchronize(left), "expert staging");
        }
        // Under the RAM budget an expert outside kept_ comes from its pool_ slot, or else from the file, not the
        // mapping (read_file()).  Nothing takes a slot while a prompt batch is read.
        const auto put = [&](void* dst, const void* src, size_t bytes) {
            if (stream_stage_) stage_copy_streaming(dst, src, bytes);
            else std::memcpy(dst, src, bytes);
        };
        // One task an expert.  A RAM-pool expert keeps gate, up and down back to back, so its gate and up are one
        // larger copy and its down another (HYPER_STAGE_AB=0 restores the three).  The others read the layer's
        // three tensors through the mapping, or from the files when the mapping's pages were dropped.
        const auto copy = [&](int i) {
            const size_t j = (size_t) i, e = (size_t) experts[(size_t) j0 + j];
            const uint8_t* in = pool_has(il, (int) e);
            StagePiece piece[3];
            const int np = stage_pieces(in != nullptr, stage_ab_, j, c, step, L.gu2(), L.gu_bytes, L.u_bytes,
                                        L.d_bytes, piece);
            const bool mapped = !pool_ || kept_[(size_t) il * n_expert_ + e];
            for (int k = 0; k < np; ++k) {
                if (in) {
                    put(h + piece[k].dst, in + piece[k].src, piece[k].bytes);
                    continue;
                }
                const uint8_t* src = piece[k].from == 0 ? L.exp_gate + e * L.gu_stride
                                   : piece[k].from == 1 ? L.exp_up + e * L.u_stride
                                                        : L.exp_down + e * L.d_bytes;
                // read_file() writes into the destination itself when the mapping's pages are gone
                if (mapped || !read_file(h + piece[k].dst, src, piece[k].bytes))
                    put(h + piece[k].dst, src, piece[k].bytes);
            }
        };
        (alone ? *stagers_ : *workers_).run((int) c, copy);
        ck(cudaMemcpyAsync(base + (size_t) j0 * step, h, c * step, cudaMemcpyHostToDevice, cs(stream)),
           "expert staging");
        ck(cudaMemcpyAsync(base + down_at + (size_t) j0 * L.d_bytes, h + c * step, c * L.d_bytes,
                           cudaMemcpyHostToDevice, cs(stream)),
           "expert staging");
        ck(cudaEventRecord(left, cs(stream)), "expert staging");
    }
    ck(cudaMemsetAsync(base + down_at + (size_t) m * L.d_bytes, 0, kTail, cs(stream)), "expert staging");
}

}  // namespace hyper
