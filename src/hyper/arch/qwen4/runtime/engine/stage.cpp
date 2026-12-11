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
#include <memory>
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

// HYPER_QWEN4_READ_TRACE lands here too (2026-12-11, round 4).  The read's lookahead copy is joined and queued in
// this file, on a thread of its own: a crash inside that thread leaves no line of its own, and the read's last
// printed boundary is then the group's `embed`, one step short of `layer-enter`.  One line a turn names the layer
// joined, the layer queued, its slice, whether the filler pool exists and whether a thread was started, so the
// next log says which side of the join died.  Off unless the value is exactly "1"; it decides no branch.
bool stage_read_trace_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_READ_TRACE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

void stage_read_trace(const char* at, int il, int next_il, int slot, int slices, int pool, int joined, int queued) {
    if (!stage_read_trace_on()) return;
    std::fprintf(stderr,
                 "hyper: qwen4 read trace: %s il=%d next=%d slot=%d slices=%d pool=%d joined=%d queued=%d\n", at,
                 il, next_il, slot, slices, pool, joined, queued);
}

// Record on the compute stream st_ without ever landing mid-capture (2026-12-11 capture hardening, the
// record_swap_guard discipline of experts.cpp): an EventRecord on st_ while the engine thread holds a
// ThreadLocal capture open invalidates that capture (901 at the next launch), from any thread. The cheap
// flag spin runs outside capture_m_ first; check-and-record is then atomic against BeginCapture under the
// lock, and record() holds capture_m_ only across set+begin and each clear, never across capture work, so
// the spin ends. The sole callers (stage_events_make, stage_ring_ensure) are read setup on the engine
// thread, outside record(), so the spin only ever waits out a capture already in progress elsewhere.
// Closed capture: records exactly as the direct calls did, plus one flag load and one lock.
cudaError_t record_stream_polite(cudaStream_t st, const std::atomic<bool>& capture_open, std::mutex& capture_m,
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
    // Bounded by the slice list itself, not by the events beside it (2026-12-11).  A caller that got past the
    // queue guard always lands here with a real slice; this is the belt for a stale table, and a zero pointer is
    // a copy into the single buffer, never a read of the vector's end.
    return (size_t) slot <= stage_more_.size() ? stage_more_[(size_t) slot - 1] : stage_;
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
    // The slot names both an event and a slice, and the two tables are written at one place (read(), from
    // stage_more_), so they agree while the read is healthy.  A slot that names an event but has no buffer would
    // take stage_slot_base() past the end of stage_more_ and hand a raw pointer to stage(); the copy thread would
    // then write through whatever the neighbouring allocation holds.  Refuse such a slot by name instead: the
    // layer stages in the single buffer, which is the correct answer, never a wild pointer (2026-12-11).
    if (slot > 0 && (size_t) slot > stage_more_.size()) {
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr,
                         "hyper: qwen4: staging slice %d has no buffer (%zu slices); the layer stages in the "
                         "single buffer\n",
                         slot, stage_more_.size());
        }
        return;
    }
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
    // The lookahead copy fills its rounds on a pool of its own: stage_read_queue() calls stage(..., alone=true),
    // which reads stagers_.  Make it here, on the read's own thread, before the first copy thread exists.  Nothing
    // else can make it in time: prefetch_moe_layer() stands aside for the whole lookahead read (read_lookahead_),
    // and moe_rows()' copy is reached inside layer 0, which runs after this copy is joined.  A copy thread that
    // found no pool dereferenced a null stagers_ - a host 0xC0000005 with no line of its own, landing between the
    // group's `embed` copy and `layer-enter` in the reader's thread (2026-12-11, round 4).
    if (!stagers_)
        stagers_ = std::make_unique<Workers>(stage_ab_ ? stage_fill_threads(workers_ ? workers_->threads() : 8) : 4);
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
    const bool joined = read_stage_th_.joinable();
    stage_read_join();
    const bool in_range = next_il >= 0 && next_il < (int) layers_.size();
    const int slot = in_range ? stage_layer(next_il) : -1;
    if (in_range) stage_read_queue(next_il, slot, n);
    // The probe line: the layer this turn joins, the layer it queues, the slice, the filler pool, and whether
    // each of the two happened.  A thread that dies inside the copy leaves this as the last line, never nothing.
    stage_read_trace("stage-next", il, next_il, slot, (int) stage_more_.size(), stagers_ ? 1 : 0, joined ? 1 : 0,
                     in_range && read_stage_th_.joinable() ? 1 : 0);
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
        ck(record_stream_polite(cs(st_), capture_open_, capture_m_, (cudaEvent_t) ev_slot_[(size_t) s]),
           "expert staging");
        ck(record_stream_polite(cs(st_), capture_open_, capture_m_, (cudaEvent_t) ev_slot_free_[(size_t) s]),
           "expert staging");
    }
}

void Engine::stage_events_free() {
    for (void* e : ev_slot_) if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : ev_slot_free_) if (e) cudaEventDestroy((cudaEvent_t) e);
    ev_slot_.clear();
    ev_slot_free_.clear();
}

namespace {

// The ring's card side: STAGE pinned buffers, a done and a free event per slot, the copy stream the DMAs run on,
// and per slot the base they land in - the engine's staging slice when a group binds one, else a buffer of the
// ring's own.  The compute stream is st_, so a copy never serialises against it.
class CudaStageRing final : public StageRingGpu {
public:
    cudaStream_t copy = nullptr;
    cudaStream_t compute = nullptr;
    std::vector<uint8_t*> dev;      ///< the base copy_dma_at() lands in this slot (its own buffer, or the engine's slice)
    std::vector<uint8_t*> own;      ///< the slot's own buffer, mapped on first use and only when a group does not bind
    std::vector<int> slice;         ///< per slot: the engine slice whose free event orders the copy (-1: own event)
    std::vector<cudaEvent_t> done, free_event;
    const std::vector<void*>* slice_free = nullptr;   ///< the engine's per-slice free events (ev_slot_free_)

    void copy_wait_free(int slot) override {
        const int s = slice[(size_t) slot];
        // A bound group lands where a layer reads: its ordering is the slice's own free event, recorded by the
        // consumer after the staged rounds, so the DMA can never land under the layer that is reading it.
        if (s >= 0 && slice_free != nullptr && s < (int) slice_free->size() && (*slice_free)[(size_t) s]) {
            ck(cudaStreamWaitEvent(copy, (cudaEvent_t) (*slice_free)[(size_t) s]), "the staging ring");
            return;
        }
        ck(cudaStreamWaitEvent(copy, free_event[(size_t) slot]), "the staging ring");
    }
    void copy_dma(int slot, const void* pinned, std::size_t bytes) override {
        ck(cudaMemcpyAsync(dev[(size_t) slot], pinned, bytes, cudaMemcpyHostToDevice, copy), "the staging ring");
    }
    void copy_dma_at(int slot, std::size_t offset, const void* pinned, std::size_t bytes) override {
        ck(cudaMemcpyAsync(dev[(size_t) slot] + offset, pinned, bytes, cudaMemcpyHostToDevice, copy),
           "the staging ring");
    }
    void copy_bind(int slot, void* dst_base, int bound_slice) override {
        if (dst_base != nullptr) {
            dev[(size_t) slot] = (uint8_t*) dst_base;
            slice[(size_t) slot] = bound_slice;
            return;
        }
        slice[(size_t) slot] = -1;
        if (own[(size_t) slot] == nullptr) {   // only a private-slot group pays for a buffer of its own
            // cudaMalloc rather than Engine::dmalloc: this class sits outside the engine's member scope, and
            // stage_ring_free() returns the buffer to the driver itself (and no-ops the dev_allocs_ erase).
            void* p = nullptr;
            ck(cudaMalloc(&p, stage_bytes ? stage_bytes : 256), "the staging ring");
            own[(size_t) slot] = (uint8_t*) p;
        }
        dev[(size_t) slot] = own[(size_t) slot];
    }
    void copy_done(int slot) override { ck(cudaEventRecord(done[(size_t) slot], copy), "the staging ring"); }
    void compute_wait(int slot) override {
        ck(cudaStreamWaitEvent(compute, done[(size_t) slot]), "the staging ring");
    }
    void compute_release(int slot) override {
        // A bound slot's release is the engine's own slice free event, recorded by the consumer after it read
        // the layer; recording a second one here would free the slot while the layer still reads it.
        if (slice[(size_t) slot] >= 0) return;
        ck(cudaEventRecord(free_event[(size_t) slot], compute), "the staging ring");
    }
    std::size_t stage_bytes = 0;
    // The ring has no host sync.  Present only so the host fake can count one and fail the test.
    void host_sync() override {}
};

}  // namespace

// The ring's buffers and events, on the first seam call of a run.  The buffers are the engine's own
// allocations (host_allocs_/dev_allocs_), so they go with the engine; the events and the copy stream are
// this object's and stage_ring_free() ends them.  False leaves the caller on the old path.
bool Engine::stage_ring_ensure() {
    if (stage_ring_dev_) return true;
    if (stage_bytes_ == 0 || st_ == nullptr) return false;
    auto* d = new CudaStageRing();
    d->compute = cs(st_);
    stage_ring_dev_ = d;
    stage_ring_slot_bytes_ = stage_bytes_;
    stage_ring_pins_.assign((size_t) kStageRingSlots, nullptr);
    d->stage_bytes = stage_bytes_;
    d->own.assign((size_t) kStageRingSlots, nullptr);
    d->dev.assign((size_t) kStageRingSlots, nullptr);
    d->slice.assign((size_t) kStageRingSlots, -1);
    d->done.assign((size_t) kStageRingSlots, nullptr);
    d->free_event.assign((size_t) kStageRingSlots, nullptr);
    // the read's per-slice free events: a group bound to a slice is ordered by that slice's event, not the ring's
    if (!ev_slot_free_.empty()) d->slice_free = &ev_slot_free_;
    bool ok = true;
    ck(cudaStreamCreateWithFlags(&d->copy, cudaStreamNonBlocking), "the staging ring");
    for (int s = 0; s < kStageRingSlots && ok; ++s) {
        stage_ring_pins_[(size_t) s] = (uint8_t*) hmalloc(stage_ring_slot_bytes_, "the staging ring");
        ok = cudaEventCreateWithFlags(&d->done[(size_t) s], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&d->free_event[(size_t) s], cudaEventDisableTiming) == cudaSuccess;
        if (!ok) break;
        // a slot never used yet is free; a recorded free event costs nothing to wait on
        ck(record_stream_polite(d->compute, capture_open_, capture_m_, d->free_event[(size_t) s]),
           "the staging ring");
    }
    if (!ok) {
        stage_ring_free();
        return false;
    }
    stage_ring_.reset(d, stage_ring_pins_.data(), stage_ring_slot_bytes_);
    return true;
}

// Ends the ring's events and its copy stream, and gives back the pinned buffers and any slot buffer of its own.
// The stream is drained first so no DMA outlives the events it records.  The ring is rebuilt on the next read.
void Engine::stage_ring_free() {
    auto* d = (CudaStageRing*) stage_ring_dev_;
    if (!d) return;
    if (d->copy) cudaStreamSynchronize(d->copy);
    for (cudaEvent_t e : d->done) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : d->free_event) if (e) cudaEventDestroy(e);
    if (d->copy) cudaStreamDestroy(d->copy);
    for (uint8_t* p : stage_ring_pins_) {
        if (!p) continue;
        cudaFreeHost(p);
        host_allocs_.erase(std::remove(host_allocs_.begin(), host_allocs_.end(), (void*) p), host_allocs_.end());
    }
    for (uint8_t* p : d->own) {
        if (!p) continue;
        cudaFree(p);
        dev_allocs_.erase(std::remove(dev_allocs_.begin(), dev_allocs_.end(), (void*) p), dev_allocs_.end());
    }
    delete d;
    stage_ring_dev_ = nullptr;
    stage_ring_pins_.clear();
}

// HYPER_QWEN4_STAGE_RING seam.  One call per ring group, in order, from the prompt path that uses the ring: group
// 0 starts the ring and issues group 0, every call waits the compute stream on the group's slot and issues the copy
// for group + 1.  It never synchronises the host.  Returns the device base holding the group's experts, or nullptr
// (arm off, or the ring could not stage it) so the caller keeps today's path.
//
// ONE AHEAD, NOT kStageRingLookahead.  The ring's own slots would carry two; the engine's slices are two, and a
// group lands in the slice its layer reads, so a second same-parity group issued now would be ordered by a free
// event the layer under way has not recorded yet.  One ahead is the deepest the slice model can take safely.
uint8_t* Engine::stage_ring_group(int group, int groups, const StageRingCopy* copies) {
    if (!stage_ring_arm_enabled()) return nullptr;
    if (copies == nullptr || groups <= 0 || group < 0 || group >= groups) return nullptr;
    if (!stage_ring_ensure()) return nullptr;
    auto* d = (CudaStageRing*) stage_ring_dev_;
    if (group == 0) {
        stage_ring_.start(groups);
        stage_ring_.issue(0, copies[0]);
    }
    const int slot = stage_ring_.consume(group);
    if (slot < 0) return nullptr;
    const int next = group + 1;
    if (next < groups) stage_ring_.issue(next, copies[next]);
    return d->dev[(size_t) slot];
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
            if (capture_open_.load(std::memory_order_acquire)) {
                // Polite wait (2026-12-11 capture hardening): cudaEventSynchronize is illegal from any
                // thread while a ThreadLocal capture is open (901 invalidates the graph; experts.cpp's
                // wait_event_polite takes the same query-spin for the follower's pin waits). stage() is
                // reachable from the staging threads, so while a capture is open this leg query-spins:
                // cudaEventQuery is a non-blocking status read, legal during capture and foreign threads.
                cudaError_t q = cudaErrorNotReady;
                while ((q = cudaEventQuery(left)) == cudaErrorNotReady) std::this_thread::yield();
                (void) cudaGetLastError();
                ck(q, "expert staging");
            } else {
                ck(cudaEventSynchronize(left), "expert staging");
            }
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
        // A copy thread must never dereference a pool nobody made.  stage_read_start() creates it before the
        // first thread exists (2026-12-11, round 4: a null stagers_ here was the read's 0xC0000005, in a thread
        // with no line of its own).  A thread that still finds none fills the round on its own stack, byte for
        // byte, instead of walking through a null Workers.
        if (alone && !stagers_) {
            for (int i = 0; i < (int) c; ++i) copy(i);
        } else {
            (alone ? *stagers_ : *workers_).run((int) c, copy);
        }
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
