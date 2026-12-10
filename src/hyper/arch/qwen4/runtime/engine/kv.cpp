// src/hyper/arch/qwen4/runtime/engine/kv.cpp - the kv path of the Qwen4 engine, split out of engine.cpp.
#include "runtime/engine.hpp"
#include "runtime/engine/graph_split.hpp"
#include <cuda.h>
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

void cu_ck(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    throw std::runtime_error(std::string(what) + ": " + (s ? s : "a CUDA driver error"));
}

size_t up_to(size_t n, size_t grain) { return (n + grain - 1) / grain * grain; }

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

void Engine::vmm_reserve(Mapped& m, size_t bytes) {
    CUdeviceptr p = 0;
    m.reserved = up_to(std::max<size_t>(bytes, 1), pool_on_ ? pg_ : grain_);   // a whole number of pool handles
    cu_ck(cuMemAddressReserve(&p, m.reserved, 0, 0, 0), "reserving addresses for VRAM");
    m.base = p;
}

// The pool: `bytes` of VRAM as handles of pg_ bytes, kept until the engine ends.  Creating a handle takes its VRAM
// (measured on Windows HIP: the card's free figure drops at the create, before anything is mapped), so what is
// claimed here is the engine's from now on.  The card may have less: the pool is what it could give.
void Engine::vpool_claim(size_t bytes) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    vpool_.reserve(vpool_.size() + bytes / pg_ + 1);
    for (size_t got = 0; got + pg_ <= bytes; got += pg_) {
        CUmemGenericAllocationHandle h = 0;
        if (cuMemCreate(&h, pg_, &prop, 0) != CUDA_SUCCESS) {
            (void) cudaGetLastError();
            break;
        }
        vpool_.push_back(h);
    }
}

// The pool sized by what the OS lets this process have, where the OS says (Windows: the video memory budget).  The
// budget is not a constant: it fell from 7,383 to 6,975 MiB on an 8 GB card while this engine claimed 3.6 GiB, and a
// process that is over it has memory moved out to system RAM (150 MiB over: 2.4 GB moved, decode at 6 tokens/s).  So
// handles are created a step at a time and the budget and the usage are read again before each step, until what is
// left under the budget is `margin`: the room for what the engine allocates after the pool (recorded launches, library
// work space) and the desktop's growth.  False when there is no budget to read (elsewhere than Windows): the caller
// sizes the pool from the card's free VRAM.
bool Engine::vpool_claim_to_budget(size_t margin, size_t limit, size_t& claimed) {
    claimed = 0;
    char luid[8] = {};   // the adapter identity DXGI matches; filled on Windows, unused elsewhere
    uint64_t budget = 0, usage = 0;
    std::string why;
#ifdef _WIN32
    // The budget is Windows': DXGI finds its adapter by LUID.  A LUID is an adapter identity, not a
    // lane or a capability, so no tier row can stand for it and the budget API itself is the gate.
    // cudaDeviceGetLuid is gone from CUDA 13's runtime; the driver call reads the same eight bytes
    // without a cudaDeviceProp, and the context is already up when this runs.
    unsigned int node_mask = 0;
    CUdevice cu_dev = 0;
    if (cuDeviceGet(&cu_dev, device_) != CUDA_SUCCESS || cuDeviceGetLuid(luid, &node_mask, cu_dev) != CUDA_SUCCESS) {
        return false;
    }
    if (!hyper::platform::gpu_local_memory_budget(luid, budget, usage, why)) return false;
#else
    // No DXGI budget elsewhere: the caller sizes the pool from the card's free VRAM (the fallback).
    return false;
#endif
    const size_t step = size_t(256) << 20;
    for (;;) {
        if (!hyper::platform::gpu_local_memory_budget(luid, budget, usage, why)) break;
        const uint64_t keep = (uint64_t) margin + pg_;
        if (budget <= usage + keep || vpool_bytes() + pg_ > limit) break;   // at the budget, or all the model can use
        const size_t room = std::min<uint64_t>({budget - usage - margin, step, limit - vpool_bytes()});
        const size_t before = vpool_.size();
        vpool_claim(room);
        claimed += (vpool_.size() - before) * pg_;
        if (vpool_.size() - before < room / pg_) break;   // the card had no more
    }
    return true;
}

// What the attention caches take for one step of their growth (cover() maps kKvGrow rows at a time, in handles of the
// pool's size): the room the pool keeps for the next one.
size_t Engine::kv_step_bytes() const {
    size_t b = 0;
    for (const Kv& k : kv_) b += up_to((size_t) ((kKvGrow + k.per - 1) / k.per) * k.bytes, pg_);
    return b;
}

// CUDA has a piece's pages in place before cuMemMap returns, so there is no queued page-table update
// to wait for.  The wait this held was ROCm's; the HIP path is gone and no build compiles it.  The
// declaration stays in engine.hpp, and the call sites went with the arm.
void Engine::vmm_settle() {}

// VRAM for the first `bytes` of m, in pieces of at most `piece` bytes.  Throws std::runtime_error.
void Engine::vmm_map(Mapped& m, size_t bytes, size_t piece, const char* what) {
    // With the pool a piece is one of its handles and comes from it, never from the card; a map it cannot serve
    // throws as a card that has no more VRAM does
    if (pool_on_) piece = pg_;
    bytes = std::min(up_to(bytes, pool_on_ ? pg_ : grain_), m.reserved);
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    piece = std::max(grain_, piece / grain_ * grain_);
    while (m.mapped < bytes) {
        const size_t n = std::min(bytes - m.mapped, piece);
        CUmemGenericAllocationHandle h = 0;
        // A handle of the pool when it has one.  Before fill_expert_cache() claims the pool, or in a model that has no
        // expert cache to claim it, a map with the pool empty still creates its handle, of the pool's size, and the
        // handle joins the pool when it is unmapped; once the pool is claimed an empty one means the card has no more.
        if (pool_on_ && !vpool_.empty()) {
            h = vpool_.back();
            vpool_.pop_back();
        } else if (pool_on_ && pool_claimed_) {
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        } else if (cuMemCreate(&h, n, &prop, 0) != CUDA_SUCCESS) {
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        }
        const CUdeviceptr at = m.base + m.mapped;
        const CUresult mapped = cuMemMap(at, n, 0, h, 0);
        if (mapped != CUDA_SUCCESS) {
            if (pool_on_) vpool_.push_back(h);
            else cuMemRelease(h);
        }
        cu_ck(mapped, "mapping VRAM");
        m.pieces.emplace_back(h, n);
        m.mapped += n;
        const CUresult acc = cuMemSetAccess(at, n, &access, 1);
        if (acc != CUDA_SUCCESS) {   // HIP hands out the physical pages here, not at create: the card may not have
            cuMemUnmap(at, n);       // them even though the addresses do.  Leave m as it was and say no.
            if (pool_on_) vpool_.push_back(h);
            else cuMemRelease(h);
            m.pieces.pop_back();
            m.mapped -= n;
            (void) cudaGetLastError();   // HIP's failed SetAccess leaves a sticky error: do not let it escape with the throw
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        }
        // A handle the pool kept holds what its last map left in it, expert bytes or old rows, where a created one
        // comes zeroed from the system.  Rows nothing has written yet are read by the kernels' tiles (the causal mask
        // does not stop a NaN from them), so a piece is zeroed as it is mapped.  Not the staging buffer: its uploads
        // run on another stream, and everything it holds is written before it is read.
        if (pool_on_ && &m != &stage_map_) zero_vram((void*) at, n);
    }
}

// Gives back the pieces of m that lie past its first `bytes`.  The card must be done with them.
void Engine::vmm_unmap(Mapped& m, size_t bytes) {
    while (!m.pieces.empty() && m.mapped - m.pieces.back().second >= bytes) {
        const auto [h, n] = m.pieces.back();
        m.mapped -= n;
        m.pieces.pop_back();
        cu_ck(cuMemUnmap(m.base + m.mapped, n), "unmapping VRAM");
        if (pool_on_) vpool_.push_back(h);   // kept: the next map of any region takes it
        else cu_ck(cuMemRelease(h), "unmapping VRAM");
    }
    // CUDA keeps a released piece the process's while its addresses are reserved, which is the state the
    // slots and the recorded launches rely on.  The old ROCm arm that freed and re-reserved the addresses
    // is gone with the HIP path; no build compiles it.
}

void* Engine::kv_alloc(size_t bytes, int per) {
    if (again_ != SIZE_MAX) return bufs_.at(again_++).p;
    const size_t all = (size_t) ((opt_.max_context + per - 1) / per) * bytes;
    void* p = nullptr;
    if (!vmm_ || !opt_.kv_grow) {
        p = dmalloc(all, "the attention cache");
    } else {
        Kv k;
        k.bytes = bytes;
        k.per = per;
        vmm_reserve(k, all);
        kv_.push_back(std::move(k));
        p = (void*) kv_.back().base;
    }
    bufs_.push_back({p, bytes, per});
    return p;
}

void* Engine::seq_alloc(size_t bytes, const char* what) {
    if (again_ != SIZE_MAX) return bufs_.at(again_++).p;
    void* p = dmalloc(bytes, what);
    bufs_.push_back({p, bytes, 0});
    return p;
}

// S4b seq-table producer (design sections 2-3): publish sequence s's state/KV bases into the immortal
// device seq table, one entry uploaded on st_, version++ a publish.  Called from park_bound() (the seq
// just parked into seqs_[s]) and take_bound() (the seq just bound: its stored entry is exchanged into the
// members, so a null stored field falls back to the bound members, exactly seq_state()/seq_buf()'s split
// below).  Arm off (HYPER_QWEN4_GRAPH_SPLIT, the S4a gate) is zero alloc and zero fill.
// S4d slice D4 (design section 3, option A): the same publish also writes every base the plan handed the
// sequence into SeqTabRow::buf, in plan order, so a consumer names a request index instead of guessing an
// offset between separate allocations.
void Engine::seqtab_publish(int s) {
    if (!qwen4::graph_split::armed()) return;
    if (s < 0 || s >= (int) seqs_.size()) return;
    if (d_seqtab_ == nullptr) {
        const int n = (int) seqs_.size();
        if (n == 0) return;
        d_seqtab_ = (SeqTabRow*) dmalloc((size_t) n * sizeof(SeqTabRow), "step seq table");
        h_seqtab_ = (SeqTabRow*) hmalloc((size_t) n * sizeof(SeqTabRow), "pinned memory");
        std::memset(h_seqtab_, 0, (size_t) n * sizeof(SeqTabRow));
        seqtab_seqs_ = n;
    }
    if (s >= seqtab_seqs_)
        throw std::logic_error("seqtab_publish: sequence " + std::to_string(s) + " is outside the immortal seq table (" +
                               std::to_string(seqtab_seqs_) + "); grow = new table (design section 3)");
    const Seq& q = seqs_[(size_t) s];
    SeqTabRow& t = h_seqtab_[s];
    t.state = (uint64_t) (uintptr_t) (q.state != nullptr ? q.state : (s == bound_ ? state_ : nullptr));
    t.kv = (uint64_t) (!q.kv.empty() ? q.kv[0].base : (s == bound_ && !kv_.empty() ? kv_[0].base : 0ULL));
    t.idx = 0;  // no single named indexer-base field in Seq/bufs_; reserved, never guessed (S4c+ blocker)
    // A parked sequence's bases are in its place; the bound one's are the members, because take_bound() has
    // just exchanged them out of seqs_[s] (the same split the two words above and seq_buf() take).
    const std::vector<Buf>& bases = !q.bufs.empty() ? q.bufs : bufs_;
    if (seqtab_bases_ == 0) seqtab_bases_ = (int) bases.size();
    // The widest plan this engine builds is 11 attention blocks x 5 CacheRequests + 2 PLE = kSeqTabBaseCap;
    // a wider one, or a sequence whose base count is not the shape's (a bind replays one plan), is refused by
    // name instead of overflowing the fixed array: no base is published for it and the table stays disarmed.
    if ((int) bases.size() > kSeqTabBaseCap || (int) bases.size() != seqtab_bases_) {
        if (!seqtab_disarmed_)
            std::fprintf(stderr, "hyper: qwen4exp: seq table disarmed: a sequence has %d cache bases, the shape's %d "
                                 "(cap %d); every consumer keeps today's host argument\n",
                         (int) bases.size(), seqtab_bases_, kSeqTabBaseCap);
        seqtab_disarmed_ = true;
        std::memset(t.buf, 0, sizeof(t.buf));
    } else {
        for (size_t i = 0; i < bases.size(); ++i) t.buf[i] = (uint64_t) (uintptr_t) bases[i].p;
    }
    ++seqtab_gen_;
    ck(cudaMemcpyAsync(h_seqtab_ + s, d_seqtab_ + s, sizeof(SeqTabRow), cudaMemcpyHostToDevice, cs(st_)), "seq table");
}

// The bound sequence's members to its place in seqs_, and the layers' launches recorded with its buffers.
void Engine::park_bound() {
    Seq& q = seqs_[(size_t) bound_];
    q.pos = pos_;
    q.kv_rows = kv_rows_;
    q.kv_reach = kv_reach_;
    q.ahead_pos = ahead_pos_;
    q.ahead_tok = ahead_tok_;
    q.state = state_;
    q.kv = std::exchange(kv_, {});
    q.bufs = std::exchange(bufs_, {});
    q.images = std::exchange(images_, {});
    q.heads.resize(layers_.size());
    for (size_t il = 0; il < layers_.size(); ++il) q.heads[il] = std::exchange(layers_[il].heads, {});
    q.passes = std::exchange(passes_, {});
    q.tail = std::exchange(tail_, nullptr);
    // The fp16 twin of the int8 caches is the sequence's too (the --kv int8 option).
    q.twin_k = std::exchange(twin_k_, {});
    q.twin_v = std::exchange(twin_v_, {});
    q.twin_mapped = std::exchange(twin_mapped_, 0);
    seqtab_publish(bound_);  // S4b: the parked sequence's bases changed hands - republish its entry
}

// Sequence s's members in place of the ones park_bound() put away, and the architecture's pointers into its
// buffers: alloc_caches() again.  Under HYPER_QWEN4_FAST_BIND=1 that is install_caches() alone, the pointer half of
// a shape the first bind derived (model/qwen4.cpp); off, it re-derives the shape and prints a line a block, as it
// always did.  Either way the buffers it is handed are s's own, in the order the unit asked for them.
void Engine::take_bound(int s) {
    Seq& q = seqs_[(size_t) s];
    pos_ = q.pos;
    kv_rows_ = q.kv_rows;
    kv_reach_ = q.kv_reach;
    ahead_pos_ = q.ahead_pos;
    ahead_tok_ = q.ahead_tok;
    state_ = q.state;
    if (draft_) hn_ = state_ + rec_n_;
    kv_ = std::exchange(q.kv, {});
    bufs_ = std::exchange(q.bufs, {});
    images_ = std::exchange(q.images, {});
    ++images_set_;
    for (size_t il = 0; il < layers_.size() && il < q.heads.size(); ++il) layers_[il].heads = std::exchange(q.heads[il], {});
    passes_ = std::exchange(q.passes, {});
    tail_ = std::exchange(q.tail, nullptr);
    // The fp16 twin of the int8 caches (the --kv int8 option) comes back with the sequence it belongs to.
    twin_k_ = std::exchange(q.twin_k, {});
    twin_v_ = std::exchange(q.twin_v, {});
    twin_mapped_ = std::exchange(q.twin_mapped, 0);
    bound_ = s;
    again_ = 0;
    alloc_caches();
    again_ = SIZE_MAX;
    seqtab_publish(s);  // S4b: the bound sequence's bases are its entry now
}

void Engine::hold(int s) {
    if (s == bound_) return;
    park_bound();
    take_bound(s);
}

void Engine::bind(int s) {
    if (s < 0 || s >= (int) seqs_.size()) throw std::logic_error("bind: no such sequence");
    if (win_ > 0) throw std::logic_error("bind: a window's tokens are not kept yet");
    hold(s);
    if (next_) next_->bind(s);
}

// The buffers of the two sequences were asked for in the same order with the same sizes.  Of a growing one the rows
// before the position are copied, of another one all of it.
void Engine::copy_seq(int from, int to) {
    if (from < 0 || from >= sequences() || to < 0 || to >= sequences()) throw std::logic_error("copy_seq: no such sequence");
    if (win_ > 0) throw std::logic_error("copy_seq: a window's tokens are not kept yet");
    if (from != to) {
        OnCard here(device_, split_);
        const int home = bound_;
        hold(from);
        const int64_t pos = pos_;
        const std::vector<Buf> src = bufs_;
        const float* state = state_;
        const std::vector<Image> images = images_;
        hold(to);
        if (pos > 0) cover(pos);
        // The buffers are the sequence's (kv_alloc, seq_alloc), so this loop carries every one of
        // them: the attention caches, the indexer cache and, since it is a seq_alloc() buffer now,
        // the PLE conv history and its position ring.  No separate extras copy is needed.
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = src[i];
            const size_t bytes = b.per ? (size_t) ((pos + b.per - 1) / b.per) * b.bytes : b.bytes;
            if (bytes) ck(cudaMemcpyAsync(bufs_[i].p, b.p, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "copy_seq");
        }
        ck(cudaMemcpyAsync(state_, state, state_n_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "copy_seq");
        ck(cudaStreamSynchronize(cs(st_)), "copy_seq");
        pos_ = pos;
        images_ = images;
        ++images_set_;
        ahead_pos_ = -1;
        hold(home);
    }
    if (next_) next_->copy_seq(from, to);
}

// The attention caches' VRAM for the rows below `end`: rows kKvGrow at a time, kKvAhead more for the answer to go
// on.  The expert cache gives it up (shrink_cache()), as if the rows had been there when it was filled: the
// reserve stays for what is recorded later.  A quarter of the reserve stays free whatever else took VRAM since
// (mind_vram()).
void Engine::cover(int64_t end) {
    cover_moved_ = false;
    kv_reach_ = std::max(kv_reach_, end);
    if (kv_.empty() || end <= kv_rows_) return;
    cover_moved_ = true;   // past here cover() shrinks the expert cache and/or maps the attention caches
    const int64_t rows = kv_rows_for(end);
    const auto size = [rows](const Kv& k) { return (size_t) ((rows + k.per - 1) / k.per) * k.bytes; };
    size_t more = 0, held = arena_.mapped + other_rows();
    for (const Kv& k : kv_) {
        const size_t want = std::min(up_to(size(k), pool_on_ ? pg_ : grain_), k.reserved);
        if (want > k.mapped) more += want - k.mapped;   // trim_card_kv() leaves a piece it cuts through
        held += k.mapped;
    }
    if (exp_ && pool_on_) {
        // What the rows need beyond what the pool holds comes out of the expert cache, which gives its pieces to the
        // pool (shrink_cache()); nothing is asked of the card.  With the cache gone and the pool still short, the
        // maps below throw: the context does not fit the VRAM this engine has.
        if (more > vpool_bytes()) shrink_cache(more - vpool_bytes());
    } else if (exp_) {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const size_t quarter = (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
        size_t cut = held + more > budget_ ? held + more - budget_ : 0;
        if (free_b < more + quarter) cut = std::max(cut, more + quarter - free_b);
        if (cut) shrink_cache(cut);
    }
    // in pieces of kKvGrow rows, so that trim_card_kv() can give back what a long read mapped in one go
    for (Kv& k : kv_)
        vmm_map(k, size(k), (size_t) ((kKvGrow + k.per - 1) / k.per) * k.bytes, "the attention cache");
    kv_rows_ = rows;
}

int64_t Engine::kv_rows_for(int64_t end) const {
    return std::min<int64_t>(opt_.max_context, (end + kKvAhead + kKvGrow - 1) / kKvGrow * kKvGrow);
}

size_t Engine::trim_kv(int64_t end) {
    size_t freed = 0;
    for (Engine* e = this; e; e = e->next_.get()) freed += e->trim_card_kv(end);
    return freed;
}

// A card that holds every expert keeps the whole context's rows (load()): nothing would take what they give back.
size_t Engine::trim_card_kv(int64_t end) {
    const int64_t before = kv_reach_;
    kv_reach_ = end;
    if (kv_.empty() || !exp_ || all_cached()) return 0;
    const int64_t rows = kv_rows_for(std::max(end, before));
    if (rows >= kv_rows_) return 0;
    OnCard here(device_, split_);
    ck(cudaDeviceSynchronize(), "the attention cache");
    size_t freed = 0;
    for (Kv& k : kv_) {
        const size_t had = k.mapped;
        vmm_unmap(k, (size_t) ((rows + k.per - 1) / k.per) * k.bytes);
        freed += had - k.mapped;
    }
    kv_rows_ = rows;
    return freed;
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

void Engine::save_state(uint8_t* dst) {
    OnCard here(device_, split_);
    ck(cudaStreamSynchronize(cs(st_)), "save state");
    for (int il = 0; il < (int) layers_.size(); ++il)
        if (runs(il)) save_layer(il, pos_, dst);
    save_last(dst);
    if (next_) next_->save_state(dst + card_state_bytes());
}

// What the state has that is no layer's: the model's output for the last token, which the draft block pairs the
// next one with.  It lies behind the layers' state.
void Engine::save_last(uint8_t* dst) {
    if (!draft_) return;
    ck(cudaMemcpy(dst + rec_n_ * sizeof(float), hn_, (size_t) n_embd_ * sizeof(float), cudaMemcpyDeviceToHost),
       "save state");
}

void Engine::load_state(const uint8_t* src, int64_t pos) {
    if (pos < 0 || pos > opt_.max_context) throw std::logic_error("load_state: the position is outside the context");
    OnCard here(device_, split_);
    ck(cudaStreamSynchronize(cs(st_)), "load state");
    ck(cudaMemcpy(state_, src, state_n_ * sizeof(float), cudaMemcpyHostToDevice), "load state");
    load_extra(src + state_n_ * sizeof(float), pos);
    pos_ = pos;
    ahead_pos_ = -1;
    if (next_) next_->load_state(src + card_state_bytes(), pos);
}

void Engine::save_rows(int64_t first, int64_t n, uint8_t* dst) {
    OnCard here(device_, split_);
    save_card_rows(first, n, dst);
    if (next_) next_->save_rows(first, n, dst + (size_t) n * card_row_bytes());
}

void Engine::load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    OnCard here(device_, split_);
    load_card_rows(src, from, count, first, n);
    if (next_) next_->load_rows(src + (size_t) count * card_row_bytes(), from, count, first, n);
}

}  // namespace hyper
