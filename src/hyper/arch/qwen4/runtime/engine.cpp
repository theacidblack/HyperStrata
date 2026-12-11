// src/hyper/arch/qwen4/runtime/engine.cpp - see the header.  What every architecture shares: the files, the weights' way to VRAM, the
// routed experts (the cache, the CPU, a prompt batch), the sequence's state, and the calls that feed tokens.
#include "engine.hpp"
#include "draft_sync.hpp"
#include "env_policy.hpp"
#include "runtime/net_load/report.hpp"
#include "halves_policy.hpp"
#include "read_policy.hpp"
#include "router_ahead.hpp"
#include "net_load/policy.hpp"
#include "engine/keepwarm.hpp"
#include "experts/stage_copy.hpp"
#include "experts/stage_plan.hpp"
#include "experts/moe_group.hpp"
#include "experts/qwen4_row_table.hpp"
#include "experts/brain/heat_map.hpp"

#include "vision/vision_registry.hpp"
#include "kernels/mmq/mmq.hpp"
#include "qwen4.hpp"
#include "model/qwen4_profile.hpp"
#include "runtime.hpp"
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

// The largest of n values, as eight maxima side by side: one best-so-far is a chain every compare waits on, and
// a vocabulary is 150,000 values.
constexpr int kLanes = 8;

float largest(const float* x, int n) {
    float mx[kLanes];
    std::fill(mx, mx + kLanes, -INFINITY);
    int i = 0;
    for (; i + kLanes <= n; i += kLanes)
        for (int j = 0; j < kLanes; ++j) mx[j] = std::max(mx[j], x[i + j]);
    float best = -INFINITY;
    for (int j = 0; j < kLanes; ++j) best = std::max(best, mx[j]);
    for (; i < n; ++i) best = std::max(best, x[i]);
    return best;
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

// HYPER_READ_PICTURES=0, read once: the rollback for a picture's rows through read(). Unset, or any other
// value, leaves the architecture's own answer as it is. The check is made where read() asks the architecture,
// not inside reads_picture_rows(), so that it covers an override too.
bool read_pictures_off() {
    static const bool off = [] {
        const char* v = std::getenv("HYPER_READ_PICTURES");
        return v && v[0] == '0' && v[1] == '\0';
    }();
    return off;
}

// The single registration point for a model family.  One row says which arch strings a family's files declare,
// one descriptor says what that family's caches and router allow.  Engine::open() and Engine::load() read them:
// a family is added here and nowhere else.
enum class Family { kQwen4 };

struct FamilyDesc {
    const char* arch;     ///< the canonical arch name: what the checks and logs call the family
    const char* display;  ///< the name --help prints for the family
    bool kv_q4_0;         ///< the K and V caches can be q4_0, the default
    bool kv_q8_0;         ///< ... can be q8_0 (--kv, opt-in)
    bool kv_fp16;         ///< ... can be fp16 (--kv, opt-in)
    bool cache_bias;      ///< --cache-bias applies: moe() weighs the picks as a softmax of their scores, which is how
                          ///< this family's router does
    int reserve_mib;      ///< the least VRAM kept free beside the expert cache: what this family's read and this
                          ///< card need for the launches, the pool and the MIG work space.  A smaller
                          ///< --vram-reserve-mib is raised to it.  0: the default alone decides.
    int swap_prefill_mib; ///< --phase-swap's P when the caller names none: free VRAM the expert cache gives up for a
                          ///< prompt read of 2048 tokens or more.  0: no swap.
    int swap_decode_mib;  ///< --phase-swap's D when the caller names none: free VRAM left when the cache fills back
                          ///< for the answer.  0: the cache is not filled back.
    bool moe_pipeline;    ///< moe() posts the layer's CPU experts and moe_add() joins them, instead of moe() blocking on
                          ///< them (the deferred path, Qwen4 only)
};

constexpr FamilyDesc kFamilies[] = {
    // Qwen4 swaps for a long prompt: if the card is short of room the expert cache gives back its least used
    // experts so the read's staging buffer and prompt rows fit, and end_read() fills the cache again for the answer.
    // P and D are a floor, not a target: nothing is given up when the card already has P MiB free.  PENDING: the
    // exact P and D are unmeasured; 1024/512 is the 8 GB card's working point from 2026-11-28.
    // Qwen4-35B-A3B: q4_0 is the default KV, q8_0 and fp16 are opt-in (owner order 2026-11-26).  No cache bias
    // until its router is measured.  The swap is on (owner order 2026-12-04): a 16k read must not page its own
    // rows while the PLE table streams from disk.  moe_pipeline: its decode routes misses to the CPU, and the
    // join is deferred from moe() to moe_add() (see moe_add());
    /* kQwen4    */ {"qwen4exp", "Qwen4", true, true, true, false, 0, 1024, 512, true},
};

struct ArchName {
    const char* arch;
    Family family;
    const char* display;  ///< the name --help prints for this arch
};

// The arch strings the GGUF files declare.  Qwen4-35B-A3B declares "qwen4exp".
constexpr ArchName kArchNames[] = {
    {"qwen4exp", Family::kQwen4, "Qwen4"},
};

constexpr const FamilyDesc& family_desc(Family f) { return kFamilies[(int) f]; }

// "a, b and c": a list of names for --help.
std::string join_names(const std::vector<std::string>& names) {
    std::string out;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i) out += i + 1 == names.size() ? " and " : ", ";
        out += names[i];
    }
    return out;
}

// The canonical names --help prints for the families that allow `field`, in table order.
std::string family_help_list(bool FamilyDesc::*field) {
    std::vector<std::string> names;
    for (const FamilyDesc& f : kFamilies)
        if (f.*field) names.push_back(f.display);
    return join_names(names);
}

// The arch strings --help prints for the families that allow `field`, each printed name once, in table order.
std::string arch_help_list(bool FamilyDesc::*field) {
    std::vector<std::string> names;
    for (const ArchName& a : kArchNames) {
        if (!(family_desc(a.family).*field)) continue;
        if (std::find(names.begin(), names.end(), a.display) == names.end()) names.push_back(a.display);
    }
    return join_names(names);
}

uint64_t win_fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace

// The one answer the prompt's read path and read()'s gate share: the arch fact, held back by the rollback.
bool Engine::takes_picture_rows() const { return reads_picture_rows() && !read_pictures_off(); }

void WarmProgress::add(size_t n) {
    const size_t d = done.fetch_add(n, std::memory_order_relaxed) + n;
    if (!total) return;
    const int pct = (int) std::min<size_t>(100, d * 100 / total);
    int was = shown.load(std::memory_order_relaxed);
    const int step = pct / 10 * 10;
    if (step > was && shown.compare_exchange_strong(was, step))
        std::fprintf(stderr, "hyper: load: %d%% (warm)\n", step);
}

Engine::Engine() = default;

Engine::~Engine() {
    next_.reset();
    keepwarm::stop(this);   // the idle touch reads this engine's VRAM: it must be gone before any of it is freed
    OnCard here(device_, split_);
    map_quit_.store(true);
    if (warm_thread_.joinable()) warm_thread_.join();
    {   // HYPER_QWEN4_CPU_PREWARM=1 (experts.cpp): stop and join the touch thread(s) before anything
        // they touch (the layers' mappings) can be freed below; arm off they never started.
        std::lock_guard<std::mutex> l(prewarm_m_);
        prewarm_quit_ = true;
    }
    prewarm_cv_.notify_all();
    for (std::thread& t : prewarm_thr_) t.join();
    {
        std::lock_guard<std::mutex> l(pre_m_);
        pre_quit_ = true;
    }
    pre_cv_.notify_all();
    if (pre_thread_.joinable()) pre_thread_.join();
    {
        std::lock_guard<std::mutex> l(pool_m_);
        pool_quit_ = true;
    }
    pool_cv_.notify_all();
    for (std::thread& t : pool_threads_) t.join();
    if (follower_.joinable()) {
        {
            std::lock_guard<std::mutex> l(swap_m_);
            swap_quit_ = true;
        }
        swap_cv_.notify_all();
        follower_.join();
    }
    if (swap_st_) cudaStreamSynchronize(cs(swap_st_));
    stage_join();
    stage_read_join();
    stage_events_free();
    stage_ring_free();
    if (up_) cudaStreamSynchronize(cs(up_));
    if (rs_) cudaStreamSynchronize(cs(rs_));
    if (st_) cudaStreamSynchronize(cs(st_));
    // R04: a predicted copy may still be writing an expert's slot; it must land before any of that VRAM goes.
    for (int k = 0; k < prefetch_slots_; ++k)
        if (prefetch_st_[k]) cudaStreamSynchronize(cs(prefetch_st_[k]));
    workers_.reset();
    mmq_.reset();
    for (void* p : dev_allocs_) cudaFree(p);
    for (Kv& k : kv_) vmm_free(k);
    for (Seq& q : seqs_) {
        for (Kv& k : q.kv) vmm_free(k);
        // The fp16 twins of the int8 caches (the --kv int8 option) are the sequences'.
        if (q.twin_k.base) vmm_free(q.twin_k);
        if (q.twin_v.base) vmm_free(q.twin_v);
    }
    vmm_free(arena_);
    vmm_free(stage_map_);
    for (unsigned long long h : vpool_) cuMemRelease(h);   // the pool goes back to the card with the engine
    vpool_.clear();
    // The router doorbell's mapped pinned block (runtime/doorbell.cu); the streams above are already drained.
    doorbell::destroy(doorbell_block_);
    for (void* p : host_allocs_) cudaFreeHost(p);
    for (void* e : {ev_stage_[0], ev_stage_[1], ev_ahead_, ev_free_, ev_in_[0], ev_in_[1], ev_out_[0], ev_out_[1],
                    ev_hr_, ev_prompt_, ev_split_, ev_swap_guard_})
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : swap_pin_ev_)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : ev_row_)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (int j = 0; j < n_swap_; ++j)
        if (swap_[(size_t) j]->done) cudaEventDestroy(swap_[(size_t) j]->done);
    // R04: the pool's streams and events.  The pinned buffers were hmalloc()'d and go with host_allocs_ above.
    for (int k = 0; k < prefetch_slots_; ++k) {
        if (prefetch_ev_[k]) cudaEventDestroy((cudaEvent_t) prefetch_ev_[k]);
        if (prefetch_st_[k]) cudaStreamDestroy(cs(prefetch_st_[k]));
    }
    for (int k = 0; k < kPrefetchTimePairs; ++k) {
        if (prefetch_w0_[k]) cudaEventDestroy((cudaEvent_t) prefetch_w0_[k]);
        if (prefetch_w1_[k]) cudaEventDestroy((cudaEvent_t) prefetch_w1_[k]);
    }
    prefetch_book_.reset();
    for (void* g : graphs_) cudaGraphExecDestroy((cudaGraphExec_t) g);
    if (blas_ws_) cudaFree(blas_ws_);
    blas_destroy(blas_);
    if (swap_st_) cudaStreamDestroy(cs(swap_st_));
    if (up_) cudaStreamDestroy(cs(up_));
    if (rs_) cudaStreamDestroy(cs(rs_));
    if (st_) cudaStreamDestroy(cs(st_));
}

void* Engine::dmalloc(size_t bytes, const char* what) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, std::max<size_t>(bytes, 256));
    if (e != cudaSuccess) {
        cudaGetLastError();   // as ck() does
        throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(bytes >> 20) +
                                 " MiB): " + cudaGetErrorString(e));
    }
    dev_allocs_.push_back(p);
    return p;
}

void* Engine::hmalloc(size_t bytes, const char* what) {
    void* p = nullptr;
    const std::string why = std::string(what) + " (" + std::to_string(bytes) + " bytes)";
    // A container at its memory limit refused pinned memory with "invalid argument" five times in five minutes
    // while a download filled its page cache; a moment later the kernel has reclaimed some.
    cudaError_t e = cudaSuccess;
    for (int tries = 0; tries < 4; ++tries) {
        e = cudaMallocHost(&p, std::max<size_t>(bytes, 256));
        if (e == cudaSuccess) break;
        cudaGetLastError();
        std::fprintf(stderr, "hyper: %s: %s, trying again\n", why.c_str(), cudaGetErrorString(e));
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    ck(e, why.c_str());
    host_allocs_.push_back(p);
    return p;
}

// What hmalloc() gave, given back.  Null is nothing.  A pointer this engine never registered (a
// process-lifetime raw allocation, or one another engine's sweep already took) is not ours to free:
// erase(end()) would be undefined behaviour, so a missing pointer frees nothing.
void Engine::hfree(void* p) {
    if (!p) return;
    auto it = std::find(host_allocs_.begin(), host_allocs_.end(), p);
    if (it == host_allocs_.end()) return;
    host_allocs_.erase(it);
    ck(cudaFreeHost(p), "freeing pinned memory");
}

// A write into VRAM and a run of zeros in it, both on st_.
//
// They used to be plain cudaMemcpy()/cudaMemset(), which run on the implicit (legacy) stream.  That stream is
// NOT ordered against this engine's - every one of them is created with cudaStreamNonBlocking - so none of the
// cudaStreamSynchronize(cs(st_)) that guard VRAM waits for those copies.  The load fills the expert cache with
// them, and the first request whose prompt is longer than kKvGrow reaches cover() with rows to map: cover()
// asks shrink_cache() for the VRAM, and shrink_cache() gives pieces back (vmm_unmap, "the card must be done
// with them") while the load's last copies are still writing them.  The card then says
// "rms_norm: an illegal memory access" at the first token of the prompt - for any prompt over kKvGrow tokens, on
// any architecture, and never for a shorter one, whose cover() has nothing to map
// and so never gives VRAM back.  On st_ the same copies are behind the syncs that were already there.
void Engine::h2d(void* dst, const void* src, size_t bytes) {
    ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cs(st_)), "a copy into VRAM");
}

void Engine::zero_vram(void* dst, size_t bytes) {
    ck(cudaMemsetAsync(dst, 0, bytes, cs(st_)), "zeroing VRAM");
}

// For the destructor: what is left of m, and its addresses, without throwing.
void Engine::vmm_free(Mapped& m) {
    for (; !m.pieces.empty(); m.pieces.pop_back()) {
        m.mapped -= m.pieces.back().second;
        cuMemUnmap(m.base + m.mapped, m.pieces.back().second);
        cuMemRelease(m.pieces.back().first);
    }
    if (m.base) cuMemAddressFree(m.base, m.reserved);
    m.base = 0;
}

float* Engine::fbuf(size_t n) {
    float* p = scratch_ ? scratch_ + scratch_at_ : nullptr;
    scratch_at_ += (n + 63) & ~size_t(63);
    return p;
}

int64_t Engine::meta_u(const char* key, int64_t fallback) const {
    const MetaValue* v = gg_ ? gg_->get(key) : nullptr;
    return v && v->is_num() ? (int64_t) v->u : fallback;
}

const MetaValue* Engine::meta(const char* key) const { return gg_ ? gg_->get(key) : nullptr; }

// A layer's tensor, under any of its names.  The draft block's are in the file it comes from.
const TensorInfo* Engine::tensor(int il, const char* name) const {
    const Shards& g = block_ && il >= n_layer_ ? *block_ : *gg_;
    if (const TensorInfo* t = g.find(blk(il, name))) return t;
    if (const Names* n = tensor_alias(name))
        for (const char* other : n->other)
            if (const TensorInfo* t = other ? g.find(blk(il, other)) : nullptr) return t;
    return nullptr;
}

// A value of the metadata of the model that `g` is a file of, under any of the names converters give it.
const MetaValue* Engine::meta_in(const Shards& g, const char* key) const {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return nullptr;
    const std::string pre = arch->s + ".";
    if (const MetaValue* v = g.get(pre + key)) return v;
    if (const Names* n = meta_alias(key))
        for (const char* other : n->other)
            if (const MetaValue* v = other ? g.get(pre + other) : nullptr) return v;
    return nullptr;
}

int Engine::shape_i(const char* key) const {
    const MetaValue* v = meta_in(*gg_, key);
    if (!v) throw std::runtime_error("the GGUF has no " + gg_->get("general.architecture")->s + "." + key);
    return (int) v->u;
}

float Engine::shape_f(const char* key) const {
    const MetaValue* v = meta_in(*gg_, key);
    if (!v) throw std::runtime_error("the GGUF has no " + gg_->get("general.architecture")->s + "." + key);
    return (float) v->f;
}

std::string kv_format_help(KvFmt fmt) {
    switch (fmt) {
    case KvFmt::kQ4_0: return arch_help_list(&FamilyDesc::kv_q4_0);
    case KvFmt::kQ8_0: return family_help_list(&FamilyDesc::kv_q8_0);
    case KvFmt::kFp16: return family_help_list(&FamilyDesc::kv_fp16);
    default: break;
    }
    return {};
}

std::string cache_bias_help() { return family_help_list(&FamilyDesc::cache_bias); }

void Engine::reset() {
    OnCard here(device_, split_);
    ck(cudaMemsetAsync(state_, 0, state_n_ * sizeof(float), cs(st_)), "reset");
    pos_ = 0;
    ahead_pos_ = -1;
    if (next_) next_->reset();
}

const Stats& Engine::stats() const {
    if (!next_) return stats_;
    all_stats_ = stats_;   // the tokens are counted once
    for (const Engine* e = next_.get(); e; e = e->next_.get()) {
        const Stats& s = e->stats_;
        all_stats_.gpu_experts += s.gpu_experts;
        all_stats_.cpu_experts += s.cpu_experts;
        all_stats_.batch_cached += s.batch_cached;
        all_stats_.batch_staged += s.batch_staged;
        all_stats_.swapped_experts += s.swapped_experts;
        all_stats_.tail_experts += s.tail_experts;
        all_stats_.cpu_ms += s.cpu_ms;
        all_stats_.route_wait_ms += s.route_wait_ms;
        all_stats_.router_fences += s.router_fences;
        all_stats_.card_layers += s.card_layers;
    }
    return all_stats_;
}

void Engine::dbg(const char* name, int il, const float* dev, int n) {
    if (!opt_.dump) return;
    std::vector<float> h((size_t) n);
    ck(cudaStreamSynchronize(cs(st_)), "dump");
    ck(cudaMemcpy(h.data(), dev, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost), "dump");
    double sum = 0, abs = 0;
    for (float v : h) {
        sum += v;
        abs += std::fabs(v);
    }
    std::fprintf(stderr, "dump pos=%lld blk=%d %-8s n=%d sum=%.6f abs=%.6f first=%.6f %.6f %.6f\n", (long long) pos_,
                 il, name, n, sum, abs, h[0], h[1], h[2]);
}

// ---- HYPER_QWEN4_LIN_PATH: which path one dense projection takes (instrument; off) --------------------------
//
// It answers the one question the W8A8 census left open (qwen4-upstream/w8a8-prefill-vs-ours.md,
// sections 5 and 6): on this build, is a dense prefill matrix already an integer tensor-core GEMM (mmq-tc), the
// eight-column integer fallback (native_mmvq), or a float product (cublas/gemv)?  It prints one line a decision
// and changes nothing else: no weight format, no kernel choice, no allocation, no launch order.
//
// Off by default, and free when off: note() reads one cached bool and returns before it formats anything.  The
// first kLinPathCap decisions a process prints and one line closes the run, because a 1,024-token call takes a
// decision a projection and one a column group of the fallback, so a whole read would be millions of lines.
namespace {
constexpr int kLinPathCap = 64;   // decisions printed a process, then the suppress line

// Only the exact word "1" arms it (dflash2's and dmtp's rule); unset, empty and every other word leave it off.
inline bool lin_path_env(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// Read once: no launch path ever calls getenv.
inline bool lin_path_on() {
    static const bool on = lin_path_env(std::getenv("HYPER_QWEN4_LIN_PATH"));
    return on;
}

// One line a decision.  w.type is the GGUF type id the matrix is resident in and n is the call's tokens; the door
// hands this no tensor name and no layer, so the line names what it has.  Engine::lin() is called from the engine's
// own thread only, so the counters are one writer's.
void lin_path_note(const Dev& w, int n, const char* path) {
    if (!lin_path_on()) return;   // the arm's branch: nothing below runs and nothing is formatted
    static int shown = 0;
    if (shown >= kLinPathCap) return;
    ++shown;
    std::fprintf(stderr, "LINPATH %d/%d type=%u out=%d in=%d n=%d -> %s\n", shown, kLinPathCap, w.type, w.n_out,
                 w.n_in, n, path);
    if (shown == kLinPathCap)
        std::fprintf(stderr, "LINPATH cap %d reached: further dense projection decisions are not printed\n",
                     kLinPathCap);
}
}  // namespace

// y = w x for n tokens.  xq is x already in Q8_1, when the caller has it.  rows_per_x below n_out gives each group
// of rows its own input (see gemv_f32); only the float types take it.
void Engine::lin(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x) {
    // HYPER_QWEN4_KEEPWARM: the one door every request's arithmetic goes through, so this is where the
    // idle touch learns a request is running.  One relaxed store, and nothing at all on the off arm
    // (keepwarm::note_compute() returns before it touches memory when the flag is 0).
    keepwarm::note_compute();
    lin_raw(w, x, y, n, xq, rows_per_x);
    if (w.scale != 1.0f) axpy(y, w.scale, y, n * w.n_out, false, st_);
}

void Engine::lin_raw(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x) {
    if (w.type == kTypeF32 || w.type == kTypeBF16) {
        const int per = rows_per_x ? rows_per_x : w.n_out;
        const size_t count = (size_t) w.n_in * w.n_out;
        // A prompt batch: one matrix product.  The kernel below has a block for every output of every token,
        // and a recorded model's per-head projections are 32,768 outputs a token.
        if (n >= kStageRows && (w.type == kTypeF32 || (wf_ && count <= bf16_max_))) {
            const float* wf = fp(w);
            if (w.type == kTypeBF16) {
                bf16_to_f32((const uint16_t*) w.p, wf_, count, st_);
                wf = wf_;
            }
            lin_path_note(w, n, "cublas");
            return gemm_f32(blas_, wf, x, y, w.n_in, w.n_out, per, n);
        }
        if (w.type == kTypeF32) {
            lin_path_note(w, n, "gemv-f32");
            return gemv_f32(fp(w), x, y, w.n_in, w.n_out, per, n, st_);
        }
        lin_path_note(w, n, "gemv-bf16");
        return gemv_bf16((const uint16_t*) w.p, x, y, w.n_in, w.n_out, per, n, st_);
    }
    // a prompt batch: llama.cpp's matrix-matrix kernels read the weights once for all the tokens.  admits() also
    // checks the chosen tile has a case in this binary; false falls through to native_mmvq() below.
    if (mmq_ && n >= kStageRows && Mmq::admits((int) w.type, w.n_out, w.n_in)) {
        lin_path_note(w, n, "mmq-tc");
        // A row too large for the halves its blocks keep their sums in goes in divided by a power of two, and x is
        // left as it was for whatever reads it next (both exact): its product comes out divided by the same.
        const bool guard = half_sum_guard_ && Mmq::half_sums((int) w.type);
        float* xs = const_cast<float*>(x);
        if (guard) guard_half_sums(xs, w.n_in, w.n_in, n, hf_, st_);
        Mmq::quantize(x, nullptr, mqx_, (int) w.type, w.n_in, w.n_in, n, st_);
        if (guard) scale_rows(xs, w.n_in, w.n_in, n, nullptr, hf_, false, st_);
        mmq_->mul(w.p, (int) w.type, w.n_out, w.n_in, 0, 1, mqx_, nullptr, nullptr, n, n, y, w.n_out, st_);
        if (guard) scale_rows(y, w.n_out, w.n_out, n, nullptr, hf_, false, st_);
        return;
    }
    if (!xq) {
        // the tokens' blocks are back to back, so they quantize as one long vector
        kernels::native_quantize_q8_1(x, q8_, w.n_in * n, 1, st_);
        xq = q8_;
    }
    // HYPER_QWEN4_SPLITK=<n> (opt-in; unset = 1 = the kernels below): a 1..3-row decode product splits each output
    // row's dot across n blocks.  A false return is a refused shape or format and falls through untouched, so the
    // unset arm runs byte for byte the code it ran before.
    if (kernels::native_mmvq_splitk() > 1 && n <= 3 &&
        kernels::native_mmvq_splitk_run((int) w.type, w.p, xq, y, w.n_in, w.n_out, n, splitk_, splitk_floats_, st_)) {
        lin_path_note(w, n, "native_mmvq-splitk");
        return;
    }
    lin_path_note(w, n, "native_mmvq");
    // a launch takes up to 8 tokens, and each comes out as it would alone
    const size_t token = kernels::native_q8_1_bytes(w.n_in);
    for (int at = 0; at < n; at += 8)
        kernels::native_mmvq((int) w.type, w.p, (const uint8_t*) xq + (size_t) at * token,
                             y + (size_t) at * w.n_out, w.n_in, w.n_out, std::min(8, n - at), st_);
}

void Engine::win_check(const char* where) {
    const char* v = std::getenv("HYPER_WIN_CHECK");
    if (!v || !*v || *v == '0') return;
    // The state's own copies run on the card's stream (draft_rows()' last output, keep_step()'s), and this read
    // is on the default one: a hash taken before they land names neither the window nor the token.
    ck(cudaStreamSynchronize(cs(st_)), "win_check");
    const size_t sb = state_bytes();
    std::vector<uint8_t> buf(sb);
    save_state(buf.data());
    const size_t st = state_n_ * sizeof(float);
    const uint64_t hs = win_fnv(buf.data(), st);
    const uint64_t he = win_fnv(buf.data() + st, sb - st);
    uint64_t hk = 0;
    double kdiff = 0.0;
    if (*v >= '2' && pos_ > 0 && row_bytes() > 0) {
        std::vector<uint8_t> rows((size_t) pos_ * row_bytes());
        save_rows(0, pos_, rows.data());
        hk = win_fnv(rows.data(), rows.size());
    }
    (void) kdiff;
    std::fprintf(stderr, "WINCHK %-5s pos=%lld state=%016llx extra=%016llx kv=%016llx\n", where,
                 (long long) pos_, (unsigned long long) hs, (unsigned long long) he, (unsigned long long) hk);
}

int most_likely(const float* logits, int n) {
    const float* at = std::find(logits, logits + n, largest(logits, n));
    return at == logits + n ? 0 : (int) (at - logits);
}

// ---- the idle keep-warm (runtime/engine/keepwarm.hpp) -------------------------------------------
//
// Its rules are in the header, inline, so the host test drives them with no card.  The thread and its
// CUDA calls are here because this is the one compiled file the change may touch: the engine's own
// header and the unit's BUILD.txt belong to other work in flight, and a new source file would need a
// line there and a regenerated wrapper.  The state is therefore a file-scope singleton keyed by the
// Engine pointer, and Engine's own members gain nothing.
namespace keepwarm {

namespace {

// The engine's own clock: steady, so a wall-clock change cannot open or close the gate.
std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// The flag is read once, here, for the whole process: a run never re-reads the environment.
bool env_on() {
    static const bool on = flag_from_env(std::getenv("HYPER_QWEN4_KEEPWARM")) == Flag::kOn;
    return on;
}

struct Keeper {
    std::mutex m;              // guards the fields start() and stop() write
    std::condition_variable cv;  // ends a wait at once, so a stop never waits a poll out
    std::thread thread;
    bool ending = false;       // a stop is joining: no new thread until it has
    std::atomic<bool> quit{false};
    std::atomic<std::int64_t> last_compute_ns{0};
    std::atomic<std::uint64_t> wakes{0};
    std::vector<Region> regions;
    void* engine = nullptr;
    void* compute_stream = nullptr;
    int device = 0;
    void* host = nullptr;      // one pinned page: where a wake's read lands
    void* stream = nullptr;    // the keeper's own stream, the lowest priority the card offers
};

Keeper& keeper() {
    static Keeper k;
    return k;
}

// Read one page back from each region.  A device-to-host copy with nothing written on the card: it
// makes the driver see the allocation used, and it cannot change a byte the model reads.  A region
// the card no longer has mapped (the arena and the KV caches grow and shrink) fails; its bytes go to
// zero so the wake after this one passes over it and the log is not flooded.
void touch(Keeper& k) {
    const cudaStream_t stream = (cudaStream_t) k.stream;
    for (Region& r : k.regions) {
        if (r.base == 0 || r.bytes == 0) continue;
        const std::size_t n = r.bytes < kTouchPage ? r.bytes : kTouchPage;
        if (cudaMemcpyAsync(k.host, (const void*) (std::uintptr_t) r.base, n, cudaMemcpyDeviceToHost,
                            stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            (void) cudaGetLastError();   // clear it: an unmapped piece is expected, not a fault
            r.bytes = 0;
        }
    }
}

// The loop.  It never holds work while it waits: it waits, then asks the gate, then works.  A request
// that begins at any moment is seen by the next poll (kPollMs) and, because the request's first
// matmul stores into last_compute_ns before it does any compute, the gate stays shut for the whole
// request and kIdleMs after it.  The work runs without the lock: start() and stop() cannot touch the
// list while this thread is joinable, and stop() joins before it frees anything.
void loop(Keeper* k) {
    (void) cudaSetDevice(k->device);
    std::unique_lock<std::mutex> lk(k->m);
    while (!k->quit.load(std::memory_order_relaxed)) {
        if (k->cv.wait_for(lk, std::chrono::milliseconds(kPollMs),
                           [k] { return k->quit.load(std::memory_order_relaxed); }))
            break;
        lk.unlock();
        bool busy = false;
        if (k->compute_stream != nullptr) {
            const cudaError_t q = cudaStreamQuery((cudaStream_t) k->compute_stream);
            busy = q == cudaErrorNotReady;
            if (q != cudaSuccess) (void) cudaGetLastError();
        }
        if (wake_due(now_ns(), k->last_compute_ns.load(std::memory_order_relaxed), busy)) {
            touch(*k);
            k->wakes.fetch_add(1, std::memory_order_relaxed);
        }
        lk.lock();
    }
}

}  // namespace

void note_compute() {
    static const bool on = env_on();
    if (!on) return;
    keeper().last_compute_ns.store(now_ns(), std::memory_order_relaxed);
}

bool start(void* engine, const std::vector<Region>& regions, void* compute_stream, int device) {
    if (!env_on()) return false;   // the off arm: no thread, no stream, no page, nothing at all
    Keeper& k = keeper();
    std::lock_guard<std::mutex> l(k.m);
    if (k.ending || k.thread.joinable()) {   // one keeper a process is the bound; say so and keep it
        std::fprintf(stderr, "hyper: keep-warm: already running; the engine for this load keeps its own touch\n");
        return false;
    }
    const Plan plan = plan_regions(regions.size(), kTouchPage);
    if (plan.count == 0) {
        std::fprintf(stderr, "hyper: keep-warm: refused (no resident allocation to touch)\n");
        return false;
    }
    // The resident set is thousands of mapping pieces; the plan's 96 are taken at an even stride through
    // it, so the touch reaches the whole arena and the caches instead of their first few MiB.
    std::vector<Region> chosen;
    chosen.reserve(plan.count);
    std::size_t wake_bytes = 0;
    for (std::size_t i = 0; i < plan.count; ++i) {
        const std::size_t at = plan.count <= 1 ? 0 : i * (regions.size() - 1) / (plan.count - 1);
        chosen.push_back(regions[at]);
        wake_bytes += regions[at].bytes < kTouchPage ? regions[at].bytes : kTouchPage;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "hyper: keep-warm: refused (cudaSetDevice(%d) failed)\n", device);
        return false;
    }
    cudaStream_t stream = nullptr;
    int least = 0, greatest = 0;
    (void) cudaDeviceGetStreamPriorityRange(&least, &greatest);
    // The lowest priority the card offers: the touch never outranks a request's own work, so even a
    // wake that raced a request's start could not take an SM from it.
    if (cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, least) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "hyper: keep-warm: refused (no stream for the touch)\n");
        return false;
    }
    void* host = nullptr;
    if (cudaMallocHost(&host, kTouchPage) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaStreamDestroy(stream);
        std::fprintf(stderr, "hyper: keep-warm: refused (no pinned page for the read-back)\n");
        return false;
    }
    k.regions = std::move(chosen);
    k.engine = engine;
    k.compute_stream = compute_stream;
    k.device = device;
    k.host = host;
    k.stream = stream;
    k.quit.store(false, std::memory_order_relaxed);
    k.last_compute_ns.store(now_ns(), std::memory_order_relaxed);   // idle counts from the load
    try {
        k.thread = std::thread(loop, &k);
    } catch (...) {
        k.engine = nullptr;
        (void) cudaFreeHost(host);
        k.host = nullptr;
        (void) cudaStreamDestroy(stream);
        k.stream = nullptr;
        std::fprintf(stderr, "hyper: keep-warm: refused (no thread)\n");
        return false;
    }
    std::fprintf(stderr,
                 "hyper: keep-warm: %zu of %zu allocations (%zu KiB a wake), a wake after %lld ms idle "
                 "(HYPER_QWEN4_KEEPWARM=0 turns it off)\n",
                 plan.count, regions.size(), wake_bytes >> 10, (long long) kIdleMs);
    return true;
}

void stop(void* engine) {
    Keeper& k = keeper();
    std::thread t;
    {
        std::lock_guard<std::mutex> l(k.m);
        if (k.engine != engine || !k.thread.joinable() || k.ending) return;
        // `ending` keeps a start() from making a thread over the region list while this join runs; the
        // handle is moved out because the join must not hold the lock the loop takes.
        k.ending = true;
        k.quit.store(true, std::memory_order_relaxed);
        k.cv.notify_all();
        t = std::move(k.thread);
    }
    t.join();   // the thread's own stream: joining first means the destroy below is safe
    std::lock_guard<std::mutex> l(k.m);
    std::fprintf(stderr, "hyper: keep-warm: %llu idle wakes this run\n",
                 (unsigned long long) k.wakes.load(std::memory_order_relaxed));
    (void) cudaSetDevice(k.device);   // the stream and the page belong to the card that made them
    if (k.stream != nullptr) (void) cudaStreamDestroy((cudaStream_t) k.stream);
    if (k.host != nullptr) (void) cudaFreeHost(k.host);
    if (cudaGetLastError() != cudaSuccess) (void) cudaGetLastError();
    k.stream = nullptr;
    k.host = nullptr;
    k.engine = nullptr;
    k.compute_stream = nullptr;
    k.regions.clear();
    k.ending = false;
}

}  // namespace keepwarm

}  // namespace hyper
