// src/hyper/arch/qwen4/runtime/engine/experts/rows.cpp - the routed rows of one layer (moe_rows) of the Qwen4 engine, split out of experts.cpp.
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
#include "experts/brain/heat_map.hpp"
#include "runtime/engine/experts/cpu_share.hpp"
#include "runtime/engine/experts/prefill_share_width.hpp"

#include "vision/vision_registry.hpp"
#include "kernels/mmq/mmq.hpp"
#include "qwen4.hpp"
#include "model/qwen4_profile.hpp"
#include "runtime/runtime.hpp"
#include "kernels/misc/kernels.hpp"
#include "kernels/moe/moe_fused_iq.hpp"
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

// The CPU's share of a call's non-resident routed experts, as a partition of the host's work (moe_rows()):
// n_cpu = lround(share * n_spare), five buckets by the call's token count, self-tuned once a call in auto mode
// (Options::cpu_share < 0).  This is the behaviour the engine shipped; =false is the control arm, where every
// expert the card cannot hold is the CPU's (the state before the share).  One variable per run for an A/B.
inline constexpr bool kCpuSharePartition = true;

// A launch's tiles are as wide as the most rows one of its matrices has, up to the ladder's last threshold, and
// every matrix in it computes whole tiles.  So a prompt batch's cached experts go by how many rows they have
// (moe_rows()): one launch a class, the class list from experts/moe_group.hpp.  The tables below are sized for
// kMaxGroupClasses, the most a runtime ladder may make; the walks use qwen4::group_classes(), the runtime count,
// so an unset HYPER_QWEN4_GROUP_TILE leaves the unused tail of every table untouched.
constexpr int kClasses = qwen4::kMaxGroupClasses;   // the most tile classes a runtime ladder makes

int tile_class(int rows) { return qwen4::group_class(rows); }

// HYPER_QWEN4_MOE_FUSED=1 (off by default): the decode grouped path's arm (moe.cpp, moe_fused_arm()), read the same
// way here so one variable arms both grouped paths.  In the prompt path it puts the fused pair (kernels/misc/
// kernels.cu) in place of a class run's gate+up, its activation, its Q8_1 image and its down: four launches a class
// (six with size classes) become two.  A revert of the two call sites below is a class's launch count going back up.
bool moe_fused_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_MOE_FUSED");
        if (!v || !*v) return false;
        return (v[0] == '1' && !v[1]) || (v[0] == 'o' && v[1] == 'n' && !v[2]) ||
               (v[0] == 'y' && v[1] == 'e' && v[2] == 's' && !v[3]) ||
               (v[0] == 't' && v[1] == 'r' && v[2] == 'u' && v[3] == 'e' && !v[4]);
    }();
    return on;
}

// A class run the pair could not take at run time: a mixed gate/up layer, an NVFP4 scale row, a down type whose
// sums are guarded for a half, an allocation that failed, or a refused shape.  The run keeps the unfused sequence
// and this counts it.  Read once at the end of a read (Engine::moe_fused_take()), never printed per run.
std::atomic<long long> g_moe_fused_fallback{0};

// The pair's prompt group table: the run's expert blobs, its expert ids and its first entries on the card, and the
// two the host fills in pinned memory.  One block a thread (an engine's layers run on one thread), sized once for a
// layer's experts; the device and pinned blocks live as long as the process, like moe.cpp's decode table.
struct MoeFusedPrompt {
    void** d_ptr = nullptr;      ///< the group's expert blob
    int32_t* d_start = nullptr;  ///< the group's first entry [n_groups + 1]
    int32_t* d_ex = nullptr;     ///< 0, 1, 2, ...: the group's index in `d_ptr`
    const void** h_ptr = nullptr;  ///< pinned: where d_ptr is filled
    int32_t* h_start = nullptr;  ///< pinned: where d_start is filled
    cudaEvent_t copied = nullptr;  ///< the last refill's copies have left h_ptr/h_start (waited before a refill)
    int cap = 0;
};

MoeFusedPrompt* moe_fused_prompt(int cap) {
    static thread_local MoeFusedPrompt t;
    if (cap > t.cap) {
        if (t.copied) {
            (void) cudaEventSynchronize(t.copied);
            cudaEventDestroy(t.copied);
            t.copied = nullptr;
        }
        if (t.d_ptr) cudaFree(t.d_ptr);
        if (t.d_start) cudaFree(t.d_start);
        if (t.d_ex) cudaFree(t.d_ex);
        if (t.h_ptr) cudaFreeHost(t.h_ptr);
        if (t.h_start) cudaFreeHost(t.h_start);
        MoeFusedPrompt n;
        const size_t c = (size_t) cap;
        void *p = nullptr, *st = nullptr, *ex = nullptr, *hp = nullptr, *hs = nullptr;
        cudaEvent_t ev = nullptr;
        const bool ok = cudaMalloc(&p, c * sizeof(void*)) == cudaSuccess &&
                        cudaMalloc(&st, c * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&ex, c * sizeof(int32_t)) == cudaSuccess &&
                        cudaHostAlloc(&hp, c * sizeof(void*), cudaHostAllocDefault) == cudaSuccess &&
                        cudaHostAlloc(&hs, c * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
                        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            if (p) cudaFree(p);
            if (st) cudaFree(st);
            if (ex) cudaFree(ex);
            if (hp) cudaFreeHost(hp);
            if (hs) cudaFreeHost(hs);
            if (ev) cudaEventDestroy(ev);
            return nullptr;   // every run falls back and says so
        }
        n.d_ptr = (void**) p;
        n.d_start = (int32_t*) st;
        n.d_ex = (int32_t*) ex;
        n.h_ptr = (const void**) hp;
        n.h_start = (int32_t*) hs;
        n.copied = ev;
        n.cap = cap;
        for (int i = 0; i < cap; ++i) n.h_start[i] = i;
        (void) cudaMemcpy(n.d_ex, n.h_start, c * sizeof(int32_t), cudaMemcpyHostToDevice);
        t = n;
    }
    return t.cap > 0 ? &t : nullptr;
}

// HYPER_QWEN4_MOE_FUSED_IQ's group table.  Same shape as MoeFusedPrompt, and its own: the cached and staged sites
// write their table from the host before their launches execute, so one buffer would race the other site's kernels.
// The cached site's groups are cumulative (one start a group); the staged site's are not (its rows lie class after
// class), so it writes two ints a group, its first entry and one past it.  Slot 0 is the cached site, slot 1 the
// staged one.
struct MoeFusedIqTable {
    void** d_ptr = nullptr;        ///< the group's expert blob
    int32_t* d_start = nullptr;    ///< cached: the group's first entry; staged: first and one past, in pairs
    int32_t* d_ex = nullptr;       ///< 0, 1, 2, ...: the group's index in `d_ptr`
    const void** h_ptr = nullptr;  ///< pinned: where d_ptr is filled
    int32_t* h_start = nullptr;    ///< pinned: where d_start is filled
    cudaEvent_t copied = nullptr;  ///< the last refill's copies have left h_ptr/h_start (waited before a refill)
    int cap = 0;
};

MoeFusedIqTable* moe_fused_iq_table(int slot, int cap) {
    static thread_local MoeFusedIqTable t[2];
    if (slot < 0 || slot > 1) return nullptr;
    MoeFusedIqTable& s = t[slot];
    if (cap > s.cap) {
        if (s.copied) {
            (void) cudaEventSynchronize(s.copied);
            cudaEventDestroy(s.copied);
            s.copied = nullptr;
        }
        if (s.d_ptr) cudaFree(s.d_ptr);
        if (s.d_start) cudaFree(s.d_start);
        if (s.d_ex) cudaFree(s.d_ex);
        if (s.h_ptr) cudaFreeHost(s.h_ptr);
        if (s.h_start) cudaFreeHost(s.h_start);
        MoeFusedIqTable n;
        const size_t c = (size_t) cap;
        void *p = nullptr, *st = nullptr, *ex = nullptr, *hp = nullptr, *hs = nullptr;
        cudaEvent_t ev = nullptr;
        const bool ok = cudaMalloc(&p, c * sizeof(void*)) == cudaSuccess &&
                        cudaMalloc(&st, 2 * c * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&ex, c * sizeof(int32_t)) == cudaSuccess &&
                        cudaHostAlloc(&hp, c * sizeof(void*), cudaHostAllocDefault) == cudaSuccess &&
                        cudaHostAlloc(&hs, 2 * c * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
                        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            if (p) cudaFree(p);
            if (st) cudaFree(st);
            if (ex) cudaFree(ex);
            if (hp) cudaFreeHost(hp);
            if (hs) cudaFreeHost(hs);
            if (ev) cudaEventDestroy(ev);
            return nullptr;   // both sites fall back and the unfused statements run
        }
        n.d_ptr = (void**) p;
        n.d_start = (int32_t*) st;
        n.d_ex = (int32_t*) ex;
        n.h_ptr = (const void**) hp;
        n.h_start = (int32_t*) hs;
        n.copied = ev;
        n.cap = cap;
        std::vector<int32_t> idx(c);
        for (int i = 0; i < cap; ++i) idx[(size_t) i] = i;
        (void) cudaMemcpy(n.d_ex, idx.data(), c * sizeof(int32_t), cudaMemcpyHostToDevice);
        s = n;
    }
    return s.cap > 0 ? &s : nullptr;
}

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
}  // namespace

// n bytes of the mapped files from src into dst, read through the file cache instead of the mapping, so that the
// pages stay out of this process's working set; false when src is in none of the files or the read fails.  A
// thread keeps a handle to each file.  For the experts the RAM budget leaves out (Options::ram_experts_mib), which
// a prompt batch copies to the card: through the mapping they came back into the working set a fault at a time.
bool Engine::read_file(uint8_t* dst, const uint8_t* src, size_t n) const {
    const FileView* v = nullptr;
    for (const FileView& f : views_)
        if (src >= f.base && src + n <= f.base + f.bytes) v = &f;
    if (!v) return false;
    const uint64_t off = (uint64_t) (src - v->base);
#ifdef _WIN32
    struct Handles {
        std::map<std::string, HANDLE> h;
        ~Handles() {
            for (auto& [path, fh] : h) CloseHandle(fh);
        }
    };
    thread_local Handles mine;
    HANDLE& fh = mine.h[v->path];
    if (!fh) fh = CreateFileA(v->path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return false;
    for (size_t done = 0; done < n;) {
        OVERLAPPED o{};
        o.Offset = (DWORD) (off + done);
        o.OffsetHigh = (DWORD) ((off + done) >> 32);
        DWORD got = 0;
        const DWORD want = (DWORD) std::min<size_t>(n - done, size_t(1) << 30);
        if (!ReadFile(fh, dst + done, want, &got, &o) || got == 0) return false;
        done += got;
    }
#else
    struct Fds {
        std::map<std::string, int> fd;
        ~Fds() {
            for (auto& [path, f] : fd)
                if (f >= 0) ::close(f);
        }
    };
    thread_local Fds mine;
    auto it = mine.fd.find(v->path);
    if (it == mine.fd.end()) it = mine.fd.emplace(v->path, ::open(v->path.c_str(), O_RDONLY | O_CLOEXEC)).first;
    if (it->second < 0) return false;
    for (size_t done = 0; done < n;) {
        const ssize_t got = ::pread(it->second, dst + done, n - done, (off_t) (off + done));
        if (got <= 0) return false;
        done += (size_t) got;
    }
#endif
    return true;
}

ExpertScales Engine::expert_scales(const Layer& L, const int32_t* ids) const {
    ExpertScales s;
    if (L.h_s_gate.empty() && L.h_s_up.empty()) return s;
    s.gate = L.h_s_gate.empty() ? nullptr : fp(L.s_gate);
    s.up = L.h_s_up.empty() ? nullptr : fp(L.s_up);
    s.ids = ids;
    return s;
}

// Counts the routed expert ids of one call into three per-expert counters.
// ids: n*n_used_ expert ids. count_/use_/prompt_use_ views start at the layer's first expert.
// The counts used to be a serial loop on the host behind the router fence (a 17k read runs it 640 times, the
// card idle behind it).  This is the same arithmetic, lifted out so a host test pins it and a later change can
// spread the increments over the workers without changing the answer: one add of 1 per occurrence, same order.
void count_routed_ids(const int32_t* ids, int rr, int n_expert,
                      int32_t* count, int64_t* use, float* prompt_use) {
    (void) n_expert;
    for (int i = 0; i < rr; ++i) {
        ++count[(size_t) ids[(size_t) i]];
        ++use[(size_t) ids[(size_t) i]];
        if (prompt_use != nullptr) prompt_use[(size_t) ids[(size_t) i]] += 1.f;
    }
}

// The prompt arm's fallback counter, taken once at the end of a read so a request prints it once (serve.cpp's line).
long long Engine::moe_fused_take() { return g_moe_fused_fallback.exchange(0); }

// ---- HYPER_QWEN4_ROWS_PATH: the expert down dispatch of the prompt rows (instrument; off) --------------------
//
// F2, the fused expert down of qwen4-upstream/fused-down-f2-design.md sections 3 and 4, cannot
// be measured yet: the prefill profile has one bucket for routing, shared expert, staging and the routed experts
// together, and HYPER_QWEN4_LIN_PATH covers the dense projection only, so nothing says which launch took a down
// GEMM or how wide its tile was.  This arm prints one line a down dispatch: the site (a cached class run or a
// staged round), the launch's matrices, the rows its activation covers and its widest expert, and the path taken
// (mmq today).  It prints and changes nothing else: no kernel choice, no allocation, no launch order.
//
// Off by default, and free when off: note() reads one cached bool and returns before it formats anything.  The
// first kRowsPathCap dispatches a process prints and one line closes the run, because a read takes a launch a
// class and one a staged round, so a whole read would print thousands of lines.
namespace {
constexpr int kRowsPathCap = 64;   // dispatches printed a process, then the suppress line

// Only the exact word "1" arms it (LIN_PATH's rule); unset, empty and every other word leave it off.
inline bool rows_path_env(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// Read once: no launch path ever calls getenv.
inline bool rows_path_on() {
    static const bool on = rows_path_env(std::getenv("HYPER_QWEN4_ROWS_PATH"));
    return on;
}

// One line a down dispatch.  `m` is the launch's matrices (a class run's entries or a round's experts), `rows` the
// rows the launch's activation and its places cover, and `most` the class's widest expert, the tile width
// mmq_->mul is given.  moe_rows() runs on one thread a layer at a time, so the counter is one writer's.  The path
// is mmq today; F2's native kernel replaces it behind its own arm, and this line names whichever ran.
void rows_path_note(const char* site, int m, long long rows, int most) {
    if (!rows_path_on()) return;   // the arm's branch: nothing below runs and nothing is formatted
    static int shown = 0;
    if (shown >= kRowsPathCap) return;
    ++shown;
    std::fprintf(stderr, "ROWSPATH %d/%d down site=%s m=%d rows=%lld most=%d -> mmq\n", shown, kRowsPathCap, site, m,
                 rows, most);
    if (shown == kRowsPathCap)
        std::fprintf(stderr, "ROWSPATH cap %d reached: further expert down dispatches are not printed\n",
                     kRowsPathCap);
}
}  // namespace

// ---- F2 rows-down switch scratch (HYPER_QWEN4_ROWS_DOWN=1, F3-S4 taken leg only) ---------------------------
//
// The switch builds each launch's plan words on the host from the plan the call already has (cb, round, count,
// group, chan) and copies them to one slab a call; only the destination places come from the device (a D2D copy of
// d_place, never a D2H).  The slab and the expert pointer table are one family of scratch a thread, allocated on the
// first armed taken call and never freed, the F3 shadow's own rule: a call still in flight may read the old block.
namespace {
struct RowsDownScratch {
    int32_t* d_plan = nullptr;   ///< device: the call's plan slab (counts(4) | start | src | dst | id a launch)
    int32_t* h_plan = nullptr;   ///< pinned host staging of the same slab
    std::size_t words = 0;       ///< both buffers' capacity in int32 words
    void** d_table = nullptr;    ///< device: the call's expert slot tables (L.slot, then a pointer table a launch)
    void** h_table = nullptr;    ///< pinned host staging of the same tables
    std::size_t tables = 0;      ///< both buffers' capacity in pointers
};

RowsDownScratch& rows_down_scratch() {
    static thread_local RowsDownScratch s;
    return s;
}
}  // namespace

// ---- F3 S1+S2 (HYPER_QWEN4_GPU_GROUP=1 only): the GPU histogram and offsets shadows --------------------------
//
// qwen4-upstream/gpu-grouping-f3-design.md section 2 (K1, K2) and section 4 (S1, S2):
// moe_route_hist() counts the device-resident picks on the card and moe_route_groups() (K2, one block)
// replicates build_groups/bounds/cb/tb/most from those device counts; the host counts and groups again and
// the two are compared.  Observe only, C-2a's parity shape (experts/moe.cpp device_hits_produce): the host
// counts and plan stay the grouping's and every launch below is the one that stood there.  The design names
// new d_count-family buffers and no reuse, and moe_rows' own load site is load/alloc.cpp, outside this file,
// so the one small scratch (at least the design's 256 experts) is owned here, thread_local like
// MoeFusedPrompt above, allocated on the first armed call and never freed.  Arm off: each launch helper reads
// one cached bool as its first statement and returns before any allocation or launch, so nothing is enqueued.
// S2 also waits for the design's eligibility: it launches only on the tab_card path (spare excluded there, so
// on_cpu is 0 as K2's inputs require); S1's hist still launches on any on_card call.
// S3 (the switch, at the compare site in moe_rows()): when this call's compare moved no mismatch word and K2
// ran, the row table is fed the shadow's device first[] and the tab_card launches read the shadow bounds/rel/
// cb/tb, so the host first[] staging and the host plan H2D die for that leg only.  The host grouping loops
// still run every call (they are the compare's oracle and S4's fallback source); any gate failing leaves
// today's host path standing, uploads included.
// S4 (the switch taken early, at the router fence in moe_rows()): when this call's fetched shadow plan is
// clean - err 0, counts summing to rr, scalars consistent (the design section 3 eligibility, checked
// before any host loop or launch) - the fence drain, the host count/build/assign/cb loops and the rel
// fill are skipped for that leg and the host arrays the launches read (count_, group_, bounds, cb,
// round_row_) are materialized from the fetched copies, with the use_/prompt_use_/read_use_ folds taken
// from the fetched counts.  The full compare above has no host oracle on that leg, so it runs only on
// unswitched legs, where the S3 gate below still applies verbatim; any fetch refusal is the host path.
namespace {
inline bool gpu_group_env(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }   // exact "1" only

inline bool gpu_group_on() {
    static const bool on = gpu_group_env(std::getenv("HYPER_QWEN4_GPU_GROUP"));
    return on;
}

std::atomic<long long> g_gpu_group_mismatch{0};   // words the shadows and the host plan disagreed on, a process

struct GpuGroupShadow {
    int32_t* d_count = nullptr;   ///< device: moe_route_hist's counts [cap]
    int32_t* d_err = nullptr;     ///< device: the kernel's out-of-range word
    int32_t* d_group = nullptr;   ///< device S2 outputs: build_groups order [cap]
    int32_t* d_first = nullptr;   ///< device S2 outputs: per-expert first rows [cap]
    int32_t* d_bounds = nullptr;  ///< device S2 outputs: per-group first rows [cap + 1]
    int32_t* d_cb = nullptr;      ///< device S2 outputs: per-class cached rows [kClasses * (cap + 1)]
    int32_t* d_tb = nullptr;      ///< device S2 outputs: staged rounds' class tables [tb_cap]
    int32_t* d_rel = nullptr;     ///< device S2 outputs: staged rounds' rel rows [2 * cap + 2]
    int32_t* d_most = nullptr;    ///< device S2 outputs: widest rows a segment a class [cap * kClasses]
    int32_t* d_scalars = nullptr; ///< device S2 outputs: {n_cached, n_group, n_seg, n_round, rg, rc} [8]
    int32_t* d_chan = nullptr;    ///< device S2 inputs: cached experts by slot [cap]
    int32_t* d_ahead = nullptr;   ///< device S2 inputs: the ahead list [cap]
    int32_t* d_sent = nullptr;    ///< device S2 inputs: ahead-set flags [cap]
    int32_t* d_oncpu = nullptr;   ///< device S2 inputs: CPU-share flags [cap] (0 on the tab_card path)
    int32_t* d_slotp = nullptr;   ///< device S2 inputs: slot-present flags [cap]
    int32_t* d_segst = nullptr;   ///< device S2 inputs: slot-contiguous segment starts [cap + 1]
    int32_t* d_thresh = nullptr;  ///< device S2 inputs: the tile ladder thresholds [8]
    int32_t* d_sthresh = nullptr; ///< device S2 inputs: the staged thresholds [16]
    int32_t* p_count = nullptr;   ///< pinned host destinations of the async S4 fetch, sized like h_* below
    int32_t* p_err = nullptr;
    int32_t* p_group = nullptr;
    int32_t* p_bounds = nullptr;
    int32_t* p_cb = nullptr;
    int32_t* p_scalars = nullptr;
    cudaStream_t side = nullptr;    ///< the fetch's side stream: waits the router fence event, copies under moe_shared()
    cudaEvent_t ev_fetch = nullptr; ///< recorded on side after the fetch copies; waited only at materialization
    bool fetch_issued = false;      ///< the async copies are in flight for the call in flight
    std::vector<int32_t> h_count;   ///< host copy-back of d_count
    int32_t h_err = 0;   ///< host copy-back of d_err (the S4 fetch's out-of-range word)
    std::vector<int32_t> h_group;   ///< host copy-backs of the S2 outputs
    std::vector<int32_t> h_first;
    std::vector<int32_t> h_bounds;
    std::vector<int32_t> h_cb;
    std::vector<int32_t> h_tb;
    std::vector<int32_t> h_rel;
    std::vector<int32_t> h_most;
    std::vector<int32_t> h_scalars;
    std::vector<int32_t> seg_starts;   ///< host copy of the segment starts the S2 launch uploaded
    int cap = 0;
    int tb_cap = 0;
    bool s2_on = false;   ///< the S2 launch ran for the call in flight (reset by the hist launch)
    int s2_n_seg = 0, s2_classes = 0;
};

GpuGroupShadow* gpu_group_shadow_scratch(int n_expert) {
    static thread_local GpuGroupShadow t;   // moe_rows runs on one thread a layer at a time (MoeFusedPrompt's rule)
    if (t.cap >= n_expert && t.d_count != nullptr) return &t;
    const int cap = std::max(n_expert, 256);   // the design's d_count[256] floor, grown only past it
    // The largest tb the host layout can index: n_tile <= 8 (load.cpp's kMaxStagedTiles), tile_row = 2*cap+2
    // at this cap, and a round's table offset reaches about 3*cap past the last class row.  Sized once here
    // so the S2 launch after the hist never reallocates a buffer the hist is still writing on the stream.
    const int tb_cap = 16 * (2 * cap + 2) + 4 * cap + 16;
    void *p = nullptr, *e = nullptr, *g = nullptr, *f = nullptr, *b = nullptr, *cbp = nullptr, *tbp = nullptr,
         *relp = nullptr, *mostp = nullptr, *scp = nullptr, *chp = nullptr, *ahp = nullptr, *sep = nullptr,
         *ocp = nullptr, *spp = nullptr, *ssp = nullptr, *thp = nullptr, *sthp = nullptr;
    void *pc = nullptr, *pe = nullptr, *pg = nullptr, *pb = nullptr, *pcb = nullptr, *psc = nullptr;
    cudaStream_t sd = nullptr;
    cudaEvent_t fe = nullptr;
    const bool ok = cudaMalloc(&p, (size_t) cap * sizeof(int32_t)) == cudaSuccess &&
                    cudaMalloc(&e, sizeof(int32_t)) == cudaSuccess;
    const bool ok2 = ok && cudaMalloc(&g, (size_t) cap * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&f, (size_t) cap * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&b, (size_t) (cap + 1) * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&cbp, (size_t) kClasses * (cap + 1) * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&tbp, (size_t) tb_cap * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&relp, (size_t) (2 * cap + 2) * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&mostp, (size_t) cap * kClasses * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&scp, 8 * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&chp, (size_t) cap * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&ahp, (size_t) cap * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&sep, (size_t) cap * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&ocp, (size_t) cap * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&spp, (size_t) cap * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&ssp, (size_t) (cap + 1) * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&thp, 8 * sizeof(int32_t)) == cudaSuccess &&
                     cudaMalloc(&sthp, 16 * sizeof(int32_t)) == cudaSuccess;
    // Pinned fetch destinations + the side stream/event (MoeFusedPrompt's cudaHostAlloc shape above): sized
    // for the widest fetch copy, so an issued copy never reallocates under K2.
    const bool ok3 = ok2 && cudaHostAlloc(&pc, (size_t) cap * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
                     cudaHostAlloc(&pe, sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
                     cudaHostAlloc(&pg, (size_t) cap * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
                     cudaHostAlloc(&pb, (size_t) (cap + 1) * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
                     cudaHostAlloc(&pcb, (size_t) kClasses * (cap + 1) * sizeof(int32_t),
                                   cudaHostAllocDefault) == cudaSuccess &&
                     cudaHostAlloc(&psc, 8 * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
                     cudaStreamCreateWithFlags(&sd, cudaStreamNonBlocking) == cudaSuccess &&
                     cudaEventCreateWithFlags(&fe, cudaEventDisableTiming) == cudaSuccess;
    if (!ok3) {
        (void) cudaGetLastError();
        for (void* q : {p, e, g, f, b, cbp, tbp, relp, mostp, scp, chp, ahp, sep, ocp, spp, ssp, thp, sthp})
            if (q) cudaFree(q);
        for (void* q : {pc, pe, pg, pb, pcb, psc})
            if (q) cudaFreeHost(q);
        if (sd) cudaStreamDestroy(sd);
        if (fe) cudaEventDestroy(fe);
        return nullptr;   // no shadow this call; the host grouping is untouched either way
    }
    for (int32_t* q : {t.d_count, t.d_err, t.d_group, t.d_first, t.d_bounds, t.d_cb, t.d_tb, t.d_rel, t.d_most,
                       t.d_scalars, t.d_chan, t.d_ahead, t.d_sent, t.d_oncpu, t.d_slotp, t.d_segst, t.d_thresh,
                       t.d_sthresh})
        if (q) cudaFree(q);
    for (void* q : {(void*) t.p_count, (void*) t.p_err, (void*) t.p_group, (void*) t.p_bounds, (void*) t.p_cb,
                    (void*) t.p_scalars})
        if (q) cudaFreeHost(q);
    if (t.side) cudaStreamDestroy(t.side);
    if (t.ev_fetch) cudaEventDestroy(t.ev_fetch);
    t.d_count = (int32_t*) p;
    t.d_err = (int32_t*) e;
    t.d_group = (int32_t*) g;
    t.d_first = (int32_t*) f;
    t.d_bounds = (int32_t*) b;
    t.d_cb = (int32_t*) cbp;
    t.d_tb = (int32_t*) tbp;
    t.d_rel = (int32_t*) relp;
    t.d_most = (int32_t*) mostp;
    t.d_scalars = (int32_t*) scp;
    t.d_chan = (int32_t*) chp;
    t.d_ahead = (int32_t*) ahp;
    t.d_sent = (int32_t*) sep;
    t.d_oncpu = (int32_t*) ocp;
    t.d_slotp = (int32_t*) spp;
    t.d_segst = (int32_t*) ssp;
    t.d_thresh = (int32_t*) thp;
    t.d_sthresh = (int32_t*) sthp;
    t.p_count = (int32_t*) pc;
    t.p_err = (int32_t*) pe;
    t.p_group = (int32_t*) pg;
    t.p_bounds = (int32_t*) pb;
    t.p_cb = (int32_t*) pcb;
    t.p_scalars = (int32_t*) psc;
    t.side = sd;
    t.ev_fetch = fe;
    t.fetch_issued = false;
    t.h_count.assign((size_t) cap, 0);
    t.h_group.assign((size_t) cap, 0);
    t.h_first.assign((size_t) cap, 0);
    t.h_bounds.assign((size_t) cap + 1, 0);
    t.h_cb.assign((size_t) kClasses * (cap + 1), 0);
    t.h_tb.assign((size_t) tb_cap, 0);
    t.h_rel.assign((size_t) 2 * cap + 2, 0);
    t.h_most.assign((size_t) cap * kClasses, 0);
    t.h_scalars.assign(8, 0);
    t.cap = cap;
    t.tb_cap = tb_cap;
    t.s2_on = false;
    return &t;
}

// After route_card() put the picks on the card and before they cross to the host: one hist launch into the
// shadow scratch.  Null (arm off, a refused shape, a failed allocation) launches nothing.
GpuGroupShadow* gpu_group_hist_launch(const int32_t* ids, int rr, int n_expert, void* stream) {
    if (!gpu_group_on()) return nullptr;   // the arm's branch: no allocation, no launch
    if (ids == nullptr || rr <= 0 || n_expert <= 0) return nullptr;
    GpuGroupShadow* sh = gpu_group_shadow_scratch(n_expert);
    if (sh == nullptr) return nullptr;
    sh->s2_on = false;   // this call's offsets shadow arms only at the S2 launch below (tab_card path)
    moe_route_hist(ids, rr, n_expert, sh->d_count, sh->d_err, stream);
    return sh;
}

// Right after the hist launch, on the tab_card path only (the caller gates it, so spare is excluded and
// on_cpu is the all-zero table K2's inputs name): upload the host-known, ids-independent tables the design
// lists (chan by slot, ahead, sent/slot-present flags, segment starts from L.slot contiguity, both tile
// ladders) and launch K2 after the hist on the same stream, into the shadow buffers only.  The host keeps
// building chan_/sent_/on_cpu_ and every plan table below exactly as it stood; this local chan copy is the
// shadow's own.  The per-round size is the host walk's (stage_bytes_ over one staged expert's step+down).
void gpu_group_offsets_launch(GpuGroupShadow* sh, const Layer& L, bool ahead_on, const int* staged_tiles,
                              int n_staged_tiles, size_t stage_bytes, int n_expert, void* stream) {
    if (!gpu_group_on()) return;   // the arm's branch: no allocation, no upload, no launch
    if (sh == nullptr || n_expert <= 0 || n_expert > 1024) return;
    const int n_ahead = ahead_on ? (int) L.ahead.size() : 0;
    if (n_ahead < 0 || n_ahead > n_expert) return;
    std::vector<int32_t> chan;
    chan.reserve((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e)
        if (L.slot[(size_t) e]) chan.push_back(e);
    std::sort(chan.begin(), chan.end(),
              [&](int32_t a, int32_t b) { return L.slot[(size_t) a] < L.slot[(size_t) b]; });
    const int n_chan = (int) chan.size();
    std::vector<int32_t> seg_starts;
    seg_starts.push_back(0);
    for (int j = 1; j < n_chan; ++j)
        if (L.slot[(size_t) chan[(size_t) j]] != L.slot[(size_t) chan[(size_t) (j - 1)]] + L.slot_bytes)
            seg_starts.push_back(j);
    seg_starts.push_back(n_chan);
    const int n_seg = (int) seg_starts.size() - 1;
    std::vector<int32_t> sent((size_t) n_expert, 0), slot_present((size_t) n_expert, 0);
    for (int e = 0; e < n_expert; ++e) slot_present[(size_t) e] = L.slot[(size_t) e] ? 1 : 0;
    for (int j = 0; j < n_ahead; ++j) {
        const int32_t e = L.ahead[(size_t) j];
        if (e >= 0 && e < n_expert) sent[(size_t) e] = 1;
    }
    const std::vector<int>& thresh = qwen4::ladder();
    const int n_thresh = (int) thresh.size();
    const int classes = n_thresh + 1;
    if (classes > kClasses || n_staged_tiles < 0 || n_staged_tiles > 7) return;
    const int n_tile = n_staged_tiles + 1;
    const int tile_row = 2 * n_expert + 2;
    const int tb_elems = 2 * n_tile * tile_row + 4 * n_expert + 16;
    if (tb_elems > sh->tb_cap) return;
    const size_t denom = L.gu_step + L.d_bytes;
    const int per_round = denom > 0 ? (int) (stage_bytes / denom) : 0;
    const cudaStream_t cs_st = cs(stream);
    if (n_chan > 0)
        ck(cudaMemcpyAsync(sh->d_chan, chan.data(), (size_t) n_chan * sizeof(int32_t), cudaMemcpyHostToDevice,
                           cs_st),
           "gpu group offsets");
    if (n_ahead > 0)
        ck(cudaMemcpyAsync(sh->d_ahead, L.ahead.data(), (size_t) n_ahead * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs_st),
           "gpu group offsets");
    ck(cudaMemcpyAsync(sh->d_sent, sent.data(), (size_t) n_expert * sizeof(int32_t), cudaMemcpyHostToDevice,
                       cs_st),
       "gpu group offsets");
    ck(cudaMemcpyAsync(sh->d_slotp, slot_present.data(), (size_t) n_expert * sizeof(int32_t),
                       cudaMemcpyHostToDevice, cs_st),
       "gpu group offsets");
    ck(cudaMemcpyAsync(sh->d_segst, seg_starts.data(), (size_t) seg_starts.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice, cs_st),
       "gpu group offsets");
    ck(cudaMemsetAsync(sh->d_oncpu, 0, (size_t) n_expert * sizeof(int32_t), cs_st), "gpu group offsets");
    if (n_thresh > 0)
        ck(cudaMemcpyAsync(sh->d_thresh, thresh.data(), (size_t) n_thresh * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs_st),
           "gpu group offsets");
    if (n_staged_tiles > 0)
        ck(cudaMemcpyAsync(sh->d_sthresh, staged_tiles, (size_t) n_staged_tiles * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs_st),
           "gpu group offsets");
    sh->seg_starts = seg_starts;
    sh->s2_n_seg = n_seg;
    sh->s2_classes = classes;
    sh->s2_on = true;
    moe_route_groups(sh->d_count, n_expert, sh->d_chan, n_chan, sh->d_ahead, n_ahead, sh->d_sent, sh->d_oncpu,
                     sh->d_slotp, sh->d_segst, n_seg, sh->d_thresh, n_thresh, sh->d_sthresh, n_staged_tiles,
                     per_round, tile_row, tb_elems, sh->d_group, sh->d_first, sh->d_bounds, sh->d_rel, sh->d_cb,
                     sh->d_tb, sh->d_most, sh->d_scalars, stream);
}

// After the host grouping filled its plan (count_routed_ids, build_groups, bounds/first, cb/tb/rel): the one
// wait the shadows take (C-2a's), the small copies back, and the word-for-word compare of the hist counts and,
// when the S2 launch ran (sh->s2_on), of n_cached/n_group, group order, the per-expert first offsets, the
// bounds/staged tables the host wrote, cb, and most[seg][class] against the host chan/count walk.  A mismatch
// counts on the one counter and prints once a process naming its first field; it changes no plan, no launch.
void gpu_group_hist_compare(GpuGroupShadow* sh, const int32_t* host_count, const int32_t* host_group,
                            int host_n_cached, int host_n_group, const int32_t* host_first,
                            const int32_t* host_bounds, const int32_t* host_cb, const int32_t* host_tb,
                            const int32_t* host_rel, const int32_t* host_round, int host_n_round,
                            const int32_t* host_chan, int host_n_chan, int host_n_tile, int host_tile_row,
                            int n_expert, int il, void* stream) {
    if (sh == nullptr || host_count == nullptr || n_expert <= 0) return;
    ck(cudaStreamSynchronize(cs(stream)), "gpu group hist");
    ck(cudaMemcpy(sh->h_count.data(), sh->d_count, (size_t) n_expert * sizeof(int32_t), cudaMemcpyDeviceToHost),
       "gpu group hist");
    int32_t err = 0;
    ck(cudaMemcpy(&err, sh->d_err, sizeof(int32_t), cudaMemcpyDeviceToHost), "gpu group hist");
    int bad = 0;
    const char* field = "count";
    int first_idx = -1;
    int32_t first_dev = 0, first_host = 0;
    const auto note_bad = [&](const char* f, int idx, int32_t dev, int32_t host) {
        if (first_idx < 0) {
            field = f;
            first_idx = idx;
            first_dev = dev;
            first_host = host;
        }
        ++bad;
    };
    for (int e = 0; e < n_expert; ++e) {
        if (sh->h_count[(size_t) e] == host_count[e]) continue;
        note_bad("count", e, sh->h_count[(size_t) e], host_count[e]);
    }
    if (err != 0 && bad == 0) note_bad("err", 0, err, 0);   // an out-of-range pick the host count could not take
    if (sh->s2_on && host_group != nullptr && host_first != nullptr && host_bounds != nullptr &&
        host_cb != nullptr && host_round != nullptr && host_chan != nullptr &&
        (int) sh->seg_starts.size() == sh->s2_n_seg + 1) {
        const int hc = qwen4::group_classes();
        const int cb_row = n_expert + 1;
        ck(cudaMemcpy(sh->h_scalars.data(), sh->d_scalars, sh->h_scalars.size() * sizeof(int32_t),
                      cudaMemcpyDeviceToHost),
           "gpu group hist");
        ck(cudaMemcpy(sh->h_group.data(), sh->d_group, (size_t) n_expert * sizeof(int32_t),
                      cudaMemcpyDeviceToHost),
           "gpu group hist");
        ck(cudaMemcpy(sh->h_first.data(), sh->d_first, (size_t) n_expert * sizeof(int32_t),
                      cudaMemcpyDeviceToHost),
           "gpu group hist");
        ck(cudaMemcpy(sh->h_bounds.data(), sh->d_bounds, (size_t) (n_expert + 1) * sizeof(int32_t),
                      cudaMemcpyDeviceToHost),
           "gpu group hist");
        ck(cudaMemcpy(sh->h_cb.data(), sh->d_cb, (size_t) hc * cb_row * sizeof(int32_t), cudaMemcpyDeviceToHost),
           "gpu group hist");
        ck(cudaMemcpy(sh->h_most.data(), sh->d_most,
                      (size_t) sh->s2_n_seg * sh->s2_classes * sizeof(int32_t), cudaMemcpyDeviceToHost),
           "gpu group hist");
        if (host_n_tile > 1 && host_tb != nullptr)
            ck(cudaMemcpy(sh->h_tb.data(), sh->d_tb,
                          (size_t) std::min<int>(2 * host_n_tile * host_tile_row + 4 * n_expert + 16, sh->tb_cap) *
                              sizeof(int32_t),
                          cudaMemcpyDeviceToHost),
               "gpu group hist");
        if (host_n_tile == 1 && host_rel != nullptr)
            ck(cudaMemcpy(sh->h_rel.data(), sh->d_rel, (size_t) (2 * n_expert + 2) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost),
               "gpu group hist");
        const auto cmp = [&](const char* f, int idx, int32_t dev, int32_t host) {
            if (dev != host) note_bad(f, idx, dev, host);
        };
        cmp("n_cached", 0, sh->h_scalars[0], host_n_cached);
        cmp("n_group", 1, sh->h_scalars[1], host_n_group);
        const int dev_n_group = sh->h_scalars[1];
        for (int g = 0; g < std::max(dev_n_group, host_n_group) && g < n_expert; ++g)
            cmp("group", g, g < dev_n_group ? sh->h_group[(size_t) g] : -1,
                g < host_n_group ? host_group[g] : -1);
        for (int g = 0; g < host_n_group && g < n_expert; ++g) {
            const int e = host_group[g];
            if (e >= 0 && e < n_expert) cmp("first", e, sh->h_first[(size_t) e], host_first[e]);
        }
        if (host_n_tile == 1) {
            for (int g = 0; g <= host_n_group && g <= n_expert; ++g)
                cmp("bounds", g, sh->h_bounds[(size_t) g], host_bounds[g]);
        } else {
            for (int g = 0; g <= host_n_cached && g <= n_expert; ++g)
                cmp("bounds", g, sh->h_bounds[(size_t) g], host_bounds[g]);
            if (host_n_group <= n_expert) cmp("bounds", host_n_group, sh->h_bounds[(size_t) host_n_group],
                                              host_bounds[host_n_group]);
        }
        for (int c = 0; c < hc; ++c)
            for (int j = 0; j <= host_n_chan; ++j) {
                const int idx = c * cb_row + j;
                cmp("cb", idx, sh->h_cb[(size_t) idx], host_cb[idx]);
            }
        if (host_n_tile > 1 && host_tb != nullptr) {
            for (int r = 0; r < host_n_round; ++r) {
                const int g0 = host_round[r], m = host_round[r + 1] - g0;
                const int base = g0 - host_n_cached + r;
                for (int k = 0; k < host_n_tile; ++k) {
                    const int ta = k * host_tile_row + base;
                    const int tr = ta + host_n_tile * host_tile_row;
                    for (int j = 0; j <= m; ++j) {
                        if (ta + j >= 0 && ta + j < (int) sh->h_tb.size())
                            cmp("tb", ta + j, sh->h_tb[(size_t) (ta + j)], host_tb[ta + j]);
                        if (tr + j >= 0 && tr + j < (int) sh->h_tb.size())
                            cmp("tb", tr + j, sh->h_tb[(size_t) (tr + j)], host_tb[tr + j]);
                    }
                }
            }
        }
        if (host_n_tile == 1 && host_rel != nullptr) {
            for (int r = 0; r < host_n_round; ++r)
                for (int g = host_round[r]; g <= host_round[r + 1]; ++g) {
                    const int idx = g - host_n_cached + r;
                    if (idx >= 0 && idx < (int) sh->h_rel.size()) cmp("rel", idx, sh->h_rel[(size_t) idx], host_rel[idx]);
                }
        }
        for (int sg = 0; sg < sh->s2_n_seg; ++sg)
            for (int c = 0; c < sh->s2_classes; ++c) {
                int32_t oracle = 0;
                for (int j = sh->seg_starts[(size_t) sg]; j < sh->seg_starts[(size_t) sg + 1] && j < host_n_chan; ++j) {
                    const int e = host_chan[j];
                    if (e < 0 || e >= n_expert) continue;
                    const int rows = host_count[e];
                    if (rows > 0 && qwen4::group_class(rows) == c) oracle = std::max(oracle, rows);
                }
                const int idx = sg * sh->s2_classes + c;
                if (idx < (int) sh->h_most.size()) cmp("most", idx, sh->h_most[(size_t) idx], oracle);
            }
    }
    if (bad == 0) return;
    const long long total = g_gpu_group_mismatch.fetch_add(bad) + bad;
    static bool said = false;   // one line a process: a mismatch is a finding, not a per-layer log (C-2a)
    if (!said) {
        said = true;
        std::fprintf(stderr,
                     "hyper: qwen4: gpu group shadow: %d word(s) differ at layer %d (first field %s index %d: "
                     "device %d host %d, err %d, %lld total); the host counts stay the grouping's counts\n",
                     bad, il, field, first_idx, first_dev, first_host, err, total);
    }
}

// F3 S4, the tiny fetch (design section 3: "the :406 fence becomes a wait on the grouping-done event to
// fetch one tiny pinned copy - counts (NE ints) + most (seg x classes) + scalars/err"; most is not fetched
// here because the cached runs below still recompute it from the fetched counts, statement for statement).
// Overlapped: gpu_group_fetch_issue() enqueues the counts/err/scalars/group/bounds/cb D2H copies on the
// shadow's side stream at the router fence (mirrors the staging thread's cs(up_)/ev_free_ side-stream wait
// below, and the offsets helper's cudaMemcpyAsync shape), before moe_shared() and the staging-ahead thread
// launch; gpu_group_fetch_plan() is only the finish - one wait on ev_fetch, the pinned-to-h_* copies, then
// the same eligibility checks as the sync fetch (err==0, sum(count)==rr, every count >= 0, scalars inside
// their ranges and the host round walk landing on K2's n_round), checked before any dependent launch
// (K3/act) is queued.  A not-issued finish (issue refused) keeps the sync stream wait + copies verbatim.
// Any refusal returns false and the caller runs today's host grouping, statement for statement.
bool gpu_group_fetch_issue(GpuGroupShadow* sh, int n_expert, int rr, int per_round, void* fence) {
    if (!gpu_group_on()) return false;   // the arm's branch: no wait, no copy
    if (sh == nullptr || !sh->s2_on || sh->side == nullptr || sh->p_count == nullptr) return false;
    if (n_expert <= 0 || n_expert > 1024 || rr <= 0 || per_round <= 0) return false;
    ck(cudaStreamWaitEvent(sh->side, (cudaEvent_t) fence, 0), "gpu group hist");
    ck(cudaMemcpyAsync(sh->p_count, sh->d_count, (size_t) n_expert * sizeof(int32_t), cudaMemcpyDeviceToHost,
                       sh->side),
       "gpu group hist");
    ck(cudaMemcpyAsync(sh->p_err, sh->d_err, sizeof(int32_t), cudaMemcpyDeviceToHost, sh->side), "gpu group hist");
    ck(cudaMemcpyAsync(sh->p_scalars, sh->d_scalars, sh->h_scalars.size() * sizeof(int32_t),
                       cudaMemcpyDeviceToHost, sh->side),
       "gpu group hist");
    ck(cudaMemcpyAsync(sh->p_group, sh->d_group, (size_t) n_expert * sizeof(int32_t), cudaMemcpyDeviceToHost,
                       sh->side),
       "gpu group hist");
    ck(cudaMemcpyAsync(sh->p_bounds, sh->d_bounds, (size_t) (n_expert + 1) * sizeof(int32_t),
                       cudaMemcpyDeviceToHost, sh->side),
       "gpu group hist");
    ck(cudaMemcpyAsync(sh->p_cb, sh->d_cb,
                       (size_t) qwen4::group_classes() * ((size_t) n_expert + 1) * sizeof(int32_t),
                       cudaMemcpyDeviceToHost, sh->side),
       "gpu group hist");
    ck(cudaEventRecord(sh->ev_fetch, sh->side), "gpu group hist");
    sh->fetch_issued = true;
    return true;
}

bool gpu_group_fetch_plan(GpuGroupShadow* sh, int n_expert, int rr, int n_ahead, int per_round, void* stream) {
    if (sh == nullptr || n_expert <= 0 || n_expert > 1024 || rr <= 0 || per_round <= 0) return false;
    if (sh->fetch_issued) {
        ck(cudaEventSynchronize(sh->ev_fetch), "gpu group hist");   // the one wait, at materialization only
        sh->fetch_issued = false;
        std::memcpy(sh->h_count.data(), sh->p_count, (size_t) n_expert * sizeof(int32_t));
        std::memcpy(&sh->h_err, sh->p_err, sizeof(int32_t));
        std::memcpy(sh->h_scalars.data(), sh->p_scalars, sh->h_scalars.size() * sizeof(int32_t));
        std::memcpy(sh->h_group.data(), sh->p_group, (size_t) n_expert * sizeof(int32_t));
        std::memcpy(sh->h_bounds.data(), sh->p_bounds, (size_t) (n_expert + 1) * sizeof(int32_t));
        std::memcpy(sh->h_cb.data(), sh->p_cb,
                    (size_t) qwen4::group_classes() * ((size_t) n_expert + 1) * sizeof(int32_t));
    } else {
        ck(cudaStreamSynchronize(cs(stream)), "gpu group hist");
        ck(cudaMemcpy(sh->h_count.data(), sh->d_count, (size_t) n_expert * sizeof(int32_t),
                      cudaMemcpyDeviceToHost),
           "gpu group hist");
        ck(cudaMemcpy(&sh->h_err, sh->d_err, sizeof(int32_t), cudaMemcpyDeviceToHost), "gpu group hist");
        ck(cudaMemcpy(sh->h_scalars.data(), sh->d_scalars, sh->h_scalars.size() * sizeof(int32_t),
                      cudaMemcpyDeviceToHost),
           "gpu group hist");
        ck(cudaMemcpy(sh->h_group.data(), sh->d_group, (size_t) n_expert * sizeof(int32_t), cudaMemcpyDeviceToHost),
           "gpu group hist");
        ck(cudaMemcpy(sh->h_bounds.data(), sh->d_bounds, (size_t) (n_expert + 1) * sizeof(int32_t),
                      cudaMemcpyDeviceToHost),
           "gpu group hist");
        ck(cudaMemcpy(sh->h_cb.data(), sh->d_cb,
                      (size_t) qwen4::group_classes() * ((size_t) n_expert + 1) * sizeof(int32_t),
                      cudaMemcpyDeviceToHost),
           "gpu group hist");
    }
    if (sh->h_err != 0) return false;   // an out-of-range pick: the host grouping is the refusal's answer
    long long sum = 0;
    for (int e = 0; e < n_expert; ++e) {
        if (sh->h_count[(size_t) e] < 0) return false;
        sum += sh->h_count[(size_t) e];
    }
    if (sum != rr) return false;
    const int n_cached = sh->h_scalars[0], n_group = sh->h_scalars[1];
    if (n_cached < 0 || n_group < n_cached || n_group > n_expert) return false;
    if (sh->h_scalars[2] != sh->s2_n_seg || sh->h_scalars[4] != rr) return false;
    if (sh->h_scalars[5] < 0 || sh->h_scalars[5] > rr) return false;
    if (sh->h_bounds[(size_t) n_cached] != sh->h_scalars[5]) return false;   // rc, as bounds[n_cached] reads it below
    if (n_ahead > 0 && n_cached + n_ahead > n_group) return false;
    int n_round = 0, at_round = n_cached;
    if (n_ahead > 0) {
        n_round = 1;
        at_round = n_cached + n_ahead;
    }
    while (at_round < n_group) {
        at_round = std::min(at_round + per_round, n_group);
        ++n_round;
    }
    if (n_round != sh->h_scalars[3]) return false;   // K2's round count must land on the host walk's
    for (int g = 0; g < n_group; ++g)
        if (sh->h_group[(size_t) g] < 0 || sh->h_group[(size_t) g] >= n_expert) return false;
    if (sh->h_bounds[0] != 0 || sh->h_bounds[(size_t) n_group] != rr) return false;
    for (int g = 1; g <= n_cached; ++g)   // the cached bounds; staged bounds past n_cached are unset at several tile classes
        if (sh->h_bounds[(size_t) g] < sh->h_bounds[(size_t) g - 1]) return false;
    return true;
}
}  // namespace

// A MoE layer for a prompt batch: the experts on the GPU, by llama.cpp's MMQ.  A row is a token and one
// of the experts it routes to.  The rows are sorted by expert, the experts of the VRAM cache first; the other
// experts pass through the staging buffer, as many at a time as it holds.  A full batch starts the copy of
// L.ahead before it knows the routing, on a stream of its own, so the upload runs under the layer's attention.
// A call that copies only the experts it routes to leaves a share of them to the CPU, which computes them while
// the others are copied: the share that had the two take about as long (Options::cpu_share).
void Engine::moe_rows(Layer& L, int il, int n) {
    const int rr = n * n_used_;
    const size_t cap = (size_t) rows_ * n_used_;
    const bool ahead = opt_.stage_ahead > 0 && (n >= opt_.stage_ahead || shared_ahead_);
    const bool spare = !ahead && opt_.cpu_share != 0 && !all_cached();   // the CPU may take some (below)
    // The layer's tables.  tok and place: a row's token, and its place among that token's experts.  bounds: each
    // expert's first row.  rel: the same for the experts of a staging round, counted from the round's first row.
    // w: the weight of each place.
    int32_t* tok = h_tab_;
    int32_t* place = tok + cap;
    int32_t* bounds = place + cap;
    int32_t* rel = bounds + n_expert_ + 1;
    float* w = (float*) (rel + 2 * n_expert_ + 2);
    int32_t* cb = (int32_t*) (w + cap);   // per class: the cached experts' first rows, in the order of the slots
    // HYPER_STAGED_TILE_KINDS: per size class and round, the staged experts' first rows (tb), and the same counted
    // from the round's first row (tb + n_tile * tile_row)
    int32_t* tb = cb + kClasses * ((size_t) n_expert_ + 1);
    router_scores(L, n);
    // Routed on the card, a batch hands the host its picks: the host took longer to route a batch of 1,024 tokens
    // than the card took for its experts.
    const bool on_card = route_card(il, n, d_ids_, d_wts_);
    // A prompt read whose router already ran on the card builds its row table there (moe_rows_table()).
    // Then the weights never leave d_wts_ and no row comes back: the host keeps the ids alone, because the
    // partner table learns from every token's picked set and the cache counters count them, and it keeps the
    // plan (which experts are cached and in which order).  A layer the CPU also serves (spare, so n_cpu > 0) or a
    // window's few tokens (n <= 16) keeps the whole host table: the CPU's entries carry a place and a weight only
    // the host loop knows, and moe()/moe_card() already own the small-call routing.
    const bool tab_card = on_card && n > 16 && !spare;
    // F3 S1+S2 shadows (observe only): the picks are on the card and have not crossed yet, so the hist launches
    // here and, on the tab_card path, K2 right after it on the same stream; gpu_group_hist_compare() runs after
    // the host grouping built its plan, which is the first place its arrays exist to compare against.
    GpuGroupShadow* gg_shadow = on_card ? gpu_group_hist_launch(d_ids_, rr, n_expert_, st_) : nullptr;
    if (gg_shadow != nullptr && tab_card)   // F3 S2 shadow (observe only; tab_card excludes spare, so on_cpu is 0)
        gpu_group_offsets_launch(gg_shadow, L, ahead, staged_tiles_.data(), (int) staged_tiles_.size(),
                                 stage_bytes_, n_expert_, st_);
    if (on_card) {
        copy2(d_ids_, h_ids_, rr, nullptr, nullptr, 0, st_);
        if (!tab_card) copy2(d_wts_, w, rr, nullptr, nullptr, 0, st_);
        if (spare) copy2(xn_, h_x_, n * n_embd_, nullptr, nullptr, 0, st_);
    } else if (spare) {
        copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
    } else {
        ck(cudaMemcpyAsync(h_rl_, rl_, (size_t) n * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "router");
    }
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");

    // F3 S4 overlapped fetch issue: side-stream D2H copies before moe_shared() and the staging-ahead thread
    // (neither reads the shadow plan); the gg_take gate below is the only wait, and K3/act stay after it.
    const size_t gg_denom = (size_t) L.gu_step + L.d_bytes;
    const int gg_per_round = gg_denom > 0 ? (int) (stage_bytes_ / gg_denom) : 0;
    if (gpu_group_on() && gg_shadow != nullptr && gg_shadow->s2_on && tab_card)
        gpu_group_fetch_issue(gg_shadow, n_expert_, rr, gg_per_round, ev_);

    moe_shared(L, il, n);

    // read() takes a layer's calls one after the other, so the buffer may hold this layer's experts from the
    // call before (staged_).  The ones copied ahead do not depend on the routing and are this call's too.  A
    // later round is this call's only if it routes to the same experts, and waiting to see means nothing is
    // copied ahead meanwhile.  That pays when the card gets to the routing in under half the time the copy
    // ahead takes: most of that copy then holds the card up.
    //
    // A small call on its own copies only the experts it routes to.  With another launch's experts the batched
    // kernels would split its sums another way, so it cannot take what a call before it left.  In a read of
    // several calls it copies ahead as the others do, and the copy is theirs too.
    if (ahead) plan_ahead(L, il);
    const int n_ahead = ahead ? (int) L.ahead.size() : 0;
    // Under a freeze the staging decisions are the measured times', and those are the machine's, not the
    // request's: a frozen answer takes the staging as it finds it, which is what the first token saw.
    // A slice of the staging area a grouped read keeps for this physical layer holds its experts from its earlier
    // application; the single buffer holds them from the call before.  A later round is this call's only if it
    // routes to the same experts, and waiting to see means nothing is copied ahead meanwhile.
    const bool set_ok = read_lookahead_ && stage_set_ >= 0 && stage_set_ < (int) stage_set_il_.size();
    stage_join();   // the layer before's fill is done before its experts are compared or the buffer is reused
    const int held_il = set_ok ? stage_set_il_[(size_t) stage_set_] : staged_il_;
    const std::vector<int32_t>& held = set_ok ? stage_set_ahead_[(size_t) stage_set_] : staged_;
    const bool mine = stage_keeps(ahead, held_il, il, held == L.ahead, freeze_experts_, route_ms_, ahead_ms_);
    if (mine && set_ok) ++stage_kept_;
    const bool early = n_ahead > 0 && !mine;
    if (early) {
        // The fill and the copies go to a thread of their own: this one goes on to the cached experts (most of a
        // prompt's rows) and to the router, and joins before the staged rounds are read, so the card is not idle
        // while ~3 GB is copied out of the mapping.
        stage_ids_.assign(L.ahead.begin(), L.ahead.begin() + n_ahead);
        const int il_now = il;
        const int slot_now = stage_set_;
        stage_th_ = std::thread([this, il_now, slot_now] {
            cudaSetDevice(device_);
            const Layer& L2 = layers_[(size_t) il_now];
            ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
            stage(L2, stage_ids_.data(), (int) stage_ids_.size(), up_);
            ck(cudaEventRecord((cudaEvent_t) ev_ahead_, cs(up_)), "expert staging");
            if (slot_now >= 0 && slot_now < (int) ev_slot_.size())
                ck(cudaEventRecord((cudaEvent_t) ev_slot_[(size_t) slot_now], cs(up_)), "expert staging");
        });
    }
    const Clock::time_point t0 = Clock::now();
    // F3 S4, the early switch (design sections 3-4: "tiny counts/most fetch gates launches; per-call
    // err/sum refusal falls back"): arm, shadow and K2 ran, tab_card holds, and the fetched plan is
    // clean - the overlapped fetch's ev_fetch wait here is the fence's replacement on this leg (the side
    // stream waited ev_, so it also joins the async ids copy enqueued above, kept at its slot for the
    // partner hint below).  Any refusal, arm off included, takes today's fence drain, statement for
    // statement.
    const bool gg_take = gpu_group_on() && gg_shadow != nullptr && gg_shadow->s2_on && tab_card &&
                         gpu_group_fetch_plan(gg_shadow, n_expert_, rr, n_ahead, gg_per_round, st_);
    if (!gg_take) ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    if (ahead && !early && !freeze_experts_) route_ms_ = ms_since(t0);
    stats_.route_wait_ms += ms_since(t0);

    const size_t cb_row = (size_t) n_expert_ + 1;
    const int32_t* d_tok = tab_;
    const int32_t* d_place = d_tok + cap;
    const int32_t* d_bounds = d_place + cap;   // the four plan locals below are repointed at the F3 S3 switch
    const int32_t* d_rel = d_bounds + n_expert_ + 1;
    const float* d_w = (const float*) (d_rel + 2 * n_expert_ + 2);
    int32_t* d_cb = (int32_t*) (d_w + cap);
    int32_t* d_tb = d_cb + kClasses * cb_row;

    // A token's routing is a softmax over every expert and a search for the largest few.  On one thread it was
    // 0.9 s of the 2.4 s a 7,709-token prompt took with 40 layers of 256 experts, so the host's threads take a
    // stretch of tokens each.
    const int parts = on_card ? 0 : std::min(workers_->threads(), (n + kStageRows - 1) / kStageRows);
    if (on_card) std::copy(h_ids_, h_ids_ + rr, ids_.begin());
    if (parts > 0) workers_->run(parts, [&](int p) {
        float* tmp = route_tmp_.data() + (size_t) p * 2 * n_expert_;
        const int end = (int) ((int64_t) n * (p + 1) / parts);
        for (int t = (int) ((int64_t) n * p / parts); t < end; ++t)
            route(il, h_rl_ + (size_t) t * n_expert_, tok_ ? tok_[t] : -1, ids_.data() + (size_t) t * n_used_,
                  w + (size_t) t * n_used_, tmp);
    });
    count_.assign((size_t) n_expert_, 0);
    if (gg_take) {
        // F3 S4: the fetched counts are the counts; the folds count_routed_ids also made are exact
        // per-expert adds of them (design section 3), read_use_'s fold below reads count_ either way.
        std::copy(gg_shadow->h_count.begin(), gg_shadow->h_count.begin() + n_expert_, count_.begin());
        int64_t* use_row = use_.data() + (size_t) il * n_expert_;
        float* prompt_row = pool_ ? prompt_use_.data() + (size_t) il * n_expert_ : nullptr;
        for (int e = 0; e < n_expert_; ++e) {
            use_row[e] += count_[(size_t) e];
            if (prompt_row != nullptr) prompt_row[e] += (float) count_[(size_t) e];
        }
    } else {
        count_routed_ids(ids_.data(), rr, n_expert_, count_.data(),
                         use_.data() + (size_t) il * n_expert_,
                         pool_ ? prompt_use_.data() + (size_t) il * n_expert_ : nullptr);
    }
    // HYPER_QWEN4_HEAT_EVICT=1: session heat from this call's own counts, both counting legs (the GPU-fetched
    // count_ copy above and count_routed_ids) - one add per routed id, exactly as use_ took it, plus the
    // written-token stamp the coldest rule's tie-break reads.  fold_read() must not add again: read_use_ folds
    // into recent_/policy only, and this fold already counted the read.  The stamp advances by this call's own
    // token count, so it is a written-token clock, and an expert this call did not route keeps its old stamp
    // (a zero count never refreshes it).
    if (qwen4_heat_evict_arm()) {
        const size_t heat_base = (size_t) il * (size_t) n_expert_;
        if (heat_base + (size_t) n_expert_ <= heat_use_.size() &&
            heat_base + (size_t) n_expert_ <= last_fire_.size()) {
            uint32_t* heat_row = heat_use_.data() + heat_base;
            int64_t* fire_row = last_fire_.data() + heat_base;
            const int64_t fire_now = (heat_clock_ += n);
            for (int e = 0; e < n_expert_; ++e) {
                if (count_[(size_t) e] == 0) continue;
                heat_row[e] += (uint32_t) count_[(size_t) e];
                fire_row[e] = fire_now;
            }
        }
    }
    // Phase 2: a read's routed experts per layer, added to recent_ once at the read's end (fold_read()), never here.
    if (read_active_ && read_use_.size() >= (size_t) (il + 1) * n_expert_) {
        uint32_t* r = read_use_.data() + (size_t) il * n_expert_;
        for (int e = 0; e < n_expert_; ++e) r[e] += (uint32_t) count_[(size_t) e];
    }
    // The partner memory sees the same routing, one observe per routed token per layer: F3 S4 moves that
    // observe to after this call's launches are queued (below), so the async ids copy the fetch wait
    // joined overlaps the card instead of holding the launch path; it still lands before buffer reuse.
    if (pool_ && il == first_moe_layer()) prompt_rows_ += n;
    // The CPU computes some of the routed experts outside VRAM while the others are copied: the ones the fewest
    // tokens chose, whose copy costs as much as any other's and which cost the CPU about as much as their tokens.
    int n_spare = 0, n_cpu = 0;
    const int size = cpu_share::bucket_of(n);   // which of share_
    on_cpu_.assign((size_t) n_expert_, 0);
    if (spare) {
        spare_.clear();
        // under the RAM budget, the ones in kept_ or pool_ only: the card gets the others through the staging buffer
        const uint8_t* kept = kept_.empty() ? nullptr : kept_.data() + (size_t) il * n_expert_;
        for (int e = 0; e < n_expert_; ++e)
            if (count_[(size_t) e] > 0 && !L.slot[(size_t) e] && (!pool_ || kept[e] || pool_has(il, e)))
                spare_.push_back(e);
        std::stable_sort(spare_.begin(), spare_.end(),
                         [&](int32_t a, int32_t b) { return count_[(size_t) a] < count_[(size_t) b]; });
        n_spare = (int) spare_.size();
        // HYPER_QWEN4_PREFILL_CPU_SHARE_NT: the width rule, at the one place this engine picks the CPU's
        // experts.  An expert joins the CPU share only when at most NT of this chunk's tokens routed to it
        // (cheapest first, the order above), and only a chunk up to the share's MAX is the share's at all.  The
        // share's size still comes from every expert the card would stream, so the width narrows the list and
        // never widens it.  Unset or 0 is today's round(share x n_spare) over every spare expert, byte for byte.
        const int width = prefill_share_width::nt();
        if (kCpuSharePartition) {
            // HYPER_QWEN4_CPU_SHARE_CAP (cpu_share.hpp, owner order 2026-12-11): the picked share - the
            // operator's fixed --cpu-share exactly as the adaptive bucket - is locked under the ceiling
            // here, the one read every branch below partitions from (the width take included).  Picks
            // above the cap stay off on_cpu_ and take the staged GPU groups build_groups() already
            // carries them in: nothing is dropped, the residual merely changes lane.
            const double s = cpu_share::clamp_share(opt_.cpu_share > 0 ? std::min(opt_.cpu_share, 1.f) : share_[size]);
            if (width <= 0) {
                n_cpu = cpu_share::partition(s, n_spare);
            } else if (!prefill_share_width::chunk_in_share(n, width)) {
                n_cpu = 0;   // above the share's chunk limit every expert is staged: no CPU share
            } else {
                spare_.erase(std::remove_if(spare_.begin(), spare_.end(),
                                            [&](int32_t e) {
                                                return !prefill_share_width::admits(count_[(size_t) e], width);
                                            }),
                             spare_.end());
                n_cpu = prefill_share_width::take(s, n_spare, (int) spare_.size());
            }
        } else {
            n_cpu = n_spare;   // the control arm: every expert the card cannot hold is the CPU's
        }
        for (int j = 0; j < n_cpu; ++j) on_cpu_[(size_t) spare_[(size_t) j]] = 1;
    }
    // The cached experts that have rows, class after class and a class's in the order of the slots (chan_ has
    // every cached expert in that order); the experts already on their way; then the others that have rows.
    chan_.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (L.slot[(size_t) e]) chan_.push_back(e);
    std::sort(chan_.begin(), chan_.end(),
              [&](int32_t a, int32_t b) { return L.slot[(size_t) a] < L.slot[(size_t) b]; });
    const int n_chan = (int) chan_.size();
    sent_.assign((size_t) n_expert_, 0);
    for (int j = 0; j < n_ahead; ++j) sent_[(size_t) L.ahead[(size_t) j]] = 1;
    int n_cached = 0;
    int n_group = 0;
    if (gg_take) {
        // F3 S4: group order and its cached count are the fetched scalars/copy (the K2 output the
        // fetch validated); chan_/sent_/on_cpu_ above stay built ids-independently for the runs.
        n_cached = gg_shadow->h_scalars[0];
        n_group = gg_shadow->h_scalars[1];
        group_.assign(gg_shadow->h_group.begin(), gg_shadow->h_group.begin() + n_group);
    } else {
        qwen4::build_groups(group_, n_cached, n_expert_, count_.data(), chan_.data(), n_chan, L.ahead.data(), n_ahead,
                            sent_.data(), on_cpu_.data(), L.slot.data());
        n_group = (int) group_.size();
    }
    auto rows_of = [&](int g) { return count_[(size_t) group_[(size_t) g]]; };

    const size_t gu2 = L.gu2(), step = L.gu_step;   // a slot's down is gu2 in; staged experts are step apart
    // a round is what the staging buffer holds at a time; round_ has the first group of each, and the end
    const int per_round = (int) (stage_bytes_ / (step + L.d_bytes));
    round_.assign(1, n_cached);
    if (n_ahead > 0) round_.push_back(n_cached + n_ahead);
    while (round_.back() < n_group) round_.push_back(std::min(round_.back() + per_round, n_group));
    const int n_round = (int) round_.size() - 1;
    const int n_tile = (int) staged_tiles_.size() + 1;   // the size classes of a round's experts
    const size_t tile_row = (size_t) 2 * n_expert_ + 2;
    const auto tile_of = [&](int rows) {
        return qwen4::staged_class(staged_tiles_.data(), (int) staged_tiles_.size(), rows);
    };
    int rg = 0;   // the card's rows
    if (gg_take) {
        // F3 S4: bounds and cb are the fetched copies (rc below reads bounds[n_cached] either way, and
        // the fused pair reads the host cb); the host first_/tb writes die here - the device first[]
        // feeds the row table and the device tb feeds the staged launches on this leg.  round_row_ is
        // the rounds' cumulative rows: bounds[round_[r]] at one tile class, the same cumulative sum
        // over each round's groups at several (each expert's rows advance at exactly once there).
        std::copy(gg_shadow->h_bounds.begin(), gg_shadow->h_bounds.begin() + n_expert_ + 1, bounds);
        std::copy(gg_shadow->h_cb.begin(),
                  gg_shadow->h_cb.begin() + (size_t) qwen4::group_classes() * cb_row, cb);
        round_row_.assign((size_t) n_round + 1, 0);
        if (n_tile == 1) {
            for (int r = 0; r <= n_round; ++r) round_row_[(size_t) r] = bounds[round_[(size_t) r]];
        } else {
            round_row_[0] = bounds[n_cached];
            for (int r = 0; r < n_round; ++r) {
                int acc = round_row_[(size_t) r];
                for (int g = round_[(size_t) r]; g < round_[(size_t) r + 1]; ++g)
                    acc += count_[(size_t) group_[(size_t) g]];
                round_row_[(size_t) r + 1] = acc;
            }
        }
        rg = gg_shadow->h_scalars[4];
    } else {
        int at = qwen4::assign_group_rows(group_.data(), 0, n_cached, count_.data(), bounds, first_.data(), 0);
        bounds[n_cached] = at;
        round_row_.assign((size_t) n_round + 1, 0);
        if (n_tile == 1) {
            at = qwen4::assign_group_rows(group_.data(), n_cached, n_group, count_.data(), bounds, first_.data(), at);
            bounds[n_group] = at;
            for (int r = 0; r <= n_round; ++r) round_row_[(size_t) r] = bounds[round_[(size_t) r]];
        } else {
            // A round's rows lie class after class, and a class has bounds in which the other classes' experts have none
            // (as the cached experts' cb below), so that a launch's tile is as wide as its class's largest expert needs.
            // A row's product does not depend on the tile it is in, so the results are one launch's (within rounding
            // where MMQ uses stream-k).
            for (int r = 0; r < n_round; ++r) {
                const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
                round_row_[(size_t) r] = at;
                for (int k = 0; k < n_tile; ++k) {
                    int32_t* ta = tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                    int32_t* tr = ta + (size_t) n_tile * tile_row;
                    for (int j = 0; j < m; ++j) {
                        ta[j] = at;
                        tr[j] = at - round_row_[(size_t) r];
                        if (tile_of(rows_of(g0 + j)) == k) {
                            first_[(size_t) group_[(size_t) (g0 + j)]] = at;
                            at += rows_of(g0 + j);
                        }
                    }
                    ta[m] = at;
                    tr[m] = at - round_row_[(size_t) r];
                }
            }
            round_row_[(size_t) n_round] = at;
            bounds[n_group] = at;
        }
        rg = at;
    }
    host_.clear();
    const ExpertScales es = expert_scales(L, d_ex_);
    // The rel fill and the cb walk stood after the row table; they read only bounds/count/chan (host arrays the
    // table never writes: it writes the device tok/place/w), so they run here instead, ahead of the F3 compare
    // whose oracle they complete.  Same statements, same values, arm off included.  F3 S4: on the taken leg
    // both die - rel's host copy has no reader left (the device d_rel feeds the launches) and cb was
    // materialized from the fetched copy above.
    if (!gg_take) {
        for (int r = 0; n_tile == 1 && r < n_round; ++r)
            for (int g = round_[(size_t) r]; g <= round_[(size_t) r + 1]; ++g)
                rel[g - n_cached + r] = bounds[g] - bounds[round_[(size_t) r]];
        // A class's launch runs over every cached expert of a run of slots, and the others must have no rows in it:
        // cb has, for each class, where an expert's rows start when only that class's experts have any.  The walk is
        // the runtime ladder's classes; cb itself is sized for the maximum, so the classes past it stay as they were.
        for (int c = 0, at = 0; c < qwen4::group_classes(); ++c) {
            int32_t* b = cb + (size_t) c * cb_row;
            for (int j = 0; j < n_chan; ++j) {
                b[j] = at;
                const int rows = count_[(size_t) chan_[(size_t) j]];
                if (rows > 0 && tile_class(rows) == c) at += rows;
            }
            b[n_chan] = at;
        }
    }
    // F3 S3 switch: the compare runs before the compaction it can drive, and clean this call means the one
    // mismatch counter did not move under it.  s2_on says K2 launched this call (a refused offsets launch
    // leaves the shadow plan stale, so a counts-only compare can never switch).  Arm off leaves gg_shadow
    // null and no compare runs; any gate failing keeps today's host path below, statement for statement.
    // F3 S4: the taken leg (gg_take, decided at the fence) skips this compare - its oracle is the host
    // plan the taken leg never built, and its validity was the fetch's sum/err/scalars instead.  The
    // compare and its counter-clean gate below stand verbatim for every unswitched leg.
    const long long gg_mismatch_before = g_gpu_group_mismatch.load();
    if (gg_shadow != nullptr && !gg_take)   // F3 S1+S2 shadow compare (its counter delta gates the S3 switch below)
        gpu_group_hist_compare(gg_shadow, count_.data(), group_.data(), n_cached, n_group, first_.data(), bounds,
                               cb, tb, rel, round_.data(), (int) round_.size() - 1, chan_.data(), n_chan, n_tile,
                               (int) tile_row, n_expert_, il, st_);
    const bool gg_switch = gg_take || (gpu_group_on() && gg_shadow != nullptr && gg_shadow->s2_on &&
                                       g_gpu_group_mismatch.load() == gg_mismatch_before && tab_card);
    if (gg_switch) {
        // The tab_card launches read the device plan the compare just proved word for word (the shadow buffers
        // carry the same layouts); tok/place/w stay in tab_, written by the row table below.
        d_bounds = gg_shadow->d_bounds;
        d_rel = gg_shadow->d_rel;
        d_cb = gg_shadow->d_cb;
        d_tb = gg_shadow->d_tb;
    }
    // The card path's rows are already here: expert e's rows start at first_[e] and are its places in increasing
    // order, which moe_rows_table() writes from d_ids_/d_wts_ under experts/qwen4_row_table.hpp's rule.
    // The host loop below is that same rule for the shapes the card cannot serve, and qwen4_row_table_test holds
    // the two to one another.  first_ is not advanced on the card path: the kernel reads it as the expert's start.
    if (tab_card) {
        int32_t* const dtok = tab_;
        int32_t* const dplace = dtok + cap;
        float* const dweight = (float*) (dtok + 2 * cap + 3 * (size_t) (n_expert_ + 1));
        if (gg_switch) {
            // F3 S3, K3 reused verbatim: the same row table, fed the K2 shadow's device first[] on this
            // stream (ordered after K2, and the compare's stream wait already drained it).  No host first[]
            // staging crosses for this leg; the fallback branch below is today's, byte for byte.
            moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, gg_shadow->d_first,
                           L.h_s_down.empty() ? nullptr : fp(L.s_down), dtok, dplace, dweight, d_ex_, st_);
        } else {
            // first_ is a plain vector, and an async copy from pageable memory stages through the driver and can stop
            // this thread: the pinned copy rides the stream instead.
            std::copy(first_.begin(), first_.end(), h_first_);
            ck(cudaMemcpyAsync(d_first_, h_first_, (size_t) n_expert_ * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
               "expert rows");
            moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, d_first_,
                           L.h_s_down.empty() ? nullptr : fp(L.s_down), dtok, dplace, dweight, d_ex_, st_);
        }
    } else {
        for (int i = 0; i < rr; ++i) {
            const size_t e = (size_t) ids_[(size_t) i];
            if (!L.h_s_down.empty()) w[i] *= L.h_s_down[e];   // NVFP4's down scale goes on the weight (ExpertScales)
            if (on_cpu_[e]) {   // by token, as cpu_experts() takes them, and nothing of it in the card's sum
                const float gs = es.gate ? L.h_s_gate[e] : 1.f, us = es.up ? L.h_s_up[e] : 1.f;
                if (const uint8_t* p = pool_has(il, (int) e))
                    host_.push_back({p, p + L.gu_bytes, p + L.gu2(), w[i], i / n_used_, gs, us});
                else
                    host_.push_back({L.exp_gate + e * L.gu_stride, L.exp_up + e * L.u_stride, L.exp_down + e * L.d_bytes,
                                     w[i], i / n_used_, gs, us});
                w[i] = 0.f;
                continue;
            }
            const int row = first_[e]++;
            // The same rule the card builder calls: only the row's arrival at first_[e] + its rank is the host's.
            const qwen4::RowEntry re = qwen4::row_entry(ids_.data(), w, i, n_used_, 1.f);
            tok[row] = re.tok;
            place[row] = re.place;
            h_ex_[row] = re.e;
        }
    }
    // On the card path only the plan crosses: bounds and rel, then cb and tb.  tok, place, w and the experts were
    // written by the kernel and are not overwritten with a host copy of them.  F3 S3: neither crossing runs on
    // the switched leg (the shadow plan buffers feed the launches instead); the fallback leg is today's.
    if (tab_card && !gg_switch) {
        const size_t plan = 2 * (size_t) cap, plan_len = 3 * (size_t) (n_expert_ + 1);
        const size_t tail = plan + plan_len + (size_t) cap;   // past w: cb and tb
        const size_t tail_len = (size_t) kClasses * cb_row + 2 * (size_t) n_tile * tile_row * (n_tile > 1);
        ck(cudaMemcpyAsync(tab_ + plan, h_tab_ + plan, plan_len * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
           "expert rows");
        if (tail_len > 0)
            ck(cudaMemcpyAsync(tab_ + tail, h_tab_ + tail, tail_len * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
               "expert rows");
    } else if (!tab_card) {
        ck(cudaMemcpyAsync(tab_, h_tab_,
                           (3 * cap + 3 * (size_t) n_expert_ + 3 + kClasses * cb_row + 2 * n_tile * tile_row * (n_tile > 1)) *
                               sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)),
           "expert rows");
        if ((es.gate || es.up) && rg > 0)
            ck(cudaMemcpyAsync(d_ex_, h_ex_, (size_t) rg * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
               "expert rows");
    }

    const int rc = bounds[n_cached];   // the rows of the cached experts
    stats_.batch_cached += rc;
    stats_.batch_staged += rg - rc;

    const float limit = clamp_exp_[(size_t) il];
    // An NVFP4 expert keeps type 40 here and mmq.cu's LUT tile multiplies it.  The halves path is the measured
    // loser on this rig (453 against 563 tok/s at 2k), so it stays opt-in: HYPER_NVFP4_HALVES=1 for an A/B.
    const int gt = (int) L.gu_type, ut = (int) L.u_type, dt = (int) L.d_type;
    const bool guard = half_sum_guard_ && Mmq::half_sums(dt);   // the down rows keep their sums in halves
    const int64_t ff = n_ff_exp_, ff2 = 2 * ff;
    // A mixed layer multiplies gate and up apart, n_ff rows each, up's into the second half of a row: its rows
    // quantized for up's type too, since quantize() writes them for the matrix type they meet.
    const int64_t gu_rows = L.mixed() ? ff : ff2;
    const auto up_mul = [&](const uint8_t* w, size_t stride, int m, const int32_t* bounds, int64_t most) {
        if (L.mixed())
            mmq_->mul(w + L.gu_bytes, ut, ff, n_embd_, stride, m, mqu_, bounds, iota_, rg, most, gu_ + ff, ff2, st_);
    };
    // HYPER_QWEN4_MOE_FUSED=1's prompt precondition.  The pair carries this layer (moe_fused_supported(): Q8_0, IQ4_XS,
    // Q4_K or Q5_K rows, IQ4_XS gate/up with Q5_K down included, a type apart for gate/up and down), the layer
    // multiplies gate and up as one matrix of gate's type (a mixed gate/up layer has two images, mqu_), and no expert
    // carries an NVFP4 scale row (ExpertScales).  Half sums need no guard here: the pair writes its own Q8_1 block and
    // its down row dot reads only that block's scale, never its half sum, so a sum past a half's range is not read.
    // The guard's rescale, when this layer has one, may not touch a fused row: the layer is fused whole or not at all.
    const bool mf_ok = moe_fused_arm() && !L.mixed() && L.h_s_gate.empty() && L.h_s_up.empty() &&
                       moe_fused_supported(gt, dt, n_embd_, n_ff_exp_);
    // HYPER_QWEN4_MOE_FUSED_IQ=1: the IQ4_XS gate/up + Q5_K down pair (kernels/moe/moe_fused_iq.cu), its own arm,
    // off by default.  It runs only where the older pair did not: a guarded down keeps the unfused sequence (the
    // guard's rescale cannot touch a fused row), and a mixed layer or an NVFP4 scale row is refused by name.
    const bool iq_ok = qwen4::moe_fused_iq_on() && !L.mixed() && L.h_s_gate.empty() && L.h_s_up.empty() && !guard &&
                       qwen4::moe_fused_iq_supported(n_embd_, n_ff_exp_, (uint32_t) L.gu_type, (uint32_t) L.d_type);
    int holds = -1;   // the round in the buffer when this call is done
    bool iq_xq = false;   // this call's tokens are in the pair's Q8_1 image (xq_)
    // The card's part.  With the CPU's beside it, the rows of its experts' places are left at nothing.
    const auto card = [&] {
        if (n_cpu > 0) ck(cudaMemsetAsync(dx_, 0, (size_t) rr * n_embd_ * sizeof(float), cs(st_)), "expert rows");
        if (rg > 0) Mmq::quantize(xn_, d_tok, mq_, gt, n_embd_, n_embd_, rg, st_);
        if (rg > 0 && L.mixed()) Mmq::quantize(xn_, d_tok, mqu_, ut, n_embd_, n_embd_, rg, st_);

        // The cached experts whose slots lie one behind the other are the matrices of one launch, as the experts of
        // a staging round are; a launch for each class that has rows among them.  The cache is filled a layer's
        // experts side by side, so that is the whole layer until experts trade slots (follow()).  A launch for each
        // expert was a sixth of a long prompt's time in a model with 256 experts a layer.
        auto slot_of = [&](int j) { return L.slot[(size_t) chan_[(size_t) j]]; };
        runs_.clear();
        for (int j = 0; j < n_chan;) {
            int m = 1, most[kClasses] = {};
            while (j + m < n_chan && slot_of(j + m) == slot_of(j + m - 1) + L.slot_bytes) ++m;
            for (int i = j; i < j + m; ++i) {
                const int rows = count_[(size_t) chan_[(size_t) i]];
                if (rows > 0) {
                    const int c = tile_class(rows);
                    most[c] = std::max(most[c], rows);
                }
            }
            for (int c = 0; c < qwen4::group_classes(); ++c) {
                if (most[c] <= 0) continue;
                runs_.push_back({c, j, m, most[c]});
            }
            j += m;
        }
        // A phase-swap shrink nulls a slot the cache gives up, but chan_ was built by dropping exactly the null
        // entries (above), so a null can never reach this loop - the 2026-12-11 guard written against null alone
        // was dead code and the crash it meant to name went unnamed.  The state that survives a bad cut is a
        // NON-NULL slot whose address lies in VRAM the cut unmapped; MMQ reads it and faults.  So the test here is
        // the extent, not nullness: every slot a run hands to mmq_->mul must lie wholly inside the mapped arena.
        // The decode path compacts evicted entries out (moe.cpp, 2026-12-10); a prompt run cannot drop an expert's
        // rows without a wrong answer, so it refuses by name: the request stops with the layer and expert, never a
        // silent zero and never a 0xC0000005 inside a kernel.
        const uintptr_t slot_lo = (uintptr_t) exp_;
        const uintptr_t slot_hi = slot_lo + arena_.mapped;
        for (const Run& r : runs_)
            for (int j = r.j; j < r.j + r.m; ++j) {
                const uint8_t* slot = slot_of(j);
                const uintptr_t at = (uintptr_t) slot;
                if (slot == nullptr || at < slot_lo || at > slot_hi ||
                    L.slot_bytes > (size_t) (slot_hi - at))
                    throw std::runtime_error("qwen4: layer " + std::to_string(il) + " expert " +
                                             std::to_string(chan_[(size_t) j]) +
                                             " has no mapped slot during the prompt run (" +
                                             std::to_string((unsigned long long) at) + " outside " +
                                             std::to_string((unsigned long long) slot_lo) + ".." +
                                             std::to_string((unsigned long long) slot_hi) + ")");
            }
        // ---- F2 rows-down switch (HYPER_QWEN4_ROWS_DOWN=1, F3-S4 taken leg only) ----------------------------
        // The words are host-built from the plan this call already has; only the destination places come from the
        // device (one D2D copy a launch, d_place), so the taken leg adds no D2H.  A launch the plan cannot describe
        // (a type the kernel lacks, more than 16 experts, a run past the baked cap, a guarded or mixed layer) is left
        // as today's mmq_->mul, statement for statement.
        struct RdLoc {
            int off = -1;              ///< the plan's first word in the slab, -1 = no launch
            int table = 0;             ///< the expert table's first pointer in the table slab
            int experts = 0;           ///< grid.y
            int entries = 0;           ///< plan capacity and entries, one a routed row
            int max_rows = 0;          ///< the widest expert, host-known before the launch
            std::size_t w_offset = 0;  ///< the down matrix's offset in the table's slot (0 for a staged pointer)
            long long dst = 0;         ///< the first d_place row the launch writes
        };
        const bool rd_on = kernels::native_mmvq_rows_down_armed() && gg_take && (dt == 13 || dt == 23) &&
                           !L.mixed() && L.h_s_down.empty() && !guard && n_ff_exp_ % 256 == 0;
        std::vector<RdLoc> rd_cached, rd_staged;
        RowsDownScratch* rd_scratch = nullptr;
        if (rd_on) {
            rd_scratch = &rows_down_scratch();
            std::vector<int32_t> plan;
            std::vector<void*> tab(L.slot.begin(), L.slot.end());   // L.slot: the cached experts' slots
            const auto add_plan = [&](const std::vector<int>& ids, const std::vector<int>& cnts, int src_first,
                                      long long dst_first, bool local_ids, std::size_t down_at) {
                RdLoc loc;
                const int experts = (int) ids.size();
                if (experts < 1 || experts > kernels::kMmvqPlannedGroupsMax) return loc;
                int entries = 0, most = 0;
                for (int cnt : cnts) {
                    entries += cnt;
                    if (cnt > most) most = cnt;
                }
                if (entries < experts || most < 1 || most > kernels::kMmvqRowsDownRowsMax) return loc;
                const std::size_t off = plan.size();
                plan.resize(off + 4 + (std::size_t) (experts + 1) + 2 * (std::size_t) entries +
                                (std::size_t) experts,
                            0);
                int32_t* p = plan.data() + off;
                p[0] = experts;
                p[1] = entries;
                int32_t* start = p + 4;
                int32_t* src = start + experts + 1;
                int32_t* dst = src + entries;
                int32_t* id = dst + entries;
                int acc = 0;
                for (int g = 0; g < experts; ++g) {
                    start[g] = acc;
                    id[g] = local_ids ? g : ids[(std::size_t) g];
                    acc += cnts[(std::size_t) g];
                }
                start[experts] = acc;
                for (int e = 0; e < entries; ++e) src[e] = src_first + e;
                loc.off = (int) off;
                loc.entries = entries;
                loc.experts = experts;
                loc.max_rows = most;
                loc.dst = dst_first;
                if (local_ids) {
                    // a staged expert has no L.slot entry: its down lies in the staging buffer, d_bytes apart
                    loc.table = (int) tab.size();
                    loc.w_offset = 0;
                    for (int g = 0; g < experts; ++g)
                        tab.push_back(stage_base() + down_at + (std::size_t) ids[(std::size_t) g] * L.d_bytes);
                } else {
                    loc.table = 0;   // L.slot, indexed by the routed expert id
                    loc.w_offset = L.gu2();
                }
                return loc;
            };
            rd_cached.assign(runs_.size(), RdLoc{});
            for (std::size_t ri = 0; ri < runs_.size(); ++ri) {
                const Run& r = runs_[ri];
                const int base_abs = cb[(std::size_t) r.c * cb_row + r.j];
                std::vector<int> ids, cnts;
                for (int i = 0; i < r.m; ++i) {
                    const int e = chan_[(std::size_t) (r.j + i)];
                    const int rows_i = count_[(std::size_t) e];
                    if (rows_i > 0 && tile_class(rows_i) == r.c) {
                        ids.push_back(e);
                        cnts.push_back(rows_i);
                    }
                }
                rd_cached[ri] = add_plan(ids, cnts, base_abs, base_abs, false, 0);
            }
            rd_staged.assign((std::size_t) n_round * (std::size_t) n_tile, RdLoc{});
            for (int r = 0; r < n_round; ++r) {
                const int g0 = round_[(std::size_t) r], m = round_[(std::size_t) r + 1] - g0;
                const int r0 = round_row_[(std::size_t) r];
                const std::size_t down_at = pad((std::size_t) m * step);
                for (int k = 0; k < n_tile; ++k) {
                    int base_k = 0;
                    for (int j = 0; j < m; ++j) {
                        const int rows_j = rows_of(g0 + j);
                        if (rows_j > 0 && tile_of(rows_j) < k) base_k += rows_j;
                    }
                    std::vector<int> ids, cnts;
                    for (int j = 0; j < m; ++j) {
                        const int rows_j = rows_of(g0 + j);
                        if (rows_j > 0 && tile_of(rows_j) == k) {
                            ids.push_back(j);   // the round's position, the staging buffer's own order
                            cnts.push_back(rows_j);
                        }
                    }
                    rd_staged[(std::size_t) r * n_tile + k] =
                        add_plan(ids, cnts, base_k, (long long) r0 + base_k, true, down_at);
                }
            }
            if (!plan.empty()) {
                if (plan.size() > rd_scratch->words) {
                    int32_t* dp = nullptr;
                    int32_t* hp = nullptr;
                    ck(cudaMalloc((void**) &dp, plan.size() * sizeof(int32_t)), "rows down plan");
                    ck(cudaHostAlloc((void**) &hp, plan.size() * sizeof(int32_t), cudaHostAllocDefault),
                       "rows down plan");
                    rd_scratch->d_plan = dp;   // the old block stays: a call still in flight may read it
                    rd_scratch->h_plan = hp;
                    rd_scratch->words = plan.size();
                }
                std::memcpy(rd_scratch->h_plan, plan.data(), plan.size() * sizeof(int32_t));
                ck(cudaMemcpyAsync(rd_scratch->d_plan, rd_scratch->h_plan, plan.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, cs(st_)), "rows down plan");
            }
            if (!tab.empty()) {
                if (tab.size() > rd_scratch->tables) {
                    void** dt = nullptr;
                    void** ht = nullptr;
                    ck(cudaMalloc((void**) &dt, tab.size() * sizeof(void*)), "rows down slots");
                    ck(cudaHostAlloc((void**) &ht, tab.size() * sizeof(void*), cudaHostAllocDefault),
                       "rows down slots");
                    rd_scratch->d_table = dt;
                    rd_scratch->h_table = ht;
                    rd_scratch->tables = tab.size();
                }
                std::memcpy(rd_scratch->h_table, tab.data(), tab.size() * sizeof(void*));
                ck(cudaMemcpyAsync(rd_scratch->d_table, rd_scratch->h_table, tab.size() * sizeof(void*),
                                   cudaMemcpyHostToDevice, cs(st_)), "rows down slots");
            }
        }
        // HYPER_QWEN4_MOE_FUSED=1: a cached class run's fused pair (kernels/misc/kernels.cu) - one launch for every
        // entry's gate+up+SwiGLU+Q8_1 and one for every entry's down, in place of the run's gate+up, the class's
        // activation and image, and its down.  The rows of a class are contiguous (cb), so a group is one expert of
        // the run over its rows of the class.  An entry's token image is its token row of xq_ (the pair's own Q8_1
        // layout) and its down row is its place (d_place), the index the unfused down writes at and moe_sum() reads:
        // the pair writes unweighted rows there, so the combine below is unchanged.  A class the pair refused, and
        // every class of a staged round (a staging buffer's down matrices lie d_bytes apart while its gate/up lie
        // step apart, which MoeFusedArgs' one down_off cannot name), keeps the unfused launches and is counted once.
        std::vector<char> run_fused(runs_.size(), 0);
        if (mf_ok && rc > 0) {
            // the pair reads Q8_1 as 36 bytes a 32-value block (its own layout), not the MMQ image mq_ holds: the
            // tokens' native image, one launch a layer, and no entry reads a row another wrote
            // Flat, not n columns: a prompt run is hundreds of rows and native_quantize_q8_1 refuses more than
            // 32 columns, while the bytes are identical (columns are contiguous, every block stays in one column).
            kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
            if (MoeFusedPrompt* mf = moe_fused_prompt(n_expert_ + 1)) {
                for (size_t ri = 0; ri < runs_.size(); ++ri) {
                    const Run& r = runs_[ri];
                    const int base = cb[(size_t) r.c * cb_row + r.j];
                    // The previous run's async copies may still be reading h_ptr/h_start: wait them out
                    // before this refill overwrites the bytes under the DMA engine.
                    if (mf->copied) ck(cudaEventSynchronize(mf->copied), "moe fused group table");
                    int at = 0, g = 0;
                    for (int i = 0; i < r.m; ++i) {
                        const int rows_i = count_[(size_t) chan_[(size_t) (r.j + i)]];
                        if (rows_i <= 0 || tile_class(rows_i) != r.c) continue;
                        mf->h_ptr[g] = slot_of(r.j + i);
                        mf->h_start[g] = at;
                        at += rows_i;
                        ++g;
                    }
                    mf->h_start[g] = at;
                    if (g <= 0 || at <= 0) continue;
                    ck(cudaMemcpyAsync(mf->d_ptr, mf->h_ptr, (size_t) g * sizeof(void*), cudaMemcpyHostToDevice,
                                       cs(st_)),
                       "moe fused group table");
                    ck(cudaMemcpyAsync(mf->d_start, mf->h_start, (size_t) (g + 1) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, cs(st_)),
                       "moe fused group table");
                    if (mf->copied) ck(cudaEventRecord(mf->copied, cs(st_)), "moe fused group table");
                    MoeFusedArgs fa;
                    fa.gu_type = gt;
                    fa.d_type = dt;   // the layer's own down type: UD-Q4_K_M's IQ4_XS gate/up meets Q5_K here
                    fa.table = (const void* const*) mf->d_ptr;
                    fa.grp_expert = mf->d_ex;
                    fa.grp_start = mf->d_start;
                    fa.ent_tok = d_tok + base;     // the entry's token row in the tokens' Q8_1 image
                    fa.ent_slot = d_place + base;  // the entry's place: its down row in dx_, as the unfused down
                    fa.xq = xq_;
                    fa.hq = mf_hq_;
                    fa.out = dx_;
                    fa.n_groups = g;
                    fa.n_embd = n_embd_;
                    fa.n_ff = n_ff_exp_;
                    fa.up_off = L.gu_bytes;
                    // The pair's strides are a ROW of each matrix, and engine.hpp's are a whole matrix: gu_bytes
                    // is n_ff rows of a gate, d_bytes is n_embd rows of a down.  Passing the matrix size here made
                    // moe_fused_q8_0() refuse every class on this file (410 fallbacks a request, 2026-12-10), so
                    // the pair never ran at all: the arithmetic is gu_bytes / n_ff and d_bytes / n_embd.
                    fa.gu_row = L.gu_bytes / (size_t) n_ff_exp_;
                    fa.down_off = L.gu2();
                    fa.d_row = L.d_bytes / (size_t) n_embd_;
                    fa.limit = limit;
                    run_fused[ri] = moe_fused_q8_0(fa, st_) ? 1 : 0;
                }
                // a guarded layer's rows are rescaled together after the down: a fused row cannot be among them, so the
                // layer is fused whole or not at all.  A cleared run's rows are the unfused launches' to overwrite.
                if (guard) {
                    bool all = true;
                    for (size_t ri = 0; ri < runs_.size() && all; ++ri) all = run_fused[ri] != 0;
                    if (!all) std::fill(run_fused.begin(), run_fused.end(), 0);
                }
            }
            for (size_t ri = 0; ri < runs_.size(); ++ri)
                if (run_fused[ri] == 0) ++g_moe_fused_fallback;
            if (n_round > 0) ++g_moe_fused_fallback;   // a staged round's classes keep the unfused sequence
        }
        // HYPER_QWEN4_MOE_FUSED_IQ=1: the IQ pair in place of a cached class run's gate+up, activation, Q8_1 image
        // and down.  A run it takes is marked in run_fused, so the unfused statements below skip it; a refusal leaves
        // run_fused as it stood and every unfused statement runs byte for byte.
        std::vector<char> run_iq;
        if (iq_ok && !mf_ok && rc > 0) {
            kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);   // the pair's own 36-byte Q8_1 image
            iq_xq = true;
            if (MoeFusedIqTable* t = moe_fused_iq_table(0, n_expert_ + 1)) {
                run_iq.assign(runs_.size(), 0);
                for (size_t ri = 0; ri < runs_.size(); ++ri) {
                    const Run& r = runs_[ri];
                    const int base = cb[(size_t) r.c * cb_row + r.j];
                    // The previous run's async copies may still be reading h_ptr/h_start: wait them out
                    // before this refill overwrites the bytes under the DMA engine.
                    if (t->copied) ck(cudaEventSynchronize(t->copied), "moe fused iq group table");
                    int at = 0, g = 0;
                    for (int i = 0; i < r.m; ++i) {
                        const int rows_i = count_[(size_t) chan_[(size_t) (r.j + i)]];
                        if (rows_i <= 0 || tile_class(rows_i) != r.c) continue;
                        t->h_ptr[g] = slot_of(r.j + i);
                        t->h_start[g] = at;
                        at += rows_i;
                        ++g;
                    }
                    t->h_start[g] = at;
                    if (g <= 0 || at <= 0) continue;
                    ck(cudaMemcpyAsync(t->d_ptr, t->h_ptr, (size_t) g * sizeof(void*), cudaMemcpyHostToDevice,
                                       cs(st_)),
                       "moe fused iq group table");
                    ck(cudaMemcpyAsync(t->d_start, t->h_start, (size_t) (g + 1) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, cs(st_)),
                       "moe fused iq group table");
                    if (t->copied) ck(cudaEventRecord(t->copied, cs(st_)), "moe fused iq group table");
                    qwen4::MoeFusedIqArgs fa;
                    fa.gu_type = (uint32_t) L.gu_type;
                    fa.down_type = (uint32_t) L.d_type;
                    fa.table = (const void* const*) t->d_ptr;
                    fa.grp_expert = t->d_ex;
                    fa.grp_start = t->d_start;
                    fa.ent_tok = d_tok + base;
                    fa.ent_slot = d_place + base;
                    fa.xq = xq_;
                    fa.hq = mf_hq_;
                    fa.out = dx_;
                    fa.n_groups = g;
                    fa.n_embd = n_embd_;
                    fa.n_ff = n_ff_exp_;
                    fa.up_off = L.gu_bytes;
                    fa.gu_row = L.gu_bytes / (size_t) n_ff_exp_;
                    fa.down_off = L.gu2();
                    fa.d_row = L.d_bytes / (size_t) n_embd_;
                    fa.limit = limit;
                    qwen4::moe_fused_iq_launch(fa, st_);
                    if (qwen4::moe_fused_iq_last_launches() == 2) run_iq[ri] = 1;
                }
            }
        }
        for (size_t ri = 0; ri < run_iq.size(); ++ri)
            if (run_iq[ri]) run_fused[ri] = 1;
        int unfused_runs = 0;
        for (size_t ri = 0; ri < runs_.size(); ++ri) {
            if (run_fused[ri]) continue;
            ++unfused_runs;
            const Run& r = runs_[ri];
            mmq_->mul(slot_of(r.j), gt, gu_rows, n_embd_, L.slot_bytes, r.m, mq_, d_cb + (size_t) r.c * cb_row + r.j,
                      iota_, rg, r.most, gu_, ff2, st_);
            up_mul(slot_of(r.j), L.slot_bytes, r.m, d_cb + (size_t) r.c * cb_row + r.j, r.most);
        }
        if (unfused_runs > 0 && rc > 0) {
            experts_act(gu_, hx_, n_ff_exp_, rc, limit, &es);
            if (guard) guard_half_sums(hx_, ff, n_ff_exp_, rc, hf_, st_);
            Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, rc, st_);
            if (rd_on) kernels::native_quantize_q8_1(hx_, q8_, (int) (ff * (int64_t) rc), 1, st_);
        }
        for (size_t ri = 0; ri < runs_.size(); ++ri) {
            if (run_fused[ri]) continue;
            const Run& r = runs_[ri];
            bool rd_done = false;
            if (rd_on && ri < rd_cached.size() && rd_cached[ri].off >= 0) {
                const RdLoc& loc = rd_cached[ri];
                ck(cudaMemcpyAsync(rd_scratch->d_plan + loc.off + 4 + (loc.experts + 1) + loc.entries,
                                   d_place + loc.dst, (std::size_t) loc.entries * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, cs(st_)), "rows down dst");
                const kernels::MmvqRowsDown rd{
                    rd_scratch->d_plan + loc.off, (const void* const*) (rd_scratch->d_table + loc.table),
                    loc.experts, loc.entries, loc.entries, loc.max_rows, loc.w_offset, q8_,
                    kernels::native_q8_1_bytes(n_ff_exp_, 1), dx_, (std::size_t) n_embd_};
                rd_done = kernels::native_mmvq_rows_down(dt, rd, n_ff_exp_, n_embd_, st_);
            }
            if (!rd_done) {
                rows_path_note("cached", r.m, rc, r.most);
                mmq_->mul(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_, d_cb + (size_t) r.c * cb_row + r.j,
                          d_place, rc, r.most, dx_, n_embd_, st_);
            }
        }
        if (guard && rc > 0) scale_rows(dx_, n_embd_, n_embd_, rc, d_place, hf_, false, st_);

        // The round the buffer holds goes first and is not copied.  If it holds none of this call's, the experts
        // that go ahead are copied last, so the next call finds them.  The order does not change a round's launches.
        // A lookahead slice's list is its own (held); the single buffer's is staged_.
        const std::vector<int32_t>& keep_set = set_ok ? held : staged_;
        int kept = -1;
        for (int r = 0; r < n_round && mine && kept < 0; ++r) {
            const auto first = group_.begin() + round_[(size_t) r], last = group_.begin() + round_[(size_t) r + 1];
            if ((size_t) (last - first) == keep_set.size() && std::equal(first, last, keep_set.begin())) kept = r;
        }
        const int from = mine && kept < 0 ? 1 : 0;
        holds = early ? 0 : kept;
        // The set staged ahead was copied on up_, not st_: order it before the launch that reads it.  A lookahead
        // copy is ordered by its slice's own event; the single buffer's by ev_ahead_.  A set the call before left
        // is already ordered, and a completed event costs nothing.
        if (mine && set_ok && stage_set_ >= 0 && stage_set_ < (int) ev_slot_.size())
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_slot_[(size_t) stage_set_], 0), "expert staging");
        else if (mine)
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ahead_, 0), "expert staging");
        // the cached experts above are launched; the staged rounds need this thread's buffer and copies now
        stage_join();
        for (int turn = 0; turn < n_round; ++turn) {
            const int r = kept < 0 ? (turn + from) % n_round : turn == 0 ? kept : turn - (turn <= kept ? 1 : 0);
            const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
            const size_t down_at = pad((size_t) m * step);
            const int r0 = round_row_[(size_t) r], rows = round_row_[(size_t) r + 1] - r0;
            if (r == kept) {
                // the buffer has it
            } else if (r == 0 && early) {
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ahead_, 0), "expert staging");
            } else if (rows > 0) {
                stage(L, group_.data() + g0, m, st_, n_cpu > 0);
                holds = r;
            }
            if (rows == 0) continue;   // nothing routed to the experts that go ahead
            // HYPER_QWEN4_MOE_FUSED_IQ=1 on a staged round: the staging buffer puts gate/up step apart and down
            // d_bytes apart, so no single down_off names every group.  One pair launch an expert instead, each with
            // the expert's own blob (gate at +0, up at +gu_bytes) and its down offset from the round's down_at.
            // The host `first_` plan is what names each expert's rows; the card-built plan (gg_take) keeps the
            // unfused statements below.  A refused allocation or launch falls through to them too.
            if (iq_ok && !mf_ok && !gg_take) {
                if (!iq_xq) {   // no cached rows wrote the token image yet
                    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
                    iq_xq = true;
                }
                if (MoeFusedIqTable* t = moe_fused_iq_table(1, n_expert_ + 1)) {
                    // The previous round's async copies may still be reading h_ptr/h_start: wait them out
                    // before this refill overwrites the bytes under the DMA engine.
                    if (t->copied) ck(cudaEventSynchronize(t->copied), "moe fused iq group table");
                    int used = 0;
                    for (int g = g0; g < g0 + m; ++g) {
                        const int rows_g = rows_of(g);
                        const int jj = g - g0;
                        const int local = rows_g > 0 ? first_[(size_t) group_[(size_t) g]] - r0 : 0;
                        t->h_ptr[g] = stage_base() + (size_t) jj * step;
                        t->h_start[(size_t) 2 * g] = local;
                        t->h_start[(size_t) 2 * g + 1] = local + rows_g;
                        if (rows_g > 0) ++used;
                    }
                    if (used > 0) {
                        ck(cudaMemcpyAsync(t->d_ptr + g0, t->h_ptr + g0, (size_t) m * sizeof(void*),
                                           cudaMemcpyHostToDevice, cs(st_)),
                           "moe fused iq group table");
                        ck(cudaMemcpyAsync(t->d_start + 2 * g0, t->h_start + 2 * g0, (size_t) 2 * m * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, cs(st_)),
                           "moe fused iq group table");
                        if (t->copied) ck(cudaEventRecord(t->copied, cs(st_)), "moe fused iq group table");
                        bool done = true;
                        for (int g = g0; g < g0 + m; ++g) {
                            if (rows_of(g) <= 0) continue;
                            const int jj = g - g0;
                            qwen4::MoeFusedIqArgs fa;
                            fa.gu_type = (uint32_t) L.gu_type;
                            fa.down_type = (uint32_t) L.d_type;
                            fa.table = (const void* const*) t->d_ptr;
                            fa.grp_expert = t->d_ex + g;
                            fa.grp_start = t->d_start + 2 * g;
                            fa.ent_tok = d_tok + r0;
                            fa.ent_slot = d_place + r0;
                            fa.xq = xq_;
                            fa.hq = mf_hq_;
                            fa.out = dx_;
                            fa.n_groups = 1;
                            fa.n_embd = n_embd_;
                            fa.n_ff = n_ff_exp_;
                            fa.up_off = L.gu_bytes;
                            fa.gu_row = L.gu_bytes / (size_t) n_ff_exp_;
                            fa.down_off = down_at + (size_t) jj * L.d_bytes - (size_t) jj * step;
                            fa.d_row = L.d_bytes / (size_t) n_embd_;
                            fa.limit = limit;
                            qwen4::moe_fused_iq_launch(fa, st_);
                            if (qwen4::moe_fused_iq_last_launches() != 2) done = false;
                        }
                        if (done) continue;   // the pair wrote this round's down rows; the unfused launches are fallback
                    }
                }
            }
            int most = 0;
            for (int g = g0; g < g0 + m; ++g) most = std::max(most, rows_of(g));
            // with size classes, a launch for each class that has rows in the round, as wide a tile as its experts need
            const auto each_class = [&](auto&& launch) {
                if (n_tile == 1) return launch(0, most);
                for (int k = 0; k < n_tile; ++k) {
                    int top = 0;
                    for (int g = g0; g < g0 + m; ++g)
                        if (tile_of(rows_of(g)) == k) top = std::max(top, rows_of(g));
                    if (top > 0) launch(k, top);
                }
            };
            each_class([&](int k, int top) {
                const int32_t* b = n_tile == 1 ? d_bounds + g0 : d_tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                mmq_->mul(stage_base(), gt, gu_rows, n_embd_, step, m, mq_, b, iota_, rg, top, gu_, ff2, st_);
                up_mul(stage_base(), step, m, b, top);
            });
            ExpertScales er = es;
            if (er.ids) er.ids += r0;
            experts_act(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, limit, &er);
            if (guard) guard_half_sums(hx_ + (size_t) r0 * ff, ff, n_ff_exp_, rows, hf_ + r0, st_);
            Mmq::quantize(hx_ + (size_t) r0 * ff, nullptr, mq2_, dt, ff, ff, rows, st_);
            if (rd_on) kernels::native_quantize_q8_1(hx_ + (std::size_t) r0 * ff, q8_, (int) (ff * (int64_t) rows), 1, st_);
            each_class([&](int k, int top) {
                bool rd_done = false;
                if (rd_on) {
                    const RdLoc& loc = rd_staged[(std::size_t) r * n_tile + k];
                    if (loc.off >= 0) {
                        ck(cudaMemcpyAsync(rd_scratch->d_plan + loc.off + 4 + (loc.experts + 1) + loc.entries,
                                           d_place + loc.dst, (std::size_t) loc.entries * sizeof(int32_t),
                                           cudaMemcpyDeviceToDevice, cs(st_)), "rows down dst");
                        const kernels::MmvqRowsDown rd{
                            rd_scratch->d_plan + loc.off, (const void* const*) (rd_scratch->d_table + loc.table),
                            loc.experts, loc.entries, loc.entries, loc.max_rows, loc.w_offset, q8_,
                            kernels::native_q8_1_bytes(n_ff_exp_, 1), dx_, (std::size_t) n_embd_};
                        rd_done = kernels::native_mmvq_rows_down(dt, rd, n_ff_exp_, n_embd_, st_);
                    }
                }
                if (rd_done) return;
                const int32_t* b = (n_tile == 1 ? d_rel + (g0 - n_cached + r)
                                                : d_tb + (size_t) (n_tile + k) * tile_row + (size_t) (g0 - n_cached + r));
                rows_path_note("staged", m, rows, top);
                mmq_->mul(stage_base() + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, b, d_place + r0, rows, top, dx_, n_embd_,
                          st_);
            });
            if (guard) scale_rows(dx_, n_embd_, n_embd_, rows, d_place + r0, hf_ + r0, false, st_);
        }
        ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
        // the slice's last staged round is read: the read may copy the next layer into it
        if (set_ok && stage_set_ >= 0 && stage_set_ < (int) ev_slot_free_.size())
            ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[(size_t) stage_set_], cs(st_)), "expert staging");
    };
    if (n_cpu == 0) {
        card();
    } else {   // the card's part on a thread of its own, and the CPU's on the workers
        if (!stagers_)   // one thread copied slower than the bus
            stagers_ =
                std::make_unique<Workers>(stage_ab_ ? stage_fill_threads(workers_ ? workers_->threads() : 8) : 4);
        Clock::time_point done;
        Behind behind;
        const Clock::time_point start = Clock::now();
        behind.go([&] {
            cudaSetDevice(device_);   // a thread starts on card 0
            card();
            ck(cudaStreamSynchronize(cs(st_)), "expert staging");
            done = Clock::now();
        });
        cpu_experts(*workers_, host_.data(), (int) host_.size(), n, gt, ut, dt, n_embd_, n_ff_exp_, h_x_, limit, gelu_,
                    h_cpu_, nullptr, nullptr, nullptr, expert_situ_b_, expert_situ_lb_);
        const double cpu = ms_since(start);
        behind.wait();
        const double gpu = std::chrono::duration<double, std::milli>(done - start).count();
        stats_.cpu_ms += cpu;
        stats_.cpu_experts += (int64_t) host_.size();
        // the share that would have had both done at once, if each one's time grows with its share.  A bucket
        // whose call measured neither wall keeps its share: no update is guessed.
        if (kCpuSharePartition && opt_.cpu_share < 0 && n_cpu < n_spare && !freeze_experts_)
            share_[size] = cpu_share::update(share_[size], n_cpu, n_spare, cpu, gpu, cpu_share::cap());
    }
    // The partner observe deferred from the grouping (above): the launches are queued, the ids it reads
    // are joined (the fence, or the S4 fetch wait, drained the copy before ids_ was filled), and this
    // still lands before the next call reuses ids_/h_ids_.
    if (!all_cached()) {
        const int hn = std::min(n_used_, ExpertHint::kMaxN);
        for (int t = 0; t < n; ++t) {
            uint16_t he[ExpertHint::kMaxN];
            for (int k = 0; k < hn; ++k) he[k] = (uint16_t) ids_[(size_t) t * n_used_ + (size_t) k];
            hint_.observe(il, he, hn);
        }
    }
    moe_sum(dx_, d_w, fo_, n_embd_, n_used_, n, st_);
    if (n_cpu > 0) moe_add(n);
    if (ahead && holds >= 0) {
        const std::vector<int32_t> keep(group_.begin() + round_[(size_t) holds],
                                        group_.begin() + round_[(size_t) holds + 1]);
        if (set_ok) {
            stage_set_ahead_[(size_t) stage_set_] = keep;
            stage_set_il_[(size_t) stage_set_] = il;
        }
        staged_ = keep;
        staged_il_ = il;
    }
}

}  // namespace hyper
