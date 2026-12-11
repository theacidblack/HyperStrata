// src/hyper/arch/qwen4/runtime/engine/experts/cache.cpp - the expert cache size, the swap slots and the rating of the Qwen4 engine, split out of experts.cpp.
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
#include "runtime/engine/experts/vram_hysteresis.hpp"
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

// HYPER_QWEN4_CACHE_FLOOR: the long-context floor is on by default (the owner wants the fast path
// to be the default); =0 restores the pre-floor shrink decision byte for byte.  Read once.
bool cache_floor_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_CACHE_FLOOR");
        return !(v && v[0] == '0');
    }();
    return on;
}

// Engine::expert_rating() (EXPERT-RATING.md): R = hot + kRatingUsed * used + kRatingPartner * partner.  hot leads
// (weight 1, implicit), used corrects (0.40), and a partner of a hot expert adds up to 0.25.  An outside expert wins a
// slot when its R beats the resident's by kRatingMargin; a resident in the top kRatingGuardTop of used for its layer
// must be beaten by kRatingGuard more, so one burst does not evict a workhorse.
constexpr double kRatingUsed = 0.40;

constexpr double kRatingPartner = 0.25;

constexpr double kRatingGuardTop = 0.10;   // the resident's used share must be under this to be unprotected

// Experts [e0, e1) of L in the mapped file, to f(start, bytes): their gates and ups (one span where the file keeps
// an expert's two in one tensor), and their downs.
template <class F> void expert_bytes(const Layer& L, int e0, int e1, F&& f) {
    const size_t n = (size_t) (e1 - e0);
    f(L.exp_gate + (size_t) e0 * L.gu_stride, n * L.gu_stride);
    if (L.gu_stride == L.gu_bytes) f(L.exp_up + (size_t) e0 * L.u_stride, n * L.u_stride);
    f(L.exp_down + (size_t) e0 * L.d_bytes, n * L.d_bytes);
}

// expert_bytes() of each run of L's experts that take() takes, a run of neighbours in one call
template <class P, class F> void expert_runs(const Layer& L, int n_expert, P&& take, F&& f) {
    for (int e = 0; e < n_expert;) {
        if (!take(e)) {
            ++e;
            continue;
        }
        int g = e + 1;
        while (g < n_expert && take(g)) ++g;
        expert_bytes(L, e, g, f);
        e = g;
    }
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

#ifdef __linux__
// A cgroup's memory limit is not in /proc/meminfo: a container, or a systemd scope, with one shows the host's RAM.
// The room under the tightest limit on the way to the root: each limit less what its group holds that the kernel
// cannot drop (its file pages it can).  SIZE_MAX when no group has a limit.
size_t cgroup_room() {
    std::string path;
    if (FILE* f = std::fopen("/proc/self/cgroup", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), f))
            if (std::strncmp(line, "0::", 3) == 0) {
                path = line + 3;
                break;
            }
        std::fclose(f);
    }
    while (!path.empty() && path.back() == '\n') path.pop_back();
    if (path.empty() || path[0] != '/') return SIZE_MAX;   // cgroup v1 only
    size_t room = SIZE_MAX;
    for (;;) {
        const std::string dir = "/sys/fs/cgroup" + (path == "/" ? std::string() : path);
        unsigned long long max = 0, cur = 0, file = 0;
        bool limited = false;   // "max" when there is no limit
        if (FILE* f = std::fopen((dir + "/memory.max").c_str(), "r")) {
            limited = std::fscanf(f, "%llu", &max) == 1;
            std::fclose(f);
        }
        if (limited) {
            if (FILE* f = std::fopen((dir + "/memory.current").c_str(), "r")) {
                if (std::fscanf(f, "%llu", &cur) != 1) cur = 0;
                std::fclose(f);
            }
            if (FILE* f = std::fopen((dir + "/memory.stat").c_str(), "r")) {
                char key[64];
                unsigned long long v = 0;
                while (std::fscanf(f, "%63s %llu", key, &v) == 2)
                    if (std::strcmp(key, "file") == 0) {
                        file = v;
                        break;
                    }
                std::fclose(f);
            }
            const unsigned long long held = cur > file ? cur - file : 0;
            room = std::min(room, max > held ? (size_t) (max - held) : 0);
        }
        if (path == "/") break;
        const size_t cut = path.find_last_of('/');
        path = cut == 0 ? "/" : path.substr(0, cut);
    }
    return room;
}
#endif

// The RAM the machine has free for the model's file, or 0 when it cannot tell: under a cgroup's limit, what that
// leaves if it is less.
size_t ram_available() {
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    size_t kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while (std::fgets(line, sizeof(line), f))
            if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
        std::fclose(f);
    }
#ifdef __linux__
    return std::min(kb << 10, cgroup_room());
#else
    return kb << 10;
#endif
#endif
}
}  // namespace

// The expert cache gives up `bytes` or a little more from its end, and loads nothing again: the experts whose
// slots lie there and that were used more than cached ones before the cut take those ones' slots, as follow()
// ranks them, and the others leave the cache.
void Engine::shrink_cache(size_t bytes) {
    // HYPER_FREEZE_EXPERTS: a frozen answer reads a cache that never changes.  shrink_cache() would move
    // experts between slots mid-answer (cover() calls it when the attention caches grow, and mind_vram() when
    // another program takes VRAM), which is exactly the change the freeze is there to keep out.  A frozen
    // answer's cache is the one its first token saw; the request after it may size it again.
    if (freeze_experts_) return;
    // The long-context floor (vram_hysteresis.hpp): a shrink from a squeeze, a KV growth or a staging
    // loan may not take the cache below 1536 slots.  HYPER_QWEN4_CACHE_FLOOR=0 restores the old
    // decision byte for byte; it is read once.  The record is the owner's 2026-12-09 run: 1950..1965
    // slots decoded at 36..43 t/s, 1005 slots at 2.4 t/s.
    //
    // HYPER_QWEN4_PREFILL_ROOM: the floor is a decode-time guarantee, but the phase swap and the read's
    // staging lend borrow the same room for a few seconds and give it back at end_read().  Refusing
    // them starves the read instead of protecting decode: 44 MiB free under a 192 MiB reserve refused
    // the wide staging buffer and every prompt slice (measured 961 -> 650 t/s).  During the read the
    // floor stands aside; prompt.cpp re-applies it before the first answer token.
    const bool floor_on = qwen4::floor_applies(cache_floor_on(), qwen4::prefill_room_on(),
                                               read_active_ || phase_shrunk_);
    const size_t asked = bytes;
    bytes = qwen4::cache_shrink_bytes(bytes, arena_.mapped, cached_, floor_on);
    if (floor_on && bytes < asked) {
        std::fprintf(stderr, "hyper: expert cache floor: %d slots, free %lld MiB, reserve %d MiB\n", cached_,
                     (long long) vram_free_mib(), reserve_mib_);
    }
    if (floor_on && bytes == 0) return;
    size_t cut = arena_.mapped;
    for (size_t i = arena_.pieces.size(); i > 0 && arena_.mapped - cut < bytes; --i) cut -= arena_.pieces[i - 1].second;
    // HYPER_EXPERT_LAYER_COMPLETE: a whole layer is the unit that runs on the card, so no shrink may take a piece
    // that holds one of its slots.  The cut stops at the end of the piece that holds the earliest such slot: the
    // bytes asked for come out of the head above it, never out of a complete layer.
    if (layer_complete_ && exp_) {
        size_t keep_from = SIZE_MAX;
        for (int il = 0; il < (int) layers_.size(); ++il) {
            if ((size_t) il >= layer_whole_.size() || !layer_whole_[(size_t) il]) continue;
            for (int e = 0; e < n_expert_; ++e) {
                const uint8_t* s = layers_[(size_t) il].slot[(size_t) e];
                if (s) keep_from = std::min(keep_from, (size_t) (s - exp_));
            }
        }
        if (keep_from != SIZE_MAX && keep_from < cut) {
            size_t acc = 0, ceil = 0;
            for (const auto& p : arena_.pieces) {
                acc += p.second;
                ceil = acc;
                if (acc > keep_from) break;
            }
            cut = std::min(std::max(cut, ceil + 1), arena_.mapped);
        }
    }
    settle_swaps();
    fill_now();
    ck(cudaStreamSynchronize(cs(st_)), "the expert cache");
    const size_t ne = (size_t) n_expert_, end = cut > kTail ? cut - kTail : 0;   // kTail stays past the last slot
    struct Held {
        float recent;
        int64_t prior;
        int il, e;
    };
    const auto held = [&](int il, int e) {
        const size_t i = (size_t) il * ne + (size_t) e;
        return Held{recent_.empty() ? 0.f : recent_[i], (prior_.empty() ? 0 : prior_[i]) + (use_.empty() ? 0 : use_[i]), il, e};
    };
    const auto more = [](const Held& a, const Held& b) {
        return a.recent != b.recent ? a.recent > b.recent : a.prior > b.prior;
    };
    std::vector<Held> past;
    std::vector<std::vector<Held>> low((size_t) n_trade_);   // the cached ones before the cut, by slot size
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        if (layer_complete_ && (size_t) il < layer_whole_.size() && layer_whole_[(size_t) il]) continue;   // a whole layer stays
        for (int e = 0; e < n_expert_; ++e) {
            const uint8_t* s = L.slot[(size_t) e];
            if (!s) continue;
            if ((size_t) (s - exp_) + L.slot_bytes > end) past.push_back(held(il, e));
            else low[(size_t) L.trade].push_back(held(il, e));
        }
    }
    std::sort(past.begin(), past.end(), more);
    for (std::vector<Held>& l : low) std::sort(l.begin(), l.end(), [&](const Held& a, const Held& b) { return more(b, a); });
    std::vector<size_t> next((size_t) n_trade_, 0);
    for (const Held& x : past) {
        const Layer& L = layers_[(size_t) x.il];
        uint8_t*& from = layers_[(size_t) x.il].slot[(size_t) x.e];
        const std::vector<Held>& l = low[(size_t) L.trade];
        size_t& k = next[(size_t) L.trade];
        if (k < l.size() && more(x, l[k])) {
            uint8_t*& to = layers_[(size_t) l[k].il].slot[(size_t) l[k].e];
            ck(cudaMemcpyAsync(to, from, L.slot_bytes, cudaMemcpyDeviceToDevice, cs(st_)), "the expert cache");
            if (policy_) policy_->note_evicted((size_t) l[k].il * ne + (size_t) l[k].e);
            from = to;
            to = nullptr;
            ++k;
        } else {
            if (policy_) policy_->note_evicted((size_t) x.il * ne + (size_t) x.e);
            from = nullptr;
        }
        --cached_;
    }
    ck(cudaStreamSynchronize(cs(st_)), "the expert cache");
    vmm_unmap(arena_, cut);
    // Every non-null slot must lie wholly inside the mapped arena: a slot the cut left in VRAM the driver has
    // unmapped is not a pointer any consumer may read.  The prompt grouped path hands L.slot to mmq_->mul, the card
    // lane copies the rows to d_slots_, and a captured graph reads that table with no per-element test, so a stale
    // entry faults as 0xC0000005 inside a kernel with no name attached (2026-12-11).  The rules above are meant to
    // null every such slot; a layer the scan skips (HYPER_EXPERT_LAYER_COMPLETE's whole layer, a trade it does not
    // name) keeps its entry.  The extent test below is the one that holds whatever the scan did: anything past the
    // cut is dropped here and named, and the reader's own range test (rows.cpp) refuses one it still meets.
    {
        int strays = 0, first_il = -1, first_e = -1;
        const uintptr_t slot_lo = (uintptr_t) exp_;
        const uintptr_t slot_hi = slot_lo + arena_.mapped;
        for (int il = 0; exp_ != nullptr && il < (int) layers_.size(); ++il) {
            Layer& L = layers_[(size_t) il];
            for (size_t e = 0; e < L.slot.size(); ++e) {
                uint8_t*& s = L.slot[e];
                if (!s) continue;
                const uintptr_t at = (uintptr_t) s;
                if (at < slot_lo || at > slot_hi || L.slot_bytes > (size_t) (slot_hi - at)) {
                    s = nullptr;
                    if (strays++ == 0) {
                        first_il = il;
                        first_e = (int) e;
                    }
                }
            }
        }
        if (strays > 0)
            std::fprintf(stderr,
                         "hyper: expert cache: %d slot(s) lie past the cut, dropped (first layer %d expert %d)\n",
                         strays, first_il, first_e);
        cached_ = std::max(0, cached_ - strays);   // the scan skipped them, so it never took them off its count
        static const bool trace = [] {
            const char* v = std::getenv("HYPER_QWEN4_SLOT_TRACE");
            return v != nullptr && v[0] == '1';
        }();
        if (trace)
            std::fprintf(stderr,
                         "hyper: expert cache: shrink %zu MiB, mapped %zu MiB, %d slots kept, %d stray\n",
                         bytes >> 20, arena_.mapped >> 20, cached_, strays);
    }
    if (cut > kTail) zero_vram(exp_ + end, kTail);
    exp_at_ = std::min(exp_at_, end);
    staged_il_ = -1;
    if (layer_complete_)   // a given-up slot may have been a layer's last: the whole set is reread, not assumed
        for (int il = 0; il < (int) layer_whole_.size(); ++il) layer_whole_[(size_t) il] = layer_is_whole(il) ? 1 : 0;
    // The card's slot table (d_slots_, filled from h_slots_) still holds the pointers this cut just moved or
    // nulled.  Drop the host mirror so the next card call re-uploads a row rather than trusting a stale one: the
    // mixed lane's `same` test is per element, but a captured graph reads the table without that test.
    if (!h_slots_.empty()) h_slots_.clear();
    relock();   // the cut moved experts out of their slots: unlock the arrivals, lock the new outside ones
}

int64_t Engine::vram_free_mib() const {
    OnCard here(device_, split_);
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const int64_t mib = (int64_t) (free_b >> 20);
    return next_ ? std::min(mib, next_->vram_free_mib()) : mib;
}

// Experts go to VRAM by use per byte when there are counts, the profile's and this run's, and otherwise the same
// number from every layer.
//
// The cache takes what is free but for a reserve.  What the engine allocates after it comes out of the reserve:
// the recorded launches and a library's work space took 180 MiB of an 8 GB card in the first request.  Unless the
// caller names it, the reserve is a sixty-fourth of the card, between 128 and 768 MiB (mind_vram() keeps what is
// free near half of it later), or a sixteenth when the machine's RAM is within 5 GiB of the model's files
// (default_reserve_mib()).  Under Windows a card that is asked for more than it has does not refuse: memory
// moves to the system's, and an answer came at 13 tokens/s where it comes at 30.
//
// The line was 4 GiB while the two staging chunks held 1 GiB of pinned memory by now; they hold 128 MiB, and
// the line moved with them, so that the same PC in the same state keeps the reserve it had.
int Engine::cold_weight(int il) const {
    // One call, one visit a layer unless the architecture loops a core: a looped core's 12 layers are run three
    // times, so its core experts are worth three single-layer experts at a cold start.  The answer is the same
    // for the whole run, so it is computed once when the layer table is complete (load) and read here: the
    // rating asks it once per expert, and walking the visit chain there put an O(visits) loop inside the
    // per-token path.
    return (size_t) il < cold_w_.size() ? (int) cold_w_[(size_t) il] : 1;
}

// The visit count of every physical layer, once, when the table is complete: the same walk cold_weight() did
// per call, moved out of the hot path.
void Engine::fill_cold_weight() {
    cold_w_.assign(layers_.size(), 0);
    const int v = visits();
    if (v != hi_ - lo_) {
        for (int l = lo_, i = 0; i < v; ++i, l = next_layer(l))
            if ((size_t) l < cold_w_.size())
                cold_w_[(size_t) l] = (uint8_t) std::min(255, (int) cold_w_[(size_t) l] + 1);
    }
    for (uint8_t& w : cold_w_)
        if (w == 0) w = 1;
}

// The profile term, unnormalized: prior + this run's use.  An expert with no count gets its layer's visit count as a
// uniform base: a looped core's layers are routed three times a token, so their cold-start share is three times a
// single-run layer's.  A counted expert already carries that threefold weight in its own count (the counters are
// bumped once per visit), so the base is the only place the visits are added.
double Engine::used_raw(int il, size_t i) const {
    const double raw = (i < prior_.size() ? (double) prior_[i] : 0.0) + (i < use_.size() ? (double) use_[i] : 0.0);
    return raw > 0.0 ? raw : (double) cold_weight(il);
}

// hot is a share of every layer's decayed use together.  The counts are bumped once per visit, so a core layer that
// is routed three times a token already holds three times the traffic of a single-run layer; no second weight.
double Engine::hot_share(int il, size_t i) const {
    (void) il;
    if (policy_) {   // the policy's own decay; the same counts, the same clock, a per-expert half-life
        const float t = policy_->total();
        return t > 0.f ? std::clamp((double) policy_->frequency(i) / (double) t, 0.0, 1.0) : 0.0;
    }
    if (hot_all_ <= 0.0 || recent_.empty() || i >= recent_.size()) return 0.0;
    return std::clamp((double) recent_[i] / hot_all_, 0.0, 1.0);
}

// used is the same shape: its share of every layer's lifetime counts together.
double Engine::used_share(int il, size_t i) const {
    if (used_all_ <= 0.0) return 0.0;
    return std::clamp(used_raw(il, i) / used_all_, 0.0, 1.0);
}

// R = hot + 0.40 * used + 0.25 * partner.  hot is the decayed routed count of the task window, normalized per layer;
// used is the lifetime profile share, normalized per layer; partner is the sum of the hot values of the experts most
// often routed beside it, already bounded to 1 (refresh_partners()).  With hot zero everywhere R is the profile order.
double Engine::expert_rating(int il, size_t i) const {
    (void) il;
    if (policy_) return (double) policy_->value(i);   // hot + 0.40 used + 0.25 partner, tiered
    const double b = (partner_.empty() || i >= partner_.size()) ? 0.0 : partner_[i];
    return hot_share(il, i) + kRatingUsed * used_share(il, i) + kRatingPartner * b;
}

void Engine::refresh_scores(bool full) {
    if (full || !policy_) {
        const size_t nl = layers_.size();
        hot_all_ = 0.0;
        used_all_ = 0.0;
        for (size_t il = 0; il < nl; ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            double hot = 0.0, used = 0.0;
            for (int e = 0; e < n_expert_; ++e) {
                const size_t i = il * (size_t) n_expert_ + (size_t) e;
                if (i < recent_.size()) hot += (double) recent_[i];
                used += used_raw((int) il, i);
            }
            // The denominator is every layer's traffic, unweighted: the counters themselves are bumped once per visit,
            // so a core layer's three runs already sit three times in the sum and in its share.
            hot_all_ += hot;
            used_all_ += used;
        }
    }
    if (policy_) policy_->refresh();   // the policy's own totals, after the same clock move
}

// The partner bonus B(l,e) = sum over partners p of hot(l,p) * (count(e,p) / the largest count), bounded to 1.  The
// hint remembers at most ExpertHint::kPartners partners; the counts weight them so a stable partner outweighs a
// one-off.  It is refreshed at an ordering and once per re-rank, never on the decode path.
void Engine::refresh_partners() {
    const size_t nl = layers_.size();
    if (partner_.size() != nl * (size_t) n_expert_) partner_.assign(nl * (size_t) n_expert_, 0.0);
    if (used_thresh_.size() != nl) used_thresh_.assign(nl, 0.0);
    std::vector<double> vals;
    for (size_t il = 0; il < nl; ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        // the guard: the 90th percentile of used in the layer, so the top 10% are protected
        vals.clear();
        vals.reserve((size_t) n_expert_);
        for (int e = 0; e < n_expert_; ++e) vals.push_back(used_raw((int) il, (size_t) il * n_expert_ + (size_t) e));
        const size_t at = (size_t) ((double) vals.size() * (1.0 - kRatingGuardTop));
        used_thresh_[il] = 0.0;
        if (at < vals.size()) {
            std::nth_element(vals.begin(), vals.begin() + (ptrdiff_t) at, vals.end());
            used_thresh_[il] = vals[at];
        }
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = il * (size_t) n_expert_ + (size_t) e;
            uint16_t p[ExpertHint::kPartners];
            const int n = hint_.partners((int) il, (uint16_t) e, p, ExpertHint::kPartners);
            uint16_t cmax = 0;
            for (int k = 0; k < n; ++k) cmax = std::max(cmax, hint_.partner_count((int) il, (uint16_t) e, p[k]));
            double b = 0.0;
            for (int k = 0; k < n; ++k) {
                const double w = cmax ? (double) hint_.partner_count((int) il, (uint16_t) e, p[k]) / (double) cmax : 0.0;
                b += w * hot_share((int) il, (size_t) il * n_expert_ + (size_t) p[k]);
            }
            // v2 widening: the same table also learns, in its ring, which experts followed this one in the stream
            // (next()).  It had no consumer, so the prediction term only ever saw same-token co-activation.  Rank is
            // the weight (the ring exposes no per-pair count) and hot_share keeps a cold follower from adding.
            if (cache_gen_ >= 2 && pred_partner_) {
                uint16_t f[ExpertHint::kPartners];
                const int nf = hint_.next((int) il, (uint16_t) e, f, ExpertHint::kPartners);
                for (int k = 0; k < nf; ++k)
                    b += hot_share((int) il, (size_t) il * n_expert_ + (size_t) f[k]) / (double) (k + 1);
            }
            partner_[i] = std::min(1.0, b);
            if (policy_) {   // the policy's two history terms, refreshed at the same deep cadence
                policy_->set_prediction(i, (float) partner_[i]);
                policy_->set_lifetime(i, (float) used_share((int) il, i));
            }
        }
    }
}

// The one profile line at load, before READY, in the form the server and the harness parse.  Exactly one of four:
// the profile was used (hot/used slot counts and its age), it is another build's, there is no file, or it is
// unreadable.  Nothing per request.
void Engine::report_rating() const {
    if (profile_state_ == 2) {
        std::fprintf(stderr, "hyper: expert profile: another build, cold start\n");
        return;
    }
    if (profile_state_ == 0) {
        std::fprintf(stderr, "hyper: expert profile: cold start, no file\n");
        return;
    }
    if (profile_state_ == 3) {
        std::fprintf(stderr, "hyper: expert profile: unreadable, cold start\n");
        return;
    }
    int from_hot = 0, from_used = 0;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        for (int e = 0; e < n_expert_; ++e) {
            if (!L.slot[(size_t) e]) continue;
            const size_t i = il * (size_t) n_expert_ + (size_t) e;
            const double b = partner_.empty() ? 0.0 : partner_[i];
            if (hot_share((int) il, i) + kRatingPartner * b >= kRatingUsed * used_share((int) il, i)) ++from_hot;
            else ++from_used;
        }
    }
    char age[48];
    const int64_t s = profile_saved_ > 0 ? std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::seconds>(
                                                                 std::chrono::system_clock::now().time_since_epoch())
                                                                 .count() - profile_saved_)
                                         : -1;
    if (s < 0 || s < 60) std::snprintf(age, sizeof age, "just written");
    else if (s < 3600) std::snprintf(age, sizeof age, "%lld min", (long long) (s / 60));
    else if (s < 86400) std::snprintf(age, sizeof age, "%.1f h", (double) s / 3600.0);
    else std::snprintf(age, sizeof age, "%.1f d", (double) s / 86400.0);
    std::fprintf(stderr,
                 "hyper: expert profile: matched, %s, %d hot + %d used slots of %d, weights hot %.2f used %.2f "
                 "partner %.2f\n",
                 age, from_hot, from_used, cached_, 1.00, kRatingUsed, kRatingPartner);
}

// The cache gives up what it has and is filled again for another reserve.  The experts on their way into it
// arrive first: their slots are about to go.
void Engine::resize_cache(int mib) {
    for (Engine* e = this; e; e = e->next_.get()) e->resize_card_cache(mib);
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
    for (int j = 0; j < n_swap_; ++j) swap_[(size_t) j].at.store(Swap::kFree);
    std::fill(coming_.begin(), coming_.end(), (uint8_t) 0);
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
        if (cache_floor_on() && read_active_) return false;   // never inside a read's chunks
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
    // answer writes between requests is enough to trip it, and the cache then oscillates (a measured run: 818 ->
    // 434 experts on one request and 434 -> 781 on the next, with the answer on the small cache at 6.6 t/s against
    // 18.6.  The reserve is the read's headroom, not a level to sit at.
    // The squeeze is confirmed over two consecutive requests, not one: the first sighting of a low free is the
    // previous answer's tail (its KV and buffers not yet released, or another program's moment), and the shrink
    // that follows evicts the experts the very next answer routes to.  A logged run showed an evict at the start
    // of every request (1498 -> 964, 1212 -> 751), hit rates falling to 61-76%, and swaps climbing to pay for
    // the eviction mid-decode.  With the confirmation the cache sits still through one squeeze and only gives
    // way when the squeeze is real and persistent.
    if (free < keep / 4) {
        if (!qwen4::squeeze_confirmed(squeeze_streak_, free, keep / 4)) return false;
        // The decision runs between requests, never inside a read: read_active_ covers every chunk of
        // one request, so free seen low there is the request's own KV growth, not pressure to evict.
        const bool floor_on = cache_floor_on();
        const size_t want = size_t(keep - free) << 20;
        const size_t allowed = qwen4::plan_cache_shrink(want, arena_.mapped, cached_, floor_on, read_active_);
        if (floor_on && !read_active_ && allowed < want)
            std::fprintf(stderr, "hyper: expert cache floor: %d slots, free %lld MiB, reserve %d MiB\n", cached_,
                         (long long) free, reserve_mib_);
        if (allowed == 0) return false;
        shrink_cache(allowed);
        held_is_budget();
        return true;
    }
    squeeze_streak_ = 0;
    return free >= keep + (int64_t) (kArenaPiece >> 20) && grow_cache(size_t(free - keep) << 20) > 0;
}

// The cache's VRAM and the attention caches' as they are now become the budget cover() keeps them to.
void Engine::held_is_budget() {
    budget_ = arena_.mapped + other_rows();
    for (const Kv& k : kv_) budget_ += k.mapped;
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
// written (follow()), in place of a wait here: 57 ms for the 148 experts a recorded model lent a read's staging buffer.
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
    // POLICY V3: growth is where the slot budget is spent, so the same proportional split follow() enforces is
    // applied here.  The budget is the slots the cache holds now plus the ones `bytes` can buy, so a layer that is
    // already at its share does not take the new room from one that is under it.  One expert's slot bytes is the
    // unit; the first MoE layer names it.
    const bool v3 = policy_ && policy_->policy_v3();
    if (v3 && policy_) {
        const size_t ne = (size_t) n_expert_;
        for (int il = 0; il < (int) layers_.size(); ++il) {
            const Layer& L = layers_[(size_t) il];
            if (!L.moe) continue;
            for (int e = 0; e < n_expert_; ++e) policy_->set_resident((size_t) il * ne + (size_t) e, L.slot[(size_t) e] != nullptr);
        }
        size_t slot_bytes = 0;
        for (const Layer& L : layers_)
            if (L.trade >= 0 && L.slot_bytes > 0) {
                slot_bytes = L.slot_bytes;
                break;
            }
        const size_t add = slot_bytes > 0 ? bytes / slot_bytes : 0;
        policy_->set_slot_budget((size_t) cached_ + add);
        policy_->refresh();   // the split needs the mass refresh_scores() just rebuilt
    }
    // HYPER_CACHE_ON_PROMPT (default on; =0 is the control arm): fold_read() has just put the prompt's own routing
    // into recent_ (and the policy's own counts through observe()), so the cache can be re-ranked to this turn before
    // the first answer token instead of waiting for follow()'s 64-written-token cadence to climb there from the
    // load-time set.  It is placement only: the same rating (expert_rating()/residency_score()), the same protections
    // and the same swap_ upload path as the adaptive rerank, so a swap here is a swap follow() would make, only
    // sooner.  No prefill arithmetic, no kernel and no read changes.  Armed once a completed read by workload_changed_.
    {
        static const bool prompt_arm = [] {
            const char* v = std::getenv("HYPER_CACHE_ON_PROMPT");
            return !(v && v[0] == '0');
        }();
        static bool said = false;
        const bool after_fold = !later && workload_changed_;
        if (after_fold) {
            // A rerank is not a growth: an expert that comes in takes a resident's slot, so it rides an upload slot
            // the cache already has.  The count is bounded to the free upload slots and kPromptSwapMax, and no swap
            // waits on the host here, so a 17k read cannot turn into a stall.
            constexpr int kPromptSwapMax = 64;
            constexpr double kPromptMargin = 1.25;   // follow()'s kRatingMargin (decode.cpp): the dead band
            constexpr double kPromptGuard = 1.15;    // follow()'s kRatingGuard on a layer's top-10% workhorse
            int moved = 0;
            if (prompt_arm && n_swap_ > 0) {
                int free_slots = 0;
                for (int j = 0; j < n_swap_; ++j) free_slots += swap_[(size_t) j].at.load() == Swap::kFree;
                const int pair_cap = std::min(free_slots, kPromptSwapMax);
                // LOW RESIDENCY (LEVER-cache-policy.md): below a quarter residency the re-rank pace is damped to 32
                // pairs, 16 below an eighth and 0 at zero slots, the reference engine's rule; at or above a quarter
                // the cap is kPromptSwapMax, exactly today's behaviour.  Residents are the slots cached_ already keeps
                // and the table is the loaded MoE shape.  The residency rule is applied here, at the one re-rank in
                // this file, because that is where a swap budget larger than 32 exists; follow()'s own per-token cap
                // (4 in v3, 8 classic) is already below 16, so this is the budget the damper can actually hold.
                int moe_experts = 0;
                for (const Layer& L : layers_)
                    if (L.moe) moe_experts += n_expert_;
                const int most =
                    core::policy_low_residency_swap_cap(pair_cap, (int) cached_, moe_experts);
                const size_t ne = (size_t) n_expert_;
                if (most > 0) {
                    in_.assign((size_t) n_trade_ * (size_t) most, Pick{});
                    out_.assign((size_t) n_trade_ * (size_t) most, Pick{});
                    const auto put = [most](Pick* list, const Pick& p, bool (*before)(const Pick&, const Pick&)) {
                        if (list[most - 1].il >= 0 && !before(p, list[most - 1])) return;
                        size_t at = (size_t) most - 1;
                        for (; at > 0 && (list[at - 1].il < 0 || before(p, list[at - 1])); --at) list[at] = list[at - 1];
                        list[at] = p;
                    };
                    const auto more = [](const Pick& a, const Pick& b) {
                        return a.rating != b.rating ? a.rating > b.rating
                                                    : (a.recent != b.recent ? a.recent > b.recent : a.prior > b.prior);
                    };
                    const auto less = [](const Pick& a, const Pick& b) {
                        return a.rating != b.rating ? a.rating < b.rating
                                                    : (a.recent != b.recent ? a.recent < b.recent : a.prior < b.prior);
                    };
                    const auto less_dens = [](const Pick& a, const Pick& b) {
                        if (a.dens != b.dens) return a.dens < b.dens;
                        return a.rating != b.rating ? a.rating < b.rating
                                                    : (a.recent != b.recent ? a.recent < b.recent : a.prior < b.prior);
                    };
                    bool (*const out_before)(const Pick&, const Pick&) = policy_ ? +less_dens : +less;
                    if (policy_) best_il_.assign(layers_.size(), 0.f);
                    for (int il = 0; il < (int) layers_.size(); ++il) {
                        const Layer& L = layers_[(size_t) il];
                        if (L.trade < 0) continue;
                        Pick* ins = in_.data() + (size_t) L.trade * (size_t) most;
                        Pick* outs = out_.data() + (size_t) L.trade * (size_t) most;
                        for (int e = 0; e < n_expert_; ++e) {
                            const size_t i = (size_t) il * ne + (size_t) e;
                            const float r = recent_[i];
                            const int64_t p = prior_.empty() ? 0 : prior_[i];
                            const double rv = expert_rating(il, i);
                            if (policy_) best_il_[(size_t) il] = std::max(best_il_[(size_t) il], (float) rv);
                            if (L.slot[(size_t) e])
                                put(outs, {il, e, r, p, rv,
                                           policy_ ? policy_->residency_score(i, (float) L.slot_bytes) : 0.f},
                                    out_before);
                            else if (r > 0.f && !coming_[i])
                                put(ins, {il, e, r, p, rv}, more);
                        }
                    }
                    trade_at_.assign((size_t) n_trade_, 0);
                    for (; moved < most;) {
                        int best = -1;
                        double gain = 0.0;
                        for (int c = 0; c < n_trade_; ++c) {
                            const size_t k = (size_t) c * (size_t) most + trade_at_[(size_t) c];
                            const Pick& pi = in_[k];
                            const Pick& po = out_[k];
                            if (pi.il < 0 || po.il < 0 || pi.rating <= 0.0) continue;
                            // The floor every admission had: one or two picks do not evict a workhorse.
                            if (pi.recent < kSwapMin) continue;
                            const size_t xi = (size_t) pi.il * ne + (size_t) pi.e;
                            const size_t xo = (size_t) po.il * ne + (size_t) po.e;
                            if (policy_) {
                                // The adaptive rule decides, exactly as follow(): value per byte, tier, copy cost.
                                if (!policy_->swap_wins(xi, (float) layers_[(size_t) pi.il].slot_bytes, xo,
                                                        (float) layers_[(size_t) po.il].slot_bytes,
                                                        best_il_[(size_t) po.il], n_swap_)) continue;
                                if (policy_->is_protected(xo)) continue;
                            } else {
                                double need = kPromptMargin;
                                if ((size_t) po.il < used_thresh_.size() &&
                                    used_raw(po.il, xo) > used_thresh_[(size_t) po.il])
                                    need *= kPromptGuard;
                                if (pi.rating < need * po.rating) continue;
                            }
                            if (best < 0 || pi.rating - po.rating > gain) {
                                best = c;
                                gain = pi.rating - po.rating;
                            }
                        }
                        if (best < 0) break;
                        const size_t k = (size_t) best * (size_t) most + trade_at_[(size_t) best]++;
                        const Pick from = in_[k], give = out_[k];
                        Swap* s = nullptr;
                        for (int j = 0; j < n_swap_ && !s; ++j)
                            if (swap_[(size_t) j].at.load() == Swap::kFree) s = &swap_[(size_t) j];
                        if (!s) break;   // no free upload slot: the rest wait for follow()
                        uint8_t*& given = layers_[(size_t) give.il].slot[(size_t) give.e];
                        s->il = from.il;
                        s->e = from.e;
                        s->slot = given;
                        given = nullptr;
                        staged_il_ = -1;
                        const size_t xi = (size_t) from.il * ne + (size_t) from.e;
                        const size_t xo = (size_t) give.il * ne + (size_t) give.e;
                        coming_[xi] = 1;
                        s->from = -1;          // read from the mapping (or the pool) by the follower: no host wait
                        s->adds = false;
                        s->mapped = !pool_ || (!kept_.empty() && kept_[xi]);
                        s->takes = -1;
                        s->gets = -1;
                        s->pin = -1;
                        s->ahead = false;      // a re-rank is evidence, not a prediction
                        if (policy_) policy_->note_evicted(xo);
                        if (pool_ && !kept_.empty() && kept_[xi]) {   // the CPU keeps the one that goes out
                            kept_[xi] = 0;
                            kept_[xo] = 1;
                            s->takes = (int64_t) xo;
                        }
                        s->at.store(Swap::kAsked);
                        ++moved;
                    }
                    if (moved > 0) {
                        sched_plan_swaps();
                        { std::lock_guard<std::mutex> l(swap_m_); }
                        swap_cv_.notify_all();   // lanes mode: wakes the dispatcher, which hands copies to their own lane cv
                    }
                }
            }
            workload_changed_ = false;   // one one-shot a read; the next fold arms it again
            if (!said) {
                said = true;
                std::fprintf(stderr, "hyper: qwen4 prompt cache: %s, %d pair(s) re-ranked after the read\n",
                             prompt_arm ? "on" : "off (HYPER_CACHE_ON_PROMPT=0)", moved);
            }
        }
    }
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
            // V3: a layer already at its share of the budget does not grow further; the room goes to a layer the
            // routing actually favours.  A layer one slot from complete is exempt: completing it is the whole
            // point of the budget, and its last slot is the one slot worth breaking a proportional split for.
            if (v3 && policy_ && policy_->quota_known() &&
                policy_->layer_residents((size_t) il) + 1 != policy_->layer_slots() &&
                policy_->layer_residents((size_t) il) >= policy_->layer_quota((size_t) il))
                continue;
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
    if (layer_complete_) {
        // Whole layers only: the missing experts of a layer are admitted together or not at all, the layer with
        // the most use first.  A layer that does not fit the room left is skipped, never partly filled, so the
        // router of every layer this takes runs on the card.
        struct Rank {
            int il;
            double use;
            size_t need;
        };
        std::vector<Rank> order;
        for (int il = 0; il < (int) layers_.size(); ++il) {
            size_t n = 0;
            double use = 0.0;
            for (const Cand& c : cands)
                if (c.il == il) {
                    ++n;
                    use += c.value;
                }
            if (n) order.push_back({il, use, n * layers_[(size_t) il].slot_bytes});
        }
        std::stable_sort(order.begin(), order.end(),
                         [](const Rank& a, const Rank& b) { return a.use != b.use ? a.use > b.use : a.il < b.il; });
        for (const Rank& r : order) {
            if (r.need > room) continue;
            room -= r.need;
            for (const Cand& c : cands)
                if (c.il == r.il) taken.push_back(c);
            if ((size_t) r.il < layer_whole_.size()) layer_whole_[(size_t) r.il] = 1;
        }
    } else {
        for (const Cand& c : cands) {
            const size_t n = layers_[(size_t) c.il].slot_bytes;
            if (n > room) continue;
            room -= n;
            taken.push_back(c);
        }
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

// The CPU's experts this process keeps in its working set, by (layer, expert): the most used lately, then by the
// profile's and this run's counts, as many as the RAM above the 1 GiB floor holds (or Options::ram_experts_mib past
// pool_ when a pool is asked for).  An expert with no rating is an outsider: it stays in the mapped file.
// The card's are none of them: the model is one set of experts split between VRAM and RAM, each expert resident
// once, so a page the card holds is never also held on the CPU side (its copy is dropped after the upload).
std::vector<uint8_t> Engine::ram_keep(const std::vector<float>* lately) const {
    const size_t ne = (size_t) n_expert_;
    std::vector<uint8_t> keep(layers_.size() * ne, 0);
    const bool budgeted = opt_.ram_experts_mib >= 0;
    struct Cand {
        float recent;
        int64_t used;
        size_t i;
    };
    std::vector<Cand> cands;
    for (size_t il = 0; il < layers_.size(); ++il) {
        if (!layers_[il].moe) continue;
        for (size_t e = 0; e < ne; ++e) {
            const size_t i = il * ne + e;
            if (layers_[il].slot[e]) continue;
            cands.push_back({lately ? (*lately)[i] : recent_.empty() ? 0.f : recent_[i],
                             (prior_.empty() ? 0 : prior_[i]) + (use_.empty() ? 0 : use_[i]), i});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.recent != b.recent ? a.recent > b.recent : a.used > b.used;
    });
    size_t room;
    if (budgeted) {
        room = (size_t) opt_.ram_experts_mib << 20;
        room -= std::min(room, pool_bytes_);
    } else {
        // No pool: keep what is rated and fits above the owner's 1 GiB floor.  An outsider is not touched.
        constexpr std::uint64_t kFloor = std::uint64_t(1024) << 20;
        room = (size_t) hyper::core::hold_budget((std::uint64_t) ram_available(), kFloor,
                                                 (std::uint64_t) hyper::platform::total_physical_memory());
    }
    for (const Cand& c : cands) {
        if (!budgeted && c.recent <= 0.f && c.used <= 0) continue;   // an outsider: the mapping serves it
        size_t bytes = 0;
        expert_bytes(layers_[c.i / ne], 0, 1, [&](const uint8_t*, size_t n) { bytes += n; });
        if (bytes > room) {
            if (budgeted) break;
            continue;   // a large expert does not fit; a smaller one may
        }
        room -= bytes;
        keep[c.i] = 1;
    }
    return keep;
}

// After a long prompt (with pool_reseed()): kept_ by the prompt's own uses, then the counts.  The pages of the
// experts that leave it go, and those that come in are read into the working set, by the read threads.
void Engine::rekeep() {
    std::vector<uint8_t> was = ram_keep(&prompt_use_);
    {
        std::lock_guard<std::mutex> l(swap_m_);   // the follower looks at it (follow_loop())
        kept_.swap(was);
    }
    // The page work goes to the read threads behind their reads, in pieces of 4 MiB, and the answer starts at once:
    // its first call waited for it.  An expert of the new kept_ that a call meets first is faulted in by it.
    static constexpr size_t kPiece = size_t(4) << 20;
    std::vector<PoolJob> jobs;
    const auto as = [&jobs](int32_t k) {
        return [&jobs, k](const uint8_t* p, size_t n) {
            for (size_t at = 0; at < n; at += kPiece) jobs.push_back({nullptr, p + at, std::min(kPiece, n - at), k});
        };
    };
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        const uint8_t* a = was.data() + il * (size_t) n_expert_;
        const uint8_t* b = kept_.data() + il * (size_t) n_expert_;
        expert_runs(L, n_expert_, [&](int e) { return a[e] && !b[e] && !L.slot[(size_t) e]; }, as(kDrop));
        expert_runs(L, n_expert_, [&](int e) { return !a[e] && b[e] && !L.slot[(size_t) e]; }, as(kTouch));
    }
    {
        std::lock_guard<std::mutex> l(pool_m_);
        pool_pages_.insert(pool_pages_.end(), jobs.begin(), jobs.end());
        pool_n_.fetch_add((int) jobs.size(), std::memory_order_release);
    }
    pool_cv_.notify_all();
}

}  // namespace hyper
