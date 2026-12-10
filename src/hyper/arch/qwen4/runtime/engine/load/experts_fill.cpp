// src/hyper/arch/qwen4/runtime/engine/load/cache.cpp - the expert cache fill of the Qwen4 engine, split out of load.cpp.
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

// A byte of every page of a span of the mapped files, read: its pages come into this process.
void touch_pages(const uint8_t* p, size_t n);

// One span's bytes, read and then their pages touched, a window at a time: the
// drive fills the cache while this thread takes the window it just read into its
// page table, so the read time and the fault time overlap instead of adding.
// A span is one expert's gate, up and down or a run of experts, never a hole, so
// one window is inside one file.
//
// The handle carries no cache hint on purpose. FILE_FLAG_SEQUENTIAL_SCAN tells
// the cache manager to discard pages behind the reader, and those pages are the
// ones the mapping reads while a prompt runs.
void warm_stream(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const Shards& model,
                 const std::atomic<bool>& quit, WarmProgress* prog, size_t first, size_t last,
                 bool prefetch) {
    constexpr size_t kChunk = size_t(32) << 20;   // one request, and the window touched after it
    constexpr size_t kBatch = size_t(64) << 20;   // a prefetch range
#ifdef _WIN32
    std::vector<HANDLE> files(prefetch ? 0 : model.paths().size(), INVALID_HANDLE_VALUE);
    std::vector<uint8_t> buf(prefetch ? 0 : kChunk);
#elif defined(__linux__)
    // Linux reads every window with pread before it touches the pages, so the buffer is
    // always made: the prefetch branch below uses madvise and never fills it.
    std::vector<int> files(prefetch ? 0 : model.paths().size(), -1);
    std::vector<uint8_t> buf(kChunk);
    struct FdCloser {
        std::vector<int>& fds;
        ~FdCloser() { for (int fd : fds) if (fd >= 0) ::close(fd); }
    } closer{files};
#else
    // No read-ahead on this system: touch the pages the mapping will read.
    (void) prefetch;
    (void) model;
    for (size_t si = first; si < last && !quit.load(std::memory_order_relaxed); ++si) {
        const auto& s = spans[si];
        touch_pages(s.first, s.second);
        if (prog) prog->add(s.second);
    }
    return;
#endif
    for (size_t si = first; si < last && !quit.load(std::memory_order_relaxed); ++si) {
        const auto& s = spans[si];
#ifdef _WIN32
        if (prefetch) {
            for (size_t at = 0; at < s.second; at += kBatch) {
                if (quit.load(std::memory_order_relaxed)) return;
                const size_t n = std::min(kBatch, s.second - at);
                WIN32_MEMORY_RANGE_ENTRY e{};
                e.VirtualAddress = (PVOID) (s.first + at);
                e.NumberOfBytes = (SIZE_T) n;
                PrefetchVirtualMemory(GetCurrentProcess(), 1, &e, 0);
                touch_pages(s.first + at, n);
                if (prog) prog->add(n);
            }
            continue;
        }
        const auto [file, off] = model.place(s.first);
        HANDLE* h = nullptr;
        if (file >= 0) {
            h = &files[(size_t) file];
            if (*h == INVALID_HANDLE_VALUE)
                *h = CreateFileA(model.paths()[(size_t) file].c_str(), GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
            if (*h == INVALID_HANDLE_VALUE) h = nullptr;
        }
        for (size_t at = 0; at < s.second; at += kChunk) {
            if (quit.load(std::memory_order_relaxed)) goto done;
            const size_t n = std::min(kChunk, s.second - at);
            if (h) {
                OVERLAPPED o{};
                o.Offset = (DWORD) (off + at);
                o.OffsetHigh = (DWORD) ((off + at) >> 32);
                DWORD got = 0;
                if (!ReadFile(*h, buf.data(), (DWORD) n, &got, &o)) h = nullptr;   // the touch below reads it
            }
            touch_pages(s.first + at, n);
            if (prog) prog->add(n);
        }
#elif defined(__linux__)
        if (prefetch) {
            // madvise wants a page boundary; the span's first page is mapped already.
            static const size_t page = (size_t) ::sysconf(_SC_PAGESIZE);
            for (size_t at = 0; at < s.second; at += kBatch) {
                if (quit.load(std::memory_order_relaxed)) return;
                const size_t n = std::min(kBatch, s.second - at);
                const size_t p = (size_t) (s.first + at);
                const size_t base = p & ~(page - 1);
                ::madvise((void*) base, (p - base) + n, MADV_WILLNEED);
                touch_pages(s.first + at, n);
                if (prog) prog->add(n);
            }
            continue;
        }
        // The Windows read-then-touch, through pread: the drive fills the cache while this thread
        // takes the window it just read into its page table.  A span stays inside one file.
        const auto [file, off] = model.place(s.first);
        int* fd = nullptr;
        if (file >= 0) {
            fd = &files[(size_t) file];
            if (*fd < 0) *fd = ::open(model.paths()[(size_t) file].c_str(), O_RDONLY | O_CLOEXEC);
            if (*fd < 0) fd = nullptr;
        }
        for (size_t at = 0; at < s.second; at += kChunk) {
            if (quit.load(std::memory_order_relaxed)) return;
            const size_t n = std::min(kChunk, s.second - at);
            if (fd != nullptr) {
                if (::pread(*fd, buf.data(), n, (off_t) (off + at)) < 0) fd = nullptr;   // the touch below reads it
            }
            touch_pages(s.first + at, n);
            if (prog) prog->add(n);
        }
#else
        for (size_t at = 0; at < s.second; at += kChunk) {
            if (quit.load(std::memory_order_relaxed)) return;
            const size_t n = std::min(kChunk, s.second - at);
            touch_pages(s.first + at, n);
            if (prog) prog->add(n);
        }
#endif
    }
#ifdef _WIN32
done:
    for (HANDLE fh : files)
        if (fh != INVALID_HANDLE_VALUE) CloseHandle(fh);
#endif
}

#ifdef _WIN32
void read_cached(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const Shards& model,
                 const std::atomic<bool>& quit, size_t first, size_t last) {
    constexpr size_t kPiece = size_t(32) << 20;
    std::vector<HANDLE> files(model.paths().size(), INVALID_HANDLE_VALUE);
    std::vector<uint8_t> buf(kPiece);
    for (size_t si = first; si < last && si < spans.size(); ++si) {
        const auto& s = spans[si];
        const auto [file, off] = model.place(s.first);
        if (file < 0) continue;
        HANDLE& h = files[(size_t) file];
        if (h == INVALID_HANDLE_VALUE)
            h = CreateFileA(model.paths()[(size_t) file].c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            nullptr, OPEN_EXISTING, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) continue;
        for (size_t at = 0; at < s.second && !quit.load(std::memory_order_relaxed); at += kPiece) {
            OVERLAPPED o{};
            o.Offset = (DWORD) (off + at);
            o.OffsetHigh = (DWORD) ((off + at) >> 32);
            DWORD got = 0;
            if (!ReadFile(h, buf.data(), (DWORD) std::min(kPiece, s.second - at), &got, &o)) break;
        }
    }
    for (HANDLE h : files)
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
}
#endif

// A byte of every page of a span of the mapped files, read: its pages come into this process.
void touch_pages(const uint8_t* p, size_t n) {
    volatile uint8_t seen = 0;
    for (size_t at = 0; at < n; at += 4096) seen = (uint8_t) (seen + p[at]);
    if (n > 0) seen = (uint8_t) (seen + p[n - 1]);   // its last page, when it starts in one
}

// The mapped file's pages come into this process's page table as they are first read, a fault every few pages,
// and an expert read through those faults arrives at half the speed: 21.0 against 11.0 ms a token for one recorded model
// on the two-socket Xeon, while every expert a token meets is new to the process.  So the
// spans are read once, beside whatever the engine is doing: the 100 GiB of a model that the file cache holds take
// it 4 s.  What the cache does not hold is read from the disk here, not while a token waits.
//
// On Windows a fault reads only a few pages from the disk: 1.3 GB/s from a laptop's SSD, so the 10 GiB of experts
// the file cache did not hold took 10 s, and an answer asked meanwhile came at half speed.  The same bytes read
// through the file cache come at 3.2 GB/s (it reads ahead in large requests), and the mapping shares the cache's
// pages, so the spans are read from the file and then touched.  Four streams took 16.8 s off a cold 15.9 GiB
// load on the lab's NVMe: the drive serves several queues better than one, and the touch pass then finds the
// pages in memory.  PrefetchVirtualMemory() returns at once and brings nothing in.
void warm_span(const std::pair<const uint8_t*, size_t>& s, const std::atomic<bool>& quit, WarmProgress* prog) {
    constexpr size_t kLook = size_t(16) << 20;
    for (size_t at = 0; at < s.second; at += kLook) {
        if (quit.load(std::memory_order_relaxed)) return;
        const size_t n = std::min(kLook, s.second - at);
        touch_pages(s.first + at, n);
        if (prog) prog->add(n);
    }
}

void map_pages(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const Shards& model,
               const std::atomic<bool>& quit, WarmProgress* prog = nullptr) {
    if (spans.empty()) return;
    // A thread per stream, each its own range of spans. One stream leaves the drive idle
    // between requests; four keep its queues full and halve a cold load.
    constexpr int kStreams = 4;
    // HYPER_WARM=prefetch reads the windows with PrefetchVirtualMemory instead of
    // ReadFile: same pages, one syscall a window. Default: read and touch a window
    // at a time. HYPER_WARM=twopass keeps the old whole-range read, then touch.
    static const char* const mode = std::getenv("HYPER_WARM");
    const bool prefetch = mode && std::strcmp(mode, "prefetch") == 0;
    const bool twopass = mode && std::strcmp(mode, "twopass") == 0;
    const int n = (int) std::min<size_t>(kStreams, spans.size());
    std::vector<std::thread> threads;
    threads.reserve((size_t) n);
    for (int t = 0; t < n; ++t) {
        const size_t first = spans.size() * (size_t) t / (size_t) n;
        const size_t last = spans.size() * (size_t) (t + 1) / (size_t) n;
        threads.emplace_back([&, first, last] {
#ifdef _WIN32
            if (twopass) {
                read_cached(spans, model, quit, first, last);
                for (size_t si = first; si < last && !quit.load(std::memory_order_relaxed); ++si)
                    warm_span(spans[si], quit, prog);
                return;
            }
            warm_stream(spans, model, quit, prog, first, last, prefetch);
#else
            (void) twopass;
            if (prefetch) {
                for (size_t si = first; si < last && !quit.load(std::memory_order_relaxed); ++si)
                    warm_span(spans[si], quit, prog);
                return;
            }
            warm_stream(spans, model, quit, prog, first, last, false);
#endif
        });
    }
    for (std::thread& th : threads) th.join();
}

// The value decides, as env_policy.hpp does for the default-on arms: 0, off, false and no are off, everything
// else (and 1) is on.  Unset is off: this arm is unmeasured and ships off this wave.
bool env_on(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    char low[8];
    std::size_t n = 0;
    for (; v[n] != '\0' && n + 1 < sizeof low; ++n) {
        const char c = v[n];
        low[n] = (c >= 'A' && c <= 'Z') ? (char) (c - 'A' + 'a') : c;
    }
    low[n] = '\0';
    return !(std::strcmp(low, "0") == 0 || std::strcmp(low, "off") == 0 || std::strcmp(low, "false") == 0 ||
             std::strcmp(low, "no") == 0);
}

// Experts [e0, e1) of L in the mapped file, to f(start, bytes): their gates and ups (one span where the file keeps
// an expert's two in one tensor), and their downs.
template <class F> void expert_bytes(const Layer& L, int e0, int e1, F&& f) {
    const size_t n = (size_t) (e1 - e0);
    f(L.exp_gate + (size_t) e0 * L.gu_stride, n * L.gu_stride);
    if (L.gu_stride == L.gu_bytes) f(L.exp_up + (size_t) e0 * L.u_stride, n * L.u_stride);
    f(L.exp_down + (size_t) e0 * L.d_bytes, n * L.d_bytes);
}

// The reserve when none is asked for: a sixty-fourth of the card, 128 to 768 MiB.  An 8 GB card keeps 128 MiB,
// which is the standard the owner set on 2026-11-29: the expert cache takes every other byte, and the measured
// runs hold 36-38 t/s decode at 129 MiB free without paging.  When the machine's RAM is tight for the model, a
// thirty-second, 128 to 1,024: on an 8 GB laptop with 32 GB, Ornith's APEX-I-Quality (23 GB) read a
// 24,000-token prompt at 1,392 and 1,138 tokens/s with 256 MiB kept free and at 1,532 and 1,451 with 512.
// Under Windows what the card is short of moves to the system's RAM, which the file then has less of.
int default_reserve_mib(size_t total_b, bool ram_tight) {
    if (ram_tight) return (int) std::clamp<size_t>(total_b >> 25, 128, 1024);
    return (int) std::clamp<size_t>(total_b >> 26, 128, 768);
}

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

bool Engine::layer_is_whole(int il) const {
    if (il < 0 || (size_t) il >= layers_.size()) return false;
    const Layer& L = layers_[(size_t) il];
    if (!L.moe || L.slot_bytes == 0) return false;
    for (int e = 0; e < n_expert_; ++e)
        if (!L.slot[(size_t) e]) return false;
    return true;
}

void Engine::fill_expert_cache() {
    if (!opt_.gpu_experts || n_moe_ == 0) return;
    // HYPER_EXPERT_LAYER_COMPLETE: whole layers, not single experts.  The card router of a layer fires only when
    // all 256 of its experts are resident (460 MiB a layer); a diffuse per-expert fill leaves every layer short of
    // that and every layer pays a CPU stream and a router fence.  Armed, the cache admits a layer whole or not at
    // all, highest total use first, so the layers it does admit run entirely on the card.  Unmeasured; off this
    // wave, so the default fill below is unchanged.
    layer_complete_ = env_on("HYPER_EXPERT_LAYER_COMPLETE");
    layer_whole_.assign(layers_.size(), 0);
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const size_t ram = ram_available(), files = gg_->bytes() + (dg_ ? dg_->bytes() : 0);
    ram_tight_ = ram > 0 && files + (5ULL << 30) > ram;
    // The engine sizes itself (owner order 2026-12-08): an explicit flag wins, else plan_memory() decides from the
    // card and the host.  This is what turns the router-lookahead predictor on by default.
    net_load::Hardware hw;
    hw.vram_total = total_b;
    hw.vram_free = free_b;
    hw.ram_total = hyper::platform::total_physical_memory();
    hw.ram_avail = ram;
    net_load::ModelNeeds needs;
    needs.dense_bytes = dense_bytes_;
    // full_bytes_ is only set at the end of this function, so the experts' bytes come from the geometry the loader
    // just mapped: every routed expert's gate|up and down, over the MoE layers.
    for (const Layer& L : layers_)
        if (L.moe) needs.expert_bytes += (unsigned long long) n_expert_ * (unsigned long long) (L.gu2() + L.d_bytes);
    // The whole context's KV as alloc_caches() (engine.cpp:4499) sized it: every kv_alloc() buffer, per > 0, the bound
    // sequence's and the batch's.  A run with --kv-grow off keeps its caches in bufs_ too, so this covers both paths.
    for (const Buf& b : bufs_)
        if (b.per > 0) needs.kv_bytes += (unsigned long long) ((opt_.max_context + b.per - 1) / b.per) * b.bytes;
    for (const Seq& q : seqs_)
        for (const Buf& b : q.bufs)
            if (b.per > 0) needs.kv_bytes += (unsigned long long) ((opt_.max_context + b.per - 1) / b.per) * b.bytes;
    // TODO: the PLE row cache is Qwen4Options::ple_cache_bytes (qwen4.hpp:60), which this Engine base cannot reach;
    // it is a host-RAM share the plan's margin already covers, so it stays 0 until an accessor exists.
    needs.ple_cache_bytes = 0;
    const net_load::Plan plan = net_load::plan_memory(hw, needs);
    // What load() builds from it: the pool (-1: none, the mapping path) and the lookahead depth.  An explicit
    // --ram-experts-mib is not the plan's to size; -2 is the default "adaptive hold" the plan replaces.
    policy_ram_pool_mib_ = opt_.ram_experts_mib == -2 && plan.ram_experts > 0
                               ? (int64_t) (plan.ram_experts >> 20) : -1;
    policy_prefetch_depth_ = plan.expert_prefetch_depth;
    // 128 MiB at least, whatever was asked: that is the safe margin the system keeps on the card, and the expert
    // cache takes every other byte the card can spare.  An explicit --vram-reserve-mib wins; else the plan's reserve
    // is the default, and the card-size rule (default_reserve_mib) only stands behind it.
    reserve_mib_ = opt_.vram_reserve_mib >= 0 ? std::max(opt_.vram_reserve_mib, 128) :
                   plan.vram_reserve_mib > 0 ? plan.vram_reserve_mib :
                   default_reserve_mib(total_b, ram_tight_);
    // The family's own floor (kFamilies): a run config that names less than its card work needs still leaves it, so
    // a stale one cannot take a read's speed away without saying so.
    reserve_mib_ = std::max(reserve_mib_, family_reserve_mib_);
    size_t reserve = size_t(reserve_mib_) << 20;
    // The window scratch is sized for the widest window whatever --window is (window_budget.hpp), so the expert
    // cache and the GPU/CPU split it decides are the same for a window of 1, 4 or 8.
    // The first time the pool claims what the card has but the margin (the reserve), for the whole run, and no more
    // than the model can use (below, where the experts' bytes are known): from then on the cache and the rows share it.
    // A later call (resize_cache()) divides what the pool holds again.
    const bool claim_later = pool_on_ && !pool_claimed_;
    // the staging buffer is mapped later in load(), from the pool: its narrow size stays out of the cache
    const size_t stage_slack = (size_t(opt_.stage_mib > 0 ? opt_.stage_mib : 128) + 8) << 20;
    if (pool_on_ && !claim_later) {
        free_b = vpool_bytes();
        reserve = stage_map_.base ? 0 : stage_slack;
    }
    if (!claim_later && free_b <= reserve) return;
    refresh_scores();
    refresh_partners();
    init_policy();

    struct Cand {
        int il, e;
        size_t bytes;
        double value;
    };
    std::vector<Cand> cands;
    std::vector<size_t> sizes;   // the slot sizes there are; a layer's place among them is its trade number
    size_t all = 0;
    cache_experts_ = 0;   // the denominator all_cached() counts: the experts the loop below actually queues
    for (int il = 0; il < (int) layers_.size(); ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.moe || !kernels::native_mmvq_supported((int) L.gu_type) ||
            !kernels::native_mmvq_supported((int) L.u_type) || !kernels::native_mmvq_supported((int) L.d_type))
            continue;
        cache_experts_ += n_expert_;   // a skipped layer keeps its experts on the host and out of the denominator
        // A slot is a whole number of blocks of each of the experts' types, so the slots of a layer that lie one
        // behind the other are the matrices of one launch (moe_rows()), and of 16 bytes (ebd4158aee,
        // Strata 2026-12-06): 16B-aligned slots are what the 16-byte cp.async/mul_at/gather copies need.
        const size_t unit = std::lcm(std::lcm(std::lcm(ggml_type_size((ggml_type) L.gu_type),
                                                       ggml_type_size((ggml_type) L.u_type)),
                                              ggml_type_size((ggml_type) L.d_type)),
                                     size_t(16));
        const size_t bytes = (L.gu2() + L.d_bytes + kTail + unit - 1) / unit * unit;
        L.slot_bytes = bytes;
        if (std::find(sizes.begin(), sizes.end(), bytes) == sizes.end()) sizes.push_back(bytes);
        L.trade = (int) (std::find(sizes.begin(), sizes.end(), bytes) - sizes.begin());
        slot_max_ = std::max(slot_max_, bytes);
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * n_expert_ + e;
            const double used = expert_rating(il, i);
            cands.push_back({il, e, bytes, used / (double) bytes});
            all += bytes;
        }
    }
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Cand& a, const Cand& b) { return a.value != b.value ? a.value > b.value : a.e < b.e; });

    n_trade_ = (int) sizes.size();
    if (claim_later) {
        // What the engine can use is every expert's slot, the attention caches' whole address range and 512 MiB for the
        // staging buffer and the rounding: a card that holds more than that keeps the rest for its other programs.
        size_t kv_total = 0;
        for (const Kv& k : kv_) kv_total += k.reserved;
        for (const Seq& q : seqs_)
            for (const Kv& k : q.kv) kv_total += k.reserved;
        const size_t limit = all + 256 + kv_total + (size_t(512) << 20);
        size_t by_budget = 0;
        const bool budgeted = vpool_claim_to_budget(reserve, limit, by_budget);
        if (!budgeted) vpool_claim(std::min(free_b > reserve ? free_b - reserve : (size_t) 0, limit));
        pool_claimed_ = vpool_bytes() > 0;   // a card with nothing to spare keeps the maps that create their handles
        std::fprintf(stderr, "hyper: VRAM pool: %zu MiB claimed for the run (the card had %zu MiB free; margin left "
                             "outside it %d MiB, %s; the most the model can use: %zu MiB)\n",
                     vpool_bytes() >> 20, free_b >> 20, reserve_mib_,
                     budgeted ? "under the OS's budget for this process" : "of the card's free VRAM", limit >> 20);
        free_b = vpool_bytes();
        reserve = stage_map_.base ? 0 : stage_slack;
        if (free_b <= reserve) return;
    }
    // sized again (resize_cache()), it is no larger than load() made it, or than its addresses with VMM
    const size_t most = vmm_ ? std::min(all, total_b) :
                       full_bytes_ > 0 ? full_bytes_ : all;
    size_t arena = std::min({all, free_b - reserve, arena_.base ? arena_.reserved - 256 : most});
    if (arena == 0) {
        cache_experts_ = -1;   // no arena: no expert has a slot, so nothing is resident
        std::fprintf(stderr,
                     "hyper: experts resident 0 of %d (0.0 percent), KV in %s, VRAM given to experts 0 MiB\n",
                     total_experts(), opt_.kv_host_mib > 0 ? "host" : "VRAM");
        return;
    }
    if (vmm_) {   // in pieces, so that it can give some up to the attention caches (shrink_cache()) and grow
        if (!arena_.base) vmm_reserve(arena_, most + 256);   // addresses only: grow_cache() maps more of them
        try {
            vmm_map(arena_, arena + 256, kArenaPiece, "the expert cache");
        } catch (const std::runtime_error&) {   // the card may not have it all (grow_cache() is just as tolerant)
            arena = arena_.mapped > 256 ? arena_.mapped - 256 : 0;
            if (arena == 0) return;
        }
        exp_ = (uint8_t*) arena_.base;
        budget_ = free_b - reserve + other_rows();   // when it holds every expert, the rest goes to the rows first
        for (const Kv& k : kv_) budget_ += k.mapped;
    } else {
        exp_ = (uint8_t*) dmalloc(arena + 256, "the expert cache");
    }
    zero_vram(exp_, arena + 256);   // the slots' tails stay zero (kTail)
    // Which experts is by value; where they go is by layer, a layer's side by side in the experts' order.
    std::vector<Cand> taken;
    size_t room = arena;
    if (layer_complete_) {
        // A layer's place in the order is its total use over every one of its experts: the profile's counts, this
        // run's counts and the partner bonus, exactly what the per-expert fill ranks a single expert by.  A layer
        // is admitted whole; one that does not fit the room left is skipped, never partly filled.
        struct Rank {
            int il;
            double use;
        };
        std::vector<Rank> order;
        for (int il = 0; il < (int) layers_.size(); ++il) {
            const Layer& L = layers_[(size_t) il];
            if (!L.moe || L.slot_bytes == 0) continue;
            double use = 0.0;
            for (int e = 0; e < n_expert_; ++e) use += expert_rating(il, (size_t) il * n_expert_ + (size_t) e);
            order.push_back({il, use});
        }
        std::stable_sort(order.begin(), order.end(),
                         [](const Rank& a, const Rank& b) { return a.use != b.use ? a.use > b.use : a.il < b.il; });
        for (const Rank& r : order) {
            const size_t need = (size_t) n_expert_ * layers_[(size_t) r.il].slot_bytes;
            if (need > room) continue;   // a partially filled layer is not admitted
            room -= need;
            for (const Cand& c : cands)
                if (c.il == r.il) taken.push_back(c);
            if ((size_t) r.il < layer_whole_.size()) layer_whole_[(size_t) r.il] = 1;
        }
    } else {
        for (const Cand& c : cands) {
            if (c.bytes > room) continue;   // a smaller expert of another layer may still fit
            room -= c.bytes;
            taken.push_back(c);
        }
    }
    std::sort(taken.begin(), taken.end(),
              [](const Cand& a, const Cand& b) { return a.il != b.il ? a.il < b.il : a.e < b.e; });
    // The experts going to the card are read through the file cache in large
    // requests first. A copy straight from the mapping faults a page at a time
    // (0.36 GiB/s on the lab's NVMe, 12.6 s for 4.5 GiB); the same bytes read
    // in 32 MiB requests come several times faster, and the copy then finds
    // them in RAM. The pages are dropped once the upload has landed.
    if (warm_on_load_) {
        std::vector<std::pair<const uint8_t*, size_t>> card_spans;
        for (const Cand& c : taken) {
            const Layer& L = layers_[(size_t) c.il];
            expert_bytes(L, c.e, c.e + 1,
                         [&](const uint8_t* p, size_t n) { card_spans.emplace_back(p, n); });
        }
        size_t card_bytes = 0;
        for (const auto& s : card_spans) card_bytes += s.second;
        if (card_bytes > (size_t(64) << 20)) {
            std::fprintf(stderr, "hyper: load: reading %.1f GiB for the card\n", (double) card_bytes / (1 << 30));
            map_pages(card_spans, *gg_, map_quit_);
            for (const auto& s : card_spans) uploaded_.emplace_back(s);
        }
    }
    // The experts that do not go to VRAM are read once now, while the cache is
    // being uploaded: the NVMe and the PCIe bus work at the same time, and a
    // request after READY never waits on a cold file.
    for (const Cand& c : taken) {
        Layer& L = layers_[(size_t) c.il];
        uint8_t* s = exp_ + exp_at_;
        exp_at_ += c.bytes;
        const size_t e = (size_t) c.e;
        const uint8_t* g_src = L.exp_gate + e * L.gu_stride;
        const uint8_t* u_src = L.exp_up + e * L.u_stride;
        const uint8_t* d_src = L.exp_down + e * L.d_bytes;
        h2d(s, g_src, L.gu_bytes);
        h2d(s + L.gu_bytes, u_src, L.u_bytes);
        h2d(s + L.gu2(), d_src, L.d_bytes);
        // The card holds these bytes once the copy lands: their pages leave RAM after the sync below, so each
        // expert is resident once, on one side.  (Only at load: the drop loop that reads this list runs there.)
        if (warm_on_load_) {
            uploaded_.emplace_back(g_src, L.gu_bytes);
            uploaded_.emplace_back(u_src, L.u_bytes);
            uploaded_.emplace_back(d_src, L.d_bytes);
        }
        L.slot[e] = s;
        if (!age_.empty()) age_[(size_t) c.il * (size_t) n_expert_ + e] = 0;
        ++cached_;
    }
    // The RAM warm is started by load() once the card's set is final (mind_memory() may add experts), so it reads
    // only the experts the card does not hold: one model, split between VRAM and RAM, each expert once.
    if (full_bytes_ == 0) {
        full_bytes_ = arena;
        full_cached_ = cached_;
        // The one line at load that says what the sizing bought: the resident experts against every slot, whether
        // the KV is in VRAM or on the host, and the VRAM the expert cache was given.  Printed once, on the fill
        // load() makes; a resize between requests changes the numbers below but not this line.
        const int total = total_experts();
        const size_t given = (vmm_ ? arena_.mapped : arena) >> 20;
        const double percent = total > 0 ? 100.0 * (double) cached_ / (double) total : 0.0;
        std::fprintf(stderr,
                     "hyper: experts resident %d of %d (%.1f percent), KV in %s, VRAM given to experts %zu MiB\n",
                     cached_, total, percent, opt_.kv_host_mib > 0 ? "host" : "VRAM", given);
        if (layer_complete_) {
            // Which layers the arm made whole, so a run says how many router fences it should no longer pay.
            const int n_layers = cache_experts_ > 0 ? cache_experts_ / n_expert_ : 0;
            int whole = 0;
            char list[512];
            size_t at = 0;
            list[0] = '\0';
            for (int il = 0; il < (int) layer_whole_.size(); ++il) {
                if (!layer_whole_[(size_t) il]) continue;
                ++whole;
                if (at < sizeof list)
                    at += (size_t) std::snprintf(list + at, sizeof list - at, "%sL%d", at ? " " : "", il);
            }
            const size_t used_mib = std::min(given, exp_at_ >> 20);
            const size_t spare_mib = given - used_mib;
            std::fprintf(stderr,
                         "hyper: experts layer-complete: %d of %d layers whole (%s), %d experts, %zu MiB spare\n",
                         whole, n_layers, whole ? list : "none", whole * n_expert_, spare_mib);
        }
    }
    // HYPER_QWEN4_EXPERT_COMPLEMENT=1: pin the bytes of every expert the card does not hold, once, after the
    // resident slots above are final.  OFF by default: this module has no caller in the product path
    // (complement_blob() is never called) and it pins up to 6 GiB of RAM which is dead weight — it takes the PLE
    // table's file cache the 50-61 real misses need.  =1 is the A/B arm.
    const char* comp_arm = std::getenv("HYPER_QWEN4_EXPERT_COMPLEMENT");
    if (!complement_built_ && comp_arm && comp_arm[0] == '1' && comp_arm[1] == '\0') {
        complement_built_ = true;
        // The mapped shard's bytes of one expert, laid out as a slot: gate | up | down | zeroed tail.
        struct MappedSource final : hyper::qwen4::host::ComplementSource {
            const std::vector<Layer>* layers = nullptr;
            bool read(int il, int e, void* dst, std::size_t bytes, std::string& err) const override {
                const Layer& L = (*layers)[(std::size_t) il];
                const std::size_t used = (std::size_t) L.gu2() + L.d_bytes;
                if (bytes < used) {
                    err = "the slot is shorter than the expert";
                    return false;
                }
                std::uint8_t* const p = static_cast<std::uint8_t*>(dst);
                std::memcpy(p, L.exp_gate + (std::size_t) e * L.gu_stride, L.gu_bytes);
                std::memcpy(p + L.gu_bytes, L.exp_up + (std::size_t) e * L.u_stride, L.u_bytes);
                std::memcpy(p + L.gu2(), L.exp_down + (std::size_t) e * L.d_bytes, L.d_bytes);
                std::memset(p + used, 0, bytes - used);
                return true;
            }
        };
        std::vector<hyper::qwen4::host::LayerSpan> spans(layers_.size());
        std::vector<unsigned char> resident((std::size_t) layers_.size() * (std::size_t) n_expert_, 0);
        for (std::size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe || L.slot_bytes == 0) continue;
            spans[il].slot_bytes = (std::uint32_t) L.slot_bytes;
            spans[il].gu_bytes = (std::uint32_t) L.gu_bytes;
            spans[il].u_bytes = (std::uint32_t) L.u_bytes;
            spans[il].d_bytes = (std::uint32_t) L.d_bytes;
            for (int e = 0; e < n_expert_; ++e)
                if (L.slot[(std::size_t) e])
                    resident[(std::size_t) il * (std::size_t) n_expert_ + (std::size_t) e] = 1;
        }
        hyper::qwen4::host::ComplementParams cp;
        cp.layers = (int) layers_.size();
        cp.experts = n_expert_;
        cp.span = spans.data();
        cp.resident = resident.data();
        cp.ram_available = ram;   // the same free-RAM figure the reserve above used; 0 leaves the cap alone
        MappedSource src;
        src.layers = &layers_;
        (void) complement_.build(cp, src);   // its own line prints, pass or fallback
    }
}

const void* Engine::complement_blob(int layer, int expert) const { return complement_.blob(layer, expert); }

}  // namespace hyper
