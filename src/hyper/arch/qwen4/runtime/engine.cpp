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
#include "experts/stage_copy.hpp"
#include "experts/stage_plan.hpp"
#include "experts/moe_group.hpp"
#include "experts/qwen4_row_table.hpp"
#include "experts/brain/heat_map.hpp"

#include "vision/vision_registry.hpp"
#include "kernels/mmq.hpp"
#include "qwen4.hpp"
#include "model/qwen4_profile.hpp"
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

// One owner for the routed-expert count: the shape reader's ceiling (model/qwen4_layout.hpp) and the engine's
// fixed stack arrays are the same number.  H6 would make runtime.hpp's kMaxUsed that constant; that header is
// outside this change's file scope, so the tie is enforced here instead of raising either number silently.
static_assert(kMaxUsed == kQwen4MaxUsed, "runtime.hpp kMaxUsed must equal the shape reader's kQwen4MaxUsed");

namespace {

// A launch's tiles are as wide as the most rows one of its matrices has, up to 128, and every matrix in it
// computes whole tiles.  So a prompt batch's cached experts go by how many rows they have (moe_rows()): a launch
// for the experts of up to 32 rows, one for those of up to 128, and one for the experts with more.  Narrower
// widths saved less work than their launches cost.
constexpr int kClasses = qwen4::kGroupClasses;   // the tile classes of experts/moe_group.hpp
constexpr int kMaxStagedTiles = 8;   // the most size classes HYPER_STAGED_TILE_KINDS makes of the staged experts
// HYPER_SPLIT_MOE=1: the experts outside VRAM that one decode group stages to VRAM and computes on the card, beside
// the CPU's (moe()).  Bounded by the lane's buffers and by one add_scaled()'s rows.
constexpr int kSplitRows = 8;

// HYPER_MOE_TIME=1: a decode step's host time inside moe(), split into the launch lane and the rest, printed once a
// request.  It is a diagnostic only: unset, none of it runs (the flag is read once at start-up).
bool moe_time_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_MOE_TIME");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
std::atomic<long long> g_moe_launch_ns{0};
std::atomic<long long> g_moe_launches{0};
// HYPER_MOE_TIME=1: the router fence of one layer, summed for the request, so the line names the layers that wait.
// Nothing touches it unless that flag was set at start-up.
std::atomic<long long> g_fence_ns[128];

// Engine::expert_rating() (EXPERT-RATING.md): R = hot + kRatingUsed * used + kRatingPartner * partner.  hot leads
// (weight 1, implicit), used corrects (0.40), and a partner of a hot expert adds up to 0.25.  An outside expert wins a
// slot when its R beats the resident's by kRatingMargin; a resident in the top kRatingGuardTop of used for its layer
// must be beaten by kRatingGuard more, so one burst does not evict a workhorse.
constexpr double kRatingUsed = 0.40;
constexpr double kRatingPartner = 0.25;
constexpr double kRatingMargin = 1.25;
constexpr double kRatingGuard = 1.15;
constexpr double kRatingGuardTop = 0.10;   // the resident's used share must be under this to be unprotected
// Engine::follow()'s fade-driven re-rank: how often it looks (written tokens) and at most how many pairs it moves a
// call.  A half-life is 128 to 2048 tokens (kHalfMin/kHalfMax), so the old once-a-half-life cadence left a newly hot
// expert outside the card for tens of seconds.  64 tokens is a few seconds of an answer at 30 t/s.
constexpr int kReRankEvery = 64;
constexpr int kReRankMax = 8;
// The live Heat Map's feed: one file a kLiveEvery written tokens (a few seconds), never on the critical path of a
// token - follow() writes it after the cache work, and it never throws.
constexpr int kLiveEvery = 256;
// The profile's hot term is a uint16 scaled by kHotScale; hot above 65535/16 saturates.
constexpr double kHotScale = 16.0;
// The profile's two wall-clock half-lives, in seconds: hot resumes the last task, used ages out slowly.
constexpr double kHotHalfLife = 30.0 * 60.0;
constexpr double kUsedHalfLife = 7.0 * 24.0 * 3600.0;
// Engine::adapt_half(): the decay half-life's range, in written tokens.
constexpr int kHalfMin = 128, kHalfMax = 2048;
// age_ saturates here (it is a uint16_t).
constexpr int kAgeCap = 60000;

// The env flag, read once, as HYPER_FATTN_Q4 is.  Unset or any value but 1: the path without the lane.
bool split_moe_env() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_SPLIT_MOE");
        return v && std::atoi(v) == 1;
    }();
    return on;
}

int tile_class(int rows) { return qwen4::group_class(rows); }

// A container's CPU quota is not in the affinity mask: a 25-CPU pod on a 208-thread host shows 208.
// `quota` is set when there is one.
int usable_cpus(bool* quota_set = nullptr) {
    long long n = (long long) std::thread::hardware_concurrency();
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) n = CPU_COUNT(&set);
    long long quota = -1, period = 0;
    if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {   // "max 100000" when there is no quota
        if (std::fscanf(f, "%lld %lld", &quota, &period) != 2) quota = -1;
        std::fclose(f);
    } else if (FILE* q = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r")) {
        if (std::fscanf(q, "%lld", &quota) != 1) quota = -1;
        std::fclose(q);
        if (FILE* p = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r")) {
            if (std::fscanf(p, "%lld", &period) != 1) period = 0;
            std::fclose(p);
        }
    }
    if (quota > 0 && period > 0) {
        n = std::min(n, std::max(1LL, quota / period));
        if (quota_set) *quota_set = true;
    }
#else
    // A pin is an operator's reservation, the same way a container quota is: the CPUs this process may use are the
    // ones to count, not the machine's.  Process Lasso on the reference rig pins the engine to 6 of 16 logical
    // processors; without this the default would start 11 threads on 6 and every layer would wait for a thread that
    // shares its CPU.  An unpinned process keeps the machine's count.
    DWORD_PTR allowed = 0, system = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system) && allowed != 0 && allowed != system) {
        int used = 0;
        for (DWORD_PTR m = allowed; m != 0; m &= m - 1) ++used;
        if (used > 0) {
            n = used;
            if (quota_set) *quota_set = true;
        }
    }
#endif
    return (int) std::max(n, 1LL);
}

// The CPU threads when --threads names none: 70% of the usable CPUs, so that the PC's other programs keep the
// rest.  With a thread for every CPU the CPU was 90 to 94% busy while an answer was written, on 16 cores of a
// Xeon beside a card held to 8 GB; 22 threads of 32 left it 66% busy, wrote as fast, and 19 to 23% faster
// beside another program's load on 8 CPUs, since a layer waits for its slowest thread and a thread that has to
// share its CPU is the slowest.  A container with a CPU quota keeps them all: that is a server with no desktop
// to leave CPU to, and a recorded model's CPU experts there take 15 ms a token with 18 threads where 12.8 with 24.
int default_threads() {
    bool quota = false;
    const int n = usable_cpus(&quota);
    return quota ? n : std::max(1, (n * 7 + 5) / 10);
}

// On a machine with several NUMA nodes the file cache's pages are on the node whose CPU read them first, and the
// CPU reads the experts at the speed of memory: from the other node that is slower (29.4 against 22.5 ms of CPU
// experts a token on a two-socket Xeon).  `spans` are the experts in the mapped files.  When most of their pages
// are on one node, and the process may use `threads` CPUs of it, this thread is kept on that node's CPUs, and so
// are the threads it starts from then on.  Returns the node, or -1 when nothing was changed.
int stay_near(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const std::vector<std::string>& files,
              int threads, double& share) {
#ifdef __linux__
    if (access("/sys/devices/system/node/node1", F_OK) != 0) return -1;   // one node
    // A page shows in numa_maps once it is mapped: touch a few thousand, spread over the experts.
    size_t total = 0;
    for (const auto& s : spans) total += s.second;
    const size_t step = std::max<size_t>(total / 4096, 4096);
    volatile uint8_t seen = 0;
    for (const auto& s : spans)
        for (size_t at = 0; at < s.second; at += step) seen = (uint8_t) (seen + s.first[at]);

    std::vector<std::string> real;
    for (const std::string& f : files)
        if (char* r = realpath(f.c_str(), nullptr)) {
            real.emplace_back(r);
            std::free(r);
        }
    std::vector<long long> pages;   // per node, of the model's files
    if (FILE* f = std::fopen("/proc/self/numa_maps", "r")) {
        char* line = nullptr;
        size_t cap = 0;
        while (getline(&line, &cap, f) > 0) {
            const char* file = std::strstr(line, " file=");
            if (!file) continue;
            file += 6;
            const size_t len = std::strcspn(file, " \n");
            bool ours = false;
            for (const std::string& r : real) ours = ours || (r.size() == len && r.compare(0, len, file, len) == 0);
            for (const char* p = file + len; ours && (p = std::strstr(p, " N")) != nullptr; ++p) {
                int node = 0;
                long long n = 0;
                if (std::sscanf(p, " N%d=%lld", &node, &n) != 2 || node < 0 || node > 1023) continue;
                if ((size_t) node >= pages.size()) pages.resize((size_t) node + 1, 0);
                pages[(size_t) node] += n;
            }
        }
        std::free(line);
        std::fclose(f);
    }
    long long all = 0;
    for (long long n : pages) all += n;
    if (all == 0) return -1;
    const int best = (int) (std::max_element(pages.begin(), pages.end()) - pages.begin());
    share = (double) pages[(size_t) best] / (double) all;
    if (share < 0.6) return -1;   // split between the nodes: one is as good as another

    cpu_set_t may, node;
    CPU_ZERO(&node);
    const std::string list = "/sys/devices/system/node/node" + std::to_string(best) + "/cpulist";
    if (FILE* f = std::fopen(list.c_str(), "r")) {   // "52-103,156-207"
        int a = 0, b = 0;
        while (std::fscanf(f, "%d", &a) == 1) {
            b = a;
            int c = std::fgetc(f);
            if (c == '-' && std::fscanf(f, "%d", &b) == 1) c = std::fgetc(f);
            for (int i = a; i <= b && i < CPU_SETSIZE; ++i) CPU_SET(i, &node);
            if (c != ',') break;
        }
        std::fclose(f);
    }
    if (sched_getaffinity(0, sizeof(may), &may) != 0) return -1;
    CPU_AND(&node, &node, &may);
    if (CPU_COUNT(&node) < threads || sched_setaffinity(0, sizeof(node), &node) != 0) return -1;
    return best;
#else
    (void) spans, (void) files, (void) threads, (void) share;
    return -1;
#endif
}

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

// The bytes that go to the card, read once through the file cache in large
// requests before the copy: a copy straight from the mapping faults a page at a
// time (0.36 GiB/s measured on the lab's NVMe).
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

// The whole pages of a span of the mapped files leave this process's memory, for what the card has a copy of and
// the CPU does not read.  The file cache keeps them (the standby list on Windows, the page cache on Linux): the
// machine counts them as available and takes them for whatever needs memory, and a read that comes after finds
// them there without the disk.  After a 32K prompt on the laptop the engine held all 15.9 GiB of the file,
// 4.2 GiB of it dense weights and experts the card had; with those dropped, the 11.7 GiB of experts the CPU reads.
size_t page_bytes() {
    static const size_t page = [] {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
#else
        return (size_t) sysconf(_SC_PAGESIZE);
#endif
    }();
    return page;
}

void drop_pages(const uint8_t* p, size_t n) {
    const size_t page = page_bytes();
    const uintptr_t a = ((uintptr_t) p + page - 1) / page * page, b = ((uintptr_t) p + n) / page * page;
    if (!p || b <= a) return;
#ifdef _WIN32
    VirtualUnlock((void*) a, b - a);   // pages that are not locked leave the working set (and it returns FALSE)
#else
    madvise((void*) a, b - a, MADV_DONTNEED);   // a private mapping that is never written reads the file again
#endif
}

// What the load's one privilege raise found.  VirtualLock can lock only what the working-set minimum leaves room
// for, and the minimum is bounded by the process quota: SeIncreaseQuotaPrivilege lifts that bound, and an
// ordinary user's token does not hold it (it is absent from the token, not merely disabled), so a non-elevated
// engine cannot raise its quota above the default.  SeLockMemoryPrivilege covers pages backed by the pagefile;
// the mapped experts do not need it, but enabling it costs nothing.  Both are reported, never assumed.
struct HoldPrivileges {
    bool quota = false;              // SeIncreaseQuotaPrivilege is now enabled in this token
    bool lockmem = false;            // SeLockMemoryPrivilege is now enabled in this token
    unsigned long quota_error = 0;   // why it was not: ERROR_NOT_ALL_ASSIGNED when the token does not hold it
};

#ifdef _WIN32
static bool enable_privilege(const wchar_t* name, unsigned long& err) {
    err = 0;
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) {
        err = GetLastError();
        return false;
    }
    LUID luid{};
    bool ok = false;
    if (!LookupPrivilegeValueW(nullptr, name, &luid)) {
        err = GetLastError();
    } else {
        TOKEN_PRIVILEGES tp{};
        tp.PrivilegeCount = 1;
        tp.Privileges[0].Luid = luid;
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        // AdjustTokenPrivileges returns TRUE even when it assigned nothing; ERROR_NOT_ALL_ASSIGNED (1300) in
        // GetLastError is the only sign that the token does not hold the privilege at all.  Check it.
        if (!AdjustTokenPrivileges(tok, FALSE, &tp, sizeof tp, nullptr, nullptr)) {
            err = GetLastError();
        } else {
            err = GetLastError();
            ok = err == ERROR_SUCCESS;
        }
    }
    CloseHandle(tok);
    return ok;
}
#endif

// The one privilege raise this file needs, done once, with its outcome kept for the caller.  Linux needs nothing
// here; mlock() is bounded by `ulimit -l` and the caller says so.  A denied quota privilege is said once, here,
// because a second load in the same process is not a thing and a per-expert print would flood the log.
[[maybe_unused]] static const HoldPrivileges& enable_hold_privileges() {
    static const HoldPrivileges got = [] {
        HoldPrivileges r;
#ifdef _WIN32
        r.quota = enable_privilege(L"SeIncreaseQuotaPrivilege", r.quota_error);
        unsigned long lock_err = 0;
        r.lockmem = enable_privilege(L"SeLockMemoryPrivilege", lock_err);
        (void) lock_err;
        if (!r.quota)
            std::fprintf(stderr,
                         "hyper: SeIncreaseQuotaPrivilege is not in this token (error %lu); raising the "
                         "working-set minimum past the process quota needs an elevated start, so the RAM hold "
                         "asks for the same bytes anyway and reports what the system allows\n",
                         r.quota_error);
#endif
        return r;
    }();
    return got;
}

// Options::lock_experts: a span's pages locked into RAM, where the file cache cannot hand them to another program,
// reading in the ones it had already dropped; false when the system refuses (Linux past `ulimit -l`, Windows past
// the working-set minimum lock_outside() raised).  Unlocking takes the span's whole pages only: one it shares with
// a neighbour stays as the neighbour has it.
bool lock_pages(const uint8_t* p, size_t n, bool lock) {
    if (lock) {
#ifdef _WIN32
        return VirtualLock((void*) p, n) != 0;
#else
        return mlock(p, n) == 0;
#endif
    }
    const size_t page = page_bytes();
    const uintptr_t a = ((uintptr_t) p + page - 1) / page * page, b = ((uintptr_t) p + n) / page * page;
    if (b <= a) return true;
#ifdef _WIN32
    return VirtualUnlock((void*) a, b - a) != 0;
#else
    return munlock((void*) a, b - a) == 0;
#endif
}

// cuBLAS's libraries: loaded at start, they stayed in the working set after that (135 MiB on the laptop, 68 MiB
// under Linux), though a request runs little of them.  Their pages leave it as drop_pages()'s do, and what a
// request runs comes back from the file cache.  Not the engine's own image: under Linux its code went to the disk
// with MADV_PAGEOUT and came back from it on the next request, 4 ms of a short prompt's 85.
void drop_images() {
#ifdef _WIN32
    const HANDLE self = GetCurrentProcess();
    HMODULE mods[1024];
    DWORD got = 0;
    if (!EnumProcessModules(self, mods, sizeof mods, &got)) return;
    for (DWORD i = 0; i < std::min<DWORD>(got / sizeof(HMODULE), 1024); ++i) {
        char name[MAX_PATH];
        if (!GetModuleBaseNameA(self, mods[i], name, sizeof name) || _strnicmp(name, "cublas", 6) != 0) continue;
        MODULEINFO mi{};
        if (!GetModuleInformation(self, mods[i], &mi, sizeof mi)) continue;
        const uint8_t* p = (const uint8_t*) mi.lpBaseOfDll;
        const uint8_t* end = p + mi.SizeOfImage;
        MEMORY_BASIC_INFORMATION r;
        while (p < end && VirtualQuery(p, &r, sizeof r) == sizeof r) {   // one call a region: they differ in rights
            if (r.State == MEM_COMMIT) VirtualUnlock(r.BaseAddress, r.RegionSize);
            p = (const uint8_t*) r.BaseAddress + r.RegionSize;
        }
    }
#else
    // Their code only: it is never written, so MADV_DONTNEED leaves it in the file cache.  Their other read-only
    // pages may be relocated private copies, which MADV_DONTNEED would throw away.
    FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) return;
    char line[4352];
    while (std::fgets(line, sizeof line, f)) {
        unsigned long a = 0, b = 0;
        char rights[8] = {};
        if (std::sscanf(line, "%lx-%lx %7s", &a, &b, rights) == 3 && std::strcmp(rights, "r-xp") == 0 &&
            std::strstr(line, "/libcublas"))
            madvise((void*) a, b - a, MADV_DONTNEED);
    }
    std::fclose(f);
#endif
}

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

// A small SHA-256, for the profile's model sample (format 2).  Public-domain style: 64-byte blocks, big-endian words.
struct Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu,
                     0x5be0cd19u};
    uint8_t buf[64] = {};
    size_t n = 0;            // bytes in buf
    uint64_t total = 0;      // bytes fed
    static uint32_t rol(uint32_t x, int k) { return (x << k) | (x >> (32 - k)); }
    static uint32_t be(const uint8_t* p) {
        return ((uint32_t) p[0] << 24) | ((uint32_t) p[1] << 16) | ((uint32_t) p[2] << 8) | p[3];
    }
    void block(const uint8_t* p) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = be(p + 4 * i);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rol(w[i - 15], 7) ^ rol(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rol(w[i - 2], 17) ^ rol(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rol(e, 6) ^ rol(e, 11) ^ rol(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rol(a, 2) ^ rol(a, 13) ^ rol(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + mj;
            hh = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
    }
    void add(const uint8_t* p, size_t len) {
        total += len;
        while (len > 0) {
            const size_t m = std::min(len, sizeof buf - n);
            std::memcpy(buf + n, p, m);
            n += m, p += m, len -= m;
            if (n == sizeof buf) block(buf), n = 0;
        }
    }
    void add(const char* s) { add((const uint8_t*) s, std::strlen(s)); }
    std::string hex() {
        const uint64_t bits = total * 8;
        const uint8_t one = 0x80, zero = 0;
        add(&one, 1);
        while (n != 56) add(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = (uint8_t) (bits >> (56 - 8 * i));
        add(len, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", (unsigned) h[i]);
        return std::string(out, 64);
    }
};

// The sample in a format 2 header: sha256 of the model's byte count and three 4 MiB windows, the first, the middle
// and the last, read from the mapped files' views (which are the model's bytes, in order).  About 12 MiB read.
std::string model_sample(const std::vector<std::pair<const uint8_t*, size_t>>& views, uint64_t bytes) {
    Sha256 sha;
    sha.add(std::to_string(bytes).c_str());
    constexpr size_t kWin = size_t(4) << 20;
    const auto feed = [&](uint64_t off, size_t len) {
        for (const auto& [base, size] : views) {
            if (!base) continue;
            if (off >= size) {
                off -= size;
                continue;
            }
            const size_t take = (size_t) std::min<uint64_t>(len, size - off);
            sha.add(base + off, take);
            len -= take;
            off = 0;
            if (len == 0) return;
        }
    };
    if (bytes > 0) {
        feed(0, (size_t) std::min<uint64_t>(kWin, bytes));
        if (bytes > 2 * kWin) feed(bytes / 2 - kWin / 2, kWin);
        if (bytes > kWin) feed(bytes - kWin, (size_t) std::min<uint64_t>(kWin, bytes));
    }
    return sha.hex();
}

// The heat map's file is the profile's, with this suffix, in the lab's pack folder beside it (never the repo).  A
// full map is about 650 KiB; a file past this is not one, and the read refuses it rather than grow a string.
constexpr size_t kHeatTextCap = size_t(4) << 20;

// The policy's four resident states, as the heat file's five: a staged resident is a prediction (P), a warm one the
// buffer (B), a hot one working (W), and a cold one is out (0).  Corpus (4) is sustained use across re-ranks and is
// never claimed from one snapshot, so this writer never emits it; a brain that earns it writes it later.
unsigned char heat_tier(hyper::core::Residency r) {
    switch (r) {
        case hyper::core::Residency::cold: return 0;
        case hyper::core::Residency::stage: return 1;
        case hyper::core::Residency::warm: return 2;
        case hyper::core::Residency::hot: return 3;
    }
    return 0;
}

// A format 2 profile's identity and its records.  get/read are separate: the identity is checked before any record is
// used, so a mismatched file never seeds the cache.
struct ProfileId {
    uint64_t bytes = 0;
    std::string arch;
    int layer = 0, expert = 0, routed = 0;
    std::string sample;
};

// Lines of "layer expert count".  A missing file is not an error: the first run writes it.
void read_profile(const std::string& path, int n_layer, int n_expert, std::vector<int64_t>& out) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return;
    out.assign((size_t) n_layer * n_expert, 0);
    int il = 0, e = 0;
    long long n = 0;
    while (std::fscanf(f, "%d %d %lld", &il, &e, &n) == 3)
        if (il >= 0 && il < n_layer && e >= 0 && e < n_expert && n > 0) out[(size_t) il * n_expert + e] = n;
    std::fclose(f);
}

// Trim a line's CR and LF.
std::string trim_line(char* line) {
    size_t n = std::strlen(line);
    while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
    return std::string(line);
}

// Reads a format 2 profile.  Returns true when the file is version 2 (whether or not its identity matched); false when
// it is absent or version 1, which read_profile() then reads.  A matched file fills `prior` with used decayed by
// kUsedHalfLife and `recent` with hot decayed by kHotHalfLife, both by the elapsed wall time since `saved`.  A record
// with no hot field reads hot 0; unknown lines are skipped.
bool read_profile2(const std::string& path, const ProfileId& want, int n_layer, int n_expert,
                   std::vector<int64_t>& prior, std::vector<float>& recent, bool& match, int64_t& saved,
                   ProfileId& seen, bool& records_ok) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return false;
    char line[512];
    if (!std::fgets(line, sizeof line, f)) {
        std::fclose(f);
        return false;
    }
    const std::string first = trim_line(line);
    // Not a format-2 file at all: the old "layer expert count" format (or junk), which read_profile() reads.
    if (first.rfind("hyper-expert-profile", 0) != 0) {
        std::fclose(f);
        return false;
    }
    // A format this build does not know: never read its fields as version 1's.
    if (first != "hyper-expert-profile 2") {
        std::fclose(f);
        match = false;
        records_ok = false;
        seen = ProfileId{};
        return true;
    }
    ProfileId got;
    bool records = false;
    while (std::fgets(line, sizeof line, f)) {
        const std::string s = trim_line(line);
        if (s.rfind("model-bytes ", 0) == 0) got.bytes = std::strtoull(s.c_str() + 12, nullptr, 10);
        else if (s.rfind("model-arch ", 0) == 0) got.arch = s.substr(11);
        else if (s.rfind("model-layer ", 0) == 0) got.layer = std::atoi(s.c_str() + 12);
        else if (s.rfind("model-expert ", 0) == 0) got.expert = std::atoi(s.c_str() + 13);
        else if (s.rfind("model-routed ", 0) == 0) got.routed = std::atoi(s.c_str() + 13);
        else if (s.rfind("model-sample ", 0) == 0) got.sample = s.substr(13);
        else if (s.rfind("saved ", 0) == 0) saved = std::strtoll(s.c_str() + 6, nullptr, 10);
        else if (s == "layer expert used hot") {
            records = true;
            break;
        }
    }
    seen = got;
    records_ok = records;
    match = records && got.bytes == want.bytes && got.arch == want.arch && got.layer == want.layer &&
            got.expert == want.expert && got.routed == want.routed && got.sample == want.sample;
    if (!match) {
        std::fclose(f);
        return true;   // version 2, but not this model: never seed from it
    }
    prior.assign((size_t) n_layer * n_expert, 0);
    recent.assign((size_t) n_layer * n_expert, 0.f);
    const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const double elapsed = saved > 0 && now > saved ? (double) (now - saved) : 0.0;
    const double used_keep = std::exp2(-elapsed / kUsedHalfLife);
    const double hot_keep = std::exp2(-elapsed / kHotHalfLife);
    int il = 0, e = 0;
    unsigned long long used = 0;
    unsigned hot = 0;
    while (std::fgets(line, sizeof line, f)) {
        const int n = std::sscanf(line, "%d %d %llu %u", &il, &e, &used, &hot);
        if (n < 3) continue;
        if (il < 0 || il >= n_layer || e < 0 || e >= n_expert) continue;
        const size_t i = (size_t) il * n_expert + (size_t) e;
        // an untrusted file: a wrapped or absurd count is clamped, never allowed to overflow the rounding
        const double u = std::min((double) used * used_keep, 4294967295.0);
        prior[i] = (int64_t) std::llround(std::max(0.0, u));
        if (n >= 4) recent[i] = (float) ((double) hot / kHotScale * hot_keep);
        hot = 0;   // a 3-field record's hot reads 0
    }
    std::fclose(f);
    return true;
}

void cu_ck(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    throw std::runtime_error(std::string(what) + ": " + (s ? s : "a CUDA driver error"));
}

size_t up_to(size_t n, size_t grain) { return (n + grain - 1) / grain * grain; }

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

// The first layer of each card's share of n_layer layers, for Options::layer_split on `cards` cards; empty: no
// split.  "auto" shares the layers' bytes out by each card's free VRAM, less what every card's engine takes beside
// its layers and, on the last card, the output and the draft block.  Then every card caches about the same share
// of its layers' experts, which is where a byte of VRAM on one is worth as much as on another.
std::vector<int> layer_starts(const std::string& split, const Shards& file, int n_layer, int cards) {
    if (split.empty() || cards < 2) return {};
    std::vector<int> starts{0};
    if (split != "auto") {
        for (size_t at = 0; at < split.size();) {
            const size_t comma = std::min(split.find(',', at), split.size());
            const std::string s = split.substr(at, comma - at);
            char* end = nullptr;
            const long v = std::strtol(s.c_str(), &end, 10);
            // the last card keeps two layers at least: a draft model reads the last two layers' caches
            if (s.empty() || *end || v <= starts.back() || v > n_layer - 2)
                throw std::runtime_error("--layer-split " + split + ": the first layer of each later card, rising, "
                                         "between 1 and " + std::to_string(n_layer - 2) + " (\"auto\" shares them "
                                         "out by each card's free VRAM)");
            starts.push_back((int) v);
            at = comma + 1;
        }
        if ((int) starts.size() > cards)
            throw std::runtime_error("--layer-split " + split + " is for " + std::to_string(starts.size()) +
                                     " cards; this process sees " + std::to_string(cards));
        return starts;
    }
    if (n_layer < 2 * cards) throw std::runtime_error("the model has too few layers to split them on " + std::to_string(cards) + " cards");
    std::vector<double> before((size_t) n_layer + 1, 0.0);   // the bytes of the layers before each one
    double head = 0;
    file.each([&](const TensorInfo& t) {
        int il = -1;
        if (std::sscanf(t.name.c_str(), "blk.%d.", &il) == 1 && il >= 0 && il < n_layer)
            before[(size_t) il + 1] += (double) file.payload(t);
        else if (il >= n_layer || t.name == "output.weight")   // the draft block, the output
            head += (double) file.payload(t);
    });
    if (!file.find("output.weight") && file.find("token_embd.weight"))   // the output is the token table
        head += (double) file.payload(*file.find("token_embd.weight"));
    for (int il = 0; il < n_layer; ++il) before[(size_t) il + 1] += before[(size_t) il];
    constexpr double kBeside = 1.5 * double(1ull << 30);   // scratch, the staging buffer and the reserve, about
    std::vector<double> room((size_t) cards);
    double all_room = 0;
    for (int d = 0; d < cards; ++d) {
        size_t free_b = 0, total_b = 0;
        ck(cudaSetDevice(d), "cudaSetDevice");
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        room[(size_t) d] = std::max((double) free_b - kBeside - (d == cards - 1 ? head : 0.0), double(1ull << 28));
        all_room += room[(size_t) d];
    }
    double share = 0;
    for (int d = 1; d < cards; ++d) {
        share += room[(size_t) d - 1] / all_room;
        int il = starts.back() + 1;   // card d starts where the layers before it pass the cards before it's share
        while (il < n_layer - 2 * (cards - d) && before[(size_t) il] < share * before[(size_t) n_layer]) ++il;
        starts.push_back(il);
    }
    return starts;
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

Engine::Engine() = default;

Engine::~Engine() {
    next_.reset();
    OnCard here(device_, split_);
    map_quit_.store(true);
    if (warm_thread_.joinable()) warm_thread_.join();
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
    for (void* p : host_allocs_) cudaFreeHost(p);
    for (void* e : {ev_stage_[0], ev_stage_[1], ev_ahead_, ev_free_, ev_in_[0], ev_in_[1], ev_out_[0], ev_out_[1],
                    ev_hr_, ev_split_})
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : swap_pin_ev_)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : ev_row_)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (int j = 0; j < n_swap_; ++j)
        if (swap_[(size_t) j].done) cudaEventDestroy(swap_[(size_t) j].done);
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

// What hmalloc() gave, given back.  Null is nothing.
void Engine::hfree(void* p) {
    if (!p) return;
    host_allocs_.erase(std::find(host_allocs_.begin(), host_allocs_.end(), p));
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

// A container whose memory is not much more than the model's files.  The file cache cannot hold them beside
// the engine, so an answer reads experts from the disk: on a pod with 80 GiB and two RTX 3080s, a recorded model's
// 79 GB file wrote at 6 tokens/s where 20.  And the pod ended the engine with SIGKILL in half of its long reads,
// within 2% of the limit, with no OOM kill counted by the kernel.  Said once at load; the remedy is RAM.
void Engine::mind_memory() {
#ifdef __linux__
    if (split_ && lo_ > 0) return;   // the first card's engine says it for all of them
    static const char* const files[] = {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"};
    unsigned long long limit = 0;
    for (const char* path : files) {
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        if (std::fscanf(f, "%llu", &limit) != 1) limit = 0;   // "max" when there is none
        std::fclose(f);
        break;
    }
    if (limit == 0 || limit >= (1ULL << 50)) return;   // none, or one beyond any machine's RAM
    const uint64_t file = gg_->bytes() + (dg_ ? dg_->bytes() : 0);
    if (file + (8ULL << 30) <= limit) return;   // the engine and the rest of the container take a few GiB
    std::fprintf(stderr, "hyper: the model's files are %.1f GiB and the container has %.1f GiB: the file "
                         "cache cannot hold them beside the engine, so answers will read experts from the disk, "
                         "and the container may end the engine\n",
                 (double) file / (1 << 30), (double) limit / (1 << 30));
#endif
}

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
    cudaDeviceProp p{};
    uint64_t budget = 0, usage = 0;
    std::string why;
    if (cudaGetDeviceProperties(&p, device_) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!hyper::platform::gpu_local_memory_budget(p.luid, budget, usage, why)) return false;
    const size_t step = size_t(256) << 20;
    for (;;) {
        if (!hyper::platform::gpu_local_memory_budget(p.luid, budget, usage, why)) break;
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

// ROCm on Linux maps a piece through amdgpu's GEM_VA call (the handle's dmabuf, imported into the render node and
// given its address there), which queues the page-table update and returns.  A graphics job waits for that update
// when it is submitted; a kernel launched from a user-mode queue waits for nothing.  Where amdgpu writes a compute
// VM's page tables with SDMA jobs and not from the CPU - a card whose BAR does not cover its VRAM, so a PC without
// Resizable BAR (amdgpu's vm_update_mode) - the kernel that touches the piece next can run before its pages are
// there: "Memory Fault Error ... kernel: __amd_rocclr_fillBufferAligned", and "an illegal memory access" from every
// call after it.
//
// An ordinary allocation is mapped by KFD's own call, which waits for its page-table job, queued behind the VM's
// earlier ones, and then flushes the TLB.  One made and freed here is the wait, for as long as the kernel takes.  It
// has to reach the kernel: 4 MiB does, 64 KiB came out of a block ROCm already held and waited for nothing.  A card
// with no VRAM left for it gets 20 ms.  HYPER_VMM_SETTLE=0 leaves the wait out, to see the fault.
void Engine::vmm_settle() {
#ifdef HYPER_VMM_MAP_SETTLES
    static const bool off = [] {
        const char* v = std::getenv("HYPER_VMM_SETTLE");
        return v && v[0] == '0';
    }();
    if (off) return;
    OnCard here(device_, split_);
    void* p = nullptr;
    if (cudaMalloc(&p, size_t(4) << 20) == cudaSuccess) {
        ck(cudaFree(p), "waiting for a VRAM mapping");
    } else {
        (void) cudaGetLastError();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
#endif
}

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
        vmm_settle();   // on Linux ROCm the piece's pages are there once this returns, not before
        // A handle the pool kept holds what its last map left in it, expert bytes or old rows, where a created one
        // comes zeroed from the system.  Rows nothing has written yet are read by the kernels' tiles (the causal mask
        // does not stop a NaN from them), so a piece is zeroed as it is mapped.  Not the staging buffer: its uploads
        // run on another stream, and everything it holds is written before it is read.
        if (pool_on_ && &m != &stage_map_) zero_vram((void*) at, n);
    }
}

// Gives back the pieces of m that lie past its first `bytes`.  The card must be done with them.
void Engine::vmm_unmap(Mapped& m, size_t bytes) {
    const size_t had = m.mapped;
    while (!m.pieces.empty() && m.mapped - m.pieces.back().second >= bytes) {
        const auto [h, n] = m.pieces.back();
        m.mapped -= n;
        m.pieces.pop_back();
        cu_ck(cuMemUnmap(m.base + m.mapped, n), "unmapping VRAM");
        if (pool_on_) vpool_.push_back(h);   // kept: the next map of any region takes it
        else cu_ck(cuMemRelease(h), "unmapping VRAM");
    }
    if (pool_on_) return;   // nothing went back to the card, so there are no addresses to free for it either
#ifdef HYPER_VMM_RELEASE_WITH_ADDRESSES
    // On ROCm the released pieces stay the process's while their addresses are reserved (an RX 9070 XT: 320 MiB
    // unmapped and released, 32 MiB more free; the addresses freed, all of it).  The kept pieces leave their
    // addresses, which are freed and reserved again where they were, and come back with their bytes.  Once the first
    // has left, the slots, the recorded launches and m point at VRAM that is not there: a step that fails from
    // there on ends the engine (the server starts it again for the next request) rather than reading that VRAM.
    if (m.mapped == had || !m.base) return;
    const auto must = [](CUresult r, const char* what) {
        if (r == CUDA_SUCCESS) return;
        const char* s = nullptr;
        (void) cuGetErrorString(r, &s);
        std::fprintf(stderr, "hyper: %s while giving VRAM back: %s; the caches are no longer mapped, so the "
                             "engine stops\n", what, s ? s : "unknown error");
        std::abort();
    };
    for (size_t at = m.mapped, i = m.pieces.size(); i > 0; --i) {
        at -= m.pieces[i - 1].second;
        must(cuMemUnmap(m.base + at, m.pieces[i - 1].second), "unmapping the kept VRAM");
    }
    size_t free_b = 0, total_b = 0;
    (void) cudaMemGetInfo(&free_b, &total_b);
    const CUdeviceptr was = m.base;
    must(cuMemAddressFree(m.base, m.reserved), "freeing the addresses");
    CUdeviceptr p = 0;
    must(cuMemAddressReserve(&p, m.reserved, 0, was, 0), "reserving the addresses again");
    if (p != was) {   // the slots and the recorded launches point into the old addresses
        std::fprintf(stderr, "hyper: the VRAM addresses could not be reserved again where they were, so the "
                             "engine stops\n");
        std::abort();
    }
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device_;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    size_t at = 0;
    for (const auto& [h, n] : m.pieces) {
        must(cuMemMap(m.base + at, n, 0, h, 0), "mapping VRAM again");
        must(cuMemSetAccess(m.base + at, n, &access, 1), "mapping VRAM again");
        at += n;
    }
    vmm_settle();   // the slots and the recorded launches point into these pieces: nothing may run before they are back
    // amdgpu counts the VRAM as free 2 to 5 ms later: a reading before that (mind_vram()'s log line, cover()) is
    // short by what was given back.  At most 100 ms, as another program may take VRAM meanwhile.
    const size_t back = (had - m.mapped) / 8 * 7, want = free_b + back;
    for (int i = 0; i < 100 && free_b < want; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        (void) cudaMemGetInfo(&free_b, &total_b);
    }
#else
    (void) had;
#endif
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
}

// Sequence s's members in place of the ones park_bound() put away, and the architecture's pointers into its
// buffers: alloc_caches() again, handed the buffers it was given for s in the order it asked for them.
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

// Every expert on its way into the cache arrives and takes its slot.
void Engine::settle_swaps() {
    if (n_swap_ == 0) return;
    const auto failed = [&] {
        std::lock_guard<std::mutex> l(swap_m_);
        return !swap_error_.empty();
    };
    for (int j = 0; j < n_swap_; ++j)
        while (swap_[(size_t) j].at.load() == Swap::kAsked && !failed()) std::this_thread::yield();
    if (failed()) throw std::runtime_error("expert upload: " + swap_error_);
    ck(cudaStreamSynchronize(cs(swap_st_)), "expert upload");
    // R04: under the prefetch switch the copies are on their own streams; they are part of "every expert on its
    // way has arrived" too, so a shrink or a resize never unmaps a slot a copy is still writing.
    if (prefetch_on_)
        for (int k = 0; k < prefetch_slots_; ++k) ck(cudaStreamSynchronize(cs(prefetch_st_[k])), "expert upload");
    follow(0);
}

// The expert cache gives up `bytes` or a little more from its end, and loads nothing again: the experts whose
// slots lie there and that were used more than cached ones before the cut take those ones' slots, as follow()
// ranks them, and the others leave the cache.
void Engine::shrink_cache(size_t bytes) {
    // HYPER_FREEZE_EXPERTS: a frozen answer reads a cache that never changes.  shrink_cache() would move
    // experts between slots mid-answer (cover() calls it when the attention caches grow, and mind_vram() when
    // another program takes VRAM), which is exactly the change the freeze is there to keep out.  A frozen
    // answer's cache is the one its first token saw; the request after it may size it again.
    if (freeze_experts_) return;
    size_t cut = arena_.mapped;
    for (size_t i = arena_.pieces.size(); i > 0 && arena_.mapped - cut < bytes; --i) cut -= arena_.pieces[i - 1].second;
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
    if (cut > kTail) zero_vram(exp_ + end, kTail);
    exp_at_ = std::min(exp_at_, end);
    staged_il_ = -1;
    relock();   // the cut moved experts out of their slots: unlock the arrivals, lock the new outside ones
}

float* Engine::fbuf(size_t n) {
    float* p = scratch_ ? scratch_ + scratch_at_ : nullptr;
    scratch_at_ += (n + 63) & ~size_t(63);
    return p;
}

std::vector<std::pair<const uint8_t*, size_t>> Engine::model_views() const {
    return gg_ ? gg_->views() : std::vector<std::pair<const uint8_t*, size_t>>{};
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

// What every architecture's file says of the model: its layers, its width, its vocabulary and its experts.
//
// The block that guesses a second token after the model's own is one more block after the model's.  It is the
// model's and not a file's: a file that leaves it out can take it from another file of the model (draft_model).
// One converter gives the block a token table or an output matrix of its own, which this engine does not run.
void Engine::load_shape() {
    // The nextn/MTP block is optional: a file that does not name it ships only its trunk blocks, so it loads with
    // the drafter off instead of being refused.  A value that is not a number is still refused by name.
    const qwen4_meta::Decision nextn = qwen4_meta::nextn_layers(meta_in(*gg_, "nextn_predict_layers"));
    if (nextn.refused) throw std::runtime_error("qwen4exp: " + nextn.text);
    if (nextn.value > 1)
        throw std::runtime_error(opt_.model + " carries " + std::to_string(nextn.value) +
                                 " nextn blocks (nextn_predict_layers); this engine guesses with one");
    n_layer_ = shape_i("block_count") - (int) nextn.value;
    // Whether the block is there, partly there, or absent is one host rule (plan_nextn).  A partial block is
    // refused naming the tensor; a flag that asked for a head and finds none is refused naming the flag.  Only a
    // complete block, in the model or the draft file, becomes the drafter.
    const std::string block_prefix = "blk." + std::to_string(n_layer_) + ".";
    auto has_nextn = [&](const std::string& full) {
        return (nextn.value == 1 && gg_->find(full) != nullptr) || (dg_ && dg_->find(full) != nullptr);
    };
    const bool draft_asked = opt_.draft && opt_.window != 1;
    const hyper::NextnPlan plan =
        hyper::plan_nextn(has_nextn, block_prefix, draft_asked && !opt_.draft_model.empty(), "--draft-model");
    if (!plan.refusal.empty()) throw std::runtime_error(plan.refusal);
    if (!plan.note.empty()) std::fprintf(stderr, "hyper: %s\n", plan.note.c_str());
    block_ = nullptr;   // a second load on this Engine must not keep a block from the first
    if (plan.draft && draft_asked) {
        const std::string probe = blk(n_layer_, "nextn.eh_proj.weight");
        if (nextn.value == 1 && gg_->find(probe)) block_ = gg_.get();
        else if (dg_ && dg_->find(probe)) block_ = dg_.get();
    }
    draft_ = block_ && !tensor(n_layer_, "nextn.embed_tokens.weight") &&
             !tensor(n_layer_, "nextn.shared_head_head.weight");
    if (!draft_) block_ = nullptr;
    block_layer_ = draft_;
    n_embd_ = shape_i("embedding_length");
    // a file without the key has as many tokens as its token table; the assumption is named once, never silent
    const TensorInfo* te = gg_->find("token_embd.weight");
    const qwen4_meta::Decision vocab =
        qwen4_meta::vocab_size(meta_in(*gg_, "vocab_size"), te && te->shape.size() == 2 ? (int64_t) te->shape[1] : 0);
    if (!vocab.text.empty()) std::fprintf(stderr, "hyper: qwen4exp: %s\n", vocab.text.c_str());
    n_vocab_ = (int) vocab.value;
    rms_eps_ = shape_f("attention.layer_norm_rms_epsilon");
    n_expert_ = shape_i("expert_count");
    n_used_ = shape_i("expert_used_count");
    n_ff_exp_ = shape_i("expert_feed_forward_length");
    // absent, the shared expert is as wide as a routed one; the assumption is named once, never silent
    const qwen4_meta::Decision shexp =
        qwen4_meta::shared_feed_forward(meta_in(*gg_, "expert_shared_feed_forward_length"), n_ff_exp_);
    if (!shexp.text.empty()) std::fprintf(stderr, "hyper: qwen4exp: %s\n", shexp.text.c_str());
    n_ff_shexp_ = (int) shexp.value;

    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    need(n_layer_ > 0 && n_embd_ > 0 && n_embd_ % 32 == 0 && n_vocab_ > 0, "bad block_count or embedding_length");
    need(n_used_ >= 1 && n_used_ <= kMaxUsed && n_used_ <= n_expert_, "bad expert_used_count");

    // a block from another file must be this model's: a pruned model's has fewer experts to choose among
    if (block_ && block_ != gg_.get()) {
        const TensorInfo* gate = tensor(n_layer_, "ffn_gate_inp.weight");
        if (!gate || gate->shape.size() != 2 || (int64_t) gate->shape[0] != n_embd_ ||
            (int64_t) gate->shape[1] != n_expert_)
            throw std::runtime_error(opt_.draft_model + " is not a file of this model: its block's router is " +
                                     (gate ? shape_of(*gate) : std::string("missing")) + ", the model's layers have [" +
                                     std::to_string(n_embd_) + ", " + std::to_string(n_expert_) + "]");
    }
}

// A MoE layer: its router and shared expert to VRAM, and its routed experts' places in the file, where they
// stay; fill_expert_cache() copies the ones VRAM has room for.  A file may keep an expert's gate and up in one
// tensor, the gate's rows first.
void Engine::load_moe(int il, bool shared) {
    Layer& L = layers_[(size_t) il];
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    L.moe = true;
    L.gate_inp = mat("ffn_gate_inp.weight", n_embd_, n_expert_);
    if (shared) {
        // The shared expert has no cpu_expert_types_ok() gate of its own, and a finetune may now change
        // n_ff_shexp_. Check its down row is whole blocks of its own type here, by tensor name, instead of
        // letting native_mmvq throw in the middle of an answer.
        if (const TensorInfo* td = tensor(il, "ffn_down_shexp.weight")) {
            const int block = (int) ggml_blck_size((ggml_type) td->type);
            if (block <= 0 || n_ff_shexp_ % block != 0)
                throw std::runtime_error(td->name + " is " + shape_of(*td) + ", and its " +
                                         std::to_string(n_ff_shexp_) + "-value rows are not whole blocks of type " +
                                         std::to_string((int) td->type));
        }
        L.sh_gate = mat("ffn_gate_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_up = mat("ffn_up_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_down = mat("ffn_down_shexp.weight", n_ff_shexp_, n_embd_);
    }

    auto exps = [&](const char* n, int64_t n_in, int64_t rows) -> const TensorInfo& {
        const TensorInfo* t = tensor(il, n);
        if (!t) throw std::runtime_error("the GGUF has no tensor " + blk(il, n));
        if (t->shape.size() != 3 || (int64_t) t->shape[0] != n_in || (int64_t) t->shape[1] != rows ||
            (int64_t) t->shape[2] != n_expert_)
            throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                     std::to_string(rows) + ", " + std::to_string(n_expert_) + "]");
        return *t;
    };
    const TensorInfo& td = exps("ffn_down_exps.weight", n_ff_exp_, n_embd_);
    L.d_type = td.type;
    L.d_bytes = home(td).payload(td) / (size_t) n_expert_;
    L.exp_down = home(td).data(td);
    if (tensor(il, "ffn_gate_up_exps.weight")) {
        const TensorInfo& gu = exps("ffn_gate_up_exps.weight", n_embd_, 2 * n_ff_exp_);
        L.gu_type = gu.type;
        L.gu_stride = home(gu).payload(gu) / (size_t) n_expert_;
        L.gu_bytes = L.gu_stride / 2;
        L.exp_gate = home(gu).data(gu);
        L.exp_up = L.exp_gate + L.gu_bytes;
        L.u_type = L.gu_type;
        L.u_bytes = L.gu_bytes;
        L.u_stride = L.gu_stride;
    } else {
        const TensorInfo& tg = exps("ffn_gate_exps.weight", n_embd_, n_ff_exp_);
        const TensorInfo& tu = exps("ffn_up_exps.weight", n_embd_, n_ff_exp_);
        L.gu_type = tg.type;
        L.gu_stride = L.gu_bytes = home(tg).payload(tg) / (size_t) n_expert_;
        L.u_type = tu.type;
        L.u_stride = L.u_bytes = home(tu).payload(tu) / (size_t) n_expert_;
        L.exp_gate = home(tg).data(tg);
        L.exp_up = home(tu).data(tu);
        // up starts gu_bytes into a slot, which keeps every slot's blocks at 8 bytes (see the slot sizes)
        if (L.mixed() && L.gu_bytes % 8 != 0)
            throw std::runtime_error(tg.name + " and " + tu.name + " have different types and the gate of an expert is "
                                     + std::to_string(L.gu_bytes) + " bytes, not a multiple of 8");
    }
    L.gu_step = L.gu2();
    if (L.mixed()) {   // a layer with two expert types: the step is a whole block of each, e.g. 335,872 + 270,336 bytes
        const size_t unit = std::lcm(std::lcm(ggml_type_size((ggml_type) L.gu_type), ggml_type_size((ggml_type) L.u_type)),
                                     size_t(8));
        L.gu_step = (L.gu_step + unit - 1) / unit * unit;
    }
    // NVFP4 experts converted from NVIDIA's checkpoints carry each expert's global scale of gate, up and down
    // (llama.cpp's ffn_*_exps_s).  Gate's and up's go on their products ahead of the activation (ExpertScales),
    // down's on the expert's weight in its token's sum.  Only NVFP4's: a companion scale tensor is its own.
    const bool nv = L.gu_type == GGML_TYPE_NVFP4 || L.u_type == GGML_TYPE_NVFP4 || L.d_type == GGML_TYPE_NVFP4;
    // A file may keep gate and up in one tensor: then it has one scale an expert for both halves, and the same
    // factor goes on each product.  Read after the separate scales below, so that their absence cannot clear it.
    const TensorInfo* joined_s = nv ? tensor(il, "ffn_gate_up_exps.scale") : nullptr;
    // A projection of another type in the same layer has none (an NVFP4 quant with some ups as Q4_K).
    const auto one = [&](const char* n, uint32_t type, Dev& d, std::vector<float>& h) {
        const TensorInfo* t = tensor(il, n);
        h.clear();
        if (type != GGML_TYPE_NVFP4 || !t) return;
        if (t->type != kTypeF32) throw std::runtime_error(t->name + " is not F32");
        d = upload(t, blk(il, n), n_expert_, 1, kF32);
        h.resize((size_t) n_expert_);
        std::memcpy(h.data(), home(*t).data(*t), h.size() * sizeof(float));
    };
    one("ffn_gate_exps.scale", L.gu_type, L.s_gate, L.h_s_gate);
    one("ffn_up_exps.scale", L.u_type, L.s_up, L.h_s_up);
    one("ffn_down_exps.scale", L.d_type, L.s_down, L.h_s_down);
    if (joined_s) {
        if (L.gu_type != GGML_TYPE_NVFP4 || L.u_type != L.gu_type)
            throw std::runtime_error(joined_s->name + " is the scale of a joined gate and up, but this layer's are not");
        if (joined_s->type != kTypeF32 || (int64_t) joined_s->elements() != n_expert_)
            throw std::runtime_error(joined_s->name + " is " + shape_of(*joined_s) + ", expected F32 [" +
                                     std::to_string(n_expert_) + "]");
        L.s_gate = upload(joined_s, blk(il, "ffn_gate_up_exps.scale"), n_expert_, 1, kF32);
        L.s_up = L.s_gate;
        L.h_s_gate.resize((size_t) n_expert_);
        std::memcpy(L.h_s_gate.data(), home(*joined_s).data(*joined_s), L.h_s_gate.size() * sizeof(float));
        L.h_s_up = L.h_s_gate;
    }
    std::string err;
    if (!cpu_expert_types_ok((int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_, err) ||
        !cpu_expert_types_ok((int) L.u_type, (int) L.d_type, n_embd_, n_ff_exp_, err))
        throw std::runtime_error(blk(il, "ffn_*_exps.weight: ") + err);
    L.slot.assign((size_t) n_expert_, nullptr);
    ++n_moe_;
}

namespace {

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

// The one control arm for the deferred CPU experts (moe_pipeline_): HYPER_MOE_PIPELINE=0 runs the blocking path, so a
// same-binary A/B can credit or refuse the change.  Read once at open(); no cost on the hot path.
inline bool moe_pipeline_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_MOE_PIPELINE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

// The family a general.architecture names, or nullptr when this engine does not run it.
const ArchName* find_arch(const std::string& name) {
    for (const ArchName& a : kArchNames)
        if (name == a.arch) return &a;
    return nullptr;
}

// "a, b and c": the canonical names of the families that allow `field`, in table order.
std::string family_list(bool FamilyDesc::*field) {
    std::string out;
    int n = 0;
    for (const FamilyDesc& f : kFamilies) {
        if (!(f.*field)) continue;
        out += n == 0 ? "" : n == 1 ? " and " : ", ";
        out += f.arch;
        ++n;
    }
    return out;
}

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

}  // namespace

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

// The engine for a model file: its general.architecture says which.
std::unique_ptr<Engine> Engine::open(const Options& o) {
    const Shards file(o.model);
    const MetaValue* arch = file.get("general.architecture");
    const std::string name = arch ? arch->s : std::string();
    const ArchName* runner = find_arch(name);
    // The picture path is per arch (vision_registry.hpp).  An arch without one refuses --mmproj here, before
    // any projector is allocated, so its text path is exactly what it was.
    if (const std::string why = mmproj_refusal(name, o.mmproj); !why.empty())
        throw std::runtime_error(why);
    // An arch the engine does not run has no capabilities, so the checks below still answer its --kv choice first,
    // as they did before the table; the factory's own message is kept for when they pass.
    constexpr FamilyDesc kNoFamily{"", "", false, false, false, false, 0, 0, 0};
    const FamilyDesc& family = runner ? family_desc(runner->family) : kNoFamily;
    if (o.kv_format == KvFmt::kQ8_0 && !family.kv_q8_0)
        throw std::runtime_error("--kv q8_0 is supported for " + family_list(&FamilyDesc::kv_q8_0) +
                                 " models; this is a '" + name + "' model");
    // q4_0 is every family's: the same Q4_0 blocks, the same readers.  A window layer's ring is a run of rows.
    if (o.kv_format == KvFmt::kQ4_0 && !family.kv_q4_0)
        throw std::runtime_error("--kv q4_0 is supported for " + family_list(&FamilyDesc::kv_q4_0) + " models; this "
                                 "is a '" + name + "' model");
    // fp16 is the opt-in format of every family: each one's readers take all three.
    if (runner && o.kv_format == KvFmt::kFp16 && !family.kv_fp16)
        throw std::runtime_error("--kv fp16 is supported for " + family_list(&FamilyDesc::kv_fp16) +
                                 " models; this is a '" + name + "' model");
    if (o.kv_format == KvFmt::kInt8 || o.kv_format == KvFmt::kInt8K)
        throw std::runtime_error("--kv int8 and --kv int8k are not supported by this engine; use q4_0 or q8_0");
    if (o.cache_bias > 0.f && !family.cache_bias)
        throw std::runtime_error("--cache-bias is supported for " + family_list(&FamilyDesc::cache_bias) +
                                 " models; this is a '" + name + "' model");
    const auto make = [&]() -> std::unique_ptr<Engine> {
        if (runner)
            switch (runner->family) {
                case Family::kQwen4: return std::make_unique<Qwen4>();
            }
        throw std::runtime_error(o.model + " is a '" + name + "' model, which this engine does not run");
    };
    int cards = 1, devices = 1;
    // A family whose unit runs on one card is refused before any chain is built: "auto" means "place it
    // automatically", which here is one card, and an explicit split names a boundary the unit cannot place
    // (a unit that loops a core applies it over its slots, so a split lands inside it and the second card would run
    // layers with no cache).  The rule is one table, hyper/core/family_split.hpp.
    std::string split = o.layer_split;
    if (!hyper::core::resolve_family_split(family.arch, split))
        throw std::runtime_error(std::string(family.display) +
                                 " runs on one card; --layer-split is not supported for it");
    if (!split.empty()) ck(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    cards = devices;
    // HYPER_CARD_KINDS=N: a split's N parts on the devices there are, in turn, so that a split is tried on one card
    if (const char* v = std::getenv("HYPER_CARD_KINDS"); v && !split.empty()) cards = std::max(1, std::atoi(v));
    std::vector<int> starts;
    if (cards > 1) {
        const MetaValue* blocks = file.get(name + ".block_count");
        const MetaValue* nextn = file.get(name + ".nextn_predict_layers");
        if (!blocks) throw std::runtime_error("the GGUF has no " + name + ".block_count");
        int was = 0;
        ck(cudaGetDevice(&was), "cudaGetDevice");
        starts = layer_starts(split, file, (int) blocks->u - (nextn ? (int) nextn->u : 0), cards);
        ck(cudaSetDevice(was), "cudaSetDevice");
    }
    if (starts.empty()) {
        std::unique_ptr<Engine> engine = make();
        engine->family_log_ = family.arch;
        engine->arch_log_ = runner->arch;
        engine->family_reserve_mib_ = family.reserve_mib;
        engine->family_swap_prefill_mib_ = family.swap_prefill_mib;
        engine->family_swap_decode_mib_ = family.swap_decode_mib;
        engine->moe_pipeline_ = family.moe_pipeline && moe_pipeline_enabled();
        engine->load(o);
        return engine;
    }

    // a card after another, each with the next run of layers; the last one has the output and the draft block
    std::unique_ptr<Engine> first;
    Engine* prev = nullptr;
    for (size_t k = 0; k < starts.size(); ++k) {
        std::unique_ptr<Engine> e = make();
        e->family_log_ = family.arch;
        e->arch_log_ = runner->arch;
        e->family_reserve_mib_ = family.reserve_mib;
        e->family_swap_prefill_mib_ = family.swap_prefill_mib;
        e->family_swap_decode_mib_ = family.swap_decode_mib;
        e->moe_pipeline_ = family.moe_pipeline && moe_pipeline_enabled();
        const bool last = k + 1 == starts.size();
        Options so = o;
        if (!last) {
            so.draft = false;
            so.draft_model.clear();
        }
        if (first) {
            so.window = first->opt_.window;   // every card's windows are the first one's
            e->workers_ = first->workers_;
        }
        e->lo_ = starts[k];
        e->end_ = last ? -1 : starts[k + 1];
        e->split_ = true;
        ck(cudaSetDevice((int) k % devices), "cudaSetDevice");
        try {
            e->load(so);
        } catch (const std::runtime_error& err) {
            throw std::runtime_error("card " + std::to_string(k) + ": " + err.what());
        }
        Engine* at = e.get();
        if (prev) prev->next_ = std::move(e);
        else first = std::move(e);
        prev = at;
    }
    ck(cudaSetDevice(0), "cudaSetDevice");
    int k = 0;
    for (const Engine* e = first.get(); e; e = e->next_.get(), ++k)
        std::fprintf(stderr, "hyper: layers %d to %d on card %d: %d of %d routed experts in VRAM (%.1f GiB)\n",
                     e->lo_, e->hi_ - 1, k, e->cached_, e->n_moe_ * e->n_expert_, double(e->exp_at_) / double(1ull << 30));
    return first;
}

// The file a tensor is in.
const Shards& Engine::home(const TensorInfo& t) const {
    return block_ && gg_->find(t.name) != &t ? *block_ : *gg_;
}

// A tensor to VRAM.  It goes as the file has it when the kernels compute with that type.  Otherwise it is
// converted on the way: to F32 where a kernel reads floats, to BF16 for a matrix.  `fix` is applied to every
// value, which also takes the float path.  While dense_ is null the call only adds up the arena (load() runs the
// model's tensors through twice).
Dev Engine::upload(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
                   float (*fix)(float)) {
    Dev d = upload_as(t, name, n_in, n_out, want, fix);
    d.scale = global_scale(*t);
    return d;
}

// An NVFP4 matrix converted from NVIDIA's checkpoints has its global scale beside it, "<name>.scale" for
// "<name>.weight" (llama.cpp's *_s tensors, which multiply the product): about 1e-4, so it cannot go into the
// blocks' E4M3 scales.  1 for any other matrix.
float Engine::global_scale(const TensorInfo& t) const {
    static const std::string w = ".weight";
    if (t.type != GGML_TYPE_NVFP4 || t.name.size() <= w.size() ||
        t.name.compare(t.name.size() - w.size(), w.size(), w) != 0)
        return 1.0f;
    const TensorInfo* s = home(t).find(t.name.substr(0, t.name.size() - w.size()) + ".scale");
    if (!s || s->type != kTypeF32 || s->elements() != 1) return 1.0f;
    // The one tensor read that is not a row: bounds-check it first, so a truncated file fails with the reader's
    // "does not fit its file" instead of reading past the mapping.
    const Shards& sh = home(*s);
    const size_t bytes = sh.payload(*s);
    if (bytes < sizeof(float)) return 1.0f;
    float v;
    std::memcpy(&v, sh.data(*s), sizeof v);
    return v;
}

Dev Engine::upload_as(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
                      float (*fix)(float)) {
    if (!t) throw std::runtime_error("the GGUF has no tensor " + name);
    const uint64_t rest = t->elements() / std::max<uint64_t>(t->shape[0], 1);
    if ((int64_t) t->shape[0] != n_in || (int64_t) rest != n_out)
        throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                 std::to_string(n_out) + "]");
    const size_t bytes = home(*t).payload(*t), count = (size_t) t->elements();
    if (dense_) uploaded_.emplace_back(home(*t).data(*t), bytes);
    if (want == kGuessMat && !fix && n_in % ggml_blck_size((ggml_type) guess_type_) == 0 &&
        ggml_get_type_traits((ggml_type) t->type)->to_float) {
        const size_t row = ggml_row_size((ggml_type) guess_type_, n_in), out = row * (size_t) n_out;
        const Dev d{dense_ ? dense_ + dense_at_ : nullptr, guess_type_, (int) n_in, (int) n_out};
        dense_at_ += pad(out) + kTail;
        if (!dense_) return d;
        if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + t->name);
        // a few thousand rows at a time, to floats and to the type, on threads of their own: the engine's are not
        // started yet
        const size_t in_row = bytes / (size_t) n_out, rows = 4096;
        std::vector<uint8_t> q(out);
        std::vector<float> f(rows * (size_t) n_in);
        const ggml_to_float_t to_float = ggml_get_type_traits((ggml_type) t->type)->to_float;
        const uint8_t* src = (const uint8_t*) home(*t).data(*t);
        Workers pool(std::max(1u, std::thread::hardware_concurrency() / 2));
        for (size_t r0 = 0; r0 < (size_t) n_out; r0 += rows) {
            const size_t m = std::min(rows, (size_t) n_out - r0);
            pool.run((int) ((m + 255) / 256), [&](int k) {
                const size_t a = (size_t) k * 256, b = std::min(m, a + 256);
                to_float(src + (r0 + a) * in_row, f.data() + a * n_in, (int64_t) ((b - a) * n_in));
                ggml_quantize_chunk((ggml_type) guess_type_, f.data() + a * n_in, q.data() + (r0 + a) * row, 0,
                                    (int64_t) (b - a), n_in, nullptr);
            });
        }
        h2d(d.p, q.data(), out);
        return d;
    }
    const bool as_is = !fix && (t->type == kTypeF32 || (want != kF32 && t->type == kTypeBF16) ||
                                (want == kAnyMat && kernels::native_mmvq_supported((int) t->type)));
    const uint32_t type = as_is ? t->type : want == kF32 ? kTypeF32 : kTypeBF16;
    // A matrix whose type no kernel here reads is REFUSED, not requantized. A silent BF16 conversion changes the
    // shipped precision (and doubles an F16/F32 file's bytes) with no line saying so. Only an explicit request
    // converts - kF32 (a float matrix), kGuessMat (the drafter's guess matrix) or `fix` (a value transform) - and
    // each of those is named at its call site. Everything else names the tensor and its type id.
    if (!as_is && !fix && want != kF32 && want != kGuessMat)
        throw std::runtime_error(t->name + " is " + shape_of(*t) + " (ggml type " + std::to_string((int) t->type) +
                                 "), a quant this engine has no kernel for; convert the file to a native type "
                                 "(SUPPORT.md) rather than run it at another precision");
    const size_t out = as_is ? bytes : count * (type == kTypeF32 ? sizeof(float) : sizeof(uint16_t));
    if (type == kTypeBF16) bf16_max_ = std::max(bf16_max_, count);
    const Dev d{dense_ ? dense_ + dense_at_ : nullptr, type, (int) n_in, (int) n_out};
    dense_at_ += pad(out) + kTail;
    if (!dense_) return d;
    if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + t->name);
    if (as_is) {
        h2d(d.p, home(*t).data(*t), bytes);
        return d;
    }

    std::vector<float> f(count);
    const ggml_type_traits* traits = ggml_get_type_traits((ggml_type) t->type);
    if (t->type == kTypeF32) std::memcpy(f.data(), home(*t).data(*t), bytes);
    else if (traits && traits->to_float) traits->to_float(home(*t).data(*t), f.data(), (int64_t) count);
    else throw std::runtime_error(t->name + " is " + shape_of(*t) + ", a type this engine cannot read");
    if (fix)
        for (float& v : f) v = fix(v);
    if (type == kTypeF32) {
        h2d(d.p, f.data(), out);
        return d;
    }
    std::vector<ggml_bf16_t> h(count);
    ggml_fp32_to_bf16_row(f.data(), h.data(), (int64_t) count);
    h2d(d.p, h.data(), out);
    return d;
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

uint64_t Engine::profile_sum() const {
    uint64_t h = 1469598103934665603ull;   // FNV-1a
    const auto mix = [&h](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    for (size_t i = 0; i < use_.size(); ++i) {
        const int64_t p = i < prior_.size() ? prior_[i] : 0;
        mix((uint64_t) std::max<int64_t>(0, p + use_[i]));
    }
    for (size_t i = 0; i < recent_.size(); ++i)
        mix((uint64_t) std::lround(std::max(0.0, (double) recent_[i]) * kHotScale));
    return h;
}

void Engine::start_warm(bool sync) {
    warm_spans_.clear();
    if (!warm_on_load_ || layers_.empty() || cached_ >= total_experts()) return;
    refresh_scores();
    refresh_partners();
    struct CandW {
        int il, e;
        size_t bytes;
        double value;
    };
    std::vector<CandW> out;
    size_t all = 0;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) continue;
            const size_t bytes = L.gu2() + L.d_bytes;
            const size_t i = il * (size_t) n_expert_ + (size_t) e;
            const double used = expert_rating((int) il, i);
            out.push_back({(int) il, e, bytes, used});
            all += bytes;
        }
    }
    if (!out.empty()) {
        // One GiB stays free while the file is read, so the load itself never
        // pushes the PC into its own paging. The model's own pages are the
        // only copy: they are the mapped file, not a second buffer.
        const size_t avail = ram_available();
        constexpr size_t kReserve = size_t(1) << 30;
        size_t budget = avail ? (avail > kReserve ? avail - kReserve : 0) : all;
        if (budget > all) budget = all;
        std::sort(out.begin(), out.end(), [](const CandW& a, const CandW& b) {
            return a.value != b.value ? a.value > b.value : (a.il != b.il ? a.il < b.il : a.e < b.e);
        });
        std::vector<uint8_t> take(layers_.size() * (size_t) n_expert_, 0);
        size_t got = 0;
        for (const CandW& c : out) {
            if (got >= budget) break;
            if (c.bytes > budget - got) continue;   // a smaller expert may still fit
            take[(size_t) c.il * n_expert_ + (size_t) c.e] = 1;
            got += c.bytes;
        }
        std::vector<std::pair<const uint8_t*, size_t>> spans;
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            expert_runs(L, n_expert_,
                        [&](int e) { return !L.slot[(size_t) e] && take[il * (size_t) n_expert_ + (size_t) e]; },
                        [&](const uint8_t* p, size_t n) { spans.emplace_back(p, n); });
        }
        size_t bytes = 0;
        for (const auto& s : spans) bytes += s.second;
        if (bytes) {
            warm_spans_ = std::move(spans);
            warm_.done.store(0);
            warm_.total = bytes;
            warm_.shown.store(-1);
            warm_started_ = std::chrono::steady_clock::now();
            std::fprintf(stderr, "hyper: load: warming %.1f of %.1f GiB of experts into RAM%s\n",
                         (double) bytes / (1 << 30), (double) all / (1 << 30),
                         bytes < all ? "; the least used stay in the mapped file" : "");
            if (sync) {
                map_pages(warm_spans_, *gg_, map_quit_, &warm_);
            } else {
                warm_thread_ = std::thread([this] { map_pages(warm_spans_, *gg_, map_quit_, &warm_); });
            }
        }
    }
}

void Engine::fill_expert_cache() {
    if (!opt_.gpu_experts || n_moe_ == 0) return;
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
        // behind the other are the matrices of one launch (moe_rows()), and of 8 bytes, which keeps every block
        // where its type may be read.
        const size_t unit = std::lcm(std::lcm(std::lcm(ggml_type_size((ggml_type) L.gu_type),
                                                       ggml_type_size((ggml_type) L.u_type)),
                                              ggml_type_size((ggml_type) L.d_type)),
                                     size_t(8));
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
    for (const Cand& c : cands) {
        if (c.bytes > room) continue;   // a smaller expert of another layer may still fit
        room -= c.bytes;
        taken.push_back(c);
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
    }
}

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

// --expert-policy adaptive: build the policy's table once, from the profile's hot counts and the terms
// refresh_scores()/refresh_partners() just computed.  It keeps its own clock and per-expert decay; recent_ stays as
// it is for the profile file and the heat map, so a run with the fixed margin is bit-for-bit what it was.
void Engine::init_policy() {
    if (opt_.expert_policy == 0 || policy_) return;
    const size_t ne_all = layers_.size() * (size_t) n_expert_;
    if (ne_all == 0) return;
    policy_ = std::make_unique<hyper::core::ExpertPolicy>();
    policy_->resize(ne_all, (size_t) n_expert_);
    policy_->set_half_life((float) swap_half_);
    policy_->set_stage_budget((float) opt_.expert_stage_mib * 1024.f * 1024.f);
    // The geometry knobs.  Each is inert at 0, so a run that sets none passes exactly the constants the policy
    // shipped with.  One line names whatever was moved, so a measured run says how its cache was tuned.
    if (opt_.expert_half_min > 0.f || opt_.expert_half_max > 0.f) {
        const float lo = opt_.expert_half_min > 0.f ? opt_.expert_half_min : 0.f;
        const float hi = opt_.expert_half_max > 0.f ? opt_.expert_half_max : 0.f;
        policy_->set_half_bounds(lo, hi);
    }
    if (opt_.expert_half_step > 0.f) policy_->set_half_step(opt_.expert_half_step);
    if (opt_.expert_adapt_every > 0) policy_->set_adapt_every(opt_.expert_adapt_every);
    if (opt_.expert_admit_margin > 0.f) policy_->set_admit_margin(opt_.expert_admit_margin);
    if (opt_.expert_margin > 0.f) policy_->set_margin(opt_.expert_margin);
    if (opt_.expert_stage_min_share > 0) policy_->set_stage_min_share((float) opt_.expert_stage_min_share / 100.f);
    hit_target_ = opt_.expert_hit_target > 0.f ? std::clamp(opt_.expert_hit_target / 100.f, 0.01f, 0.99f) : 0.f;
    if (opt_.expert_half_min > 0.f || opt_.expert_half_max > 0.f || opt_.expert_half_step > 0.f ||
        opt_.expert_adapt_every > 0 || opt_.expert_admit_margin > 0.f || opt_.expert_margin > 0.f ||
        opt_.expert_stage_min_share > 0 || hit_target_ > 0.f) {
        std::fprintf(stderr,
                     "hyper: expert cache tuning: half %.0f..%.0f, step %.2f, adapt every %lld tokens, "
                     "admit margin %s, evict margin %.2f, stage floor %.0f%%, hit target %s\n",
                     (double) policy_->half_min(), (double) policy_->half_max(), (double) policy_->half_step(),
                     (long long) policy_->adapt_every(),
                     policy_->admit_margin_setting() > 0.f ? "fixed" : "from the hit rate",
                     (double) policy_->margin_setting(), (double) (policy_->stage_min_share() * 100.f),
                     hit_target_ > 0.f ? "set" : "off");
    }
    // HYPER_EXPERT_CACHE=v2: the statistical predictors, each switchable for a same-binary A/B.  Every one of them
    // leaves the model alone and adds no forward pass; they fill the policy's one prediction channel.
    if (cache_gen_ >= 2) {
        const auto on = [](const char* name) {
            const char* v = std::getenv(name);
            return !(v && v[0] == '0');
        };
        pred_layer_ = on("HYPER_EXPERT_CACHE_LAYER");
        pred_context_ = on("HYPER_EXPERT_CACHE_CONTEXT");
        pred_partner_ = on("HYPER_EXPERT_CACHE_PARTNER");
        // observe() records the order stream only when the partner predictor reads it: off, that is one ring
        // write per routed token per layer for nothing, on every token of a decode.
        hint_.set_next(pred_partner_);
        policy_->enable_predictors(pred_layer_, pred_context_, pred_partner_);
        std::fprintf(stderr, "hyper: expert predictors: layer %s, context %s, partner %s\n",
                     pred_layer_ ? "on" : "off", pred_context_ ? "on" : "off", pred_partner_ ? "on" : "off");
    }
    // --expert-admit: the launcher's per-arch default, so the best-tested rule ships without the owner editing a
    // config.  The expected-value rule is capacity-independent: it reads the engine's own measured copy and serve
    // costs and the expert's own rhythm, so the same flag is right on 6 GB, on this 8 GB card and on a 24 GB card
    // where every expert stays resident and no swap is ever asked for.  HYPER_EXPERT_ADMIT is the A/B behind it.
    const bool admit_v2 = opt_.expert_admit != 0;
    policy_->set_admission(admit_v2);
    if (admit_v2)
        std::fprintf(stderr, "hyper: expert admission: v2 (expected value, a copy is paid back by its measured "
                             "uses)\n");
    std::fprintf(stderr, "hyper: expert admission: %s\n",
                 admit_v2 ? "v2 (expected value, a copy is paid back by its measured uses)"
                          : "v1 (one CPU miss against one copy)");
    // The load prior: the profile's hot as read, and, when the heat map was read, its decayed heat.  The profile's hot
    // is a uint16 scaled by kHotScale and the heat is a raw decayed count, so the heat is divided by that same scale
    // before the two are compared; the larger wins, expert by expert.  With the heat map off, heat_prior_ is empty and
    // this is exactly the loop it replaced - the control arm is bit-identical.
    for (size_t i = 0; i < ne_all; ++i) {
        float hot = i < recent_.size() ? recent_[i] : 0.f;
        if (i < heat_prior_.size()) hot = std::max(hot, heat_prior_[i] / (float) kHotScale);
        if (hot > 0.f) policy_->seed(i, hot);
    }
    policy_->refresh();
    for (size_t il = 0; il < layers_.size(); ++il) {
        if (!layers_[il].moe) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = il * (size_t) n_expert_ + (size_t) e;
            policy_->set_lifetime(i, (float) used_share((int) il, i));
            if (i < partner_.size()) policy_->set_prediction(i, (float) partner_[i]);
        }
    }
    // One host-to-device copy of one expert, timed once: the policy's copy term.  The source is the follower's own
    // pinned buffer when it is up and large enough, on the follower's stream, so the sample is the copy the follower
    // actually makes and not a pageable one; a zeroed host buffer and stream 0 stand in while the pin is not there.
    // Any step that fails leaves the term at 0, the neutral default.
    size_t bytes = 0;
    for (const Layer& L : layers_) {
        if (!L.moe) continue;
        const size_t b = L.gu2() + L.d_bytes;   // what the follower copies (follow_loop())
        bytes = b ? b : L.slot_bytes;
        break;
    }
    if (bytes == 0) return;
    const bool pinned = swap_pin_[0] != nullptr && slot_max_ >= bytes;
    cudaStream_t stream = pinned ? cs(swap_st_) : nullptr;
    void* scratch = nullptr;
    std::vector<uint8_t> host;
    const void* src = nullptr;
    cudaEvent_t a = nullptr, b = nullptr;
    try {
        ck(cudaMalloc(&scratch, bytes), "policy copy sample");
        ck(cudaEventCreate(&a), "policy copy sample");
        ck(cudaEventCreate(&b), "policy copy sample");
        if (pinned) {
            src = swap_pin_[0];
            ck(cudaEventSynchronize((cudaEvent_t) swap_pin_ev_[0]), "policy copy sample");   // its last upload has left it
        } else {
            host.assign(bytes, 0);
            src = host.data();
            ck(cudaDeviceSynchronize(), "policy copy sample");
        }
        ck(cudaEventRecord(a, stream), "policy copy sample");
        ck(cudaMemcpyAsync(scratch, src, bytes, cudaMemcpyHostToDevice, stream), "policy copy sample");
        ck(cudaEventRecord(b, stream), "policy copy sample");
        ck(cudaEventSynchronize(b), "policy copy sample");
        ck(cudaStreamSynchronize(stream), "policy copy sample");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, a, b), "policy copy sample");
        if (ms > 0.f) copy_ms_per_byte_ = (double) ms / (double) bytes;
    } catch (const std::exception&) {
        copy_ms_per_byte_ = 0.0;
    }
    if (a) cudaEventDestroy(a);
    if (b) cudaEventDestroy(b);
    if (scratch) cudaFree(scratch);
    // The admission's copy term is the copy the follower actually makes, in ms a byte.  Set it whenever it was
    // measured: v2 admission is ready only with a copy rate, a CPU serve cost and a sample, and Qwen4 runs the v1
    // cache counters, so gating this on the v2 counters would leave v2 admission permanently unprepared.
    if (copy_ms_per_byte_ > 0.0) policy_->set_copy_rate((float) copy_ms_per_byte_);
}

// The thread and the stream that bring experts into the cache while an answer is written (follow()).
void Engine::start_swaps() {
    if (swap_ || cached_ == 0 || opt_.expert_swaps == 0) return;
    swap_ = std::make_unique<Swap[]>((size_t) opt_.expert_swaps);
    cudaStream_t up = nullptr;
    ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
    swap_st_ = up;
    for (; n_swap_ < opt_.expert_swaps; ++n_swap_)
        ck(cudaEventCreateWithFlags(&swap_[(size_t) n_swap_].done, cudaEventDisableTiming), "cudaEventCreate");
    for (int b = 0; b < kSwapPins; ++b) {
        swap_pin_[b] = (uint8_t*) hmalloc(slot_max_, "pinned memory");
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        swap_pin_ev_[b] = ev;
    }
    // R04: the predicted-copy pool, inside v2 only and off unless HYPER_EXPERT_PREFETCH=1.  Allocated here, once
    // per cache lifetime; a resize releases the entries before the slots move (resize_card_cache()).  The count is
    // HYPER_EXPERT_PREFETCH_SLOTS, clamped to 1..kPrefetchMaxEntries; the bound is slots * slot_max_ bytes.
    prefetch_on_ = false;
    if (cache_gen_ >= 2) {
        const char* v = std::getenv("HYPER_EXPERT_PREFETCH");
        prefetch_on_ = v && v[0] == '1' && v[1] == '\0';
    }
    if (prefetch_on_) {
        int slots = hyper::core::kPrefetchDefaultEntries;
        if (const char* v = std::getenv("HYPER_EXPERT_PREFETCH_SLOTS")) slots = std::atoi(v);
        slots = std::clamp(slots, 1, hyper::core::kPrefetchMaxEntries);
        prefetch_slots_ = slots;
        prefetch_book_.resize(slots, slot_max_);
        // The trace's wait timings are allocated only when the flag that prints them is on: the flag-off path
        // records no event at all.
        prefetch_trace_ = [] {
            const char* t = std::getenv("HYPER_EXPERT_TRACE");
            return t && t[0] == '1';
        }();
        for (int k = 0; k < slots; ++k) {
            prefetch_pin_[k] = (uint8_t*) hmalloc(slot_max_, "pinned memory");
            cudaStream_t pst = nullptr;
            ck(cudaStreamCreateWithFlags(&pst, cudaStreamNonBlocking), "cudaStreamCreate");
            prefetch_st_[k] = pst;
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            prefetch_ev_[k] = ev;
        }
        if (prefetch_trace_) {
            for (int k = 0; k < kPrefetchTimePairs; ++k) {
                cudaEvent_t a = nullptr, b = nullptr;
                ck(cudaEventCreate(&a), "cudaEventCreate");
                ck(cudaEventCreate(&b), "cudaEventCreate");
                prefetch_w0_[k] = a;
                prefetch_w1_[k] = b;
            }
        }
    }
    const size_t ne_all = (size_t) layers_.size() * (size_t) n_expert_;
    if (recent_.size() != ne_all) recent_.assign(ne_all, 0.f);   // keep the hot the profile seeded at load
    coming_.assign(ne_all, 0);
    age_.assign(ne_all, 0);
    init_policy();
    fade_at_ = 0;
    partner_at_ = 0;
    follower_ = std::thread([this] { follow_loop(); });
}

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
    if (free < keep / 4) {
        shrink_cache(size_t(keep - free) << 20);
        held_is_budget();
        return true;
    }
    return free >= keep + (int64_t) (kArenaPiece >> 20) && grow_cache(size_t(free - keep) << 20) > 0;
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

// The slots grow_cache() left to the follower that it has not asked for yet, filled here: the cache is about to
// be cut or sized again, and an empty slot of it is lost to both.
void Engine::fill_now() {
    for (const Refill& r : refill_) {
        Layer& L = layers_[(size_t) r.il];
        const size_t e = (size_t) r.e;
        h2d(r.slot, L.exp_gate + e * L.gu_stride, L.gu_bytes);
        h2d(r.slot + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
        h2d(r.slot + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
        L.slot[e] = r.slot;
        if (!age_.empty()) age_[(size_t) r.il * n_expert_ + e] = 0;
        coming_[(size_t) r.il * n_expert_ + e] = 0;
        ++cached_;
    }
    refill_.clear();
}

// What a layer copies to the staging buffer ahead of its routing: the experts outside the cache, the most used
// first, as many as the buffer holds.  Worked out when the layer runs: the cache changes (follow()).
void Engine::plan_ahead(Layer& L, int il) {
    L.ahead.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (!L.slot[(size_t) e]) L.ahead.push_back(e);
    if (!prior_.empty()) {
        const int64_t* used = prior_.data() + (size_t) il * n_expert_;
        std::stable_sort(L.ahead.begin(), L.ahead.end(), [used](int32_t a, int32_t b) { return used[a] > used[b]; });
    }
    L.ahead.resize(std::min(L.ahead.size(), stage_bytes_ / (L.gu_step + L.d_bytes)));
}

// A layer's uncached experts, copied into the staging buffer while its attention runs, instead of after it.  moe_rows()
// spawns the same fill after the attention, where it can only overlap the router; here it overlaps the attention,
// which is most of the layer's other work.  The buffer is free at the top of a layer because the layer before recorded
// ev_free_ once its last staged round was read, so no second device buffer and no more VRAM are needed.  A layer-major
// read's calls go through a layer one after the other, so after the first call the buffer already holds the set and
// nothing is copied.  moe_rows() finds the set there and keeps it; st_ waits on ev_ahead_ before the launch that reads
// it because the copy ran on up_.  This moves no bytes between families; it moves when they travel.
void Engine::prefetch_moe_layer(int il, int n) {
    if (il < 0 || il >= (int) layers_.size() || !mmq_) return;
    // The grouped read drives its own lookahead (stage_read_*); a second copy here would overwrite the layer's
    // own slice before moe_rows() reads it.  Outside that read, this is the single-buffer prefetch it always was.
    if (read_lookahead_) return;
    Layer& L = layers_[(size_t) il];
    if (!L.moe || !batched(L, n)) return;
    if (!(opt_.stage_ahead > 0 && (n >= opt_.stage_ahead || shared_ahead_))) return;
    if (all_cached() || stage_th_.joinable()) return;
    plan_ahead(L, il);
    if (L.ahead.empty()) return;
    if (staged_il_ == il && staged_ == L.ahead) return;   // the call before left this very set in the buffer
    if (!stagers_)   // its own pool: the router keeps workers_
        stagers_ = std::make_unique<Workers>(stage_ab_ ? stage_fill_threads(workers_ ? workers_->threads() : 8) : 4);
    stage_ids_.assign(L.ahead.begin(), L.ahead.end());
    const int il_now = il;
    const int slot_now = stage_set_;
    stage_th_ = std::thread([this, il_now, slot_now] {
        cudaSetDevice(device_);
        const Layer& L2 = layers_[(size_t) il_now];
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
        stage(L2, stage_ids_.data(), (int) stage_ids_.size(), up_, true);
        ck(cudaEventRecord((cudaEvent_t) ev_ahead_, cs(up_)), "expert staging");
        // a slice's own event, so moe_rows() can order its read without looking at which path staged it
        if (slot_now >= 0 && slot_now < (int) ev_slot_.size())
            ck(cudaEventRecord((cudaEvent_t) ev_slot_[(size_t) slot_now], cs(up_)), "expert staging");
        staged_ = stage_ids_;
        staged_il_ = il_now;
    });
}

// HYPER_SCHEDULE=1: the planner's clock, its add() with the fields this engine sets, and the two seams that
// frame a window.  steady_clock because a deadline is a duration from now; the absolute value never enters a
// decision, only differences do.  All four run on the engine's thread - follow(), pool_ahead() and
// prefetch_ahead() are called there and never nest - so one Scheduler is reused window after window with no
// lock, and its per-window Stats are folded into the run totals at the close of each.
double Engine::sched_now_ms() const {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sched_t0_).count();
}

int Engine::sched_add(int id, hyper::net_load::TransferClass cls, unsigned long long bytes, double deadline, double now) {
    hyper::net_load::Transfer t;
    t.id = id;
    t.cls = cls;
    t.size = bytes;
    t.deadline_ms = deadline;
    t.ready_ms = now;   // the address is known now: nothing here waits on a later release
    return sched_.add(t);
}

void Engine::sched_close() {
    if (!schedule_on_) return;
    const hyper::net_load::SchedulerStats& st = sched_.stats();
    sched_issued_ += st.issued;
    sched_dropped_ += st.dropped;
    sched_late_ += st.late;
    sched_exposed_ms_ += st.exposed_ms;
    sched_idle_ms_ += st.idle_ms;
}

// One planning window over the swaps follow() just asked for.  A swap for an expert the token routed to is
// Mandatory - it stalls the token - and one on the prediction channel (s->ahead) is Warm: late turns a hit
// into a miss, never a stall, so it is still issued.  No swap is a Guess, so this window never drops; it only
// orders.  The deadline's origin is the nearest layer any asked swap belongs to, so the current layer's
// copies carry a deadline of now and a later layer's carries one layer-time for each layer of distance.
void Engine::sched_plan_swaps() {
    if (!schedule_on_) return;
    int base = -1;
    for (int j = 0; j < n_swap_; ++j) {
        const Swap& s = swap_[(size_t) j];
        if (s.at.load() != Swap::kAsked) continue;
        if (base < 0 || s.il < base) base = s.il;
    }
    if (base < 0) return;
    sched_.reset();
    const double now = sched_now_ms();
    const auto size_of = [this](int il) {
        const Layer& L = layers_[(size_t) il];
        return (unsigned long long) (L.gu2() + L.d_bytes);
    };
    for (int j = 0; j < n_swap_; ++j) {
        const Swap& s = swap_[(size_t) j];
        if (s.at.load() != Swap::kAsked) continue;
        const hyper::net_load::TransferClass cls = hyper::net_load::class_of(false, s.ahead);
        const double deadline = hyper::net_load::deadline_of(now, s.il - base, sched_layer_ms_);
        sched_add(j, cls, size_of(s.il), deadline, now);
    }
    sched_.plan(now);
    for (int k = 0; k < sched_.size(); ++k) {
        const hyper::net_load::Transfer& t = sched_.at(k);
        Swap& s = swap_[(size_t) t.id];
        // A Mandatory and a Warm are always issued; a hypothetical unissued swap sorts last rather than first.
        s.sched_start = t.issued ? t.start_ms : 1e30;
    }
    sched_close();
}

// The follower: an asked-for expert goes from the mapped file to a pinned buffer, and from there to its slot.
// The file may have to be read for it, which is why this is not the engine's thread.  Two buffers take turns: an
// expert is copied into one while the other uploads, and the upload is the quicker of the two.  (A buffer for
// each of the 64 uploads that may be asked at once held 515 MiB of RAM.)
//
// R04: under HYPER_EXPERT_PREFETCH=1 a copy takes a pool entry of its own - a pinned buffer, a copy stream and an
// event - so several copies are in flight at once and one slow copy does not hold the others up.  The entry is held
// until the engine claims the slot (claim_swap()).  A full pool, or a key already in flight, falls back to the two
// rotating buffers: the pool is an accelerator, never a reason to stop the follower.
void Engine::follow_loop() {
    cudaSetDevice(device_);   // a thread starts on card 0
    std::unique_lock<std::mutex> lk(swap_m_);
    for (int b = 0;; b = (b + 1) % kSwapPins) {
        Swap* s = nullptr;
        swap_cv_.wait(lk, [&] {
            for (int j = 0; j < n_swap_ && !s; ++j)
                if (swap_[(size_t) j].at.load() == Swap::kAsked) s = &swap_[(size_t) j];
            return swap_quit_ || s;
        });
        if (swap_quit_) return;
        // HYPER_SCHEDULE=1: of the copies asked for, start the one the plan placed earliest; equals keep their
        // ask order, so the pick is still a total order.  Arm off: sched_start is -1 on every swap and s is the
        // first asked entry the wait above found, exactly as before.
        if (schedule_on_) {
            Swap* first = nullptr;
            for (int j = 0; j < n_swap_; ++j) {
                Swap& c = swap_[(size_t) j];
                if (c.at.load() != Swap::kAsked) continue;
                if (!first || c.sched_start < first->sched_start) first = &c;
            }
            if (first) s = first;
        }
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
        // the cache kept up with an answer after a 32K prompt so much more slowly that the CPU computed 14%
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
    for (int j = 0; j < n_swap_; ++j) {
        Swap& s = swap_[(size_t) j];
        if (s.at.load() == Swap::kSent && s.il == il && s.e == e) return &s;
    }
    return nullptr;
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
    for (int j = 0; j < n_swap_; ++j) {
        Swap& s = swap_[(size_t) j];
        if (s.at.load() == Swap::kSent) {
            const cudaError_t arrived = cudaEventQuery(s.done);
            if (arrived == cudaErrorNotReady) continue;
            ck(arrived, "expert upload");
            claim_swap(s);
        }
        n_free += s.at.load() == Swap::kFree;
    }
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
    for (float& r : recent_) r *= keep;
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
    // Speed: PENDING.
    refresh_scores(deep || policy_ == nullptr);
    // The partner table and the used guard feed expert_rating() and the classic admission whether or not a
    // policy is in use: with --expert-policy classic policy_ is null and expert_rating() reads partner_ directly.
    // Both are refreshed once a half-life, never per token.
    if (deep) refresh_partners();
    live_at_ += (size_t) written;
    if (live_at_ >= (size_t) kLiveEvery) {
        live_at_ = 0;
        write_live_heat();   // the lab's Heat Map: the cache as it is now
        // The brain's file on its own, coarser cadence (HYPER_HEATMAP_EVERY written tokens), counted at this tick so
        // the default (0) costs one compare every kLiveEvery tokens and nothing a token.  write_heat_map() never
        // throws; a failure is one line, not a lost answer.
        if (heat_every_) {
            heat_at_ += (size_t) kLiveEvery;
            if (heat_at_ >= heat_every_) {
                heat_at_ = 0;
                write_heat_map();
            }
        }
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
    for (int j = 0; j < n_swap_ && !refill_.empty(); ++j) {
        Swap& s = swap_[(size_t) j];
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
        s.at.store(Swap::kAsked);
        asked = true;
        --n_free;
    }
    if (n_free == 0) {
        if (asked) {
            sched_plan_swaps();   // HYPER_SCHEDULE=1: one window, before the notify that publishes the asks
            { std::lock_guard<std::mutex> l(swap_m_); }
            swap_cv_.notify_one();
        }
        return;
    }

    // One pass over the experts lists, for each slot size, the ones that may come in, the most used first, and
    // the cached ones that may go, the least used first: as many of each as uploads are free, which is all the
    // pairs below can take.  A pass for every upload was 0.6 ms of a recorded window.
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
                // a re-rank leaves a slot alone until it has been idle for one cadence, so a swap does not bounce
                if (!rerank || age_.empty() || age_[i] >= every)
                    put(out, {il, e, r, p, rv}, less);
            } else if ((rerank ? r > 0.f : r >= kSwapMin) && !coming_[i]) {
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
            if (in.il < 0 || out.il < 0 || in.rating <= 0.0) continue;
            // A burst of one or two picks does not evict a workhorse: the absolute floor the
            // admission had before the rating rewrite.  read() calls follow(0), so this cannot move prefill.
            if (in.recent < kSwapMin) continue;
            const size_t oi = (size_t) out.il * ne + (size_t) out.e;
            bool probation = false;
            if (policy_) {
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
        for (int j = 0; j < n_swap_ && !s; ++j)
            if (swap_[(size_t) j].at.load() == Swap::kFree) s = &swap_[(size_t) j];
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
        s->at.store(Swap::kAsked);
        asked = true;
    }
    if (asked) {
        sched_plan_swaps();   // HYPER_SCHEDULE=1: one window over every ask this call made
        { std::lock_guard<std::mutex> l(swap_m_); }
        swap_cv_.notify_one();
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

void Engine::load(const Options& o) {
    const auto t_load = std::chrono::steady_clock::now();
    const auto since = [&t_load] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
    };
    // A second load() on this Engine replaces the mapping and the layer set: the prefetch thread from the first
    // load must stop before anything it reads moves, and its job, warm marks and views go with it.  A pool load
    // leaves prefetch_k_ set without a thread.  The block near the end of load() starts a fresh thread if the new
    // load asks for prefetch.
    if (pre_ready_ || prefetch_k_ > 0) {
        {
            std::lock_guard<std::mutex> l(pre_m_);
            pre_quit_ = true;
            pre_have_ = false;
        }
        pre_cv_.notify_all();
        if (pre_thread_.joinable()) pre_thread_.join();
        pre_job_.clear();
        pre_job_warm_.clear();
        pre_done_.clear();
        pre_warmed_.clear();
        views_.clear();
        pre_ready_ = false;
        prefetch_k_ = 0;
        hfree(h_ahead_);
        h_ahead_ = nullptr;
        ahead_dev_ = nullptr;   // the old buffer stays in dev_allocs_ and is freed at destruction
    }
    opt_ = o;
    cache_gen_ = opt_.expert_cache >= 2 ? 2 : 1;   // v2 is opt-in; anything else is today's v1
    if (const char* v = std::getenv("HYPER_CARD_ROUTING")) card_route_learn_ = std::atoi(v) == 1;
    card_seen_ = 0;        // a second load's card counters start over
    card_pending_ = 0;
    if (card_route_learn_)
        std::fprintf(stderr, "hyper: card routing is reported to the expert policy every 128 tokens\n");
    // Each family ships the swap its card work needs (kFamilies); --phase-swap overrides it, and 0,0 turns it off.
    if (opt_.phase_prefill_mib < 0) opt_.phase_prefill_mib = family_swap_prefill_mib_;
    if (opt_.phase_decode_mib < 0) opt_.phase_decode_mib = family_swap_decode_mib_;
    asked_reserve_mib_ = o.vram_reserve_mib;
    if (opt_.max_context < 16) throw std::runtime_error("the context must be at least 16 tokens");
    if (opt_.prompt_batch < 1 || opt_.prompt_batch > 4096)
        throw std::runtime_error("a prompt batch is 1 to 4096 tokens");
    if (opt_.stage_mib < 0) throw std::runtime_error("the staging buffer must be at least 1 MiB (0: the default)");
    if (opt_.stage_ahead < 0) throw std::runtime_error("the batch size to stage ahead from cannot be negative");
    if (opt_.expert_swaps < 0 || opt_.expert_swaps > 64)
        throw std::runtime_error("0 to 64 experts can be on their way into the cache at a time");
    if (opt_.window < 0 || opt_.window > 8)
        throw std::runtime_error("a window is 1 to 8 tokens, or 0 for the model's own");
    if (opt_.lock_experts && opt_.ram_experts_mib >= 0)
        throw std::runtime_error("--lock-experts locks every expert outside VRAM in RAM, so it does not go with "
                                 "--ram-experts-mib");
    if (opt_.tail_skip < 0) throw std::runtime_error("--tail-skip (HYPER_ROUTE_TAIL_SKIP) cannot be negative");
    if (!(opt_.skip_weight >= 0.f && opt_.skip_weight < 1.f))
        throw std::runtime_error("--skip-weight is a share of a token's experts' weight: 0 (off) up to below 1");
    if (!(opt_.cache_bias >= 0.f && opt_.cache_bias <= 16.f))
        throw std::runtime_error("--cache-bias is added to a router score: 0 (off) up to 16");
    if (opt_.dump || std::min(opt_.prompt_batch, opt_.max_context) == 1) opt_.window = 1;
    // HYPER_QWEN4_ROUTER_AHEAD names an arm that would score layer L's router during layer L-1.
    // Its input is not there yet: layer_head() builds the router's xn_ from the residual after
    // L's own attention, so the only router L-1 could score is L-1's own.  Refuse the arm by
    // name rather than route every layer from the layer below's input (runtime/router_ahead.hpp).
    if (const char* va = std::getenv("HYPER_QWEN4_ROUTER_AHEAD"); va && va[0] == '1' && va[1] == '\0') {
        if (qwen4::router_ahead_step(0).next < 0)
            throw std::runtime_error(std::string("HYPER_QWEN4_ROUTER_AHEAD is refused: ") +
                                     qwen4::router_ahead_refusal());
    }
    stage_ab_ = stage_ab_enabled();   // the staging path's control arm, read once here and not on the hot path
    const char* stream_stage = std::getenv("HYPER_STREAM_STAGE_KINDS");
    const bool requested_stream_stage = stream_stage && std::atoi(stream_stage) == 1;
    stream_stage_ = requested_stream_stage && stage_copy_streaming_available();
    if (requested_stream_stage)
        std::fprintf(stderr, "hyper: HYPER_STREAM_STAGE_KINDS: %s\n",
                     stream_stage_ ? "streaming CPU stores for expert staging" : "unsupported CPU build; stock copies");
    gg_ = std::make_unique<Shards>(opt_.model);
    // The first load of a Windows session pays for what every later load finds warm: the 16-23 GiB file opened and
    // its pages faulted in, the CUDA driver's context, and cuBLAS.  These lines name which one takes the time, so a
    // slow first start is a measured step and not a guess.
    std::fprintf(stderr, "hyper: load: model file opened in %.1f s\n", since());
    // The engine rotates with the file's rope.freq_base only.  A file that asks for a scaled rotation is refused by
    // name, with the key it carries: loading it unscaled would degrade past its training context with no message.
    const MetaValue* rope_orig = meta_in(*gg_, "rope.scaling.original_context_length");
    const std::string rope_scale = qwen4_meta::rope_refusal(
        meta_in(*gg_, "rope.scaling.type"), meta_in(*gg_, "rope.scaling.factor"), rope_orig,
        meta_in(*gg_, "context_length") ? (int64_t) meta_in(*gg_, "context_length")->u : 0);
    if (!rope_scale.empty()) throw std::runtime_error(opt_.model + ": " + rope_scale);
    if (!opt_.draft_model.empty() && opt_.draft && opt_.window != 1) dg_ = std::make_unique<Shards>(opt_.draft_model);
    // q4_0 is the format this fork tests and ships, and no --kv means it for Qwen4.
    if (!opt_.kv_given && opt_.kv_format == KvFmt::kQ4_0)
        std::fprintf(stderr, "hyper: --kv not given, using q4_0, the tested cache format\n");
    if (opt_.kv_rotate)
        std::fprintf(stderr, "hyper: --kv-rotate: every KV head is held in the orthonormal Hadamard basis\n");
    load_geometry();
    if (block_ != dg_.get()) dg_.reset();
    hi_ = end_ < 0 ? n_layer_ : end_;

    // HYPER_STAGED_TILE_KINDS=8,16,32: a prompt batch's staged experts go to llama.cpp's MMQ in size classes, the
    // experts of up to 8 rows in one launch, up to 16 in the next, up to 32 in the next, the rest in the last.  One
    // launch takes its tile width from its largest expert, and a tile computes that many columns whatever rows
    // are in them: with the median staged expert at 15 rows, a 64-column tile is 43% full.  The numbers are
    // ascending row counts.  The results are one launch's to the bit, except where llama.cpp's MMQ uses stream-k
    // (Mmq::split_exact()), which adds a row's partial sums in an order set by the launch's tile count.
    if (const char* v = std::getenv("HYPER_STAGED_TILE_KINDS"); v && *v) {
        std::vector<int> t;
        bool ok = true;
        for (const char* p = v; *p && ok;) {
            char* end = nullptr;
            const long x = std::strtol(p, &end, 10);
            ok = end != p && x > 0 && x < 100000 && (t.empty() || x > t.back()) && (*end == ',' || !*end) &&
                 (int) t.size() < kMaxStagedTiles - 1;
            t.push_back((int) x);
            p = *end ? end + 1 : end;
        }
        if (ok) {
            staged_tiles_ = t;
        } else {
            std::fprintf(stderr, "hyper: HYPER_STAGED_TILE_KINDS=%s is not ascending row counts a comma apart: "
                                 "ignored\n", v);
        }
    }
    // HYPER_FREEZE_EXPERTS=1: an answer's experts are the cache's as it was at the request's first token.  The
    // split between the card's experts and the CPU's (moe()) decides a layer's sums to the last bit - the two
    // paths add in different orders - so a greedy answer is a function of the request alone only while the split
    // is.  A freeze holds it still from the request's first token to its last: the followers' uploads are still
    // made and still arrive, but their slots are claimed only between requests, where nothing reads the cache.
    // What it costs: an expert the answer keeps using but that arrived after its first token is computed on the
    // CPU instead (the cache holds it, but the split is the first token's).  What it buys: greedy answers that
    // repeat bit for bit, which is what a test, a benchmark of quality or a comparison with another engine needs.
    freeze_experts_ = freeze_experts_asked_ = std::getenv("HYPER_FREEZE_EXPERTS") != nullptr;
    // HYPER_QWEN4_DRAFT_SYNC=1 arms the draft guard (runtime/draft_sync.hpp): a guess skips the drain before
    // draft_step() when that guess's cover() mapped or shrank nothing.  Unset or any other value is the path that
    // shipped: one drain a guess, before the step, whatever cover() did.
    if (const char* v = std::getenv("HYPER_QWEN4_DRAFT_SYNC")) draft_sync_guard_ = v[0] == '1' && v[1] == '\0';
    if (freeze_experts_)
        std::fprintf(stderr, "hyper: the experts' split is frozen for the engine's whole run "
                             "(HYPER_FREEZE_EXPERTS): greedy answers are a function of the request alone, "
                             "and the only cache change after load is the serve VRAM resize\n");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreate");
    st_ = st;
    for (void*& row : ev_row_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        row = ev;
    }
    ev_ = ev_row_[0];
    blas_ = blas_create(st_);
    std::fprintf(stderr, "hyper: load: CUDA and cuBLAS ready in %.1f s\n", since());
    // The card maps VRAM onto reserved addresses a piece at a time: the attention caches grow with the sequence,
    // and the expert cache has what a short one leaves (cover()).  With --kv-whole the attention caches are one
    // allocation each (kv_alloc()) and the expert cache still gives VRAM to other programs and takes it back
    // (mind_vram()): refilled in one allocation instead, it only ever got smaller.
    ck(cudaGetDevice(&device_), "cudaGetDevice");
    CUdevice dev = 0;
    int vmm = 0;
    if (cuDeviceGet(&dev, device_) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS && vmm) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;
        vmm_ = cuMemGetAllocationGranularity(&grain_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS &&
               grain_ > 0;
    }
    pool_on_ = opt_.vram_pool && vmm_ && opt_.kv_grow;
    if (opt_.vram_pool && !pool_on_)
        std::fprintf(stderr, "hyper: --vram-pool needs VMM and growing attention caches: off\n");
    if (pool_on_) pg_ = up_to(size_t(2) << 20, grain_);
    // HYPER_SPLIT_MOE=1: a bounded share of a decode call's misses is staged to VRAM and computed on the card
    // beside the CPU's (moe()).  Read once, as HYPER_FATTN_Q4 is; unset or any other value is the path without the
    // lane.  Off under the RAM pool, which owns the miss path, and when the card's experts are off.
    split_moe_ = split_moe_env() && opt_.gpu_experts && opt_.ram_experts_mib < 0;
    if (split_moe_)
        std::fprintf(stderr, "hyper: HYPER_SPLIT_MOE=1: up to %.0f%% of a decode call's experts outside VRAM "
                             "on the card\n", (double) split_share_ * 100.0);


    // the token table stays in the file, a row a token, and embed() reads a row in whatever type it has
    const TensorInfo* te = gg_->find("token_embd.weight");
    const ggml_type_traits* tt = te ? ggml_get_type_traits((ggml_type) te->type) : nullptr;
    if (!te || te->shape.size() != 2 || (int64_t) te->shape[0] != n_embd_ || (int64_t) te->shape[1] != n_vocab_ ||
        !tt || tt->blck_size <= 0 || n_embd_ % tt->blck_size != 0 || (te->type != kTypeF32 && !tt->to_float))
        throw std::runtime_error("token_embd.weight must be [" + std::to_string(n_embd_) + ", " +
                                 std::to_string(n_vocab_) + "] in a type ggml converts to floats, it is " +
                                 (te ? shape_of(*te) : "missing"));
    tok_row_ = gg_->payload(*te) / (size_t) n_vocab_;
    tok_type_ = te->type;
    tok_embd_ = gg_->data(*te);

    // twice: the first pass adds up the arena, the second fills it
    for (int pass = 0; pass < 2; ++pass) {
        const int n_all = n_layer_ + (block_layer_ ? 1 : 0);
        layers_.assign((size_t) n_all, Layer{});
        n_moe_ = 0;
        dense_at_ = 0;
        begin_pass();
        for (int il = 0; il < n_all; ++il) {
            if (runs(il)) load_layer(il);
            // The lab's load screen reads this line. Pass 0 only sizes the
            // arena, so the weights' own progress is pass 1 over the layers.
            if (pass == 1 && (il + 1 == n_all || ((il + 1) * 10) / n_all != (il * 10) / n_all))
                std::fprintf(stderr, "hyper: load: %d%% (weights)\n", ((il + 1) * 10 / n_all) * 10);
        }
        if (hi_ == n_layer_) {
            const char* norm_name = output_norm_name();
            const TensorInfo* norm = gg_->find(norm_name);
            if (const Names* a = norm ? nullptr : tensor_alias(norm_name))
                for (const char* other : a->other)
                    if (other && !norm) norm = gg_->find(other);
            out_norm_ = upload(norm, norm_name, output_norm_width(), 1, kF32);
            // a file without an output matrix ties the output to the token table
            const TensorInfo* head = gg_->find("output.weight");
            output_ = upload(head ? head : gg_->find("token_embd.weight"), "output.weight", n_embd_, n_vocab_,
                             kAnyMat);
        }
        if (draft_) load_drafter();
        if (pass == 0) {
            dense_bytes_ = dense_at_;
            dense_ = (uint8_t*) dmalloc(dense_bytes_ + 256, "the dense weights");
            zero_vram(dense_, dense_bytes_ + 256);   // between the tensors: kTail
        }
    }
    std::fprintf(stderr, "hyper: load: weights mapped in %.1f s\n", since());
    fill_cold_weight();   // the rating's per-layer visit count, once, before any ordering reads it

    // A guess needs the recurrent layers' state as it was before it.  The window scratch keeps at most kSnapPlaces
    // records whatever --window is (window_budget.hpp), so a longer window costs no more VRAM than four.  The
    // default is still four for a model whose every guess keeps a copy: that is a decode-speed choice now, not a
    // VRAM one.  A model without such layers pays nothing for a longer one.  The layers are counted by now.
    if (opt_.window == 0) opt_.window = recurrent_floats() == 0 || snaps_spread() ? 8 : 4;
    opt_.window = std::min({opt_.window, opt_.prompt_batch, opt_.max_context});
    // A model that guesses its own block runs every layer for it, so on one card.  Off unless HYPER_BLOCK_GUESS=1:
    // a call of a few tokens costs about as much more as it has tokens, each with experts of its own, and the block is
    // one more such call a round, so the policy asks for few (docs/BACKENDS.md).
    const char* bg = std::getenv("HYPER_BLOCK_GUESS");
    block_guess_ = bg && std::atoi(bg) == 1 && !draft_ && opt_.draft && opt_.window > 1 && block_mask() >= 0 &&
                   !split_;
    if (block_guess_) std::fprintf(stderr, "hyper: HYPER_BLOCK_GUESS: the model guesses its own blocks\n");
    alloc();
    std::fprintf(stderr, "hyper: load: caches in %.1f s\n", since());
    // The partner memory, once the layer shape is known.  A model too large for the fixed table leaves it empty, and
    // the partner term is zero; the rating still runs on hot and used.
    {
        uint16_t counts[ExpertHint::kMaxLayers];
        const int nl = std::min<int>((int) layers_.size(), ExpertHint::kMaxLayers);
        for (int l = 0; l < nl; ++l) counts[l] = layers_[(size_t) l].moe ? (uint16_t) n_expert_ : 0;
        hint_.init(nl, counts);
        // A model above the table's cap leaves it empty: no partner share, so the policy's prediction term is zero
        // and --expert-stage-mib has no candidate.  Say so once, rather than let a stage arm look inert.
        int hint_total = 0;
        for (int l = 0; l < nl; ++l) hint_total += (int) counts[l];
        if (hint_.layers() == 0 && hint_total > 0)
            std::fprintf(stderr,
                         "hyper: partner table: %d experts in %d layers is above the %d it holds; co-activation "
                         "prediction and expert staging are off for this model\n",
                         hint_total, nl, ExpertHint::kMaxExpertsTotal);
    }
    // The profile: format 2 carries the task rating (hot) and the lifetime rating (used); version 1 carries the counts
    // only and loads as used with hot 0.  A format 2 file whose identity is another model is refused, cold start.
    // Start from nothing every load: a reused Engine must never carry another model's seeds into this one.
    profile_state_ = 0;
    profile_saved_ = 0;
    prior_.clear();
    recent_.clear();
    // The heat map, on by default (owner order 2026-12-08): the tiered brain's decayed heat, persisted beside the
    // profile under the same identity.  HYPER_HEATMAP=0 is the control arm and changes no byte and no number;
    // HYPER_HEATMAP=<path> keeps it on at another file; HYPER_HEATMAP_EVERY=<written tokens> writes it during a long
    // run too (unset or 0: at unload only).  Read once, here, so every branch below sees one setting.
    heat_prior_.clear();
    heat_runs_ = 0;
    heat_at_ = 0;
    {
        const char* arm = std::getenv("HYPER_HEATMAP");
        heat_on_ = !(arm && arm[0] == '0' && arm[1] == '\0');
        heat_path_ = opt_.profile.empty() ? std::string() : opt_.profile + ".heat";
        if (heat_on_ && arm && arm[0] != '\0' && !(arm[0] == '1' && arm[1] == '\0')) heat_path_ = arm;
        heat_on_ = heat_on_ && !heat_path_.empty() && gg_ != nullptr;
        const char* every = std::getenv("HYPER_HEATMAP_EVERY");
        const long long n = every ? std::atoll(every) : 0;
        heat_every_ = n > 0 ? (size_t) n : 0;
    }
    // The one identity both expert files are keyed by: bytes, arch, shape and the 12 MiB sample.  Taken once, so the
    // profile and the heat map can never disagree about which GGUF they belong to.
    const bool have_id = gg_ != nullptr && (!opt_.profile.empty() || heat_on_);
    model_sample_ = have_id ? model_sample(gg_->views(), gg_->bytes()) : std::string();
    if (!opt_.profile.empty()) {
        std::error_code ec;
        if (!std::filesystem::exists(opt_.profile, ec)) {
            profile_state_ = 0;   // no file
        } else {
            ProfileId want;
            want.bytes = gg_->bytes();
            want.arch = family_log_ ? family_log_ : "";
            want.layer = n_moe_;
            want.expert = n_expert_;
            want.routed = n_used_;
            want.sample = model_sample_;
            bool match = false, records_ok = false;
            int64_t saved = 0;
            ProfileId seen;
            if (read_profile2(opt_.profile, want, (int) layers_.size(), n_expert_, prior_, recent_, match, saved, seen,
                              records_ok)) {
                profile_saved_ = saved;
                if (!records_ok) {   // a version 2 header with no usable records
                    profile_state_ = 3;
                    prior_.clear();
                    recent_.clear();
                } else if (match) {
                    profile_state_ = 1;
                } else {
                    profile_state_ = 2;   // another build's: never seed from it
                    prior_.clear();
                    recent_.clear();
                }
            } else {
                // version 1 ("layer expert count"): it loads as used with hot 0, and upgrades on the next save.
                read_profile(opt_.profile, (int) layers_.size(), n_expert_, prior_);
                const bool any = std::any_of(prior_.begin(), prior_.end(), [](int64_t v) { return v > 0; });
                profile_state_ = any ? 1 : 3;
                if (!any) {
                    prior_.clear();
                    recent_.clear();
                }
            }
        }
    }
    // The heat map, read before the cache is filled so its hot rows seed the policy the fill orders by (init_policy(),
    // reached from fill_expert_cache() below).  A file for another model is one line and nothing else; a missing one
    // is silent, because the first unload writes it.  The identity is the profile's, so the two files cannot drift.
    if (heat_on_ && have_id) load_heat_map(heat_path_, gg_->bytes(), family_log_ ? family_log_ : "", model_sample_);
    // Seed recent_ (hot) from the profile so the load order, the warm and the hold follow the last task; start_swaps()
    // keeps a sized recent_ instead of zeroing it.
    std::fprintf(stderr, "hyper: load: profile read in %.1f s\n", since());
    {
        const size_t ne_all = layers_.size() * (size_t) n_expert_;
        if (recent_.size() != ne_all) recent_.assign(ne_all, 0.f);
    }
    warm_on_load_ = true;
    fill_expert_cache();
    std::fprintf(stderr, "hyper: load: expert cache in %.1f s\n", since());
    ensure_stage();
    // The weights and the expert cache are written on st_ now (h2d(), zero_vram()): the load is not over until
    // those are done, so that everything after it - a read of what the cache holds, the first request's cover()
    // mapping the attention caches - finds what it expects.
    ck(cudaStreamSynchronize(cs(st_)), "the load");
    // The card has the dense weights now, and the CPU does not read them again.
    for (const auto& [p, n] : uploaded_) drop_pages(p, n);
    uploaded_ = {};
    // The Heat Map starts from the cache as the load left it, not from the file of the last session.
    write_live_heat();
    // A card of a split that has less free beside its layers than the reserve it keeps by default runs out of VRAM
    // in a later request, where one card alone can do nothing else.  It may be that another program held VRAM when
    // the split was made.  A larger reserve asked for (--vram-reserve-mib) only leaves the card without experts.
    if (split_ && !exp_) {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const int need = default_reserve_mib(total_b, ram_tight_);
        if (free_b <= (size_t(need) << 20))
            throw std::runtime_error("layers " + std::to_string(lo_) + " to " + std::to_string(hi_ - 1) + " leave " +
                                     std::to_string(free_b >> 20) + " MiB of VRAM free, less than the " +
                                     std::to_string(need) + " MiB the card needs beside them: give it fewer layers "
                                     "(--layer-split), or free VRAM another program holds");
    }
    // A card that holds every expert has VRAM to spare, and the attention caches take the whole context's rows
    // there now when they fit: VRAM left free is what another program takes, and the caches would then grow out of
    // the expert cache (cover()), which does not get it back when that program ends.  A piece of the expert cache
    // (kArenaPiece) is the margin, so that cover() cuts nothing.
    if (!kv_.empty() && all_cached()) {
        size_t more = 0;
        for (const Kv& k : kv_) more += k.reserved - k.mapped;
        for (const Seq& q : seqs_)
            for (const Kv& k : q.kv) more += k.reserved - k.mapped;
        if ((int64_t) ((more + kArenaPiece) >> 20) + reserve_mib_ <= vram_free_mib()) {
            for (int s = sequences() - 1; s >= 0; --s) {   // ends with the first one bound
                if (s != bound_) {
                    park_bound();
                    take_bound(s);
                }
                cover(opt_.max_context);
            }
        }
    }
    const int threads = opt_.threads > 0 ? opt_.threads : default_threads();
    mind_memory();
    // The card's expert set is final now (mind_memory() grows the cache): warm the RAM side, the experts it does not
    // hold, and only those.  The thread is joined below, before READY.
    start_warm(false);
    // the routed experts in the mapped files, and of them the ones the CPU reads through the mapping: those the
    // card does not have, as many as Options::ram_experts_mib keeps
    std::vector<std::pair<const uint8_t*, size_t>> spans;
    const auto to = [](auto& v) { return [&v](const uint8_t* p, size_t n) { v.emplace_back(p, n); }; };
    outside_bytes_ = 0;
    for (const Layer& L : layers_)
        if (L.moe)
            expert_runs(L, n_expert_, [&](int e) { return !L.slot[(size_t) e]; },
                        [&](const uint8_t*, size_t n) { outside_bytes_ += n; });
    // Options::ram_experts_mib below -1, the default: every expert outside VRAM in RAM when they fit in what is free,
    // with kRamHeadroom left for the rest of the process; else a budget of what is free less that.  Through the
    // mapping, experts that do not fit are read back a fault at a time: on the lab's machine held to 12 GB, a
    // UD-Q3_K_M wrote 51, 73 and 99 tokens/s (a chat, after a 24,000-token prompt, a chat again) with every expert
    // mapped and 61, 88 and 120 with a budget of 6 GiB.
    // The pool the engine builds: an explicit --ram-experts-mib wins, -1 stays the mapping path the operator's A/B
    // uses, and -2 (the default adaptive hold) takes the pool plan_memory() sized in fill_expert_cache(); when the
    // plan finds no pool, the file stays mapped as it always was: VRAM takes the experts that fit and the CPU reads
    // the rest through the mapping, with no second copy in RAM.
    const bool policy_pool = opt_.ram_experts_mib == -2 && policy_ram_pool_mib_ > 0;
    const int64_t ram_pool_mib = opt_.ram_experts_mib >= 0 ? opt_.ram_experts_mib
                                : policy_pool ? policy_ram_pool_mib_ : opt_.ram_experts_mib;
    // ram_keep() and hold_experts() read Options::ram_experts_mib, so the plan's pool is settled into it here - what
    // ram_experts_mib() documents as "as load() settled it" - and the RAM outside the slots splits the same budget.
    if (ram_pool_mib >= 0) opt_.ram_experts_mib = ram_pool_mib;
    if (ram_pool_mib >= 0) {
        // each size of slot takes the share of the budget its experts outside VRAM have of all of those
        pool_size_of_.assign(layers_.size(), 0);
        std::vector<size_t> outside;   // by size
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t b = (L.gu2() + L.d_bytes + 63) / 64 * 64;
            size_t c = 0;
            while (c < pool_sizes_.size() && pool_sizes_[c].bytes != b) ++c;
            if (c == pool_sizes_.size()) {
                pool_sizes_.push_back({b, 0, 0, 0, 0});
                outside.push_back(0);
            }
            pool_size_of_[il] = (uint8_t) c;
            for (int e = 0; e < n_expert_; ++e) outside[c] += L.slot[(size_t) e] ? 0 : b;
        }
        const size_t want = ((size_t) ram_pool_mib << 20) / 4;   // a quarter of the budget; kept_ has the rest
        size_t all = 0, slots = 0;
        for (size_t b : outside) all += b;
        for (size_t c = 0; c < pool_sizes_.size(); ++c) {
            // a call's experts are of one layer, so one size; one that finds every slot of its size held by this
            // call and the next goes through the mapping (pool_take())
            PoolSize& z = pool_sizes_[c];
            const double part = all ? (double) outside[c] / (double) all : 0.0;
            z.n = std::max<size_t>((size_t) ((double) want * part) / z.bytes, 64);
            const size_t turn = std::min(z.n, (size_t) 2 * kCpuRows * kMaxUsed);   // a call's and the next one's
            z.prot_max = z.n - std::max(turn, z.n / 4);
            z.first = slots;
            z.at = pool_bytes_;
            slots += z.n;
            pool_bytes_ += z.n * z.bytes;
        }
        pool_.reset(new uint8_t[pool_bytes_]);
        pool_of_.assign(layers_.size() * (size_t) n_expert_, -1);
        pool_who_.assign(slots, -1);
        pool_tick_.assign(slots, 0);
        pool_ref_.assign(slots, 0);
        pool_prot_.assign(slots, 0);
        pool_pin_.assign(slots, 0);
        prompt_use_.assign(layers_.size() * (size_t) n_expert_, 0.f);
        pool_pending_.reset(new std::atomic<int>[slots]);
        pool_failed_.reset(new std::atomic<uint8_t>[slots]);
        for (size_t v = 0; v < slots; ++v) pool_pending_[v].store(0), pool_failed_[v].store(0);
        // 8: on the laptop 4 left a call waiting for its reads 8% longer; 12 were no better than 8
        for (int t = 0; t < 8; ++t) pool_threads_.emplace_back([this] { pool_loop(); });
        pool_state_.reset(new std::atomic<uint8_t>[slots]);
        for (size_t s = 0; s < slots; ++s) pool_state_[s].store(0);
        // The next layer's top 8: the best of 0, 8, 12 and 16, and of 8 with the layer after's top 8 as well.  When
        // the pool is the plan's (the operator named no budget), the plan's own depth applies, clamped to the 1..4
        // the lookahead was measured for; the buffers below stay sized for 8 parts, as they always were.
        prefetch_k_ = policy_pool && policy_prefetch_depth_ > 0
                          ? std::clamp(policy_prefetch_depth_, 1, 4) : 8;
        const size_t part = 16 * (size_t) n_expert_;   // a part's rows: up to 16
        ahead_dev_ = (float*) dmalloc(8 * part * sizeof(float), "scratch");
        h_ahead_ = (float*) hmalloc(8 * part * sizeof(float), "pinned memory");
    }
    const std::vector<uint8_t> keep = ram_keep();
    if (ram_pool_mib >= 0) {
        kept_ = keep;
        for (const Shards* sh : {gg_.get(), dg_.get()}) {
            if (!sh) continue;
            const auto v = sh->views();
            for (size_t i = 0; i < v.size(); ++i)
                if (v[i].first) views_.push_back({v[i].first, v[i].second, sh->paths()[i]});
        }
    }
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        expert_bytes(L, 0, n_expert_, to(spans));
    }
    if (!workers_) {   // a later card's engine has the first one's
        if (opt_.stay_near) {   // before any thread that reads the experts is started
            std::vector<std::string> files = gg_->paths();
            if (dg_) files.insert(files.end(), dg_->paths().begin(), dg_->paths().end());
            node_ = stay_near(spans, files, threads, node_share_);
        }
        workers_ = std::make_shared<Workers>(threads);
    }
    route_tmp_.assign((size_t) workers_->threads() * 2 * n_expert_, 0.f);
    if (opt_.cache_bias > 0.f) bias_rl_.assign((size_t) n_expert_, 0.f);
    start_swaps();
    reset();
    std::vector<std::pair<int, int>> outside;
    if (opt_.lock_experts) {
        locked_.assign(layers_.size() * (size_t) n_expert_, 0);
        for (size_t il = 0; il < layers_.size(); ++il)
            for (int e = 0; layers_[il].moe && e < n_expert_; ++e)
                if (!layers_[il].slot[(size_t) e]) outside.emplace_back((int) il, e);
    }
    // nothing is read from the files when every expert is in VRAM
    if (warm_thread_.joinable()) {
        warm_thread_.join();
        warm_on_load_ = false;
        const double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_started_).count();
        std::fprintf(stderr, "hyper: load: 100%% (warm)\n");
        std::fprintf(stderr, "hyper: load: %.1f GiB warm in %.1f s\n", (double) warm_.total / (1 << 30), ws);
        warm_spans_.clear();
        if (!outside.empty()) lock_outside(outside, " (--lock-experts)");
        else hold_experts();
    } else if (!all_cached()) {
        // No thread ran (the card had no room to fill, or a resize): read the
        // same chosen set on this thread. One copy, the file's own pages.
        start_warm(true);
        if (!warm_spans_.empty()) {
            std::fprintf(stderr, "hyper: load: 100%% (warm)\n");
            std::fprintf(stderr, "hyper: load: %.1f GiB warm in %.1f s\n", (double) warm_.total / (1 << 30),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_started_).count());
            warm_spans_.clear();
        }
        if (!outside.empty()) lock_outside(outside, " (--lock-experts)");
        else hold_experts();
    } else {
        hold_experts();
    }
    warm_on_load_ = false;
    refresh_scores();
    refresh_partners();
    report_rating();
    // HYPER_PREFETCH=1: with no RAM pool, moe_router() also scores the next MoE layer's router, and a thread of
    // the engine's reads that layer's likeliest experts through the file cache while this layer is computed. The
    // CPU's read of them then finds the pages warm. No slot, no lock, no copy kept: the thread holds one buffer
    // and drops it. Unset, prefetch_k_ stays 0 and none of this runs.
    if (!pool_ && !all_cached() && prefetch_wanted() && !pre_ready_) {
        prefetch_k_ = 4;                              // the next layer's best four experts of each token
        const size_t part = 16 * (size_t) n_expert_;  // a part's rows: up to 16
        ahead_dev_ = (float*) dmalloc(8 * part * sizeof(float), "scratch");
        h_ahead_ = (float*) hmalloc(8 * part * sizeof(float), "pinned memory");
        pre_warmed_.assign(layers_.size() * (size_t) n_expert_, 0);
        // read_file() reads through the view it is given: the files' bytes, as read_file() has them for a pool
        views_.clear();
        for (const Shards* sh : {gg_.get(), dg_.get()}) {
            if (!sh) continue;
            const auto v = sh->views();
            for (size_t i = 0; i < v.size(); ++i)
                if (v[i].first) views_.push_back({v[i].first, v[i].second, sh->paths()[i]});
        }
        pre_quit_ = false;   // a prior load() left it true when it stopped that load's thread
        pre_thread_ = std::thread([this] { prefetch_loop(); });
        pre_ready_ = true;
    }
    // HYPER_BRAIN=1: the conductor, built only where its actions can land - a pool with slots, and the lookahead
    // buffers that carry the prediction.  Off, or without either, brain_on_ stays false and every branch in this
    // file is one bool test.  The cadence is the tier machine's own: moe() steps the conductor once per routed
    // layer, the conductor advances its clock and decays heat once per token group (layers_per_token), and it runs
    // adapt() once every brain_every_ written tokens.
    {
        const char* v = std::getenv("HYPER_BRAIN");
        const bool arm = v && v[0] == '1' && v[1] == '\0';
        if (arm && pool_ && prefetch_k_ > 0 && h_ahead_ && ahead_dev_ && n_used_ <= kMaxUsed) {
            conductor_ = std::make_unique<hyper::expert_brain::Conductor>(n_layer_, n_expert_);
            brain_resident_.assign((size_t) n_layer_ * (size_t) n_expert_, 0);
            brain_cand_.assign((size_t) 16 * (size_t) kMaxUsed, 0);
            brain_score_.assign((size_t) 16 * (size_t) kMaxUsed, 0.f);
            const char* e = std::getenv("HYPER_BRAIN_EVERY");
            const int every = e ? std::atoi(e) : 0;
            brain_every_ = every > 0 ? every : 256;
            conductor_->set_layer_cadence(n_moe_ > 0 ? n_moe_ : 1, brain_every_);
            brain_on_ = true;
        }
    }
    // The census, once, after every class is sized: this is the one-shot site (CENSUS-MAP.md (a)).
    // One std::string, no card, no clock; the detail flag is read here and never again.
    net_detail_ = std::getenv("HYPER_NETLOAD_DETAIL") != nullptr;
    census_classes();
    std::fprintf(stderr, "%s\n", net_load::Report().line(net_load_).c_str());
    // HYPER_SCHEDULE=1: the transfer scheduler, read once, here, with the rest of the load-time arms.  Off,
    // schedule_on_ stays false and every site below takes the path it already had.  The three sub-knobs are
    // tuning values with the module's own defaults behind them, never a claim: the lane is bytes a
    // millisecond measured by nobody yet (ESTIMATE), and a layer's time is the conductor's ESTIMATE.
    schedule_on_ = [] {
        const char* v = std::getenv("HYPER_SCHEDULE");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    if (schedule_on_) {
        sched_t0_ = std::chrono::steady_clock::now();   // the arm's clock origin; read only when it is on
        if (const char* b = std::getenv("HYPER_SCHEDULE_BW")) {
            const double bw = std::atof(b);
            if (bw > 0.0) sched_.set_bandwidth(bw);
        }
        if (const char* m = std::getenv("HYPER_SCHEDULE_LAYER_MS")) {
            const double ms = std::atof(m);
            if (ms > 0.0) sched_layer_ms_ = ms;
        }
        if (const char* f = std::getenv("HYPER_SCHEDULE_SAFETY")) {
            const double safety = std::atof(f);
            if (safety >= 0.0) sched_.set_safety_fraction(safety);
        }
    }
}

// The census: one row a memory class, from the member each class maps to (CENSUS-MAP.md).  A class
// with no owner member yet keeps its row at 0 - a zero row is honest, an absent row is not.  O(classes):
// twenty add() calls, no allocation, no card, no clock; it runs at load and once an answer, never a token.
// Tier and reclaimable follow the census: Dense/GlobalDense/SharedExpert/MtpWeights are must-residencies,
// the routed experts, KV, indexer halves, staging and PLE row cache are reclaimable, and every class with
// no engine owner (Vision, Tokenizer, Process, PageCache, CudaContext, PinnedHost) is reported, not guessed.
void Engine::census_classes() {
    net_load_.n = 0;
    net_load_.add(net_load::ClassId::Dense, net_load::Tier::Vram, dense_bytes_, false);
    net_load_.add(net_load::ClassId::GlobalDense, net_load::Tier::Vram, 0, false);        // no owner field yet (census): inside dense_bytes_
    net_load_.add(net_load::ClassId::RoutedExpert, net_load::Tier::Vram, exp_at_, true);  // the resident arena
    net_load_.add(net_load::ClassId::SharedExpert, net_load::Tier::Vram, 0, false);       // no owner field yet (census): inside dense_bytes_
    net_load_.add(net_load::ClassId::Ple, net_load::Tier::Nvme, net_ple_cache_bytes(), true);  // row cache only, never the mapping
    unsigned long long kv_mapped = 0;
    for (const Kv& k : kv_) kv_mapped += k.mapped;   // what cover() has mapped now, not the reservation
    net_load_.add(net_load::ClassId::KvMain, net_load::Tier::Vram, kv_mapped, true);
    net_load_.add(net_load::ClassId::KvIndexerRaw, net_load::Tier::Vram, 0, true);        // no owner field yet (census)
    net_load_.add(net_load::ClassId::KvIndexerPooled, net_load::Tier::Vram, 0, true);     // no owner field yet (census)
    net_load_.add(net_load::ClassId::KvDraft, net_load::Tier::Vram, 0, true);             // no owner field yet (census): in kv_
    net_load_.add(net_load::ClassId::MtpWeights, net_load::Tier::Vram, 0, false);         // no owner field yet (census): inside dense_bytes_
    net_load_.add(net_load::ClassId::Vision, net_load::Tier::Ram, 0, true);               // no owner field yet (census): main.cpp owns it
    net_load_.add(net_load::ClassId::GdnState, net_load::Tier::Vram, state_n_ * sizeof(float), false);
    net_load_.add(net_load::ClassId::Scratch, net_load::Tier::Vram, scratch_at_ * sizeof(float), false);
    net_load_.add(net_load::ClassId::Staging, net_load::Tier::Vram, stage_bytes_, true);
    net_load_.add(net_load::ClassId::ExpertStaging, net_load::Tier::Vram, 0, true);       // same buffer as Staging (census)
    net_load_.add(net_load::ClassId::CudaContext, net_load::Tier::Vram, 0, false);        // no owner field yet (census): the driver owns it
    net_load_.add(net_load::ClassId::PinnedHost, net_load::Tier::Ram, 0, false);          // no owner field yet (census): host_allocs_ keeps pointers, not bytes
    net_load_.add(net_load::ClassId::PageCache, net_load::Tier::Ram, 0, true);            // no owner field yet (census): the OS owns it
    net_load_.add(net_load::ClassId::Process, net_load::Tier::Ram, 0, false);             // no owner field yet (census): no RSS query
    net_load_.add(net_load::ClassId::Tokenizer, net_load::Tier::Ram, 0, true);            // no owner field yet (census): the server owns it
}

void Engine::load_drafter() {
    check_draft_block();
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = part("nextn.hnorm.weight", n_embd_, 1, kF32);
    // without a norm of its own, the block's output goes through the model's
    d_head_ = tensor(n_layer_, "nextn.shared_head_norm.weight")
                  ? part("nextn.shared_head_norm.weight", n_embd_, 1, kF32)
                  : out_norm_;
}

// Per-token buffers hold rows_ tokens, row after row.
void Engine::shared_scratch() {
    const size_t n = (size_t) rows_, e = n * n_embd_;
    const size_t ff = n * std::max({n_ff_, n_ff_shexp_, 2 * n_ff_exp_});
    // the draft block works in it too (draft_input()); read() keeps two calls' rows in it; a family that carries
    // rows between layer runs gets its carry_rows() rows after each call's token rows
    const size_t per_row = (size_t) std::max(streams(), draft_ ? 3 : 1) * n_embd_ +
                           (size_t) carry_rows() * n_embd_;
    r_ = fbuf((size_t) (read_rows_ > rows_ ? 2 : 1) * rows_ * per_row);
    cur_ = fbuf(e);
    xn_ = fbuf(e);
    ao_ = fbuf(e);
    fo_ = fbuf(e);
    g_ = fbuf(ff);   // a routed expert's gate and up rows come out of one launch, back to back
    u_ = fbuf(ff);
    h_ = fbuf(ff);
    d_ = fbuf((size_t) card_rows() * n_embd_);   // the routed experts of a few tokens, until they are added up
    rl_ = fbuf(n * n_expert_);
    logits_ = fbuf((size_t) n_vocab_);
    if (rows_ >= kStageRows && bf16_max_ > 0) wf_ = fbuf(bf16_max_);   // a BF16 matrix as floats, for lin()
    // HYPER_QWEN4_SPLITK: a persistent buffer for the split-K partials, never a per-call cudaMalloc (a decode launch
    // can run inside a recorded graph, where an allocation is illegal).  8 partials a row for up to three tokens
    // covers the head at one column (n_vocab rows) and every dense matrix at three, whose widest is 12288 rows.
    if (kernels::native_mmvq_splitk() > 1) {
        splitk_floats_ = (size_t) 8 * (size_t) std::max<size_t>((size_t) n_vocab_, 3 * 32768);
        splitk_ = fbuf(splitk_floats_);
    }
    if (mmq_) {
        const size_t rr = n * n_used_;
        gu_ = fbuf(rr * 2 * n_ff_exp_);
        hx_ = fbuf(rr * n_ff_exp_);
        dx_ = fbuf(rr * n_embd_);
        hf_ = fbuf(rr);
    }
}

// The sequence's state, the caches and every buffer, once the weights are known.
void Engine::alloc() {
    // --dump-layers prints one token's stages
    rows_ = opt_.dump ? 1 : std::min(opt_.prompt_batch, opt_.max_context);
    const size_t most = std::min<size_t>(kReadBytes / ((size_t) streams() * n_embd_ * sizeof(float)), opt_.max_context);
    read_rows_ = rows_ < kStageRows ? rows_ : std::max(rows_, (int) most / rows_ * rows_);
    rec_n_ = recurrent_floats();
    state_n_ = rec_n_ + (draft_ ? (size_t) n_embd_ : 0);
    const size_t state_floats = state_n_ + (draft_ ? (size_t) rows_ * n_embd_ : 0);
    state_ = (float*) dmalloc(state_floats * sizeof(float), "the recurrent state");
    if (draft_) {
        hn_ = state_ + rec_n_;
        h_guess_ = (Likeliest*) hmalloc(sizeof(Likeliest), "pinned memory");   // likeliest() writes it
    }
    if (block_guess_) h_block_ = (Likeliest*) hmalloc((size_t) opt_.window * sizeof(Likeliest), "pinned memory");
    // window(): the state after tokens of it, for keep(), and every token's logits.  Sized for the widest window,
    // not for --window: the scratch is allocated before the expert cache is sized, and a smaller --window must not
    // leave the card more experts (that changes the GPU/CPU split, and with it the answer).  The snapshot places
    // are capped at kSnapPlaces for every model, so the default window's footprint is what it was before the
    // widest-window sizing and a longer window no longer takes four extra records out of the expert cache.
    snap_places_ = hyper::core::window_snap_places(opt_.window, snaps_spread(), kSnapPlaces);
    if (snap_places_ > 0)
        snap_ = (float*) dmalloc(size_t(snap_places_) * rec_n_ * sizeof(float), "the recurrent state");
    // step() with guesses: every sequence's state after its first row
    if (opt_.batch_mtp && opt_.batch > 0 && rec_n_ > 0)
        step_snap_ = (float*) dmalloc(size_t(opt_.batch + 1) * rec_n_ * sizeof(float), "the recurrent state");
    if (opt_.batch_mtp && opt_.batch > 0 && draft_) {
        // keep_step() gathers up to two rows a sequence (its token and the kept guess), not one
        step_h_ = (float*) dmalloc(hyper::core::step_rows_capacity(opt_.batch + 1) * n_embd_ * sizeof(float),
                                   "scratch");
        h_guesses_ = (Likeliest*) hmalloc(size_t(opt_.batch + 1) * sizeof(Likeliest), "pinned memory");
    }
    // window()'s, step()'s (two rows a sequence with guesses); the window part is the widest, as the snapshots are
    const size_t logit_rows = hyper::core::window_logit_rows(opt_.window, opt_.batch, opt_.batch_mtp);
    wlogits_ = (float*) dmalloc(logit_rows * n_vocab_ * sizeof(float), "scratch");
    h_wlogits_ = (float*) hmalloc(logit_rows * n_vocab_ * sizeof(float), "pinned memory");
    alloc_caches();
    cover(1);   // a short conversation's rows, before the expert cache is sized
    // --batch: the other sequences, each with a state and caches of its own (bind())
    seqs_.resize((size_t) opt_.batch + 1);
    for (int s = 1; s <= opt_.batch; ++s) {
        park_bound();
        bound_ = s;
        pos_ = kv_rows_ = kv_reach_ = 0;
        ahead_pos_ = -1;
        state_ = (float*) dmalloc(state_floats * sizeof(float), "the recurrent state");
        ck(cudaMemset(state_, 0, state_n_ * sizeof(float)), "the recurrent state");
        if (draft_) hn_ = state_ + rec_n_;
        alloc_caches();
        cover(1);
    }
    if (bound_ != 0) {
        park_bound();
        take_bound(0);
    }

    // A prompt batch runs a layer's routed experts through MMQ when the card has a tile for each of their types
    // (batched()).  The model's layers: the draft block's experts never run a batch at a time.
    const size_t n = (size_t) rows_;
    bool tiles = false, mixed_tiles = false;
    size_t one_expert = 0;
    for (int il = 0; il < n_layer_; ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.moe) continue;
        // a mixed layer multiplies gate and up apart (moe_rows()), each a matrix of n_ff rows
        // admits(), not fits(): the chosen tile must also have a case in this binary, or mul_mat_q_case() aborts
        // on a card the build was not made for (kernels/mmq_tile.hpp).  False takes the native expert path below.
        const bool gu_fits = L.mixed() ? Mmq::admits((int) L.gu_type, n_ff_exp_, n_embd_) &&
                                             Mmq::admits((int) L.u_type, n_ff_exp_, n_embd_)
                                       : Mmq::admits((int) L.gu_type, 2 * n_ff_exp_, n_embd_);
        L.mmq = opt_.gpu_experts && rows_ >= kStageRows && gu_fits && Mmq::admits((int) L.d_type, n_embd_, n_ff_exp_);
        tiles = tiles || L.mmq;
        mixed_tiles = mixed_tiles || (L.mmq && L.mixed());
        one_expert = std::max(one_expert, L.gu_step + L.d_bytes);
    }
    // The staged experts default to the cached experts' size classes where a split by group is bit-identical
    // (experts/moe_group.hpp's staged_tiles_default()).  On a stream-k card the extra launches reorder a row's
    // partial sums, so the default stays one class and HYPER_STAGED_TILE_KINDS is the arm.  This is read after the
    // env parse so an explicit arm always wins.
    if (tiles && staged_tiles_.empty()) {
        bool exact = true;
        for (int il = 0; il < n_layer_ && exact; ++il) {
            const Layer& L = layers_[(size_t) il];
            if (!L.moe || !L.mmq) continue;
            const int64_t gu_rows = L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_;
            exact = Mmq::split_exact((int) L.gu_type, gu_rows) && Mmq::split_exact((int) L.d_type, n_embd_);
            if (L.mixed()) exact = exact && Mmq::split_exact((int) L.u_type, n_ff_exp_);
        }
        staged_tiles_ = qwen4::staged_tiles_default(exact);
    }
    if (tiles) mmq_ = std::make_unique<Mmq>();

    shared_scratch();   // the first pass only counts
    assign_scratch();
    scratch_ = (float*) dmalloc(scratch_at_ * sizeof(float), "scratch");
    scratch_at_ = 0;
    shared_scratch();
    assign_scratch();

    const int q_max = std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, widest(), streams() * n_embd_, 256});
    xq_ = dmalloc(n * kernels::native_q8_1_bytes(n_embd_), "scratch");
    q8_ = dmalloc(n * kernels::native_q8_1_bytes((q_max + 255) / 256 * 256), "scratch");

    h_r_ = (float*) hmalloc(n * streams() * n_embd_ * sizeof(float), "pinned memory");
    const size_t at_rows = (size_t) std::max(opt_.window, opt_.batch + 1);   // window()'s tokens, step()'s
    at_ = (long long*) dmalloc(at_rows * 2 * sizeof(long long), "scratch");
    h_at_ = (long long*) hmalloc(at_rows * 2 * sizeof(long long), "pinned memory");
    h_rl_ = (float*) hmalloc(n * n_expert_ * sizeof(float), "pinned memory");
    h_x_ = (float*) hmalloc(n * n_embd_ * sizeof(float), "pinned memory");
    h_cpu_ = (float*) hmalloc(n * n_embd_ * sizeof(float), "pinned memory");
    d_cpu_ = (float*) dmalloc(n * n_embd_ * sizeof(float), "scratch");
    h_logits_ = (float*) hmalloc((size_t) n_vocab_ * sizeof(float), "pinned memory");

    if (mmq_) {
        const size_t rr = n * n_used_,
                     tab = (3 * rr + 3 * (size_t) n_expert_ + 3 + kClasses * ((size_t) n_expert_ + 1) +
                            2 * kMaxStagedTiles * (2 * (size_t) n_expert_ + 2)) * sizeof(int32_t);
        mq_ = dmalloc(Mmq::q8_bytes((int64_t) rr, n_embd_), "scratch");
        mq2_ = dmalloc(Mmq::q8_bytes((int64_t) rr, n_ff_exp_), "scratch");
        if (mixed_tiles) mqu_ = dmalloc(Mmq::q8_bytes((int64_t) rr, n_embd_), "scratch");
        mqx_ = dmalloc(Mmq::q8_bytes(rows_, q_max), "scratch");
        d_ids_ = (int32_t*) dmalloc(rr * sizeof(int32_t), "scratch");
        d_wts_ = (float*) dmalloc(rr * sizeof(float), "scratch");
        h_ids_ = (int32_t*) hmalloc(rr * sizeof(int32_t), "pinned memory");
        // HYPER_CARD_ROUTING: every layer's routed experts, one copy back per card-routed call.  n_layer_ is every
        // MoE layer card_moe()/moe_card() ever reports (il < hi_ <= n_layer_); the draft block's layer is never one.
        h_card_ids_ = (int32_t*) hmalloc((size_t) n_layer_ * kStageRows * n_used_ * sizeof(int32_t), "pinned memory");
        d_slots_ = (void**) dmalloc((size_t) n_layer_ * n_expert_ * sizeof(void*), "scratch");
        tab_ = (int32_t*) dmalloc(tab, "scratch");
        h_tab_ = (int32_t*) hmalloc(tab, "pinned memory");
        iota_ = (int32_t*) dmalloc(rr * sizeof(int32_t), "scratch");
        d_ex_ = (int32_t*) dmalloc(rr * sizeof(int32_t), "scratch");
        h_ex_ = (int32_t*) hmalloc(rr * sizeof(int32_t), "pinned memory");
        // The card's row table (moe_rows_table()) needs each expert's first row, which the host's plan fixes.
        d_first_ = (int32_t*) dmalloc((size_t) n_expert_ * sizeof(int32_t), "scratch");
        h_first_ = (int32_t*) hmalloc((size_t) n_expert_ * sizeof(int32_t), "pinned memory");
        std::vector<int32_t> ramp(rr);
        std::iota(ramp.begin(), ramp.end(), 0);
        ck(cudaMemcpy(iota_, ramp.data(), rr * sizeof(int32_t), cudaMemcpyHostToDevice), "scratch");

        // One layer's experts pass through it at a time, so it never holds more than a layer has.  A model of
        // small experts has a few hundred MiB a layer, and the rest of the default would be VRAM that the
        // expert cache of a small card does without.
        //
        // By default, where a read can widen it (VMM, one card), it is 128 MiB and a read of several batches
        // widens it to a layer: it is the expert cache's VRAM while an answer is written.  On the laptop one run
        // cached 1,166 experts in place of 1,013 and another 2,712 in place of 2,444; prompts of 3,000 to 6,000
        // tokens read up to 2% slower.  A batch alone (up to --prompt-batch tokens) reads with the narrow one: 300
        // and 1,000 tokens no slower.  Without the widening, 128 MiB read 6,000 tokens 20% slower.  ROCm keeps the old
        // default: it gives back VRAM only with its addresses (vmm_unmap()), and a read's widening is untested there.
        const bool widens = vmm_ && !split_;
#ifdef HYPER_VMM_RELEASE_WITH_ADDRESSES
        const bool lend = false;
#else
        const bool lend = widens;
#endif
        const int stage_mib = opt_.stage_mib > 0 ? opt_.stage_mib : lend ? 128 : 2048;
        const int read_mib = opt_.stage_read_mib >= 0 ? opt_.stage_read_mib : opt_.stage_mib > 0 || !lend ? 0 : 2048;
        stage_bytes_ = std::max(std::min((size_t) stage_mib << 20, (size_t) n_expert_ * one_expert), one_expert);
        chunk_bytes_ = std::max(kChunkBytes, one_expert);
        // With stage_read_mib the buffer's addresses are reserved for the larger size, and a read maps the rest.
        stage_narrow_ = stage_wide_ = stage_bytes_;
        if (widens && read_mib > 0)
            stage_wide_ = std::max(stage_bytes_, std::min((size_t) read_mib << 20, (size_t) n_expert_ * one_expert));
        ensure_stage();
        for (void** e : {&ev_stage_[0], &ev_stage_[1], &ev_ahead_, &ev_free_}) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        cudaStream_t up = nullptr;
        ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
        up_ = up;
        ids_.resize(rr);
        first_.resize((size_t) n_expert_);

        for (void** e : {&ev_in_[0], &ev_in_[1], &ev_out_[0], &ev_out_[1]}) {   // read()
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        cudaStream_t rs = nullptr;
        ck(cudaStreamCreateWithFlags(&rs, cudaStreamNonBlocking), "cudaStreamCreate");
        rs_ = rs;
    }
    // HYPER_SPLIT_MOE: the lane's buffers, after the staging buffer and only when the lane is on.  They take their
    // VRAM from the free reserve, before fill_expert_cache() sizes the cache.  Not a copy of the model: a few
    // megabytes against the multicard split's cache.
    if (split_moe_) {
        size_t step = 0, down = 0;
        for (const Layer& L : layers_)
            if (L.moe) {
                step = std::max(step, L.gu_step);
                down = std::max(down, L.d_bytes);
            }
        if (step == 0 || down == 0 || n_ff_exp_ <= 0) {
            split_moe_ = false;
        } else {
            split_bytes_ = up_to(pad((size_t) kSplitRows * step) + (size_t) kSplitRows * down,
                                 grain_ ? grain_ : size_t(256));
            split_stage_ = (uint8_t*) dmalloc(split_bytes_, "the split experts' staging buffer");
            h_split_ = (uint8_t*) hmalloc(split_bytes_, "pinned memory");
            g_split_ = (float*) dmalloc((size_t) kSplitRows * 3 * (size_t) n_ff_exp_ * sizeof(float), "scratch");
            d_split_ = (float*) dmalloc((size_t) kSplitRows * (size_t) n_embd_ * sizeof(float), "scratch");
            q8_split_ = dmalloc((size_t) kSplitRows * kernels::native_q8_1_bytes(n_ff_exp_), "scratch");
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            ev_split_ = ev;
        }
    }
    use_.assign(layers_.size() * n_expert_, 0);
    // What save_profile() would write now: an unchanged session (load and quit) writes nothing.
    profile_hash_ = profile_sum();
}

// The profile, format 2, written once on unload (main.cpp: no timer, no per-request save).  It carries the model's
// identity (bytes, arch, MoE layers, experts a layer, routed a token, a 12 MiB sample hash), the wall-clock save time,
// and one fixed record a (layer, expert): used (the lifetime rating, uint32 saturating) and hot (the task rating,
// uint16 scaled by kHotScale).  An unchanged session writes nothing.  Temp file, flush, one atomic replace.
void Engine::save_profile() const {
    // The heat map first, so a profile write that throws cannot keep the brain's file from being saved.  It has its
    // own path and identity and never throws; a split writes nothing (there is no single-card view).
    write_heat_map();
    if (opt_.profile.empty()) return;
    // every card's engine counts its own layers' experts; the file has all of them together
    const Engine* last = this;
    while (last->next_) last = last->next_.get();
    std::vector<int64_t> all_used = last->prior_;
    std::vector<float> all_hot;
    for (const Engine* e = this; e; e = e->next_.get()) {
        if (all_used.size() < e->use_.size()) all_used.resize(e->use_.size(), 0);
        for (size_t i = 0; i < e->use_.size(); ++i) all_used[i] += e->use_[i];
        if (all_hot.size() < e->recent_.size()) all_hot.resize(e->recent_.size(), 0.f);
        for (size_t i = 0; i < e->recent_.size(); ++i)
            all_hot[i] += e->policy_ ? e->policy_->frequency(i) : e->recent_[i];
    }
    // Nothing changed since the load (the counts are the profile's own): no write.
    uint64_t sum = 1469598103934665603ull;
    const auto mix = [&sum](uint64_t v) { sum ^= v; sum *= 1099511628211ull; };
    for (int64_t v : all_used) mix((uint64_t) std::max<int64_t>(0, v));
    for (float v : all_hot) mix((uint64_t) std::lround(std::max(0.0, (double) v) * kHotScale));
    if (!next_ && sum == profile_hash_) return;
    // a temp file of this process alone: two engines writing one fixed name interleave under "w" and the rename
    // then publishes a garbled file over a good one
#ifdef _WIN32
    const std::string tmp = opt_.profile + "." + std::to_string((unsigned long) GetCurrentProcessId()) + ".tmp";
#else
    const std::string tmp = opt_.profile + "." + std::to_string((unsigned long) getpid()) + ".tmp";
#endif
    FILE* f = hyper::platform::fopen_utf8(tmp.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + tmp);
    const int64_t stamp = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const uint64_t bytes = gg_ ? gg_->bytes() : 0;
    std::fprintf(f, "hyper-expert-profile 2\n");
    std::fprintf(f, "model-bytes %llu\n", (unsigned long long) bytes);
    std::fprintf(f, "model-arch %s\n", family_log_ ? family_log_ : "");
    std::fprintf(f, "model-layer %d\n", n_moe_);
    std::fprintf(f, "model-expert %d\n", n_expert_);
    std::fprintf(f, "model-routed %d\n", n_used_);
    std::fprintf(f, "model-sample %s\n", gg_ ? model_sample(gg_->views(), bytes).c_str() : "");
    std::fprintf(f, "saved %lld\n", (long long) stamp);
    std::fprintf(f, "layer expert used hot\n");
    const size_t n = all_used.size();
    // hot is round(recent * kHotScale) in a uint16.  read_profile2() scales it by 2^(-idle / 0.5 h), which falls
    // below one stored unit at about 8 h; the next save would then write 0 for every expert, although the order
    // itself never changed (both shares are re-normalized at load).  Normalize to the full uint16 so the order
    // survives the round trip.  The load path is unchanged.
    double hot_max = 0.0;
    for (float v : all_hot) hot_max = std::max(hot_max, (double) v);
    const double hot_gain = hot_max > 0.0 ? std::min(65535.0 / (hot_max * kHotScale), 1e9) : 1.0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t u = std::clamp<int64_t>(all_used[i], 0, 0xffffffffll);
        const long hot = std::lround(std::max(0.0, (double) all_hot[i]) * kHotScale * hot_gain);
        std::fprintf(f, "%d %d %llu %ld\n", (int) (i / (size_t) n_expert_), (int) (i % (size_t) n_expert_),
                     (unsigned long long) u, std::min(hot, 65535L));
    }
    std::fflush(f);
    const bool closed = std::fclose(f) == 0;
#ifdef _WIN32
    bool moved = false;
    if (closed) {
        std::wstring wtmp, wfinal;
        if (hyper::platform::widen_utf8(tmp, wtmp) && hyper::platform::widen_utf8(opt_.profile, wfinal)) {
            if (MoveFileExW(wtmp.c_str(), wfinal.c_str(), MOVEFILE_REPLACE_EXISTING)) {
                moved = true;
            } else if (GetLastError() == ERROR_SHARING_VIOLATION) {
                // the lab or a viewer still holds the old profile: keep it rather than fail the unload
                std::fprintf(stderr, "hyper: the expert profile is open elsewhere; kept the previous one (%s)\n",
                             opt_.profile.c_str());
                (void) DeleteFileW(wtmp.c_str());
                return;
            }
        }
    }
#else
    const bool moved = closed && std::rename(tmp.c_str(), opt_.profile.c_str()) == 0;
#endif
    if (!moved) throw std::runtime_error("cannot write " + opt_.profile);
}

// The live cache, for the lab's Heat Map: the profile's own records plus whether the expert is in VRAM right now and
// how long it has been idle, written beside the profile while an answer is being written.  A card of a split writes
// nothing (its layers are not the whole model).  Never throws: the map is a view, never a reason to fail a run.
void Engine::write_live_heat() const {
    if (opt_.profile.empty() || next_ || split_ || recent_.empty()) return;
    const std::string path = opt_.profile + ".live";
    const std::string tmp = path + ".tmp";
    FILE* f = hyper::platform::fopen_utf8(tmp.c_str(), "w");
    if (!f) return;
    const size_t n = recent_.size();
    int cached = 0;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.slot.size() != (size_t) n_expert_) continue;   // a dense layer has no experts
        for (int e = 0; e < n_expert_; ++e)
            if (L.slot[(size_t) e]) ++cached;
    }
    const int64_t stamp = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    std::fprintf(f, "hyper-expert-live 1\n");
    std::fprintf(f, "model-arch %s\n", family_log_ ? family_log_ : "");
    std::fprintf(f, "model-layer %d\n", n_moe_);
    std::fprintf(f, "model-expert %d\n", n_expert_);
    std::fprintf(f, "model-routed %d\n", n_used_);
    std::fprintf(f, "live-cached %d\n", cached);
    std::fprintf(f, "live-total %d\n", n_moe_ * n_expert_);
    std::fprintf(f, "live-hit %d\n", (int) std::lround(std::max(0.f, hit_avg_) * 100.f));
    std::fprintf(f, "live-swaps %llu\n", (unsigned long long) stats_.swapped_experts);
    std::fprintf(f, "live-vram-free %lld\n", (long long) vram_free_mib());
    std::fprintf(f, "live-reserve %d\n", reserve_mib_);
    std::fprintf(f, "saved %lld\n", (long long) stamp);
    std::fprintf(f, "layer expert used hot vram age\n");
    for (size_t i = 0; i < n; ++i) {
        const int il = (int) (i / (size_t) n_expert_), e = (int) (i % (size_t) n_expert_);
        const int64_t used = (prior_.size() > i ? prior_[i] : 0) + (use_.size() > i ? use_[i] : 0);
        const long hot = std::lround(std::max(0.0, policy_ ? (double) policy_->frequency(i) : (double) recent_[i]) *
                                     kHotScale);
        const int vram = layers_[(size_t) il].slot.size() == (size_t) n_expert_ &&
                                 layers_[(size_t) il].slot[(size_t) e] ? 1 : 0;
        const int age = age_.size() > i ? (int) age_[i] : 0;
        std::fprintf(f, "%d %d %lld %ld %d %d\n", il, e, (long long) used, std::min(hot, 65535L), vram, age);
    }
    std::fflush(f);
    const bool closed = std::fclose(f) == 0;
#ifdef _WIN32
    if (closed) {
        std::wstring wtmp, wfinal;
        if (hyper::platform::widen_utf8(tmp, wtmp) && hyper::platform::widen_utf8(path, wfinal))
            (void) MoveFileExW(wtmp.c_str(), wfinal.c_str(), MOVEFILE_REPLACE_EXISTING);   // best effort
    }
#else
    if (closed) std::rename(tmp.c_str(), path.c_str());
#endif
}

// Read the heat map once, at load, into heat_prior_.  The identity is checked before any row is used, exactly as the
// profile does, so a file for another GGUF never seeds the cache.  One line says what happened; a missing file says
// nothing, because the first unload writes it.
void Engine::load_heat_map(const std::string& path, uint64_t bytes, const std::string& arch,
                           const std::string& sample) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return;
    std::string text;
    FILE* f = hyper::platform::fopen_utf8(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "hyper: heat map: unreadable, ignored (%s)\n", path.c_str());
        return;
    }
    char buf[1 << 16];
    size_t got = 0;
    while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) {
        text.append(buf, got);
        if (text.size() > kHeatTextCap) break;
    }
    const bool clean = std::ferror(f) == 0;
    std::fclose(f);
    if (!clean || text.size() > kHeatTextCap) {
        std::fprintf(stderr, "hyper: heat map: unreadable, ignored (%s)\n", path.c_str());
        return;
    }
    hyper::expert_brain::Map m;
    if (!hyper::expert_brain::decode(text, m)) {
        std::fprintf(stderr, "hyper: heat map: not a heat map, ignored (%s)\n", path.c_str());
        return;
    }
    if (!hyper::expert_brain::same_model(m, bytes, arch, sample)) {
        std::fprintf(stderr, "hyper: heat map: another model, ignored (%s)\n", path.c_str());
        return;
    }
    heat_runs_ = m.runs;
    const size_t ne_all = layers_.size() * (size_t) n_expert_;
    if (ne_all == 0) return;
    heat_prior_.assign(ne_all, 0.f);
    size_t kept = 0;
    for (const hyper::expert_brain::Entry& e : m.entries) {
        if (e.layer < 0 || (size_t) e.layer >= layers_.size()) continue;
        if (e.expert < 0 || e.expert >= n_expert_) continue;
        if (!layers_[(size_t) e.layer].moe) continue;   // a dense layer has no routed expert
        if (!(e.heat > 0.f)) continue;
        const size_t i = (size_t) e.layer * (size_t) n_expert_ + (size_t) e.expert;
        heat_prior_[i] = std::max(heat_prior_[i], e.heat);
        ++kept;
    }
    if (kept == 0) {
        heat_prior_.clear();
        std::fprintf(stderr, "hyper: heat map: read, no row for this shape, ignored (%s)\n", path.c_str());
        return;
    }
    std::fprintf(stderr, "hyper: heat map: read %zu rows, %zu seed the cache (%s)\n", m.entries.size(), kept,
                 path.c_str());
}

// Write the heat map, format "hyper-expert-heat", atomically: a temp file of this process alone, then one replace.
// The heat is the policy's own decayed count (the brain's heat is one per routed hit, decayed in place), tier is the
// policy's state mapped by heat_tier(), and the identity is the profile's.  Never throws: two fprintf rows of bad news
// at worst, because a view of the cache is never a reason to fail an unload.
void Engine::write_heat_map() const {
    if (!heat_on_ || heat_path_.empty() || next_ || split_ || !gg_ || recent_.empty()) return;
    if (n_moe_ == 0 || n_expert_ <= 0 || layers_.empty()) return;
    hyper::expert_brain::Map m;
    m.model_bytes = gg_->bytes();
    m.model_arch = family_log_ ? family_log_ : "";
    m.n_layer = n_moe_;
    m.n_expert = n_expert_;
    m.n_routed = n_used_;
    m.model_sample = model_sample_.empty() ? model_sample(gg_->views(), m.model_bytes) : model_sample_;
    m.runs = heat_runs_ + 1;
    m.updated = (unsigned long long) std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::seconds>(
                                                             std::chrono::system_clock::now().time_since_epoch())
                                                             .count());
    const size_t nl = layers_.size();
    std::vector<float> best(nl, 0.f);
    if (policy_)
        for (size_t il = 0; il < nl; ++il)
            if (layers_[il].moe)
                for (int e = 0; e < n_expert_; ++e)
                    best[il] = std::max(best[il], policy_->value(il * (size_t) n_expert_ + (size_t) e));
    const long long clock = policy_ ? policy_->clock() : 0;
    for (size_t il = 0; il < nl; ++il) {
        if (!layers_[il].moe) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = il * (size_t) n_expert_ + (size_t) e;
            // With --expert-policy classic there is no policy and the profile's own hot stands in; the file is then a
            // view of the last task only.  The default run is adaptive and writes the policy's own numbers.
            const float heat = policy_ ? policy_->frequency(i) : (i < recent_.size() ? recent_[i] : 0.f);
            if (!(heat > 0.f)) continue;
            hyper::expert_brain::Entry row;
            row.layer = (int) il;
            row.expert = e;
            row.heat = heat;
            const float ago = policy_ ? policy_->age(i) : -1.f;   // tokens since its last use, -1 when never routed
            row.last_seen = ago >= 0.f && clock > (long long) ago ? (unsigned long long) (clock - (long long) ago) : 0;
            const int64_t life = (i < prior_.size() ? std::max<int64_t>(0, prior_[i]) : 0) +
                                 (i < use_.size() ? std::max<int64_t>(0, use_[i]) : 0);
            row.visits = (unsigned int) std::min<int64_t>(life, 4294967295ll);
            row.tier = policy_ ? heat_tier(policy_->tier(i, best[il])) : 0;
            m.entries.push_back(row);
        }
    }
    hyper::expert_brain::trim(m);   // the schema's cap, highest heat kept, then (layer, expert) order
    std::string text;
    if (!hyper::expert_brain::encode(m, text)) {
        std::fprintf(stderr, "hyper: heat map: not written, the map did not encode\n");
        return;
    }
#ifdef _WIN32
    const std::string tmp = heat_path_ + "." + std::to_string((unsigned long) GetCurrentProcessId()) + ".tmp";
#else
    const std::string tmp = heat_path_ + "." + std::to_string((unsigned long) getpid()) + ".tmp";
#endif
    FILE* f = hyper::platform::fopen_utf8(tmp.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "hyper: heat map: cannot write %s\n", tmp.c_str());
        return;
    }
    const bool wrote = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    std::fflush(f);
    const bool closed = std::fclose(f) == 0;
#ifdef _WIN32
    std::wstring wtmp, wfinal;
    const bool wide = hyper::platform::widen_utf8(tmp, wtmp) && hyper::platform::widen_utf8(heat_path_, wfinal);
    const bool moved = wide && wrote && closed &&
                       MoveFileExW(wtmp.c_str(), wfinal.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
    if (!moved && wide) (void) DeleteFileW(wtmp.c_str());
#else
    const bool moved = wrote && closed && std::rename(tmp.c_str(), heat_path_.c_str()) == 0;
    if (!moved) std::remove(tmp.c_str());
#endif
    if (!moved) std::fprintf(stderr, "hyper: heat map: not written (%s)\n", heat_path_.c_str());
}

void Engine::reset() {
    OnCard here(device_, split_);
    ck(cudaMemsetAsync(state_, 0, state_n_ * sizeof(float), cs(st_)), "reset");
    pos_ = 0;
    ahead_pos_ = -1;
    if (next_) next_->reset();
}

// HYPER_FREEZE_EXPERTS: the freeze is for the engine's whole run, not one request - a greedy answer
// has to be a function of the request alone, and with a cache that changes between requests it is
// not.  The followers' uploads pile up in their slots (kSent) and are claimed by the one call below,
// which the operator's VRAM resize makes between requests; after it, unfreeze stays off and the
// cache is as the resize left it for every request after.
void Engine::unfreeze_experts() {
    freeze_experts_ = false;
    if (next_) next_->unfreeze_experts();
}

void Engine::refreeze_experts() {
    if (!freeze_experts_asked_) return;
    freeze_experts_ = true;
    if (next_) next_->refreeze_experts();
}

// HYPER_SPEC_FIXED asks for the freeze rather than reading HYPER_FREEZE_EXPERTS: the same greedy answer beside
// the fixed speculative policy needs the expert split held still too.  Nothing changes when neither is set.
void Engine::ask_freeze_experts() {
    freeze_experts_asked_ = true;
    freeze_experts_ = true;
    if (next_) next_->ask_freeze_experts();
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

// The CPU reads an expert the card has only after an answer moves it out of the cache (follow() gives away the
// slot of the least used one), and a page brought back while an answer is written costs that answer: with every
// cached expert's pages dropped at load, a recorded first short chat moved 624 of its 838 cached experts out and
// wrote at 70 tokens/s in place of 80.  So of the card's experts only the half used most lately go, the last to
// move out (the same chat at 90 tokens/s, as with nothing dropped).  The CPU's experts past the RAM budget go too,
// and the pinned rows of a long read: 256 MiB after a 32K prompt, held for the next one that long.
// It runs once after the load as well.  Before an answer only the profile's counts order the card's experts, and
// that half still held a first short chat to 61 tokens/s in place of 67, so it goes then only under the RAM
// budget: it held 5.3 GiB after the load with --ram-experts-mib 3072 in place of 7.1.  Under the budget all of
// the card's experts go: one the cache moves out comes to the CPU through pool_, read from the files.
// Options::lock_experts, on the warm thread once map_pages() is done: the experts outside VRAM at the load, locked one by
// one so that relock() knows which are.  Windows locks no more pages than the working-set minimum leaves room
// for, so it is raised once, by those experts and 1024 MiB for the rest of the process.  It says what it got.
// The size it asks for is hyper::core::hold_working_set_min(): every byte outside VRAM plus the floor, never
// what free RAM was left after the warm pass (that clamp stopped the lock at 5.9 of 16.8 GiB, error 1453).
void Engine::lock_outside(const std::vector<std::pair<int, int>>& outside, const char* why) {
    size_t want = 0, got = 0;
    for (const auto& [il, e] : outside)
        expert_bytes(layers_[(size_t) il], e, e + 1, [&](const uint8_t*, size_t n) { want += n; });
    constexpr size_t kFloor = size_t(1024) << 20;   // the free RAM that stays free for the rest of the process
#ifdef _WIN32
    const HANDLE self = GetCurrentProcess();
    const HoldPrivileges& priv = enable_hold_privileges();
    (void) priv;
    SIZE_T lo = 0, hi = 0;
    DWORD flags = 0;
    bool ws = GetProcessWorkingSetSizeEx(self, &lo, &hi, &flags) != 0;
    const DWORD ws_error = ws ? 0 : GetLastError();
    SIZE_T want_min = 0, got_min = lo;
    bool raised = false;
    if (ws) {
        // VirtualLock can lock at most the working-set minimum, so raise it by the whole set before the first
        // lock.  The flags stay what they were (minimum soft, maximum soft): the minimum is honoured in practice
        // and a locked page is never trimmed, while a hard minimum could make the call itself fail on a tight PC.
        // The minimum is lowered after the loop to what was really held.
        want_min = (SIZE_T) hyper::core::hold_working_set_min(
            (std::uint64_t) lo, (std::uint64_t) want, (std::uint64_t) kFloor,
            (std::uint64_t) hyper::platform::total_physical_memory());
        raised = SetProcessWorkingSetSizeEx(self, want_min, std::max(hi, (SIZE_T) (want_min + kFloor)),
                                            QUOTA_LIMITS_HARDWS_MIN_DISABLE |
                                                QUOTA_LIMITS_HARDWS_MAX_DISABLE) != 0;
        const DWORD raise_error = raised ? 0 : GetLastError();
        // Read back whatever the system now holds, whether or not the call said it succeeded: a capped minimum
        // is the reason the next VirtualLock will stop, and the owner needs that number, not a guess.
        SIZE_T now_lo = 0, now_hi = 0;
        DWORD now_flags = 0;
        if (GetProcessWorkingSetSizeEx(self, &now_lo, &now_hi, &now_flags)) got_min = now_lo;
        if (!raised)
            std::fprintf(stderr,
                         "hyper: the working set minimum could not be raised to %llu MiB (error %lu); it is %llu "
                         "MiB, so VirtualLock can hold at most %llu MiB of the %llu MiB outside VRAM\n",
                         (unsigned long long) (want_min >> 20), (unsigned long) raise_error,
                         (unsigned long long) (got_min >> 20),
                         (unsigned long long) ((got_min > lo ? got_min - lo : 0) >> 20),
                         (unsigned long long) (want >> 20));
        else if (got_min < want_min)
            std::fprintf(stderr,
                         "hyper: the working set minimum is %llu MiB, below the %llu MiB asked for; the system "
                         "capped it, so VirtualLock can hold only that much of the %llu MiB outside VRAM\n",
                         (unsigned long long) (got_min >> 20), (unsigned long long) (want_min >> 20),
                         (unsigned long long) (want >> 20));
    } else {
        std::fprintf(stderr,
                     "hyper: the working set could not be read (error %lu); the experts outside VRAM stay in the "
                     "file cache and the disk serves the misses\n",
                     (unsigned long) ws_error);
    }
#endif
    bool refused = false;
    bool low = false;
#ifdef _WIN32
    DWORD lock_error = 0;
#endif
    // Sample free RAM once per 256 experts, never once per expert.  ram_available() is GlobalMemoryStatusEx on
    // Windows and /proc/meminfo on Linux; under memory pressure the former can take milliseconds, and this list
    // holds every expert outside VRAM (10,496 on Qwen4).  One call per expert turned this loop into minutes of
    // one-thread stall after a read, with the GPU idle.  The floor is unchanged; only the sampling cadence is.
    size_t free_now = ram_available();
    size_t sampled = 0;
    for (const auto& [il, e] : outside) {
        if (map_quit_.load(std::memory_order_relaxed)) return;
        if ((sampled++ & 255u) == 0) free_now = ram_available();
        // The list was built before any page was faulted in.  Test the floor here, before each expert's lock, so a
        // set the free RAM cannot hold stops at the floor instead of paging the machine in.  What is already
        // locked stays locked; the report below says how much was held.
        if (free_now && free_now < kFloor) {
            low = true;
            break;
        }
        bool ok = true;
        size_t n = 0;
#ifdef _WIN32
        DWORD err = 0;
#endif
        expert_bytes(layers_[(size_t) il], e, e + 1, [&](const uint8_t* p, size_t b) {
#ifdef _WIN32
            if (ok && !lock_pages(p, b, true)) {
                ok = false;
                err = GetLastError();   // read here: the report below calls APIs that reset it
            }
#else
            (void) p;
            ok = ok && lock_pages(p, b, true);
#endif
            n += b;
        });
        if (!ok) {
            refused = true;
#ifdef _WIN32
            lock_error = err;
#endif
            break;
        }
        locked_[(size_t) il * n_expert_ + e] = 1;
        got += n;
    }
    const double gib = 1.0 / (1ull << 30);
#ifdef _WIN32
    if (ws && got < want) {
        // Lower the minimum to what was held: a set the PC could not hold must not keep a minimum it never
        // reached.  The floor still stays reserved for the rest of the process.
        SIZE_T now_lo = 0, now_hi = 0;
        DWORD now_flags = 0;
        if (GetProcessWorkingSetSizeEx(self, &now_lo, &now_hi, &now_flags)) {
            const SIZE_T min = lo + got + kFloor;
            SetProcessWorkingSetSizeEx(self, min, std::max(now_hi, (SIZE_T) (min + kFloor)),
                                       QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
        }
    }
#endif
    char ws_note[80] = "";
#ifdef _WIN32
    if (ws)
        std::snprintf(ws_note, sizeof ws_note, "; working set minimum %.1f GiB", (double) got_min * gib);
#endif
    if (!refused && !low) {
        std::fprintf(stderr, "hyper: %.1f GiB of experts outside VRAM held in RAM%s%s\n", want * gib,
                     why ? why : "", ws_note);
    } else {
#ifdef _WIN32
        char reason[128];
        if (low)
            std::snprintf(reason, sizeof reason, "free RAM reached the 1024 MiB floor");
        else
            std::snprintf(reason, sizeof reason, "VirtualLock refused the rest (error %lu, minimum %.1f GiB)",
                          (unsigned long) lock_error, (double) got_min * gib);
#else
        char reason[128];
        if (low) {
            std::snprintf(reason, sizeof reason, "free RAM reached the 1024 MiB floor");
        } else {
            rlimit r{};
            if (getrlimit(RLIMIT_MEMLOCK, &r) == 0 && r.rlim_cur != RLIM_INFINITY)
                std::snprintf(reason, sizeof reason, "mlock refused the rest: ulimit -l is %llu MiB",
                              (unsigned long long) (r.rlim_cur >> 20));
            else
                std::snprintf(reason, sizeof reason, "mlock refused the rest");
        }
#endif
        std::fprintf(stderr, "hyper: %.1f of the %.1f GiB of experts outside VRAM held in RAM; %s, "
                             "so they stay in the file cache\n", got * gib, want * gib, reason);
    }
    locks_ready_.store(true, std::memory_order_release);
}

// The experts outside VRAM are held in RAM for the whole run. Their pages are
// the mapped file's own pages, so this is one copy, not a pool: the lock only
// keeps a page that is already the file's from leaving the working set. Left to
// the cache, those pages come back a fault at a time while a prompt is read.
// The set is ordered by use, so when the whole set does not fit, the least used
// experts are the ones left in the mapping: the slowest tier gets the coldest
// data. 1024 MiB stays free after the load, the owner's floor.
void Engine::hold_experts() {
    static const bool off = [] {
        const char* v = std::getenv("HYPER_HOLD_EXPERTS");
        return v && v[0] == '0';
    }();
    if (off || layers_.empty() || all_cached()) return;
    if (opt_.ram_experts_mib >= 0) return;   // a RAM pool serves the CPU's experts; the mapping is not that path
    if (!locked_.empty()) return;   // --lock-experts already did it, its own way
    refresh_scores();
    refresh_partners();
    struct Held {
        int il, e;
        size_t bytes;
        double value;
    };
    std::vector<Held> cand;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) continue;
            const size_t i = il * (size_t) n_expert_ + (size_t) e;
            const double used = expert_rating((int) il, i);
            cand.push_back({(int) il, e, L.gu2() + L.d_bytes, used});
        }
    }
    if (cand.empty()) return;
    std::sort(cand.begin(), cand.end(), [](const Held& a, const Held& b) {
        return a.value != b.value ? a.value > b.value : (a.il != b.il ? a.il < b.il : a.e < b.e);
    });
    // Only an expert with a use rating is held: it is used, or likely to be.  An outsider (rating 0) stays in the
    // file mapping, so it costs no RAM until a token routes to it, and the PC's RAM is not spent on it.  The set is
    // also capped by the RAM the 1 GiB floor leaves, so a large model can never pin the machine out of memory.
    constexpr size_t kFloor = size_t(1024) << 20;
    const std::uint64_t budget = hyper::core::hold_budget(
        (std::uint64_t) ram_available(), (std::uint64_t) kFloor,
        (std::uint64_t) hyper::platform::total_physical_memory());
    std::vector<std::pair<int, int>> list;
    // The whole ordered set is built here; lock_outside() tests the 1024 MiB floor before every expert's lock, so a
    // set the free RAM cannot hold stops at the floor rather than being faulted in first.
    std::uint64_t taken = 0;
    for (const Held& c : cand) {
        if (c.value <= 0.0) continue;              // an outsider: the mapping serves it, RAM does not keep it
        if (taken + c.bytes > budget) continue;    // the RAM the floor leaves is full: the rest stay mapped
        list.emplace_back(c.il, c.e);
        taken += c.bytes;
    }
    if (list.empty()) {
        std::fprintf(stderr, "hyper: no rated expert fits in the RAM free above the floor; the experts outside "
                             "VRAM stay in the mapped file\n");
        return;
    }
    locked_.assign(layers_.size() * (size_t) n_expert_, 0);
    hold_ = true;
    lock_outside(list, list.size() == cand.size() ? " (the whole set)" : " (the most used; the rest stay mapped)");
}

// The hold (hold_experts()) and Options::lock_experts, between requests: the experts the cache took since are
// unlocked, then the ones it gave up are locked, until the system refuses one or free RAM reaches the hold's floor.
// The split changes while an answer is written (follow()) and when the cache is cut or sized again; this keeps the
// locked ones the CPU's without a lock at each of those.  Nothing before lock_outside() is done.
void Engine::relock() {
    if (!(opt_.lock_experts || hold_) || !locks_ready_.load(std::memory_order_acquire)) return;
    static const bool trace = [] {
        const char* v = std::getenv("HYPER_HOLD_TRACE");
        return v && v[0] == '1';
    }();
    const auto started = std::chrono::steady_clock::now();
    constexpr size_t kFloor = size_t(1024) << 20;
    size_t free_now = 0, sampled = 0, unlocked = 0, locked = 0;
    const auto report = [&](const char* stop) {
        if (!trace) return;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        std::fprintf(stderr, "hyper: relock: %zu unlocked, %zu locked, %.2f ms, free %zu MiB%s%s\n", unlocked, locked,
                     ms, free_now >> 20, stop ? " stop " : "", stop ? stop : "");
    };
    for (int pass = 0; pass < 2; ++pass)
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            for (int e = 0; e < n_expert_; ++e) {
                uint8_t& k = locked_[il * (size_t) n_expert_ + e];
                const bool outside = !L.slot[(size_t) e];
                if (pass == 0 && k && !outside) {
                    expert_bytes(L, e, e + 1, [](const uint8_t* p, size_t n) { lock_pages(p, n, false); });
                    k = 0;
                    ++unlocked;
                } else if (pass == 1 && !k && outside) {
                    // The hold keeps 1024 MiB free.  Sample it once per 256 outside experts, not once per expert:
                    // ram_available() is a system call that can take milliseconds under memory pressure, and a
                    // per-expert call over the whole outside set is the post-read stall this replaces.
                    if (hold_) {
                        // An outsider has no use rating: it is left to the mapping, which costs no RAM until a
                        // token routes to it.  Only an expert that is used, or likely to be, is pinned.
                        if (expert_rating((int) il, il * (size_t) n_expert_ + (size_t) e) <= 0.0) continue;
                        if ((sampled++ & 255u) == 0) free_now = ram_available();
                        if (free_now && free_now < kFloor) {
                            report("floor");
                            return;
                        }
                    }
                    bool ok = true;
                    expert_bytes(L, e, e + 1, [&](const uint8_t* p, size_t n) { ok = ok && lock_pages(p, n, true); });
                    if (!ok) {
                        report("refused");
                        return;
                    }
                    k = 1;
                    ++locked;
                }
            }
        }
    report(nullptr);
}

// Phase 3: the half-life follows the workload.  trim() runs between requests, so one call sees one request's hit rate:
// the experts the answer looked up that were in VRAM, over all it looked up.  A 4-request exponential average smooths
// it; a completed read of a batch or more is a workload change.  A low hit rate or a long answer doubles the half-life
// (keep the set longer), a warm cache or a new prompt halves it (follow the workload faster).  Clamped to 128..2048
// written tokens.  It prints only when it changes, never per token.
void Engine::adapt_half() {
    if (policy_) {
        // The cost model: one request's CPU expert time per expert, beside the copy's own ms per expert.  stats_ is
        // cumulative over the run, so the request's own delta is what is measured; note_cost smooths it.  The first
        // moe layer's real slot size, times the timed copy rate, is what a copy of one expert costs.  A smaller
        // total than the last one seen is a reset, not a request: it is taken as no sample and both seen values
        // resync to it.
        const double dms = stats_.cpu_ms - cost_cpu_ms_seen_;
        const int64_t dn = stats_.cpu_experts - cost_cpu_n_seen_;
        cost_cpu_ms_seen_ = stats_.cpu_ms;
        cost_cpu_n_seen_ = stats_.cpu_experts;
        if (copy_ms_per_byte_ > 0.0 && dn > 0 && dms >= 0.0) {
            size_t bytes = 0;
            for (const Layer& L : layers_) {
                if (!L.moe) continue;
                const size_t b = L.gu2() + L.d_bytes;
                bytes = b ? b : L.slot_bytes;
                break;
            }
            if (bytes)
                policy_->note_cost((float) (dms / (double) dn), (float) ((double) bytes * copy_ms_per_byte_));
        }
        // HYPER_EXPERT_CACHE=v2: feed the request's copy and host-serve counters.  The copy numbers come from        // the atomic counters the follower adds at the copy site; the host numbers are the same request delta
        // the cost sample uses.  Nothing here runs in v1.
        if (cache_gen_ >= 2) {
            const std::int64_t sn = trace_swaps_in_.load(std::memory_order_relaxed);
            const std::uint64_t sb = trace_copy_bytes_.load(std::memory_order_relaxed);
            const std::int64_t dsn = sn - trace_swaps_seen_;
            const std::uint64_t dsb = sb - trace_bytes_seen_;
            trace_swaps_seen_ = sn;
            trace_bytes_seen_ = sb;
            policy_->note_copy_in(dsn > 0 ? dsn : 0, (double) dsb);
            policy_->note_host_serve(dn > 0 ? dn : 0, dms >= 0.0 ? (float) dms : 0.f);
        }
        // The v1 counter generation still feeds the one measurement v2 admission needs: a fresh copy rate keeps the
        // copy term current as the machine's memory behaviour changes.
        if (copy_ms_per_byte_ > 0.0) policy_->set_copy_rate((float) copy_ms_per_byte_);
        // The continuous rule: the policy takes one bounded step toward the session's own reuse rhythm.  The hit
        // rate is still averaged here, for the heat map and the one line below; it no longer sets the half-life.
        policy_->end_request();
        policy_->adapt_half_life();
        const Stats& now = stats();
        // HYPER_MOE_TIME=1: a diagnostic line for a decode step's host cost, once a request.  Unset, it prints
        // nothing and nothing above was measured.
        static const bool moe_time_line = moe_time_on();
        if (moe_time_line) {
            const double host = stats_.moe_host_ms - moe_host_seen_;
            const double launch = stats_.moe_launch_ms - moe_launch_seen_;
            const double cpu = stats_.cpu_ms - moe_cpu_seen_;
            const int64_t groups = stats_.moe_launches - moe_launch_n_seen_;
            const double wait = stats_.route_wait_ms - moe_route_seen_;
            std::fprintf(stderr,
                         "hyper: decode moe: host %.0f ms, launch %.0f ms, cpu %.0f ms, %lld launch groups, "
                         "route_wait %.0f ms, gpu_experts %lld, cpu_experts %lld\n",
                         host, launch, cpu, (long long) groups, wait,
                         (long long) (stats_.gpu_experts - moe_gpu_seen_), (long long) (stats_.cpu_experts - moe_cpu_n_seen_));
            moe_host_seen_ = stats_.moe_host_ms;
            moe_launch_seen_ = stats_.moe_launch_ms;
            moe_cpu_seen_ = stats_.cpu_ms;
            moe_launch_n_seen_ = stats_.moe_launches;
            moe_route_seen_ = stats_.route_wait_ms;
            moe_gpu_seen_ = stats_.gpu_experts;
            moe_cpu_n_seen_ = stats_.cpu_experts;
            // The layers that waited longest, so the next change aims at a layer and not at an average.
            std::fprintf(stderr, "hyper: decode moe layers:");
            double worst = 0.0;
            int worst_il = -1;
            for (int il = 0; il < 64 && il < n_layer_; ++il) {
                const double ms = (double) g_fence_ns[il].exchange(0, std::memory_order_relaxed) / 1e6;
                if (ms <= 0.05) continue;
                if (ms > worst) worst = ms, worst_il = il;
                std::fprintf(stderr, " %d:%.1f", il, ms);
            }
            std::fprintf(stderr, " | worst %d:%.1f\n", worst_il, worst);
        }
        const int64_t hits = now.gpu_experts - hit_seen_gpu_;
        const int64_t misses = now.cpu_experts - hit_seen_cpu_;
        hit_seen_gpu_ = now.gpu_experts;
        hit_seen_cpu_ = now.cpu_experts;
        if (hits + misses > 0) {
            const float hit = (float) hits / (float) (hits + misses);
            hit_avg_ = hit_avg_ < 0.f ? hit : hit_avg_ * 0.75f + hit * 0.25f;
        }
        // The hit-rate controller, when a target is set: the reuse rhythm alone does not know whether the cache is
        // actually landing.  A rate under the target lengthens the memory (keep the hot set longer); a rate well
        // over it shortens the memory so a workload change is followed sooner.  A two-point dead band stops it
        // hunting, and the step is bounded to a fifth of the current value, so it converges over a few requests.
        if (hit_target_ > 0.f && hit_avg_ >= 0.f) {
            const float err = hit_target_ - hit_avg_;
            float f = 1.f;
            if (err > 0.02f) f = 1.f + std::min(0.20f, err);
            else if (err < -0.06f) f = 1.f - std::min(0.20f, -err);
            if (f != 1.f) policy_->nudge_half_life(f);
        }
        answer_written_ = 0;
        workload_changed_ = false;
        const int want = (int) std::lround(policy_->half_life());
        if (want != swap_half_) {
            swap_half_ = want;
            std::fprintf(stderr, "hyper: expert half-life %d tokens (adaptive, card %d, hit %d%%)\n", swap_half_, lo_,
                         (int) std::lround(hit_avg_ * 100.f));
        }
        // HYPER_POLICY_STATS: one line a request, from counters that already exist.  No timer is added to the decode
        // path; the policy's own cost is what the classic-against-adaptive A/B measures.
        static const bool policy_stats = [] {
            const char* v = std::getenv("HYPER_POLICY_STATS");
            return v && v[0] == '1';
        }();
        if (policy_stats) {
            size_t expert_bytes = 0;
            for (const Layer& L : layers_) {
                if (!L.moe) continue;
                const size_t b = L.gu2() + L.d_bytes;
                expert_bytes = b ? b : L.slot_bytes;
                break;
            }
            const int64_t tok = std::max<int64_t>(stats_.tokens, 1);
            const double swapped = (double) stats_.swapped_experts;
            std::fprintf(stderr,
                         "hyper: policy card %d: hit %.1f%%, half-life %d, damper %.2f, cost cpu %.2f / copy %.2f ms, "
                         "stage %zu B (hit %.0f%%, conf %.2f), swaps %lld (%.3f/token), moved %.0f B/token, cache "
                         "%zu MiB, thrash %.1f, cpu experts %lld\n",
                         lo_, hit_avg_ >= 0.f ? 100.0 * (double) hit_avg_ : 0.0, swap_half_,
                         (double) policy_->damper(), (double) policy_->cpu_ms(), (double) policy_->copy_ms(),
                         (size_t) policy_->staged_bytes(), 100.0 * (double) policy_->stage_precision(),
                         (double) policy_->stage_conf(), (long long) stats_.swapped_experts, swapped / (double) tok,
                         swapped * (double) expert_bytes / (double) tok, arena_.mapped >> 20,
                         (double) policy_->thrash(), (long long) now.cpu_experts);
        }
        // HYPER_EXPERT_TRACE=1: one line a request with the v2 counters.  The line is built and printed only
        // when the flag is set and the mode is v2; the hot path paid a few integer adds and nothing else.
        static const bool trace = [] {
            const char* v = std::getenv("HYPER_EXPERT_TRACE");
            return v && v[0] == '1';
        }();
        if (trace && cache_gen_ >= 2) {
            if (prefetch_on_) prefetch_collect_stall();
            long long pf_issued = 0, pf_dedup = 0;
            int pf_peak = 0;
            double pf_stall = 0.0;
            if (prefetch_on_) {
                std::lock_guard<std::mutex> l(swap_m_);
                pf_issued = prefetch_book_.issued_ahead();
                pf_peak = prefetch_book_.in_flight_peak();
                pf_dedup = prefetch_book_.deduped();
                pf_stall = prefetch_book_.stall_ms();
            }
            size_t slots = 0, resident_bytes = 0, all_bytes = 0;
            std::vector<float> hot;
            for (const Layer& L : layers_) {
                if (!L.moe) continue;
                size_t r = 0;
                for (int e = 0; e < n_expert_; ++e)
                    if (L.slot[(size_t) e]) ++r;
                slots += r;
                resident_bytes += r * L.slot_bytes;
                all_bytes += (size_t) n_expert_ * L.slot_bytes;
                hot.push_back(n_expert_ > 0 ? (float) r / (float) n_expert_ : 0.f);
            }
            const hyper::core::HotFraction hf = hyper::core::policy_hot_fraction(hot);
            const double share = all_bytes > 0 ? 100.0 * (double) resident_bytes / (double) all_bytes : 0.0;
            std::fprintf(stderr,
                         "hyper: trace card %d gen v2: cache %zu slots %zu/%zu MiB (%.1f%%), hit %lld/%lld (%.1f%%), "
                         "swap in %lld, evict %lld, stage in %lld (prec %.0f%%), pred %lld/%lld (%.0f%%), "
                         "host %lld serves (%.3f ms/serve), "
                         "copy %.3f ms (%.6f ms/MiB, %.9f ms/byte), "
                         "prefetch %lld ahead, peak %d, dedup %lld, stall %.3f ms, "
                         "layer hot %.2f/%.2f/%.2f\n",
                         lo_, slots, resident_bytes >> 20, all_bytes >> 20, share,
                         (long long) policy_->hits(), (long long) policy_->misses(),
                         (double) policy_->hit_percent(), (long long) policy_->swaps_in(),
                         (long long) policy_->evictions_out(), (long long) policy_->stage_admissions(),
                         100.0 * (double) policy_->stage_precision(), (long long) policy_->guess_hits(),
                         (long long) policy_->guess_notes(), 100.0 * (double) policy_->guess_recall(),
                         (long long) policy_->host_serves(),
                         (double) policy_->host_ms_per_serve(), (double) policy_->copy_ms_total(),
                         (double) policy_->copy_rate() * 1048576.0, (double) policy_->copy_rate(),
                         pf_issued, pf_peak, pf_dedup, pf_stall,
                         (double) hf.min, (double) hf.median, (double) hf.max);
            // HYPER_SCHEDULE=1: its own line, so the trace's format string and its arguments keep one shape
            // whether the arm is on or off.
            if (schedule_on_)
                std::fprintf(stderr,
                             "hyper: schedule: in %lld, drop %lld, late %lld, exposed %.3f ms, idle %.3f ms\n",
                             sched_issued_, sched_dropped_, sched_late_, sched_exposed_ms_, sched_idle_ms_);
        }
        if (prefetch_on_) {
            std::lock_guard<std::mutex> l(swap_m_);
            prefetch_book_.reset_request();
        }
        if (cache_gen_ >= 2) policy_->reset_request_counters();
        return;
    }
    const Stats& now = stats();
    const int64_t hits = now.gpu_experts - hit_seen_gpu_;
    const int64_t misses = now.cpu_experts - hit_seen_cpu_;
    hit_seen_gpu_ = now.gpu_experts;
    hit_seen_cpu_ = now.cpu_experts;
    const int64_t lookups = hits + misses;
    const bool long_answer = answer_written_ > 512;
    answer_written_ = 0;
    if (lookups < 1) {   // after the load, or a resize with no answer
        workload_changed_ = false;
        return;
    }
    const float hit = (float) hits / (float) lookups;
    hit_avg_ = hit_avg_ < 0.f ? hit : hit_avg_ * 0.75f + hit * 0.25f;
    int want = swap_half_;
    if (workload_changed_) want = std::max(kHalfMin, swap_half_ / 2);
    else if (hit_avg_ < 0.5f || long_answer) want = std::min(kHalfMax, swap_half_ * 2);
    else if (hit_avg_ > 0.75f) want = std::max(kHalfMin, swap_half_ / 2);
    workload_changed_ = false;
    if (want == swap_half_) return;
    swap_half_ = want;
    std::fprintf(stderr, "hyper: expert half-life %d tokens (hit %d%%)\n", swap_half_,
                 (int) std::lround(hit_avg_ * 100.f));
}

void Engine::trim() {
    // The answer-end census (CENSUS-MAP.md (b)): taken at the top, before the per-request buffers
    // are freed, so it reflects what the answer held.  The detail block is opt-in; the branch is
    // one bool a request and no string is built unless the arm is set.
    census_classes();
    if (net_detail_) std::fprintf(stderr, "%s\n", net_load::Report().detail(net_load_).c_str());
    // HYPER_SCHEDULE=1: the run's planning totals.  exposed is the one that costs the owner a token's time: a
    // Mandatory copy that finished past its deadline, which is the GPU waiting.  late is a count of copies
    // that missed (a hit turned into a miss), dropped a count of predictions the planner refused to spend a
    // byte on.  Arm off: no line, no string built.
    if (schedule_on_)
        std::fprintf(stderr,
                     "hyper: schedule run: issued %lld, dropped %lld, late %lld, exposed %.3f ms, idle %.3f ms\n",
                     sched_issued_, sched_dropped_, sched_late_, sched_exposed_ms_, sched_idle_ms_);
    adapt_half();                 // every card, with its own stats: a split's cards each tune their own policy
    hint_.reset();                // a request boundary: the partner ring does not cross requests
    relock();   // first: under Linux the pages dropped below must not be locked
    struct Held {
        float recent;
        int64_t used;
        int il, e;
    };
    std::vector<Held> held;
    const bool answered = std::any_of(use_.begin(), use_.end(), [](int64_t u) { return u > 0; });
    for (int il = 0; il < (int) layers_.size() && (answered || opt_.ram_experts_mib >= 0); ++il)
        if (layers_[(size_t) il].moe)
            for (int e = 0; e < n_expert_; ++e)
                if (layers_[(size_t) il].slot[(size_t) e]) {
                    const size_t i = (size_t) il * n_expert_ + e;
                    held.push_back({recent_.empty() ? 0.f : recent_[i], (prior_.empty() ? 0 : prior_[i]) + (use_.empty() ? 0 : use_[i]),
                                    il, e});
                }
    const size_t n = pool_ ? held.size() : held.size() / 2;
    std::partial_sort(held.begin(), held.begin() + (ptrdiff_t) n, held.end(), [](const Held& a, const Held& b) {
        return a.recent != b.recent ? a.recent > b.recent : a.used > b.used;
    });
    for (size_t i = 0; i < n; ++i) expert_bytes(layers_[(size_t) held[i].il], held[i].e, held[i].e + 1, drop_pages);
    if (pool_)   // and the CPU's outside kept_, which come from pool_; kept_'s stay for the next answer
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            const uint8_t* k = kept_.data() + il * (size_t) n_expert_;
            if (L.moe) expert_runs(L, n_expert_, [&](int e) { return !L.slot[(size_t) e] && !k[e]; }, drop_pages);
        }
    hfree(h_res_);
    h_res_ = nullptr;
    h_res_rows_ = 0;
    if (pool_ && !answered) pool_fill();
    if (pool_) {
        std::fill(prompt_use_.begin(), prompt_use_.end(), 0.f);
        prompt_rows_ = 0;
    }
    relock();   // after the drops: a promoted expert's unlock landed before them, and any new outside one may lock
    if (next_) next_->trim();
    else drop_images();   // once, by the last card's engine
}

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
    }
    return all_stats_;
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

// y = w x for n tokens.  xq is x already in Q8_1, when the caller has it.  rows_per_x below n_out gives each group
// of rows its own input (see gemv_f32); only the float types take it.
void Engine::lin(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x) {
    lin_raw(w, x, y, n, xq, rows_per_x);
    if (w.scale != 1.0f) axpy(y, w.scale, y, n * w.n_out, false, st_);
}

ExpertScales Engine::expert_scales(const Layer& L, const int32_t* ids) const {
    ExpertScales s;
    if (L.h_s_gate.empty() && L.h_s_up.empty()) return s;
    s.gate = L.h_s_gate.empty() ? nullptr : fp(L.s_gate);
    s.up = L.h_s_up.empty() ? nullptr : fp(L.s_up);
    s.ids = ids;
    return s;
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
            return gemm_f32(blas_, wf, x, y, w.n_in, w.n_out, per, n);
        }
        if (w.type == kTypeF32) return gemv_f32(fp(w), x, y, w.n_in, w.n_out, per, n, st_);
        return gemv_bf16((const uint16_t*) w.p, x, y, w.n_in, w.n_out, per, n, st_);
    }
    // a prompt batch: llama.cpp's matrix-matrix kernels read the weights once for all the tokens.  admits() also
    // checks the chosen tile has a case in this binary; false falls through to native_mmvq() below.
    if (mmq_ && n >= kStageRows && Mmq::admits((int) w.type, w.n_out, w.n_in)) {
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
        kernels::native_mmvq_splitk_run((int) w.type, w.p, xq, y, w.n_in, w.n_out, n, splitk_, splitk_floats_, st_))
        return;
    // a launch takes up to 8 tokens, and each comes out as it would alone
    const size_t token = kernels::native_q8_1_bytes(w.n_in);
    for (int at = 0; at < n; at += 8)
        kernels::native_mmvq((int) w.type, w.p, (const uint8_t*) xq + (size_t) at * token,
                             y + (size_t) at * w.n_out, w.n_in, w.n_out, std::min(8, n - at), st_);
}

void Engine::router_scores(const Layer& L, int n) { lin(L.gate_inp, xn_, rl_, n, xq_); }

void Engine::experts_act(const float* gu, float* h, int n_ff, int rows, float limit,
                         const ExpertScales* es) const {
    if (gelu_) geglu_rows(gu, h, n_ff, rows, st_, es);
    else swiglu_clamp_rows(gu, h, n_ff, rows, limit, st_, es);
}

bool Engine::batched(const Layer& L, int n) const { return mmq_ && L.mmq && n >= kStageRows; }

int Engine::card_rows() const { return block_guess_ ? std::max(kSumRows, opt_.window * n_used_) : kSumRows; }

// HYPER_PREFETCH=1, read once: with no RAM pool, moe_router() also scores the next MoE layer's router and
// prefetch_ahead() reads that layer's likeliest experts through the file cache. Unset or not 1: none of it runs,
// and the decode path is what it was.
bool Engine::prefetch_wanted() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_PREFETCH");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// The router's scores, and the copies of them and of the experts' input to the host.
void Engine::moe_router(const Layer& L, int n) {
    // HYPER_SCHEDULE=1: the layer a preload is issued for, so pool_ahead()/prefetch_ahead() can turn "layer j,
    // d layers from here" into a deadline.  Arm off: not written, because nothing reads it.
    if (schedule_on_) sched_layer_ = (int) (&L - layers_.data());
    router_scores(L, n);
    copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
    if (prefetch_k_ <= 0 || block_pass_ || n > 16) return;
    size_t part = 0;
    for (size_t q = 0; q < 8; ++q)
        if (ev_ == ev_row_[q]) part = q;
    const size_t ne = (size_t) n_expert_;
    // the next MoE layer's router on this layer's input, for pool_ahead()
    int j = (int) (&L - layers_.data()) + 1;
    while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
    if (j >= n_layer_) return;
    float* d = ahead_dev_ + part * 16 * ne;
    lin(layers_[(size_t) j].gate_inp, xn_, d, n, xq_);
    ck(cudaMemcpyAsync(h_ahead_ + part * 16 * ne, d, (size_t) n * ne * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "read ahead");
}

// HYPER_BRAIN=1: one conductor decision point.  Called from moe() after the router event is waited on, when h_rl_
// (this layer's scores) and h_ahead_ (the next MoE layer's scores) are both valid host data.  The tick is the
// engine's real state: this layer's routed ids, the one lookahead view this engine predicts, the engine's own
// residency, and the timing the engine measured (one slot's H2D at copy_ms_per_byte_, route_ms_ for a layer).  The
// conductor's actions run in its fixed order - Preloads value-descending through pool_claim(), then Evicts
// value-ascending through brain_evict() - and in no other order.
void Engine::brain_prefetch(int il, int n, size_t part) {
    if (!brain_on_ || !conductor_ || !pool_ || block_pass_ || n <= 0 || n > 16) return;
    if (n_used_ <= 0 || n_used_ > kMaxUsed) return;
    const size_t ne = (size_t) n_expert_;
    const int per_row = n_used_;
    float* const tmp = route_tmp_.data();
    int ids[16 * kMaxUsed];
    float wtmp[16 * kMaxUsed];
    // This layer's routed ids, by the rule the row loop below spells out, from the scores already on the host.  The
    // same call the row loop makes, so the brain observes exactly the routing the layer is about to compute.
    for (int r = 0; r < n; ++r)
        route(il, h_rl_ + (size_t) r * ne, tok_ ? tok_[r] : -1, ids + (size_t) r * per_row,
              wtmp + (size_t) r * per_row, tmp);
    // The view: the next MoE layer's router, scored on this layer's input by moe_router(), with the weights route()
    // gives as the planner's score (non-negative, summed per row and capped there, which is what plan_preloads()
    // expects).  part is the ev stream moe() is on, the same one moe_router() wrote.
    hyper::expert_brain::LayerView view;
    int n_views = 0;
    int j = il + 1;
    while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
    if (j < n_layer_) {
        int* const cand = brain_cand_.data();
        float* const score = brain_score_.data();
        for (int r = 0; r < n; ++r)
            route(j, h_ahead_ + part * 16 * ne + (size_t) r * ne, -1, cand + (size_t) r * per_row,
                  score + (size_t) r * per_row, tmp);
        view.layer = j;
        view.distance = 1;
        view.cand = cand;
        view.score = score;
        view.rows = n;
        view.per_row = per_row;
        view.experts = n_expert_;
        ++n_views;
    }
    brain_fill_resident(il);
    if (n_views > 0) {
        brain_fill_resident(j);
        view.resident = brain_resident_.data() + (size_t) j * ne;
    }
    hyper::expert_brain::Tick t;
    t.layer = il;
    t.rows = n;
    t.ids = ids;
    t.per_row = per_row;
    t.views = n_views > 0 ? &view : nullptr;
    t.n_views = n_views;
    t.resident = brain_resident_.data();
    // One expert's H2D at the rate load() measured, else the conductor's documented estimate; one layer's compute
    // from the staging path's own clock, else its estimate.  Both are engine numbers or named estimates, never a
    // second source, and the arm-off path never reads either.
    size_t slot_bytes = 0;
    for (const Layer& M : layers_) if (M.moe) { slot_bytes = M.gu2() + M.d_bytes; break; }
    t.copy_ms = (slot_bytes && copy_ms_per_byte_ > 0.0) ? (double) slot_bytes * copy_ms_per_byte_ : 0.146;
    t.layer_ms = route_ms_ > 0.0 ? route_ms_ : 0.250;
    t.n_expert = n_expert_;
    t.n_layer = n_layer_;
    constexpr int kActs = 64;
    hyper::expert_brain::Action acts[kActs];
    int cap = prefetch_k_ * n;   // the work the stock top-k did: k experts of each row
    if (cap > kActs) cap = kActs;
    const int na = conductor_->step(t, acts, cap);
    for (int i = 0; i < na; ++i) {
        const hyper::expert_brain::Action& a = acts[i];
        if (a.layer < 0 || a.layer >= n_layer_ || a.expert < 0 || a.expert >= n_expert_) continue;
        if (a.kind == hyper::expert_brain::ActKind::Preload) (void) pool_claim(a.layer, (size_t) a.expert);
        else brain_evict(a.layer, a.expert);
    }
    // HYPER_BRAIN_TRACE=1: one line a decision point, never a token.  Unset (the default) the branch is one bool.
    static const bool trace = [] {
        const char* v = std::getenv("HYPER_BRAIN_TRACE");
        return v && v[0] != '0';
    }();
    if (trace)
        std::fprintf(stderr, "brain: tick L%d rows %d views %d depth %d pre %d ev %d\n", il, n, n_views,
                     conductor_->last_depth(), conductor_->last_preloads(), conductor_->last_evicts());
}

// The engine's own residency as the brain reads it, one byte an expert.  layers_[].slot is the card, kept_ the RAM
// working set, pool_of_ the pool's slots: exactly the three facts pool_claim() tests, so a Preload the planner
// believes is missing is one the loader agrees is missing, and a hint can never disagree with the loader.  It is
// rewritten from those arrays at each decision point and never stored back: one residency truth, viewed here.
void Engine::brain_fill_resident(int layer) {
    const Layer& L = layers_[(size_t) layer];
    const size_t base = (size_t) layer * (size_t) n_expert_;
    unsigned char* const row = brain_resident_.data() + base;
    for (int e = 0; e < n_expert_; ++e) {
        const size_t x = base + (size_t) e;
        row[e] = (L.slot[(size_t) e] || (!kept_.empty() && kept_[x]) || (pool_ && pool_of_[x] >= 0)) ? 1u : 0u;
    }
}

// One Evict action, on the tier this engine can shrink one expert at a time: a pool slot is released for another
// expert, a kept RAM expert leaves the working set, and the expert's pages go as trim()'s go.  A card slot is left
// alone: this engine has no standalone evict of a VRAM slot - it changes hands only when the follower's trade gives
// it to another expert - so evicting a resident card expert is a no-op here, never a hole written into d_slots_.
void Engine::brain_evict(int layer, int expert) {
    const Layer& L = layers_[(size_t) layer];
    if (L.slot[(size_t) expert]) return;   // the card's: the follower's trade owns it, not this path
    const size_t x = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (pool_) {
        const int32_t v = pool_of_[x];
        if (v >= 0) {
            // A slot being read or copied cannot be handed on; the brain's intent waits for the next tick.
            if (pool_state_[(size_t) v].load(std::memory_order_acquire) != 0 || pool_pin_[(size_t) v]) return;
            if (pool_prot_[(size_t) v]) {
                pool_prot_[(size_t) v] = 0;
                --pool_sizes_[pool_size_of_[(size_t) layer]].nprot;
            }
            pool_of_[x] = -1;
            pool_who_[(size_t) v] = -1;
            pool_ref_[(size_t) v] = 0;
        }
    }
    if (!kept_.empty()) kept_[x] = 0;
    expert_bytes(L, expert, expert + 1, drop_pages);
}

// Layer j's likeliest prefetch_k_ experts of each of n tokens, as moe_router() guessed them before ev_: those the CPU
// would read from the files get a slot now, and pool_threads_ read them while this layer is computed, every token's
// best guess first, then every token's second, and so on.  A slot read ahead is held through the calls up to its
// layer's (a window's halves are a call each): held for the next call alone, it could go to the other half's misses
// before its own half came to it.  It is on trial: one its layer does not use goes when the clock comes to it.
void Engine::pool_ahead(int j, int n, size_t part, int k) {
    const size_t ne = (size_t) n_expert_;
    k = std::min(k, 16);
    n = std::min(n, 16);
    int32_t top[16][16];
    int m[16];
    for (int r = 0; r < n; ++r) {
        // the k best in one pass: a sort of all of them was a fifth of a millisecond a token on the laptop
        const float* g = h_ahead_ + part * 16 * ne + (size_t) r * ne;
        int32_t* t = top[r];
        float best[16];
        m[r] = 0;
        for (int e = 0; e < (int) ne; ++e) {
            const float s = g[e];
            if (m[r] == k && s <= best[k - 1]) continue;
            int at = m[r] < k ? m[r]++ : k - 1;
            for (; at > 0 && best[at - 1] < s; --at) best[at] = best[at - 1], t[at] = t[at - 1];
            best[at] = s;
            t[at] = e;
        }
    }
    if (!schedule_on_) {   // arm off: the loop this function always ran
        for (int q = 0; q < k; ++q)
            for (int r = 0; r < n; ++r) {
                if (q >= m[r]) continue;
                // no slot to spare: what was queued is still read
                if (pool_claim(j, (size_t) top[r][q]) == Claim::NoSlot) return;
            }
        return;
    }
    // HYPER_SCHEDULE=1: this call's candidates are one window.  They are predictions for layer j, so Warm: a
    // copy that misses its layer is still issued (the CPU reads it then), and only the ones the plan places
    // are claimed.  Nothing is claimed before the plan, so a transfer the plan leaves out moves no pool state.
    sched_.reset();
    const Layer& L = layers_[(size_t) j];
    const double now = sched_now_ms();
    const double deadline = hyper::net_load::deadline_of(now, j - sched_layer_, sched_layer_ms_);
    const unsigned long long bytes = (unsigned long long) (L.gu_bytes + L.u_bytes + L.d_bytes);
    for (int q = 0; q < k; ++q)
        for (int r = 0; r < n; ++r) {
            if (q >= m[r]) continue;
            const size_t e = (size_t) top[r][q], x = (size_t) j * ne + e;
            if (L.slot[e] || kept_[x] || pool_of_[x] >= 0) continue;   // resident or held: no byte to plan
            // kCapacity is 4096 and this window is at most 16 * 16, so add() cannot refuse one here.
            sched_add((int) e, hyper::net_load::TransferClass::Warm, bytes, deadline, now);
        }
    sched_.plan(now);
    for (int a = 0; a < sched_.size(); ++a) {
        if (!sched_.at(a).issued) continue;   // dropped is impossible for Warm; kept for the invariant's sake
        if (pool_claim(j, (size_t) sched_.at(a).id) == Claim::NoSlot) break;
    }
    sched_close();
}

// One (layer, expert) through the same claim path pool_ahead() takes, so the conductor's Preload actions and the
// stock top-k share one loader and the swap machinery never learns of a second one.  A resident, kept or already
// claimed expert is a no-op; a size whose slots are all held is reported.  pool_ahead() stops on it; the conductor
// goes on to its next action, because a different layer is a different size class with slots of its own.
Engine::Claim Engine::pool_claim(int j, size_t e) {
    const Layer& L = layers_[(size_t) j];
    const size_t ne = (size_t) n_expert_;
    const size_t x = (size_t) j * ne + e;
    if (L.slot[e] || kept_[x] || pool_of_[x] >= 0) return Claim::Skipped;
    const size_t v = pool_victim(j);
    if (v == SIZE_MAX) return Claim::NoSlot;
    if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
    pool_who_[v] = (int64_t) x;
    pool_of_[x] = (int32_t) v;
    pool_tick_[v] = pool_now_ + 4;
    pool_queue(L, e, (int32_t) v, false);
    return Claim::Claimed;
}

// Layer j's likeliest experts of each of n tokens, read through the file cache while this layer is computed, so
// that the CPU's read of them finds their pages warm. The top k are the ones moe_router() scored for this layer.
// Only the experts the CPU would read are taken: not the card's, not one the pages of which are locked in RAM
// (--lock-experts), and not one that is held already. The job is bounded in experts and in bytes, and one is out
// at a time: a newer job replaces the one not started.
void Engine::prefetch_ahead(int j, int n, size_t part, int k) {
    if (!pre_ready_ || pool_ || pre_warmed_.empty()) return;
    // An expert is marked read ahead only once its job has started: the thread adds that job's experts here, and
    // this thread makes them the map's.  A replaced job never marks its experts, so they may be chosen again.
    {
        std::lock_guard<std::mutex> l(pre_m_);
        for (const size_t x : pre_done_)
            if (x < pre_warmed_.size()) pre_warmed_[x] = 1;
        pre_done_.clear();
    }
    const Layer& L = layers_[(size_t) j];
    const size_t ne = (size_t) n_expert_;
    k = std::min(k, 16);
    n = std::min(n, 16);
    int32_t top[16][16];
    int m[16];
    for (int r = 0; r < n; ++r) {
        // the k best in one pass, as pool_ahead() takes them
        const float* g = h_ahead_ + part * 16 * ne + (size_t) r * ne;
        int32_t* t = top[r];
        float best[16];
        m[r] = 0;
        for (int e = 0; e < (int) ne; ++e) {
            const float s = g[e];
            if (m[r] == k && s <= best[k - 1]) continue;
            int at = m[r] < k ? m[r]++ : k - 1;
            for (; at > 0 && best[at - 1] < s; --at) best[at] = best[at - 1], t[at] = t[at - 1];
            best[at] = s;
            t[at] = e;
        }
    }
    constexpr size_t kMost = 6;                      // experts one job reads
    constexpr size_t kMostBytes = size_t(16) << 20;  // and their bytes
    std::vector<std::pair<const uint8_t*, size_t>> job;
    std::vector<size_t> warm;
    size_t bytes = 0, experts = 0;
    for (int q = 0; q < k && experts < kMost; ++q)
        for (int r = 0; r < n && experts < kMost; ++r) {
            if (q >= m[r]) continue;
            const size_t e = (size_t) top[r][q], x = (size_t) j * ne + e;
            if (L.slot[e] || pre_warmed_[x]) continue;
            if (!kept_.empty() && kept_[x]) continue;     // held: its pages are this process's already
            if (!locked_.empty() && locked_[x]) continue;  // --lock-experts: locked in RAM, so read no more
            const size_t add = L.gu_bytes + L.u_bytes + L.d_bytes;
            if (bytes + add > kMostBytes) {
                experts = kMost;   // as large as one job goes
                break;
            }
            bytes += add;
            ++experts;
            warm.push_back(x);
            job.emplace_back(L.exp_gate + e * L.gu_stride, L.gu_bytes);
            job.emplace_back(L.exp_up + e * L.u_stride, L.u_bytes);
            job.emplace_back(L.exp_down + e * L.d_bytes, L.d_bytes);
        }
    if (job.empty()) return;
    // HYPER_SCHEDULE=1: these are file-page warms, the cheapest class there is - a page that arrives late was
    // never going to stall the token, and the CPU's own read takes the file.  One window over this job: the
    // planner drops any read whose bytes cannot arrive before its layer, and the job it hands the thread holds
    // only the ones it placed.  The three spans an expert was pushed as are rebuilt in the same order.
    if (schedule_on_ && !warm.empty()) {
        sched_.reset();
        const double now = sched_now_ms();
        const double deadline = hyper::net_load::deadline_of(now, j - sched_layer_, sched_layer_ms_);
        const unsigned long long bytes = (unsigned long long) (L.gu_bytes + L.u_bytes + L.d_bytes);
        for (size_t i = 0; i < warm.size(); ++i)
            sched_add((int) i, hyper::net_load::TransferClass::Guess, bytes, deadline, now);
        sched_.plan(now);
        std::vector<std::pair<const uint8_t*, size_t>> kept_job;
        std::vector<size_t> kept_warm;
        for (size_t i = 0; i < warm.size(); ++i) {
            if (!sched_.at((int) i).issued) continue;   // dropped: the pages stay cold and that is free
            const size_t e = warm[i] % ne;
            kept_warm.push_back(warm[i]);
            kept_job.emplace_back(L.exp_gate + e * L.gu_stride, L.gu_bytes);
            kept_job.emplace_back(L.exp_up + e * L.u_stride, L.u_bytes);
            kept_job.emplace_back(L.exp_down + e * L.d_bytes, L.d_bytes);
        }
        job.swap(kept_job);
        warm.swap(kept_warm);
        sched_close();
    }
    if (job.empty()) return;
    {
        std::lock_guard<std::mutex> l(pre_m_);
        if (pre_quit_) return;
        // the job not started yet gives way to this one, and its experts are not marked: they were never read
        pre_job_.swap(job);
        pre_job_warm_.swap(warm);
        pre_have_ = true;
    }
    pre_cv_.notify_one();
}

// pre_thread_: one read of the spans prefetch_ahead() named, through read_file(), and then it waits for the next.
// The experts of a job it has started are handed back to prefetch_ahead()'s thread to mark, so the map is written
// by one thread only. The buffer and the file handles are the thread's and go when it does. Nothing is reported:
// a read that fails leaves the pages as they were, and the CPU's own read of the expert then takes the file.
void Engine::prefetch_loop() {
    constexpr size_t kBuf = size_t(4) << 20;
    std::vector<uint8_t> buf(kBuf);
    std::vector<std::pair<const uint8_t*, size_t>> job;
    std::vector<size_t> warm;
    for (;;) {
        {
            std::unique_lock<std::mutex> l(pre_m_);
            pre_cv_.wait(l, [&] { return pre_quit_ || pre_have_; });
            if (pre_quit_) return;
            job.swap(pre_job_);
            warm.swap(pre_job_warm_);
            pre_have_ = false;
            warm.clear();
        }
        for (const auto& s : job)
            for (size_t at = 0; at < s.second; at += kBuf)
                if (!read_file(buf.data(), s.first + at, std::min(kBuf, s.second - at))) break;
        {
            // Only now that the reads have run is a job's experts marked read ahead: one taken and not yet read is
            // not warm.  A replaced job never reaches here, so its experts may be chosen again.
            std::lock_guard<std::mutex> l(pre_m_);
            pre_done_.insert(pre_done_.end(), warm.begin(), warm.end());
        }
        warm.clear();
        job.clear();
    }
}

int Engine::first_moe_layer() const {
    int il = 0;
    while (il < n_layer_ && !layers_[(size_t) il].moe) ++il;
    return il;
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

// After the load: the slots take the experts the profile has used most of those outside kept_ and the card, read
// on every CPU thread, so that the first answer finds them.
void Engine::pool_fill() {
    const size_t ne = (size_t) n_expert_;
    std::vector<std::pair<int64_t, size_t>> cands;
    for (size_t il = 0; il < layers_.size(); ++il)
        if (layers_[il].moe)
            for (size_t e = 0; e < ne; ++e)
                if (!layers_[il].slot[e] && !kept_[il * ne + e])
                    cands.push_back({prior_.empty() ? 0 : prior_[il * ne + e], il * ne + e});
    std::sort(cands.rbegin(), cands.rend());
    struct Fill {
        size_t x;
        PoolRead r;
    };
    std::vector<Fill> fills;
    std::vector<size_t> next;   // by size: the next slot to fill
    for (const PoolSize& z : pool_sizes_) next.push_back(z.first);
    for (const auto& cand : cands) {
        const size_t x = cand.second, c = pool_size_of_[x / ne], k = next[c];
        PoolSize& z = pool_sizes_[c];
        if (k == z.first + z.n) continue;
        ++next[c];
        if (pool_who_[k] >= 0) pool_of_[(size_t) pool_who_[k]] = -1;
        pool_who_[k] = (int64_t) x;
        pool_of_[x] = (int32_t) k;
        pool_prot_[k] = k - z.first < z.prot_max;   // the profile's most used start held
        fills.push_back({x, {x % ne, (int32_t) k, false}});
    }
    workers_->run((int) fills.size(), [&](int t) { pool_read(layers_[fills[(size_t) t].x / ne], fills[(size_t) t].r); });
    for (const Fill& f : fills)
        if (!f.r.ok) {
            pool_of_[f.x] = -1;
            pool_who_[(size_t) f.r.s] = -1;
            pool_prot_[(size_t) f.r.s] = 0;
        }
    for (PoolSize& z : pool_sizes_)
        z.nprot = (size_t) std::count(pool_prot_.begin() + (ptrdiff_t) z.first,
                                      pool_prot_.begin() + (ptrdiff_t) (z.first + z.n), 1);
}

// After a prompt of 4,096 tokens or more, at the answer's first call: the held part of each size of slot (prot_max)
// takes the experts the prompt used most, read on every CPU thread; the slots of experts it used less give way.
// The answer to a new document routes to its experts, not to the last answer's: after a 32K prompt the slots
// missed 4.5 experts a token, and waiting for them was the CPU's whole extra time.
void Engine::pool_reseed() {
    prompt_rows_ = 0;
    const size_t ne = (size_t) n_expert_;
    std::vector<std::pair<float, size_t>> cands;
    for (size_t il = 0; il < layers_.size(); ++il)
        if (layers_[il].moe)
            for (size_t e = 0; e < ne; ++e)
                if (!layers_[il].slot[e] && !kept_[il * ne + e] && prompt_use_[il * ne + e] > 0.f)
                    cands.push_back({prompt_use_[il * ne + e], il * ne + e});
    std::fill(prompt_use_.begin(), prompt_use_.end(), 0.f);
    size_t held = 0;
    for (const PoolSize& z : pool_sizes_) held += z.prot_max;
    const size_t want = std::min(cands.size(), held);
    std::partial_sort(cands.begin(), cands.begin() + (ptrdiff_t) want, cands.end(), std::greater<>());
    std::vector<uint8_t> wanted(layers_.size() * ne, 0);
    for (size_t k = 0; k < want; ++k) wanted[cands[k].second] = 1;
    // by size: the slots that may take them, the last one first, and how many more may be held
    std::vector<std::vector<size_t>> free(pool_sizes_.size());
    std::vector<size_t> room;
    for (size_t c = 0; c < pool_sizes_.size(); ++c) {
        const PoolSize& z = pool_sizes_[c];
        room.push_back(z.prot_max);
        for (size_t v = z.first + z.n; v-- > z.first;)
            if (!pool_pin_[v] && pool_state_[v].load(std::memory_order_acquire) != 1 &&
                (pool_who_[v] < 0 || !wanted[(size_t) pool_who_[v]]))
                free[c].push_back(v);
    }
    struct Fill {
        size_t x;
        PoolRead r;
    };
    std::vector<Fill> fills;
    for (size_t k = 0; k < want; ++k) {
        const size_t x = cands[k].second, c = pool_size_of_[x / ne];
        if (room[c] == 0) continue;
        --room[c];
        if (pool_of_[x] >= 0) {
            pool_prot_[(size_t) pool_of_[x]] = 1;
            continue;
        }
        if (free[c].empty()) continue;
        const size_t v = free[c].back();
        free[c].pop_back();
        if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
        pool_who_[v] = (int64_t) x;
        pool_of_[x] = (int32_t) v;
        pool_prot_[v] = 1;
        pool_tick_[v] = pool_ref_[v] = 0;
        fills.push_back({x, {x % ne, (int32_t) v, false}});
    }
    workers_->run((int) fills.size(), [&](int t) { pool_read(layers_[fills[(size_t) t].x / ne], fills[(size_t) t].r); });
    for (const Fill& f : fills)
        if (!f.r.ok) {
            pool_of_[f.x] = -1;
            pool_who_[(size_t) f.r.s] = -1;
            pool_prot_[(size_t) f.r.s] = 0;
        }
    for (PoolSize& z : pool_sizes_)
        z.nprot = (size_t) std::count(pool_prot_.begin() + (ptrdiff_t) z.first,
                                      pool_prot_.begin() + (ptrdiff_t) (z.first + z.n), 1);
}

uint8_t* Engine::pool_at(size_t v) const {
    size_t c = 0;
    while (v >= pool_sizes_[c].first + pool_sizes_[c].n) ++c;
    return pool_.get() + pool_sizes_[c].at + (v - pool_sizes_[c].first) * pool_sizes_[c].bytes;
}

// The slot of layer il's size that p is in, or SIZE_MAX: p is in the mapping.
size_t Engine::pool_slot_of(int il, const uint8_t* p) const {
    const PoolSize& z = pool_sizes_[pool_size_of_[(size_t) il]];
    const uintptr_t a = (uintptr_t) pool_.get() + z.at, q = (uintptr_t) p;
    if (q < a || q >= a + z.n * z.bytes) return SIZE_MAX;
    return z.first + (size_t) (q - a) / z.bytes;
}

// The slot of layer il's size that the next expert takes: the hand of that size's clock goes past those this call or
// the next one holds, that are being read or that an upload copies, and past the held ones (pool_prot_), clearing
// the mark of those used since it last came by and putting the others back on trial while too many are held.  It
// takes the first trial slot.  A search of every slot for the least lately used one was a few million comparisons a
// step on the thread that computes the CPU's experts.  SIZE_MAX: none after three rounds.
size_t Engine::pool_victim(int il) {
    PoolSize& z = pool_sizes_[pool_size_of_[(size_t) il]];
    for (size_t k = 0; k < 3 * z.n; ++k) {
        const size_t v = z.first + z.hand++ % z.n;
        if (pool_tick_[v] >= pool_now_ || pool_pin_[v] || pool_state_[v].load(std::memory_order_acquire) == 1)
            continue;
        if (pool_prot_[v]) {
            if (pool_ref_[v]) {
                pool_ref_[v] = 0;
            } else if (z.nprot > z.prot_max) {
                pool_prot_[v] = 0;
                --z.nprot;
            }
            continue;
        }
        return v;
    }
    return SIZE_MAX;
}

void Engine::pool_run(const PoolJob& job) {
    if (job.s < 0) {   // the pages of an expert that changed places in kept_ (follow_loop()): read in, or let go
        if (job.s == kTouch) touch_pages(job.src, job.n);
        else drop_pages(job.src, job.n);
        return;
    }
    const size_t v = (size_t) job.s;
    if (!read_file(job.dst, job.src, job.n)) pool_failed_[v].store(1, std::memory_order_relaxed);
    if (pool_pending_[v].fetch_sub(1, std::memory_order_acq_rel) == 1)   // its last piece
        pool_state_[v].store(pool_failed_[v].load(std::memory_order_relaxed) ? 2 : 0, std::memory_order_release);
}

// A read thread without a job spins 2 ms before it sleeps: an answer queues reads every layer, a fraction of a
// millisecond apart.
void Engine::pool_loop() {
    for (;;) {
        const Clock::time_point t0 = Clock::now();
        while (pool_n_.load(std::memory_order_acquire) == 0 && Clock::now() - t0 < std::chrono::milliseconds(2))
            hyper::platform::cpu_relax();
        PoolJob job;
        {
            std::unique_lock<std::mutex> l(pool_m_);
            pool_cv_.wait(l, [&] { return pool_quit_ || !pool_jobs_.empty() || !pool_pages_.empty(); });
            if (pool_quit_) return;
            std::deque<PoolJob>& q = pool_jobs_.empty() ? pool_pages_ : pool_jobs_;
            job = q.front();
            q.pop_front();
            pool_n_.fetch_sub(1, std::memory_order_relaxed);
        }
        pool_run(job);
    }
}

// A thread that waits for a read takes the first piece queued (those of the reads a call waits for are first);
// false when none is.  Spinning, the CPU's threads left a call's few late experts to the read threads alone.
bool Engine::pool_help() {
    PoolJob job;
    {
        std::lock_guard<std::mutex> l(pool_m_);
        if (pool_jobs_.empty()) return false;
        job = pool_jobs_.front();
        pool_jobs_.pop_front();
        pool_n_.fetch_sub(1, std::memory_order_relaxed);
    }
    pool_run(job);
    return true;
}

// Expert e of L into slot s by the read threads, in pieces of 256 KiB: ahead of what is queued with `first`, for a
// call that is about to compute it.  The threads that wait for it share its pieces; in pieces of 64 KiB a piece took
// 89 to 109 us on the laptop while the others read (one of 256 KiB 143 to 154), and the call waited longer.
void Engine::pool_queue(const Layer& L, size_t e, int32_t s, bool first) {
    constexpr int kMost = 64;
    uint8_t* p = pool_at((size_t) s);
    const std::pair<uint8_t*, const uint8_t*> part[3] = {{p, L.exp_gate + e * L.gu_stride},
                                                         {p + L.gu_bytes, L.exp_up + e * L.u_stride},
                                                         {p + L.gu2(), L.exp_down + e * L.d_bytes}};
    const size_t bytes[3] = {L.gu_bytes, L.u_bytes, L.d_bytes};
    // pieces of the larger experts grow so that each matrix takes at most a third of jobs
    const size_t most = (std::max({bytes[0], bytes[1], bytes[2]}) + kMost / 3 - 1) / (kMost / 3);
    const size_t piece = std::max(size_t(256) << 10, (most + 4095) / 4096 * 4096);
    PoolJob jobs[kMost];
    int n = 0;
    for (int k = 0; k < 3; ++k)
        for (size_t at = 0; at < bytes[k]; at += piece)
            jobs[n++] = {part[k].first + at, part[k].second + at, std::min(piece, bytes[k] - at), s};
    pool_failed_[(size_t) s].store(0, std::memory_order_relaxed);
    pool_pending_[(size_t) s].store(n, std::memory_order_relaxed);
    pool_state_[(size_t) s].store(1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> l(pool_m_);
        if (first) pool_jobs_.insert(pool_jobs_.begin(), jobs, jobs + n);
        else pool_jobs_.insert(pool_jobs_.end(), jobs, jobs + n);
        pool_n_.fetch_add(n, std::memory_order_release);
    }
    pool_cv_.notify_all();
}

// One token's router scores with Options::cache_bias added to the ones of the experts in VRAM.
const float* Engine::biased(const Layer& L, const float* scores) {
    for (int e = 0; e < n_expert_; ++e) bias_rl_[(size_t) e] = scores[e] + (L.slot[(size_t) e] ? opt_.cache_bias : 0.f);
    return bias_rl_.data();
}

// The call's experts from pool_'s slots.  One not there takes the slot pool_victim() gives and goes on
// pool_reads_, which moe() hands the read threads ahead of everything else.
void Engine::pool_take(const Layer& L, int il, CpuExpert* host, int n) {
    const size_t ne = (size_t) n_expert_;
    ++pool_now_;
    pool_reads_.clear();
    for (int i = 0; i < n; ++i) {
        const size_t e = (size_t) (host[i].gate - L.exp_gate) / L.gu_stride;
        if (kept_[(size_t) il * ne + e]) continue;   // through the mapping
        int32_t& s = pool_of_[(size_t) il * ne + e];
        if (s >= 0 && !pool_prot_[(size_t) s]) {   // used after it was read: held
            pool_prot_[(size_t) s] = 1;
            ++pool_sizes_[pool_size_of_[(size_t) il]].nprot;
        }
        if (s < 0) {
            const size_t v = pool_victim(il);
            if (v == SIZE_MAX) continue;   // every slot held by this call or the next: the mapping, then
            if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
            pool_who_[v] = (int64_t) ((size_t) il * ne + e);
            s = (int32_t) v;
            pool_reads_.push_back({e, s, false});
        }
        pool_tick_[(size_t) s] = pool_now_;
        pool_ref_[(size_t) s] = 1;
        uint8_t* p = pool_at((size_t) s);
        host[i].gate = p;
        host[i].up = p + L.gu_bytes;
        host[i].down = p + L.gu2();
    }
}

// Expert e of layer il's bytes in its pool_ slot, or nullptr: none, or still being read.
const uint8_t* Engine::pool_has(int il, int e) const {
    const int32_t v = pool_ ? pool_of_[(size_t) il * n_expert_ + (size_t) e] : -1;
    if (v < 0 || pool_state_[(size_t) v].load(std::memory_order_acquire) != 0) return nullptr;
    return pool_at((size_t) v);
}

void Engine::pool_read(const Layer& L, PoolRead& r) {
    uint8_t* p = pool_at((size_t) r.s);
    r.ok = read_file(p, L.exp_gate + r.e * L.gu_stride, L.gu_bytes) &&
           read_file(p + L.gu_bytes, L.exp_up + r.e * L.u_stride, L.u_bytes) &&
           read_file(p + L.gu2(), L.exp_down + r.e * L.d_bytes, L.d_bytes);
}

// The routed experts of tokens that come a few at a time.  moe_router() is on its way, with ev_ behind it.  True
// when experts were computed on the CPU: their sum waits in h_cpu_ for moe_add().  `first` is run once, by the
// thread that hands the cached experts to the card and ahead of them.
bool Engine::moe(Layer& L, int il, int n, const std::function<void()>* first) {
    const size_t e_row = (size_t) n_embd_;
    const bool timed = moe_time_on();
    // kFamilies moe_pipeline: the CPU experts are posted here and joined in moe_add(), so this thread is free to
    // enqueue what comes next.  A window's halves take moe() on two threads at once and a prompt batch goes through
    // moe_rows(); both keep the blocking path.
    const bool pipe = moe_pipeline_ && !block_pass_ && first == nullptr && n <= kCpuRows && !(windowed_ && halves_);
    moe_pipeline_drain();   // the layer before's posted job, if a caller ever left one: no-op in the ordinary flow
    Clock::time_point t0 = Clock::now();
    const Clock::time_point host0 = t0;
    // The router fence polls its event instead of letting the driver block on it.  A blocking wait that is not
    // already satisfied costs a scheduler quantum on Windows, and this fence runs once a layer; the poll keeps the
    // thread awake for the microseconds the queue needs, then yields after 20,000 pauses.  HYPER_ROUTER_SPIN=0 is
    // the control arm that goes back to the blocking wait.
    static const bool router_spin = hyper::flag_on_by_default(std::getenv("HYPER_ROUTER_SPIN"));
    if (router_spin) {
        for (unsigned long spins = 0; cudaEventQuery((cudaEvent_t) ev_) == cudaErrorNotReady; ++spins) {
            if (spins < 20000ul) {
                _mm_pause();
            } else {
                SwitchToThread();
            }
        }
        (void) cudaGetLastError();   // cudaErrorNotReady from a poll is not an error
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    }
    const double fence_ms = ms_since(t0);
    stats_.route_wait_ms += fence_ms;
    if (timed) {
        const int slot = il >= 0 && il < 128 ? il : 127;
        g_fence_ns[slot].fetch_add((long long) (fence_ms * 1e6), std::memory_order_relaxed);
    }
    if (block_pass_) route_block(il, h_rl_, n);
    if (pool_ && prompt_rows_ >= 4096 && !block_pass_) {
        rekeep();
        pool_reseed();
    }
    // HYPER_BRAIN=1: with the arm on, the conductor decides the pool's preload/evict set at every routed layer and
    // replaces the stock top-k.  It is cheap per layer because its own cadence (set_layer_cadence, set at load)
    // records this layer's hits only; the clock, the heat decay and adapt() run once per token group.  Off, the
    // stock pool_ahead()/prefetch_ahead() block below is the old block unchanged - one bool test is the whole cost.
    if (prefetch_k_ > 0 && !block_pass_ && n <= 16) {   // as moe_router() asked for it
        size_t part = 0;
        for (size_t q = 0; q < 8; ++q)
            if (ev_ == ev_row_[q]) part = q;
        if (brain_on_) {
            brain_prefetch(il, n, part);   // the conductor's set, in its own order
        } else {
            int j = il + 1;
            while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
            if (j < n_layer_) {   // into slots, or with no pool into the file cache (HYPER_PREFETCH=1).
                if (pool_) pool_ahead(j, n, part, prefetch_k_);
                else prefetch_ahead(j, n, part, prefetch_k_);
            }
        }
    }

    // HYPER_EXPERT_CACHE=v2: the cross-layer predictor proposes this layer's experts from the previous MoE layer's
    // experts for the same rows.  It reads a host table only and is fed by layer_learn_row() below.
    if (policy_ && cache_gen_ >= 2 && pred_layer_ && !block_pass_ && n <= hyper::core::kPolicyLayerRows)
        policy_->layer_predict(il);

    const float limit = clamp_exp_[(size_t) il];
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_);
    bool any_host = false;
    // A window's tokens together: the CPU reads an expert that several of them chose once.
    for (int at = 0; at < n; at += kCpuRows) {
        const int m = std::min(kCpuRows, n - at);
        struct Cached {
            const uint8_t* slot;
            float w;
            int row;
            int e;
        };
        CpuExpert host[kCpuRows * kMaxUsed];
        Cached cached[kCpuRows * kMaxUsed];
        int32_t host_e[kCpuRows * kMaxUsed], host_k[kCpuRows * kMaxUsed];   // a host entry's expert and its place
        float host_rel[kCpuRows * kMaxUsed];   // and its weight's share of its token's experts' weight
        int n_host = 0, n_cached = 0;
        for (int t = 0; t < m; ++t) {
            int ids[kMaxUsed];
            float w[kMaxUsed];
            const float* scores = h_rl_ + (size_t) (at + t) * n_expert_;
            route(il, opt_.cache_bias > 0.f ? biased(L, scores) : scores, tok_ ? tok_[at + t] : -1, ids, w,
                  route_tmp_.data());
            if (opt_.cache_bias > 0.f) {
                // --cache-bias: the biased scores chose the experts; the weights are the router's own, a softmax of
                // the scores it gave the chosen ones
                float mx = scores[ids[0]], sum = 0.f;
                for (int k = 1; k < n_used_; ++k) mx = std::max(mx, scores[ids[k]]);
                for (int k = 0; k < n_used_; ++k) sum += w[k] = std::exp(scores[ids[k]] - mx);
                for (int k = 0; k < n_used_; ++k) w[k] /= sum;
            }
            float w_all = 0.f;
            for (int k = 0; k < n_used_; ++k) w_all += w[k];
            // The partner memory: one observe per routed token per layer, here where the routing is already on the
            // host, and only while some expert is outside the cache (an all-resident cache needs no hint).
            if (!block_pass_ && !all_cached()) {
                uint16_t he[ExpertHint::kMaxN];
                const int hn = std::min(n_used_, ExpertHint::kMaxN);
                for (int k = 0; k < hn; ++k) he[k] = (uint16_t) ids[k];
                hint_.observe(il, he, hn);
            }
            // HYPER_EXPERT_CACHE=v2: the cross-layer table learns this row's pairs.  During a window the rows are
            // captures and teach nothing until keep() accepts them, but the row's ids are remembered so the next
            // layer can predict within the same window.  The token-window table learns a plain call's rows here;
            // a window's accepted rows are learned in keep(), where the kept count is known.
            if (policy_ && cache_gen_ >= 2 && !block_pass_) {
                if (n <= hyper::core::kPolicyLayerRows)
                    policy_->layer_learn_row(il, at + t, ids, n_used_, !spec_hold_);
                if (pred_context_ && !windowed_ && !spec_hold_)
                    policy_->context_learn_row(il, at + t, ids, n_used_);
            }
            for (int k = 0; k < n_used_; ++k) {
                // a block of guesses routed among fewer experts than a token takes: the rest weigh nothing
                if (block_pass_ && w[k] == 0.f) continue;
                host_rel[n_host] = w_all > 0.f ? w[k] / w_all : 1.f;
                const size_t e = (size_t) ids[k];
                // a block's guesses are not the answer's tokens: the cache is not filled by them
                if (!block_pass_) {
                    ++use_[(size_t) il * n_expert_ + e];
                    if (n_swap_ > 0) recent_[(size_t) il * n_expert_ + e] += 1.f;
                    if (policy_) {
                        if (spec_capture_) {   // a guess's row: kept in a capture, observed only if keep() keeps it
                            const size_t si = ((size_t) il * (size_t) spec_rows_ + (size_t) (at + t)) * (size_t) n_used_ +
                                              (size_t) k;
                            if (si < spec_ids_.size()) spec_ids_[si] = (int32_t) e;
                            spec_valid_ = true;
                        } else if (!spec_hold_) {
                            policy_->observe((size_t) il * n_expert_ + e);
                            policy_->mark_pass((size_t) il * n_expert_ + e);
                        }
                    }
                }
                // NVFP4's down scale goes on the weight (ExpertScales)
                const float we = L.h_s_down.empty() ? w[k] : w[k] * L.h_s_down[e];
                // R04: a predicted copy still on its way for this expert is waited on here, the first place its
                // weights are read, and nowhere earlier.  A copy that has already landed makes the wait free.
                if (prefetch_on_ && !block_pass_ && !L.slot[e]) {
                    if (Swap* ps = in_flight_swap(il, (int) e)) wait_and_claim(*ps);
                }
                if (const uint8_t* s = L.slot[e]) {
                    if (!block_pass_ && cache_gen_ >= 2 && policy_) policy_->note_hit();
                    cached[n_cached++] = {s, we, at + t, (int) e};
                    continue;
                }
                if (!block_pass_ && cache_gen_ >= 2 && policy_) policy_->note_miss();
                host_e[n_host] = (int32_t) e;
                host_k[n_host] = k;
                host[n_host++] = {L.exp_gate + e * L.gu_stride, L.exp_up + e * L.u_stride, L.exp_down + e * L.d_bytes,
                                  we, t, L.h_s_gate.empty() ? 1.f : L.h_s_gate[e], L.h_s_up.empty() ? 1.f : L.h_s_up[e]};
            }
        }
        // Hyper's HYPER_ROUTE_TAIL_SKIP: an expert outside VRAM that every token here ranks at tail_skip or later
        // adds little to any of them, so it is not computed.  The others keep the weights the router gave them.
        // Options::skip_weight in place of the places: one whose weight is under that share of its token's experts'
        // weight, for every token here.  It keeps an expert the router weighs high at any place, and leaves out one it
        // weighs low at any place, so for the same change of the answers it leaves out more (docs/BACKENDS.md).
        const bool split_sel = split_moe_ && !block_pass_ && !pool_ && split_stage_ != nullptr;
        if (opt_.skip_weight > 0.f) {
            int kept = 0;
            int keep_i[kCpuRows * kMaxUsed];
            for (int i = 0; i < n_host; ++i) {
                bool low = true;
                for (int j = 0; j < n_host && low; ++j) low = host_e[j] != host_e[i] || host_rel[j] < opt_.skip_weight;
                if (low) ++stats_.tail_experts;
                else {
                    keep_i[kept] = i;   // HYPER_SPLIT_MOE: the lane orders host[] by the router's place
                    host[kept++] = host[i];
                }
            }
            if (split_sel)
                for (int q = 0; q < kept; ++q) {
                    host_e[q] = host_e[keep_i[q]];
                    host_k[q] = host_k[keep_i[q]];
                    host_rel[q] = host_rel[keep_i[q]];
                }
            n_host = kept;
        } else if (opt_.tail_skip > 0 || opt_.tail_skip_auto) {
            int kept = 0;
            int keep_i[kCpuRows * kMaxUsed];
            hyper::core::TailDrop probe;
            probe.auto_mode = opt_.tail_skip_auto;
            probe.rows = n;
            probe.requested = opt_.tail_skip;
            for (int i = 0; i < n_host; ++i) {
                const bool low = hyper::core::tail_drops_all(probe, n_host, [&](int j, int& place, float& share) {
                    if (host_e[j] != host_e[i]) return false;   // another expert's entry for another token
                    place = host_k[j];
                    share = host_rel[j];
                    return true;
                });
                if (low) ++stats_.tail_experts;
                else {
                    keep_i[kept] = i;   // HYPER_SPLIT_MOE: the lane orders host[] by the router's place
                    host[kept++] = host[i];
                }
            }
            if (split_sel)
                for (int q = 0; q < kept; ++q) {
                    host_e[q] = host_e[keep_i[q]];
                    host_k[q] = host_k[keep_i[q]];
                    host_rel[q] = host_rel[keep_i[q]];
                }
            n_host = kept;
        }
        if (pool_) pool_take(L, il, host, n_host);
        // HYPER_SPLIT_MOE: the lane takes the entries the router placed highest, up to kSplitRows, and the CPU
        // computes the rest.  The share is of host[]'s entries, rounded down and at least one, and the CPU keeps
        // one, so its array is never empty.  This is why the answer can move in the last bits: h_cpu_ now holds a
        // smaller group than it did.
        int n_split = 0;
        CpuExpert split_ex[kSplitRows];
        if (split_sel && n_host >= 2) {
            n_split = std::max(1, std::min(kSplitRows, (int) (split_share_ * (float) n_host)));
            if (n_split >= n_host) n_split = n_host - 1;
            bool taken[kCpuRows * kMaxUsed] = {};
            for (int j = 0; j < n_split; ++j) {
                int best = -1;
                for (int i = 0; i < n_host; ++i) {
                    if (taken[i]) continue;
                    if (best < 0 || host_k[i] < host_k[best] ||
                        (host_k[i] == host_k[best] && host_rel[i] > host_rel[best]))
                        best = i;
                }
                taken[best] = true;
                split_ex[j] = host[best];
            }
            int kept = 0;
            for (int i = 0; i < n_host; ++i)
                if (!taken[i]) host[kept++] = host[i];
            n_host = kept;
        }
        stats_.gpu_experts += n_cached + n_split;
        stats_.cpu_experts += n_host;
        // The launches cost this thread more than they cost the card, so each one less counts.  The cached experts
        // go kSlots at a time, a launch a stage for all of them: gate and up, the activation, its quantization,
        // down.  Then one launch adds up to kSumRows of them into their tokens' rows, in the order they came.  A
        // format without a kernel for several matrices gets the four launches an expert.
        // Nothing else goes to the stream until the CPU experts are done, so one of their threads hands these to
        // the card meanwhile: on this thread they held the CPU experts up.
        const std::function<void()> launch = [&] {
            const Clock::time_point l0 = Clock::now();
            const int launch_n = 1;
            if (split_) cudaSetDevice(device_);   // one of the experts' threads, which every card's engine shares
            if (first && at == 0) (*first)();
            const size_t ff = (size_t) n_ff_exp_, q8_row = kernels::native_q8_1_bytes(n_ff_exp_);
            // the scratch holds rows_ experts' values, and a launch's down rows stay inside one add_scaled's kSumRows
            const int most = kernels::native_mmvq_slots_wide() ? kSlots : 8;
            const int per = rows_ >= most ? most : rows_ >= 8 ? 8 : 1;
            ScaledRows sum{};
            for (int i0 = 0; i0 < n_cached; i0 += per) {
                const int m = std::min(per, n_cached - i0);
                kernels::MmvqSlots gate_up{}, up{}, down{};
                for (int j = 0; j < m; ++j) {
                    const Cached& c = cached[i0 + j];
                    gate_up.w[j] = c.slot;
                    gate_up.x[j] = (const uint8_t*) xq_ + (size_t) c.row * xq_row;
                    gate_up.y[j] = g_ + (size_t) j * 2 * ff;
                    up.w[j] = c.slot + L.gu_bytes;
                    up.x[j] = gate_up.x[j];
                    up.y[j] = gate_up.y[j] + ff;
                    down.w[j] = c.slot + L.gu2();
                    down.x[j] = (const uint8_t*) q8_ + (size_t) j * q8_row;
                    down.y[j] = d_ + (size_t) ((i0 + j) % kSumRows) * e_row;
                }
                // a mixed layer's gate and up are each a matrix of n_ff rows of its own type, up's into the second half
                const int gu_rows = L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_;
                const bool one = m > 1 && kernels::native_mmvq_slots((int) L.gu_type, gate_up, m, n_embd_, gu_rows, st_);
                for (int j = 0; j < m && !one; ++j)
                    kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], n_embd_, gu_rows, 1,
                                         st_);
                if (L.mixed()) {
                    const bool one_u = m > 1 && kernels::native_mmvq_slots((int) L.u_type, up, m, n_embd_, n_ff_exp_, st_);
                    for (int j = 0; j < m && !one_u; ++j)
                        kernels::native_mmvq((int) L.u_type, up.w[j], up.x[j], up.y[j], n_embd_, n_ff_exp_, 1, st_);
                }
                ExpertScales es = expert_scales(L);
                for (int j = 0; j < m && (es.gate || es.up); ++j) es.e[j] = cached[i0 + j].e;
                experts_act(g_, h_, n_ff_exp_, m, limit, &es);
                kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_, m, st_);
                if (!(m > 1 && kernels::native_mmvq_slots((int) L.d_type, down, m, n_ff_exp_, n_embd_, st_)))
                    for (int j = 0; j < m; ++j)
                        kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_exp_, n_embd_, 1,
                                             st_);
                for (int j = 0; j < m; ++j) {
                    const Cached& c = cached[i0 + j];
                    const int k = (i0 + j) % kSumRows;
                    sum.x[k] = down.y[j];
                    sum.acc[k] = fo_ + (size_t) c.row * e_row;
                    sum.w[k] = c.w;
                    if (k == kSumRows - 1 || i0 + j == n_cached - 1) add_scaled(sum, k + 1, n_embd_, st_);
                }
            }
            if (timed) {
                g_moe_launch_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - l0).count(),
                                          std::memory_order_relaxed);
                g_moe_launches.fetch_add(1, std::memory_order_relaxed);
            }
        };

        // The next layer's router wait is what makes h_cpu_ free to write again.
        float* cpu = h_cpu_ + (size_t) at * e_row;
        if (n_host == 0) {
            launch();
            std::fill(cpu, cpu + (size_t) m * e_row, 0.f);
            continue;
        }
        any_host = true;
        // HYPER_SPLIT_MOE: the lane's experts from the mapped file into its pinned buffer, then to VRAM, then the
        // card's MMVQ kernels into the same fo_ the cached experts' add_scaled() and moe_add()'s axpy() write.
        // Everything is on st_, so it is in order with the cached experts' launches and with moe_add(), which call()
        // runs after moe() returns.  The lane has its own scratch, so it never reads a row the cached lane is
        // writing on its worker thread.
        if (n_split > 0) {
            const size_t step = L.gu_step, down_at = pad((size_t) kSplitRows * step);
            const size_t ff = (size_t) n_ff_exp_, q8_row = kernels::native_q8_1_bytes(n_ff_exp_);
            // The previous group's copies out of h_split_ are done before it is filled again; pool_ is null here, so
            // the bytes come from the mapping, as stage()'s get() takes them.
            ck(cudaEventSynchronize((cudaEvent_t) ev_split_), "split experts");
            for (int j = 0; j < n_split; ++j) {
                const CpuExpert& x = split_ex[j];
                const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n) {
                    if (!read_file(dst, src, n)) std::memcpy(dst, src, n);
                };
                get(h_split_ + (size_t) j * step, x.gate, L.gu_bytes);
                get(h_split_ + (size_t) j * step + L.gu_bytes, x.up, L.u_bytes);
                get(h_split_ + down_at + (size_t) j * L.d_bytes, x.down, L.d_bytes);
            }
            ck(cudaMemcpyAsync(split_stage_, h_split_, (size_t) n_split * step, cudaMemcpyHostToDevice, cs(st_)),
               "split experts");
            ck(cudaMemcpyAsync(split_stage_ + down_at, h_split_ + down_at, (size_t) n_split * L.d_bytes,
                               cudaMemcpyHostToDevice, cs(st_)), "split experts");
            ck(cudaEventRecord((cudaEvent_t) ev_split_, cs(st_)), "split experts");
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_split_, 0), "split experts");
            kernels::MmvqSlots gate_up{}, up{}, down{};
            for (int j = 0; j < n_split; ++j) {
                gate_up.w[j] = split_stage_ + (size_t) j * step;
                gate_up.x[j] = (const uint8_t*) xq_ + (size_t) (at + split_ex[j].row) * xq_row;
                gate_up.y[j] = g_split_ + (size_t) j * 2 * ff;
                up.w[j] = split_stage_ + (size_t) j * step + L.gu_bytes;
                up.x[j] = gate_up.x[j];
                up.y[j] = gate_up.y[j] + ff;
                down.w[j] = split_stage_ + down_at + (size_t) j * L.d_bytes;
                down.x[j] = (const uint8_t*) q8_split_ + (size_t) j * q8_row;
                down.y[j] = d_split_ + (size_t) j * e_row;
            }
            // as the cached lane builds them: one launch for several matrices where the card has the kernel, else one
            // a matrix
            const int gu_rows = L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_;
            const bool one = n_split > 1 && kernels::native_mmvq_slots((int) L.gu_type, gate_up, n_split, n_embd_,
                                                                       gu_rows, st_);
            for (int j = 0; j < n_split && !one; ++j)
                kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], n_embd_, gu_rows, 1,
                                     st_);
            if (L.mixed()) {
                const bool one_u = n_split > 1 && kernels::native_mmvq_slots((int) L.u_type, up, n_split, n_embd_,
                                                                             n_ff_exp_, st_);
                for (int j = 0; j < n_split && !one_u; ++j)
                    kernels::native_mmvq((int) L.u_type, up.w[j], up.x[j], up.y[j], n_embd_, n_ff_exp_, 1, st_);
            }
            ExpertScales es = expert_scales(L);
            for (int j = 0; j < n_split && (es.gate || es.up); ++j)
                es.e[j] = (int32_t) ((split_ex[j].gate - L.exp_gate) / (std::ptrdiff_t) L.gu_stride);
            // The gate|up rows keep their 2 * n_ff_exp_ layout; the activated rows are the n_ff_exp_ block after them.
            float* act = g_split_ + (size_t) kSplitRows * 2 * ff;
            experts_act(g_split_, act, n_ff_exp_, n_split, limit, &es);
            kernels::native_quantize_q8_1(act, q8_split_, n_ff_exp_, n_split, st_);
            if (!(n_split > 1 && kernels::native_mmvq_slots((int) L.d_type, down, n_split, n_ff_exp_, n_embd_, st_)))
                for (int j = 0; j < n_split; ++j)
                    kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_exp_, n_embd_, 1, st_);
            ScaledRows sum{};
            for (int j = 0; j < n_split; ++j) {
                sum.x[j] = down.y[j];
                sum.acc[j] = fo_ + (size_t) (at + split_ex[j].row) * e_row;
                sum.w[j] = split_ex[j].weight;
            }
            add_scaled(sum, n_split, n_embd_, st_);
        }
        t0 = Clock::now();
        // In the pipeline the launches are handed to the card here, on this thread, before the CPU work is posted:
        // everything on st_ is then in order, and the cached experts' kernels run beside the workers' products.
        if (pipe && n_cached > 0) launch();
        const std::function<void()>* meanwhile =
            pipe ? nullptr : (n_cached > 0 || (first && at == 0) ? &launch : nullptr);
        // The experts still being read (missed now, or read ahead and not there yet) are computed last, by
        // cpu_experts(), and the others meanwhile: read before them, a call's reads held its whole CPU part up.
        uint8_t late[kCpuRows * kMaxUsed];
        bool any_late = false;
        for (const PoolRead& r : pool_reads_) pool_queue(L, r.e, r.s, true);
        for (int i = 0; i < n_host && pool_; ++i) {
            const size_t v = pool_slot_of(il, host[i].gate);
            late[i] = v != SIZE_MAX && pool_state_[v].load(std::memory_order_acquire) != 0;
            any_late = any_late || late[i];
        }
        // A read that failed is made once more by one of the waiting threads, then through the mapping.  il is
        // taken by value: the pipeline keeps this lambda past this call, and the parameter would be gone.
        const std::function<void(const uint8_t*)> wait = [&, il](const uint8_t* gate) {
            const size_t v = pool_slot_of(il, gate);
            uint8_t st;
            while ((st = pool_state_[v].load(std::memory_order_acquire)) != 0) {
                if (st == 2 && pool_state_[v].compare_exchange_strong(st, 3)) {
                    const size_t x = (size_t) pool_who_[v], e = x % (size_t) n_expert_;
                    PoolRead r{e, (int32_t) v, false};
                    pool_read(L, r);
                    if (!r.ok) {
                        uint8_t* p = pool_at(v);
                        std::memcpy(p, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                        std::memcpy(p + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                        std::memcpy(p + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
                    }
                    pool_state_[v].store(0, std::memory_order_release);
                    break;
                }
                if (!pool_help()) std::this_thread::yield();
            }
        };
        if (pipe) {
            // The job outlives this call: it owns copies of host[] and late[], and the wait lambda (which reads only
            // engine state and the gate pointer it is handed).  h_x_ and cpu are not touched again before moe_add().
            pipe_out_ = cpu;
            pipe_t0_ = t0;
            pipe_job_ = cpu_experts_post(*workers_, host, n_host, m, (int) L.gu_type, (int) L.u_type, (int) L.d_type,
                                         n_embd_, n_ff_exp_, h_x_ + (size_t) at * e_row, limit, gelu_, cpu,
                                         any_late ? late : nullptr, wait, 0.f, 0.f);
        } else {
            cpu_experts(*workers_, host, n_host, m, (int) L.gu_type, (int) L.u_type, (int) L.d_type, n_embd_,
                        n_ff_exp_, h_x_ + (size_t) at * e_row, limit, gelu_, cpu, meanwhile,
                        any_late ? late : nullptr, &wait, expert_situ_b_, expert_situ_lb_);
            stats_.cpu_ms += ms_since(t0);
        }
        pool_reads_.clear();
    }
    if (timed) {
        stats_.moe_host_ms += ms_since(host0);
        stats_.moe_launch_ms += (double) g_moe_launch_ns.exchange(0, std::memory_order_relaxed) / 1e6;
        stats_.moe_launches += g_moe_launches.exchange(0, std::memory_order_relaxed);
    }
    return any_host;
}

// The CPU's experts of n tokens into the routed experts' sum, joined first when moe() posted them.  The join is the
// deferred one: it sits at the point the buffer is consumed, so the axpy never reads h_cpu_ while the workers write
// it.  The CPU work therefore overlaps whatever the engine does between moe() returning and this call, and the
// token's own layer cannot start before the sum is in fo_ anyway.
void Engine::moe_add(int n) {
    const float* src = h_cpu_;
    if (pipe_job_ != 0) {
        src = pipe_out_;
        cpu_experts_join(*workers_, pipe_job_);
        pipe_job_ = 0;
        pipe_out_ = nullptr;
        stats_.cpu_ms += ms_since(pipe_t0_);
    }
    // The sum goes up as an async copy, not as a kernel reading pinned host memory: a zero-copy read costs a PCIe
    // round trip a load, measured at 1.9 ms for a row on the reference rig, against about 10 us for the copy.
    if (n > 0 && d_cpu_ != nullptr) {
        ck(cudaMemcpyAsync(d_cpu_, src, (size_t) n * (size_t) n_embd_ * sizeof(float), cudaMemcpyHostToDevice,
                           cs(st_)),
           "cpu experts");
        src = d_cpu_;
    }
    axpy(src, 1.f, fo_, n * n_embd_, true, st_);
}

void Engine::moe_pipeline_drain() {
    if (pipe_job_ != 0) {
        cpu_experts_join(*workers_, pipe_job_);
        pipe_job_ = 0;
        pipe_out_ = nullptr;
        stats_.cpu_ms += ms_since(pipe_t0_);
    }
}

// With every routed expert in VRAM, a few tokens' experts are routed on the card and found there by its picks
// (moe_card()), so a layer never waits for the host.  The cache's slots go to the card again when they changed.
bool Engine::card_moe(int n) {
    if (!all_cached() || !d_slots_ || n * n_used_ > card_rows() || opt_.dump) return false;
    // HYPER_CARD_ROUTING: one call in 128 copies its routing back; fold_card_ids() feeds it to the policy once,
    // at the next run() or step(), after the sync that has already ordered the copies.  -1 marks the slots no layer
    // wrote, so a layer that routes on the host this call is not fed a stale expert.
    card_learn_now_ = false;
    if (policy_ && card_route_learn_ && !spec_hold_ && !block_pass_) {
        card_learn_now_ = (++card_seen_ % 128) == 0;
        if (card_learn_now_ && h_card_ids_)
            std::fill(h_card_ids_, h_card_ids_ + (size_t) n_layer_ * kStageRows * n_used_, (int32_t) -1);
    }
    bool same = !h_slots_.empty();
    for (int il = lo_; il < hi_ && same; ++il) {
        const Layer& L = layers_[(size_t) il];
        for (int e = 0; e < n_expert_ && same && L.moe; ++e)
            same = h_slots_[(size_t) il * n_expert_ + e] == L.slot[(size_t) e];
    }
    if (!same) {
        h_slots_.assign((size_t) n_layer_ * n_expert_, nullptr);
        for (int il = lo_; il < hi_; ++il)
            if (layers_[(size_t) il].moe)
                std::copy(layers_[(size_t) il].slot.begin(), layers_[(size_t) il].slot.end(),
                          h_slots_.begin() + (ptrdiff_t) il * n_expert_);
        ck(cudaMemcpy(d_slots_, h_slots_.data(), h_slots_.size() * sizeof(void*), cudaMemcpyHostToDevice),
           "expert slots");
    }
    return true;
}

// moe()'s launches for a few tokens whose experts are all in VRAM, with the card's picks for the host's: routed on
// the card, an expert's slot read from d_slots_ by its pick.  False, with nothing launched: this layer is routed
// on the host, or its formats have no kernel for picks on the card.
bool Engine::moe_card(Layer& L, int il, int n) {
    if (L.card == 0) return false;
    if (!kernels::native_mmvq_ids_supported((int) L.gu_type) || !kernels::native_mmvq_ids_supported((int) L.u_type) ||
        !kernels::native_mmvq_ids_supported((int) L.d_type) || !route_card(il, n, d_ids_, d_wts_)) {
        L.card = 0;
        return false;
    }
    L.card = 1;
    const int rr = n * n_used_;
    const void* const* table = d_slots_ + (size_t) il * n_expert_;
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_), ff = (size_t) n_ff_exp_;
    // a mixed layer's gate and up are each a matrix of n_ff rows of its own type, up's into the second half
    const kernels::MmvqIds gate_up{table, d_ids_, 0, xq_, xq_row, n_used_, g_, 2 * ff};
    kernels::native_mmvq_ids((int) L.gu_type, gate_up, rr, n_embd_, L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_, st_);
    if (L.mixed()) {
        const kernels::MmvqIds up{table, d_ids_, L.gu_bytes, xq_, xq_row, n_used_, g_ + ff, 2 * ff};
        kernels::native_mmvq_ids((int) L.u_type, up, rr, n_embd_, n_ff_exp_, st_);
    }
    const ExpertScales es = expert_scales(L, d_ids_);
    experts_act(g_, h_, n_ff_exp_, rr, clamp_exp_[(size_t) il], &es);
    if (!L.h_s_down.empty()) expert_weights(d_wts_, fp(L.s_down), d_ids_, rr, st_);
    kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_ * rr, 1, st_);   // the rows back to back, as one vector
    const kernels::MmvqIds down{table, d_ids_, L.gu2(), q8_, kernels::native_q8_1_bytes(n_ff_exp_), 1, d_,
                                (size_t) n_embd_};
    kernels::native_mmvq_ids((int) L.d_type, down, rr, n_ff_exp_, n_embd_, st_);
    moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_);
    // The routing back for the policy: never while a graph is being recorded, or the copy would be replayed.
    if (card_learn_now_ && h_card_ids_ && !recording_) {
        const size_t cap = (size_t) kStageRows * (size_t) n_used_;
        ck(cudaMemcpyAsync(h_card_ids_ + (size_t) il * cap, d_ids_, (size_t) rr * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, cs(st_)),
           "card routing");
        card_pending_ = n;
    }
    return true;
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
    plan_ahead(L, il);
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
void Engine::stage_read_start(int il, int n) {
    if (!read_lookahead_ || il < 0 || il >= (int) layers_.size()) return;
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
        ck(cudaEventSynchronize(left), "expert staging");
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
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    if (ahead && !early && !freeze_experts_) route_ms_ = ms_since(t0);
    stats_.route_wait_ms += ms_since(t0);

    const size_t cb_row = (size_t) n_expert_ + 1;
    const int32_t* d_tok = tab_;
    const int32_t* d_place = d_tok + cap;
    const int32_t* d_bounds = d_place + cap;
    const int32_t* d_rel = d_bounds + n_expert_ + 1;
    const float* d_w = (const float*) (d_rel + 2 * n_expert_ + 2);
    const int32_t* d_cb = (const int32_t*) (d_w + cap);
    const int32_t* d_tb = d_cb + kClasses * cb_row;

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
    count_routed_ids(ids_.data(), rr, n_expert_, count_.data(),
                     use_.data() + (size_t) il * n_expert_,
                     pool_ ? prompt_use_.data() + (size_t) il * n_expert_ : nullptr);
    // Phase 2: a read's routed experts per layer, added to recent_ once at the read's end (fold_read()), never here.
    if (read_active_ && read_use_.size() >= (size_t) (il + 1) * n_expert_) {
        uint32_t* r = read_use_.data() + (size_t) il * n_expert_;
        for (int e = 0; e < n_expert_; ++e) r[e] += (uint32_t) count_[(size_t) e];
    }
    // The partner memory sees the same routing, one observe per routed token per layer, on this host thread.
    if (!all_cached()) {
        const int hn = std::min(n_used_, ExpertHint::kMaxN);
        for (int t = 0; t < n; ++t) {
            uint16_t he[ExpertHint::kMaxN];
            for (int k = 0; k < hn; ++k) he[k] = (uint16_t) ids_[(size_t) t * n_used_ + (size_t) k];
            hint_.observe(il, he, hn);
        }
    }
    if (pool_ && il == first_moe_layer()) prompt_rows_ += n;
    // The CPU computes some of the routed experts outside VRAM while the others are copied: the ones the fewest
    // tokens chose, whose copy costs as much as any other's and which cost the CPU about as much as their tokens.
    int n_spare = 0, n_cpu = 0;
    const int size = std::clamp((int) std::bit_width((unsigned) n) - 6, 0, 4);   // which of share_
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
        const double s = opt_.cpu_share > 0 ? std::min(opt_.cpu_share, 1.f) : share_[size];
        n_cpu = (int) std::lround(s * n_spare);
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
    qwen4::build_groups(group_, n_cached, n_expert_, count_.data(), chan_.data(), n_chan, L.ahead.data(), n_ahead,
                        sent_.data(), on_cpu_.data(), L.slot.data());
    const int n_group = (int) group_.size();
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
    const int rg = at;   // the card's rows
    host_.clear();
    const ExpertScales es = expert_scales(L, d_ex_);
    // The card path's rows are already here: expert e's rows start at first_[e] and are its places in increasing
    // order, which moe_rows_table() writes from d_ids_/d_wts_ under experts/qwen4_row_table.hpp's rule.
    // The host loop below is that same rule for the shapes the card cannot serve, and qwen4_row_table_test holds
    // the two to one another.  first_ is not advanced on the card path: the kernel reads it as the expert's start.
    if (tab_card) {
        // first_ is a plain vector, and an async copy from pageable memory stages through the driver and can stop
        // this thread: the pinned copy rides the stream instead.
        std::copy(first_.begin(), first_.end(), h_first_);
        ck(cudaMemcpyAsync(d_first_, h_first_, (size_t) n_expert_ * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
           "expert rows");
        int32_t* const dtok = tab_;
        int32_t* const dplace = dtok + cap;
        float* const dweight = (float*) (dtok + 2 * cap + 3 * (size_t) (n_expert_ + 1));
        moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, d_first_,
                       L.h_s_down.empty() ? nullptr : fp(L.s_down), dtok, dplace, dweight, d_ex_, st_);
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
    for (int r = 0; n_tile == 1 && r < n_round; ++r)
        for (int g = round_[(size_t) r]; g <= round_[(size_t) r + 1]; ++g)
            rel[g - n_cached + r] = bounds[g] - bounds[round_[(size_t) r]];
    // A class's launch runs over every cached expert of a run of slots, and the others must have no rows in it:
    // cb has, for each class, where an expert's rows start when only that class's experts have any.
    for (int c = 0, at = 0; c < kClasses; ++c) {
        int32_t* b = cb + (size_t) c * cb_row;
        for (int j = 0; j < n_chan; ++j) {
            b[j] = at;
            const int rows = count_[(size_t) chan_[(size_t) j]];
            if (rows > 0 && tile_class(rows) == c) at += rows;
        }
        b[n_chan] = at;
    }
    // On the card path only the plan crosses: bounds and rel, then cb and tb.  tok, place, w and the experts were
    // written by the kernel and are not overwritten with a host copy of them.
    if (tab_card) {
        const size_t plan = 2 * (size_t) cap, plan_len = 3 * (size_t) (n_expert_ + 1);
        const size_t tail = plan + plan_len + (size_t) cap;   // past w: cb and tb
        const size_t tail_len = (size_t) kClasses * cb_row + 2 * (size_t) n_tile * tile_row * (n_tile > 1);
        ck(cudaMemcpyAsync(tab_ + plan, h_tab_ + plan, plan_len * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
           "expert rows");
        if (tail_len > 0)
            ck(cudaMemcpyAsync(tab_ + tail, h_tab_ + tail, tail_len * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
               "expert rows");
    } else {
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
    int holds = -1;   // the round in the buffer when this call is done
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
            for (int c = 0; c < kClasses; ++c) {
                if (most[c] <= 0) continue;
                runs_.push_back({c, j, m, most[c]});
            }
            j += m;
        }
        for (const Run& r : runs_) {
            mmq_->mul(slot_of(r.j), gt, gu_rows, n_embd_, L.slot_bytes, r.m, mq_, d_cb + (size_t) r.c * cb_row + r.j,
                      iota_, rg, r.most, gu_, ff2, st_);
            up_mul(slot_of(r.j), L.slot_bytes, r.m, d_cb + (size_t) r.c * cb_row + r.j, r.most);
        }
        if (rc > 0) {
            experts_act(gu_, hx_, n_ff_exp_, rc, limit, &es);
            if (guard) guard_half_sums(hx_, ff, n_ff_exp_, rc, hf_, st_);
            Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, rc, st_);
        }
        for (const Run& r : runs_)
            mmq_->mul(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_, d_cb + (size_t) r.c * cb_row + r.j,
                      d_place, rc, r.most, dx_, n_embd_, st_);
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
            each_class([&](int k, int top) {
                const int32_t* b = (n_tile == 1 ? d_rel + (g0 - n_cached + r)
                                                : d_tb + (size_t) (n_tile + k) * tile_row + (size_t) (g0 - n_cached + r));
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
        // the share that would have had both done at once, if each one's time grows with its share
        if (opt_.cpu_share < 0 && n_cpu < n_spare && !freeze_experts_) {
            const double s = (double) n_cpu / n_spare, c = cpu / s, g = gpu / (1 - s);
            share_[size] = std::clamp(0.5 * share_[size] + 0.5 * g / (c + g), 0.05, 0.95);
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

// The rows a recorded attention launch is sized for, for n tokens from pos(): the power of two from 1024 that
// holds their rows and the ones before them, or the context if that is less.  room_key() numbers the sizes.
int Engine::room(int n) const { return (int) std::min<int64_t>(int64_t(1024) << room_key(n), opt_.max_context); }

int Engine::room_key(int n) const {
    int key = 0;
    for (int64_t r = 1024; r < pos_ + n; r *= 2) ++key;
    return key;
}

// Records what `work` hands to the stream, as a graph that is launched with one call from then on.
template <class F>
void* Engine::record(F&& work) {
    cudaGraph_t g = nullptr;
    ck(cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    recording_ = recorded_ = true;
    try {
        work();
    } catch (...) {
        recording_ = false;
        if (cudaStreamEndCapture(cs(st_), &g) == cudaSuccess && g) cudaGraphDestroy(g);
        cudaGetLastError();   // a capture the failure broke does not end cleanly: the work's exception says why
        throw;
    }
    recording_ = false;
    ck(cudaStreamEndCapture(cs(st_), &g), "cudaStreamEndCapture");
    cudaGraphExec_t exec = nullptr;
    const cudaError_t made = cudaGraphInstantiateWithFlags(&exec, g, 0);
    cudaGraphDestroy(g);
    ck(made, "cudaGraphInstantiate");
    graphs_.push_back(exec);
    return exec;
}

// n tokens from pos() through every layer.  The sequence is not longer for it: the caller says by how much.
void Engine::run(const int32_t* tokens, int n) {
    if (n < 1 || n > rows_) throw std::logic_error("eval takes 1 to max_rows() tokens");
    if (pos_ + n > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
    cover(pos_ + n);

    // h_r_ and h_cpu_ may still be the source of the previous call's copies
    ck(cudaStreamSynchronize(cs(st_)), "eval");
    fold_card_ids();   // the card's routing a call before, its copies ordered by the sync just made
    // HYPER_EXPERT_CACHE=v2: the token-window predictor proposes, for the call's first token, the experts the same
    // window routed last time.  It reads a host table only; no extra forward pass and no device copy.  It runs
    // before follow(), so a proposal can turn an expert into a stage candidate for this call.
    if (policy_ && cache_gen_ >= 2 && !block_pass_ && !spec_hold_) {
        policy_->context_begin(tokens, n);
        if (pred_context_) policy_->context_predict();
    }
    // Greedy answers have to be a function of the request alone: which experts take the GPU path and which the
    // CPU one decides a layer's sums to the last bit (the two paths add in different orders), so the cache's
    // state at the first layer may not depend on whether an upload happened to have finished.  Every expert on
    // its way arrives here, and the followers' arrivals are claimed, before the first token reads the cache.
    // The cost is the upload a window still waits for, a millisecond or so of a token: under 5% of one.
    // HYPER_FREEZE_EXPERTS holds the split still for the whole request instead: the request's first token
    // claims the arrivals and asks for the trades, and the tokens after it see the cache as it was then.
    // follow() above takes the arrivals it finds, so the freeze only has to keep the later ones from asking.
    if (n_swap_ > 0) {
        // R04: under HYPER_EXPERT_PREFETCH=1 a copy is waited on at the expert's point of use (moe()), never here,
        // so a copy still in flight does not hold the whole pass up.  The ordinary path keeps the deterministic
        // claim of every arrival before the first token reads the cache.
        if (!prefetch_on_) settle_swaps();
        follow(n < kStageRows ? n : 0);
    }
    // One pass per call: the experts this call routes are never a swap victim while it is in flight (Least-Stale).
    // follow() above used the pass before this one; begin_pass() starts the pass whose routing follows.
    if (policy_) policy_->begin_pass();
    tok_ = tokens;
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    const float scale = embed_scale();
    if (pass_) {   // a later card: the card before it left the rows
        std::memcpy(h_r_, pass_ + (size_t) (pos_ - pass_at_) * r_row, (size_t) n * r_row * sizeof(float));
    } else {
        for (int t = 0; t < n; ++t) {
            float* r = h_r_ + (size_t) t * r_row;
            if (!input(tokens[t], pos_ + t, r) && scale != 1.f)
                for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
    }
    if (n < kStageRows) copy2(h_r_, r_, n * (int) r_row, nullptr, nullptr, 0, st_);
    else ck(cudaMemcpyAsync(r_, h_r_, (size_t) n * r_row * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");

    // A token alone, or a window of guessed ones, hands the card the same launches every time, some thirty a
    // layer up to the router, and they cost this thread more than the card.  They are recorded once, a graph a
    // layer and a number of tokens, and replayed with one call.  Only for the layers that can be (Layer::fixed).
    // What a launch needs of the position it reads at at_; an attention over the rows so far is recorded again
    // when the rows outgrow what it was sized for (head_key()).  A prompt's few tokens are not a window: they
    // leave no snapshots of the recurrent state, so their launches are others.
    // A decode profile records events on this stream, and an event inside a capture is illegal, so while its
    // window is armed the groups run straight instead of being recorded.  Off, this is one bool read a call and
    // the capture decision is the one it always was.
    const bool prof_decode = qwen4::Profile::get().decode_armed();
    bool replay = opt_.graphs && !prof_decode && n <= opt_.window && (windowed_ || block_pass_ || n == 1) && !opt_.dump;
    for (int t = 0; t < n && replay; ++t) replay = !image_at(pos_ + t);
    const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) {
        if (made.size() <= key) made.resize(key + 1, nullptr);
        if (!made[key]) made[key] = record(work);
        ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer graph");
    };
    if (replay) {   // a pair a token: a window's tokens may go one by one, each from its own
        for (int t = 0; t < n; ++t) {
            h_at_[2 * t] = pos_ + t;
            h_at_[2 * t + 1] = turn(pos_ + t);
        }
        copy2(h_at_, at_, n * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);
    }
    // A layer's launches around its routed experts.  up(): to its router's copy, with the shared expert behind it.
    // tail(): what the layer does with the experts' sum.  `rec` numbers the recording of m tokens' launches: a
    // call's tokens together are [0, window) by their number, and a half of a window comes after those, by the
    // window's tokens and which half it is.  Which tokens leave their state is the window's, so its halves' too.
    const size_t wn = (size_t) opt_.window, recs = hyper::core::window_replay_slots(opt_.window, opt_.batch);   // step()'s rows after
    const auto up = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        const size_t head = (size_t) head_key(il, m) * recs + rec;
        if (replay && L.fixed) replayed(L.heads, head, [&] { layer_head(L, il, m); });
        else layer_head(L, il, m);
        if (!L.moe || batched(L, m)) return;
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        if (replay) replayed(L.shared, rec, [&] { moe_shared(L, il, m); });
        else moe_shared(L, il, m);
    };
    const auto tail = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        dbg("ffn", il, fo_, n_embd_);
        const size_t key = rec + (size_t) tail_key(il, m) * recs;
        if (replay && L.fixed) replayed(L.tail, key, [&] { layer_tail(L, il, m); });
        else layer_tail(L, il, m);
    };

    // A window's tokens, with experts on the CPU, go through the layers together or in two halves, one behind
    // the other (halves_, which window() sets).  Together, the card's part of a layer and the CPU's take turns:
    // the card waits out the CPU's experts and the CPU the card's layer.  In halves each has work while the
    // other is busy: this thread does nothing but route a half and compute its experts, half after half, and
    // while it does, one of the experts' threads hands the card the other half: its experts' sum, the rest of
    // its layer and the next layer up to the router.  That half's scores are there when its turn comes again.
    //
    // The card's part of a layer takes about as long for two tokens as for one: it reads the layer's dense
    // weights once for all of them, and its launches are the same.  So a window is two halves and not a part a
    // token, which had the card read every layer once for each token.  Halves have the card read it twice where
    // the tokens together have it read once, and that is what the choice between the two turns on.
    //
    // A half's launches are the ones its tokens have in a call of their own, at their rows of the buffers
    // (shift_rows()), so each token comes out as it would alone.
    // A call that runs a layer more than once takes no half or whole-call path: those run each layer once.
    const bool looped = visits() != hi_ - lo_;
    if (n > 1 && windowed_ && !all_cached() && halves_ && !looped) {
        const int first[3] = {0, (n + 1) / 2, n};   // half k is the tokens [first[k], first[k + 1])
        const unsigned bits = snap_bits_;           // the window's tokens that leave the recurrent state
        int at = 0;
        // The buffers at half k's rows, and its share of the window's states.  Returns the half's tokens.
        const auto half = [&](int k) {
            shift_rows(first[k] - at);
            at = first[k];
            const int m = first[k + 1] - at;
            snap_bits_ = bits >> at & ((1u << m) - 1u);
            snap_at_ = snap_ + size_t(std::popcount(bits & ((1u << at) - 1u))) * rec_n_;
            ev_ = ev_row_[k];
            return m;
        };
        // Half k on from layer il, whose experts it has (-1: from its start), to the next router's copy.
        const auto go_on = [&](int k, int il, bool add) {
            const int m = half(k);
            const size_t rec = wn + 2 * (size_t) (n - 1) + (size_t) k;
            if (il >= 0) {
                if (add) moe_add(m);
                tail(il, m, rec);
            }
            for (int j = il < 0 ? lo_ : il + 1; j < hi_; ++j) {
                up(j, m, rec);
                if (layers_[(size_t) j].moe) break;
            }
        };
        const auto back = [&] {
            shift_rows(-at);
            at = 0;
            ev_ = ev_row_[0];
            snap_bits_ = bits;
            snap_at_ = snap_;
        };
        struct {
            int k = -1, il = -1;
            bool add = false;
        } late;   // the half whose experts are computed and that has not gone on
        std::exception_ptr failed;
        try {
            for (int k = 0; k < 2; ++k) go_on(k, -1, false);
            for (int il = lo_; il < hi_; ++il) {
                Layer& L = layers_[(size_t) il];
                if (!L.moe) continue;
                for (int k = 0; k < 2; ++k) {
                    // by another thread while this one computes: it must leave the rows as it found them
                    const std::function<void()> other = [&] {
                        try {
                            if (split_) cudaSetDevice(device_);
                            go_on(late.k, late.il, late.add);
                            half(k);
                        } catch (...) {
                            failed = std::current_exception();
                        }
                    };
                    const int m = half(k);
                    const bool add = moe(L, il, m, late.k >= 0 ? &other : nullptr);
                    if (failed) std::rethrow_exception(failed);
                    late = {k, il, add};
                }
            }
            if (late.k >= 0) go_on(late.k, late.il, late.add);
        } catch (...) {
            back();
            throw;
        }
        back();
        return;
    }
    // The routed experts on the card alone, when every one of them is in VRAM: recorded too, once a layer has
    // shown it routes there (Layer::card).
    const bool card = n < kStageRows && card_moe(n);
    const auto on_card = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        if (!card) return false;
        if (replay && L.card == 1) {
            replayed(L.card_moe, rec, [&] { moe_card(L, il, m); });
            // A replayed graph cannot be given a copy of its own routing: issue it after the launch, on the same
            // stream, where the graph's route_card() has already written d_ids_.
            if (card_learn_now_ && h_card_ids_) {
                const size_t cap = (size_t) kStageRows * (size_t) n_used_;
                ck(cudaMemcpyAsync(h_card_ids_ + (size_t) il * cap, d_ids_, (size_t) (m * n_used_) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "card routing");
                card_pending_ = m;
            }
        } else if (!moe_card(L, il, m)) {
            return false;
        }
        stats_.gpu_experts += m * n_used_;
        return true;
    };
    // Once every layer has shown that, a call's layers are one recording: on an RTX 5090 the card waited 2 to 4
    // microseconds from one layer's recording to the next, four of them a layer.  A call that copies its routing
    // back takes the per-layer path, so each layer's copy follows its own launch.
    bool whole = card && replay && !looped && !card_learn_now_;
    for (int il = lo_; il < hi_ && whole; ++il) {
        const Layer& L = layers_[(size_t) il];
        whole = L.fixed && (!L.moe || L.card == 1);
    }
    // A block of guesses is recorded whole or not at all: a layer's own recordings are a window's, of other kernels.
    if (block_pass_ && !whole) replay = false;
    if (whole) {
        std::vector<int> key{block_pass_ ? -n : n};
        for (int il = lo_; il < hi_; ++il) key.push_back(head_key(il, n));
        void*& pass = passes_[key];
        if (!pass)
            pass = record([&] {
                for (int il = lo_; il < hi_; ++il) {
                    Layer& L = layers_[(size_t) il];
                    layer_head(L, il, n);
                    if (!L.moe) continue;
                    moe_shared(L, il, n);
                    moe_card(L, il, n);
                    layer_tail(L, il, n);
                }
            });
        ck(cudaGraphLaunch((cudaGraphExec_t) pass, cs(st_)), "layer graph");
        for (int il = lo_; il < hi_; ++il) stats_.gpu_experts += layers_[(size_t) il].moe ? n * n_used_ : 0;
        return;
    }
    for (int il = lo_, v = 0; v < visits(); ++v, il = next_layer(il)) {
        visit_ = v;
        Layer& L = layers_[(size_t) il];
        up(il, n, (size_t) n - 1);
        if (!L.moe) continue;
        if (batched(L, n)) moe_rows(L, il, n);
        else if (!on_card(il, n, (size_t) n - 1) && moe(L, il, n)) moe_add(n);
        tail(il, n, (size_t) n - 1);
    }
}

// A row a sequence.  A layer's head is the sequence's own: its row of the buffers (shift_rows()) with the sequence
// bound, recorded and replayed by sequence and row (the sequence's Layer::heads).  The router's copy, the experts
// and the layer's tail take the rows together, as a call of n tokens does: an expert two sequences route to is
// read once for both.  The draft block is not run: a sequence that guesses again later finds its block's rows of
// these tokens missing, which makes its guesses worse and its tokens no different.  On several cards each takes the
// rows from the one before it, a row a sequence in the same order (pass_ from its start), and the last one gives the
// logits.
void Engine::step(const int* seqs, const int32_t* tokens, int n) { step(seqs, tokens, n, nullptr); }

bool Engine::steps_guesses() const {
    return opt_.batch_mtp && draft_ && step_h_ && !block_guess_ && !next_ && !pass_ && batch_heads() &&
           (rec_n_ == 0 || (rows_snaps() && step_snap_));
}

void Engine::step(const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    if (n < 1 || n > std::min(rows_, sequences())) throw std::logic_error("step takes 1 to sequences() tokens");
    if (guesses && !steps_guesses()) throw std::logic_error("step: guesses need --batch-mtp, a draft block and one card");
    if (!step_seqs_.empty()) throw std::logic_error("step: the rows of the step before are not kept yet (keep_step())");
    OnCard here(device_, split_);
    end_read();
    const int home = bound_;
    const auto use = [&](int s) { hold(s); };
    // the rows: each sequence's token, then its guess when it has one
    std::vector<int> rseq;
    std::vector<int32_t> rtok;
    std::vector<int64_t> at;
    std::vector<float*> rsnap;
    for (int i = 0; i < n; ++i) {
        if (seqs[i] < 0 || seqs[i] >= sequences() || std::count(seqs, seqs + i, seqs[i]))
            throw std::logic_error("step: no such sequence, or one twice");
        use(seqs[i]);
        const int m = guesses && guesses[i] >= 0 ? 2 : 1;
        if (pos_ + m > opt_.max_context)
            throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
        cover(pos_ + m);
        for (int j = 0; j < m; ++j) {
            rseq.push_back(seqs[i]);
            rtok.push_back(j ? guesses[i] : tokens[i]);
            at.push_back(pos_ + j);
            rsnap.push_back(m == 2 && j == 0 && step_snap_ ? step_snap_ + (size_t) seqs[i] * rec_n_ : nullptr);
        }
    }
    const int R = (int) rseq.size();
    if (R > rows_) throw std::logic_error("step: more rows than a call takes");

    ck(cudaStreamSynchronize(cs(st_)), "step");
    fold_card_ids();   // the card's routing a call before, its copies ordered by the sync just made
    // step()'s guesses are not written tokens: the policy captures the routing and keeps its clock still, and
    // keep_step() feeds the rows each sequence keeps, once.
    struct SpecEnd {
        bool& hold;
        bool& capture;
        bool on;
        ~SpecEnd() {
            if (on) {
                hold = false;
                capture = false;
            }
        }
    } spec_end{spec_hold_, spec_capture_, guesses != nullptr};
    if (guesses) {
        spec_hold_ = true;
        spec_capture_ = policy_ != nullptr && n_swap_ > 0;
        spec_rows_ = R;
        spec_valid_ = false;
        if (spec_capture_) {
            const size_t need = layers_.size() * (size_t) R * (size_t) n_used_;
            if (spec_ids_.size() < need) spec_ids_.assign(need, -1);
            else std::fill(spec_ids_.begin(), spec_ids_.begin() + (ptrdiff_t) need, -1);
        }
    }
    if (n_swap_ > 0) follow(R);
    // One pass per step: the experts these rows route are never a swap victim while the step is in flight
    // (Least-Stale), as run() does once a call.  follow() above used the pass before this one.  step() runs its
    // own layer loop and never calls run(), and a later card's engine has its own policy, so this is once per
    // token of a sequence.
    if (policy_) policy_->begin_pass();
    tok_ = rtok.data();
    windowed_ = false;
    snap_bits_ = 0;
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    const float scale = embed_scale();
    if (pass_) std::memcpy(h_r_, pass_, (size_t) R * r_row * sizeof(float));   // a later card
    for (int i = 0; i < R; ++i) {
        use(rseq[(size_t) i]);
        float* r = h_r_ + (size_t) i * r_row;
        if (!pass_) {
            if (!input(rtok[(size_t) i], at[(size_t) i], r) && scale != 1.f)
                for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
        h_at_[2 * i] = at[(size_t) i];
        h_at_[2 * i + 1] = turn(at[(size_t) i]);
    }
    copy2(h_r_, r_, R * (int) r_row, nullptr, nullptr, 0, st_);
    copy2(h_at_, at_, R * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);

    const size_t wn = (size_t) opt_.window, recs = hyper::core::window_replay_slots(opt_.window, opt_.batch), rec = (size_t) R - 1;
    // A decode profile's events cannot be recorded inside a capture: step()'s groups run straight while the
    // profile's window is armed.  Off, this is the same bool the engine always read.
    const bool replay = opt_.graphs && !qwen4::Profile::get().decode_armed() && !opt_.dump;
    const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) {
        if (made.size() <= key) made.resize(key + 1, nullptr);
        if (!made[key]) made[key] = record(work);
        ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer graph");
    };
    const bool card = R < kStageRows && card_moe(R);
    // an architecture that takes the rows in one head: their sequences and positions while it does
    std::vector<Row> rows;
    if (batch_heads())
        for (int i = 0; i < R; ++i) rows.push_back({rseq[(size_t) i], at[(size_t) i], rsnap[(size_t) i]});
    struct Clear {
        const Row*& p;
        ~Clear() { p = nullptr; }
    } clear{rows_of_};
    std::vector<int> key;
    for (int il = lo_; il < hi_; ++il) {
        Layer& L = layers_[(size_t) il];
        if (batch_heads()) {
            const int64_t keep = pos_;
            key.assign(1, R);
            for (int i = 0; i < R; ++i) {
                pos_ = at[(size_t) i];
                key.push_back(rseq[(size_t) i]);
                key.push_back(head_key(il, 1));
                if (guesses) key.push_back(rsnap[(size_t) i] ? 1 : 0);   // a recording that leaves the state
            }
            pos_ = keep;
            rows_of_ = rows.data();
            n_rows_of_ = R;
            if (replay && L.fixed) {
                void*& made = L.rows_heads[key];
                if (!made) made = record([&] { layer_head(L, il, R); });
                ck(cudaGraphLaunch((cudaGraphExec_t) made, cs(st_)), "layer graph");
            } else {
                layer_head(L, il, R);
            }
            rows_of_ = nullptr;
        } else {
            for (int i = 0; i < R; ++i) {
                use(rseq[(size_t) i]);
                shift_rows(i);
                pos_ = at[(size_t) i];
                const size_t head = (size_t) head_key(il, 1) * recs + 3 * wn + (size_t) i;
                if (replay && L.fixed) replayed(L.heads, head, [&] { layer_head(L, il, 1); });
                else layer_head(L, il, 1);
                shift_rows(-i);
                pos_ = at[(size_t) i];
            }
        }
        if (!L.moe) continue;
        if (batched(L, R)) {
            moe_rows(L, il, R);
        } else {
            ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
            if (replay) replayed(L.shared, rec, [&] { moe_shared(L, il, R); });
            else moe_shared(L, il, R);
            if (card && L.card == 1 && replay) {
                replayed(L.card_moe, rec, [&] { moe_card(L, il, R); });
                if (card_learn_now_ && h_card_ids_) {
                    const size_t cap = (size_t) kStageRows * (size_t) n_used_;
                    ck(cudaMemcpyAsync(h_card_ids_ + (size_t) il * cap, d_ids_, (size_t) (R * n_used_) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, cs(st_)),
                       "card routing");
                    card_pending_ = R;
                }
                stats_.gpu_experts += R * n_used_;
            } else if (card && moe_card(L, il, R)) {
                stats_.gpu_experts += R * n_used_;
            } else if (moe(L, il, R)) {
                moe_add(R);
            }
        }
        if (replay && L.fixed) replayed(L.tail, rec, [&] { layer_tail(L, il, R); });
        else layer_tail(L, il, R);
    }

    if (next_) {
        float* h = pass_rows(R);
        ck(cudaMemcpyAsync(h, r_, (size_t) R * r_row * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "the next card");
        ck(cudaStreamSynchronize(cs(st_)), "the next card");
        next_->pass_ = h;
        next_->step(seqs, tokens, n);
    } else {
        output_rows(0, R, xn_);
        lin(output_, xn_, wlogits_, R);
        finish_logits(wlogits_, R);
        ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) R * n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost,
                           cs(st_)),
           "logits");
        // with guesses: each row's output for its sequence's draft block, in its rows after the first, as window()
        // leaves them (draft_rows())
        if (guesses)
            for (int i = 0, j = 0; i < R; ++i, ++j) {
                if (i > 0 && rseq[(size_t) i] != rseq[(size_t) i - 1]) j = 0;
                ck(cudaMemcpyAsync(seq_state(rseq[(size_t) i], hn_) + (size_t) (1 + j) * e_row, xn_ + (size_t) i * e_row,
                                   e_row * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
                   "step");
            }
        ck(cudaStreamSynchronize(cs(st_)), "step");
    }
    if (guesses) {   // keep_step() settles the positions
        step_seqs_.assign(seqs, seqs + n);
        step_rows_.assign((size_t) n, 1);
        step_tok_.assign((size_t) 2 * n, 0);
        for (int i = 0; i < n; ++i) {
            step_rows_[(size_t) i] = guesses[i] >= 0 ? 2 : 1;
            step_tok_[(size_t) 2 * i] = tokens[i];
            step_tok_[(size_t) 2 * i + 1] = guesses[i];
        }
        use(home);
        return;
    }
    for (int i = 0; i < n; ++i) {
        use(seqs[i]);
        pos_ = at[(size_t) i] + 1;
        ahead_pos_ = -1;
    }
    use(home);
    stats_.tokens += n;
}

void Engine::keep_step(const int* kept) {
    if (step_seqs_.empty()) throw std::logic_error("keep_step: no step with guesses to keep");
    OnCard here(device_, split_);
    const int home = bound_;
    const size_t e = (size_t) n_embd_;
    // The draft block's rows of the kept tokens, every sequence's in one pass: token j at the sequence's position
    // + j, with the model's output for the token before it (hn_'s row j).  draft() wrote the first token's already
    // where it guessed from it.
    std::vector<Row> rows;
    std::vector<int32_t> toks;
    for (size_t i = 0; i < step_seqs_.size(); ++i) {
        const int k = kept[i], m = step_rows_[i];
        if (k < 1 || k > m) throw std::logic_error("keep_step keeps 1 to the sequence's rows");
        if (!draft_) continue;
        hold(step_seqs_[i]);
        const int32_t* t = step_tok_.data() + 2 * i;
        for (int j = ahead_pos_ == pos_ && t[0] == ahead_tok_ ? 1 : 0; j < k; ++j) {
            ck(cudaMemcpyAsync(step_h_ + rows.size() * e, hn_ + (size_t) j * e, e * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "keep_step");
            rows.push_back({step_seqs_[i], pos_ + j});
            toks.push_back(t[j]);
        }
    }
    if (!rows.empty()) draft_rows_of(rows.data(), toks.data(), (int) rows.size(), nullptr);
    for (size_t i = 0; i < step_seqs_.size(); ++i) {
        const int k = kept[i], m = step_rows_[i];
        hold(step_seqs_[i]);
        // a guess that was wrong: the state after the sequence's first row, which that row left
        if (k < m && rec_n_ > 0)
            ck(cudaMemcpyAsync(state_, step_snap_ + (size_t) step_seqs_[i] * rec_n_, rec_n_ * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "keep_step");
        // the output the next token pairs with
        if (draft_) copy2(hn_ + (size_t) k * e, hn_, n_embd_, nullptr, nullptr, 0, st_);
        pos_ += k;
        ahead_pos_ = -1;
        stats_.tokens += k;
    }
    // The rows each sequence kept, exactly once, then the accepted count.  A row is `base` + its place in the
    // sequence's rows, base the prefix sum of step_rows_: the rejected guesses are left out.  The clock moves by the
    // kept count even when no capture was made (a batched or card-routed step), or the step would hold it still.
    const bool speculative = spec_rows_ > 0;
    int64_t accepted = 0;
    for (size_t i = 0; i < step_seqs_.size(); ++i) accepted += kept[i];
    if (policy_ && spec_rows_ > 0) {
        if (spec_valid_) {
            size_t base = 0;
            for (size_t i = 0; i < step_seqs_.size(); ++i) {
                const int k = kept[i], m = step_rows_[i];
                for (size_t il = 0; il < layers_.size(); ++il) {
                    if (!layers_[il].moe) continue;
                    for (int r = 0; r < k; ++r)
                        for (int p = 0; p < n_used_; ++p) {
                            const size_t si = ((il * (size_t) spec_rows_ + base + (size_t) r) * (size_t) n_used_) +
                                              (size_t) p;
                            if (si >= spec_ids_.size()) continue;
                            const int32_t e = spec_ids_[si];
                            if (e < 0 || e >= n_expert_) continue;
                            const size_t x = il * (size_t) n_expert_ + (size_t) e;
                            policy_->observe(x);
                            policy_->mark_pass(x);
                        }
                }
                base += (size_t) m;
            }
        }
    }
    spec_valid_ = false;
    spec_rows_ = 0;
    step_seqs_.clear();
    // step()'s follow() skipped the clock: a guess is not a written token.  It slides here, once, by the rows this
    // step kept, so a rejected guess neither ages the cache nor asks for a swap.  The stream is quiet first, because
    // follow() gives slots to the follower thread and keep_step() just issued copies onto the same stream.
    if (speculative) {
        ck(cudaStreamSynchronize(cs(st_)), "keep_step");
        follow((int) accepted);
    }
    hold(home);
}

// The draft block over rows of different sequences, as draft_step() and draft_rows() run it for one: row i takes
// tokens[i] at rows[i].pos, with step_h_'s row i (the model's output for the token before it), and keeps its rows
// in its own sequence's caches (the architecture's step() rows, rows_of_).  With `out` the rows go through the
// rest of the block too and out[i] gets row i's guess.  The card is left working.
void Engine::draft_rows_of(const Row* rows, const int32_t* tokens, int n, Likeliest* out) {
    Layer& L = layers_[(size_t) n_layer_];
    const size_t e = (size_t) n_embd_;
    for (int i = 0; i < n; ++i) {
        h_at_[2 * i] = rows[i].pos;
        h_at_[2 * i + 1] = turn(rows[i].pos);
    }
    copy2(h_at_, at_, n * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);
    // draft_input()'s, with each row's own sequence for its embedding (a picture's rows are a sequence's)
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
    }
    for (int i = 0; i < n; ++i) {
        hold(rows[i].seq);
        input(tokens[i], rows[i].pos, h_r_ + (size_t) i * e);
    }
    copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    rms_norm(cur_, fp(d_enorm_), r_, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    rms_norm(step_h_, fp(d_hnorm_), r_ + e, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    float* x = r_ + 2 * (size_t) n * e;
    lin(d_proj_, r_, x, n);
    rms_norm(x, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    struct Clear {
        const Row*& p;
        ~Clear() { p = nullptr; }
    } clear{rows_of_};
    rows_of_ = rows;
    n_rows_of_ = n;
    block_attend(rows[0].pos, n);
    rows_of_ = nullptr;
    if (!out) return;
    axpy(ao_, 1.f, x, n * n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    moe_router(L, n);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, n);
    tok_ = nullptr;   // a guess's row has no token of the sequence
    if (moe(L, n_layer_, n)) moe_add(n);
    axpy(fo_, 1.f, x, n * n_embd_, true, st_);
    rms_norm(x, fp(d_head_), step_h_, n_embd_, n, rms_eps_, st_);
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    lin(head, step_h_, wlogits_, n);
    finish_logits(wlogits_, n);
    for (int r = 0; r < n; ++r) likeliest(wlogits_ + (size_t) r * head.n_out, head.n_out, out + r, st_);
}

void Engine::draft_many(const int* seqs, const int32_t* tokens, int n, int32_t* guesses) {
    if (!steps_guesses() || !step_h_ || n < 1 || n > opt_.batch + 1)
        throw std::logic_error("draft_many: guesses need --batch-mtp and a draft block");
    if (!step_seqs_.empty()) throw std::logic_error("draft_many: the rows of the step before are not kept yet");
    OnCard here(device_, split_);
    end_read();
    const int home = bound_;
    const size_t e = (size_t) n_embd_;
    // a sequence with no room for its token and a guess after it gets no guess
    std::vector<Row> rows;
    std::vector<int32_t> toks;
    std::vector<int> of;
    for (int i = 0; i < n; ++i) {
        guesses[i] = -1;
        hold(seqs[i]);
        if (pos_ + 2 > opt_.max_context) continue;
        cover(pos_ + 1);
        ck(cudaMemcpyAsync(step_h_ + rows.size() * e, hn_, e * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
           "draft");
        rows.push_back({seqs[i], pos_});
        toks.push_back(tokens[i]);
        of.push_back(i);
    }
    if (!rows.empty()) {
        draft_rows_of(rows.data(), toks.data(), (int) rows.size(), h_guesses_);
        ck(cudaStreamSynchronize(cs(st_)), "draft");
        for (size_t r = 0; r < rows.size(); ++r) {
            hold(rows[r].seq);
            ahead_pos_ = rows[r].pos;
            ahead_tok_ = toks[r];
            guesses[of[r]] = h_guesses_[r].token;
        }
    }
    hold(home);
}

void Engine::shift_rows(ptrdiff_t by) {
    const ptrdiff_t e = n_embd_;
    r_ += by * streams() * e;
    xn_ += by * e;
    fo_ += by * e;
    rl_ += by * n_expert_;
    xq_ = (uint8_t*) xq_ + by * (ptrdiff_t) kernels::native_q8_1_bytes(n_embd_);
    h_rl_ += by * n_expert_;
    h_x_ += by * e;
    h_cpu_ += by * e;
    at_ += by * 2;
    pos_ += by;
    if (tok_) tok_ += by;
}

// Pinned memory for n rows of the residual on their way to the next card.
float* Engine::pass_rows(int n) {
    if (h_pass_rows_ < n) {
        hfree(h_pass_);
        h_pass_ = nullptr;
        h_pass_rows_ = std::max(n, rows_);
        h_pass_ = (float*) hmalloc((size_t) h_pass_rows_ * streams() * n_embd_ * sizeof(float), "pinned memory");
    }
    return h_pass_;
}

// The n rows of the residual a call from `pos` leaves in r_, to the next card, which reads them for its layers.
void Engine::hand_on(int64_t pos, int n, float* h) {
    ck(cudaMemcpyAsync(h, r_, (size_t) n * streams() * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "the next card");
    ck(cudaStreamSynchronize(cs(st_)), "the next card");
    next_->pass_ = h;
    next_->pass_at_ = pos;
}

void Engine::eval(const int32_t* tokens, int n, bool want_logits) {
    OnCard here(device_, split_);
    run(tokens, n);
    if (next_) {
        hand_on(pos_, n, pass_rows(n));
        next_->eval(tokens, n, want_logits);
        pos_ += n;
        stats_.tokens += n;
        return;
    }
    // The model's output: the last token's for the logits, and every token's for the draft block.
    if (want_logits || draft_) {
        // The tail group is recorded as a graph; an armed decode profile keeps every capture off this stream so
        // the window's events are legal.  Off, the decision is unchanged.
        const bool replay = opt_.graphs && !qwen4::Profile::get().decode_armed() && n == 1 && want_logits && !opt_.dump;
        const int m = draft_ ? n : 1;
        float* h = draft_ ? hn_ + n_embd_ : xn_;
        const auto tail = [&] {
            output_rows(n - m, m, h);
            dbg("out_norm", n_layer_, h, n_embd_);
            if (!want_logits) return;
            lin(output_, h + (size_t) (m - 1) * n_embd_, logits_, 1);
            finish_logits(logits_, 1);
            ck(cudaMemcpyAsync(h_logits_, logits_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost,
                               cs(st_)),
               "logits");
        };
        if (replay) {
            if (!tail_) tail_ = record(tail);
            ck(cudaGraphLaunch((cudaGraphExec_t) tail_, cs(st_)), "logits graph");
        } else {
            tail();
        }
        if (want_logits) ck(cudaStreamSynchronize(cs(st_)), "eval");
    }
    // behind the logits: the caller has them while the card does this
    if (draft_) draft_rows(tokens, ahead_pos_ == pos_ && tokens[0] == ahead_tok_ ? 1 : 0, n);
    pos_ += n;
    stats_.tokens += n;
    if (policy_ && cache_gen_ >= 2 && pred_context_) policy_->context_accept(tokens, n);
    win_check("eval");
}

// A layer for n tokens, as run() hands it to the card when nothing is replayed or printed.
void Engine::layer(int il, int n) {
    Layer& L = layers_[(size_t) il];
    // The layer's experts travel while its attention runs: the buffer is free until this layer's MoE needs it.
    prefetch_moe_layer(il, n);
    layer_head(L, il, n);
    if (!L.moe) return;
    if (batched(L, n)) {
        moe_rows(L, il, n);
    } else {
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        moe_shared(L, il, n);
        if (moe(L, il, n)) moe_add(n);
    }
    layer_tail(L, il, n);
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
    cover(pos_ + n);
    begin_prefill_phase(n);   // --phase-swap: the cache gives the card back for a long prompt
    read_axes(pos_, n);   // a picture's rows: their rotary positions, once for the whole read
    read_ids(tokens, n);  // a streamed table's pages: queued once, for the span the batches will walk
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
        const auto take = [&](size_t freeb) {
            while ((int) stage_more_.size() < want &&
                   freeb > keep + slice * ((size_t) stage_more_.size() + 1)) {
                void* p = nullptr;
                if (cudaMalloc(&p, slice) != cudaSuccess) {
                    cudaGetLastError();
                    return;
                }
                stage_more_.push_back((uint8_t*) p);
            }
        };
        take(free_b);
        // The lookahead is bounded by the free VRAM the card already has: the extra slice is never borrowed from
        // the expert cache, so making room for it can evict no more of the cache than the single widened buffer
        // already did.  A card with no free slice keeps one slice and the read's sequential staging.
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
    const auto stage_restore = [&] {
        static const bool info = [] {
            const char* v = std::getenv("HYPER_STAGE_INFO");
            return v && v[0] == '1';
        }();
        // the read's copy, then its slice events, before the slices themselves go
        stage_read_join();
        if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
        stage_events_free();
        read_lookahead_ = false;
        stage_set_ = -1;
        stage_at_ = nullptr;
        if (!stage_more_.empty()) {
            ck(cudaStreamSynchronize(cs(st_)), "the expert staging buffer");
            for (uint8_t* p : stage_more_) cudaFree(p);
            stage_more_.clear();
            stage_bytes_ = stage_held;
        }
        if (stage_arena) {   // the group arena goes after the stream's last use of it
            ck(cudaStreamSynchronize(cs(st_)), "the group arena");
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
        try {
            int step = 0;
            for (int c0 = 0; c0 < n_calls; c0 += g) {
                const int c1 = std::min(n_calls, c0 + g);
                // the group restarts the layers: queue the first layer's copy now, and join it at the first turn
                if (read_lookahead_) stage_read_start(lo_, calls_[(size_t) c0].m);
                for (int c = c0; c < c1; ++c) {   // the group's rows, token rows only
                    const Call& call = calls_[(size_t) c];
                    float* dst = stage_arena ? stage_arena + (size_t) (c - c0) * part : r0;
                    if (pass_) {
                        for (int t = 0; t < call.m; ++t)
                            std::memcpy(h_r_ + (size_t) t * r_row,
                                        pass_ + (size_t) (pos0 + call.at + t) * r_row, r_bytes);
                    } else {
                        for (int t = 0; t < call.m; ++t) {
                            float* r = h_r_ + (size_t) t * r_row;
                            if (!input(tokens[call.at + t], pos0 + call.at + t, r) && scale != 1.f)
                                for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
                            for (int h = 1; h < streams(); ++h)
                                std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
                        }
                    }
                    ck(cudaMemcpyAsync(dst, h_r_, (size_t) call.m * r_bytes, cudaMemcpyHostToDevice, cs(st_)), "embed");
                    ck(cudaStreamSynchronize(cs(st_)), "embed");   // h_r_ is filled again
                }
                for (int k = 0, il = lo_; k < turns; ++k, il = next_layer(il)) {
                    visit_ = k;
                    if (turn && step > 0 && !(*turn)(step, steps)) {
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
                        stage_set_ = key >= 0 && key < (int) stage_set_il_.size() ? key : -1;
                        stage_at_ = stage_set_ > 0 ? stage_more_[(size_t) stage_set_ - 1] : nullptr;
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
                            layer(il, call.m);
                            read_turn_ = nullptr;
                        } else {
                            output_rows(0, call.m, hn_ + n_embd_);
                            draft_rows(tokens + call.at, ahead_pos_ == pos_ && tokens[call.at] == ahead_tok_ ? 1 : 0,
                                       call.m);
                            ++read_draft_calls_;
                        }
                        if (uint8_t* state = call.mark >= 0 ? marks[call.mark].state : nullptr) {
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
            }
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
        float* rows = host ? home(c) : h_r_;
        if (pass_)
            std::memcpy(rows, pass_ + (size_t) (pos0 + call.at - pass_at_) * r_row, (size_t) call.m * r_bytes);
        for (int t = 0; t < call.m && !pass_; ++t) {
            float* r = rows + (size_t) t * r_row;
            if (!input(tokens[call.at + t], pos0 + call.at + t, r) && scale != 1.f)
                for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
        if (host) continue;
        ck(cudaMemcpyAsync(half(c), h_r_, (size_t) call.m * r_bytes, cudaMemcpyHostToDevice, cs(st_)), "embed");
        ck(cudaStreamSynchronize(cs(st_)), "embed");   // h_r_ is filled again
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
                if (host) ck(cudaStreamSynchronize(cs(rs_)), "read");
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
                stage_set_ = key >= 0 && key < (int) stage_set_il_.size() ? key : -1;
                stage_at_ = stage_set_ > 0 ? stage_more_[(size_t) stage_set_ - 1] : nullptr;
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
        if (host) ck(cudaStreamSynchronize(cs(rs_)), "read");
        if (next_ && !host) {   // the rows are in r_, a call's in each half
            float* h = pass_rows(n);
            for (int c = 0; c < n_calls; ++c)
                ck(cudaMemcpyAsync(h + (size_t) calls_[(size_t) c].at * r_row, half(c), calls_[(size_t) c].m * r_bytes,
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "the next card");
            ck(cudaStreamSynchronize(cs(st_)), "the next card");
        }
    } catch (...) {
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

// The tokens of a window of t that leave the recurrent state as it is after them: each but the last when there
// is a place for each, else as many as there are places, the first token among them and the others spread over
// the window.
unsigned Engine::snap_tokens(int t) const {
    return hyper::core::window_snap_bits(t, snap_places_);
}

// HYPER_WIN_CHECK: a diagnostic for the window/keep bookkeeping.  After a call it hashes the same state
// save_state() writes (the recurrent state, including the per-layer conv history and the gated delta net's s) and,
// at level 2, every attention row up to pos().  Two runs, one single-token and one a window, print one line a
// committed position; the first line whose hashes differ names the buffer and the position where they diverged.
// Off unless the variable is set; it is a diagnostic, not an instrument on the hot path.
namespace {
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

// The recurrent layers are the only ones a wrong guess would spoil: every other layer's row of a position is

// written again when the position gets its real token.  So they leave the state as it was after tokens of the
// window (snap_, snap_tokens()), and keep() puts back the one after the last token that was right.
void Engine::window(const int32_t* tokens, int t) {
    if (t < 1 || t > opt_.window) throw std::logic_error("a window takes 1 to max_window() tokens");
    OnCard here(device_, split_);
    end_read();
    // the two ways are a choice only with experts on the CPU; a call that records launches says nothing of them
    const bool timed = t > 1 && !all_cached();
    const bool recorded = std::exchange(recorded_, false);
    // Under a freeze the way is the measured times', not the request's: a frozen answer's sums are the ones its
    // first token's way gives, whichever way that was.  An arch whose halves path is not exact says so
    // (window_halves()) and can never be forced into it; HYPER_WINDOW_HALVES=1 is the A/B for the arches
    // that allow the halves.  The arm's value is read, so "=0" is off (presence alone turned it on).
    const bool force_halves = halves_forced(window_halves());
    if (!window_halves() && !force_halves) halves_ = false;
    else if (timed && !freeze_experts_) halves_ = force_halves ? true : pick_way(t);
    const Clock::time_point t0 = Clock::now();
    windowed_ = true;
    snap_bits_ = snap_tokens(t);
    snap_at_ = snap_;
    // The guesses after the first token are not written tokens: the policy must see none of them, and the clock must
    // not move for them.  moe() captures the routing instead, and keep() feeds the rows it keeps, once.
    if (t >= 2 && policy_) {
        spec_hold_ = true;
        spec_capture_ = n_swap_ > 0;
        // The halves path shifts the rows so each half starts at row 0 again: moe() would record one half over the
        // other.  That path keeps its guesses unseen instead of mis-recording them.
        if (t > 1 && !all_cached() && halves_ && visits() == hi_ - lo_) spec_capture_ = false;
        spec_rows_ = t;
        spec_valid_ = false;
        const size_t need = layers_.size() * (size_t) std::max(opt_.window, t) * (size_t) n_used_;
        if (spec_ids_.size() < need) spec_ids_.assign(need, -1);
        else std::fill(spec_ids_.begin(), spec_ids_.begin() + (ptrdiff_t) (layers_.size() * (size_t) t * n_used_), -1);
    }
    try {
        run(tokens, t);
    } catch (...) {
        windowed_ = false;
        snap_bits_ = 0;
        recorded_ = recorded_ || recorded;
        spec_hold_ = false;
        spec_capture_ = false;
        throw;
    }
    spec_hold_ = false;
    spec_capture_ = false;
    windowed_ = false;
    snap_bits_ = 0;
    std::copy(tokens, tokens + t, win_tok_);
    if (next_) {   // a card's way is timed by its own layers
        hand_on(pos_, t, pass_rows(t));
        if (timed && !recorded_ && !freeze_experts_) took_way(t, ms_since(t0));
        recorded_ = recorded_ || recorded;
        win_ = t;
        next_->window(tokens, t);
        return;
    }
    float* h = draft_ ? hn_ + n_embd_ : xn_;
    output_rows(0, t, h);
    lin(output_, h, wlogits_, t);
    finish_logits(wlogits_, t);
    ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) t * n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "logits");
    ck(cudaStreamSynchronize(cs(st_)), "window");
    if (timed && !recorded_ && !freeze_experts_) took_way(t, ms_since(t0));
    recorded_ = recorded_ || recorded;
    win_ = t;
}

// How a window of t tokens goes through the layers: in halves, or its tokens together.  Each way is timed a few
// times, then the one that took less is taken.  The other still gets a window now and then: what each takes
// moves with the experts the cache holds and with what else the machine is doing.
bool Engine::pick_way(int t) {
    const Way& whole = way_[0][t];
    const Way& split = way_[1][t];
    if (split.n < kWayFirst || whole.n < kWayFirst) return split.n < whole.n;   // in turn, the whole way first
    const bool halves = split.ms < whole.ms;
    if (++way_calls_[t] < std::min(kWayAgain << way_backoff_[t], kWayAgainMost)) return halves;
    way_calls_[t] = 0;
    if ((kWayAgain << way_backoff_[t]) < kWayAgainMost) ++way_backoff_[t];
    return !halves;
}

void Engine::took_way(int t, double ms) {
    Way& w = way_[halves_ ? 1 : 0][t];
    const Way& other = way_[halves_ ? 0 : 1][t];
    const bool behind = other.n >= kWayFirst && w.ms > other.ms;
    w.ms = w.n < kWayFirst ? (w.ms * w.n + ms) / (w.n + 1) : w.ms + (behind ? kWayBehind : kWayWeight) * (ms - w.ms);
    ++w.n;
    if (behind && w.ms < other.ms) way_calls_[t] = way_backoff_[t] = 0;   // the other way is behind now
}

void Engine::keep(int n) {
    if (n < 1 || n > win_) throw std::logic_error("keep takes 1 to the window's tokens");
    OnCard here(device_, split_);
    // The next card reads the window's rows again for the tokens it puts through its layers again: a right token's
    // row is the same, whatever came after it.
    if (n < win_) {
        // The state after the last right token, when that token left it.  Else the one of the last token before
        // it that did, and the right tokens after that one go through the layers again: they come out as they
        // did, and the state with them.
        const int from = hyper::core::window_keep_from(win_, n, snap_places_);   // the tokens the state is after
        const int slot = hyper::core::window_keep_slot(win_, n, snap_places_);
        if (slot < 0) throw std::logic_error("keep: the window left no snapshot to go back to");
        ck(cudaMemcpyAsync(state_, snap_ + size_t(slot) * rec_n_, rec_n_ * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)),
           "keep");
        if (from < n) {
            pos_ += from;
            // The right tokens go through the layers again only to restore the state: they were captured by the
            // window, and feeding them here too would teach the policy twice.
            spec_hold_ = true;
            spec_capture_ = false;
            try {
                run(win_tok_ + from, n - from);
            } catch (...) {
                spec_hold_ = false;
                spec_capture_ = false;
                pos_ -= from;
                throw;
            }
            spec_hold_ = false;
            spec_capture_ = false;
            pos_ -= from;
        }
    }
    if (draft_) draft_rows(win_tok_, ahead_pos_ == pos_ && win_tok_[0] == ahead_tok_ ? 1 : 0, n);
    // The rows the window kept, exactly once: each place of each MoE layer's routing, then the accepted count.  The
    // clock moves by the kept count even when no capture was made (the halves path), or a window would hold it still.
    // It moves in follow() below and not before, because only the kept tokens may age the cache.
    const bool speculative = spec_rows_ > 0;
    if (policy_ && spec_rows_ > 0) {
        if (spec_valid_) {
            for (size_t il = 0; il < layers_.size(); ++il) {
                if (!layers_[il].moe) continue;
                for (int r = 0; r < n; ++r)
                    for (int k = 0; k < n_used_; ++k) {
                        const size_t si = ((il * (size_t) spec_rows_ + (size_t) r) * (size_t) n_used_) + (size_t) k;
                        if (si >= spec_ids_.size()) continue;
                        const int32_t e = spec_ids_[si];
                        if (e < 0 || e >= n_expert_) continue;
                        const size_t x = il * (size_t) n_expert_ + (size_t) e;
                        policy_->observe(x);
                        policy_->mark_pass(x);
                    }
            }
            // HYPER_EXPERT_CACHE=v2: the first row the window computed and did not keep is the position the next
            // token will take.  Its router top-k is already on the host (moe() wrote it there for free); the kept
            // rows above are evidence, so only this row is a prediction and nothing is counted twice.
            if (cache_gen_ >= 2 && n < spec_rows_) {
                for (size_t il = 0; il < layers_.size(); ++il) {
                    if (!layers_[il].moe) continue;
                    for (int k = 0; k < n_used_; ++k) {
                        const size_t si = ((il * (size_t) spec_rows_ + (size_t) n) * (size_t) n_used_) + (size_t) k;
                        if (si >= spec_ids_.size()) continue;
                        const int32_t e = spec_ids_[si];
                        if (e < 0 || e >= n_expert_) continue;
                        policy_->note_prediction(il * (size_t) n_expert_ + (size_t) e,
                                                 hyper::core::kPolicyGuessShare);
                    }
                }
            }
            // HYPER_EXPERT_CACHE=v2: the kept rows teach the two tables that need a row's full expert set.  The
            // cross-layer table takes a pair (previous MoE layer's expert, this layer's expert) from the capture;
            // the token-window table takes the layer's set under the window of ids ending at that kept token.
            if (cache_gen_ >= 2 && (pred_layer_ || pred_context_)) {
                if (pred_context_) policy_->context_begin(win_tok_, n);
                int ids[kMaxUsed];
                const int max_il = (int) layers_.size();
                for (int r = 0; r < n; ++r) {
                    int prev_il = -1;
                    int prev_ids[kMaxUsed];
                    int prev_n = 0;
                    for (int il = 0; il < max_il; ++il) {
                        if (!layers_[(size_t) il].moe) continue;
                        int m = 0;
                        for (int k = 0; k < n_used_ && m < hyper::core::kPolicyLayerMax; ++k) {
                            const size_t si =
                                ((size_t) il * (size_t) spec_rows_ + (size_t) r) * (size_t) n_used_ + (size_t) k;
                            const int32_t e = si < spec_ids_.size() ? spec_ids_[si] : -1;
                            if (e >= 0 && e < n_expert_) ids[m++] = (int) e;
                        }
                        if (pred_layer_ && prev_il >= 0)
                            policy_->layer_learn_pair(prev_il, prev_ids, prev_n, il, ids, m);
                        if (pred_context_) policy_->context_learn_row(il, r, ids, m);
                        for (int k = 0; k < m; ++k) prev_ids[k] = ids[k];
                        prev_n = m;
                        prev_il = il;
                    }
                }
            }
        }
        // The window's accepted ids enter the ring on every path, captured or not: the next pass's key must end on
        // the token this window actually accepted.
        if (cache_gen_ >= 2 && pred_context_) policy_->context_accept(win_tok_, n);
        spec_valid_ = false;
        spec_rows_ = 0;
    }
    // The guesses a window threw away did none of this: the clock slides once, by the kept tokens, and their
    // routing alone asks for a swap.  run()'s follow() returned early for the same reason.  The stream is quiet
    // first: follow() hands a slot the cache gave up to the follower thread, and a kernel the window or the restore
    // left reading it would see another expert's weights.
    if (speculative) {
        ck(cudaStreamSynchronize(cs(st_)), "keep");
        follow(n);
    }
    if (next_) next_->keep(n);
    pos_ += n;
    stats_.tokens += n;
    win_ = 0;
    win_check("keep");
}

// The draft block's input for n tokens: each token's embedding and the model's output for the token before it
// (h, a row a token), each normed, the two side by side through the block's projection.  Returns the block's
// residual, and leaves its normed attention input in xn_ and xq_.  r_ is free between the model's calls, and the
// block works in it: n rows of the two halves, then the residual.
//
// h_r_ is written once the card has read the last copy out of it (ev_hr_): read()'s draft turn calls this for one
// call after another without waiting for the card in between.
float* Engine::draft_input(const int32_t* tokens, int64_t row, const float* h, int n) {
    const size_t e = (size_t) n_embd_, rows = (size_t) n;
    // read()'s draft turn calls this for one call after another without waiting for the card: the copy of the call
    // before may still be reading h_r_, so the host waits for it before writing the next call's rows
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
    }
    for (int t = 0; t < n; ++t) input(tokens[t], row + t, h_r_ + (size_t) t * e);
    if (n < kStageRows) copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
    else ck(cudaMemcpyAsync(cur_, h_r_, rows * e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    rms_norm(cur_, fp(d_enorm_), r_, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    rms_norm(h, fp(d_hnorm_), r_ + e, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    float* x = r_ + 2 * rows * e;
    lin(d_proj_, r_, x, n);
    rms_norm(x, fp(layers_[(size_t) n_layer_].attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    return x;
}

// The rows the draft block's attention keeps for tokens [first, n) of a call that has run: token i is at pos() + i,
// and hn_'s row i is the model's output for the token before it.  A row is all a later guess reads of a token, so
// the rest of the block is not computed for it.  Then the call's last output is the one the next token pairs with.
void Engine::draft_rows(const int32_t* tokens, int first, int n) {
    const size_t e = (size_t) n_embd_;
    if (block_layer_ && first < n) {
        draft_input(tokens + first, pos_ + first, hn_ + (size_t) first * e, n - first);
        block_rows(pos_ + first, n - first);
    }
    copy2(hn_ + (size_t) n * e, hn_, n_embd_, nullptr, nullptr, 0, st_);
    ahead_pos_ = -1;
}

// One token through the draft block, at pos() + i.  The first token's row is then what draft_rows() would leave
// for it, and eval() and keep() skip it; the rows of the guesses after it are written again when the positions get
// their real tokens.
void Engine::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;   // the block's output, which stands in for the model's from the second guess on
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);
    block_attend(pos_ + i, 1);
    axpy(ao_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    moe_router(L, 1);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, 1);
    tok_ = nullptr;   // a guess's row has no token of the sequence
    if (moe(L, n_layer_, 1)) moe_add(1);
    axpy(fo_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    lin(head, own, logits_, 1);
    finish_logits(logits_, 1);
}

// The model's own guesses at what follows `token`, a block at once (block_mask()): the token at pos() and masks
// after it to the window's end, through every layer together and seeing each other, and each mask's own row of
// the output picks the token at its place.  The block changes no recurrent state; the rows it leaves in the
// attention caches are the window's places, which the window writes again.
void Engine::guess_block(int32_t token) {
    const int n = (int) std::min<int64_t>(opt_.window, opt_.max_context - pos_);
    block_n_ = 0;
    if (n < 2) return;
    int32_t tokens[8];
    tokens[0] = token;
    std::fill(tokens + 1, tokens + n, (int32_t) block_mask());
    block_pass_ = true;
    spec_hold_ = true;   // a block of guesses: block_pass_ stops the observation, this stops the clock
    spec_capture_ = false;
    try {
        run(tokens, n);
    } catch (...) {
        block_pass_ = false;
        spec_hold_ = false;
        throw;
    }
    block_pass_ = false;
    spec_hold_ = false;
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    output_rows(1, n - 1, xn_);
    lin(head, xn_, wlogits_, n - 1);
    finish_logits(wlogits_, n - 1);
    for (int r = 0; r < n - 1; ++r) likeliest(wlogits_ + (size_t) r * head.n_out, head.n_out, h_block_ + r, st_);
    ck(cudaStreamSynchronize(cs(st_)), "draft");
    block_n_ = n - 1;
}

int32_t Engine::draft(int32_t token, int i, float* prob) {
    if (next_) return next_->draft(token, i, prob);   // the last card has the draft block
    OnCard here(device_, split_);
    if (!draft_ && !block_guess_) throw std::logic_error("draft: this model has no block that guesses ahead");
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    if (i < 0 || pos_ + i >= opt_.max_context) throw std::logic_error("draft: the position is outside the context");
    if (block_guess_) {
        if (i == 0) guess_block(token);
        *prob = i < block_n_ ? h_block_[i].prob : 0.f;
        return i < block_n_ ? h_block_[i].token : 0;
    }
    cover(pos_ + i + 1);
    // Two full drains a guess: this one, and the one after likeliest() that puts the guess on the host.  This one
    // is cover()'s: cover() maps the attention caches' rows at a kKvGrow boundary and may shrink the expert cache
    // for the VRAM, and a cache may not map or shrink under work in flight.  The verify pass that built the window
    // already called cover(pos + n), so during the draft chain cover() usually has nothing to map and nothing to
    // shrink; then the drain orders nothing and may be skipped.  HYPER_QWEN4_DRAFT_SYNC=1 arms that skip; a cover()
    // that moved something, or any read in flight, still drains.  Unset is the one-drain-a-guess path.
    if (!draft_pre_drain_skippable(draft_sync_guard_, cover_moved_, read_active_))
        ck(cudaStreamSynchronize(cs(st_)), "draft");
    draft_step(token, i);
    // The guess and its probability are found on the card.  On the host a vocabulary's softmax takes up to 2 ms
    // where the block is unsure, four times what the block takes.
    likeliest(logits_, draft_rows(), h_guess_, st_);
    ck(cudaStreamSynchronize(cs(st_)), "draft");
    if (i == 0) {
        ahead_pos_ = pos_;
        ahead_tok_ = token;
    }
    *prob = h_guess_->prob;
    return h_guess_->token;
}

int most_likely(const float* logits, int n) {
    const float* at = std::find(logits, logits + n, largest(logits, n));
    return at == logits + n ? 0 : (int) (at - logits);
}

}  // namespace hyper
