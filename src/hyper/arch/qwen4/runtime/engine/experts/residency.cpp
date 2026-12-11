// src/hyper/arch/qwen4/runtime/engine/experts/residency.cpp - the pinned residency of the Qwen4 engine, split out of experts.cpp.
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

// moe.cpp's read-ahead book (HYPER_EXPERT_OVERLAP), defined there with external linkage so this file's request line
// can print it.  Declared at namespace scope, not inside the anonymous namespace below, so the name resolves to that
// one definition.
extern std::atomic<long long> g_overlap_hit;
extern std::atomic<long long> g_overlap_miss;
extern std::atomic<long long> g_overlap_wait_us;

// moe.cpp's doorbell poll book (HYPER_MOE_TIME=1), defined there beside the overlap book and reset by the
// per-request line below: plain counters, taken and cleared here once a request.
extern long long g_bell_fences;
extern long long g_bell_ready;
extern long long g_bell_bound;
extern long long g_bell_giveup;
extern long long g_bell_max_poll;

// experts.cpp's lane transport book (HYPER_QWEN4_ROUTER_CACHE lanes): the bytes and the copy time each lane adds
// at its copy site in lane_loop(), taken and cleared by the request line below, exactly as the overlap book above
// is.  One definition, in experts.cpp; declared here at namespace scope, never inside the anonymous namespace.
extern std::atomic<unsigned long long> g_lane_copy_bytes[2];   // [0] RAM lane (pool_ slot), [1] NVMe lane
extern std::atomic<unsigned long long> g_lane_copy_nanos[2];   // steady_clock ns that lane spent copying

namespace {

// HYPER_MOE_TIME=1: a decode step's host time inside moe(), split into the launch lane and the rest, printed once a
// request.  It is a diagnostic only: unset, none of it runs (the flag is read once at start-up).
bool moe_time_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_MOE_TIME");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// HYPER_MOE_TIME=1: the router fence of one layer, summed for the request, so the line names the layers that wait.
// Nothing touches it unless that flag was set at start-up.
std::atomic<long long> g_fence_ns[128];

// Engine::adapt_half(): the decay half-life's range, in written tokens.
constexpr int kHalfMin = 128, kHalfMax = 2048;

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
        // One half-life writer (brain-controlled, owner order 2026-12-10): the conductor's gap EWMA
        // moves it per token group; the policy only adapts it while the brain is off (the control arm).
        // policy_->end_request() stays: sensors (costs, gaps) have one reader, the brain.
        policy_->end_request();
        if (!brain_on_) policy_->adapt_half_life();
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
            const int64_t fences = stats_.router_fences - moe_fence_n_seen_;
            const int64_t cards = stats_.card_layers - moe_card_n_seen_;
            const long long oh = g_overlap_hit.exchange(0, std::memory_order_relaxed);
            const long long om = g_overlap_miss.exchange(0, std::memory_order_relaxed);
            const double oms = (double) g_overlap_wait_us.exchange(0, std::memory_order_relaxed) / 1e3;
            const long long bell_fences = g_bell_fences;
            g_bell_fences = 0;
            const long long bell_ready = g_bell_ready;
            g_bell_ready = 0;
            const long long bell_bound = g_bell_bound;
            g_bell_bound = 0;
            const long long bell_giveup = g_bell_giveup;
            g_bell_giveup = 0;
            const long long bell_max_poll = g_bell_max_poll;
            g_bell_max_poll = 0;
            std::fprintf(stderr,
                         "hyper: decode moe: host %.0f ms, launch %.0f ms, cpu %.0f ms, %lld launch groups, "
                         "route_wait %.0f ms, %lld router fences, %lld card-routed layers, gpu_experts %lld, "
                         "cpu_experts %lld, overlap_hit %lld, overlap_miss %lld, expose_wait %.1f ms, "
                         "bell_fences %lld, bell_ready %lld, bell_bound %lld, bell_giveup %lld, bell_max_poll %lld\n",
                         host, launch, cpu, (long long) groups, wait, (long long) fences, (long long) cards,
                         (long long) (stats_.gpu_experts - moe_gpu_seen_), (long long) (stats_.cpu_experts - moe_cpu_n_seen_),
                         oh, om, oms, bell_fences, bell_ready, bell_bound, bell_giveup, bell_max_poll);
            moe_host_seen_ = stats_.moe_host_ms;
            moe_launch_seen_ = stats_.moe_launch_ms;
            moe_cpu_seen_ = stats_.cpu_ms;
            moe_launch_n_seen_ = stats_.moe_launches;
            moe_route_seen_ = stats_.route_wait_ms;
            moe_fence_n_seen_ = stats_.router_fences;
            moe_card_n_seen_ = stats_.card_layers;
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
        // Lobotomy (2026-12-10): the hit-target nudge is gone. It was a third writer on the half-life
        // (after adapt_half_life() above and the brain's own gap EWMA), and at target 70 against a
        // measured 83-87% it walked the memory to its floor every request. The writer now is the brain's
        // own reuse-gap law while it is armed (gap-EWMA median, clamped step, and a warm cache never
        // shrinks), and adapt_half_life() while it is not. hit_avg_ is still averaged above for the log
        // lines below.
        answer_written_ = 0;
        workload_changed_ = false;
        const int want = (int) std::lround(brain_on_ && conductor_ ? conductor_->half_life()
                                                                  : policy_->half_life());
        // LOW RESIDENCY (LEVER-cache-policy.md): below a quarter residency the hit target is not reachable, and the
        // unclamped controller lengthens the window until it freezes a hot set the workload has already left.  The
        // clamp is inert at or above a quarter, so the assignment above is exactly today's behaviour there.
        // Residents are the slots cached_ already counts, the table is the MoE shape already loaded: no MEMORY read,
        // no per-token division, and this runs at a request boundary, not a step.
        int moe_experts = 0;
        for (const Layer& L : layers_)
            if (L.moe) moe_experts += n_expert_;
        const int want_clamped = (int) std::lround(
            core::policy_low_residency_half_life((float) want, (int) cached_, moe_experts));
        if (want_clamped != swap_half_) {
            swap_half_ = want_clamped;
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
            if (brain_on_) {
                std::fprintf(stderr, "hyper: brain card %d: ticks %lld, preloads %lld, evicts %lld, depth %d\n", lo_,
                             brain_ticks_, brain_preloads_, brain_evicts_, brain_depth_);
                brain_ticks_ = brain_preloads_ = brain_evicts_ = 0;
            }
        }
        // HYPER_QWEN4_ROUTER_CACHE + HYPER_POLICY_STATS: what each host-read lane really copied this request, from
        // the counters its copy site adds in experts.cpp - never from the ask counts.  An ask that is refused,
        // full or deduped moves no byte, so a granted-ask count is not a lane's traffic; the bytes and the copy
        // time are.  MiB/s is one lane's own bytes over that lane's own copy time: the two lanes copy at the same
        // time by design, so the two rates are read side by side and are never added.  Printed with the policy
        // line, which is the arm that counts them; the lanes arm off, nothing here is read.
        if (policy_stats && lanes_on_) {
            const auto mib_per_s = [](unsigned long long bytes, unsigned long long nanos) {
                return nanos == 0 ? 0.0 : (double) bytes / 1048576.0 / ((double) nanos / 1e9);
            };
            const unsigned long long ram_b = g_lane_copy_bytes[0].exchange(0, std::memory_order_relaxed);
            const unsigned long long ram_ns = g_lane_copy_nanos[0].exchange(0, std::memory_order_relaxed);
            const unsigned long long nvme_b = g_lane_copy_bytes[1].exchange(0, std::memory_order_relaxed);
            const unsigned long long nvme_ns = g_lane_copy_nanos[1].exchange(0, std::memory_order_relaxed);
            std::fprintf(stderr,
                         "hyper: lanes card %d: ram %.1f MiB at %.1f MiB/s, nvme %.1f MiB at %.1f MiB/s "
                         "(copied, not asked)\n",
                         lo_, (double) ram_b / 1048576.0, mib_per_s(ram_b, ram_ns), (double) nvme_b / 1048576.0,
                         mib_per_s(nvme_b, nvme_ns));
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
                             "hyper: schedule: in %lld, drop %lld (safety %lld), "
                             "late %lld, exposed %.3f ms, idle %.3f ms\n",
                             sched_issued_, sched_dropped_, sched_.run_dropped_safety(), sched_late_,
                             sched_exposed_ms_, sched_idle_ms_);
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
    // LOW RESIDENCY (LEVER-cache-policy.md): the same clamp as the adaptive arm above, on this arm's value.  Inert at
    // or above a quarter residency.  cached_ and the loaded MoE shape are the only inputs; nothing is read or timed.
    int moe_experts = 0;
    for (const Layer& L : layers_)
        if (L.moe) moe_experts += n_expert_;
    want = (int) std::lround(core::policy_low_residency_half_life((float) want, (int) cached_, moe_experts));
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
    // that missed (a hit turned into a miss).  dropped counts the refusals that remain: safety (a Guess the
    // plan's reserve left out, split out here) and an ask the window's reserved slots had no room for
    // (counted where sched_add refuses it, bounded by Scheduler::kCapacity physical slots).  No ask is
    // refused for a layer-lead count: admission is a slot or the lane queue, never a fixed cap.
    // Arm off: no line, no string built.
    if (schedule_on_)
        std::fprintf(stderr,
                     "hyper: schedule run: issued %lld, dropped %lld (safety %lld), "
                     "late %lld, exposed %.3f ms, idle %.3f ms\n",
                     sched_issued_, sched_dropped_, sched_.run_dropped_safety(), sched_late_, sched_exposed_ms_,
                     sched_idle_ms_);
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

}  // namespace hyper
