// src/hyper/arch/qwen35/platform/page_lock.cpp - the platform page helpers (QW-22a extraction):
// bodies moved verbatim from runtime/engine.cpp; the only change is the namespace and dropping
// static/[[maybe_unused]] on enable_hold_privileges().
#include "platform/page_lock.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#endif
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace hyper::core {

// The whole pages of a span of the mapped files leave this process's memory, for what the card has a copy of and
// the CPU does not read.  The file cache keeps them (the standby list on Windows, the page cache on Linux): the
// machine counts them as available and takes them for whatever needs memory, and a read that comes after finds
// them there without the disk.  After a 32K prompt on the laptop the engine held all 15.9 GiB of Qwen3.6's file,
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
const HoldPrivileges& enable_hold_privileges() {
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


}  // namespace hyper::core
