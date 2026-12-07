// src/platform/memory_partial_test.cpp - fixes-engine-runtime item 2 (the Linux page lock): a
// region larger than RLIMIT_MEMLOCK must keep and report the bytes it did lock instead of failing
// the whole call, and the soft limit must be lifted to the hard one first.
//
// Linux only; on every other host the test exits 0 with the reason printed.  The engine locks in
// 1 GiB chunks, so the requested shape (a 1 MiB limit, an 8 MiB region) cannot show partial
// progress: mlock() refuses that one 8 MiB call whole both before and after the fix.  These are
// the smallest checks that do fail before the fix:
//   1. lift: soft limit 1 MiB, hard unchanged, 2 MiB asked.  The fix raises the soft limit to the
//      hard one and the region locks; before the fix mlock() refuses it.
//   2. chunks: soft = hard = 1 GiB, 1 GiB + 4 KiB asked.  The first chunk locks, the second is
//      refused, so the call reports ok with 0 < locked_bytes < asked; before the fix the single
//      large mlock() fails whole.
#include <cstdio>
#include <cstdlib>

#if !defined(__linux__)
int main() {
    std::printf("platform_memory_partial_test: SKIP (Linux only: RLIMIT_MEMLOCK and mlock are not on this host)\n");
    return 0;
}
#else
#include "strata/platform/memory.hpp"

#include <cstdint>
#include <sys/mman.h>
#include <sys/resource.h>

namespace {
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) std::exit(1);
}
void skip(const char* what, unsigned long long have_bytes) {
    std::printf("SKIP %s (hard RLIMIT_MEMLOCK is %llu bytes here)\n", what, have_bytes);
}
void fmt_note(const strata::platform::LockResult& r) {
    std::printf("     note: %s\n", r.note.c_str());
}
}  // namespace

int main() {
    struct rlimit original {};
    if (::getrlimit(RLIMIT_MEMLOCK, &original) != 0) {
        std::printf("platform_memory_partial_test: SKIP (getrlimit(RLIMIT_MEMLOCK) failed)\n");
        return 0;
    }
    const rlim_t mib = (rlim_t) 1 << 20;
    const rlim_t gib = (rlim_t) 1 << 30;
    const bool hard_finite = original.rlim_max != RLIM_INFINITY;
    const unsigned long long hard_bytes = hard_finite ? (unsigned long long) original.rlim_max : ~0ull;

    // 1. The soft limit is lifted to the hard one before the lock (2 MiB under a 1 MiB soft limit).
    if (hard_finite && original.rlim_max < 2 * mib) {
        skip("lift check: hard limit below 2 MiB", hard_bytes);
    } else {
        struct rlimit rl {};
        rl.rlim_cur = mib;
        rl.rlim_max = original.rlim_max;
        if (::setrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
            skip("lift check: setrlimit to a 1 MiB soft limit failed", hard_bytes);
        } else {
            const uint64_t want = (uint64_t) (2 * mib);
            void* p = ::mmap(nullptr, (size_t) want, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            check(p != MAP_FAILED, "lift: mmap of 2 MiB");
            const strata::platform::LockResult r = strata::platform::lock_resident(p, want);
            fmt_note(r);
            check(r.ok && r.locked_bytes == want,
                  "lift: 2 MiB locked under a 1 MiB soft limit (the soft limit is raised to the hard one)");
            strata::platform::unlock_resident(p, want);
            ::munmap(p, (size_t) want);
        }
    }

    // 2. Partial progress: one chunk fits, the next does not.
    if (hard_finite && original.rlim_max < gib) {
        skip("chunk check: hard limit below one 1 GiB chunk, so no chunk can succeed", hard_bytes);
    } else {
        struct rlimit rl {};
        rl.rlim_cur = gib;
        rl.rlim_max = gib;
        if (::setrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
            skip("chunk check: setrlimit to a 1 GiB limit failed", hard_bytes);
        } else {
            const uint64_t want = (uint64_t) gib + 4096;
            void* p = ::mmap(nullptr, (size_t) want, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            check(p != MAP_FAILED, "chunk: mmap of 1 GiB + 4 KiB");
            const strata::platform::LockResult r = strata::platform::lock_resident(p, want);
            fmt_note(r);
            check(r.ok, "chunk: a refusal after one locked chunk is still a success");
            check(r.locked_bytes > 0 && r.locked_bytes < want,
                  "chunk: locked_bytes is more than zero and less than the request");
            check(r.locked_bytes == (uint64_t) gib, "chunk: exactly the first 1 GiB chunk is reported locked");
            strata::platform::unlock_resident(p, want);
            ::munmap(p, (size_t) want);
        }
    }

    std::printf("platform_memory_partial_test: %d checks passed\n", checks);
    return 0;
}
#endif
