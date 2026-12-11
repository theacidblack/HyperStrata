// src/hyper/arch/qwen4/ple/prefetch/qwen4_ple_prefetch.cpp - see qwen4_ple.hpp.  The page prefetch and
// the prefault ring: the unique-page list a gather will first need, the batched OS prefetch that lets a
// cold gather wait on a batch instead of a page, and the small worker pool that hashes and faults a
// prompt's pages in prompt order while the read computes.  All admission is advisory: it never fails a
// gather and never changes what gather() returns.  Bodies moved here from qwen4_ple.cpp; no logic change.
#include "../qwen4_ple.hpp"
#include "../qwen4_ple_impl.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace hyper::qwen4 {

namespace {

// The platform prefetch's range form.  Windows needs its own field width; the Linux arm ignores the
// array but takes the same argument list so the call sites do not branch.
#if defined(_WIN32)
struct MemRange {
    void* VirtualAddress;
    SIZE_T NumberOfBytes;
};
#else
struct MemRange {
    void* VirtualAddress;
    size_t NumberOfBytes;
};
#endif

/// Tokens one pool worker claims from the token queue: a gather chunk spans eight slices at the
/// shipped 512, the pool's own maximum width, and the claim granularity matches the page and warm
/// queues' 64-entry slices.
constexpr size_t kPleTokenSliceTokens = 64;

#if defined(_WIN32)
/// kernel32's PrefetchVirtualMemory (Windows 8+), looked up by name so a build against an older
/// SDK still compiles.  One call queues the reads for a batch of pages, so the faults that follow
/// overlap instead of paying the device's latency once each.
using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, MemRange*, ULONG);
PrefetchFn prefetch_virtual_memory() {
    static const PrefetchFn fn = [] {
        HMODULE k = GetModuleHandleW(L"kernel32.dll");
        if (k == nullptr) return (PrefetchFn) nullptr;
        FARPROC p = GetProcAddress(k, "PrefetchVirtualMemory");
        PrefetchFn out = nullptr;
        // The SDK's prototype for this entry point is gated on _WIN32_WINNT; the address is the same
        // function on every Windows that has it, so copy the pointer rather than reinterpret it (C4191).
        static_assert(sizeof(out) == sizeof(p), "a Win32 function pointer is the size of FARPROC");
        std::memcpy(&out, &p, sizeof out);
        return out;
    }();
    return fn;
}
#endif

// One platform prefetch for a whole page-id list, in the list's own order (first needed first).  The
// old path issued one call a 64-page batch and left the rest to the next task, so a cold prompt chunk
// paid a call per slice; a prompt chunk names up to a chunk's worth of pages, and one call starts
// every read together.  Returns the calls actually issued, so the caller keeps prefetch_calls honest.
#if defined(_WIN32)
size_t prefetch_page_list(const uint8_t* base, const uint64_t* ids, size_t n, std::vector<MemRange>& ranges) {
    if (base == nullptr || ids == nullptr || n == 0) return 0;
    const PrefetchFn fn = prefetch_virtual_memory();
    if (fn == nullptr) return 0;
    ranges.clear();
    ranges.reserve(n);
    for (size_t k = 0; k < n;) {
        size_t j = k + 1;
        while (j < n && ids[j] == ids[j - 1] + 1) ++j;
        ranges.push_back({(void*) (base + (size_t) ids[k] * kPlePageBytes),
                          (SIZE_T) ((j - k) * kPlePageBytes)});
        k = j;
    }
    // One call, however many ranges: PrefetchVirtualMemory takes the whole array at once.  The middle
    // count is the number of entries and the last argument is flags (0); the old call passed the
    // range count as flags, which the API rejects, so every prefetch was silently a no-op.
    return fn(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0) ? 1 : 0;
}
#else
size_t prefetch_page_list(const uint8_t* base, const uint64_t* ids, size_t n, std::vector<MemRange>&) {
    if (base == nullptr || ids == nullptr || n == 0) return 0;
    size_t calls = 0;
    for (size_t k = 0; k < n;) {
        size_t j = k + 1;
        while (j < n && ids[j] == ids[j - 1] + 1) ++j;
        if (posix_madvise((void*) (base + (size_t) ids[k] * kPlePageBytes),
                          (size_t) (j - k) * kPlePageBytes, POSIX_MADV_WILLNEED) == 0)
            ++calls;
        k = j;
    }
    return calls;
}
#endif

}  // namespace

// ------------------------------------------------------------------------------------------ adaptive ring
// The arm is read once, here, at construction: a PleTable owns one ring for its whole life, as the sibling
// arms are read once per open (HYPER_PLE_PREFAULT, HYPER_PLE_MMAP).  This arm's unset or "0" leaves the
// shipped fixed path, where prefault_async() queues every page a token names.  HYPER_PLE_MMAP is not that
// shape: mapped is its default (kPleMmapDefault = true in ple/qwen4_ple.hpp), so unset maps and only "0"
// selects the positioned reads.
PlePrefetchRing::PlePrefetchRing() {
    const char* v = std::getenv("HYPER_PLE_PREFETCH_ADAPT");
    armed_ = v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
    if (armed_) {
        static bool printed = false;   // one line per process, not one per table
        if (!printed) {
            printed = true;
            std::fprintf(stderr,
                         "hyper: qwen4: PLE prefetch adaptive depth armed (HYPER_PLE_PREFETCH_ADAPT)\n");
        }
    }
}

void PlePrefetchRing::observe(uint64_t hits, uint64_t misses, int pages_per_token, int64_t tokens_done) {
    hits_ = hits;
    misses_ = misses;
    clock_ = tokens_done;
    if (!armed_) return;
    // At most one recompute per 256 tokens: a burst of tokens reuses the depth the last window set.
    if (have_ && tokens_done - last_refresh_ < kRefreshTokens) return;
    have_ = true;
    last_refresh_ = tokens_done;
    const double denom = (double) (hits + misses);
    const double accuracy = denom > 0.0 ? (double) hits / denom : 0.5;   // no evidence yet: the neutral point
    if (pages_per_token < 0) pages_per_token = 0;
    const double raw = (double) pages_per_token * accuracy / 0.5;
    int d = (int) (raw + 0.5);   // round half up; raw is non-negative
    if (d < kMinDepth) d = kMinDepth;
    if (d > kMaxDepth) d = kMaxDepth;
    depth_ = d;
}

bool PlePrefetchRing::admit(uint64_t page) const {
    if (!armed_) return true;
    for (int i = 0; i < kColdSlots; ++i)
        if (cold_[i].miss > 0 && cold_[i].page == page && cold_[i].until > clock_) return false;
    return true;
}

void PlePrefetchRing::note_page(uint64_t page, bool hit) {
    if (!armed_) return;
    int slot = -1;
    for (int i = 0; i < kColdSlots; ++i)
        if (cold_[i].miss > 0 && cold_[i].page == page) {
            slot = i;
            break;
        }
    if (hit) {
        if (slot >= 0) cold_[slot].miss = 0;   // a hit forgets the misses
        return;
    }
    if (slot < 0) {
        slot = cold_next_;
        cold_next_ = (cold_next_ + 1) % kColdSlots;
        cold_[slot].page = page;
        cold_[slot].miss = 0;
        cold_[slot].until = 0;
    }
    if (cold_[slot].miss < 2) ++cold_[slot].miss;
    if (cold_[slot].miss >= 2) cold_[slot].until = clock_ + kColdTokens;
}

void PlePrefetchRing::note_remaining(int64_t n) {
    remaining_ = n;
}

// ------------------------------------------------------------------------------------------------ pages
void ple_first_touch_pages(const PleTableMeta& meta, const uint32_t* rows, size_t n,
                           std::vector<uint64_t>& pages) {
    pages.clear();
    if (rows == nullptr || n == 0) return;
    const int64_t stride = meta.stride(), row0 = meta.file_offset();
    const uint64_t row_count = (uint64_t) meta.rows;
    pages.reserve(n);
    // Dedupe while keeping the first position a page appeared: the gather walks the rows in this same
    // order, so the earliest-needed pages are the first the pool touches.  A sort would lose that order.
    std::unordered_set<uint64_t> seen;
    seen.reserve(n * 2 + 1);
    const auto add = [&](uint64_t page) {
        if (seen.insert(page).second) pages.push_back(page);
    };
    for (size_t i = 0; i < n; ++i) {
        const uint64_t r = rows[i];
        if (r >= row_count) continue;   // gather() zeroes it; there is nothing to read
        const uint64_t off = (uint64_t) (row0 + (int64_t) r * stride);
        const uint64_t first = off / (uint64_t) kPlePageBytes;
        const uint64_t last = (off + (uint64_t) stride - 1) / (uint64_t) kPlePageBytes;
        add(first);
        if (last != first) add(last);
    }
}

// ----------------------------------------------------------------------------------------------- Impl ring
void PleTable::Impl::page_list(const uint32_t* rows, size_t n, std::vector<uint64_t>& pages) {
    ple_first_touch_pages(meta, rows, n, pages);
}

void PleTable::Impl::touch_page(uint64_t page) const {
    (void) *(const volatile uint8_t*) (map_base + page * (uint64_t) kPlePageBytes);
}

void PleTable::Impl::warm_all_mapped(uint64_t offset, uint64_t bytes, int threads) {
    if (!mapped || map_base == nullptr || bytes == 0 || file_size == 0) return;
    if (offset > file_size || bytes > file_size - offset) return;

    const uint64_t begin = offset / (uint64_t) kPlePageBytes;
    const uint64_t end_byte = offset + bytes;
    uint64_t end = (end_byte + (uint64_t) kPlePageBytes - 1) / (uint64_t) kPlePageBytes;
    const uint64_t last_page = (file_size - 1) / (uint64_t) kPlePageBytes;
    if (end > last_page + 1) end = last_page + 1;
    if (begin >= end) return;

    constexpr uint64_t kChunkPages = 65536;  // 256 MiB of contiguous virtual range per OS advise call
    for (uint64_t p = begin; p < end;) {
        const uint64_t pages = std::min<uint64_t>(kChunkPages, end - p);
        const uint64_t addr_off = p * (uint64_t) kPlePageBytes;
        size_t len = (size_t) (pages * (uint64_t) kPlePageBytes);
        if (addr_off + (uint64_t) len > file_size) len = (size_t) (file_size - addr_off);
        if (len > 0) {
#if defined(_WIN32)
            const PrefetchFn fn = prefetch_virtual_memory();
            if (fn != nullptr) {
                MemRange range{(void*) (map_base + addr_off), (SIZE_T) len};
                fn(GetCurrentProcess(), (ULONG_PTR) 1, &range, 0);
            }
#else
            posix_madvise((void*) (map_base + addr_off), len, POSIX_MADV_WILLNEED);
#endif
        }
        p += pages;
    }

    unsigned workers = threads > 0 ? (unsigned) threads : std::thread::hardware_concurrency();
    if (workers == 0) workers = 1;
    if (workers > 8) workers = 8;
    const uint64_t page_count = end - begin;
    if ((uint64_t) workers > page_count) workers = (unsigned) page_count;

    if (workers <= 1) {
        for (uint64_t page = begin; page < end; ++page) touch_page(page);
        return;
    }

    std::atomic<uint64_t> next{begin};
    const auto worker = [&] {
        for (;;) {
            const uint64_t p = next.fetch_add(64, std::memory_order_relaxed);
            if (p >= end) break;
            const uint64_t hi = std::min<uint64_t>(p + 64, end);
            for (uint64_t page = p; page < hi; ++page) touch_page(page);
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(workers - 1);
    for (unsigned w = 1; w < workers; ++w) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
}

void PleTable::Impl::pf_worker() {
    std::vector<int32_t> block;       // this block's token ids, copied under the lock
    std::vector<uint32_t> rows;       // this block's row ids
    std::vector<uint64_t> pages;      // this block's unique pages, first touch first
    std::vector<uint32_t> warm;       // this block's warm row ids
    std::vector<MemRange> ranges;     // this block's prefetch ranges, reused each block
    for (;;) {
        bool tokens = false;
        bool warming = false;
        size_t a = 0, b = 0;
        size_t tok_start = 0;
        {
            std::unique_lock<std::mutex> lk(pf_m);
            pf_cv.wait(lk, [&] {
                return pf_quit || (pf_tok_on && pf_tok_next < pf_tokens.size()) ||
                       pf_next < pf_pages.size() || (pf_warm_on && pf_warm_next < pf_warm_rows.size());
            });
            if (pf_quit) return;
            if (pf_tok_on && pf_tok_next < pf_tokens.size()) {
                tokens = true;
                a = pf_tok_next;
                tok_start = a;
                // One 64-token slice a task, claimed in prompt order under pf_m: the gather chunk
                // (kPleChunkRows tokens) is up to eight slices, so the pool hashes, faults and warms
                // distinct slices of the first chunk in parallel instead of one worker serially
                // touching the whole chunk.  The two predecessors are copied below, so a slice hashes
                // exactly as the same tokens did inside a chunk-sized block.
                b = std::min(pf_tokens.size(), a + kPleTokenSliceTokens);
                pf_tok_next = b;
                ++pf_tok_outstanding;
                // Two predecessors steer the first rows of the block; copy them too, under the lock, so
                // an append by a later request can never move the vector while this block is hashed.
                const size_t from = a >= 2 ? a - 2 : 0;
                block.assign(pf_tokens.begin() + (std::ptrdiff_t) from,
                             pf_tokens.begin() + (std::ptrdiff_t) b);
                a -= from;
                b -= from;
            } else if (pf_next < pf_pages.size()) {
                a = pf_next;
                b = std::min(pf_pages.size(), a + 64);
                pf_next = b;
                ++pf_page_outstanding;
            } else {
                // Row warm: the lowest priority, so a page queue always drains first.  The ids are copied
                // under the lock for the same reason the token block is.
                warming = true;
                a = pf_warm_next;
                b = std::min(pf_warm_rows.size(), a + 64);
                pf_warm_next = b;
                ++pf_warm_outstanding;
                warm.assign(pf_warm_rows.begin() + (std::ptrdiff_t) a,
                            pf_warm_rows.begin() + (std::ptrdiff_t) b);
            }
        }
        uint64_t touched = 0;
        uint64_t prefetched = 0;
        uint64_t first_page = 0;
        bool have_first = false;
        if (tokens) {
            const size_t count = b - a;
            const int nhead = meta.n_head;
            rows.resize(count * (size_t) nhead);
            for (size_t i = 0; i < count; ++i) {
                const size_t t = a + i;
                const int32_t tok = block[t];
                const int32_t p1 = t >= 1 ? block[t - 1] : -1;
                const int32_t p2 = t >= 2 ? block[t - 2] : -1;
                ple_rows_for_context(meta, tok, p1, p2, rows.data() + i * (size_t) nhead);
            }
            page_list(rows.data(), rows.size(), pages);
            if (tok_start == 0 && !pages.empty()) {
                first_page = pages.front();
                have_first = true;
            }
            // One batched prefetch a block, then the touches that make the faults happen here and not
            // on the compute thread.  The token queue cannot be hashed ahead of the pool, so a block
            // is the widest set this path can name in one call.
            prefetched = (uint64_t) prefetch_page_list(map_base, pages.data(), pages.size(), ranges);
            for (uint64_t page : pages) touch_page(page);
            touched = (uint64_t) pages.size();
            // HYPER_QWEN4_PLE_LATENCY=1: fill the row cache for this block on this thread, right after its
            // pages are resident.  The gather at layer 1 then reads warm rows instead of copying each row out
            // of the view on the compute thread, and the prompt's first chunk stops paying a fault a page.
            // warm_block writes empty slots only, so it can never evict a row the current token needs; off,
            // the block does exactly what it did before, byte for byte.
            if (latency_armed) warm_block(rows.data(), rows.size());
        } else if (!warming) {
            // This set was already prefetched in one call at submit time; the worker only faults it.
            for (size_t i = a; i < b; ++i) touch_page(pf_pages[i]);
            touched = (uint64_t) (b - a);
        } else {
            warm_block(warm.data(), warm.size());   // copies the rows in; the faults happen on this thread
        }
        {
            std::lock_guard<std::mutex> lk(pf_m);
            if (tokens) {
                stats.prefault_pages += touched;   // the rows paths count on their caller
                stats.prefetch_calls += prefetched;
                if (have_first && stats.prefault_first_page == 0) stats.prefault_first_page = first_page;
                pf_tokens_done += (uint64_t) (b - a);
                if (pf_tok_outstanding > 0) --pf_tok_outstanding;
            } else if (warming) {
                if (pf_warm_outstanding > 0) --pf_warm_outstanding;
            } else if (pf_page_outstanding > 0) {
                --pf_page_outstanding;
            }
            pf_pages_seen += touched;
            const bool tok_drained = !pf_tok_on || (pf_tok_next >= pf_tokens.size() && pf_tok_outstanding == 0);
            const bool page_drained = pf_next >= pf_pages.size() && pf_page_outstanding == 0;
            const bool warm_drained = !pf_warm_on || (pf_warm_next >= pf_warm_rows.size() && pf_warm_outstanding == 0);
            if (tok_drained && page_drained && warm_drained && pf_log) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - pf_t0)
                                      .count();
                std::fprintf(stderr,
                             "hyper: qwen4exp: PLE prefault: %llu tokens, %llu pages touched, %.1f ms "
                             "pool wall\n",
                             (unsigned long long) pf_tokens_done, (unsigned long long) pf_pages_seen, ms);
                pf_log = false;
            }
        }
        pf_cv.notify_all();   // prefault_wait() may be watching the queues drain
    }
}

void PleTable::Impl::pf_stop() {
    {
        std::lock_guard<std::mutex> lk(pf_m);
        pf_quit = true;
    }
    pf_cv.notify_all();
    for (std::thread& th : pf_pool) th.join();
    pf_pool.clear();
    pf_pages.clear();
    pf_next = 0;
    pf_tokens.clear();
    pf_tok_next = 0;
    pf_tok_on = false;
    pf_tok_outstanding = 0;
    pf_page_outstanding = 0;
    pf_warm_rows.clear();
    pf_warm_rows.shrink_to_fit();
    pf_warm_next = 0;
    pf_warm_on = false;
    pf_warm_outstanding = 0;
}

/// Queues the OS reads for pages [begin, end) in as few calls as the platform allows, before the
/// copy touches them.  A cold mapped miss is a demand page fault at the device's latency; one
/// fault after another was 194.8 us a page (0.69 ms a token) on this rig.  Prefetching a gather's
/// pages turns that serial latency into one batch: the faults that follow find the reads in
/// flight or the pages resident.  The pages stay in the OS file cache and are still evictable;
/// nothing is copied into private RAM.  Never fails a gather: on an error the copy faults the
/// pages one at a time, exactly as before.
void PleTable::Impl::prefetch_pages(size_t begin, size_t end) {
    if (!prefetch || begin >= end || map_base == nullptr) return;
    // HYPER_PLE_PREFETCH_GUARD (2026-12-10): prevent crash when pages array is corrupted.
    if (begin >= pages.size()) return;
    if (end > pages.size()) end = pages.size();
#if defined(_WIN32)
    const PrefetchFn fn = prefetch_virtual_memory();
    if (fn == nullptr) return;
    std::vector<MemRange> ranges;
    ranges.reserve(end - begin);
    for (size_t k = begin; k < end;) {
        size_t j = k + 1;
        while (j < end && pages[j].page == pages[j - 1].page + 1) ++j;
        ranges.push_back({(void*) (map_base + (size_t) pages[k].page * kPlePageBytes),
                          (SIZE_T) ((j - k) * kPlePageBytes)});
        k = j;
    }
    // One call for the whole outstanding set: the OS starts every read now, instead of the old
    // 256-range slices that made a cold page wait for the previous slice's round trip.  Count and
    // flags take their documented slots; the old call passed the count as flags, which Windows
    // rejects, so the prefetch never ran.
    if (ranges.empty()) return;
    if (!fn(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0)) return;
    ++stats.prefetch_calls;
#else
    for (size_t k = begin; k < end;) {
        size_t j = k + 1;
        while (j < end && pages[j].page == pages[j - 1].page + 1) ++j;
        if (posix_madvise((void*) (map_base + (size_t) pages[k].page * kPlePageBytes),
                          (size_t) (j - k) * kPlePageBytes, POSIX_MADV_WILLNEED) == 0)
            ++stats.prefetch_calls;
        k = j;
    }
#endif
}

// D3 issue(): the mapped arm's only work is one batched prefetch over the pages the token's rows name.  It is
// a hint (PrefetchVirtualMemory / MADV_WILLNEED), never a copy: the pages stay in the OS file cache, are still
// evictable, and collect() is what memcpys the rows out.  Never fails; a gather reads whatever this missed.
void PleTable::Impl::prefetch_row_pages(const uint32_t* rows, size_t n) {
    if (!mapped || map_base == nullptr || rows == nullptr || n == 0) return;
    if (!prefetch) return;
    std::vector<uint64_t> pages;
    page_list(rows, n, pages);
    if (pages.empty()) return;
    std::vector<MemRange> ranges;
    stats.prefetch_calls += (uint64_t) prefetch_page_list(map_base, pages.data(), pages.size(), ranges);
}

// ------------------------------------------------------------------------------------------- prefault API
void PleTable::prefault(const uint32_t* rows, size_t n, int threads) {
    Impl& im = *impl_;
    if (!im.opened || !im.mapped || n == 0 || rows == nullptr) return;
    // A control arm for the prompt prefault, not a model change: off is the serial demand-fault path.
    const char* pf_env = std::getenv("HYPER_PLE_PREFAULT");
    if (pf_env != nullptr && pf_env[0] == '0') return;
    std::vector<uint64_t> pages;
    im.page_list(rows, n, pages);
    if (pages.empty()) return;
    {
        std::lock_guard<std::mutex> lk(im.pf_m);   // the token pool may count into the same struct
        im.stats.prefault_pages += (uint64_t) pages.size();
    }

    // A touch is the fault: it blocks until the OS has the page, and several threads block on several pages at
    // once, so the drive's queue stays full instead of one fault at a time on the caller.
    const int want = std::min<int>(threads, 8);
    const auto touch = [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) im.touch_page(pages[i]);
    };
    int live = 0;
    for (int t = 0; t < want; ++t)
        if (pages.size() >= (size_t) (t + 1) * 64) ++live;
    if (live <= 1) {
        touch(0, pages.size());
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve((size_t) live);
    for (int t = 0; t < live; ++t) {
        const size_t begin = pages.size() * (size_t) t / (size_t) live;
        const size_t end = pages.size() * (size_t) (t + 1) / (size_t) live;
        pool.emplace_back(touch, begin, end);
    }
    for (std::thread& th : pool) th.join();
}

void PleTable::prefault_async(const uint32_t* rows, size_t n) {
    Impl& im = *impl_;
    if (!im.opened || !im.mapped || n == 0 || rows == nullptr) return;
    const char* pf_env = std::getenv("HYPER_PLE_PREFAULT");
    if (pf_env != nullptr && pf_env[0] == '0') return;
    std::vector<uint64_t> pages;
    im.page_list(rows, n, pages);
    if (pages.empty()) return;
    std::vector<MemRange> ranges;
    const char* prof = std::getenv("HYPER_QWEN4_PROFILE");
    const bool profile = prof != nullptr && prof[0] != '\0' && !(prof[0] == '0' && prof[1] == '\0');
    std::lock_guard<std::mutex> lk(im.pf_m);
    // HYPER_PLE_PREFETCH_ADAPT, armed: for one decode token, recompute the depth from the reader's own
    // cache counters, skip a page that missed twice in a row, and issue at most depth pages.  The counters
    // read here are the previous window's, which is exactly the accuracy this token follows.  Advisory: the
    // gather reads whatever this leaves out, and disarmed it queues every page as before.
    if (im.ring.armed() && n <= (size_t) im.meta.n_head) {
        const int64_t now = im.ring.clock() + 1;
        im.ring.observe(im.stats.cache_hits, im.stats.cache_misses, (int) pages.size(), now);
        if (!im.ring.wants()) return;
        std::vector<uint64_t> kept;
        kept.reserve(pages.size());
        for (uint64_t page : pages) {
            if ((int) kept.size() >= im.ring.depth()) break;
            if (!im.ring.admit(page)) continue;
            kept.push_back(page);
            im.ring.note_page(page, false);   // predicted miss; two in a row makes the page cold
        }
        pages.swap(kept);
        if (pages.empty()) return;
    }
    // One platform prefetch for the whole outstanding unique-page set, issued before the pool is told:
    // the gather finds the reads already in flight instead of paying a demand fault a page.  Linux runs
    // the same pass as one MADV_WILLNEED a contiguous run.
    im.stats.prefetch_calls +=
        (uint64_t) prefetch_page_list(im.map_base, pages.data(), pages.size(), ranges);
    if (im.pf_next >= im.pf_pages.size() && im.pf_page_outstanding == 0) {   // nothing in flight: fresh queue
        im.pf_pages.clear();
        im.pf_next = 0;
        im.pf_page_outstanding = 0;
        im.pf_pages_seen = 0;
        im.pf_tokens_done = 0;
        if (profile) {
            im.pf_t0 = std::chrono::steady_clock::now();
            im.pf_log = true;
        }
    }
    im.stats.prefault_pages += (uint64_t) pages.size();
    im.pf_pages.insert(im.pf_pages.end(), pages.begin(), pages.end());
    if (im.pf_pool.empty()) {
        im.pf_quit = false;   // a close() on a previous open left it set
        const unsigned hw = std::thread::hardware_concurrency();
        const int t = std::min(8, std::max(2, (int) hw / 2));
        for (int i = 0; i < t; ++i) im.pf_pool.emplace_back([&im] { im.pf_worker(); });
    }
    im.pf_cv.notify_all();
}

void PleTable::prefault_tokens_async(const int32_t* tokens, size_t n) {
    Impl& im = *impl_;
    if (!im.opened || !im.mapped || n == 0 || tokens == nullptr) return;
    const char* pf_env = std::getenv("HYPER_PLE_PREFAULT");
    if (pf_env != nullptr && pf_env[0] == '0') return;
    const char* prof = std::getenv("HYPER_QWEN4_PROFILE");
    const bool profile = prof != nullptr && prof[0] != '\0' && !(prof[0] == '0' && prof[1] == '\0');
    std::vector<MemRange> ranges;
    std::lock_guard<std::mutex> lk(im.pf_m);
    const bool idle =
        !im.pf_tok_on || (im.pf_tok_next >= im.pf_tokens.size() && im.pf_tok_outstanding == 0);
    if (idle) {   // nothing in flight: a fresh token queue, so the pool starts at the first batch
        im.pf_tokens.clear();
        im.pf_tok_next = 0;
        im.pf_tok_outstanding = 0;
        im.pf_tokens_done = 0;
        im.pf_pages_seen = 0;
        im.stats.prefault_first_page = 0;
        if (profile) {
            im.pf_t0 = std::chrono::steady_clock::now();
            im.pf_log = true;
        }
    }
    im.pf_tokens.insert(im.pf_tokens.end(), tokens, tokens + n);
    im.pf_tok_on = true;
    im.stats.prefault_tokens += (uint64_t) n;
    if (im.pf_pool.empty()) {
        im.pf_quit = false;
        const unsigned hw = std::thread::hardware_concurrency();
        const int t = std::min(8, std::max(2, (int) hw / 2));
        for (int i = 0; i < t; ++i) im.pf_pool.emplace_back([&im] { im.pf_worker(); });
    }
    // Start the next unprocessed chunk's reads before returning: hash it here in the pool's own order
    // and issue one batched prefetch, so the first chunk's pages are in flight before the caller hands
    // the layer loop its first token.  The pool still hashes and touches the same tokens; the duplicate
    // hash is a few microseconds and keeps one order for both paths.
    {
        const size_t begin = im.pf_tok_next;
        const size_t end = std::min(im.pf_tokens.size(), begin + (size_t) kPleChunkRows);
        if (end > begin) {
            const int nhead = im.meta.n_head;
            std::vector<uint32_t> rows((end - begin) * (size_t) nhead);
            for (size_t i = 0; i < end - begin; ++i) {
                const size_t t = begin + i;
                const int32_t tok = im.pf_tokens[t];
                const int32_t p1 = t >= 1 ? im.pf_tokens[t - 1] : -1;
                const int32_t p2 = t >= 2 ? im.pf_tokens[t - 2] : -1;
                ple_rows_for_context(im.meta, tok, p1, p2, rows.data() + i * (size_t) nhead);
            }
            std::vector<uint64_t> pages;
            im.page_list(rows.data(), rows.size(), pages);
            if (!pages.empty())
                im.stats.prefetch_calls +=
                    (uint64_t) prefetch_page_list(im.map_base, pages.data(), pages.size(), ranges);
        }
    }
    im.pf_cv.notify_all();
}

void PleTable::prefault_wait() {
    Impl& im = *impl_;
    std::unique_lock<std::mutex> lk(im.pf_m);
    im.pf_cv.wait(lk, [&] {
        const bool tok_done =
            !im.pf_tok_on || (im.pf_tok_next >= im.pf_tokens.size() && im.pf_tok_outstanding == 0);
        const bool page_done = im.pf_next >= im.pf_pages.size() && im.pf_page_outstanding == 0;
        const bool warm_done =
            !im.pf_warm_on || (im.pf_warm_next >= im.pf_warm_rows.size() && im.pf_warm_outstanding == 0);
        return tok_done && page_done && warm_done;
    });
}

// ------------------------------------------------------------------------------------------- row warm
// prefault_async() warms PAGES; the row cache was filled only by the gather itself, and the first gather of
// a decode token runs on the compute thread at layer 1.  These two functions warm the ROWS on the pool, so
// that gather is a hit.  Admission is the 8-way row cache's own shape: a row goes into an empty slot of its
// set, and a set with no empty slot is left untouched.  No eviction, no lock on the gather's path, and the
// key is published after the bytes, so a concurrent cache_get either misses (the old, correct answer) or
// finds the complete row.
bool PleTable::Impl::warm_put(uint32_t row, const uint8_t* src) {
    if (nsets == 0) return false;
    // Pool workers warm token slices concurrently: claim, copy and publish under pf_m, so two rows
    // of one set cannot claim the same empty way.  Callers hold no lock: pf_worker warms outside pf_m.
    std::lock_guard<std::mutex> lk(pf_m);
    const size_t set = set_of(row);
    const size_t base = set * kCacheWays;
    for (int w = 0; w < kCacheWays; ++w)
        if (keys[base + (size_t) w] == row) return false;   // already warm: nothing to do
    for (int w = 0; w < kCacheWays; ++w) {
        if (keys[base + (size_t) w] != kEmptyKey) continue;
        std::memcpy(raw.data() + (base + (size_t) w) * (size_t) stride(), src, (size_t) stride());
        std::atomic_thread_fence(std::memory_order_release);
        keys[base + (size_t) w] = row;   // published last: whoever sees the key finds the row's bytes
        return true;
    }
    return false;   // the set is full: never evict a row the current token may be about to read
}

bool PleTable::Impl::warm_block(const uint32_t* rows, size_t n) {
    if (!opened || !mapped || map_base == nullptr || nsets == 0 || rows == nullptr || n == 0) return false;
    const int64_t st = stride(), r0 = row0();
    if (st <= 0 || st > (int64_t) kPleMaxRowBytes) return false;
    uint8_t buf[kPleMaxRowBytes];
    bool any = false;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t row = rows[i];
        if (row >= (uint32_t) meta.rows) continue;   // the gather zeroes it; there is nothing to read
        // One unaligned copy from the view: memcpy takes the byte count, so a row that straddles a page
        // boundary is fine.  The fault, if the page is still cold, happens here, on the pool thread.
        std::memcpy(buf, map_base + (size_t) (r0 + (int64_t) row * st), (size_t) st);
        any = warm_put(row, buf) || any;
    }
    return any;
}

void PleTable::warm_rows_async(const uint32_t* rows, size_t n) {
    Impl& im = *impl_;
    if (!im.opened || !im.mapped || im.nsets == 0 || rows == nullptr || n == 0) return;
    // The control arm is read per call, like the page prefetch's: HYPER_PLE_WARM_ROWS=0 is exactly today's
    // behaviour, and a table opened with the page prefetch off keeps its rows cold too.
    const char* arm = std::getenv("HYPER_PLE_WARM_ROWS");
    if (arm != nullptr && arm[0] == '0') return;
    const char* pf_env = std::getenv("HYPER_PLE_PREFAULT");
    if (pf_env != nullptr && pf_env[0] == '0') return;
    // A decode token names at most 64 rows; a prompt chunk names kPleChunkRows tokens' worth, and warming
    // only its first 64 would leave the chunk's copy on the compute thread.  The bound is that chunk's own
    // row list, so the queue stays bounded and a prompt call is never truncated mid-chunk.
    const size_t chunk_rows = (size_t) kPleChunkRows * (size_t) kPleMaxHeads;
    if (n > chunk_rows) n = chunk_rows;
    std::lock_guard<std::mutex> lk(im.pf_m);
    const bool idle = !im.pf_warm_on ||
                      (im.pf_warm_next >= im.pf_warm_rows.size() && im.pf_warm_outstanding == 0);
    if (idle) {   // nothing in flight: a fresh queue, so the vector never grows across a request
        im.pf_warm_rows.clear();
        im.pf_warm_next = 0;
        im.pf_warm_outstanding = 0;
    }
    if (im.pf_warm_rows.size() > chunk_rows) return;   // bounded: a pool that never catches up drops the newest
    im.pf_warm_rows.insert(im.pf_warm_rows.end(), rows, rows + n);
    im.pf_warm_on = true;
    if (im.pf_pool.empty()) {
        im.pf_quit = false;
        const unsigned hw = std::thread::hardware_concurrency();
        const int t = std::min(8, std::max(2, (int) hw / 2));
        for (int i = 0; i < t; ++i) im.pf_pool.emplace_back([&im] { im.pf_worker(); });
    }
    im.pf_cv.notify_all();
}

void PleTable::note_remaining(int64_t n) {
    impl_->ring.note_remaining(n);
}

}  // namespace hyper::qwen4
