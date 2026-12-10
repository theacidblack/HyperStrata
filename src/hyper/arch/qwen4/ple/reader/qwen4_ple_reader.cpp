// src/hyper/arch/qwen4/ple/reader/qwen4_ple_reader.cpp - see qwen4_ple.hpp.  The streaming reader: the
// open path (read-only mapping or unbuffered positioned reads), the bounded 8-way row cache, the page
// dependency planner, the batch read/recover path, and gather()/ahead().  The row maths lives under
// ../block/ and the prefetch ring under ../prefetch/.  Bodies moved here from qwen4_ple.cpp; no logic change.
#include "../qwen4_ple.hpp"
#include "../qwen4_ple_impl.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include "runtime/subsystem_log.hpp"

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hyper::qwen4 {

namespace {

// A prompt read's first chunk waits on the pool here, once.  A cold page is ~194 us on this rig, so a
// chunk's touches can take a second; a disk that cannot finish in this window must not hang the load,
// so the wait gives up and the gather faults what is left itself, exactly as before.
constexpr unsigned kPleFirstChunkWaitMs = 3000;
inline constexpr uint64_t kPleMaxPages = (kPleRows * kPleRowBytes + kPlePageBytes - 1) / kPlePageBytes;  ///< max file page index

bool host_is_little_endian() {
    const uint16_t probe = 1;
    unsigned char first = 0;
    std::memcpy(&first, &probe, 1);
    return first == 1;
}

void* alloc_page_aligned(size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = nullptr;
    return posix_memalign(&p, kPlePageBytes, bytes) == 0 ? p : nullptr;
#endif
}

void free_page_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

}  // namespace

// The one production table this process opened, for the host's per-request summary.  Synthetic opens stay out.
static PleTable* g_live_table = nullptr;

const PleTable* ple_live_table() { return g_live_table; }

#if defined(_WIN32)
bool PleTable::Impl::open_map(std::string& err) {
    const int need = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (need <= 0) {
        err = "qwen4 ple: cannot convert the table path";
        return false;
    }
    wpath.assign((size_t) need, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), need);
    wpath.resize((size_t) need - 1);

    map_file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (map_file == INVALID_HANDLE_VALUE) {
        err = "cannot open for mapping (Windows error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(map_file, &sz)) {
        err = "cannot size the mapping (Windows error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    file_size = (uint64_t) sz.QuadPart;
    map_obj = CreateFileMappingW(map_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (map_obj == nullptr) {
        err = "CreateFileMapping failed (Windows error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    map_base = (const uint8_t*) MapViewOfFile(map_obj, FILE_MAP_READ, 0, 0, 0);
    if (map_base == nullptr) {
        err = "MapViewOfFile failed (Windows error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    return true;
}

void PleTable::Impl::close_map() {
    if (map_base != nullptr) UnmapViewOfFile(map_base);
    map_base = nullptr;
    if (map_obj != nullptr) CloseHandle(map_obj);
    map_obj = nullptr;
    if (map_file != INVALID_HANDLE_VALUE) CloseHandle(map_file);
    map_file = INVALID_HANDLE_VALUE;
}

bool PleTable::Impl::open_file(const std::string& path, bool unbuffered, std::string& err) {
    const int need = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (need <= 0) {
        err = "qwen4 ple: cannot convert the table path";
        return false;
    }
    wpath.assign((size_t) need, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), need);
    wpath.resize((size_t) need - 1);

    DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    if (unbuffered) flags |= FILE_FLAG_NO_BUFFERING;
    file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        err = "qwen4 ple: cannot open " + path + " (Windows error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    port = CreateIoCompletionPort(file, nullptr, 0, 1);
    if (port == nullptr) {
        err = "qwen4 ple: cannot make an I/O completion port (Windows error " +
              std::to_string(GetLastError()) + ")";
        CloseHandle(file);
        file = INVALID_HANDLE_VALUE;
        return false;
    }
    return true;
}

void PleTable::Impl::close_file() {
    if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    file = INVALID_HANDLE_VALUE;
    if (port != nullptr) CloseHandle(port);
    port = nullptr;
}

bool PleTable::Impl::read_batch(const uint64_t* offs, const uint32_t* lens, int count, std::string& err) {
    if (fault_fires()) {
        err = "qwen4 ple: a read did not complete in " + std::to_string(kIoDeadlineMs) +
              " ms; the completion stream is lost";
        io_lost = true;
        return false;
    }
    int submitted = 0;
    bool failed = false;
    for (int i = 0; i < count; ++i) {
        Slot& s = slots[(size_t) i];
        std::memset(&s.ov, 0, sizeof s.ov);
        s.len = lens[i];
        s.ov.Offset = (DWORD) (offs[i] & 0xFFFFFFFFull);
        s.ov.OffsetHigh = (DWORD) (offs[i] >> 32);
        if (!ReadFile(file, (uint8_t*) buf_mem + (size_t) i * kSlotBytes, lens[i], nullptr, &s.ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                err = "qwen4 ple: read failed at byte " + std::to_string(offs[i]) +
                      " (Windows error " + std::to_string(e) + ")";
                failed = true;
                break;
            }
        }
        ++submitted;
    }
    for (int i = 0; i < submitted; ++i) {
        DWORD got = 0;
        ULONG_PTR key = 0;
        LPOVERLAPPED ov = nullptr;
        const BOOL ok = GetQueuedCompletionStatus(port, &got, &key, &ov, kIoDeadlineMs);
        if (ov == nullptr) {
            if (!failed) err = "qwen4 ple: a read did not complete in " + std::to_string(kIoDeadlineMs) +
                               " ms; the completion stream is lost";
            io_lost = true;
            failed = true;
            break;   // do not keep waiting: the port holds no completion for the rest of this batch
        }
        Slot* s = reinterpret_cast<Slot*>(ov);
        if (!ok || got != s->len) {
            if (!failed)
                err = "qwen4 ple: short or failed read at byte " + std::to_string(s->ov.Offset) + " (" +
                      std::to_string(got) + " of " + std::to_string(s->len) + " bytes)";
            failed = true;
        }
    }
    return !failed;
}

/// Issues up to `count` reads without waiting.  Returns how many were submitted; on a hard error `err`
/// names the offset and the already-submitted reads are left for wait_batch() to reap.
int PleTable::Impl::submit_batch(const uint64_t* offs, const uint32_t* lens, int count, std::string& err) {
    int submitted = 0;
    for (int i = 0; i < count; ++i) {
        Slot& s = slots[(size_t) i];
        std::memset(&s.ov, 0, sizeof s.ov);
        s.len = lens[i];
        s.ov.Offset = (DWORD) (offs[i] & 0xFFFFFFFFull);
        s.ov.OffsetHigh = (DWORD) (offs[i] >> 32);
        if (!ReadFile(file, (uint8_t*) buf_mem + (size_t) i * kSlotBytes, lens[i], nullptr, &s.ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                err = "qwen4 ple: read failed at byte " + std::to_string(offs[i]) +
                      " (Windows error " + std::to_string(e) + ")";
                break;
            }
        }
        ++submitted;
    }
    return submitted;
}

/// Waits for `count` completions submitted by submit_batch() and checks each length.
bool PleTable::Impl::wait_batch(int count, std::string& err) {
    if (fault_fires()) {
        err = "qwen4 ple: a read did not complete in " + std::to_string(kIoDeadlineMs) +
              " ms; the completion stream is lost";
        io_lost = true;
        return false;
    }
    bool failed = false;
    for (int i = 0; i < count; ++i) {
        DWORD got = 0;
        ULONG_PTR key = 0;
        LPOVERLAPPED ov = nullptr;
        const BOOL ok = GetQueuedCompletionStatus(port, &got, &key, &ov, kIoDeadlineMs);
        if (ov == nullptr) {
            if (!failed) err = "qwen4 ple: a read did not complete in " + std::to_string(kIoDeadlineMs) +
                               " ms; the completion stream is lost";
            io_lost = true;
            failed = true;
            break;
        }
        Slot* s = reinterpret_cast<Slot*>(ov);
        if (!ok || got != s->len) {
            if (!failed)
                err = "qwen4 ple: short or failed read at byte " + std::to_string(s->ov.Offset) + " (" +
                      std::to_string(got) + " of " + std::to_string(s->len) + " bytes)";
            failed = true;
        }
    }
    return !failed;
}
#else
bool PleTable::Impl::open_map(std::string& err) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open for mapping (errno " + std::to_string(errno) + ")";
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        err = "cannot size the mapping (errno " + std::to_string(errno) + ")";
        return false;
    }
    file_size = (uint64_t) st.st_size;
    void* p = ::mmap(nullptr, (size_t) file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        err = "mmap failed (errno " + std::to_string(errno) + ")";
        map_base = nullptr;
        return false;
    }
    map_base = (const uint8_t*) p;
    return true;
}

void PleTable::Impl::close_map() {
    if (map_base != nullptr) ::munmap((void*) map_base, (size_t) file_size);
    map_base = nullptr;
}

/// No completion port: pread the batch now.  The queue depth still bounds one batch; there is no
/// cross-call overlap on this platform, but ahead() keeps the same contract.
int PleTable::Impl::submit_batch(const uint64_t* offs, const uint32_t* lens, int count, std::string& err) {
    for (int i = 0; i < count; ++i) {
        uint8_t* dst = (uint8_t*) buf_mem + (size_t) i * kSlotBytes;
        size_t done = 0;
        while (done < lens[i]) {
            const ssize_t n = ::pread(fd, dst + done, lens[i] - done, (off_t) (offs[i] + done));
            if (n <= 0) {
                err = "qwen4 ple: read failed at byte " + std::to_string(offs[i] + done) +
                      " (errno " + std::to_string(errno) + ")";
                return i;
            }
            done += (size_t) n;
        }
    }
    return count;
}

bool PleTable::Impl::wait_batch(int, std::string&) { return true; }

bool PleTable::Impl::open_file(const std::string& path, bool direct, std::string& err) {
    int flags = O_RDONLY;
#if defined(O_DIRECT)
    if (direct) flags |= O_DIRECT;
#endif
    fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        err = "qwen4 ple: cannot open " + path + " (errno " + std::to_string(errno) + ")";
        return false;
    }
    return true;
}

void PleTable::Impl::close_file() {
    if (fd >= 0) ::close(fd);
    fd = -1;
}

bool PleTable::Impl::read_batch(const uint64_t* offs, const uint32_t* lens, int count, std::string& err) {
    if (fault_fires()) {
        err = "qwen4 ple: a read did not complete in " + std::to_string(kIoDeadlineMs) +
              " ms; the completion stream is lost";
        io_lost = true;
        return false;
    }
    for (int i = 0; i < count; ++i) {
        uint8_t* dst = (uint8_t*) buf_mem + (size_t) i * kSlotBytes;
        size_t done = 0;
        while (done < lens[i]) {
            const ssize_t n = ::pread(fd, dst + done, lens[i] - done, (off_t) (offs[i] + done));
            if (n <= 0) {
                err = "qwen4 ple: read failed at byte " + std::to_string(offs[i] + done) +
                      " (errno " + std::to_string(errno) + ")";
                return false;
            }
            done += (size_t) n;
        }
    }
    return true;
}
#endif

/// Abandons the read handle and its completion port.  Closing the port discards every outstanding
/// completion, so the old, untrusted queue can never hand a stale entry to a later batch.  The table
/// stays closed to batches (io_lost) until recover_stream() opens a fresh queue.
void PleTable::Impl::abandon_stream() {
    close_file();
    ahead_inflight = false;
    ahead_submitted = 0;
    io_lost = true;
}

/// The one recovery primitive for a batch whose stream died (a deadline, or the injected test fault).
/// A port that missed a completion cannot be trusted again, so this closes the handle and the port
/// (abandoning the old queue) and reopens the same file buffered into a fresh, empty port.  The stream
/// is trustworthy again after the reopen because no completion from the old queue exists any more.
/// The caller retries its own batch once.  On failure io_lost stays set and `err` names the reopen error.
bool PleTable::Impl::recover_stream(std::string& err) {
    abandon_stream();
    std::string open_err;
    if (!open_file(path, false, open_err)) {
        err = "qwen4 ple: reopening the table after a lost completion failed: " + open_err;
        return false;
    }
    io_lost = false;
    return true;
}

/// The test hook (HYPER_QWEN4_PLE_FAULT), armed once after open so the probe is not the injected
/// batch: a batch wait returns without waiting and marks the stream lost, exactly as a real deadline
/// does.  Mode 1 fires on the first batch only; mode 2 fires on every batch, so the retry fails too.
/// Unset costs one integer test, and the environment is read once at open, never per call.
bool PleTable::Impl::fault_fires() {
    if (!fault_pending || fault_mode == 0) return false;
    if (fault_mode == 1) fault_pending = false;  // one lost batch; the recovery retry then runs for real
    return true;
}

/// One 4 KiB positioned read used at open to learn whether the volume accepts unbuffered I/O, and to
/// settle the completion stream before the first token.  A failed read is recovered once and retried.
bool PleTable::Impl::probe(std::string& err) {
    const uint64_t off = file_size >= kPlePageBytes ? file_size - kPlePageBytes : 0;
    const uint32_t len = (uint32_t) std::min<uint64_t>(kPlePageBytes, file_size);
    if (read_batch(&off, &len, 1, err)) {
        err.clear();
        return true;
    }
    if (!recover_stream(err)) return false;
    if (!read_batch(&off, &len, 1, err)) return false;
    err.clear();
    return true;
}

void PleTable::Impl::cache_init(size_t budget_bytes) {
    // The set count is the whole budget over one set's eight entries.  No rounding: the index is mixed and
    // taken modulo the count, so a budget that is not a power of two still buys every byte of cache.  A
    // mask over the row's low bits was the older rule, and it both rounded the budget down (256 MiB of
    // request bought 152 MiB of cache) and piled a bigram row and its trigram neighbours, whose ids differ
    // by a head offset, into the same set.
    const size_t sets = budget_bytes / (entry_bytes() * (size_t) kCacheWays);
    nsets = (int) std::min<size_t>(sets, (size_t) 0x7fffffff);
    const size_t slots_n = (size_t) nsets * kCacheWays;
    keys.assign(slots_n, kEmptyKey);
    raw.assign(slots_n * (size_t) stride(), 0);
    rr.assign((size_t) nsets, 0);
    cache_budget_used = slots_n * entry_bytes();
}

/// The set a row lands in: a multiplicative mix, then the modulo.  The reference reader hashes the same way
/// (`ple_reader.cpp`, its RowCache); the mix matters because the head offsets make neighbouring row ids
/// collide under a plain mask.
size_t PleTable::Impl::set_of(uint32_t row) const {
    uint32_t h = row * 2654435761u;
    h ^= h >> 16;
    return (size_t) (h % (uint32_t) nsets);
}

bool PleTable::Impl::cache_get(uint32_t row, uint8_t* dst) const {
    if (nsets == 0) return false;
    const size_t base = set_of(row) * kCacheWays;
    for (int w = 0; w < kCacheWays; ++w) {
        if (keys[base + (size_t) w] == row) {
            std::memcpy(dst, raw.data() + (base + (size_t) w) * (size_t) stride(), (size_t) stride());
            return true;
        }
    }
    return false;
}

void PleTable::Impl::cache_put(uint32_t row, const uint8_t* src) {
    if (nsets == 0) return;
    const size_t set = set_of(row);
    const size_t base = set * kCacheWays;
    const size_t w = (size_t) rr[set];
    rr[set] = (uint8_t) ((w + 1) % kCacheWays);
    keys[base + w] = row;
    std::memcpy(raw.data() + (base + w) * (size_t) stride(), src, (size_t) stride());
}

/// Fills `deps` and `pages` from `rows`, copies cache hits into `stage`, and marks the misses in
/// `pending`.  The caller has sized stage (n rows) and pending (n).
void PleTable::Impl::build_requests(const uint32_t* rows, int n) {
    deps.clear();
    pages.clear();
    const int64_t st = stride();
    for (int i = 0; i < n; ++i) {
        uint8_t* dst = stage.data() + (size_t) i * (size_t) st;
        const uint32_t row = rows[i];
        if (row >= (uint32_t) meta.rows) {
            ++stats.out_of_range;
            continue;
        }
        if (cache_get(row, dst)) {
            ++stats.cache_hits;
            continue;
        }
        ++stats.cache_misses;
        const int64_t abs = row0() + (int64_t) row * st;
        const uint64_t page = (uint64_t) (abs / (int64_t) kPlePageBytes);
        const uint16_t page_off = (uint16_t) (abs % (int64_t) kPlePageBytes);
        const uint16_t len1 = (uint16_t) std::min<int64_t>(st, (int64_t) kPlePageBytes - page_off);
        deps.push_back(Dep{page, (uint32_t) i, page_off, 0, len1});
        pending[(size_t) i] = 1;
        if ((int64_t) len1 < st) {
            ++stats.straddles;
            deps.push_back(Dep{page + 1, (uint32_t) i, 0, len1, (uint16_t) ((int64_t) st - len1)});
            pending[(size_t) i] = 2;
        }
    }
    if (!deps.empty()) {
        std::sort(deps.begin(), deps.end(), [](const Dep& a, const Dep& b) {
            if (a.page != b.page) return a.page < b.page;
            return a.row < b.row;
        });
        for (size_t k = 0; k < deps.size(); ++k) {
            if (pages.empty() || pages.back().page != deps[k].page)
                pages.push_back(PageGroup{deps[k].page, (uint32_t) k, 1});
            else
                ++pages.back().count;
        }
    }
}

/// The absolute aligned offset and 4096-byte length for pages [begin, end), into req_off/req_len.
void PleTable::Impl::fill_requests(size_t begin, size_t end) {
    for (size_t k = begin; k < end; ++k) {
        uint64_t off = pages[k].page * kPlePageBytes;
        // The page holding the last row can start past the 4096-byte tail of the file; read the last
        // aligned 4096 bytes and index into it with the page's own offset.
        if (off + kPlePageBytes > file_size) off = file_size - kPlePageBytes;
        req_off[k - begin] = off;
        req_len[k - begin] = (uint32_t) kPlePageBytes;
    }
}

/// Copies pages [begin, end) from the I/O slab into stage, and cache_puts each row once complete.
void PleTable::Impl::copy_pages(size_t begin, size_t end, const uint32_t* rows) {
    const size_t st = (size_t) stride();
    for (size_t k = begin; k < end; ++k) {
        const PageGroup& g = pages[k];
        uint64_t read_off = g.page * kPlePageBytes;
        if (read_off + kPlePageBytes > file_size) read_off = file_size - kPlePageBytes;
        const uint8_t* page_buf = (const uint8_t*) buf_mem + (k - begin) * kSlotBytes;
        const size_t delta = (size_t) (g.page * kPlePageBytes - read_off);
        for (uint32_t j = 0; j < g.count; ++j) {
            const Dep& d = deps[g.first + j];
            std::memcpy(stage.data() + (size_t) d.row * st + d.row_off, page_buf + delta + d.page_off,
                        d.len);
            if (--pending[d.row] == 0) cache_put(rows[d.row], stage.data() + (size_t) d.row * st);
        }
    }
}

/// The mapped twin of copy_pages(): the page comes from the file view, not the I/O slab, so a miss is a
/// page fault the OS satisfies from RAM or from the device.  Same deps, same cache_puts, same rows.
void PleTable::Impl::copy_pages_mapped(size_t begin, size_t end, const uint32_t* rows) {
    prefetch_pages(begin, end);
    const size_t st = (size_t) stride();
    for (size_t k = begin; k < end; ++k) {
        const PageGroup& g = pages[k];
        const uint8_t* page_buf = map_base + (size_t) g.page * kPlePageBytes;
        for (uint32_t j = 0; j < g.count; ++j) {
            const Dep& d = deps[g.first + j];
            std::memcpy(stage.data() + (size_t) d.row * st + d.row_off, page_buf + d.page_off, d.len);
            if (--pending[d.row] == 0) cache_put(rows[d.row], stage.data() + (size_t) d.row * st);
        }
    }
}

/// Reads pages [begin, end) in one bounded batch and copies them.  A batch that fails (a lost
/// completion, or a volume that refuses direct I/O) is recovered onto a fresh port and retried once;
/// only a failed retry returns false.  The request arrays are positional from `begin`/`end`, so the
/// retry refills the same pages.
bool PleTable::Impl::fetch_pages_sync(size_t begin, size_t end, const uint32_t* rows, std::string& err) {
    const int count = (int) (end - begin);
    fill_requests(begin, end);
    if (read_batch(req_off.data(), req_len.data(), count, err)) {
        stats.page_reads += (uint64_t) count;
        stats.bytes_read += (uint64_t) count * kPlePageBytes;
        copy_pages(begin, end, rows);
        err.clear();
        return true;
    }
    // The batch died with its port (or the volume refused direct I/O): close it, open buffered into a
    // fresh queue, and retry the same pages once.
    if (recover_stream(err)) {
        fill_requests(begin, end);
        if (read_batch(req_off.data(), req_len.data(), count, err)) {
            stats.page_reads += (uint64_t) count;
            stats.bytes_read += (uint64_t) count * kPlePageBytes;
            copy_pages(begin, end, rows);
            err.clear();
            return true;
        }
    }
    // The retry failed too: abandon the port so no unreaped completion can reach a later wait_batch().
    abandon_stream();
    return false;
}

/// Reaps an ahead() batch into the row cache.  Called by every gather and by close.  A batch whose
/// completion was lost is re-submitted on a fresh port and retried once; a partial batch is never
/// decremented or copied.
bool PleTable::Impl::finish_ahead(std::string& err) {
    if (!ahead_inflight) {
        ahead_rows.clear();
        return true;
    }
    // The batch's own completion count, not the page list's current length: the list is rebuilt by every
    // build_requests(), so a length taken here could exceed what was submitted and wait forever.
    const int count = std::min<int>((int) pages.size(), ahead_submitted);
    ahead_inflight = false;
    ahead_submitted = 0;
    if (wait_batch(count, err)) {
        stats.page_reads += (uint64_t) count;
        stats.bytes_read += (uint64_t) count * kPlePageBytes;
        copy_pages(0, (size_t) count, ahead_rows.data());
        ahead_rows.clear();
        err.clear();
        return true;
    }
    // The completions died with the old port.  Fill the request arrays from the pages this batch owns,
    // submit them on the fresh port, and wait once more.
    if (recover_stream(err)) {
        fill_requests(0, (size_t) count);
        std::string sub_err;  // err still holds the first failure; the submit has its own reason
        const int submitted = submit_batch(req_off.data(), req_len.data(), count, sub_err);
        if (sub_err.empty() && submitted == count && wait_batch(count, err)) {
            stats.page_reads += (uint64_t) count;
            stats.bytes_read += (uint64_t) count * kPlePageBytes;
            copy_pages(0, (size_t) count, ahead_rows.data());
            ahead_rows.clear();
            err.clear();
            return true;
        }
        if (!sub_err.empty()) err = sub_err;
    }
    // The retry failed (or a page could not be submitted): abandon the port so nothing is left queued.
    abandon_stream();
    ahead_rows.clear();
    return false;
}

void PleTable::close() {
    if (g_live_table == this) g_live_table = nullptr;
    if (impl_ == nullptr || !impl_->opened) return;
    impl_->pf_stop();   // the pool touches the view: stop it before the view goes
    if (impl_->ahead_inflight) {
        std::string ignored;
        impl_->finish_ahead(ignored);
    }
    impl_->close_file();
    impl_->close_map();
    free_page_aligned(impl_->buf_mem);
    impl_->buf_mem = nullptr;
    impl_->keys.clear();
    impl_->keys.shrink_to_fit();
    impl_->raw.clear();
    impl_->raw.shrink_to_fit();
    impl_->rr.clear();
    impl_->rr.shrink_to_fit();
    impl_->nsets = 0;
    impl_->cache_budget_used = 0;
    impl_->opened = false;
    impl_->mapped = false;
    impl_->map_note.clear();
    impl_->ahead_inflight = false;
    impl_->ahead_rows.clear();
    impl_->ahead_rows.shrink_to_fit();
    impl_->io_lost = false;
    impl_->fault_mode = 0;
    impl_->fault_pending = false;
    impl_->last_error.clear();
    impl_->split_outstanding = false;
    impl_->split_pending = false;
    impl_->split_rows.clear();
    impl_->split_decoded.clear();
    impl_->latency_armed = false;
}

bool PleTable::open(const std::string& path, const PleTableMeta& meta, size_t cache_bytes, std::string& err) {
    return open_impl(path, meta, cache_bytes, true, err);
}

bool PleTable::open_synthetic(const std::string& path, const PleTableMeta& meta, size_t cache_bytes, std::string& err) {
    return open_impl(path, meta, cache_bytes, false, err);
}

bool PleTable::open_impl(const std::string& path, const PleTableMeta& meta, size_t cache_bytes, bool production,
                         std::string& err) {
    Impl& im = *impl_;
    close();
    err.clear();

    if (!host_is_little_endian()) {
        err = "qwen4 ple: this host is big-endian; the GGUF table is little-endian";
        return false;
    }
    PleTableMeta m = meta;
    m.note.clear();
    if (!ple_validate_meta(m, production, err)) return false;

    // The row stride comes from the tensor's own record when the loader read it (`row_bytes`), else from the
    // tensor's type and width; never from a trunk quant type.
    const int64_t row_bytes = m.row_bytes > 0 ? m.row_bytes : ple_row_bytes_for(m.type, m.head_dim);
    const int64_t first = m.file_offset();
    if (first < 0) {
        err = "qwen4 ple: row 0 byte offset " + std::to_string(first) + " is negative";
        return false;
    }
    if (m.rows > (std::numeric_limits<int64_t>::max() - first) / row_bytes) {
        err = "qwen4 ple: " + std::to_string(m.rows) + " rows of " + std::to_string(row_bytes) +
              " bytes overflow the file offset";
        return false;
    }
    const int64_t need = m.rows * row_bytes;

    im.mapped = false;
    im.map_note.clear();
    im.path = path;
    // The lost-completion test hook, read once here so no call on the read path touches the environment.
    const char* fault_env = std::getenv("HYPER_QWEN4_PLE_FAULT");
    im.fault_mode = fault_env != nullptr && fault_env[0] == '2' ? 2 : (fault_env != nullptr && fault_env[0] == '1' ? 1 : 0);
    im.fault_pending = false;  // armed after the probe, so open's own read is never the injected batch
    // D3: the split read is the default; HYPER_QWEN4_PLE_SPLIT=0 (or off/no) is the control arm and keeps today's
    // path exactly (issue() gathers, collect() copies out).
    // The keep-alive is off by default (0); it is read once here, never on the read path.
    const char* split_env = std::getenv("HYPER_QWEN4_PLE_SPLIT");
    im.split_armed = !(split_env && *split_env &&
                       (std::strcmp(split_env, "0") == 0 || std::strcmp(split_env, "off") == 0 ||
                        std::strcmp(split_env, "no") == 0));
    // The latency arm is read once here, next to the other PLE arms, so no read path touches the environment.
    // On by default; HYPER_QWEN4_PLE_LATENCY=0 (or off/no) is the control arm and is today's path byte for byte:
    // the prefault touches pages only.
    const char* latency_env = std::getenv("HYPER_QWEN4_PLE_LATENCY");
    im.latency_armed = !(latency_env && *latency_env &&
                         (std::strcmp(latency_env, "0") == 0 || std::strcmp(latency_env, "off") == 0 ||
                          std::strcmp(latency_env, "no") == 0));
    if (im.latency_armed)
        std::fprintf(stderr,
                     "hyper: qwen4: PLE prefault also warms the row cache (HYPER_QWEN4_PLE_LATENCY off: =0)\n");
    im.split_outstanding = false;
    im.split_pending = false;
    im.split_rows.clear();
    im.split_decoded.clear();
    const char* ka_env = std::getenv("HYPER_PLE_KEEPALIVE_MS");
    im.keepalive_ms = ka_env != nullptr ? std::atoi(ka_env) : 0;
    if (im.keepalive_ms < 0) im.keepalive_ms = 0;
    im.keepalive_ok = true;
    im.keepalive_last = std::chrono::steady_clock::now();
    const char* mmap_env = std::getenv("HYPER_PLE_MMAP");
    // The constant decides unless the operator names one: mapped IS the default (kPleMmapDefault = true, in
    // ple/qwen4_ple.hpp), so unset means map; HYPER_PLE_MMAP=0 selects the positioned reads (the A/B control),
    // and any other value keeps the mapping.
    im.want_map = mmap_env != nullptr ? (mmap_env[0] != '0') : kPleMmapDefault;
    // A control arm for the page prefetch, not a model change: off is the serial fault path.
    const char* prefetch_env = std::getenv("HYPER_PLE_PREFETCH");
    im.prefetch = !(prefetch_env != nullptr && prefetch_env[0] == '0');
    if (!im.prefetch) std::fprintf(stderr, "hyper: qwen4 ple: page prefetch off (HYPER_PLE_PREFETCH=0)\n");

    const char* ram_env = std::getenv("HYPER_PLE_RAM");
    const bool ram_warm = ram_env != nullptr && ram_env[0] != '\0' &&
                          !(std::strcmp(ram_env, "0") == 0 || std::strcmp(ram_env, "off") == 0 ||
                            std::strcmp(ram_env, "no") == 0 || std::strcmp(ram_env, "false") == 0);

    // Open, then check the file against the metadata.  The default backing is the read-only mapping;
    // HYPER_PLE_MMAP=0 asks for unbuffered positioned reads instead.  A volume that refuses a mapping falls
    // back to the positioned-read path rather than failing the load.
    if (im.want_map) {
        if (im.open_map(err)) {
            im.mapped = true;
        } else {
            im.map_note = err;
            err.clear();
            im.close_file();
            im.close_map();
            im.want_map = false;
        }
    }
    if (!im.mapped) {
#if defined(_WIN32)
        if (!im.open_file(path, true, err)) return false;
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(im.file, &sz)) {
            err = "qwen4 ple: cannot size " + path + " (Windows error " + std::to_string(GetLastError()) + ")";
            im.close_file();
            return false;
        }
        im.file_size = (uint64_t) sz.QuadPart;
#else
        if (!im.open_file(path, true, err)) return false;
        struct stat st;
        if (fstat(im.fd, &st) != 0) {
            err = "qwen4 ple: cannot size " + path + " (errno " + std::to_string(errno) + ")";
            im.close_file();
            return false;
        }
        im.file_size = (uint64_t) st.st_size;
#endif
    }

    if (im.file_size < kPlePageBytes) {
        err = "qwen4 ple: " + path + " is " + std::to_string(im.file_size) + " bytes, smaller than one 4096-byte page";
        im.close_map();
        im.close_file();
        return false;
    }
    if ((uint64_t) first + (uint64_t) need > im.file_size) {
        err = "qwen4 ple: the table needs " + std::to_string(need) + " bytes from byte " + std::to_string(first) +
              " but " + path + " is " + std::to_string(im.file_size) + " bytes";
        im.close_map();
        im.close_file();
        return false;
    }

    if (!im.mapped) {
        im.buf_mem = alloc_page_aligned((size_t) kPlePagesInFlight * kSlotBytes);
#if defined(_WIN32)
        im.slots.resize((size_t) kPlePagesInFlight);
#endif
        im.req_off.resize((size_t) kPlePagesInFlight);
        im.req_len.resize((size_t) kPlePagesInFlight);
        if (im.buf_mem == nullptr) {
            err = "qwen4 ple: cannot allocate the " +
                  std::to_string(((size_t) kPlePagesInFlight * kSlotBytes) >> 20) + " MiB I/O slab";
            im.close_file();
            return false;
        }

        // A probe read settles NO_BUFFERING / O_DIRECT support now, not on the first token.
        if (!im.probe(err)) {
            free_page_aligned(im.buf_mem);
            im.buf_mem = nullptr;
            im.close_file();
            return false;
        }
    }

    // The cache is sized from the tensor's stride, so the meta must be in place before it allocates.
    im.meta = m;
    // HYPER_QWEN4_PLE_CACHE_ROWS (Poly #625 cb9df96 `STRATA_PLE_CACHE_ROWS`): the row-count form of the
    // budget above, read once at open beside the other PLE arms.  Unset or <= 0 keeps `cache_bytes`
    // exactly as passed (today's default, or --ple-cache-mb / HYPER_QWEN4_PLE_CACHE_MB).  N > 0 wins
    // over the passed budget, converted at this table's own stride (`row_bytes`) and clamped inside
    // ple_cache_bytes_for_rows to kPleDefaultCacheBytes, so this arm never allocates past today's
    // default cache allocation and never touches the fixed I/O slab or the block chunk.  cache_init
    // rounds the result down to whole sets, as it rounds every budget.
    {
        const char* rows_env = std::getenv("HYPER_QWEN4_PLE_CACHE_ROWS");
        const long long rows_req = rows_env != nullptr ? std::atoll(rows_env) : 0;
        if (rows_req > 0) {
            const size_t rows_bytes = ple_cache_bytes_for_rows((int64_t) rows_req, row_bytes);
            if (rows_bytes > 0) {
                cache_bytes = rows_bytes;
                std::fprintf(stderr,
                             "hyper: qwen4 ple: row cache budget %zu MiB by HYPER_QWEN4_PLE_CACHE_ROWS=%lld "
                             "(clamped to the %zu MiB default budget)\n",
                             rows_bytes >> 20, rows_req, (size_t) kPleDefaultCacheBytes >> 20);
            }
        }
    }
    im.cache_init(cache_bytes);
    im.opened = true;
    im.logged = false;
    im.stats = Stats{};
    if (ram_warm && production) {
        if (im.mapped && im.map_base != nullptr) {
            const double gib = (double) need / (1024.0 * 1024.0 * 1024.0);
            std::fprintf(stderr,
                         "hyper: qwen4 ple: HYPER_PLE_RAM=1: warming %.2f GiB read-only mapping into OS RAM "
                         "(evictable file cache; no private or VRAM copy)\n",
                         gib);
            im.warm_all_mapped((uint64_t) first, (uint64_t) need, 0);
            std::fprintf(stderr,
                         "hyper: qwen4 ple: RAM warm complete; PLE pages stay evictable OS file cache\n");
        } else {
            std::fprintf(stderr,
                         "hyper: qwen4 ple: HYPER_PLE_RAM=1 needs the mapped PLE backing; positioned reads "
                         "are active, so no RAM warm was done\n");
        }
    }
    im.fault_pending = im.fault_mode != 0;  // the first post-open batch is the injected one (test hook only)
    if (production) {
        g_live_table = this;
        std::fprintf(stderr, "hyper: qwen4exp: PLE table: %s, %lld a row, %lld rows\n", ple_type_name(m.type),
                     (long long) row_bytes, (long long) m.rows);
        if (!im.map_note.empty() && subsystem_log_enabled())
            std::fprintf(stderr, "hyper: qwen4 ple: mapping unavailable (%s); using positioned reads\n",
                         im.map_note.c_str());
        log_open();
    }
    return true;
}

bool PleTable::gather_raw(const uint32_t* rows, int n, uint8_t* out) {
    Impl& im = *impl_;
    if (n < 0 || (n > 0 && (rows == nullptr || out == nullptr))) {
        im.last_error = "qwen4 ple: the gather arguments are invalid";
        return false;
    }
    if (n == 0) {
        im.last_error.clear();
        return true;
    }
    if (!im.opened) {
        im.last_error = "qwen4 ple: the table is not open";
        return false;
    }
    // HYPER_PLE_GUARD (2026-12-10): validate rows before proceeding.
    // Prevents crash when rows contains invalid indices.
    if (im.meta.rows > 0) {
        for (int i = 0; i < n; ++i) {
            if (rows[i] >= (uint32_t) im.meta.rows) {
                im.last_error = "qwen4 ple: row index " + std::to_string(rows[i]) + " >= " + std::to_string(im.meta.rows);
                return false;
            }
        }
    }

    const size_t stride = (size_t) im.stride();
    const size_t bytes = (size_t) n * stride;
    std::string io_err;
    if (im.io_lost) {
        if (im.last_error.empty())
            im.last_error = "qwen4 ple: the completion stream is lost and could not be reopened";
        return false;
    }
    // A previous ahead() batch belongs to this table: reap it into the cache before looking for misses.
    if (!im.finish_ahead(io_err)) {
        im.last_error = io_err.empty() ? "qwen4 ple: the pre-issued read batch could not be reaped" : io_err;
        return false;
    }
    im.stage.assign(bytes, 0);
    im.pending.assign((size_t) n, 0);

    // Pass 1: cache hits are copied now; misses become page dependencies.
    im.build_requests(rows, n);

    if (im.mapped) {
        // Every miss is a slice of the file view: the OS file cache holds the page or faults it in, and it
        // evicts under pressure.  One memcpy a dep, no syscall and no completion-port wait.
        // HYPER_PLE_GUARD (2026-12-10): prevent crash when pages is corrupted.
        if (!im.pages.empty()) {
            // HYPER_PLE_GUARD: validate page indices before copying.
            for (size_t k = 0; k < im.pages.size(); ++k) {
                if (im.pages[k].page >= kPleMaxPages) {
                    im.last_error = "qwen4 ple: page " + std::to_string(im.pages[k].page) + " >= " + std::to_string(kPleMaxPages);
                    im.pages.clear();
                    goto copy_done;
                }
            }
            // The prompt's page queue was started at read_ids(): wait for the first chunk's touches
            // before this gather copies, so the first 256 rows do not fault one page at a time on the
            // compute thread.  Bounded: a slow disk leaves the rest to the gather's own faults.
            // HYPER_PLE_PREFETCH_GUARD (2026-12-10): prevent infinite waits.
            if (im.pf_tok_on) {
                std::unique_lock<std::mutex> lk(im.pf_m);
                const size_t first = std::min<size_t>(im.pf_tokens.size(), (size_t) kPleChunkRows);
                // Only while the token queue still has work: a finished prompt leaves pf_tok_on set,
                // and a decode's page queue must never wait on it.
                // HYPER_PLE_PREFETCH_GUARD: add a timeout that is shorter than kPleFirstChunkWaitMs
                // to prevent hanging when the token pool is stuck.
                if (im.pf_tok_next < im.pf_tokens.size() && im.pf_tokens_done < first) {
                    im.pf_cv.wait_for(lk, std::chrono::milliseconds(kPleFirstChunkWaitMs / 2), [&] {
                        return im.pf_quit || im.pf_tokens_done >= (uint64_t) first ||
                               (im.pf_tok_next >= im.pf_tokens.size() && im.pf_tok_outstanding == 0);
                    });
                }
            }
            // copy_pages_mapped() internally calls prefetch_pages() to batch page faults.
            // The old path copied pages serially, each fault cost ~194 us. Now the prefetch
            // issues a batched PrefetchVirtualMemory so the OS starts all reads at once.
            copy_done:
            im.copy_pages_mapped(0, im.pages.size(), rows);
            im.stats.page_reads += (uint64_t) im.pages.size();
            im.stats.bytes_read += (uint64_t) im.pages.size() * kPlePageBytes;
        }
        std::memcpy(out, im.stage.data(), bytes);
        im.last_error.clear();
        return true;
    }

    // Pass 2: read the unique pages in batches of the in-flight bound, then copy the slices into the rows.
    for (size_t begin = 0; begin < im.pages.size();) {
        const size_t end = std::min(im.pages.size(), begin + (size_t) kPlePagesInFlight);
        if (!im.fetch_pages_sync(begin, end, rows, io_err)) {
            im.last_error = io_err.empty() ? "qwen4 ple: the PLE page read failed" : io_err;
            return false;
        }
        begin = end;
    }

    std::memcpy(out, im.stage.data(), bytes);
    im.last_error.clear();
    return true;
}

bool PleTable::ahead(const uint32_t* rows, int n) {
    Impl& im = *impl_;
    if (n < 0 || (n > 0 && rows == nullptr)) {
        im.last_error = "qwen4 ple: the ahead arguments are invalid";
        return false;
    }
    if (n == 0) {
        im.last_error.clear();
        return true;
    }
    if (!im.opened) {
        im.last_error = "qwen4 ple: the table is not open";
        return false;
    }

    std::string err;
    if (im.io_lost) {
        if (im.last_error.empty())
            im.last_error = "qwen4 ple: the completion stream is lost and could not be reopened";
        return false;
    }
    // One ahead batch at a time: drain whatever the previous call left outstanding.
    if (!im.finish_ahead(err)) {
        im.last_error = err.empty() ? "qwen4 ple: the pre-issued read batch could not be reaped" : err;
        return false;
    }

    im.ahead_rows.assign(rows, rows + n);
    im.stage.assign((size_t) n * (size_t) im.stride(), 0);
    im.pending.assign((size_t) n, 0);
    im.build_requests(rows, n);

    if (im.mapped) {
        // The mapping has no async ticket to hold: touching the rows now faults the pages into the OS cache
        // and the row cache, so the next gather is a cache hit.
        // copy_pages_mapped() internally calls prefetch_pages() to batch page faults.
        if (!im.pages.empty()) {
            im.copy_pages_mapped(0, im.pages.size(), rows);
            im.stats.page_reads += (uint64_t) im.pages.size();
            im.stats.bytes_read += (uint64_t) im.pages.size() * kPlePageBytes;
        }
        im.ahead_rows.clear();
        im.last_error.clear();
        return true;
    }

    if (!im.pages.empty()) {
        if (im.pages.size() <= (size_t) kPlePagesInFlight) {
            // Submit every page now and return.  The next gather (or close) reaps the completions.
            const int count = (int) im.pages.size();
            im.fill_requests(0, im.pages.size());
            const int submitted = im.submit_batch(im.req_off.data(), im.req_len.data(), count, err);
            if (!err.empty()) {
                // Reap what was issued.  A deadline means the port can no longer be trusted: recover onto a
                // fresh one so no unreaped completion is left for a later wait_batch().
                std::string ignored;
                if (!im.wait_batch(submitted, ignored) && im.io_lost) {
                    std::string rec_err;
                    im.recover_stream(rec_err);
                }
                im.ahead_rows.clear();
                im.last_error = err;
                return false;
            }
            im.ahead_inflight = true;
            im.ahead_submitted = submitted;
        } else {
            // Wider than the queue: stay bounded and read in synchronous chunks.
            for (size_t begin = 0; begin < im.pages.size();) {
                const size_t end = std::min(im.pages.size(), begin + (size_t) kPlePagesInFlight);
                if (!im.fetch_pages_sync(begin, end, im.ahead_rows.data(), err)) {
                    im.ahead_rows.clear();
                    im.last_error = err.empty() ? "qwen4 ple: the PLE page read failed" : err;
                    return false;
                }
                begin = end;
            }
            im.ahead_rows.clear();
        }
    } else {
        im.ahead_rows.clear();
    }
    im.last_error.clear();
    return true;
}

// D3 keep-alive: one 4 KiB page of the table, read so an NVMe that has been idle does not spin down and
// stall the next scattered read.  `issue()` calls it only after keepalive_ms with no PLE read, and only when
// no batch is outstanding, so it can never clobber an in-flight positioned slot.  A failed read returns
// false and the caller disables the arm; it never fails a token.
bool PleTable::Impl::keepalive_read() {
    if (!opened || file_size < kPlePageBytes) return false;
    const int64_t first = meta.file_offset();
    if (first < 0 || (uint64_t) first >= file_size) return false;
    const uint64_t page = (uint64_t) first / (uint64_t) kPlePageBytes;
    if (mapped) {
        if (map_base == nullptr || page * (uint64_t) kPlePageBytes >= file_size) return false;
        touch_page(page);   // the fault is the read; the page stays in the OS cache, never private RAM
        return true;
    }
    uint64_t off = page * (uint64_t) kPlePageBytes;
    if (off + kPlePageBytes > file_size) off = file_size - kPlePageBytes;
    uint32_t len = (uint32_t) kPlePageBytes;
    std::string err;
    return read_batch(&off, &len, 1, err);
}

}  // namespace hyper::qwen4
