// src/hyper/arch/qwen4/ple/qwen4_ple.cpp - see qwen4_ple.hpp.  The public PleTable surface that ties the
// three parts together: the object's lifetime, the small accessors, the open line and the per-request
// reporting, the token row helpers, and gather() (read + dequantise).  The streaming reader (open path,
// page reads, mmap/positioned batch recovery) lives under reader/, the row maths and formats under
// block/, and the prefetch ring under prefetch/.  Bodies moved out; no logic change.
#include "qwen4_ple.hpp"
#include "qwen4_ple_impl.hpp"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "runtime/subsystem_log.hpp"

namespace hyper::qwen4 {

PleTable::PleTable() : impl_(new Impl()) {}
PleTable::~PleTable() {
    close();
    delete impl_;
}

const PleTableMeta& PleTable::meta() const { return impl_->meta; }
bool PleTable::is_open() const { return impl_->opened; }
bool PleTable::is_mapped() const { return impl_->mapped; }
const PleTable::Stats& PleTable::stats() const { return impl_->stats; }
void PleTable::reset_stats() { impl_->stats = Stats{}; }
size_t PleTable::cache_bytes() const { return impl_->cache_budget_used; }
size_t PleTable::cache_entries() const { return (size_t) impl_->nsets * kCacheWays; }
const std::string& PleTable::last_error() const { return impl_->last_error; }

std::string PleTable::open_line() const {
    if (impl_ == nullptr || !impl_->opened) return std::string();
    const PleTableMeta& m = impl_->meta;
    std::string type = ple_type_name(m.type);
    for (char& c : type) c = (char) std::tolower((unsigned char) c);
    const double gib = (double) m.rows * (double) m.stride() / (double) (size_t(1) << 30);
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "ple: table streamed from disk, %lld rows x %d %s, %.2f GiB, cache %zu MiB, %s",
                  (long long) m.rows, m.head_dim, type.c_str(), gib, cache_bytes() >> 20,
                  impl_->mapped ? "mapped, OS page cache" : "no mapping");
    return buf;
}

void PleTable::log_open() const {
    if (impl_ == nullptr || impl_->logged || !subsystem_log_enabled()) return;
    const std::string line = open_line();
    if (line.empty()) return;
    impl_->logged = true;
    std::fprintf(stderr, "%s\n", line.c_str());
    // The shard's ledger line: rows, MiB and the pinned flag, so a census reader and this line agree
    // on what the table is.  The mapping is never resident, so pinned is always false for now.
    std::fprintf(stderr, "%s\n", ple_shard_line(impl_->meta, false).c_str());
}

std::string ple_shard_line(const PleTableMeta& m, bool pinned) {
    const int64_t stride = m.stride();
    const double mib = stride > 0 ? (double) m.rows * (double) stride / (1024.0 * 1024.0) : 0.0;
    char buf[192];
    std::snprintf(buf, sizeof buf, "hyper: qwen4exp: PLE shard: %lld rows, %.0f MiB, %s",
                  (long long) m.rows, mib, pinned ? "pinned" : "not pinned (streamed from the shard mapping)");
    return buf;
}

std::string ple_request_line(const PleTable& table, const PleTable::Stats& before, int64_t tokens) {
    const PleTable::Stats& s = table.stats();
    const uint64_t hits = s.cache_hits - before.cache_hits;
    const uint64_t misses = s.cache_misses - before.cache_misses;
    const uint64_t pages = s.page_reads - before.page_reads;
    const uint64_t bytes = s.bytes_read - before.bytes_read;
    if (hits + misses == 0) return std::string();
    const double mib = (double) bytes / (1024.0 * 1024.0);
    // The reader's bytes, not the request's wall: a request clock under this label made every tuning read wrong.
    const double bytes_per_token = tokens > 0 ? (double) bytes / (double) tokens : 0.0;
    const double hit_pct = 100.0 * (double) hits / (double) (hits + misses);
    char buf[192];
    std::snprintf(buf, sizeof buf, "ple: %llu %s, %.2f MiB, %.0f B/token, cache hit %.0f%%",
                  (unsigned long long) pages, table.is_mapped() ? "pages mapped" : "pages read", mib,
                  bytes_per_token, hit_pct);
    return buf;
}

PleWindow ple_window_delta(const PleTable::Stats& now, const PleTable::Stats& before, uint64_t tokens) {
    PleWindow w;
    w.tokens = tokens;
    w.bytes = now.bytes_read - before.bytes_read;
    w.page_reads = now.page_reads - before.page_reads;
    w.hits = now.cache_hits - before.cache_hits;
    w.misses = now.cache_misses - before.cache_misses;
    return w;
}

std::string ple_io_line(const PleWindow& w) {
    // One window: every counter is the delta over the same tokens, so the four numbers describe one span.
    char buf[224];
    std::snprintf(buf, sizeof buf,
                  "hyper: qwen4exp: PLE io: %llu tokens, %llu bytes read, %.0f B/token, %llu page reads, "
                  "%llu hits, %llu misses",
                  (unsigned long long) w.tokens, (unsigned long long) w.bytes,
                  w.tokens ? (double) w.bytes / (double) w.tokens : 0.0, (unsigned long long) w.page_reads,
                  (unsigned long long) w.hits, (unsigned long long) w.misses);
    return buf;
}

bool PleTable::rows_for_token(const int32_t* token_ids, size_t n, size_t pos, uint32_t* out) const {
    if (token_ids == nullptr || pos >= n) return false;
    const int32_t prev1 = pos >= 1 ? token_ids[pos - 1] : -1;
    const int32_t prev2 = pos >= 2 ? token_ids[pos - 2] : -1;
    ple_rows_for_context(impl_->meta, token_ids[pos], prev1, prev2, out);
    return true;
}

void PleTable::rows_for_context(int32_t tok, int32_t prev1, int32_t prev2, uint32_t* out) const {
    ple_rows_for_context(impl_->meta, tok, prev1, prev2, out);
}

bool PleTable::gather(const uint32_t* rows, int n, float* out) {
    if (n < 0 || (n > 0 && (rows == nullptr || out == nullptr))) return false;
    if (n == 0) return true;
    const size_t stride = (size_t) impl_->stride();
    impl_->raw_decode.resize((size_t) n * stride);
    if (!gather_raw(rows, n, impl_->raw_decode.data())) return false;
    // The dequantise is one row at a time and independent per row, so a prompt chunk's thousands of
    // rows split across cores byte for byte; a decode token's handful stays on this thread, where
    // spawning threads would cost more than the decode saves.  Same rows, same arithmetic, same
    // failure: any row that cannot decode fails the gather exactly as the serial loop did.
    const int hd = impl_->meta.head_dim;
    const auto decode_range = [&](int lo, int hi) {
        for (int i = lo; i < hi; ++i)
            if (!ple_dequant_row(impl_->meta.type, impl_->raw_decode.data() + (size_t) i * stride, hd,
                                 out + (size_t) i * (size_t) hd))
                return false;
        return true;
    };
    unsigned workers = 1;
    if (n >= 1024) {
        workers = std::thread::hardware_concurrency();
        if (workers == 0) workers = 1;
        if (workers > 8) workers = 8;
        while (workers > 1 && n / (int) workers < 256) --workers;
    }
    if (workers <= 1) {
        if (!decode_range(0, n)) {
            impl_->last_error = "qwen4 ple: the row format could not be decoded";
            return false;
        }
        return true;
    }
    std::atomic<bool> failed{false};
    std::vector<std::thread> pool;
    const int span = (n + (int) workers - 1) / (int) workers;
    for (unsigned w = 1; w < workers; ++w) {
        const int lo = (int) w * span, hi = lo + span < n ? lo + span : n;
        if (lo >= n) break;
        pool.emplace_back([&, lo, hi] {
            if (!decode_range(lo, hi)) failed.store(true, std::memory_order_relaxed);
        });
    }
    if (!decode_range(0, span < n ? span : n)) failed.store(true, std::memory_order_relaxed);
    for (auto& t : pool) t.join();
    if (failed.load(std::memory_order_relaxed)) {
        impl_->last_error = "qwen4 ple: the row format could not be decoded";
        return false;
    }
    return true;
}

// --------------------------------------------------------------------------------------- D3 split read
// The reference shape is basalt's ple_reader (artifacts/engines/basalt/src/include/basalt/ngram/ple_reader.hpp:
// the issue/collect split and the keep-alive comment; src/ngram/ple_reader.cpp: the worker and row cache; and
// src/models/qwen4exp/decode/layer.cpp:1608-1630: ple_issue_token at the sampler output, ple_finish_token
// before layer 1).  Our table is 160,003,584 rows of 72 bytes for a 128-wide head; theirs is 320,001,536 rows
// of 90 bytes for a 160-wide head.  We take the structure, never a number: issue when the token id is known,
// collect right before the block that reads the rows, one token in flight per table.
bool PleTable::split_enabled() const { return impl_->split_armed; }

bool PleTable::latency_armed() const { return impl_->latency_armed; }

int PleTable::keepalive_ms() const { return impl_->keepalive_ms; }

bool PleTable::issue(const uint32_t* rows, int n) {
    Impl& im = *impl_;
    if (!im.opened) {
        im.last_error = "qwen4 ple: split read: the table is not open";
        return false;
    }
    if (im.split_outstanding) {
        im.last_error =
            "qwen4 ple: split read: a second issue() before collect() (one token in flight per table)";
        return false;
    }
    if (n < 0 || (n > 0 && rows == nullptr)) {
        im.last_error = "qwen4 ple: split read: the issue arguments are invalid";
        return false;
    }
    // Keep-alive: no PLE read for keepalive_ms means read one page now, so an idle drive is spinning when the
    // next scattered read lands.  Never on top of an outstanding ahead() batch (the slots are its own), and a
    // failed read only disables this arm.  The issue below is itself a read, so the clock is refreshed after it.
    if (im.keepalive_ms > 0 && im.keepalive_ok) {
        const auto now = std::chrono::steady_clock::now();
        if (now - im.keepalive_last >= std::chrono::milliseconds(im.keepalive_ms) && !im.ahead_inflight) {
            if (!im.keepalive_read()) im.keepalive_ok = false;
        }
        im.keepalive_last = now;
    }
    im.split_outstanding = true;
    im.split_pending = n > 0;
    if (n == 0) {
        im.last_error.clear();
        return true;
    }
    im.split_rows.assign(rows, rows + n);
    if (!im.split_armed) {
        // Flag off: today's blocking path.  The gather runs here, in the same order and over the same bytes
        // as the old call, and collect() only copies the decoded floats out; no caller sees a different read.
        im.split_decoded.resize((size_t) n * (size_t) im.meta.head_dim);
        if (!gather(rows, n, im.split_decoded.data())) {
            im.split_outstanding = false;
            im.split_pending = false;
            return false;
        }
        im.last_error.clear();
        return true;
    }
    if (im.mapped) {
        // Read-only mapping: issue is a page-prefetch hint over the rows' unique pages.  The OS starts the
        // reads; the pages stay in the file cache and are never copied into private RAM.  collect() memcpys.
        im.prefetch_row_pages(rows, (size_t) n);
    } else {
        // Positioned path: submit the batch and return; collect() reaps it into the row cache first.
        if (!ahead(rows, n)) {
            im.split_outstanding = false;
            im.split_pending = false;
            return false;
        }
    }
    im.last_error.clear();
    return true;
}

bool PleTable::collect(float* out) {
    Impl& im = *impl_;
    if (!im.split_outstanding) {
        im.last_error = "qwen4 ple: split read: collect() with no issue() outstanding";
        return false;
    }
    im.split_outstanding = false;
    if (!im.split_pending) {
        im.split_pending = false;
        im.last_error.clear();
        return true;   // issue() was given an empty list: nothing was owed
    }
    im.split_pending = false;
    if (out == nullptr) {
        im.last_error = "qwen4 ple: split read: collect() needs a destination";
        return false;
    }
    if (!im.split_armed) {
        // The flag-off arm gathered at issue(); this is the same bytes, already decoded.
        std::memcpy(out, im.split_decoded.data(),
                    im.split_rows.size() * (size_t) im.meta.head_dim * sizeof(float));
        im.last_error.clear();
        return true;
    }
    // The rows were issued: mapped, this copies from the OS file cache with no device wait; positioned, the
    // gather reaps the submitted batch first.  This is the wait the split moved off issue().
    return gather(im.split_rows.data(), (int) im.split_rows.size(), out);
}

}  // namespace hyper::qwen4
