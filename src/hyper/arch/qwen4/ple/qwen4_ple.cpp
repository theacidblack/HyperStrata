// src/hyper/arch/qwen4/ple/qwen4_ple.cpp - see qwen4_ple.hpp.  The public PleTable surface that ties the
// three parts together: the object's lifetime, the small accessors, the open line and the per-request
// reporting, the token row helpers, and gather() (read + dequantise).  The streaming reader (open path,
// page reads, mmap/positioned batch recovery) lives under reader/, the row maths and formats under
// block/, and the prefetch ring under prefetch/.  Bodies moved out; no logic change.
#include "qwen4_ple.hpp"
#include "qwen4_ple_impl.hpp"

#include <cctype>
#include <cstdio>
#include <string>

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
    for (int i = 0; i < n; ++i)
        if (!ple_dequant_row(impl_->meta.type, impl_->raw_decode.data() + (size_t) i * stride, impl_->meta.head_dim,
                             out + (size_t) i * (size_t) impl_->meta.head_dim)) {
            impl_->last_error = "qwen4 ple: the row format could not be decoded";
            return false;
        }
    return true;
}

}  // namespace hyper::qwen4
