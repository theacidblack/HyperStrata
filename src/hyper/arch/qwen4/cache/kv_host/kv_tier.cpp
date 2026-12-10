// src/hyper/arch/qwen4/cache/kv_host/kv_tier.cpp - the host KV tier's conductor.
//
// Host-only by construction: plain memcpy into host arenas, and the page table's own bookkeeping.
// No device, no copy to a card, no allocation after open().  The one rule with teeth is that a
// refused append writes nothing: every position and every plane is validated before the first
// byte moves.
#include "kv_tier.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace hyper {
namespace kv_host {

namespace {

RowSlotAlloc g_row_slot_alloc{};

// HYPER_KV_TIER_LOG=1 prints one line per resolve() so the owner can see which tier served a call:
// prefill measured 835 t/s with the KV in VRAM against 396 with it on the host, and until now nothing
// said which tier a call used.  The environment is read once; when the arm is off the only cost is
// this bool test (no clock read, no formatting, no allocation).
const bool g_tier_log = [] {
    const char* v = std::getenv("HYPER_KV_TIER_LOG");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}();

// HYPER_QWEN4_KV_PREFETCH: the lookahead prefetch scheduler arm, off by default.  It is read once, at tier
// open, so a run cannot change under itself and the default path allocates no scheduler at all.
const bool g_prefetch_arm = [] {
    const char* v = std::getenv("HYPER_QWEN4_KV_PREFETCH");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}();

const char* tier_call_kind(CallKind k) {
    switch (k) {
        case CallKind::Prompt: return "prompt";
        case CallKind::Decode: return "decode";
        default: return "unknown";
    }
}

// The engine's selection is int32_t; the page table takes int.  Both are 32-bit on every lane.
static_assert(sizeof(int32_t) == sizeof(int), "int32_t must match int for the page table selection");

Arena& empty_arena() {
    static Arena empty(0, 0);
    return empty;
}

PageTable& empty_page_table() {
    static PageTable empty(1, 1);
    return empty;
}

// Fill the slab row address of all four positions of one block.  The page table's selection is the
// authority: a block it reports resident (freshly claimed or already held) gets every position mapped,
// so a complete block below the tail never keeps a stale row after its slab slot was reused by another
// block.  slot < 0 is an overflow: the block's positions are cleared to -1.  Bounded by max_rows,
// because a context that is not a multiple of four leaves the last block's tail outside the tracked
// range.
void fill_block_rows(int32_t* row_slot_h, int block, int slot, int max_rows) {
    if (row_slot_h == nullptr) return;
    const int first = block * 4;
    const int last = std::min(first + 4, max_rows);
    for (int pos = first; pos < last; ++pos) {
        row_slot_h[pos] = slot < 0 ? -1 : slot * 4 + (pos & 3);
    }
}

}  // namespace

bool KvTier::on() const { return on_; }

void set_row_slot_alloc(RowSlotAlloc alloc) { g_row_slot_alloc = alloc; }

bool KvTier::RowSlotTable::open(std::size_t count) {
    close();
    if (count == 0) return false;
    const std::size_t bytes = count * sizeof(int32_t);
    p = g_row_slot_alloc.alloc != nullptr ? static_cast<int32_t*>(g_row_slot_alloc.alloc(bytes))
                                          : static_cast<int32_t*>(::operator new(bytes, std::nothrow));
    if (p == nullptr) return false;
    n = count;
    for (std::size_t i = 0; i < count; ++i) p[i] = -1;
    return true;
}

void KvTier::RowSlotTable::close() {
    if (p != nullptr) {
        if (g_row_slot_alloc.release != nullptr)
            g_row_slot_alloc.release(p);
        else
            ::operator delete(p);
    }
    p = nullptr;
    n = 0;
}

bool KvTier::open(const Config& c, std::string& err) {
    if (c.max_blocks <= 0) {
        err = "kv tier: max_blocks must be > 0";
        return false;
    }
    if (c.planes != 2 && c.planes != 4) {
        err = "kv tier: planes must be 2 or 4";
        return false;
    }
    for (int p = 0; p < c.planes; ++p) {
        if (c.plane_block[p] == 0) {
            err = "kv tier: plane_block[" + std::to_string(p) + "] must be > 0";
            return false;
        }
        if (c.plane_block[p] % 4 != 0) {
            err = "kv tier: plane_block[" + std::to_string(p) + "] must be a multiple of 4";
            return false;
        }
    }
    if (c.layers <= 0) {
        err = "kv tier: layers must be > 0";
        return false;
    }
    if (c.slots_per_layer <= 0) {
        err = "kv tier: slots_per_layer must be > 0";
        return false;
    }
    if (c.max_rows <= 0) {
        err = "kv tier: max_rows must be > 0";
        return false;
    }
    if (c.max_sequences <= 0) {
        err = "kv tier: max_sequences must be > 0";
        return false;
    }
    // A sequence's quota is slots_per_layer / max_sequences with integer division; the remainder stays
    // unused so every range is exactly the same size.  Zero would leave a sequence with no slab at all.
    if (c.slots_per_layer / c.max_sequences <= 0) {
        err = "kv tier: slots_per_layer " + std::to_string(c.slots_per_layer) +
              " is smaller than max_sequences " + std::to_string(c.max_sequences);
        return false;
    }

    err.clear();
    close();
    cfg_ = c;

    // sequence-major: (seq * layers + layer) * 4 + plane.  With one sequence this is layer * 4 + plane,
    // the exact order and size the sequence-less tier had.
    const std::size_t planes = static_cast<std::size_t>(c.max_sequences) *
                               static_cast<std::size_t>(c.layers) * 4u;
    arenas_.reserve(planes);
    for (int s = 0; s < c.max_sequences; ++s) {
        for (int l = 0; l < c.layers; ++l) {
            for (int p = 0; p < 4; ++p) {
                arenas_.emplace_back(c.max_blocks, p < c.planes ? c.plane_block[p] : 0);
            }
        }
    }

    // One page table a sequence a layer, each built on that sequence's quota rather than the whole
    // slab.  This is what keeps sequence s's claim() from picking a victim in sequence t's range: the
    // table never sees t's slots at all.  seqs = 1 inside a table because the table itself is the
    // sequence; the sequence id is the vector index, not a row in it.
    const int quota = c.slots_per_layer / c.max_sequences;
    tables_.reserve(static_cast<std::size_t>(c.max_sequences) * static_cast<std::size_t>(c.layers));
    for (int s = 0; s < c.max_sequences; ++s) {
        for (int l = 0; l < c.layers; ++l)
            tables_.emplace_back(quota, c.max_blocks, 1);
    }

    row_slot_.reserve(static_cast<std::size_t>(c.max_sequences) * static_cast<std::size_t>(c.layers));
    for (int s = 0; s < c.max_sequences; ++s) {
        for (int l = 0; l < c.layers; ++l) {
            row_slot_.emplace_back();
            if (!row_slot_.back().open(static_cast<std::size_t>(c.max_rows))) {
                row_slot_.clear();
                err = "kv tier: the row table (" + std::to_string(c.max_rows) +
                      " ints a layer a sequence) could not be allocated";
                return false;
            }
        }
    }

    // The lookahead scheduler, armed by HYPER_QWEN4_KV_PREFETCH only.  Its staging capacity is one sequence's
    // slab quota: the small VRAM window a prefetched block is copied into.  Off by default, so an unarmed run
    // allocates nothing here and the scheduler accessor returns nullptr.
    if (g_prefetch_arm) {
        prefetchers_.reserve(static_cast<std::size_t>(c.max_sequences) * static_cast<std::size_t>(c.layers));
        for (int s = 0; s < c.max_sequences; ++s) {
            for (int l = 0; l < c.layers; ++l) prefetchers_.emplace_back(quota);
        }
    }

    on_ = true;
    return true;
}

void KvTier::close() {
    arenas_.clear();
    tables_.clear();
    row_slot_.clear();
    prefetchers_.clear();
    cfg_ = Config{};
    stats_ = Stats{};
    on_ = false;
}

int KvTier::layers() const { return on_ ? cfg_.layers : 0; }
int KvTier::slots_per_layer() const { return on_ ? cfg_.slots_per_layer : 0; }
int KvTier::max_blocks() const { return on_ ? cfg_.max_blocks : 0; }
int KvTier::max_rows() const { return on_ ? cfg_.max_rows : 0; }
int KvTier::max_sequences() const { return on_ ? cfg_.max_sequences : 0; }

int KvTier::slots_per_sequence() const {
    if (!on_) return 0;
    return cfg_.slots_per_layer / cfg_.max_sequences;
}

size_t KvTier::host_bytes() const {
    if (!on_) return 0;
    return static_cast<std::size_t>(cfg_.max_sequences) * static_cast<std::size_t>(cfg_.layers) *
           static_cast<std::size_t>(cfg_.max_blocks) * cfg_.slot_bytes();
}

size_t KvTier::vram_bytes() const {
    if (!on_) return 0;
    return static_cast<std::size_t>(cfg_.layers) *
           static_cast<std::size_t>(cfg_.slots_per_layer) * cfg_.slot_bytes();
}

Arena& KvTier::arena(int layer, int plane, int seq) {
    if (!on_ || layer < 0 || layer >= cfg_.layers || plane < 0 || plane >= cfg_.planes || seq < 0 ||
        seq >= cfg_.max_sequences) {
        return empty_arena();
    }
    const std::size_t sl = static_cast<std::size_t>(seq) * static_cast<std::size_t>(cfg_.layers) +
                           static_cast<std::size_t>(layer);
    return arenas_[sl * 4u + static_cast<std::size_t>(plane)];
}

PageTable& KvTier::page_table(int layer, int seq) {
    if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences)
        return empty_page_table();
    const std::size_t sl = static_cast<std::size_t>(seq) * static_cast<std::size_t>(cfg_.layers) +
                           static_cast<std::size_t>(layer);
    return tables_[sl];
}

int32_t* KvTier::row_slot(int layer, int seq) {
    if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences) return nullptr;
    const std::size_t sl = static_cast<std::size_t>(seq) * static_cast<std::size_t>(cfg_.layers) +
                           static_cast<std::size_t>(layer);
    return row_slot_[sl].p;
}

PrefetchScheduler* KvTier::prefetch_scheduler(int layer, int seq) {
    if (!on_ || prefetchers_.empty() || layer < 0 || layer >= cfg_.layers || seq < 0 ||
        seq >= cfg_.max_sequences)
        return nullptr;
    const std::size_t sl = static_cast<std::size_t>(seq) * static_cast<std::size_t>(cfg_.layers) +
                           static_cast<std::size_t>(layer);
    return &prefetchers_[sl];
}

bool KvTier::append(int layer, int64_t pos, int n, const void* kq, const void* ks,
                    const void* vq, const void* vs, std::vector<Claim>& out, int seq) {
    if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences || pos < 0 ||
        n < 0)
        return false;
    if (n == 0) return true;

    const void* src[4] = {kq, ks, vq, vs};
    for (int plane = 0; plane < cfg_.planes; ++plane) {
        if (!src[plane]) return false;  // a bad used plane; unused planes are ignored
    }

    // Validate every position before writing: a refused append leaves the planes untouched.
    for (int i = 0; i < n; ++i) {
        const int64_t p = pos + i;
        if (p / 4 >= static_cast<int64_t>(cfg_.max_blocks)) return false;
    }

    PageTable& pt = tables_[static_cast<std::size_t>(seq) * static_cast<std::size_t>(cfg_.layers) +
                             static_cast<std::size_t>(layer)];
    const std::size_t asl = static_cast<std::size_t>(seq) * static_cast<std::size_t>(cfg_.layers) +
                            static_cast<std::size_t>(layer);
    // The table reports a slot inside this sequence's quota; every index handed to the engine is the
    // absolute slab slot, so the device keeps reading one flat pool with no per-sequence arithmetic.
    const int slot_base = seq * (cfg_.slots_per_layer / cfg_.max_sequences);

    for (int i = 0; i < n; ++i) {
        const int64_t p = pos + i;
        const int block = static_cast<int>(p / 4);
        const int row = static_cast<int>(p % 4);

        for (int plane = 0; plane < cfg_.planes; ++plane) {
            const size_t row_bytes = cfg_.plane_block[plane] / 4u;
            uint8_t* dst = arenas_[asl * 4u + static_cast<std::size_t>(plane)].block_ptr(block);
            if (dst == nullptr) continue;  // validated above; belt and braces
            std::memcpy(dst + static_cast<size_t>(row) * row_bytes,
                        static_cast<const uint8_t*>(src[plane]) +
                            static_cast<size_t>(i) * row_bytes,
                        row_bytes);
        }

        const int s = pt.slot_of(block, 0);
        if (s >= 0) out.push_back(Claim{block, (slot_base + s) * 4 + row});
    }
    return true;
}

int KvTier::resolve(int layer, const int32_t* sel, int n_sel, int32_t tf, int32_t tl,
                    unsigned long long epoch, int32_t* row_slot_h, Claim* out, int out_cap,
                    CallKind kind, int tokens, int seq) {
    if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences) return 0;

    // The clock is read only inside the armed branch: the off path must stay a single bool test, so
    // an instrument here never moves the number it measures.
    std::chrono::steady_clock::time_point t0;
    if (g_tier_log) t0 = std::chrono::steady_clock::now();

    // sel is authoritative: it names every block this call maps, the trailing incomplete block included.
    // tf/tl are the trailing-block hint only and are not read here.  Clipping the fill to [tf, tl] left a
    // complete block below the tail holding a stale row_slot entry after its slot had been reused.
    (void) tf;
    (void) tl;

    PageTable& pt = tables_[static_cast<std::size_t>(seq) * static_cast<std::size_t>(cfg_.layers) +
                             static_cast<std::size_t>(layer)];
    // The table is this sequence's own; its slot indices are local to the quota and become absolute
    // slab slots at the one place they leave this function (the claim and the row-slot fill).
    const int slot_base = seq * (cfg_.slots_per_layer / cfg_.max_sequences);
    const int* blocks = reinterpret_cast<const int*>(sel);
    pt.begin_call(blocks, sel ? n_sel : 0, epoch, 0);
    // The claim walk below has its own duplicate rule, so it takes its own pass: begin_call()'s
    // pass stamped the same ids, and reusing it would call every block a duplicate.  This replaces
    // the former per-id scan of all earlier ids (quadratic in a 513-block selection, once a row a
    // layer, on the host-KV prefill path).
    if (sel && n_sel > 0) pt.new_pass();

    int claimed = 0;
    int written = 0;
    for (int k = 0; sel && k < n_sel; ++k) {
        const int b = sel[k];

        // The page table counts a duplicate once; do the same here so a repeated overflow is not
        // counted twice.  An id outside the table is skipped either way (begin_call counted it),
        // so it needs no stamp.
        if (b >= 0 && b < cfg_.max_blocks) {
            if (!pt.first_seen(b, 0)) continue;
        } else {
            continue;
        }

        if (pt.resident(b, 0)) {
            pt.mark_in_use(b, 0);
            fill_block_rows(row_slot_h, b, slot_base + pt.slot_of(b, 0), cfg_.max_rows);
            continue;
        }

        const int s = pt.claim(b, epoch, 0);
        if (s < 0) {
            fill_block_rows(row_slot_h, b, -1, cfg_.max_rows);  // overflow: positions stay absent
            continue;
        }
        pt.set_residence(b, Res::Vram, 0);
        ++claimed;
        const int abs_slot = slot_base + s;
        if (out && written < out_cap) out[written++] = Claim{b, abs_slot};
        fill_block_rows(row_slot_h, b, abs_slot, cfg_.max_rows);
    }

    pt.end_call();

    stats_.hits += pt.hits();
    stats_.host_hits += pt.host_hits();
    stats_.misses += pt.misses();
    stats_.evictions += pt.evictions();
    stats_.overflow += pt.overflow();
    stats_.claimed += claimed;

    if (g_tier_log) {
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        // resolve() runs once a layer a row, so a prompt chunk of 1024 tokens would print 40,960 lines.  The
        // counters therefore accumulate and one line is printed at most every kLogMs, which is the shape the
        // owner reads: per-second totals, not per-layer noise.  Hits are blocks already in the VRAM slab,
        // claimed are the blocks refetched from host to fill a slot.  H2D is that copy in bytes (one slab slot
        // a block); D2H is 0 because the host stays authoritative on an eviction - a reused slot drops its
        // device copy, nothing is copied device-to-host here.
        log_vram_ += pt.hits();
        log_host_ += claimed;
        log_h2d_ += (unsigned long long) claimed * (unsigned long long) cfg_.slot_bytes();
        log_us_ += us;
        ++log_resolves_;
        if (t1 - log_at_ >= std::chrono::milliseconds(250)) {
            const double per = log_resolves_ > 0 ? log_us_ / (double) log_resolves_ : 0.0;
            std::fprintf(stderr,
                         "hyper: kv_tier: call=%s tokens=%d rows=%llu vram_blocks=%lld host_blocks=%lld "
                         "h2d=%llu resolve_us=%.1f per_row_us=%.2f\n",
                         tier_call_kind(kind), tokens, (unsigned long long) log_resolves_,
                         (long long) log_vram_, (long long) log_host_, log_h2d_, log_us_, per);
            log_at_ = t1;
            log_vram_ = 0;
            log_host_ = 0;
            log_h2d_ = 0;
            log_us_ = 0.0;
            log_resolves_ = 0;
        }
    }
    return claimed;
}

int KvTier::pin(int layer, const int32_t* blocks, int n, int seq) {
    if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences || !blocks ||
        n <= 0)
        return 0;
    PageTable& pt = tables_[static_cast<std::size_t>(seq) * static_cast<std::size_t>(cfg_.layers) +
                             static_cast<std::size_t>(layer)];
    int held = 0;
    for (int k = 0; k < n; ++k) {
        // Out-of-range and duplicate ids are harmless: pin() answers the block's own slot, so a
        // duplicate counts twice and unpin() of the same list counts it back down.
        if (pt.pin(blocks[k], 0) >= 0) ++held;
    }
    return held;
}

void KvTier::unpin(int layer, const int32_t* blocks, int n, int seq) {
    if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences || !blocks ||
        n <= 0)
        return;
    PageTable& pt = tables_[static_cast<std::size_t>(seq) * static_cast<std::size_t>(cfg_.layers) +
                             static_cast<std::size_t>(layer)];
    for (int k = 0; k < n; ++k) pt.unpin(blocks[k], 0);
}

Stats KvTier::stats() const { return stats_; }
}  // namespace kv_host
}  // namespace hyper
