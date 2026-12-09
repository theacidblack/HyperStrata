// src/hyper/arch/qwen4/attention/qsa/raw_store.cpp - the three-tier raw indexer key store, host only.
//
// The placement rules are in the header.  This file is the ring's bookkeeping: a row is written into
// the VRAM ring; when the ring wraps, the row it displaces is copied into a host arena page; when the
// arena runs out of slots, the page in the way is written to PageIo.  A row whose block has already
// been pooled is never copied at all - it is read once, so moving it into a tier would be dead I/O.
#include "raw_store.hpp"

#include <algorithm>
#include <cstring>

namespace hyper::qwen4 {

const char* raw_tier_name(RawTier tier) {
    switch (tier) {
        case RawTier::kVram: return "vram";
        case RawTier::kRam: return "ram";
        case RawTier::kNvme: return "nvme";
        default: return "missing";
    }
}

bool RawStore::init(const RawStoreConfig& cfg, PageIo* io, const char** why) {
    auto fail = [why](const char* name) {
        if (why) *why = name;
        return false;
    };
    if (cfg.layers <= 0) return fail("layers");
    if (cfg.key_bytes <= 0) return fail("key_bytes");
    if (cfg.ring_rows <= 0) return fail("ring_rows");
    if (cfg.page_rows <= 0) return fail("page_rows");
    if (cfg.n_ctx <= 0) return fail("n_ctx");
    if (cfg.n_ctx > INT64_MAX / cfg.page_rows) return fail("n_ctx");

    // Compute the shape first; commit nothing until every refusal has passed, so a failed re-init
    // leaves a working store exactly as it was.
    RawStoreConfig next = cfg;
    if (next.ring_rows > next.n_ctx) next.ring_rows = (int) next.n_ctx;

    const int64_t page_bytes = (int64_t) next.page_rows * next.key_bytes;
    const int64_t ring_stride = (int64_t) next.ring_rows * next.key_bytes;
    const int64_t ram_share = next.ram_bytes / next.layers;
    const int arena_pages = (int) (ram_share / page_bytes);
    const int64_t nvme_share = next.nvme_bytes / next.layers;
    const int64_t nvme_capacity = nvme_share / page_bytes;
    const int64_t nvme_total_pages = (int64_t) next.layers * nvme_capacity;

    // A layer spills only when its arena exists and the context reaches past it.  If that can happen
    // and the cold budget cannot hold one page a layer, refuse by name: an id would alias another
    // layer's page in the one backing file and the spill would silently lose rows.
    const int64_t rows_beyond_ring =
        next.n_ctx > (int64_t) next.ring_rows ? next.n_ctx - (int64_t) next.ring_rows : 0;
    const int64_t pages_beyond_ring = (rows_beyond_ring + next.page_rows - 1) / next.page_rows;
    const bool may_spill = arena_pages > 0 && pages_beyond_ring > (int64_t) arena_pages;
    if (may_spill && nvme_capacity < 1) return fail("nvme_budget");

    if (nvme_capacity > 0 && io == nullptr) return fail("page_io");

    cfg_ = next;
    page_bytes_ = page_bytes;
    ring_stride_ = ring_stride;
    arena_pages_ = arena_pages;
    nvme_capacity_ = nvme_capacity;
    nvme_total_pages_ = nvme_total_pages;
    nvme_alloc_ = 0;
    nvme_free_.clear();
    io_ = io;
    ring_.assign((std::size_t) cfg_.layers * (std::size_t) ring_stride_, 0);
    arena_.assign((std::size_t) cfg_.layers * (std::size_t) arena_pages_ * (std::size_t) page_bytes_, 0);
    cold_.assign((std::size_t) page_bytes_, 0);
    staging_.clear();

    layers_.clear();
    layers_.resize((std::size_t) cfg_.layers);
    for (Layer& layer : layers_) {
        layer.page_id.assign((std::size_t) arena_pages_, -1);
    }
    n_seq_ = 1;
    stats_ = RawStats{};
    return true;
}

// A second sequence gets its own ring window, arena pages and counters, sized from the same config as the
// first.  The slices are appended after the ones already open, so sequence 0 keeps the byte offsets it had.
// Growing the buffers can move them, which is allowed: a fetch pointer lives only until the next append.
bool RawStore::open_seq(int seq) {
    if (seq < 0) return false;
    if (seq < n_seq_) return true;
    const std::size_t slots = (std::size_t) (seq + 1) * (std::size_t) cfg_.layers;
    ring_.resize(slots * (std::size_t) ring_stride_, 0);
    arena_.resize(slots * (std::size_t) arena_pages_ * (std::size_t) page_bytes_, 0);
    const std::size_t before = layers_.size();
    layers_.resize(slots);
    for (std::size_t i = before; i < slots; ++i) layers_[i].page_id.assign((std::size_t) arena_pages_, -1);
    n_seq_ = seq + 1;
    return true;
}

int64_t RawStore::ring_start(const Layer& l) const {
    const int64_t held = l.next < cfg_.ring_rows ? l.next : cfg_.ring_rows;
    return l.next - held;
}

void RawStore::drop_counted(int64_t rows) {
    stats_.drops += rows;
}

// One backing file serves every layer, so the page id space is store-wide.  Fresh ids come from a
// dense counter (0, 1, 2, ...), which keeps the file compact for the dense-from-zero PageIo; a
// retired page's id goes back to the free set and is reused, so the file never grows past the budget.
int64_t RawStore::take_page_id() {
    if (!nvme_free_.empty()) {
        const int64_t id = *nvme_free_.begin();
        nvme_free_.erase(nvme_free_.begin());
        return id;
    }
    if (nvme_alloc_ >= nvme_total_pages_) return -1;
    return nvme_alloc_++;
}

void RawStore::free_page_id(int64_t id) {
    if (id >= 0) nvme_free_.insert(id);
}

void RawStore::spill_page(int64_t slot, const void* page_src, int64_t page) {
    Layer& l = layers_[(std::size_t) slot];
    const int64_t page_last = page * cfg_.page_rows + cfg_.page_rows - 1;

    // A page whose rows are all pooled is single-use already spent: drop it, do not write it.
    if (page_last <= l.pooled_mark) {
        drop_counted(cfg_.page_rows);
        return;
    }
    if (io_ == nullptr || nvme_capacity_ == 0) {
        stats_.missing_rows += cfg_.page_rows;
        return;
    }

    // The cold tier is finite: retire the oldest spilled page to make room.
    if ((int64_t) l.nvme.size() >= nvme_capacity_) {
        if (l.nvme_order.empty()) {
            stats_.missing_rows += cfg_.page_rows;
            return;
        }
        const int64_t oldest = l.nvme_order.front();
        l.nvme_order.pop_front();
        auto it = l.nvme.find(oldest);
        if (it != l.nvme.end()) {
            free_page_id(it->second);
            l.nvme.erase(it);
        }
        const int64_t oldest_last = oldest * cfg_.page_rows + cfg_.page_rows - 1;
        if (oldest_last <= l.pooled_mark) {
            drop_counted(cfg_.page_rows);
        } else {
            stats_.missing_rows += cfg_.page_rows;
        }
    }

    const int64_t id = take_page_id();
    if (id < 0) {
        stats_.missing_rows += cfg_.page_rows;
        return;
    }
    if (!io_->write_page(id, page_src, (std::size_t) page_bytes_)) {
        free_page_id(id);
        stats_.missing_rows += cfg_.page_rows;
        return;
    }
    l.nvme[page] = id;
    l.nvme_order.push_back(page);
    ++stats_.spills;
}

void RawStore::evict_row(int64_t slot, int64_t row) {
    Layer& l = layers_[(std::size_t) slot];
    const int64_t slot_in_ring = row % cfg_.ring_rows;

    // Pooled rows are dead on arrival; do not copy them anywhere.
    if (row <= l.pooled_mark) {
        drop_counted(1);
        return;
    }
    if (arena_pages_ == 0) {
        ++stats_.missing_rows;
        return;
    }

    const int64_t page = row / cfg_.page_rows;
    const int arena_slot = (int) (page % arena_pages_);
    if (l.page_id[(std::size_t) arena_slot] != page) {
        if (l.page_id[(std::size_t) arena_slot] >= 0) {
            const std::uint8_t* old = arena_.data() +
                ((std::size_t) slot * (std::size_t) arena_pages_ + (std::size_t) arena_slot) *
                    (std::size_t) page_bytes_;
            spill_page(slot, old, l.page_id[(std::size_t) arena_slot]);
        }
        l.page_id[(std::size_t) arena_slot] = page;
    }

    std::uint8_t* dst = arena_.data() +
        ((std::size_t) slot * (std::size_t) arena_pages_ + (std::size_t) arena_slot) *
            (std::size_t) page_bytes_ +
        (std::size_t) ((row % cfg_.page_rows) * cfg_.key_bytes);
    const std::uint8_t* src = ring_.data() +
        (std::size_t) slot * (std::size_t) ring_stride_ + (std::size_t) (slot_in_ring * cfg_.key_bytes);
    std::memcpy(dst, src, (std::size_t) cfg_.key_bytes);
}

bool RawStore::append(int layer, int64_t pos, int n, const void* src, const char** why, int seq) {
    auto fail = [why](const char* name) {
        if (why) *why = name;
        return false;
    };
    if (cfg_.layers == 0) return fail("not_init");
    if (!valid_layer(layer)) return fail("layer");
    if (!open_seq(seq)) return fail("sequence");
    if (src == nullptr || n <= 0) return fail("range");
    const int64_t slot = slot_of(seq, layer);
    Layer& l = layers_[(std::size_t) slot];
    if (pos != l.next) return fail("pos_order");
    if (pos + n > cfg_.n_ctx) return fail("capacity");

    const std::uint8_t* in = static_cast<const std::uint8_t*>(src);
    for (int i = 0; i < n; ++i) {
        const int64_t row = pos + i;
        const int64_t ring_slot = row % cfg_.ring_rows;
        // The row this write displaces is one full ring old; move it outward before overwriting.
        if (row >= cfg_.ring_rows) evict_row(slot, row - cfg_.ring_rows);
        std::uint8_t* dst = ring_.data() +
            (std::size_t) slot * (std::size_t) ring_stride_ + (std::size_t) (ring_slot * cfg_.key_bytes);
        std::memcpy(dst, in + (std::size_t) ((int64_t) i * cfg_.key_bytes), (std::size_t) cfg_.key_bytes);
    }
    l.next = pos + n;
    staging_.clear();
    return true;
}

RawTier RawStore::tier_of(int layer, int64_t row, int seq) const {
    if (!valid_slot(seq, layer) || row < 0) return RawTier::kMissing;
    const Layer& l = layers_[(std::size_t) slot_of(seq, layer)];
    if (row >= l.next) return RawTier::kMissing;

    if (row >= ring_start(l)) return RawTier::kVram;

    if (arena_pages_ > 0) {
        const int64_t page = row / cfg_.page_rows;
        const int arena_slot = (int) (page % arena_pages_);
        if (l.page_id[(std::size_t) arena_slot] == page) return RawTier::kRam;
        if (l.nvme.find(page) != l.nvme.end()) return RawTier::kNvme;
        return RawTier::kMissing;
    }
    return l.nvme.find(row / cfg_.page_rows) != l.nvme.end() ? RawTier::kNvme : RawTier::kMissing;
}

bool RawStore::fetch(int layer, int64_t first_row, int64_t last_row, const void** out, const char** why, int seq) {
    auto fail = [why](const char* name) {
        if (why) *why = name;
        return false;
    };
    if (cfg_.layers == 0) return fail("not_init");
    if (!valid_layer(layer)) return fail("layer");
    if (seq < 0 || seq >= n_seq_) return fail("sequence");
    if (out == nullptr) return fail("range");
    if (first_row < 0 || last_row < first_row) return fail("range");
    const int64_t slot = slot_of(seq, layer);
    const Layer& l = layers_[(std::size_t) slot];
    if (last_row >= l.next) return fail("missing");

    const int64_t oldest = ring_start(l);

    // A range wholly inside the ring, with no wrap: return the ring bytes in place.
    if (first_row >= oldest) {
        const int64_t s0 = first_row % cfg_.ring_rows;
        const int64_t s1 = last_row % cfg_.ring_rows;
        if (s1 >= s0) {
            const std::uint8_t* p = ring_.data() +
                (std::size_t) slot * (std::size_t) ring_stride_ + (std::size_t) (s0 * cfg_.key_bytes);
            *out = p;
            ++stats_.fetches;
            return true;
        }
    }

    // A range wholly inside one arena page: return the arena bytes in place.
    if (arena_pages_ > 0 && last_row < oldest && first_row / cfg_.page_rows == last_row / cfg_.page_rows) {
        const int64_t page = first_row / cfg_.page_rows;
        const int arena_slot = (int) (page % arena_pages_);
        if (l.page_id[(std::size_t) arena_slot] == page) {
            const std::uint8_t* p = arena_.data() +
                ((std::size_t) slot * (std::size_t) arena_pages_ + (std::size_t) arena_slot) *
                    (std::size_t) page_bytes_ +
                (std::size_t) ((first_row % cfg_.page_rows) * cfg_.key_bytes);
            *out = p;
            ++stats_.fetches;
            return true;
        }
    }

    // Mixed or wrapped: assemble the exact bytes, reading a cold page back at most once.
    const std::size_t nbytes = (std::size_t) ((last_row - first_row + 1) * cfg_.key_bytes);
    staging_.resize(nbytes);
    int64_t cold_page = -1;
    for (int64_t row = first_row; row <= last_row; ++row) {
        std::uint8_t* dst = staging_.data() + (std::size_t) ((row - first_row) * cfg_.key_bytes);
        if (row >= oldest) {
            const int64_t ring_slot = row % cfg_.ring_rows;
            const std::uint8_t* p = ring_.data() +
                (std::size_t) slot * (std::size_t) ring_stride_ + (std::size_t) (ring_slot * cfg_.key_bytes);
            std::memcpy(dst, p, (std::size_t) cfg_.key_bytes);
            continue;
        }

        const int64_t page = row / cfg_.page_rows;
        if (arena_pages_ > 0) {
            const int arena_slot = (int) (page % arena_pages_);
            if (l.page_id[(std::size_t) arena_slot] == page) {
                const std::uint8_t* p = arena_.data() +
                    ((std::size_t) slot * (std::size_t) arena_pages_ + (std::size_t) arena_slot) *
                        (std::size_t) page_bytes_ +
                    (std::size_t) ((row % cfg_.page_rows) * cfg_.key_bytes);
                std::memcpy(dst, p, (std::size_t) cfg_.key_bytes);
                continue;
            }
        }

        auto it = l.nvme.find(page);
        if (it == l.nvme.end()) return fail("missing");
        if (cold_page != page) {
            if (!io_->read_page(it->second, cold_.data(), (std::size_t) page_bytes_)) return fail("missing");
            cold_page = page;
        }
        const std::uint8_t* p = cold_.data() + (std::size_t) ((row % cfg_.page_rows) * cfg_.key_bytes);
        std::memcpy(dst, p, (std::size_t) cfg_.key_bytes);
    }

    *out = staging_.data();
    ++stats_.fetches;
    return true;
}

bool RawStore::pooled_through(int layer, int64_t row, int seq) const {
    if (!valid_slot(seq, layer)) return false;
    return row <= layers_[(std::size_t) slot_of(seq, layer)].pooled_mark;
}

int64_t RawStore::drop_pooled(int layer, int64_t through_row, int seq) {
    if (!valid_slot(seq, layer)) return 0;
    Layer& l = layers_[(std::size_t) slot_of(seq, layer)];
    if (l.next == 0) return 0;
    if (through_row > l.next - 1) through_row = l.next - 1;
    if (through_row < 0) return 0;
    if (through_row > l.pooled_mark) l.pooled_mark = through_row;

    int64_t freed = 0;

    // Cold pages entirely inside the pooled range.
    for (auto it = l.nvme.begin(); it != l.nvme.end();) {
        const int64_t page = it->first;
        if (page * cfg_.page_rows + cfg_.page_rows - 1 <= through_row) {
            l.nvme_order.erase(std::remove(l.nvme_order.begin(), l.nvme_order.end(), page),
                               l.nvme_order.end());
            free_page_id(it->second);
            it = l.nvme.erase(it);
            freed += cfg_.page_rows;
        } else {
            ++it;
        }
    }

    // Arena pages entirely inside the pooled range.
    for (int slot = 0; slot < arena_pages_; ++slot) {
        const int64_t page = l.page_id[(std::size_t) slot];
        if (page >= 0 && page * cfg_.page_rows + cfg_.page_rows - 1 <= through_row) {
            l.page_id[(std::size_t) slot] = -1;
            freed += cfg_.page_rows;
        }
    }

    stats_.drops += freed;
    staging_.clear();
    return freed;
}

int64_t RawStore::next_pos(int layer, int seq) const {
    return valid_slot(seq, layer) ? layers_[(std::size_t) slot_of(seq, layer)].next : 0;
}

RawStats RawStore::stats() const {
    RawStats s = stats_;
    s.ring_rows = 0;
    s.ram_rows = 0;
    s.nvme_rows = 0;
    for (const Layer& l : layers_) {
        const int64_t held = l.next < cfg_.ring_rows ? l.next : cfg_.ring_rows;
        s.ring_rows += held;
        const int64_t oldest = l.next - held;
        if (arena_pages_ > 0) {
            for (int slot = 0; slot < arena_pages_; ++slot) {
                const int64_t page = l.page_id[(std::size_t) slot];
                if (page < 0) continue;
                const int64_t lo = page * cfg_.page_rows;
                if (lo >= oldest) continue;
                const int64_t hi = lo + cfg_.page_rows;
                s.ram_rows += (hi < oldest ? hi : oldest) - lo;
            }
        }
        for (const auto& entry : l.nvme) {
            const int64_t lo = entry.first * cfg_.page_rows;
            if (lo >= oldest) continue;
            const int64_t hi = lo + cfg_.page_rows;
            s.nvme_rows += (hi < oldest ? hi : oldest) - lo;
        }
    }
    return s;
}

}  // namespace hyper::qwen4
