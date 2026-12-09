// tests/core/qwen4_raw_store_test.cpp - the Qwen4 indexer's three-tier raw key store.
//
// A raw indexer key is written once and read once, when its four-row block is pooled.  The store keeps
// the newest rows in a VRAM ring, moves ring evictions into a pinned host arena, and spills whole arena
// pages to an abstract page I/O when the arena fills.  The dangerous parts are the tier boundaries: a
// row must be in exactly one of ring, arena or NVMe, a fetch must return the exact bytes of a range that
// crosses a tier, and a pooled page must be dropped without touching a page that still has live rows.
// Everything runs on host memory; the NVMe side is a memory-backed PageIo, so no card and no disk.
#include "../lib/check.hpp"
#include "attention/qsa/raw_store.hpp"
#include "attention/qsa/tier.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using hyper::qwen4::IdxPlan;
using hyper::qwen4::PageIo;
using hyper::qwen4::RawStats;
using hyper::qwen4::RawStore;
using hyper::qwen4::RawStoreConfig;
using hyper::qwen4::RawTier;
using hyper::qwen4::kQsaDim;
using hyper::qwen4::kQsaTopBlocks;
using hyper::qwen4::QsaCacheFmt;
using hyper::qwen4::idx_plan_refuse_name;
using hyper::qwen4::plan;
using hyper::qwen4::qsa_cache_fmt_name;
using hyper::qwen4::qsa_key_bytes;
using hyper::qwen4::ring_rows;
using hyper::test::check;
using hyper::test::check_eq;

// ----------------------------------------------------------------------------------------- page I/O

// The cold spill's backing for the test: pages by id in a host map, with traffic counters.
struct MemIo : PageIo {
    std::map<int64_t, std::vector<unsigned char>> pages;
    std::vector<int64_t> written;  // page ids in write order, to prove two layers do not alias
    int writes = 0;
    int reads = 0;

    bool write_page(int64_t page, const void* src, std::size_t bytes) override {
        std::vector<unsigned char> buf(bytes);
        std::memcpy(buf.data(), src, bytes);
        pages[page] = std::move(buf);
        written.push_back(page);
        ++writes;
        return true;
    }
    bool read_page(int64_t page, void* dst, std::size_t bytes) override {
        auto it = pages.find(page);
        if (it == pages.end()) return false;
        if (it->second.size() < bytes) return false;
        std::memcpy(dst, it->second.data(), bytes);
        ++reads;
        return true;
    }
};

// -------------------------------------------------------------------------------------- raw patterns

constexpr int kLayers = 2;
constexpr int kKeyBytes = 16;
constexpr int kRingRows = 8;
constexpr int kPageRows = 4;
constexpr int64_t kRamBytes = 256;   // 2 pages a layer at 64-byte pages
constexpr int64_t kNvmeBytes = 256;  // 2 cold pages a layer
constexpr int64_t kCtx = 64;

// The byte pattern depends on the layer as well as the row and the column, so a page id that two
// layers share cannot pass a fetch comparison: the bytes say which layer wrote them.
unsigned char pattern(int layer, int64_t row, int col) {
    return (unsigned char) ((layer * 131 + row * 37 + col * 11 + 5) & 0xFF);
}

// The four-row source buffer for one block at `row` on `layer`.
std::vector<unsigned char> block_bytes(int layer, int64_t row, int rows = kPageRows) {
    std::vector<unsigned char> buf((std::size_t) (rows * kKeyBytes));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < kKeyBytes; ++c) {
            buf[(std::size_t) (r * kKeyBytes + c)] = pattern(layer, row + r, c);
        }
    }
    return buf;
}

bool row_matches(const unsigned char* got, int layer, int64_t row) {
    for (int c = 0; c < kKeyBytes; ++c) {
        if (got[c] != pattern(layer, row, c)) return false;
    }
    return true;
}

struct Fixture {
    MemIo io;
    RawStore store;
    const char* why = nullptr;

    Fixture() {
        RawStoreConfig cfg;
        cfg.layers = kLayers;
        cfg.key_bytes = kKeyBytes;
        cfg.ring_rows = kRingRows;
        cfg.page_rows = kPageRows;
        cfg.ram_bytes = kRamBytes;
        cfg.nvme_bytes = kNvmeBytes;
        cfg.n_ctx = kCtx;
        store.init(cfg, &io, &why);
    }
};

bool append_block(RawStore& store, int layer, int64_t row, const char** why) {
    const std::vector<unsigned char> src = block_bytes(layer, row);
    return store.append(layer, row, kPageRows, src.data(), why);
}

// Fetch [first, last] and compare every row's bytes.  Returns false when the fetch itself failed.
bool fetch_exact(RawStore& store, int layer, int64_t first, int64_t last) {
    const void* out = nullptr;
    const char* why = nullptr;
    if (!store.fetch(layer, first, last, &out, &why)) return false;
    const unsigned char* p = static_cast<const unsigned char*>(out);
    for (int64_t row = first; row <= last; ++row) {
        if (!row_matches(p + (std::size_t) ((row - first) * kKeyBytes), layer, row)) return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------- plan

// Case 1: the plan's three raw tiers fill in order and their bytes still sum to the full raw set.
void test_plan_tiers() {
    const int contexts[2] = {131072, 1048576};
    const size_t mib = (size_t) 1024 * 1024;
    const size_t ram_budget = 256 * mib;
    const size_t nvme_budget = 512 * mib;

    for (int c = 0; c < 2; ++c) {
        const int ctx = contexts[c];
        for (int f = 0; f < 3; ++f) {
            const QsaCacheFmt fmt = f == 0 ? QsaCacheFmt::kQ4_0 : (f == 1 ? QsaCacheFmt::kQ8_0 : QsaCacheFmt::kF16);
            const int kb = qsa_key_bytes(kQsaDim, fmt);
            const int64_t blocks = ((int64_t) ctx + 3) / 4;
            const size_t pooled = (size_t) 11 * (size_t) blocks * (size_t) kb;
            const size_t window_ring = (size_t) 11 * (size_t) (4 * kQsaTopBlocks) * (size_t) kb;

            const IdxPlan p = plan(ctx, 11, 4, kb, pooled + window_ring, ram_budget, nvme_budget);
            check(p.ok, "plan: the three-tier split is planned");
            check_eq((long long) p.pooled_vram_bytes, (long long) pooled, "plan: pooled bytes are the layout's");
            check_eq((long long) p.raw_host_bytes, (long long) (size_t) 11 * (size_t) ctx * (size_t) kb,
                     "plan: raw host bytes are the full set");
            check_eq(ring_rows(p), 4 * kQsaTopBlocks, "plan: the ring is one QSA window at this budget");
            check_eq((long long) p.raw_ring_bytes + (long long) p.raw_ram_bytes +
                         (long long) p.raw_nvme_bytes + (long long) p.raw_unbacked_bytes,
                     (long long) p.raw_host_bytes, "plan: ring + ram + nvme + unbacked = the full raw set");
            check(p.raw_ram_rows >= 0 && p.raw_nvme_rows >= 0, "plan: tier rows are not negative");

            // The 131k q4_0 figures the brief quotes: 24.75 MiB pooled and 99 MiB raw.
            if (ctx == 131072 && f == 0) {
                check_eq((long long) pooled, 25952256, "plan: 131k q4_0 pooled is 24.75 MiB");
                check_eq((long long) p.raw_host_bytes, 103809024, "plan: 131k q4_0 raw is 99 MiB");
            }
        }
    }
}

// Case 2: the tier figures printed for the report, both contexts and all three formats.
void test_plan_report() {
    const int contexts[2] = {131072, 1048576};
    const size_t mib = (size_t) 1024 * 1024;
    const size_t ram_budget = 256 * mib;
    const size_t nvme_budget = 512 * mib;
    std::printf("context  fmt   pooled    ring      ram       nvme      unbacked   (MiB)\n");
    for (int c = 0; c < 2; ++c) {
        const int ctx = contexts[c];
        for (int f = 0; f < 3; ++f) {
            const QsaCacheFmt fmt = f == 0 ? QsaCacheFmt::kQ4_0 : (f == 1 ? QsaCacheFmt::kQ8_0 : QsaCacheFmt::kF16);
            const int kb = qsa_key_bytes(kQsaDim, fmt);
            const int64_t blocks = ((int64_t) ctx + 3) / 4;
            const size_t pooled = (size_t) 11 * (size_t) blocks * (size_t) kb;
            const size_t window_ring = (size_t) 11 * (size_t) (4 * kQsaTopBlocks) * (size_t) kb;
            const IdxPlan p = plan(ctx, 11, 4, kb, pooled + window_ring, ram_budget, nvme_budget);
            check(p.ok, "report: planned");
            std::printf("%7d  %-5s %9.2f %9.2f %9.2f %9.2f %9.2f\n", ctx, qsa_cache_fmt_name(fmt),
                        (double) p.pooled_vram_bytes / (double) mib, (double) p.raw_ring_bytes / (double) mib,
                        (double) p.raw_ram_bytes / (double) mib, (double) p.raw_nvme_bytes / (double) mib,
                        (double) p.raw_unbacked_bytes / (double) mib);
        }
    }
}

// Case 3: a short RAM or NVMe budget is not a refusal; it just moves rows to the tier below.
void test_plan_short_host() {
    const int ctx = 1048576;
    const int kb = 72;
    const int64_t blocks = (int64_t) ctx / 4;
    const size_t pooled = (size_t) 11 * (size_t) blocks * (size_t) kb;
    const size_t window_ring = (size_t) 11 * (size_t) (4 * kQsaTopBlocks) * (size_t) kb;

    const IdxPlan bare = plan(ctx, 11, 4, kb, pooled + window_ring, 0, 0);
    check(bare.ok, "short: no host budget is still planned");
    check_eq((long long) bare.raw_ram_bytes, 0, "short: no RAM rows without a RAM budget");
    check_eq((long long) bare.raw_nvme_bytes, 0, "short: no NVMe rows without an NVMe budget");
    check(bare.raw_unbacked_bytes > 0, "short: the rest is reported unbacked");

    const IdxPlan vram = plan(ctx, 11, 4, kb, pooled + window_ring - 1, 0, 0);
    check(!vram.ok && idx_plan_refuse_name(vram) != nullptr &&
              std::string(idx_plan_refuse_name(vram)) == "vram_budget",
          "short: a VRAM budget below pooled plus one ring is refused by name");
}

// ----------------------------------------------------------------------------------------- store

// Case 4: a full ring wraps into the host arena, and the arena fills page by page.
void test_wrap_and_spill() {
    Fixture fx;
    const char* why = nullptr;
    check(fx.store.init(RawStoreConfig{}, nullptr, &why) == false, "store: a default (zero) shape is refused");

    // Rows 0..11 on both layers: page 0 has left the ring for the arena, rows 4..11 stay in the ring.
    for (int64_t row = 0; row < 12; row += 4) {
        for (int l = 0; l < kLayers; ++l) {
            check(append_block(fx.store, l, row, &why), "wrap: append succeeds");
        }
    }
    check_eq(fx.store.next_pos(0), 12, "wrap: rows 0..11 appended");
    check(fx.store.tier_of(0, 0) == RawTier::kRam, "wrap: the first evicted row is in the arena");
    check(fx.store.tier_of(0, 3) == RawTier::kRam, "wrap: the last row of page 0 is in the arena");
    check(fx.store.tier_of(0, 4) == RawTier::kVram, "wrap: page 1 has not left the ring yet");
    check(fx.store.tier_of(0, 8) == RawTier::kVram, "wrap: the newest rows are in the ring");
    check(fx.store.tier_of(0, 11) == RawTier::kVram, "wrap: the last appended row is in the ring");

    RawStats s = fx.store.stats();
    check_eq(s.ring_rows, 8 * kLayers, "wrap: eight ring rows a layer");
    check_eq(s.ram_rows, 4 * kLayers, "wrap: four arena rows a layer");
    check_eq(s.nvme_rows, 0, "wrap: nothing spilled yet");
    check_eq(s.spills, 0, "wrap: no spill before the arena wraps");

    // Rows 12..19: page 2 needs the arena, its slot still holds page 0, so page 0 goes cold.
    for (int64_t row = 12; row < 20; row += 4) {
        for (int l = 0; l < kLayers; ++l) {
            check(append_block(fx.store, l, row, &why), "spill: append succeeds");
        }
    }
    check(fx.store.tier_of(0, 0) == RawTier::kNvme, "spill: page 0 is now on NVMe");
    check(fx.store.tier_of(0, 4) == RawTier::kRam, "spill: page 1 still in the arena");
    check(fx.store.tier_of(0, 8) == RawTier::kRam, "spill: page 2 took the freed arena slot");
    check(fx.store.tier_of(0, 12) == RawTier::kVram, "spill: rows 12..19 are in the ring");
    check(fx.store.tier_of(0, 19) == RawTier::kVram, "spill: the last row is in the ring");

    s = fx.store.stats();
    check_eq(s.spills, kLayers, "spill: one page spilled a layer");
    check_eq(s.nvme_rows, 4 * kLayers, "spill: one cold page a layer");
    check_eq(fx.io.writes, kLayers, "spill: PageIo saw one write a layer");
}

// Case 5: fetch returns the exact bytes for a ring hit, an arena hit and a cold NVMe hit, and for a
// range that crosses a tier boundary.
void test_fetch_exact() {
    Fixture fx;
    const char* why = nullptr;
    for (int64_t row = 0; row < 20; row += 4) {
        for (int l = 0; l < kLayers; ++l) {
            check(append_block(fx.store, l, row, &why), "fetch: append succeeds");
        }
    }

    check(fetch_exact(fx.store, 0, 16, 19), "fetch: a ring range is exact");
    check(fetch_exact(fx.store, 1, 12, 15), "fetch: a ring range on the second layer is exact");
    check(fetch_exact(fx.store, 0, 4, 7), "fetch: an arena range is exact");
    check(fetch_exact(fx.store, 0, 0, 3), "fetch: a cold NVMe range is exact");
    check(fx.io.reads > 0, "fetch: a cold range read from PageIo");
    check(fetch_exact(fx.store, 0, 3, 4), "fetch: a cold-to-arena range is exact");
    check(fetch_exact(fx.store, 0, 6, 10), "fetch: an arena-to-arena range is exact");
    check(fetch_exact(fx.store, 0, 18, 19), "fetch: a non-wrapping ring range is exact");
    // Rows 15..16 leave the ring through its seam (slot 7 then slot 0), so this range is assembled.
    check(fetch_exact(fx.store, 0, 15, 16), "fetch: a ring range across the seam is exact");
}

// Case 5b: two layers spill their own page 0 into the one backing file.  Each gets its own page id,
// and both read back their exact bytes.  On a per-layer id counter both layers would write id 0 and
// the second spill would silently overwrite the first; the layer-dependent pattern makes that a
// fetch mismatch rather than a passing test.
void test_layers_do_not_alias() {
    Fixture fx;
    const char* why = nullptr;
    // Fill both layers past the arena so page 0 leaves it and spills.
    for (int64_t row = 0; row < 20; row += 4) {
        for (int l = 0; l < kLayers; ++l) {
            check(append_block(fx.store, l, row, &why), "alias: append succeeds");
        }
    }
    check(fx.store.tier_of(0, 0) == RawTier::kNvme, "alias: layer 0 page 0 is cold");
    check(fx.store.tier_of(1, 0) == RawTier::kNvme, "alias: layer 1 page 0 is cold");

    // Both cold pages must survive the second spill and return their own bytes.
    check(fetch_exact(fx.store, 0, 0, 3), "alias: layer 0 cold page reads back exact");
    check(fetch_exact(fx.store, 1, 0, 3), "alias: layer 1 cold page reads back exact");

    // The two layers' page ids must be disjoint: one file, two tenants.
    check(fx.io.written.size() >= (std::size_t) kLayers, "alias: both layers wrote a cold page");
    check(fx.io.written[0] != fx.io.written[1], "alias: two layers got different page ids");
    std::map<int64_t, int> owners;
    for (int64_t id : fx.io.written) owners[id]++;
    check(owners.size() == fx.io.written.size(), "alias: no cold page id was shared between spills");
}

// Case 6: tier_of is right for every row, and a row no tier holds is Missing.
void test_tier_of() {
    Fixture fx;
    const char* why = nullptr;
    for (int64_t row = 0; row < 20; row += 4) {
        for (int l = 0; l < kLayers; ++l) {
            check(append_block(fx.store, l, row, &why), "tier: append succeeds");
        }
    }
    for (int64_t row = 0; row < 4; ++row) check(fx.store.tier_of(0, row) == RawTier::kNvme, "tier: page 0 is cold");
    for (int64_t row = 4; row < 12; ++row) check(fx.store.tier_of(0, row) == RawTier::kRam, "tier: pages 1..2 are warm");
    for (int64_t row = 12; row < 20; ++row) check(fx.store.tier_of(0, row) == RawTier::kVram, "tier: rows 12..19 are in the ring");
    check(fx.store.tier_of(0, 20) == RawTier::kMissing, "tier: a row past the append is missing");
    check(fx.store.tier_of(0, -1) == RawTier::kMissing, "tier: a negative row is missing");
    check(fx.store.tier_of(kLayers, 0) == RawTier::kMissing, "tier: a bad layer is missing");
}

// Case 7: drop_pooled frees a page only when every row of it is pooled, and only its own pages.
void test_drop_pooled() {
    Fixture fx;
    const char* why = nullptr;
    for (int64_t row = 0; row < 24; row += 4) {
        for (int l = 0; l < kLayers; ++l) {
            check(append_block(fx.store, l, row, &why), "drop: append succeeds");
        }
    }
    // Rows 0..3 cold (page 0), 4..7 cold (page 1), 8..11 warm, 12..15 warm, 16..23 ring.
    check(fx.store.tier_of(0, 0) == RawTier::kNvme, "drop: page 0 is cold");
    check(fx.store.tier_of(0, 4) == RawTier::kNvme, "drop: page 1 is cold");

    const RawStats before = fx.store.stats();
    check_eq(fx.store.drop_pooled(0, 0), 0, "drop: a partial page is not freed");
    check_eq(fx.store.stats().drops, before.drops, "drop: a partial drop frees nothing");
    check(fx.store.tier_of(0, 0) == RawTier::kNvme, "drop: the cold page survives a partial drop");
    check(fx.store.pooled_through(0, 0), "drop: the through mark advanced");

    check_eq(fx.store.drop_pooled(0, 3), kPageRows, "drop: page 0 is freed once fully pooled");
    check(fx.store.tier_of(0, 0) == RawTier::kMissing, "drop: the freed page is gone");
    check(fx.store.tier_of(0, 4) == RawTier::kNvme, "drop: page 1 is not touched");
    check(fx.store.tier_of(0, 8) == RawTier::kRam, "drop: a warm page survives");
    check_eq(fx.store.drop_pooled(1, 3), kPageRows, "drop: the second layer frees its own page");

    check_eq(fx.store.drop_pooled(0, 11), kPageRows * 2, "drop: pages 1 and 2 free together");
    check(fx.store.tier_of(0, 4) == RawTier::kMissing, "drop: cold page 1 is gone");
    check(fx.store.tier_of(0, 8) == RawTier::kMissing, "drop: warm page 2 is gone");
    check(fx.store.tier_of(0, 12) == RawTier::kRam, "drop: page 3 is still warm");
    check(fx.store.tier_of(0, 16) == RawTier::kVram, "drop: the ring is untouched");

    check(fx.store.stats().drops >= kPageRows * 3, "drop: the drop counter moved");
    check_eq(fx.store.drop_pooled(99, 0), 0, "drop: a bad layer frees nothing");
}

// Case 8: a fetch of a row no tier holds fails by name, and a bad append is refused by name.
void test_refusals() {
    Fixture fx;
    const char* why = nullptr;
    for (int64_t row = 0; row < 12; row += 4) {
        for (int l = 0; l < kLayers; ++l) {
            check(append_block(fx.store, l, row, &why), "refuse: append succeeds");
        }
    }
    const void* out = nullptr;
    why = nullptr;
    check(!fx.store.fetch(0, 12, 12, &out, &why), "refuse: a row past the append is refused");
    check(why != nullptr && std::string(why) == "missing", "refuse: the fetch names the missing row");
    why = nullptr;
    check(!fx.store.fetch(0, 4, 3, &out, &why) && why != nullptr && std::string(why) == "range",
          "refuse: a reversed range is refused by name");
    why = nullptr;
    check(!fx.store.fetch(kLayers, 0, 0, &out, &why) && why != nullptr && std::string(why) == "layer",
          "refuse: a bad layer is refused by name");

    const std::vector<unsigned char> src = block_bytes(0, 0);
    why = nullptr;
    check(!fx.store.append(0, 20, 4, src.data(), &why) && why != nullptr && std::string(why) == "pos_order",
          "refuse: an out-of-order append is refused by name");
    why = nullptr;
    check(!fx.store.append(0, 12, 100, src.data(), &why) && why != nullptr && std::string(why) == "capacity",
          "refuse: an append past the context is refused by name");
    why = nullptr;
    check(!fx.store.append(0, 12, 4, nullptr, &why) && why != nullptr && std::string(why) == "range",
          "refuse: a null source is refused by name");

    // Init refusals.
    RawStoreConfig bad;
    bad.layers = 0;
    check(!fx.store.init(bad, &fx.io, &why), "refuse: zero layers is refused");
    bad = RawStoreConfig{};
    bad.layers = 1;
    bad.key_bytes = 16;
    bad.ring_rows = 8;
    bad.page_rows = 4;
    bad.n_ctx = 64;
    bad.nvme_bytes = 256;
    why = nullptr;
    check(!fx.store.init(bad, nullptr, &why) && why != nullptr && std::string(why) == "page_io",
          "refuse: a cold tier with no PageIo is refused by name");

    // A spilling layer needs at least one cold page; a budget below that is refused by name.
    bad = RawStoreConfig{};
    bad.layers = 1;
    bad.key_bytes = 16;
    bad.ring_rows = 8;
    bad.page_rows = 4;
    bad.ram_bytes = 256;   // an arena exists, so rows past it may spill
    bad.nvme_bytes = 32;   // less than one 64-byte page
    bad.n_ctx = 64;
    why = nullptr;
    check(!fx.store.init(bad, &fx.io, &why) && why != nullptr && std::string(why) == "nvme_budget",
          "refuse: a cold budget below one page a spilling layer is refused by name");

    // With no arena there is nothing to spill, so a zero cold budget is not a refusal.
    bad = RawStoreConfig{};
    bad.layers = 1;
    bad.key_bytes = 16;
    bad.ring_rows = 8;
    bad.page_rows = 4;
    bad.ram_bytes = 0;
    bad.nvme_bytes = 0;
    bad.n_ctx = 64;
    why = nullptr;
    check(fx.store.init(bad, nullptr, &why), "refuse: no arena and no cold tier is still a valid store");
}

}  // namespace

int main() {
    test_plan_tiers();
    test_plan_report();
    test_plan_short_host();
    test_wrap_and_spill();
    test_fetch_exact();
    test_layers_do_not_alias();
    test_tier_of();
    test_drop_pooled();
    test_refusals();
    return hyper::test::report("qwen4_raw_store_test");
}
