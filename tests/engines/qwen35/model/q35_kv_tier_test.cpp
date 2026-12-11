// Host-only 3-tier KV checks (HYPER_QWEN36_KV_TIER): no GPU, no model. Pins the ring claim, the
// append-always host write, overflow refusal, and reset - the host bookkeeping the chunked
// attend in model/qwen35.cpp drives. Fails if the tier migration is reverted.
#include "cache/kv_host/kv_tier.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_ring_and_append() {
    using namespace hyper::kv_host;
    KvTierQ35 tier;
    Config c;
    c.max_blocks = 8;                       // 8 * 1024 rows of context
    c.planes = 4;
    c.plane_block[0] = (size_t) kBlockRows * 256;   // kq bytes a block
    c.plane_block[1] = (size_t) kBlockRows * 16;    // ks
    c.plane_block[2] = (size_t) kBlockRows * 256;   // vq
    c.plane_block[3] = (size_t) kBlockRows * 16;    // vs
    c.layers = 2;
    c.slots_per_layer = 3;                  // ring of 3 for one sequence
    c.max_rows = 8 * kBlockRows;
    c.max_sequences = 1;
    std::string err;
    require(tier.open(c, err), "tier must open for a valid shape");

    // Append writes host always, across a block boundary.
    std::vector<uint8_t> kq((size_t) kBlockRows * 256, 0xAB), ks((size_t) kBlockRows * 16, 0xCD),
        vq((size_t) kBlockRows * 256, 0xEF), vs((size_t) kBlockRows * 16, 0x11);
    const void* planes_h[4] = {kq.data(), ks.data(), vq.data(), vs.data()};
    std::vector<int> rows;
    require(tier.append(0, kBlockRows - 4, 8, planes_h, 4, rows, 0), "append across a block boundary");
    const uint8_t* arena_kq = tier.arena(0, 0, 0).block_ptr(0);
    require(arena_kq != nullptr &&
                arena_kq[(size_t) (kBlockRows - 4) * 256] == 0xAB &&
                arena_kq[(size_t) (kBlockRows - 1) * 256] == 0xAB,
            "arena holds the appended rows");
    const uint8_t* arena_kq1 = tier.arena(0, 0, 0).block_ptr(1);
    require(arena_kq1 != nullptr && arena_kq1[0] == 0xAB && arena_kq1[3 * 256] == 0xAB,
            "second block holds its rows");

    // Out-of-range append is refused (nothing written).
    std::vector<int> dummy;
    require(!tier.append(0, 8 * kBlockRows, 1, planes_h, 4, dummy, 0), "append past the context is refused");
    require(!tier.append(0, 0, 1, planes_h, 4, dummy, 1), "append for an unknown sequence is refused");

    // Ring claims: block b -> slot b % 3, and an evicted holder demotes to Ram.
    require(tier.ring_claim(0, 0, 1, 0) == 0, "block 0 claims slot 0");
    require(tier.ring_claim(0, 1, 1, 0) == 1, "block 1 claims slot 1");
    require(tier.ring_claim(0, 2, 1, 0) == 2, "block 2 claims slot 2");
    tier.mark_resident(0, 0, 0);
    require(tier.page_table(0, 0).residence(0, 0) == Res::Vram, "block 0 is VRAM-resident");
    tier.page_table(0, 0).end_call();  // close the call window: slot 0 is evictable again
    require(tier.ring_claim(0, 3, 1, 0) == 0, "block 3 wraps to slot 0");
    require(tier.page_table(0, 0).residence(0, 0) == Res::Ram, "evicted block 0 demotes to Ram");
    require(tier.page_table(0, 0).residence(3, 0) != Res::Vram, "claim alone does not mark resident");
    tier.mark_resident(0, 3, 0);
    require(tier.ring_resident(0, 3, 0), "block 3 is ring-resident after mark");
    require(tier.ring_claim(0, 3, 2, 0) == 0, "re-claim hits the resident slot");

    // Overflow: a block outside the table is refused by name (slot -1, counted).
    const auto before = tier.stats().overflow;
    require(tier.ring_claim(0, 8, 3, 0) == -1, "block 8 overflows the table");
    require(tier.stats().overflow > before, "overflow is counted");

    // place_ring (the store path): claim + VRAM-resident in one step, so a block the store just
    // wrote never reads as Missing and triggers a spurious gather over live rows.
    require(tier.place_ring(0, 4, 4, 0) == 1, "block 4 places into slot 1");
    require(tier.slot_of(0, 4, 0) == 1, "slot_of reports the placed slot");
    require(tier.page_table(0, 0).residence(4, 0) == Res::Vram, "placed block is VRAM-resident at once");
    require(tier.ring_resident(0, 4, 0), "placed block is ring-resident");

    // Reset: every block Missing again.
    tier.reset(0);
    require(tier.page_table(0, 0).residence(3, 0) == Res::Missing, "reset clears residency");
    require(!tier.ring_resident(0, 3, 0), "no ring residency after reset");
}

void check_open_refusals() {
    using namespace hyper::kv_host;
    KvTierQ35 tier;
    std::string err;
    Config bad;
    bad.max_blocks = 8;
    bad.planes = 4;
    bad.plane_block[0] = (size_t) kBlockRows * 256;
    bad.layers = 1;
    bad.slots_per_layer = 0;
    bad.max_rows = 8 * kBlockRows;
    bad.max_sequences = 1;
    require(!tier.open(bad, err) && !err.empty(), "zero slots refused by name");
    require(!tier.on(), "a refused open leaves the tier off");
}
}  // namespace

int main() {
    try {
        check_ring_and_append();
        check_open_refusals();
        std::puts("PASS q35 kv tier: ring claim, append, overflow and reset");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
}
