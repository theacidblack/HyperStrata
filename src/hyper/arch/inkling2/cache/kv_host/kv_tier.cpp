// src/hyper/arch/inkling2/cache/kv_host/kv_tier.cpp - Inkling2's host KV tier conductor.
// See kv_tier.hpp for the design; host-only bookkeeping, no CUDA, no device pointer.
#include "kv_tier.hpp"

#include <cstring>

namespace hyper {
namespace kv_host {

bool kv_tier_armed() {
    static const bool armed = [] {
        const char* v = std::getenv("HYPER_INKLING2_KV_TIER");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return armed;
}

bool KvTierInk::open(const Config& c, std::string& err) {
    close();
    if (c.layers <= 0 || c.max_blocks <= 0 || c.max_rows <= 0 || c.planes < 1 || c.planes > 4 ||
        c.slots_per_layer <= 0 || c.max_sequences <= 0) {
        err = "the inkling2 KV tier: bad shape (layers/blocks/rows/slots/sequences must be positive)";
        return false;
    }
    for (int p = 0; p < c.planes; ++p)
        if (c.plane_block[p] == 0) {
            err = "the inkling2 KV tier: plane " + std::to_string(p) + " has no block bytes";
            return false;
        }
    if (c.slots_per_layer < c.max_sequences) {
        err = "the inkling2 KV tier: " + std::to_string(c.slots_per_layer) +
              " slab slots cannot give each of " + std::to_string(c.max_sequences) +
              " sequences even one ring slot";
        return false;
    }
    // One fdec split is one block; the ring must hold at least one block per sequence or a
    // chunked decode attend cannot place even one split (blueprint §6 refusal law).
    if (c.slots_per_layer / c.max_sequences < 1) {
        err = "the inkling2 KV tier: the slab quota is empty";
        return false;
    }
    cfg_ = c;
    const int quota = slots_per_sequence();
    arenas_.reserve((size_t) c.max_sequences * (size_t) c.layers * (size_t) c.planes);
    for (int s = 0; s < c.max_sequences; ++s)
        for (int l = 0; l < c.layers; ++l)
            for (int p = 0; p < c.planes; ++p)
                arenas_.emplace_back(c.max_blocks, c.plane_block[p]);
    tables_.reserve((size_t) c.max_sequences * (size_t) c.layers);
    for (int s = 0; s < c.max_sequences; ++s)
        for (int l = 0; l < c.layers; ++l)
            tables_.emplace_back(quota, c.max_blocks, 1);
    on_ = true;
    return true;
}

void KvTierInk::close() {
    arenas_.clear();
    tables_.clear();
    stats_ = Stats{};
    epoch_ = 0;
    on_ = false;
}

Arena& KvTierInk::arena(int layer, int plane, int seq) {
    static Arena empty{0, 0};
    if (!on_ || layer < 0 || layer >= cfg_.layers || plane < 0 || plane >= cfg_.planes ||
        seq < 0 || seq >= cfg_.max_sequences)
        return empty;
    return arenas_[((size_t) seq * (size_t) cfg_.layers + (size_t) layer) * (size_t) cfg_.planes + (size_t) plane];
}

PageTable& KvTierInk::page_table(int layer, int seq) {
    static PageTable empty{1, 1, 1};
    if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences) return empty;
    return tables_[(size_t) seq * (size_t) cfg_.layers + (size_t) layer];
}

bool KvTierInk::append(int layer, int64_t pos, int n, const void* planes_h[4], int planes_n,
                       std::vector<int>& out_slab_rows, int seq) {
    if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences ||
        pos < 0 || n < 0 || pos + n > cfg_.max_rows || planes_n != cfg_.planes)
        return false;
    for (int p = 0; p < planes_n; ++p)
        if (planes_h[p] == nullptr) return false;
    PageTable& tab = page_table(layer, seq);
    const int quota = slots_per_sequence();
    const int base = seq * quota;
    int64_t at = pos;
    int left = n;
    while (left > 0) {
        const int block = (int) (at / kBlockRows);
        const int row = (int) (at % kBlockRows);
        const int take = left < kBlockRows - row ? left : kBlockRows - row;
        for (int p = 0; p < planes_n; ++p) {
            uint8_t* dst = arena(layer, p, seq).block_ptr(block);
            if (dst == nullptr) return false;
            const size_t row_bytes = cfg_.plane_block[p] / (size_t) kBlockRows;
            const uint8_t* src = (const uint8_t*) planes_h[p] + (size_t) (at - pos) * row_bytes;
            std::memcpy(dst + (size_t) row * row_bytes, src, (size_t) take * row_bytes);
        }
        // Ring-resident rows also go to the slab (the engine copies them); report the slab row.
        const int slot = tab.slot_of(block, 0);
        if (slot >= 0) {
            const int abs_slot = base + slot;
            for (int r = 0; r < take; ++r) out_slab_rows.push_back(abs_slot * kBlockRows + row + r);
        }
        at += take;
        left -= take;
    }
    return true;
}

int KvTierInk::ring_claim(int layer, int block, unsigned long long epoch, int seq) {
    if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences ||
        block < 0 || block >= cfg_.max_blocks) {
        ++stats_.overflow;
        return -1;
    }
    PageTable& tab = page_table(layer, seq);
    const int quota = slots_per_sequence();
    const int want = block % quota;  // Strata's static ring: block -> block % n_slots (local)
    if (tab.slot_of(block, 0) == want) {
        tab.mark_in_use(block, 0);
        ++stats_.hits;
        return seq * quota + want;
    }
    ++stats_.misses;
    // Claim exactly the ring slot (claim_ring), evicting its holder; a protected holder
    // refuses (-1, counted overflow): the chunk is refused, never answered from a wrong slot.
    const int got = tab.claim_ring(block, want, epoch, 0);
    if (got != want) {
        ++stats_.overflow;
        return -1;
    }
    ++stats_.claimed;
    return seq * quota + want;
}

bool KvTierInk::ring_resident(int layer, int block, int seq) const {
    if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences ||
        block < 0 || block >= cfg_.max_blocks)
        return false;
    const int quota = cfg_.slots_per_layer / cfg_.max_sequences;
    return const_cast<PageTable&>(tables_[(size_t) seq * (size_t) cfg_.layers + (size_t) layer])
               .slot_of(block, 0) == block % quota &&
           const_cast<PageTable&>(tables_[(size_t) seq * (size_t) cfg_.layers + (size_t) layer])
               .residence(block, 0) == Res::Vram;
}

int KvTierInk::place_ring(int layer, int block, unsigned long long epoch, int seq) {
    if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences ||
        block < 0 || block >= cfg_.max_blocks) {
        ++stats_.overflow;
        return -1;
    }
    const int quota = slots_per_sequence();
    const int want = block % quota;
    const int got = page_table(layer, seq).place_ring(block, want, epoch, 0);
    if (got != want) {
        ++stats_.overflow;
        return -1;
    }
    ++stats_.claimed;
    return seq * quota + want;
}

void KvTierInk::mark_resident(int layer, int block, int seq) {
    if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences) return;
    page_table(layer, seq).set_residence(block, Res::Vram, 0);
}

void KvTierInk::reset(int seq) {
    if (!on_ || seq < 0 || seq >= cfg_.max_sequences) return;
    for (int l = 0; l < cfg_.layers; ++l) page_table(l, seq).reset();
}

}  // namespace kv_host
}  // namespace hyper
