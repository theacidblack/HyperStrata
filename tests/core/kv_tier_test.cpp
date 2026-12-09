// tests/core/kv_tier_test.cpp - the host KV tier's conductor, host only.
//
// The tier owns, per layer, four host planes and one page table.  The dangerous parts are the
// accounting and the mapping: host bytes are written even when a block is not in the slab, a
// position's slab address must be exact, an oversubscribed selection must overflow rather than
// evict a block it is using, and a refused append must write nothing.  These tests pin every one
// of those on plain host memory: no card, no model, no CUDA, no I/O.
#include "../lib/check.hpp"
#include "cache/kv_host/kv_tier.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::kv_host::Claim;
using hyper::kv_host::Config;
using hyper::kv_host::KvTier;
using hyper::kv_host::Stats;

Config make_config(int max_blocks, size_t bpb, int layers, int slots, int max_rows) {
    Config c{};
    c.max_blocks = max_blocks;
    for (int p = 0; p < 4; ++p) c.plane_block[p] = bpb;
    c.layers = layers;
    c.slots_per_layer = slots;
    c.max_rows = max_rows;
    return c;
}

// Four distinct plane sizes: kq, ks, vq, vs.
Config make_planes(int max_blocks, size_t kq, size_t ks, size_t vq, size_t vs,
                   int layers, int slots, int max_rows) {
    Config c = make_config(max_blocks, kq, layers, slots, max_rows);
    c.plane_block[1] = ks;
    c.plane_block[2] = vq;
    c.plane_block[3] = vs;
    return c;
}

bool open_ok(KvTier& t, const Config& c) {
    std::string err;
    const bool ok = t.open(c, err);
    check(ok, "open: a good config is accepted");
    check(err.empty(), "open: no error text on success");
    return ok;
}

// A recognisable byte pattern, distinct per plane and per row.
std::vector<uint8_t> pattern(int seed, size_t n) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>((seed * 37 + static_cast<int>(i) * 11) & 0xFF);
    return v;
}

bool row_equals(KvTier& t, int layer, int plane, int block, int row,
                const std::vector<uint8_t>& src, size_t row_bytes) {
    const uint8_t* p = t.arena(layer, plane).block_ptr(block);
    if (p == nullptr) return false;
    for (size_t i = 0; i < row_bytes; ++i) {
        if (p[static_cast<size_t>(row) * row_bytes + i] != src[i]) return false;
    }
    return true;
}

bool row_is_zero(KvTier& t, int layer, int plane, int block, int row, size_t row_bytes) {
    const uint8_t* p = t.arena(layer, plane).block_ptr(block);
    if (p == nullptr) return false;
    for (size_t i = 0; i < row_bytes; ++i) {
        if (p[static_cast<size_t>(row) * row_bytes + i] != 0) return false;
    }
    return true;
}

// Case 1: the size arithmetic, at the two contexts the engine ships and can reach.
void test_open_arithmetic() {
    const long long contexts[2] = {131072, 1048576};
    const size_t plane[4] = {1024, 128, 1024, 128};
    for (int k = 0; k < 2; ++k) {
        const int max_rows = static_cast<int>(contexts[k]);
        const int max_blocks = max_rows / 4;
        const int layers = 1;
        const int slots = 512;

        KvTier t;
        check(open_ok(t, make_planes(max_blocks, plane[0], plane[1], plane[2], plane[3],
                                     layers, slots, max_rows)),
              "arithmetic: opens at the shipped context");
        check(t.on(), "arithmetic: on after open");
        check_eq(t.layers(), layers, "arithmetic: layers");
        check_eq(t.slots_per_layer(), slots, "arithmetic: slots");
        check_eq(t.max_blocks(), max_blocks, "arithmetic: max blocks");
        check_eq(t.max_rows(), max_rows, "arithmetic: max rows");

        const size_t slot_bytes = plane[0] + plane[1] + plane[2] + plane[3];
        const size_t want_host =
            static_cast<size_t>(layers) * static_cast<size_t>(max_blocks) * slot_bytes;
        const size_t want_vram =
            static_cast<size_t>(layers) * static_cast<size_t>(slots) * slot_bytes;
        check_eq(static_cast<long long>(t.host_bytes()), static_cast<long long>(want_host),
                 "arithmetic: host bytes = layers * max_blocks * slot_bytes");
        check_eq(static_cast<long long>(t.vram_bytes()), static_cast<long long>(want_vram),
                 "arithmetic: vram bytes = layers * slots * slot_bytes");

        check_eq(t.arena(0, 0).blocks(), max_blocks, "arithmetic: plane arena holds max_blocks");
        for (int p = 0; p < 4; ++p) {
            check_eq(static_cast<long long>(t.arena(0, p).bytes_per_block()),
                     static_cast<long long>(plane[p]), "arithmetic: each plane has its own block size");
        }
        check_eq(t.page_table(0).slots(), slots, "arithmetic: page table slots");
        check_eq(t.page_table(0).max_blocks(), max_blocks, "arithmetic: page table block space");
    }
}

// Case 1b: the f16 shape - two planes (keys, vals); trailing plane_block entries are zero.
void test_f16_two_plane() {
    const long long contexts[2] = {131072, 1048576};
    const size_t plane[2] = {4096, 4096};
    for (int k = 0; k < 2; ++k) {
        const int max_rows = static_cast<int>(contexts[k]);
        const int max_blocks = max_rows / 4;
        const int layers = 1;
        const int slots = 512;

        Config c = make_planes(max_blocks, plane[0], plane[1], 0, 0, layers, slots, max_rows);
        c.planes = 2;

        KvTier t;
        check(open_ok(t, c), "f16: opens with two planes and zero trailing sizes");
        const size_t slot_bytes = plane[0] + plane[1];
        check_eq(static_cast<long long>(t.host_bytes()),
                 static_cast<long long>(static_cast<size_t>(layers) *
                                        static_cast<size_t>(max_blocks) * slot_bytes),
                 "f16: host bytes = layers * max_blocks * slot_bytes");
        check_eq(static_cast<long long>(t.vram_bytes()),
                 static_cast<long long>(static_cast<size_t>(layers) *
                                        static_cast<size_t>(slots) * slot_bytes),
                 "f16: vram bytes = layers * slots * slot_bytes");
        check_eq(t.arena(0, 0).blocks(), max_blocks, "f16: keys arena holds max_blocks");
        check_eq(t.arena(0, 1).blocks(), max_blocks, "f16: vals arena holds max_blocks");
        check_eq(t.arena(0, 2).blocks(), 0, "f16: an unused plane is empty");
        check_eq(t.arena(0, 3).blocks(), 0, "f16: an unused plane is empty");
    }

    // An append writes only the two used planes; null trailing pointers are ignored.
    const int mb = 16;
    Config c = make_planes(mb, 4096, 4096, 0, 0, 1, 4, mb * 4);
    c.planes = 2;
    KvTier t;
    check(open_ok(t, c), "f16: append tier opens");
    const size_t row_bytes = 4096 / 4;
    const std::vector<uint8_t> keys = pattern(1, row_bytes);
    const std::vector<uint8_t> vals = pattern(2, row_bytes);
    std::vector<Claim> out;
    check(t.append(0, 5, 1, keys.data(), vals.data(), nullptr, nullptr, out),
          "f16: append accepts null unused planes");
    check(row_equals(t, 0, 0, 1, 1, keys, row_bytes), "f16: keys written to their block row");
    check(row_equals(t, 0, 1, 1, 1, vals, row_bytes), "f16: vals written to their block row");
}

// Case 2: append writes the host planes even when the block is not resident, and claims nothing.
void test_append_host_only() {
    const int mb = 16;
    const size_t plane[4] = {64, 16, 48, 8};
    const size_t rb[4] = {plane[0] / 4, plane[1] / 4, plane[2] / 4, plane[3] / 4};
    KvTier t;
    check(open_ok(t, make_planes(mb, plane[0], plane[1], plane[2], plane[3], 1, 4, mb * 4)),
          "append: opens");

    const std::vector<uint8_t> kq = pattern(1, rb[0]);
    const std::vector<uint8_t> ks = pattern(2, rb[1]);
    const std::vector<uint8_t> vq = pattern(3, rb[2]);
    const std::vector<uint8_t> vs = pattern(4, rb[3]);

    std::vector<Claim> out;
    const int pos = 5;  // block 1, row 1
    check(t.append(0, pos, 1, kq.data(), ks.data(), vq.data(), vs.data(), out),
          "append: a valid row is accepted");
    check(out.empty(), "append: a non-resident block produces no claim");

    check(row_equals(t, 0, 0, 1, 1, kq, rb[0]), "append: kq written to its block row");
    check(row_equals(t, 0, 1, 1, 1, ks, rb[1]), "append: ks written to its block row");
    check(row_equals(t, 0, 2, 1, 1, vq, rb[2]), "append: vq written to its block row");
    check(row_equals(t, 0, 3, 1, 1, vs, rb[3]), "append: vs written to its block row");
    check(row_is_zero(t, 0, 0, 1, 0, rb[0]), "append: the row before is untouched");
    check(row_is_zero(t, 0, 0, 2, 0, rb[0]), "append: the next block is untouched");

    // A row crossing a block boundary lands in two blocks.
    std::vector<uint8_t> kq2 = pattern(9, rb[0] * 2);
    std::vector<uint8_t> ks2 = pattern(10, rb[1] * 2);
    std::vector<uint8_t> vq2 = pattern(11, rb[2] * 2);
    std::vector<uint8_t> vs2 = pattern(12, rb[3] * 2);
    check(t.append(0, 7, 2, kq2.data(), ks2.data(), vq2.data(), vs2.data(), out),
          "append: a two-row range is accepted");
    // row 7 is block 1 row 3, row 8 is block 2 row 0.
    std::vector<uint8_t> first(kq2.begin(), kq2.begin() + rb[0]);
    std::vector<uint8_t> second(kq2.begin() + rb[0], kq2.begin() + 2 * rb[0]);
    check(row_equals(t, 0, 0, 1, 3, first, rb[0]), "append: first row of the range");
    check(row_equals(t, 0, 0, 2, 0, second, rb[0]), "append: second row of the range");
}

// Case 3: a refused append writes nothing - bad layer, bad position, bad plane.
void test_append_refusals() {
    const int mb = 8;
    const size_t bpb = 32;
    const size_t row_bytes = bpb / 4;
    KvTier t;
    check(open_ok(t, make_config(mb, bpb, 1, 2, mb * 4)), "refuse: opens");

    const std::vector<uint8_t> src = pattern(5, row_bytes * 2);
    std::vector<Claim> out;

    check(!t.append(1, 0, 1, src.data(), src.data(), src.data(), src.data(), out),
          "refuse: a bad layer is refused");
    check(!t.append(0, -1, 1, src.data(), src.data(), src.data(), src.data(), out),
          "refuse: a negative position is refused");

    // One valid row and one past the block space: the whole append is refused, nothing written.
    check(!t.append(0, mb * 4 - 1, 2, src.data(), src.data(), src.data(), src.data(), out),
          "refuse: a range past the block space is refused");
    check(row_is_zero(t, 0, 0, mb - 1, 3, row_bytes), "refuse: the valid part was not written");
    check(row_is_zero(t, 0, 0, 0, 0, row_bytes), "refuse: nothing else was written");

    check(!t.append(0, 0, 1, nullptr, src.data(), src.data(), src.data(), out),
          "refuse: a null plane is refused");
    check(row_is_zero(t, 0, 0, 0, 0, row_bytes), "refuse: a null plane wrote nothing");
}

// Case 4: after a resolve the block is resident, append claims it with the right slab row, and a
// second resolve of the same selection claims nothing.
void test_resolve_then_append() {
    const int mb = 16;
    const size_t bpb = 64;
    const size_t row_bytes = bpb / 4;
    KvTier t;
    check(open_ok(t, make_config(mb, bpb, 1, 4, mb * 4)), "resolve: opens");

    std::vector<int32_t> rs(mb * 4, -1);
    Claim claims[8];
    const int32_t sel[1] = {2};
    const int n = t.resolve(0, sel, 1, 0, mb * 4 - 1, 1, rs.data(), claims, 8);
    check_eq(n, 1, "resolve: one block claimed");
    check(t.page_table(0).resident(2), "resolve: the block is resident");
    const int slot = t.page_table(0).slot_of(2);
    check(slot >= 0, "resolve: the block has a slot");
    check_eq(claims[0].block, 2, "resolve: the claim names the block");
    check_eq(claims[0].slot, slot, "resolve: the claim names the slot");

    for (int pos = 8; pos < 12; ++pos) {
        check_eq(rs[pos], slot * 4 + (pos % 4), "resolve: row_slot maps every position");
    }

    // append now reports the resident row.
    const std::vector<uint8_t> kq = pattern(1, row_bytes);
    const std::vector<uint8_t> ks = pattern(2, row_bytes);
    const std::vector<uint8_t> vq = pattern(3, row_bytes);
    const std::vector<uint8_t> vs = pattern(4, row_bytes);
    std::vector<Claim> out;
    check(t.append(0, 9, 1, kq.data(), ks.data(), vq.data(), vs.data(), out),
          "resolve: append after resolve is accepted");
    check_eq(static_cast<long long>(out.size()), 1, "resolve: one claim for the resident row");
    check_eq(out[0].block, 2, "resolve: append claim names the block");
    check_eq(out[0].slot, slot * 4 + 1, "resolve: append claim names the slab row");

    const int again = t.resolve(0, sel, 1, 0, mb * 4 - 1, 2, rs.data(), claims, 8);
    check_eq(again, 0, "resolve: the second selection claims nothing (hits)");
    const Stats s = t.stats();
    check(s.hits >= 1, "resolve: the second call counted a hit");
    check_eq(s.claimed, 1, "resolve: one claim counted in total");
}

// Case 5: 513 blocks into 512 slots - the 513th overflows, no in-use block is evicted.
void test_overflow() {
    const int mb = 600;
    const int slots = 512;
    const size_t bpb = 16;
    KvTier t;
    check(open_ok(t, make_config(mb, bpb, 1, slots, mb * 4)), "overflow: opens");

    std::vector<int32_t> sel(513);
    for (int i = 0; i < 513; ++i) sel[static_cast<size_t>(i)] = i;

    std::vector<int32_t> rs(mb * 4, -1);
    std::vector<Claim> out(600);
    const int claimed = t.resolve(0, sel.data(), 513, 0, mb * 4 - 1, 1, rs.data(), out.data(), 600);
    check_eq(claimed, slots, "overflow: exactly the slab was claimed");
    check_eq(t.page_table(0).overflow(), 1, "overflow: the 513th counted as overflow");
    check_eq(t.page_table(0).evictions(), 0, "overflow: nothing was evicted");
    check(!t.page_table(0).resident(512), "overflow: the 513th is not resident");

    bool all_first = true;
    for (int b = 0; b < slots; ++b) all_first = all_first && t.page_table(0).resident(b);
    check(all_first, "overflow: every earlier block kept its slot");

    bool last_absent = true;
    for (int pos = 512 * 4; pos < 513 * 4; ++pos) last_absent = last_absent && rs[static_cast<size_t>(pos)] == -1;
    check(last_absent, "overflow: the overflowed block's positions stay -1");
}

// Case 6: after end_call the victim is the oldest epoch, and the choice is deterministic.
void test_victim_oldest() {
    const int mb = 16;
    const size_t bpb = 16;
    KvTier t;
    check(open_ok(t, make_config(mb, bpb, 1, 4, mb * 4)), "victim: opens");

    std::vector<int32_t> rs(mb * 4, -1);
    Claim claims[4];
    const int32_t b0[1] = {0};
    const int32_t b1[1] = {1};
    const int32_t b2[1] = {2};
    t.resolve(0, b0, 1, 0, mb * 4 - 1, 10, rs.data(), claims, 4);
    t.resolve(0, b1, 1, 0, mb * 4 - 1, 20, rs.data(), claims, 4);
    t.resolve(0, b2, 1, 0, mb * 4 - 1, 30, rs.data(), claims, 4);

    const int oldest = t.page_table(0).slot_of(0);
    const int v = t.page_table(0).victim();
    check_eq(v, oldest, "victim: the oldest epoch is chosen");

    // The same script on a second tier makes the same choice.
    KvTier t2;
    check(open_ok(t2, make_config(mb, bpb, 1, 4, mb * 4)), "victim: second tier opens");
    std::vector<int32_t> rs2(mb * 4, -1);
    t2.resolve(0, b0, 1, 0, mb * 4 - 1, 10, rs2.data(), claims, 4);
    t2.resolve(0, b1, 1, 0, mb * 4 - 1, 20, rs2.data(), claims, 4);
    t2.resolve(0, b2, 1, 0, mb * 4 - 1, 30, rs2.data(), claims, 4);
    check_eq(t2.page_table(0).victim(), v, "victim: the same state picks the same slot");
}

// Case 7: row_slot maps every position of every selected block.  tf/tl is the trailing-block hint,
// not a window: sel is authoritative, so a band that covers only part of a block still maps all of it.
void test_row_slot_whole_blocks() {
    const int mb = 16;
    const size_t bpb = 16;
    KvTier t;
    check(open_ok(t, make_config(mb, bpb, 1, 4, mb * 4)), "band: opens");

    const int32_t sel[2] = {2, 5};
    std::vector<int32_t> rs(mb * 4, -1);
    Claim claims[4];
    const int tf = 6;
    const int tl = 22;
    t.resolve(0, sel, 2, tf, tl, 1, rs.data(), claims, 4);

    const int s2 = t.page_table(0).slot_of(2);
    const int s5 = t.page_table(0).slot_of(5);
    for (int pos = 0; pos < mb * 4; ++pos) {
        int want = -1;
        if (pos / 4 == 2) want = s2 * 4 + (pos % 4);
        else if (pos / 4 == 5) want = s5 * 4 + (pos % 4);
        check_eq(rs[static_cast<size_t>(pos)], want, "band: row_slot maps every position of a selected block");
    }
}

// Case 7b: sel is authoritative across an eviction.  All four positions of a selected block map to the
// live slab row, and a re-resolve after the block was evicted maps them again instead of leaving a stale
// entry (or a -1) behind.
void test_resolve_maps_whole_blocks_after_eviction() {
    const int mb = 8;
    const size_t bpb = 32;
    const int slots = 2;
    KvTier t;
    check(open_ok(t, make_config(mb, bpb, 1, slots, mb * 4)), "whole: opens");

    std::vector<int32_t> rs(mb * 4, -1);
    Claim claims[4];
    const int32_t first[1] = {2};
    // A band that covers only two of block 2's four positions: under the old clip the other two stayed -1.
    const int n = t.resolve(0, first, 1, 9, 10, 1, rs.data(), claims, 4);
    check_eq(n, 1, "whole: the first selection claims block 2");
    const int s0 = t.page_table(0).slot_of(2);
    check(s0 >= 0, "whole: block 2 holds a slot");
    for (int pos = 8; pos < 12; ++pos)
        check_eq(rs[static_cast<size_t>(pos)], s0 * 4 + (pos % 4),
                 "whole: all four positions mapped despite the window");

    // Two slots, so two later blocks push block 2 out.
    const int32_t b3[1] = {3};
    const int32_t b4[1] = {4};
    t.resolve(0, b3, 1, 0, mb * 4 - 1, 2, rs.data(), claims, 4);
    t.resolve(0, b4, 1, 0, mb * 4 - 1, 3, rs.data(), claims, 4);
    check(!t.page_table(0).resident(2), "whole: a later call evicted block 2");

    // Re-resolve the original selection: every position maps to the new live slab row, never -1.
    const int again = t.resolve(0, first, 1, 9, 10, 4, rs.data(), claims, 4);
    check_eq(again, 1, "whole: re-resolve claims block 2 again");
    const int s2 = t.page_table(0).slot_of(2);
    check(s2 >= 0, "whole: block 2 holds a live slot again");
    for (int pos = 8; pos < 12; ++pos) {
        check(rs[static_cast<size_t>(pos)] >= 0, "whole: no stale -1 after the eviction");
        check_eq(rs[static_cast<size_t>(pos)], s2 * 4 + (pos % 4),
                 "whole: every position re-mapped to the live slab row");
    }
}

// Case 7c: the trailing incomplete block is claimable and placed like any other.  max_rows is not a
// multiple of four, so the last block's fourth position lies outside the tracked range and must not be
// written.
void test_trailing_incomplete_block() {
    const int mb = 5;                 // blocks 0..4; block 4 is the incomplete trailing block
    const int max_rows = mb * 4 - 1;  // 19: block 4 owns positions 16, 17, 18 only
    const size_t bpb = 16;
    KvTier t;
    check(open_ok(t, make_config(mb, bpb, 1, 4, max_rows)), "trailing: opens");

    std::vector<int32_t> rs(static_cast<size_t>(max_rows), -1);
    Claim claims[4];
    const int32_t tail[1] = {mb - 1};
    // The hint names only the last visible position; sel is authoritative and places the whole block.
    const int n = t.resolve(0, tail, 1, max_rows - 1, max_rows - 1, 1, rs.data(), claims, 4);
    check_eq(n, 1, "trailing: the incomplete block is claimed");
    check(t.page_table(0).resident(mb - 1), "trailing: the incomplete block is resident");
    const int s = t.page_table(0).slot_of(mb - 1);
    check(s >= 0, "trailing: the incomplete block holds a slot");
    for (int pos = 16; pos < max_rows; ++pos)
        check_eq(rs[static_cast<size_t>(pos)], s * 4 + (pos % 4),
                 "trailing: its existing positions map like any other block");
}

// Case 8: every bad config is refused by name, and the tier stays off.
void test_bad_config() {
    struct Bad {
        Config c;
        const char* name;
    };
    Config zero_plane = make_config(8, 16, 1, 4, 16);
    zero_plane.plane_block[2] = 0;
    Config odd_plane = make_config(8, 16, 1, 4, 16);
    odd_plane.plane_block[1] = 6;
    Config bad_planes = make_config(8, 16, 1, 4, 16);
    bad_planes.planes = 3;
    Bad cases[7] = {
        {make_config(0, 16, 1, 4, 16), "max_blocks"},
        {zero_plane, "plane_block"},
        {odd_plane, "plane_block"},
        {bad_planes, "planes"},
        {make_config(8, 16, 0, 4, 16), "layers"},
        {make_config(8, 16, 1, 0, 16), "slots_per_layer"},
        {make_config(8, 16, 1, 4, 0), "max_rows"},
    };
    for (int i = 0; i < 7; ++i) {
        KvTier t;
        std::string err;
        check(!t.open(cases[i].c, err), "bad config: refused");
        check(!t.on(), "bad config: the tier stays off");
        check(err.find(cases[i].name) != std::string::npos, "bad config: the error names the field");
    }
}

// Case 9: an off tier answers every entry point with a no-op.
void test_off_tier() {
    KvTier t;
    check(!t.on(), "off: not on");
    check_eq(t.layers(), 0, "off: layers");
    check_eq(t.slots_per_layer(), 0, "off: slots");
    check_eq(t.max_blocks(), 0, "off: max blocks");
    check_eq(t.max_rows(), 0, "off: max rows");
    check_eq(static_cast<long long>(t.host_bytes()), 0, "off: host bytes");
    check_eq(static_cast<long long>(t.vram_bytes()), 0, "off: vram bytes");
    check(t.row_slot(0) == nullptr, "off: no row slot");
    check_eq(t.arena(0, 0).blocks(), 0, "off: the arena is empty");

    std::vector<uint8_t> src(4, 1);
    std::vector<Claim> out;
    check(!t.append(0, 0, 1, src.data(), src.data(), src.data(), src.data(), out),
          "off: append refuses");
    check_eq(t.resolve(0, nullptr, 0, 0, 0, 0, nullptr, nullptr, 0), 0, "off: resolve is a no-op");

    const Stats s = t.stats();
    check_eq(s.hits + s.host_hits + s.misses + s.evictions + s.overflow + s.claimed, 0,
             "off: stats are zero");

    // Open, then close: the same no-op state comes back.
    check(open_ok(t, make_config(8, 16, 1, 4, 32)), "off: opens");
    check(t.on(), "off: on after open");
    t.close();
    check(!t.on(), "off: closed");
    check_eq(t.layers(), 0, "off: layers cleared");
    check(t.row_slot(0) == nullptr, "off: row slot cleared");
    check_eq(t.arena(0, 0).blocks(), 0, "off: arenas cleared");
}

}  // namespace

int main() {
    test_open_arithmetic();
    test_f16_two_plane();
    test_append_host_only();
    test_append_refusals();
    test_resolve_then_append();
    test_overflow();
    test_victim_oldest();
    test_row_slot_whole_blocks();
    test_resolve_maps_whole_blocks_after_eviction();
    test_trailing_incomplete_block();
    test_bad_config();
    test_off_tier();
    return hyper::test::report("kv_tier_test");
}
