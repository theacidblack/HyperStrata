// tests/core/kv_arena_test.cpp - the host KV tier's authoritative bytes, host only.
//
// The page table says where a block lives; the arena holds the bytes it points at.  The dangerous
// part is bounds and copy honesty: an out-of-range block and a short caller buffer must be refused
// with no byte moved, two blocks must never alias, and the block copied out must be byte-identical
// to what went in.  These tests pin every one of those on plain host memory: no card, no model,
// no CUDA, no I/O.
#include "../lib/check.hpp"
#include "cache/kv_host/arena.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::kv_host::Arena;

// A recognisable byte pattern keyed by block, so a copy landing in the wrong place is visible.
uint8_t pattern_at(int block, size_t i) {
    return static_cast<uint8_t>((block * 131 + static_cast<int>(i) * 7) & 0xFF);
}

// Fill a caller buffer with a block's pattern.
std::vector<uint8_t> make_pattern(int block, size_t n) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = pattern_at(block, i);
    return v;
}

// Case 1: geometry and block pointers, in range non-null, out of range null.
void test_geometry() {
    Arena a(8, 1000);
    check_eq(a.blocks(), 8, "geometry: block count");
    check_eq(static_cast<long long>(a.bytes_per_block()), 1000, "geometry: bytes per block");
    check_eq(static_cast<long long>(a.bytes()), 8000, "geometry: total bytes = blocks * bpb");

    for (int b = 0; b < 8; ++b) {
        check(a.block_ptr(b) != nullptr, "geometry: in-range block has a pointer");
        const uint8_t* cp = static_cast<const Arena&>(a).block_ptr(b);
        check(cp != nullptr, "geometry: const in-range block has a pointer");
        check(cp == a.block_ptr(b), "geometry: const and non-const agree");
    }
    check(a.block_ptr(-1) == nullptr, "geometry: negative block is null");
    check(a.block_ptr(8) == nullptr, "geometry: id == blocks is null");
    check(a.block_ptr(9999) == nullptr, "geometry: far id is null");
    check(static_cast<const Arena&>(a).block_ptr(-1) == nullptr, "geometry: const negative is null");
    check(static_cast<const Arena&>(a).block_ptr(8) == nullptr, "geometry: const id == blocks is null");
}

// Case 2: zero_block then copy out gives zeros; a known pattern round-trips through the arena.
void test_zero_and_roundtrip() {
    const size_t bpb = 4096;
    Arena a(4, bpb);

    // Zero a block that may hold junk, then read it back: every byte must be zero.
    for (int b = 0; b < 4; ++b) check(a.zero_block(b), "zero: in-range zero_block succeeds");
    std::vector<uint8_t> out(bpb, 0xAB);  // pre-dirty so a no-op copy would be caught
    check(a.block_to_slab(2, out.data(), out.size()), "zero: copy out succeeds");
    bool all_zero = true;
    for (size_t i = 0; i < bpb; ++i) all_zero = all_zero && out[i] == 0;
    check(all_zero, "zero: a zeroed block copies out as all zeros");

    // Copy a known pattern in, then out: byte-identical both ways.
    for (int b = 0; b < 4; ++b) {
        const std::vector<uint8_t> in = make_pattern(b, bpb);
        check(a.slab_to_block(b, in.data(), in.size()), "roundtrip: copy in succeeds");
        std::vector<uint8_t> back(bpb, 0);
        check(a.block_to_slab(b, back.data(), back.size()), "roundtrip: copy out succeeds");
        bool same = true;
        for (size_t i = 0; i < bpb; ++i) same = same && back[i] == in[i];
        check(same, "roundtrip: block copies out byte-identical to what went in");
    }
}

// Case 3: a short destination is refused and nothing past it is written, a short source refused.
void test_short_buffer() {
    const size_t bpb = 512;
    Arena a(2, bpb);
    const std::vector<uint8_t> in = make_pattern(1, bpb);
    check(a.slab_to_block(1, in.data(), in.size()), "short: fill a block first");

    // One byte short of the block: refused, and the buffer is untouched.
    const size_t dst_len = bpb - 1;
    std::vector<uint8_t> dst(dst_len + 16, 0x5A);
    const bool ok = a.block_to_slab(1, dst.data(), dst_len);
    check(!ok, "short: block_to_slab with dst_bytes < bpb returns false");
    bool untouched = true;
    for (size_t i = 0; i < dst.size(); ++i) untouched = untouched && dst[i] == 0x5A;
    check(untouched, "short: refused copy wrote nothing, not even a prefix");

    // A short source is refused and the block keeps its old bytes.
    std::vector<uint8_t> small(bpb - 1, 0x11);
    check(!a.slab_to_block(1, small.data(), small.size()), "short: slab_to_block with short src false");
    std::vector<uint8_t> back(bpb, 0);
    check(a.block_to_slab(1, back.data(), back.size()), "short: read the block back");
    bool intact = true;
    for (size_t i = 0; i < bpb; ++i) intact = intact && back[i] == pattern_at(1, i);
    check(intact, "short: a refused copy left the block unchanged");

    // Null pointers are refused.
    check(!a.block_to_slab(1, nullptr, bpb), "short: null dst refused");
    check(!a.slab_to_block(1, nullptr, bpb), "short: null src refused");
}

// Case 4: copy_block moves one host block to another; out of range is refused.
void test_copy_block() {
    const size_t bpb = 300;
    Arena a(4, bpb);
    const std::vector<uint8_t> in = make_pattern(0, bpb);
    check(a.slab_to_block(0, in.data(), in.size()), "copy: seed block 0");

    check(a.copy_block(0, 3), "copy: in-range copy succeeds");
    std::vector<uint8_t> src(bpb, 0), dst(bpb, 0);
    check(a.block_to_slab(0, src.data(), src.size()), "copy: read source");
    check(a.block_to_slab(3, dst.data(), dst.size()), "copy: read destination");
    bool equal = true;
    for (size_t i = 0; i < bpb; ++i) equal = equal && src[i] == dst[i];
    check(equal, "copy: destination equals source after copy_block");

    check(!a.copy_block(0, 4), "copy: destination out of range refused");
    check(!a.copy_block(-1, 3), "copy: source out of range refused");
    check(!a.copy_block(0, -1), "copy: negative destination refused");
    check(a.copy_block(2, 2), "copy: a block onto itself is a no-op success");
}

// Case 5: the base is page aligned and the aligned span covers every block byte.
void test_alignment() {
    const size_t bpb = 1000;  // deliberately not a page multiple: only the start is aligned
    Arena a(5, bpb);
    check(a.aligned_base() != nullptr, "align: base is non-null");
    const uintptr_t addr = reinterpret_cast<uintptr_t>(a.aligned_base());
    check((addr % 4096) == 0, "align: base is 4096 aligned");
    check(a.aligned_bytes() >= a.bytes(), "align: aligned span covers every block byte");
    check(a.aligned_bytes() == a.bytes(), "align: aligned span is exactly the block bytes");
    // The first block pointer must sit on the aligned base.
    check(a.block_ptr(0) == static_cast<uint8_t*>(a.aligned_base()),
          "align: block 0 starts at the aligned base");
}

// Case 6: two blocks never alias - writing one leaves the other unchanged.
void test_no_alias() {
    const size_t bpb = 256;
    Arena a(2, bpb);

    const std::vector<uint8_t> b1 = make_pattern(1, bpb);
    check(a.slab_to_block(1, b1.data(), b1.size()), "alias: seed block 1");

    const std::vector<uint8_t> b0 = make_pattern(0, bpb);
    check(a.slab_to_block(0, b0.data(), b0.size()), "alias: write block 0");

    // Overwrite block 0 with a different pattern; block 1 must be bit-identical to its seed.
    std::vector<uint8_t> fresh(bpb, 0xEE);
    check(a.slab_to_block(0, fresh.data(), fresh.size()), "alias: overwrite block 0");

    std::vector<uint8_t> back1(bpb, 0);
    check(a.block_to_slab(1, back1.data(), back1.size()), "alias: read block 1");
    bool intact = true;
    for (size_t i = 0; i < bpb; ++i) intact = intact && back1[i] == b1[i];
    check(intact, "alias: block 1 unchanged after block 0 was rewritten");

    // The two block bases are a whole block apart and never overlap.
    const uint8_t* p0 = a.block_ptr(0);
    const uint8_t* p1 = a.block_ptr(1);
    check(p1 - p0 == static_cast<std::ptrdiff_t>(bpb), "alias: block 1 is exactly one bpb past block 0");
}

}  // namespace

int main() {
    test_geometry();
    test_zero_and_roundtrip();
    test_short_buffer();
    test_copy_block();
    test_alignment();
    test_no_alias();
    return hyper::test::report("kv_arena_test");
}
