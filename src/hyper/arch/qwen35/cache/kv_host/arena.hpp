// src/hyper/arch/qwen35/cache/kv_host/arena.hpp - the host KV tier's authoritative bytes.
// Native copy of qwen4's arena, verbatim (AGENTS.md: duplication over sharing).
//
// The page table (page_table.hpp) says WHERE a block lives; it never holds a byte.  This is the
// other half: one page-aligned host buffer holding one fixed-size block per logical KV block,
// laid out [block][bytes_per_block].  A block is written here first and read from here; the VRAM
// slab is only a cache of it.
//
// The buffer is the authoritative KV of a whole context (6.19 GiB at 1M), so it wants page-locked
// memory: paged memory of that size is what the OS evicts under pressure, and a long-context run
// then stalls on page faults.  The class cannot decide that itself - it is host code, and CUDA
// policy belongs to the engine - so it takes an allocator through ArenaAlloc exactly as the row
// table takes one through RowSlotAlloc.  With the hook unset, or when the pin is refused, the
// buffer is pageable and still correct; it just costs page faults instead of failing a load.
//
// One arena is one layer's KV (the caller makes one per layer) or the whole KV - the class stays
// generic: N blocks of bytes_per_block.  The bytes_per_block is the caller's to size; q4_0 at
// 2048 tokens x 11 layers is ~12.4 MiB total selected, but a single block is one layer's block,
// so the caller decides what a block is.
//
// This file is the host half only: every copy below is a plain memcpy over host memory.  No CUDA,
// no device pointer, no allocation after the constructor.  A later stage feeds block_to_slab's
// output straight into cudaMemcpy H2D and the result of its D2H straight into slab_to_block.
//
// Every access checks the block id against capacity and returns false rather than writing out of
// range, and a short dst/src buffer is refused rather than silently copying a prefix.
#ifndef KV_HOST_ARENA_HPP
#define KV_HOST_ARENA_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hyper {
namespace kv_host {

// The engine installs a page-locked allocator here at load, the same discipline as the row table's
// RowSlotAlloc: the host tier never hardcodes cudaHostAlloc, and a host-only build (the test) leaves
// it unset and gets the plain heap.  Install it once, before the first Arena is built.  The release
// hook is stored with each block, so a later install cannot free a block with the wrong call.
// A refused pin (nullptr from alloc) is not fatal: the arena falls back to pageable memory.
struct ArenaAlloc {
    void* (*alloc)(std::size_t bytes) = nullptr;
    void (*release)(void* p) = nullptr;
};
void set_arena_alloc(ArenaAlloc alloc);

class Arena {
public:
    // blocks: how many logical KV blocks the arena holds (<= 0 makes an empty arena).
    // bytes_per_block: the byte size of one block, as the caller sizes it (0 makes an empty arena).
    // All memory is taken here and never again; the buffer is over-allocated by up to one page so
    // base_ can be page aligned, on the pinned path and on the pageable path alike.
    Arena(int blocks, size_t bytes_per_block);

    ~Arena();
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    // Movable because KvTier holds a vector of arenas; a moved-from arena is empty.
    Arena(Arena&& o) noexcept;
    Arena& operator=(Arena&& o) noexcept;

    // True when the backing bytes are page-locked (the engine's allocator supplied them).  False for
    // an empty arena and for a pageable fallback, which is why the engine reports the fallback by
    // name rather than assuming the hook always succeeds.
    bool pinned() const;

    int blocks() const;
    size_t bytes_per_block() const;
    size_t bytes() const;  // blocks * bytes_per_block

    // The first byte of a block, or nullptr when the id is out of range.  The non-const form is
    // the write door; the const form is the read door.
    uint8_t* block_ptr(int block);
    const uint8_t* block_ptr(int block) const;

    // Fill one block with zeros.  false when the id is out of range.
    bool zero_block(int block);

    // Copy the arena's block out into caller memory (the buffer a later stage hands to cudaMemcpy
    // H2D).  false when the id is out of range, dst is null, or dst_bytes < bytes_per_block();
    // a short buffer is refused, never partially filled.
    bool block_to_slab(int block, void* dst, size_t dst_bytes) const;

    // Copy caller memory into the arena's block (the bytes read back after a D2H, or a fresh block
    // from a loader).  false when the id is out of range, src is null, or src_bytes <
    // bytes_per_block(); a short source is refused, never partially read.
    bool slab_to_block(int block, const void* src, size_t src_bytes);

    // Copy one host block straight into another host block (prefix reuse, promotion within RAM).
    // A block onto itself is a no-op success.  false when either id is out of range.
    bool copy_block(int from, int to);

    // Page-aligned base pointer into the backing store, for a pinned lock or a map, or nullptr on
    // an empty arena.
    void* aligned_base() const;
    size_t aligned_bytes() const;  // the aligned span's byte length: always >= bytes()

private:
    void close();

    std::vector<uint8_t> raw_;  // pageable owner; over-allocated by up to one page for alignment
    void* pinned_raw_ = nullptr;  // page-locked owner from ArenaAlloc, when the pin succeeded
    void (*release_)(void*) = nullptr;  // the ArenaAlloc release that owns pinned_raw_
    uint8_t* base_ = nullptr;
    bool pinned_ = false;
    int blocks_ = 0;
    size_t bpb_ = 0;
};

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_ARENA_HPP
