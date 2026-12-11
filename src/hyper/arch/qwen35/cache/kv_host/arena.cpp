// src/hyper/arch/qwen35/cache/kv_host/arena.cpp - the host KV tier's authoritative bytes.
// Native copy of qwen4's arena.cpp, verbatim (AGENTS.md: duplication over sharing).
//
// Pure host memory: one page-aligned buffer, plain memcpy in and out, no device and no allocation
// past the constructor.  The only rule with teeth is bounds: a bad block id or a short buffer is
// refused with false before a single byte moves, so a caller bug can never scribble past the arena
// or read past a caller buffer.
//
// The buffer's owner is either the engine's page-locked allocator (ArenaAlloc) or, when no hook is
// installed or the pin is refused, the pageable vector below.  Both own an over-allocation of one
// page so base_ is page aligned; the usable window is the same `blocks * bytes_per_block` bytes
// either way, so no KV byte or block address depends on which path was taken.
#include "arena.hpp"

#include <cstring>
#include <utility>

namespace hyper {
namespace kv_host {

namespace {

// The alignment the constructor rounds the base to.  A page is what a pinned lock and a map both
// want, and it costs at most one extra page of over-allocation.
constexpr size_t kPageBytes = 4096;

ArenaAlloc g_arena_alloc{};

// Slice the page-aligned base out of an over-allocated block.  A pinned alloc is usually page
// aligned already, but the contract does not promise it, so both paths share this one step.
uint8_t* align_base(void* raw) {
    const uintptr_t start = reinterpret_cast<uintptr_t>(raw);
    const size_t misalign = static_cast<size_t>(start & (kPageBytes - 1));
    const size_t pad = misalign == 0 ? 0 : (kPageBytes - misalign);
    return static_cast<uint8_t*>(raw) + pad;
}

}  // namespace

void set_arena_alloc(ArenaAlloc alloc) { g_arena_alloc = alloc; }

Arena::Arena(int blocks, size_t bytes_per_block) {
    if (blocks <= 0 || bytes_per_block == 0) return;  // an empty arena: base_ stays nullptr

    const size_t count = static_cast<size_t>(blocks);
    // Refuse an allocation that would overflow rather than wrap to a small size.
    if (count > static_cast<size_t>(-1) / bytes_per_block) return;
    const size_t total = count * bytes_per_block;
    if (total > static_cast<size_t>(-1) - kPageBytes) return;
    const size_t want = total + kPageBytes;

    blocks_ = blocks;
    bpb_ = bytes_per_block;

    // The engine's page-locked allocator first: this buffer is the whole context's KV and a paged
    // copy of it is what the OS evicts under load.  A nullptr here means the pin was refused (out
    // of locked memory, or a size the OS will not lock) and is not a load failure: fall through to
    // the pageable vector, which keeps the run working at the cost of page faults.
    if (g_arena_alloc.alloc != nullptr && g_arena_alloc.release != nullptr) {
        void* p = g_arena_alloc.alloc(want);
        if (p != nullptr) {
            pinned_raw_ = p;
            release_ = g_arena_alloc.release;
            pinned_ = true;
            base_ = align_base(p);
            return;
        }
    }

    raw_.resize(want);
    base_ = align_base(raw_.data());
}

Arena::~Arena() { close(); }

Arena::Arena(Arena&& o) noexcept
    : raw_(std::move(o.raw_)),
      pinned_raw_(o.pinned_raw_),
      release_(o.release_),
      base_(o.base_),
      pinned_(o.pinned_),
      blocks_(o.blocks_),
      bpb_(o.bpb_) {
    o.raw_.clear();
    o.pinned_raw_ = nullptr;
    o.release_ = nullptr;
    o.base_ = nullptr;
    o.pinned_ = false;
    o.blocks_ = 0;
    o.bpb_ = 0;
}

Arena& Arena::operator=(Arena&& o) noexcept {
    if (this != &o) {
        close();
        raw_ = std::move(o.raw_);
        pinned_raw_ = o.pinned_raw_;
        release_ = o.release_;
        base_ = o.base_;
        pinned_ = o.pinned_;
        blocks_ = o.blocks_;
        bpb_ = o.bpb_;
        o.raw_.clear();
        o.pinned_raw_ = nullptr;
        o.release_ = nullptr;
        o.base_ = nullptr;
        o.pinned_ = false;
        o.blocks_ = 0;
        o.bpb_ = 0;
    }
    return *this;
}

void Arena::close() {
    // The release stored with the block is the one that produced it, so an install after this arena
    // was built can never hand its bytes to the wrong free.
    if (pinned_raw_ != nullptr) {
        if (release_ != nullptr) release_(pinned_raw_);
        pinned_raw_ = nullptr;
        release_ = nullptr;
    }
    raw_.clear();
    base_ = nullptr;
    pinned_ = false;
    blocks_ = 0;
    bpb_ = 0;
}

bool Arena::pinned() const { return pinned_; }

int Arena::blocks() const { return blocks_; }

size_t Arena::bytes_per_block() const { return bpb_; }

size_t Arena::bytes() const { return static_cast<size_t>(blocks_) * bpb_; }

uint8_t* Arena::block_ptr(int block) {
    if (block < 0 || block >= blocks_ || base_ == nullptr) return nullptr;
    return base_ + static_cast<size_t>(block) * bpb_;
}

const uint8_t* Arena::block_ptr(int block) const {
    if (block < 0 || block >= blocks_ || base_ == nullptr) return nullptr;
    return base_ + static_cast<size_t>(block) * bpb_;
}

bool Arena::zero_block(int block) {
    uint8_t* p = block_ptr(block);
    if (p == nullptr) return false;
    std::memset(p, 0, bpb_);
    return true;
}

bool Arena::block_to_slab(int block, void* dst, size_t dst_bytes) const {
    if (dst == nullptr || dst_bytes < bpb_) return false;
    const uint8_t* p = block_ptr(block);
    if (p == nullptr) return false;
    std::memcpy(dst, p, bpb_);
    return true;
}

bool Arena::slab_to_block(int block, const void* src, size_t src_bytes) {
    if (src == nullptr || src_bytes < bpb_) return false;
    uint8_t* p = block_ptr(block);
    if (p == nullptr) return false;
    std::memcpy(p, src, bpb_);
    return true;
}

bool Arena::copy_block(int from, int to) {
    const uint8_t* s = block_ptr(from);
    uint8_t* d = block_ptr(to);
    if (s == nullptr || d == nullptr) return false;
    if (s != d) std::memcpy(d, s, bpb_);  // a block onto itself is a no-op success
    return true;
}

void* Arena::aligned_base() const { return base_; }

size_t Arena::aligned_bytes() const { return bytes(); }

}  // namespace kv_host
}  // namespace hyper
