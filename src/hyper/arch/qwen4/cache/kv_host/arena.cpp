// src/hyper/arch/qwen4/cache/kv_host/arena.cpp - the host KV tier's authoritative bytes.
//
// Pure host memory: one page-aligned buffer, plain memcpy in and out, no device and no allocation
// past the constructor.  The only rule with teeth is bounds: a bad block id or a short buffer is
// refused with false before a single byte moves, so a caller bug can never scribble past the arena
// or read past a caller buffer.
#include "arena.hpp"

#include <cstring>

namespace hyper {
namespace kv_host {

namespace {

// The alignment the constructor rounds the base to.  A page is what a pinned lock and a map both
// want, and it costs at most one extra page of over-allocation.
constexpr size_t kPageBytes = 4096;

}  // namespace

Arena::Arena(int blocks, size_t bytes_per_block) {
    if (blocks <= 0 || bytes_per_block == 0) return;  // an empty arena: base_ stays nullptr

    const size_t count = static_cast<size_t>(blocks);
    // Refuse an allocation that would overflow rather than wrap to a small size.
    if (count > static_cast<size_t>(-1) / bytes_per_block) return;

    blocks_ = blocks;
    bpb_ = bytes_per_block;
    const size_t total = count * bpb_;

    // Over-allocate by up to one page, then slice a page-aligned base out of it.  The raw vector
    // owns the memory; base_ is the usable, aligned window of exactly `total` bytes.
    raw_.resize(total + kPageBytes);

    const uintptr_t start = reinterpret_cast<uintptr_t>(raw_.data());
    const size_t misalign = static_cast<size_t>(start & (kPageBytes - 1));
    const size_t pad = misalign == 0 ? 0 : (kPageBytes - misalign);
    base_ = raw_.data() + pad;
}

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
