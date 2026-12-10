// src/hyper/arch/qwen4/runtime/engine/experts/mapped_tier.cpp - the host side of the mapped
// CPU-tier result buffer.  No device calls live here: the allocation is the caller's adapter's
// (see Allocator in mapped_tier.hpp), and the device's poll-fence-read sequence is a kernel for
// a later change.  Everything below is plain host code a host test can drive.
#include "runtime/engine/experts/mapped_tier.hpp"

#include <atomic>
#include <cstring>

namespace hyper::qwen4::mapped_tier {

MappedTier::~MappedTier() { free_all(); }

void MappedTier::free_all() noexcept {
    if (base_ != nullptr && allocator_.release != nullptr) allocator_.release(allocator_.ctx, base_);
    base_ = nullptr;
    base_device_ = nullptr;
    allocator_ = Allocator{};
    layers_ = 0;
    rows_ = 0;
    stride_ = 0;
    refusal_ = nullptr;
}

bool MappedTier::allocate(std::size_t layers, std::size_t rows, const Allocator& alloc) {
    free_all();
    if (layers == 0 || rows == 0) {
        refusal_ = kRefuseBadShape;
        return false;
    }
    if (!alloc.supported || alloc.allocate == nullptr) {
        refusal_ = kRefuseNoMapped;   // no pinned-mapped support reached us: allocate nothing
        return false;
    }
    // The cap, checked before any multiplication can wrap: a row count past kMaxBytes of
    // per-layer slots is over the cap whatever the layer count, then the total is checked.
    if (rows > kMaxBytes / kExpertBytes) {
        refusal_ = kRefuseTooLarge;
        return false;
    }
    const std::size_t per_layer = mapped_tier_bytes(rows);
    if (layers > kMaxBytes / per_layer || mapped_tier_total_bytes(rows, layers) > kMaxBytes) {
        refusal_ = kRefuseTooLarge;
        return false;
    }
    const char* alloc_refusal = nullptr;
    void* device_alias = nullptr;
    void* host = alloc.allocate(alloc.ctx, mapped_tier_total_bytes(rows, layers), &device_alias, &alloc_refusal);
    if (host == nullptr || device_alias == nullptr) {
        if (host != nullptr && alloc.release != nullptr) alloc.release(alloc.ctx, host);
        refusal_ = alloc_refusal != nullptr ? alloc_refusal : kRefuseNoMapped;
        return false;
    }
    std::memset(host, 0, mapped_tier_total_bytes(rows, layers));   // every generation word starts at 0
    base_ = host;
    base_device_ = device_alias;
    allocator_ = alloc;
    layers_ = layers;
    rows_ = rows;
    stride_ = per_layer;
    refusal_ = nullptr;
    return true;
}

float* MappedTier::host_rows(int layer) noexcept {
    if (base_ == nullptr || layer < 0 || (std::size_t) layer >= layers_) return nullptr;
    return (float*) ((char*) base_ + (std::size_t) layer * stride_);
}

uint32_t* MappedTier::host_generation(int layer) noexcept {
    if (base_ == nullptr || layer < 0 || (std::size_t) layer >= layers_) return nullptr;
    return (uint32_t*) ((char*) base_ + ((std::size_t) layer + 1) * stride_ - sizeof(uint32_t));
}

uint32_t MappedTier::generation(int layer) const noexcept {
    if (base_ == nullptr || layer < 0 || (std::size_t) layer >= layers_) return 0u;
    const uint32_t* word = (const uint32_t*) ((const char*) base_ +
                                              ((std::size_t) layer + 1) * stride_ - sizeof(uint32_t));
    return std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(word)).load(std::memory_order_acquire);
}

LayerView MappedTier::view(int layer) const noexcept {
    LayerView v;
    if (base_ == nullptr || layer < 0 || (std::size_t) layer >= layers_) return v;
    const std::size_t off = (std::size_t) layer * stride_;
    v.host_rows = (float*) ((char*) base_ + off);
    v.device_rows = base_device_ != nullptr ? (void*) ((char*) base_device_ + off) : nullptr;
    v.host_generation = (uint32_t*) ((char*) base_ + off + stride_ - sizeof(uint32_t));
    v.device_generation =
        base_device_ != nullptr ? (void*) ((char*) base_device_ + off + stride_ - sizeof(uint32_t)) : nullptr;
    v.stride_bytes = stride_;
    return v;
}

uint32_t MappedTier::publish(int layer, std::size_t rows, const float* values) noexcept {
    if (base_ == nullptr) {
        refusal_ = kRefuseNull;
        return 0u;
    }
    if (values == nullptr) {
        refusal_ = kRefuseNull;
        return 0u;
    }
    if (layer < 0 || (std::size_t) layer >= layers_ || rows == 0) {
        refusal_ = kRefuseBadShape;
        return 0u;
    }
    if (rows > rows_) {
        refusal_ = kRefuseTooLarge;
        return 0u;
    }
    float* dst = host_rows(layer);
    uint32_t* word = host_generation(layer);
    if (dst == nullptr || word == nullptr) {
        refusal_ = kRefuseNull;
        return 0u;
    }
    // Rows first, fence word second: every store above this line is ordered ahead of the
    // release store below, which is the publication a consumer's fence makes visible.
    std::memcpy(dst, values, rows * (std::size_t) kNEmbd * sizeof(float));
    uint32_t next = generation(layer) + 1u;
    if (next == 0u) next = 1u;   // generation 0 means "never published"; never ring it
    std::atomic_thread_fence(std::memory_order_seq_cst);
    std::atomic_ref<uint32_t>(*word).store(next, std::memory_order_release);
    refusal_ = nullptr;
    return next;
}

bool MappedTier::wait(int layer, uint32_t want) const noexcept {
    // Pure check, no poll: the device kernel spins on this word with its own pacing and takes
    // its one system fence after observing it; the host form only answers "current, or refused".
    return generation_ready(generation(layer), want);
}

}  // namespace hyper::qwen4::mapped_tier
