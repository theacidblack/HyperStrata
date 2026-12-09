// src/hyper/arch/qwen4/cache/kv_host/gather.hpp - one fused host-to-slab gather for a layer's KV.
//
// Today the engine copies each claimed block, plane by plane, with one cudaMemcpy2DAsync apiece: at
// 512 selected blocks that is up to 2,048 small copies a layer.  This is the replacement: one launch
// a layer moves every claimed block of every plane and maps its rows in the same pass.
//
// The host planes are the authoritative bytes of the host KV tier (arena.hpp).  They must be PINNED
// host memory (page-locked); in this engine that is the caller's pinned lock over the arena's
// aligned_base()/aligned_bytes() span, which Arena exposes for exactly this.  The kernel reads the
// host planes directly across the bus (zero-copy / UVA), so an unpinned backing store is a bug: it
// either faults or forces a hidden staging copy, never a fast path.
//
// Geometry matches kv_tier.hpp: a block holds rows_per_block rows (4 for Qwen4), a plane row is
// plane_row_bytes[p], and a claimed block lands at slab row slot * rows_per_block.  Every position
// of a planned block gets row_slot_d[pos] = slot * rows_per_block + row, the value KvTier::resolve
// writes on the host, so a later device-side claim can replace that host loop.
//
// Bounds: the wrapper refuses an inconsistent plan by name and launches nothing.  A block that is
// not in the plan is never read, copied or mapped; nothing is zeroed.
#ifndef KV_HOST_GATHER_HPP
#define KV_HOST_GATHER_HPP

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace hyper {
namespace kv_host {

// One layer's gather.  blocks_d/slots_d are device arrays of n_blocks entries (block id, slot id).
// host_planes[p] is the pinned host base of plane p, slab_planes[p] the device slab base.  row_slot_d
// is the device table KvTier::row_slot() returns; max_rows is its length for the row write, the same
// bound resolve() clips to.
struct GatherPlan {
    int n_blocks;
    const int32_t* blocks_d;
    const int32_t* slots_d;
    int n_planes;
    const void* host_planes[4];
    void* slab_planes[4];
    size_t plane_row_bytes[4];
    int rows_per_block;
    int32_t* row_slot_d;  // device row table; the row write is skipped when null
    int max_rows;         // length of row_slot_d; a position at or past it is left alone
};

// One kernel, grid = n_blocks, block = 128 threads.  Each thread copies 16-byte chunks of each
// plane's rows_per_block rows from the pinned host block into the slab row range slot *
// rows_per_block, both sides pitched by plane_row_bytes; the first rows_per_block threads write the
// block's row_slot entries.  An inconsistent plan is refused by name and nothing is launched.
void kv_host_gather(const GatherPlan& plan, cudaStream_t stream);

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_GATHER_HPP
