// src/hyper/arch/qwen4/cache/kv_host/gather.hpp - one fused host-to-slab gather for a layer's KV.
//
// Today the engine copies each claimed block, plane by plane, with one cudaMemcpyAsync apiece: at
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

// --- K1, the BasinKV gather launch (engine TODO R5) -----------------------------------------------
// HYPER_QWEN4_BASINKV_GATHER=1 arms one fused gather a chunk in place of the per-block, per-plane
// cudaMemcpyAsync loop model/attend_store.cpp's kv_place_block() runs.  Only the word "1" arms it;
// unset, empty or anything else keeps today's copies byte for byte.  The arm replaces the arena->slab
// half only, and runs with the ring on (HYPER_QWEN4_KV_ASYNC, on by default) behind the seq-match
// gate (kv_gather_ring_ok in attend.cpp): the gather lands first, then the D2D ring fixups run after
// it (kv_place_ring_fixups), so a row still in the deferred append ring is not in the arena yet but
// is copied over afterwards.  A refused gate (or an unpinned arena) keeps today's loop.  With
// HYPER_QWEN4_KV_ASYNC=0 the fixup helper no-ops (the ring is off), so the gather is exactly the
// ring-off path.  The rule is inline here, like every other arm's, so a header-only
// consumer (runtime/cli/defaults.hpp, which the launcher-defaults test compiles alone) prints the
// default without linking the kernel's object.
inline bool basinkv_gather_parse(const char* value) {
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}

// Read once a run, and say which arm it took; defined beside the launch in gather.cu.
bool basinkv_gather_armed();

// Launch the gather from host-ordered claim lists (block id, absolute slab slot), the shape
// KvTier::resolve() reports, so the caller needs no device array of its own: the two lists are
// staged into this module's thread-local device scratch (allocated on that thread's first chunk,
// grown only, never a per-call malloc) and the launch is on the caller's stream, in its order.
// Returns false when it refuses or cannot stage - an empty or null list, an allocation or copy
// failure, or a plan the plain call would refuse - and the caller must then run today's per-block
// copies.  It launches nothing on a false return, so a false return is never a stale slab.
bool kv_host_gather_claims(const GatherPlan& proto, const int32_t* blocks_h, const int32_t* slots_h,
                           int n_blocks, cudaStream_t stream);

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_GATHER_HPP
