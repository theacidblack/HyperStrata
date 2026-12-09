// src/hyper/arch/qwen4/cache/kv_host/gather.cu - one fused host-to-slab gather for a layer's KV.
//
// One kernel replaces the per-block, per-plane cudaMemcpy2DAsync loop: grid = n_blocks, block = 128
// threads.  Each thread copies 16-byte chunks of each plane's rows_per_block rows from the pinned
// host block into the slab row range slot * rows_per_block, and the first rows_per_block threads
// write row_slot for the block's positions.  See gather.hpp for the plan and its bounds.
//
// The host planes must be pinned host memory (zero-copy): the kernel reads them across the bus.  In
// this engine that is the caller's pinned lock over the arena's aligned_base() span (Arena exposes
// the aligned base and length for it).  An unpinned host vector is a bug, not a slow path.
#include "gather.hpp"

#include <cstdio>

namespace hyper {
namespace kv_host {
namespace {

// Device-side 16 bytes.  memcpy handles an unaligned source or destination, so a plane row that is
// not a multiple of 16 still moves whole.
__device__ __forceinline__ void copy16(uint8_t* dst, const uint8_t* src) {
    uint4 v;
    memcpy(&v, src, 16);
    memcpy(dst, &v, 16);
}

// One CUDA block a planned block.  Bounds: every read, every write and the row write stay inside
// this block's and this slot's own byte range; a block not in the plan is never touched.
__global__ void gather_kernel(GatherPlan plan) {
    const int i = blockIdx.x;
    if (i >= plan.n_blocks) return;  // grid is sized exactly; belt and braces
    const int block = plan.blocks_d[i];
    const int slot = plan.slots_d[i];
    if (block < 0 || slot < 0) return;  // absent block or overflow slot: nothing to copy or map

    const int rows = plan.rows_per_block;
    const size_t tid = threadIdx.x;

    for (int p = 0; p < plan.n_planes; ++p) {
        const size_t row_bytes = plan.plane_row_bytes[p];
        const size_t span = row_bytes * static_cast<size_t>(rows);
        const uint8_t* src =
            static_cast<const uint8_t*>(plan.host_planes[p]) + static_cast<size_t>(block) * span;
        uint8_t* dst =
            static_cast<uint8_t*>(plan.slab_planes[p]) + static_cast<size_t>(slot) * span;

        const size_t n16 = span / 16;
        for (size_t k = tid; k < n16; k += blockDim.x) copy16(dst + k * 16, src + k * 16);

        // The plane's block span may not be a multiple of 16; the tail bytes are copied one each so
        // the last row still lands whole.
        const size_t tail = span - n16 * 16;
        if (tid < tail) {
            const size_t off = n16 * 16 + tid;
            dst[off] = src[off];
        }
    }

    // All four positions of the block, exactly as KvTier::resolve's fill_block_rows does on the host.
    if (plan.row_slot_d != nullptr && tid < static_cast<size_t>(rows)) {
        const int pos = block * rows + static_cast<int>(tid);
        if (pos < plan.max_rows) plan.row_slot_d[pos] = slot * rows + static_cast<int>(tid);
    }
}

void refuse(const char* what, int index) {
    if (index < 0)
        std::fprintf(stderr, "kv_host_gather: %s\n", what);
    else
        std::fprintf(stderr, "kv_host_gather: %s[%d]\n", what, index);
}

}  // namespace

void kv_host_gather(const GatherPlan& plan, cudaStream_t stream) {
    if (plan.n_blocks < 0) {
        refuse("n_blocks < 0", -1);
        return;
    }
    if (plan.n_blocks == 0) return;  // an empty selection is a no-op, not a refusal

    if (plan.blocks_d == nullptr) {
        refuse("blocks_d is null", -1);
        return;
    }
    if (plan.slots_d == nullptr) {
        refuse("slots_d is null", -1);
        return;
    }
    if (plan.n_planes < 1 || plan.n_planes > 4) {
        refuse("n_planes must be 1..4", plan.n_planes);
        return;
    }
    if (plan.rows_per_block <= 0) {
        refuse("rows_per_block must be > 0", -1);
        return;
    }
    if (plan.row_slot_d != nullptr && plan.max_rows <= 0) {
        refuse("max_rows must be > 0 when row_slot_d is set", -1);
        return;
    }
    for (int p = 0; p < plan.n_planes; ++p) {
        if (plan.host_planes[p] == nullptr) {
            refuse("host_planes is null", p);
            return;
        }
        if (plan.slab_planes[p] == nullptr) {
            refuse("slab_planes is null", p);
            return;
        }
        if (plan.plane_row_bytes[p] == 0) {
            refuse("plane_row_bytes is zero", p);
            return;
        }
    }

    gather_kernel<<<plan.n_blocks, 128, 0, stream>>>(plan);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) std::fprintf(stderr, "kv_host_gather: launch: %s\n", cudaGetErrorString(err));
}

}  // namespace kv_host
}  // namespace hyper
