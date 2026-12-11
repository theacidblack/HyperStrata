// src/hyper/arch/inkling2/cache/kv_host/gather.hpp - one fused host-arena-to-slab gather for a
// Inkling2 layer (native copy of qwen4's BasinKV gather, tailored: whole 1024-row blocks, ring
// slots, no row_slot table - the dense attend reads the slab flat).
//
// One kernel launch per chunk replaces the per-block cudaMemcpyAsync loop: grid = n_blocks,
// each CUDA block copies one logical block of every plane from the pinned host arena into its
// slab slot. The host planes must be pinned (zero-copy over PCIe); an unpinned backing store is
// a bug - the engine locks the arena span before arming, exactly as Qwen4 does.
#ifndef KV_HOST_GATHER_HPP
#define KV_HOST_GATHER_HPP

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace hyper {
namespace kv_host {

struct GatherPlan {
    int n_blocks = 0;
    const int32_t* blocks_h = nullptr;   ///< logical block ids (host)
    const int32_t* slots_h = nullptr;    ///< absolute slab slot ids (host)
    int n_planes = 0;                    ///< 1..4
    const void* host_planes[4] = {};     ///< pinned arena bases, [block][plane_block]
    void* slab_planes[4] = {};           ///< VRAM slab bases, [slot][plane_block]
    size_t plane_block[4] = {};          ///< bytes of one block per plane
};

/// The refused-plan rules, shared by the plain and claim-list launches (defined in gather.cu).
bool gather_plan_ok(const GatherPlan& plan);

/// grid = n_blocks, 128 threads a block. Nothing launched on a refused plan.
void kv_gather(const GatherPlan& plan, cudaStream_t stream);

/// Host-ordered claims (the shape KvTierInk::ring_claim reports): staged into thread-local
/// device scratch, grown only, never a per-call malloc. False = nothing launched (the caller
/// keeps today's copies).
bool kv_gather_claims(const GatherPlan& proto, cudaStream_t stream);

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_GATHER_HPP
