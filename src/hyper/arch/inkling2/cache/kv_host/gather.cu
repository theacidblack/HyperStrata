// src/hyper/arch/inkling2/cache/kv_host/gather.cu - one fused host-arena-to-slab gather for a
// Inkling2 layer. Copy of qwen35's's BasinKV gather kernel, tailored (whole blocks, no
// row_slot writes: Inkling2's dense attend reads the slab flat by position).
#include "gather.hpp"

#include <cstdio>

namespace hyper {
namespace kv_host {
namespace {

__device__ __forceinline__ void copy16(uint8_t* dst, const uint8_t* src) {
    uint4 v;
    memcpy(&v, src, 16);
    memcpy(dst, &v, 16);
}

// One CUDA block a planned block: every read stays inside its host block's byte range, every
// write inside its slot's. A block not in the plan is never touched.
__global__ void gather_kernel(const int32_t* __restrict__ blocks, const int32_t* __restrict__ slots,
                              int n_planes, const void* __restrict__ hp0, const void* __restrict__ hp1,
                              const void* __restrict__ hp2, const void* __restrict__ hp3,
                              void* __restrict__ sp0, void* __restrict__ sp1, void* __restrict__ sp2,
                              void* __restrict__ sp3, const size_t pb0, const size_t pb1,
                              const size_t pb2, const size_t pb3) {
    const int i = blockIdx.x;
    const int block = blocks[i];
    const int slot = slots[i];
    if (block < 0 || slot < 0) return;  // absent/overflow: nothing to copy
    const void* hp[4] = {hp0, hp1, hp2, hp3};
    void* sp[4] = {sp0, sp1, sp2, sp3};
    const size_t pb[4] = {pb0, pb1, pb2, pb3};
    for (int p = 0; p < n_planes; ++p) {
        const uint8_t* src = (const uint8_t*) hp[p] + (size_t) block * pb[p];
        uint8_t* dst = (uint8_t*) sp[p] + (size_t) slot * pb[p];
        const size_t n16 = pb[p] / 16;
        for (size_t k = threadIdx.x; k < n16; k += blockDim.x) copy16(dst + k * 16, src + k * 16);
        const size_t tail = pb[p] - n16 * 16;
        if (threadIdx.x < tail) dst[n16 * 16 + threadIdx.x] = src[n16 * 16 + threadIdx.x];
    }
}

struct ClaimScratch {
    int32_t* d = nullptr;
    int cap = 0;
};
thread_local ClaimScratch g_claims;  // grown only; a per-call malloc would sync and break capture

bool claim_scratch(int n, cudaStream_t stream) {
    if (g_claims.d != nullptr && g_claims.cap >= n) return true;
    int cap = g_claims.cap == 0 ? 1024 : g_claims.cap;
    while (cap < n) cap *= 2;
    void* raw = nullptr;
    if (cudaMalloc(&raw, 2u * sizeof(int32_t) * (size_t) cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    // The old buffer may still be read by a gather already launched on `stream` (the rolling
    // pipeline runs gathers on a copy stream): sync that stream before freeing, never after.
    if (g_claims.d != nullptr) {
        (void) cudaStreamSynchronize(stream);
        (void) cudaFree(g_claims.d);
    }
    g_claims.d = (int32_t*) raw;
    g_claims.cap = cap;
    return true;
}

void launch(const int32_t* blocks_d, const int32_t* slots_d, const GatherPlan& plan, cudaStream_t stream) {
    gather_kernel<<<plan.n_blocks, 128, 0, stream>>>(
        blocks_d, slots_d, plan.n_planes, plan.host_planes[0], plan.host_planes[1], plan.host_planes[2],
        plan.host_planes[3], plan.slab_planes[0], plan.slab_planes[1], plan.slab_planes[2],
        plan.slab_planes[3], plan.plane_block[0], plan.plane_block[1], plan.plane_block[2], plan.plane_block[3]);
}

}  // namespace

bool gather_plan_ok(const GatherPlan& plan) {
    if (plan.n_blocks < 0 || plan.blocks_h == nullptr || plan.slots_h == nullptr) return false;
    if (plan.n_planes < 1 || plan.n_planes > 4) return false;
    for (int p = 0; p < plan.n_planes; ++p)
        if (plan.host_planes[p] == nullptr || plan.slab_planes[p] == nullptr || plan.plane_block[p] == 0)
            return false;
    return true;
}

void kv_gather(const GatherPlan& plan, cudaStream_t stream) {
    if (plan.n_blocks == 0 || !gather_plan_ok(plan)) return;
    // Stage the (small) claim lists, then one launch - the plain entry shares the claims path.
    (void) kv_gather_claims(plan, stream);
}

bool kv_gather_claims(const GatherPlan& proto, cudaStream_t stream) {
    if (proto.n_blocks <= 0 || !gather_plan_ok(proto)) return false;
    if (!claim_scratch(proto.n_blocks, stream)) return false;
    const size_t bytes = sizeof(int32_t) * (size_t) proto.n_blocks;
    cudaError_t err = cudaMemcpyAsync(g_claims.d, proto.blocks_h, bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess)
        err = cudaMemcpyAsync(g_claims.d + g_claims.cap, proto.slots_h, bytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    launch(g_claims.d, g_claims.d + g_claims.cap, proto, stream);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace kv_host
}  // namespace hyper
