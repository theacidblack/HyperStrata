// src/hyper/arch/qwen4/runtime/doorbell.cu - the mapped pinned block and the two ends of the router doorbell.
//
// Structure from Basalt's decode/layer.cpp "THE DOORBELL" and elementwise.cu (doorbell_publish_kernel,
// doorbell_wait_kernel): the router launch publishes into mapped pinned memory and raises a sense word; a consumer
// waits on a word rather than the host synchronising a stream.  This engine's difference: the device-side wait is
// bounded and writes a give-up word, and the host falls back to the copy2 + ev_ path when it fires.  No constant is
// taken from the reference (kMaxRows and kSpinBound are doorbell.hpp's own, sized by this model).
#include "runtime/doorbell.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

namespace hyper::doorbell {
namespace {

// A single block does both: thread 0 bounded-spins on the host's consumed word; if it times out it raises giveup
// and the block publishes nothing.  Otherwise every thread copies its share of the scores and the input, the block
// system-fences, and thread 0 raises the ready word.  The give-up is the whole point: a doorbell that cannot be
// served leaves the canonical path untouched instead of spinning the card forever.
__global__ void publish_kernel(const uint32_t* __restrict__ src_a, uint32_t* __restrict__ dst_a, int na,
                               const uint32_t* __restrict__ src_b, uint32_t* __restrict__ dst_b, int nb,
                               volatile uint32_t* sense, volatile uint32_t* ready, volatile uint32_t* giveup,
                               uint32_t want, uint32_t step, unsigned bound) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        ok = 1;
        unsigned i = 0;
        while (*sense != want) {
            if (++i >= bound) {
                *giveup = 1u;
                ok = 0;
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    if (!ok) return;
    for (int i = (int) threadIdx.x; i < na; i += (int) blockDim.x) dst_a[i] = src_a[i];
    for (int i = (int) threadIdx.x; i < nb; i += (int) blockDim.x) dst_b[i] = src_b[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *ready = step;
}

bool alloc(void** h, void** d, size_t bytes) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    if (cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess) {
        cudaFreeHost(*h);
        *h = nullptr;
        *d = nullptr;
        return false;
    }
    std::memset(*h, 0, bytes);
    return true;
}

}  // namespace

bool create(Block& b, int rows, int n_expert, int n_embd) {
    destroy(b);
    int can_map = 0;
    if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0) != cudaSuccess || !can_map) return false;
    b.rows = rows;
    b.n_expert = n_expert;
    b.n_embd = n_embd;
    const size_t rl_bytes = (size_t) rows * (size_t) n_expert * sizeof(float);
    const size_t x_bytes = (size_t) rows * (size_t) n_embd * sizeof(float);
    if (!alloc(&b.h_rl, &b.d_rl, rl_bytes) || !alloc(&b.h_x, &b.d_x, x_bytes)) {
        destroy(b);
        return false;
    }
    uint32_t *sense = nullptr, *ready = nullptr, *giveup = nullptr;
    if (!alloc((void**) &sense, (void**) &b.d_sense, sizeof(uint32_t)) ||
        !alloc((void**) &ready, (void**) &b.d_ready, sizeof(uint32_t)) ||
        !alloc((void**) &giveup, (void**) &b.d_giveup, sizeof(uint32_t))) {
        if (sense) cudaFreeHost(sense);
        if (ready) cudaFreeHost(ready);
        if (giveup) cudaFreeHost(giveup);
        destroy(b);
        return false;
    }
    b.h_sense = sense;
    b.h_ready = ready;
    b.h_giveup = giveup;
    b.ok = true;
    std::fprintf(stderr, "hyper: qwen4exp: router doorbell armed (%d rows mapped)\n", rows);
    return true;
}

void destroy(Block& b) {
    if (b.h_rl) cudaFreeHost(b.h_rl);
    if (b.h_x) cudaFreeHost(b.h_x);
    if (b.h_sense) cudaFreeHost(b.h_sense);
    if (b.h_ready) cudaFreeHost(b.h_ready);
    if (b.h_giveup) cudaFreeHost(b.h_giveup);
    b = Block{};
}

void publish_router(Block& b, const void* d_rl, const void* d_x, int n, void* stream, uint32_t want, uint32_t step) {
    if (!b.ok || n <= 0 || n > b.rows) return;
    // Clear a give-up from a previous layer only after the host has seen it; the host clears it when it falls back
    // (moe.cpp's fence), so here the word already reflects this publication's state.
    const int na = n * b.n_expert;
    const int nb = n * b.n_embd;
    publish_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        (const uint32_t*) d_rl, (uint32_t*) b.d_rl, na, (const uint32_t*) d_x, (uint32_t*) b.d_x, nb,
        (volatile uint32_t*) b.d_sense, (volatile uint32_t*) b.d_ready, (volatile uint32_t*) b.d_giveup, want, step,
        kDeviceSpinBound);
}

}  // namespace hyper::doorbell
