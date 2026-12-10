// src/hyper/arch/qwen4/runtime/doorbell.cu - the mapped pinned block and the two ends of the router doorbell.
//
// Structure from the reference decode/layer.cpp "THE DOORBELL" and elementwise.cu (doorbell_publish_kernel,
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

bool create(Block& b, int rows, int n_expert, int n_embd, int top_k) {
    destroy(b);
    int can_map = 0;
    if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0) != cudaSuccess || !can_map) return false;
    b.rows = rows;
    b.n_expert = n_expert;
    b.n_embd = n_embd;
    b.top_k = top_k > 0 ? top_k : 0;
    const size_t rl_bytes = (size_t) rows * (size_t) n_expert * sizeof(float);
    const size_t x_bytes = (size_t) rows * (size_t) n_embd * sizeof(float);
    if (!alloc(&b.h_rl, &b.d_rl, rl_bytes) || !alloc(&b.h_x, &b.d_x, x_bytes)) {
        destroy(b);
        return false;
    }
    if (b.top_k > 0) {
        const size_t pick_bytes = (size_t) rows * (size_t) b.top_k;
        if (!alloc((void**) &b.h_idx, (void**) &b.d_idx, pick_bytes * sizeof(int32_t)) ||
            !alloc((void**) &b.h_w, (void**) &b.d_w, pick_bytes * sizeof(float)) ||
            !alloc((void**) &b.h_fb, (void**) &b.d_fb, sizeof(uint32_t))) {
            destroy(b);
            return false;
        }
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
    if (b.h_idx) cudaFreeHost(b.h_idx);
    if (b.h_w) cudaFreeHost(b.h_w);
    if (b.h_fb) cudaFreeHost(b.h_fb);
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

// ---------------------------------------------------------------------------------------------------------------
// The CPU expert rows' ring: the allocation, the wait kernel and its launch.  See doorbell.hpp (cpu_rows) for the
// contract; this file owns only the CUDA half.
namespace cpu_rows {
namespace {

// One block, one thread.  Thread 0 polls the slot's word; when it carries `seq` the kernel takes one system
// acquire fence and returns, which orders the consumer's later reads of the mapped rows after the observation.
// A give-up writes the slot's giveup word and returns without the fence, so a lost word is a fallback, not a hang.
// __nanosleep is sm_70 and up; an older lane spins, which is correct and only reached when the word is late.
__global__ void rows_wait_kernel(volatile uint32_t* door, volatile uint32_t* giveup, uint32_t want, unsigned bound) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    unsigned i = 0;
    while (*door != want) {
        if (++i >= bound) {
            *giveup = 1u;
            return;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(kSleepNs);
#endif
    }
    __threadfence_system();
}

// cudaHostAlloc with cudaHostAllocMapped, and the device alias kept from that one call.  The memset matters for
// the "untouched reads as zeros" law: the allocation is honest about what it hands out.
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

// The allocation is honest only if the pages are locked and mapped.  A pageable region on WDDM faults a page a
// read, so a ring that is not pinned is a ring we refuse to hand out.
bool pinned_mapped(void* h, void* d) {
    unsigned flags = 0;
    if (cudaHostGetFlags(&flags, h) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if ((flags & cudaHostAllocMapped) == 0) return false;
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, h) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
#if CUDART_VERSION >= 10000
    const bool host = a.type == cudaMemoryTypeHost;
#else
    const bool host = a.memoryType == cudaMemoryTypeHost;
#endif
    return host && a.devicePointer != nullptr && d != nullptr;
}

}  // namespace

bool create_ring(Ring& r, int slots, int rows, int n_embd) {
    destroy_ring(r);
    if (slots <= 0 || rows <= 0 || n_embd <= 0) return false;
    int can_map = 0;
    if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0) != cudaSuccess || !can_map) return false;
    r.slots = slots;
    r.rows = rows;
    r.n_embd = n_embd;
    r.row_bytes = slot_bytes(rows, n_embd);
    if (!alloc(&r.h_rows, &r.d_rows, (size_t) slots * r.row_bytes) ||
        !alloc(reinterpret_cast<void**>(&r.h_door), reinterpret_cast<void**>(&r.d_door), (size_t) slots * sizeof(uint32_t)) ||
        !alloc(reinterpret_cast<void**>(&r.h_giveup), reinterpret_cast<void**>(&r.d_giveup), (size_t) slots * sizeof(uint32_t))) {
        destroy_ring(r);
        return false;
    }
    if (!pinned_mapped(r.h_rows, r.d_rows) || !pinned_mapped(r.h_door, r.d_door) ||
        !pinned_mapped(r.h_giveup, r.d_giveup)) {
        std::fprintf(stderr, "hyper: qwen4exp: the CPU rows' ring was not page-locked and mapped; the copy path stays\n");
        destroy_ring(r);
        return false;
    }
    r.ok = true;
    std::fprintf(stderr, "hyper: qwen4exp: CPU rows mapped, %d slots of %d x %d floats\n", slots, rows, n_embd);
    return true;
}

void destroy_ring(Ring& r) {
    if (r.h_rows) cudaFreeHost(r.h_rows);
    if (r.h_door) cudaFreeHost(r.h_door);
    if (r.h_giveup) cudaFreeHost(r.h_giveup);
    r = Ring{};
}

bool wait_layer(Ring& r, State& st, uint32_t seq, int cpu_entries, void* stream) {
    if (!needs_wait(cpu_entries) || !r.ok || r.slots <= 0) {
        ++st.skipped;
        return false;
    }
    const int slot = slot_of(seq, r.slots);
    rows_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>((volatile uint32_t*) (r.d_door + slot),
                                                         (volatile uint32_t*) (r.d_giveup + slot), seq,
                                                         kDeviceSpinBound);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        ++st.skipped;
        return false;
    }
    ++st.waits;
    return true;
}

}  // namespace cpu_rows

}  // namespace hyper::doorbell
