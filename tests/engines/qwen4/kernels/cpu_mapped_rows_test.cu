// tests/engines/qwen4/kernels/cpu_mapped_rows_test.cu - the CPU rows reach the card through the mapped ring.
//
// The law: the CPU expert path writes its float rows straight into a pinned, device-mapped slot, rings the slot's
// word once, and the card reads the same bytes back.  No cudaMemcpy and no event sit between them.  An untouched
// region reads as zeros (the allocation is honest and the pages are locked), a written layer is byte-identical on
// both sides of the ring, two layers in sequence keep their own slots, and a word that never arrives raises the
// slot's giveup instead of hanging the card.  A layer with no CPU entry is not launched at all.  Revert the mapped
// path (create_ring/lookups/wait_layer) and this file does not compile or fails its byte-for-byte check.
//
// Needs a card; skips 77 with a printed reason when there is none.
#include "runtime/doorbell.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        ++failures;
    }
}

// Reads the mapped rows as raw words: the device is the reader, so a pageable region would fault here and the
// equality below would never be reached.
__global__ void read_rows_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

void read_slot(cudaStream_t s, const void* d_src, uint32_t* d_dst, int words) {
    read_rows_kernel<<<(words + 31) / 32, 32, 0, s>>>((const uint32_t*) d_src, d_dst, words);
}

}  // namespace

int main() {
    using namespace hyper::doorbell::cpu_rows;

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        cudaGetLastError();
        std::printf("cpu_mapped_rows_test: skip 77, needs a CUDA card\n");
        return 77;
    }
    cudaSetDevice(0);

    const int slots = 4, rows = 2, embd = 8;
    const int words = rows * embd;   // 16 floats a slot = 64 bytes
    Ring r;
    if (!create_ring(r, slots, rows, embd) || !r.ok) {
        std::printf("cpu_mapped_rows_test: skip 77, the ring could not be allocated\n");
        return 77;
    }

    // The allocation is honest: the rows are page-locked and mapped, and every slot has its own address.
    cudaPointerAttributes a{};
    const bool attrs_ok = cudaPointerGetAttributes(&a, r.h_rows) == cudaSuccess;
    if (!attrs_ok) cudaGetLastError();
#if CUDART_VERSION >= 10000
    check(attrs_ok && a.type == cudaMemoryTypeHost, "the rows are pinned host memory");
#else
    check(attrs_ok && a.memoryType == cudaMemoryTypeHost, "the rows are pinned host memory");
#endif
    check(attrs_ok && a.devicePointer != nullptr, "the rows have a device alias");
    check(r.d_rows != nullptr && r.d_door != nullptr && r.d_giveup != nullptr, "every alias was obtained once");
    check(host_rows(r, 0) != nullptr && host_rows(r, 1) != host_rows(r, 0), "slots have their own host address");
    check(device_rows(r, 0) != device_rows(r, 1), "slots have their own device address");

    uint32_t* d_scratch = nullptr;
    check(cudaMalloc((void**) &d_scratch, (size_t) words * sizeof(uint32_t)) == cudaSuccess, "device scratch");
    std::vector<uint32_t> back((size_t) words, 0xdeadbeefu);
    State st;

    // Case A: a slot nobody wrote reads as zeros, on the card.  A pageable or uninitialised region reads garbage.
    read_slot(nullptr, device_rows(r, 2), d_scratch, words);
    check(cudaMemcpy(back.data(), d_scratch, (size_t) words * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
          "read an untouched slot back");
    bool zeros = true;
    for (int i = 0; i < words; ++i) zeros = zeros && back[(size_t) i] == 0u;
    check(zeros, "an untouched slot reads as zeros");

    // Case B: the CPU path writes one layer's rows into the mapped slot, rings the word, and the device reads the
    // same bytes.  The pattern carries -0.0 and a NaN so the comparison is bit-exact, not value-equal.
    uint32_t want[16];
    for (int i = 0; i < words; ++i) want[i] = 0x3f000000u + (uint32_t) i * 0x00010001u;
    want[2] = 0x80000000u;   // -0.0
    want[5] = 0x7fc00000u;   // NaN
    const uint32_t seq_b = 5;
    const int slot_b = slot_of(seq_b, slots);
    std::memcpy(host_rows(r, slot_b), want, (size_t) words * sizeof(uint32_t));
    check(door_word(r, slot_b) != nullptr, "the slot has a word");
    publish(door_word(r, slot_b), seq_b);
    ++st.published;
    check(consume(door_word(r, slot_b)) == seq_b, "the release word carries the layer's sequence");
    check(wait_layer(r, st, seq_b, rows, nullptr), "a layer with CPU entries launches its wait");
    read_slot(nullptr, device_rows(r, slot_b), d_scratch, words);
    check(cudaMemcpy(back.data(), d_scratch, (size_t) words * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
          "read the written slot back");
    check(std::memcmp(back.data(), want, (size_t) words * sizeof(uint32_t)) == 0,
          "the CPU rows the card reads equal the host reference, byte for byte");

    // Case C: two layers in sequence keep their own slots; a ring slot is not overwritten by its neighbour.
    uint32_t want2[16];
    for (int i = 0; i < words; ++i) want2[i] = 0x40000000u - (uint32_t) i * 0x00000301u;
    const uint32_t seq_c = seq_b + 1;
    const int slot_c = slot_of(seq_c, slots);
    check(slot_c != slot_b, "the next layer takes another slot");
    std::memcpy(host_rows(r, slot_c), want2, (size_t) words * sizeof(uint32_t));
    publish(door_word(r, slot_c), seq_c);
    ++st.published;
    check(wait_layer(r, st, seq_c, rows, nullptr), "the second layer launches its wait");
    read_slot(nullptr, device_rows(r, slot_c), d_scratch, words);
    check(cudaMemcpy(back.data(), d_scratch, (size_t) words * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
          "read the second slot back");
    check(std::memcmp(back.data(), want2, (size_t) words * sizeof(uint32_t)) == 0, "the second layer is identical too");
    check(std::memcmp(host_rows(r, slot_b), want, (size_t) words * sizeof(uint32_t)) == 0,
          "the first slot still holds the first layer");

    // Case D: a layer with no CPU entry is not launched at all.
    const unsigned waits_before = st.waits, skipped_before = st.skipped;
    check(!wait_layer(r, st, seq_c + 1, 0, nullptr), "no CPU entries: no wait is launched");
    check(st.waits == waits_before, "the wait counter did not move");
    check(st.skipped == skipped_before + 1, "the layer is counted as skipped");

    // Case E: a word that never arrives raises the give-up and returns; it does not hang the card.
    const uint32_t seq_e = seq_c + 2;
    const int slot_e = slot_of(seq_e, slots);
    publish(door_word(r, slot_e), 1u);   // some earlier word, never `seq_e`
    check(wait_layer(r, st, seq_e, rows, nullptr), "the wait is launched");
    check(cudaDeviceSynchronize() == cudaSuccess, "the bounded wait returns");
    check(giveup_word(r, slot_e) != nullptr && *giveup_word(r, slot_e) == 1u,
          "an unanswered wait raises the give-up word instead of hanging");
    check(st.waits >= 3, "every launched wait was counted");

    cudaFree(d_scratch);
    destroy_ring(r);
    check(!r.ok, "the ring is destroyed");

    if (failures == 0) {
        std::printf("PASS cpu_mapped_rows: 26 checks\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL %d cpu_mapped_rows checks\n", failures);
    return 1;
}
