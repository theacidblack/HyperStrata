// tests/engines/qwen4/model/kv_host_gather_test.cu - the fused host KV gather, on a card.
//
// One kernel must move every planned block of every plane from the pinned host arena into the slab
// and map its rows, replacing the per-block, per-plane cudaMemcpy2DAsync loop.  This test builds a
// synthetic pinned arena with a known byte pattern and a device row table, then checks:
//
//   1. a plan of 8 blocks into 8 slots copies every plane's bytes exactly;
//   2. row_slot maps all four positions of every planned block, and leaves a block that is not in
//      the plan at -1;
//   3. a second, overlapping plan writes only its own blocks: the two slots it does not name keep
//      every byte, and row_slot follows the new mapping, clipped at max_rows;
//   4. an inconsistent plan (n_planes past the array) is refused and changes no byte.
//
// Needs a card; exits 77 without one, as the other card tests do.  Not in the fast lane.
#include "cache/kv_host/gather.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using hyper::kv_host::GatherPlan;
using hyper::kv_host::kv_host_gather;

namespace {

int checks = 0;
int fails = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) ++fails;
    std::printf("  %-5s %s\n", ok ? "ok" : "FAIL", what);
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_host_gather_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int kPlanes = 4;
constexpr int kRows = 4;
constexpr int kSlots = 8;
constexpr int kBlocks = 16;
constexpr int kRowTable = kBlocks * kRows;  // 64 entries allocated
constexpr int kMaxRows = 44;                // resolve()'s bound: blocks 0..10 map, block 11 clips

// 64, 40, 24, 32: 40 is not a multiple of 16, so the bytewise tail of every block is exercised too.
const size_t kRowBytes[kPlanes] = {64, 40, 24, 32};

size_t block_span(int plane) { return static_cast<size_t>(kRows) * kRowBytes[plane]; }

// A byte unique to (block, plane, offset), so a copy from the wrong block or plane is caught.
uint8_t pattern(int block, int plane, size_t off) {
    return static_cast<uint8_t>((static_cast<unsigned>(block) * 131u +
                                 static_cast<unsigned>(plane) * 67u + static_cast<unsigned>(off) * 7u + 11u) &
                                0xffu);
}

// Compare the slab slot's byte range with the host block's byte range for one plane.
bool plane_matches(int plane, const std::vector<uint8_t>& slab, int block, int slot,
                   const std::vector<uint8_t>& host) {
    const size_t span = block_span(plane);
    return std::memcmp(slab.data() + static_cast<size_t>(slot) * span,
                       host.data() + static_cast<size_t>(block) * span, span) == 0;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("kv_host_gather_test: no CUDA device, skipped\n");
        return 77;
    }

    // ---- the synthetic pinned arena and the slab.
    uint8_t* host[kPlanes] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* slab[kPlanes] = {nullptr, nullptr, nullptr, nullptr};
    std::vector<uint8_t> host_copy[kPlanes], slab_copy[kPlanes];

    for (int p = 0; p < kPlanes; ++p) {
        const size_t span = block_span(p);
        ck(cudaHostAlloc(reinterpret_cast<void**>(&host[p]), span * static_cast<size_t>(kBlocks),
                         cudaHostAllocDefault),
           "cudaHostAlloc");
        ck(cudaMalloc(reinterpret_cast<void**>(&slab[p]), span * static_cast<size_t>(kSlots)), "cudaMalloc");
        for (int b = 0; b < kBlocks; ++b)
            for (size_t o = 0; o < span; ++o)
                host[p][static_cast<size_t>(b) * span + o] = pattern(b, p, o);
        ck(cudaMemset(slab[p], 0xAA, span * static_cast<size_t>(kSlots)), "cudaMemset");
    }

    int32_t* d_blocks = nullptr;
    int32_t* d_slots = nullptr;
    int32_t* d_row = nullptr;
    ck(cudaMalloc(reinterpret_cast<void**>(&d_blocks), sizeof(int32_t) * kBlocks), "cudaMalloc blocks");
    ck(cudaMalloc(reinterpret_cast<void**>(&d_slots), sizeof(int32_t) * kBlocks), "cudaMalloc slots");
    ck(cudaMalloc(reinterpret_cast<void**>(&d_row), sizeof(int32_t) * kRowTable), "cudaMalloc row");
    std::vector<int32_t> row(kRowTable, -1);
    ck(cudaMemcpy(d_row, row.data(), sizeof(int32_t) * kRowTable, cudaMemcpyHostToDevice), "row init");

    // ---- 1 and 2: eight blocks into eight slots, every plane exact, every row mapped.
    {
        int32_t blocks[8], slots[8];
        for (int i = 0; i < 8; ++i) {
            blocks[i] = i;
            slots[i] = i;
        }
        ck(cudaMemcpy(d_blocks, blocks, sizeof(blocks), cudaMemcpyHostToDevice), "blocks A");
        ck(cudaMemcpy(d_slots, slots, sizeof(slots), cudaMemcpyHostToDevice), "slots A");

        GatherPlan plan{};
        plan.n_blocks = 8;
        plan.blocks_d = d_blocks;
        plan.slots_d = d_slots;
        plan.n_planes = kPlanes;
        plan.rows_per_block = kRows;
        plan.row_slot_d = d_row;
        plan.max_rows = kMaxRows;
        for (int p = 0; p < kPlanes; ++p) {
            plan.host_planes[p] = host[p];
            plan.slab_planes[p] = slab[p];
            plan.plane_row_bytes[p] = kRowBytes[p];
        }

        kv_host_gather(plan, 0);
        ck(cudaDeviceSynchronize(), "sync A");

        for (int p = 0; p < kPlanes; ++p) {
            slab_copy[p].resize(block_span(p) * static_cast<size_t>(kSlots));
            ck(cudaMemcpy(slab_copy[p].data(), slab[p], slab_copy[p].size(), cudaMemcpyDeviceToHost),
               "floor A");
            host_copy[p].assign(host[p], host[p] + block_span(p) * static_cast<size_t>(kBlocks));
        }

        bool copied = true;
        for (int i = 0; i < 8; ++i)
            for (int p = 0; p < kPlanes; ++p)
                copied = copied && plane_matches(p, slab_copy[p], blocks[i], slots[i], host_copy[p]);
        check(copied, "plan A: every block of every plane copies byte for byte");

        ck(cudaMemcpy(row.data(), d_row, sizeof(int32_t) * kRowTable, cudaMemcpyDeviceToHost), "row A");
        bool mapped = true, untouched = true;
        for (int i = 0; i < 8; ++i)
            for (int r = 0; r < kRows; ++r)
                mapped = mapped && row[blocks[i] * kRows + r] == slots[i] * kRows + r;
        for (int b = 8; b < kBlocks; ++b)
            for (int r = 0; r < kRows; ++r)
                if (b * kRows + r < kRowTable) untouched = untouched && row[b * kRows + r] == -1;
        check(mapped, "plan A: row_slot maps all four positions of every planned block");
        check(untouched, "plan A: a block outside the plan stays at -1");
    }

    // ---- 3: an overlapping plan writes only its own blocks.
    {
        std::vector<uint8_t> before[kPlanes];
        for (int p = 0; p < kPlanes; ++p) before[p] = slab_copy[p];

        int32_t blocks[6] = {6, 7, 8, 9, 10, 11};
        int32_t slots[6] = {2, 3, 0, 1, 4, 5};
        ck(cudaMemcpy(d_blocks, blocks, sizeof(blocks), cudaMemcpyHostToDevice), "blocks B");
        ck(cudaMemcpy(d_slots, slots, sizeof(slots), cudaMemcpyHostToDevice), "slots B");

        GatherPlan plan{};
        plan.n_blocks = 6;
        plan.blocks_d = d_blocks;
        plan.slots_d = d_slots;
        plan.n_planes = kPlanes;
        plan.rows_per_block = kRows;
        plan.row_slot_d = d_row;
        plan.max_rows = kMaxRows;
        for (int p = 0; p < kPlanes; ++p) {
            plan.host_planes[p] = host[p];
            plan.slab_planes[p] = slab[p];
            plan.plane_row_bytes[p] = kRowBytes[p];
        }

        kv_host_gather(plan, 0);
        ck(cudaDeviceSynchronize(), "sync B");

        for (int p = 0; p < kPlanes; ++p) {
            ck(cudaMemcpy(slab_copy[p].data(), slab[p], slab_copy[p].size(), cudaMemcpyDeviceToHost),
               "floor B");
            host_copy[p].assign(host[p], host[p] + block_span(p) * static_cast<size_t>(kBlocks));
        }

        bool copied = true;
        for (int i = 0; i < 6; ++i)
            for (int p = 0; p < kPlanes; ++p)
                copied = copied && plane_matches(p, slab_copy[p], blocks[i], slots[i], host_copy[p]);
        check(copied, "plan B: every named block lands in its new slot");

        bool quiet = true;
        for (int s = 6; s < kSlots; ++s)
            for (int p = 0; p < kPlanes; ++p) {
                const size_t span = block_span(p);
                quiet = quiet && std::memcmp(slab_copy[p].data() + static_cast<size_t>(s) * span,
                                             before[p].data() + static_cast<size_t>(s) * span,
                                             span) == 0;
            }
        check(quiet, "plan B: an untouched slot keeps every byte");

        ck(cudaMemcpy(row.data(), d_row, sizeof(int32_t) * kRowTable, cudaMemcpyDeviceToHost), "row B");
        bool mapped = true;
        for (int i = 0; i < 6; ++i)
            for (int r = 0; r < kRows; ++r) {
                const int pos = blocks[i] * kRows + r;
                const int want = slots[i] * kRows + r;
                if (pos < kMaxRows) mapped = mapped && row[pos] == want;
            }
        check(mapped, "plan B: row_slot follows the new mapping within max_rows");
        check(row[11 * kRows + 0] == -1 && row[11 * kRows + 3] == -1,
              "plan B: the block past max_rows is clipped, never written");
    }

    // ---- 4: a refused plan launches nothing.
    {
        std::vector<uint8_t> before[kPlanes];
        for (int p = 0; p < kPlanes; ++p) before[p] = slab_copy[p];
        std::vector<int32_t> row_before = row;

        GatherPlan plan{};
        plan.n_blocks = 6;
        plan.blocks_d = d_blocks;
        plan.slots_d = d_slots;
        plan.n_planes = 5;  // past the four plane slots: refused by name
        plan.rows_per_block = kRows;
        plan.row_slot_d = d_row;
        plan.max_rows = kMaxRows;
        for (int p = 0; p < kPlanes; ++p) {
            plan.host_planes[p] = host[p];
            plan.slab_planes[p] = slab[p];
            plan.plane_row_bytes[p] = kRowBytes[p];
        }

        kv_host_gather(plan, 0);
        ck(cudaDeviceSynchronize(), "sync C");

        bool quiet = true;
        for (int p = 0; p < kPlanes; ++p) {
            std::vector<uint8_t> got(slab_copy[p].size());
            ck(cudaMemcpy(got.data(), slab[p], got.size(), cudaMemcpyDeviceToHost), "floor C");
            quiet = quiet && got == before[p];
        }
        check(quiet, "a refused plan changes no slab byte");

        ck(cudaMemcpy(row.data(), d_row, sizeof(int32_t) * kRowTable, cudaMemcpyDeviceToHost), "row C");
        check(row == row_before, "a refused plan changes no row_slot entry");
    }

    for (int p = 0; p < kPlanes; ++p) {
        ck(cudaFree(slab[p]), "free slab");
        ck(cudaFreeHost(host[p]), "free host");
    }
    ck(cudaFree(d_blocks), "free blocks");
    ck(cudaFree(d_slots), "free slots");
    ck(cudaFree(d_row), "free row");

    std::printf("kv_host_gather_test: %d checks, %d failed\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
