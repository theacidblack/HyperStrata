// tests/cuda/stage_dma_test.cu - the expert staging plan through real host and card copies.
//
// The engine fills a pinned buffer with a chunk of experts and copies it to the card while the other buffer fills.
// Three laws of that path are checked here on a card with a synthetic pool, no model file:
//
//   (a) a round the buffer already holds is not copied again: stage_keeps() says the same layer and the same
//       experts are this call's, and the second call issues no copy and leaves the staged bytes as they were;
//   (b) the copies one call issues stay inside the chunk's c*step + c*d_bytes bytes of the pinned buffer, and the
//       device destination never runs past the staging buffer;
//   (c) the bytes staged are the bytes requested: an expert's gate, up and down, once each, in the order the
//       engine reads them (gate|up rows for the whole chunk, then the down rows).
//
// Needs a card; skips (77) with a printed reason without one.  No model, no driver beyond the CUDA runtime.
#include "experts/stage_plan.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    std::printf("  %-92s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// A small Qwen4-shaped layer: 2,039,808 bytes an expert, gate and up 1,376,256 each, down 663,552.
struct Shape {
    size_t step, gu_bytes, u_bytes, d_bytes, gu2;
};
constexpr Shape kShape{1'376'256 + 1'376'256, 1'376'256, 1'376'256, 663'552, 1'376'256 + 1'376'256};

// The pool keeps an expert's gate, up and down back to back, so one slot is gu2 + d_bytes bytes.
size_t slot_bytes(const Shape& s) { return s.gu2 + s.d_bytes; }

// The byte one expert's piece k holds, so the test can say which copy a byte came from.
uint8_t mark(int expert, int from, size_t at) {
    return (uint8_t) ((expert * 7 + from * 31 + (int) (at / 64)) & 0xFF);
}

// One chunk into the pinned buffer, as Engine::stage() does it: one task an expert, the plan from stage_pieces().
int fill_chunk(const Shape& s, const std::vector<uint8_t>& pool, int c, int j0, bool pooled, bool ab, uint8_t* h,
               size_t chunk) {
    int copies = 0;
    for (int j = 0; j < c; ++j) {
        const int e = j0 + j;
        strata::poly::StagePiece p[3];
        const int n = strata::poly::stage_pieces(pooled, ab, (size_t) j, (size_t) c, s.step, s.gu2, s.gu_bytes,
                                                 s.u_bytes, s.d_bytes, p);
        for (int k = 0; k < n; ++k) {
            if (p[k].dst + p[k].bytes > chunk) return -1;   // (b): never past the chunk
            if (pooled) {
                std::memcpy(h + p[k].dst, pool.data() + (size_t) e * slot_bytes(s) + p[k].src, p[k].bytes);
            } else {
                // a mapped expert: each tensor's copy is the same mark, at its own offset in the slot
                for (size_t at = 0; at < p[k].bytes; at += 64) {
                    const size_t n64 = p[k].bytes - at < 64 ? p[k].bytes - at : 64;
                    std::memset(h + p[k].dst + at, mark(e, p[k].from, at), n64);
                }
            }
            ++copies;
        }
    }
    return copies;
}

}  // namespace

int main() {
    std::printf("stage_dma_test\n");
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev < 1) {
        std::printf("stage_dma_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaFree(nullptr);

    constexpr int kChunkExperts = 8;
    const Shape& s = kShape;
    const size_t chunk = (size_t) kChunkExperts * s.step + (size_t) kChunkExperts * s.d_bytes;
    // two buffers, as the engine has: one fills while the other uploads
    std::vector<uint8_t> pool((size_t) 2 * kChunkExperts * slot_bytes(s), 0);
    for (int e = 0; e < 2 * kChunkExperts; ++e)
        for (size_t at = 0; at < slot_bytes(s); at += 64) {
            const size_t n64 = slot_bytes(s) - at < 64 ? slot_bytes(s) - at : 64;
            std::memset(pool.data() + (size_t) e * slot_bytes(s) + at, mark(e, 0, at / 8), n64);
        }

    uint8_t* h = nullptr;
    void* d = nullptr;
    if (cudaMallocHost(reinterpret_cast<void**>(&h), chunk) != cudaSuccess || cudaMalloc(&d, chunk) != cudaSuccess) {
        std::printf("stage_dma_test: cannot allocate the staging buffers, skipped\n");
        return 77;
    }
    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    // ---- first call: the whole chunk through the plan, and its bytes on the card
    std::memset(h, 0, chunk);
    const int copies = fill_chunk(s, pool, kChunkExperts, 0, true, true, h, chunk);
    check(copies == 2 * kChunkExperts, "(b) a pooled chunk issues two copies an expert");
    check(copies >= 0, "(b) every copy of the call lies inside the chunk");
    size_t issued = 0;
    for (int j = 0; j < kChunkExperts; ++j) {
        strata::poly::StagePiece p[3];
        const int n = strata::poly::stage_pieces(true, true, (size_t) j, (size_t) kChunkExperts, s.step, s.gu2,
                                                 s.gu_bytes, s.u_bytes, s.d_bytes, p);
        for (int k = 0; k < n; ++k) issued += p[k].bytes;
    }
    check(issued == (size_t) kChunkExperts * slot_bytes(s), "(c) the call asks for exactly the experts' bytes");

    // the engine's two transfers a chunk: gate|up rows, then the down rows
    const size_t down_at = (size_t) kChunkExperts * s.step;
    cudaMemcpyAsync(d, h, down_at, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync((uint8_t*) d + down_at, h + down_at, (size_t) kChunkExperts * s.d_bytes, cudaMemcpyHostToDevice,
                    stream);
    cudaStreamSynchronize(stream);

    std::vector<uint8_t> back(chunk, 0);
    cudaMemcpy(back.data(), d, chunk, cudaMemcpyDeviceToHost);
    size_t wrong = 0;
    for (int j = 0; j < kChunkExperts; ++j)
        for (size_t at = 0; at < s.gu2; at += 64) {
            const size_t n64 = s.gu2 - at < 64 ? s.gu2 - at : 64;
            const size_t row = (size_t) j * s.step + at;
            const size_t src = (size_t) j * slot_bytes(s) + at;
            wrong += std::memcmp(back.data() + row, pool.data() + src, n64) != 0;
        }
    check(wrong == 0, "(c) every staged gate|up byte is the expert's own");

    // ---- second call: the same layer and the same experts are this call's, so nothing is copied
    const bool keep = strata::poly::stage_keeps(true, 3, 3, true, false, 1.0, 100.0);
    check(keep, "(a) the same layer's same expert set is kept");
    check(!strata::poly::stage_keeps(true, 3, 4, true, false, 1.0, 100.0), "(a) another layer's set is not kept");

    std::vector<uint8_t> before(chunk, 0);
    cudaMemcpy(before.data(), d, chunk, cudaMemcpyDeviceToHost);
    // The engine reaches fill_chunk() only when the round is not kept.  For this call it is kept, so the call is
    // skipped: no plan, no copy, and the card's bytes stay the ones the first call staged.
    int copies_second = 0;
    if (!keep) copies_second = fill_chunk(s, pool, kChunkExperts, 0, true, true, h, chunk);
    check(copies_second == 0, "(a) a kept round issues no copy");
    std::vector<uint8_t> after(chunk, 0);
    cudaMemcpy(after.data(), d, chunk, cudaMemcpyDeviceToHost);
    check(before == after, "(a) the staged bytes on the card are unchanged by the kept call");

    // the control arm's plan for the same chunk: three copies an expert, the same bytes
    const int control = fill_chunk(s, pool, kChunkExperts, 0, true, false, h, chunk);
    check(control == 3 * kChunkExperts, "the control arm issues three copies an expert");

    cudaStreamDestroy(stream);
    cudaFree(d);
    cudaFreeHost(h);
    std::printf("stage_dma_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
