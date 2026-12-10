// kernels/prefill/prefill_mmq_down.cu - the staged-tile K-quant expert DOWN projection of
// prefill_mmq_down.hpp. One launch: a block stages its tile of down rows (kPrefillMmqDownTileRows
// rows) in shared memory once, then loops its group's entries in chunks of
// kPrefillMmqDownPromptTile, staging each chunk's Q8_1 intermediates and dotting every staged row
// against every entry of the chunk. Each staged weight byte is read from global memory once a
// block, however many entries the group holds.
//
// The arithmetic is not the reference tile's: the reference staged instances sum on tensor cores in
// another order (the native_kernel form). This copy
// keeps kernels/misc/kernels.cu's moe_q5k_dot order exactly - the same kqs assignment, the same
// kbx walk, the same two dp4a an i half in the same nesting, the same sumf_d/sumf_m accumulation,
// the same cross-warp partials added in warp order and the same warp XOR tree, transcribed from
// kernels/moe/moe_fused_iq.cu's copy of that dot - so every output row is moe_down_q_kernel<3>'s
// row bit for bit and a parity test can gate the tile. What staging changes is only where the
// bytes are read from (shared memory, read once) and how many entries share the read.
//
// Copy discipline: GGUF blocks are 2-byte aligned and a Q5_K row at n_ff % 256 == 0 is an even
// number of bytes (352 B at 512), so both staged copies move uint16_t words: no aligned vector
// load is ever formed from a blob the loader only promised 2-byte alignment. The activation copy
// is byte-wise off the caller's own Q8_1 rows, which are 36-byte blocks at any offset.
#include "kernels/prefill/prefill_mmq_down.hpp"
#include "kernels/misc/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace hyper::qwen4 {
namespace {

constexpr int kW = 32;

// The CUDA Q8_1 block and the Q5_K super-block, as kernels/misc/kernels.cu lays them out
// (MoeQ81 / MoeQ5K there, 36 and 176 bytes).
struct PrefillQ81 { __half2 ds; int8_t qs[32]; };
struct PrefillQ5K { __half2 dm; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
static_assert(sizeof(PrefillQ81) == 36, "Q8_1 is 36 bytes");
static_assert(sizeof(PrefillQ5K) == 176, "Q5_K is 176 bytes");

__device__ __forceinline__ float prefill_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, kW);
    return v;
}

// The 6-bit scales and mins of Q5_K, branchless (llama.cpp; kernels/misc/kernels.cu's
// moe_k_scale_min, copied there and in kernels/moe/moe_fused_iq.cu).
__device__ __forceinline__ void moe_k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}

// moe_q5k_dot of kernels/misc/kernels.cu, byte for byte in its accumulation: per i half, dot1
// nests the second dp4a inside the first's accumulator, dot2 likewise, sumf_d and sumf_m add in
// i order, and the row value is dm.x * sumf_d - dm.y * sumf_m.
__device__ __forceinline__ float moe_q5k_dot(const PrefillQ5K* __restrict__ w, const PrefillQ81* __restrict__ x,
                                              int iqs) {
    int vl[2], vh[2], u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(w->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(w->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    uint16_t aux[2];
    moe_k_scale_min(w->scales, bq8_offset, aux);
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const PrefillQ81* bq8i = x + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = HYPER_DP4A(v0i, u[2 * i], HYPER_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = HYPER_DP4A(0x01010101, u[2 * i], HYPER_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm = __half22float2(w->dm);
    return dm.x * sumf_d - dm.y * sumf_m;
}

// One staged weight row against a chunk of entries, in kernels/misc/kernels.cu's
// moe_row_dot_t_multi<3> walk: kqs = 2 * (tid % 16), kbx from tid / 16 with stride 8, each weight
// super-block read once from shared memory and applied to every entry, warp partials added in
// warp order, then the XOR tree. `part` holds (kPrefillMmqDownWarps - 1) * kW floats per entry.
__device__ __forceinline__ void moe_q5k_row_dot_multi(const uint8_t* wrow, const PrefillQ81* const* xs, int nent,
                                                      int blocks_per_row, int tid, float* part, float* vals) {
    const int lane = tid & 31, warp = tid >> 5;
    float tmp[kPrefillMmqDownPromptTile] = {};
    const int kqs = 2 * (tid % 16);
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += 8) {
        const uint8_t* wb = wrow + std::size_t(kbx) * kPrefillMmqDownQ5kBytes;
#pragma unroll
        for (int e = 0; e < kPrefillMmqDownPromptTile; ++e) {
            if (e >= nent) break;
            const PrefillQ81* xb = xs[e] + std::size_t(kbx) * 8;
            tmp[e] += moe_q5k_dot(reinterpret_cast<const PrefillQ5K*>(wb), xb, kqs);
        }
    }
    if (warp > 0) {
#pragma unroll
        for (int e = 0; e < kPrefillMmqDownPromptTile; ++e)
            if (e < nent) part[(e * (kPrefillMmqDownWarps - 1) + warp - 1) * kW + lane] = tmp[e];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int e = 0; e < kPrefillMmqDownPromptTile; ++e) {
            if (e >= nent) break;
            float v = tmp[e];
#pragma unroll
            for (int l = 0; l < kPrefillMmqDownWarps - 1; ++l) v += part[(e * (kPrefillMmqDownWarps - 1) + l) * kW + lane];
            vals[e] = prefill_warp_sum(v);
        }
    }
    __syncthreads();
}

// grid (ceil(n_embd / kPrefillMmqDownTileRows), n_groups), 128 threads. Dynamic shared memory is
// prefill_mmq_down_smem_bytes(n_ff), laid out [staged weights][staged activations][warp partials],
// each segment 16-byte aligned - the offsets below recompute the header's figure for this n_ff.
__global__ void __launch_bounds__(kPrefillMmqDownThreads)
prefill_mmq_down_kernel(const void* const* table, const int32_t* grp_expert, const int32_t* grp_start,
                        const int32_t* ent_slot, const PrefillQ81* __restrict__ hq, float* __restrict__ out,
                        int n_groups, int n_ff, int n_embd, std::size_t down_off, std::size_t d_row) {
    const int g = int(blockIdx.y);
    if (g >= n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const uint8_t* blob = static_cast<const uint8_t*>(table[grp_expert[g]]);
    const uint8_t* down = blob + down_off;
    const int nb = n_ff / kPrefillMmqDownQk;    // Q5_K super-blocks a down row (2 at n_ff 512)
    const int hb = n_ff / kPrefillMmqDownBlock;  // Q8_1 blocks an entry's intermediate row (16 at 512)
    const int r0 = int(blockIdx.x) * kPrefillMmqDownTileRows;
    const int rows_here = min(kPrefillMmqDownTileRows, n_embd - r0);
    if (rows_here <= 0) return;
    extern __shared__ __align__(16) uint8_t smem[];
    const std::size_t w_bytes = (std::size_t(kPrefillMmqDownTileRows) * d_row + 15) / 16 * 16;
    const std::size_t x_bytes =
        (std::size_t(kPrefillMmqDownPromptTile) * std::size_t(hb) * 36 + 15) / 16 * 16;
    uint8_t* s_w = smem;                 // [kPrefillMmqDownTileRows][d_row] staged down rows
    uint8_t* s_x = smem + w_bytes;       // [kPrefillMmqDownPromptTile][hb * 36] staged activations
    float* part = reinterpret_cast<float*>(s_x + x_bytes);
    // Stage this block's weight tile once (2-byte words: the blob's promise) and keep it for every
    // entry chunk of the group; the entry loop below never reads the blob again.
    {
        const uint16_t* wsrc = reinterpret_cast<const uint16_t*>(down + std::size_t(r0) * d_row);
        uint16_t* wdst = reinterpret_cast<uint16_t*>(s_w);
        const std::size_t wu16 = std::size_t(rows_here) * d_row / 2;
        for (std::size_t i = tid; i < wu16; i += kPrefillMmqDownThreads) wdst[i] = wsrc[i];
    }
    __syncthreads();
    for (int ec = e0; ec < e1; ec += kPrefillMmqDownPromptTile) {
        const int ne = min(kPrefillMmqDownPromptTile, e1 - ec);
        // Stage this chunk's activations, one entry's 36-byte blocks at a time.
        for (int e = 0; e < ne; ++e) {
            const uint8_t* xsrc =
                reinterpret_cast<const uint8_t*>(hq + std::size_t(ent_slot[ec + e]) * hb);
            uint8_t* xdst = s_x + std::size_t(e) * std::size_t(hb) * 36;
            for (int b = tid; b < hb * 36; b += kPrefillMmqDownThreads) xdst[b] = xsrc[b];
        }
        __syncthreads();
        const PrefillQ81* xs[kPrefillMmqDownPromptTile];
        float* ys[kPrefillMmqDownPromptTile];
#pragma unroll
        for (int i = 0; i < kPrefillMmqDownPromptTile; ++i) {
            xs[i] = reinterpret_cast<const PrefillQ81*>(s_x + std::size_t(i) * std::size_t(hb) * 36);
            ys[i] = i < ne ? out + std::size_t(ent_slot[ec + i]) * n_embd : out;
        }
        float vals[kPrefillMmqDownPromptTile];
        for (int r = 0; r < rows_here; ++r) {
            moe_q5k_row_dot_multi(s_w + std::size_t(r) * d_row, xs, ne, nb, tid, part, vals);
            if (warp == 0 && lane == 0) {
#pragma unroll
                for (int i = 0; i < kPrefillMmqDownPromptTile; ++i) if (i < ne) ys[i][r0 + r] = vals[i];
            }
        }
        __syncthreads();  // the staged activations are this chunk's; the next chunk overwrites them
    }
}

int g_prefill_mmq_down_launches = 0;

}  // namespace

void prefill_mmq_down_launch(const PrefillMmqDownArgs& a, void* stream) {
    g_prefill_mmq_down_launches = 0;
    if (!prefill_mmq_down_on()) return;  // the arm, read once: off launches nothing, MMQ keeps the layer
    if (a.table == nullptr || a.grp_expert == nullptr || a.grp_start == nullptr || a.ent_slot == nullptr ||
        a.hq == nullptr || a.out == nullptr)
        return;
    if (a.n_groups < 1) return;
    if (!prefill_mmq_down_supported(a.n_embd, a.n_ff, a.gu_type, a.down_type)) return;
    if (a.d_row != prefill_mmq_down_row_bytes(a.n_ff)) return;  // the row stride the walk reads, or nothing runs
    const std::size_t smem = prefill_mmq_down_smem_bytes(a.n_ff);
    if (smem > kPrefillMmqDownMaxSmemBytes) return;  // wider than this card's tile: MMQ keeps the layer
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 grid(unsigned(prefill_mmq_down_blocks(a.n_embd)), unsigned(a.n_groups));
    prefill_mmq_down_kernel<<<grid, kPrefillMmqDownThreads, smem, s>>>(
        a.table, a.grp_expert, a.grp_start, a.ent_slot, static_cast<const PrefillQ81*>(a.hq), a.out, a.n_groups,
        a.n_ff, a.n_embd, a.down_off, a.d_row);
    g_prefill_mmq_down_launches = 1;
}

int prefill_mmq_down_last_launches() { return g_prefill_mmq_down_launches; }

}  // namespace hyper::qwen4
