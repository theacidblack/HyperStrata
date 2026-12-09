// src/hyper/arch/qwen4/kernels/mmq_nvfp4_halves.cu - NVFP4 prompt products on Ampere as halves: the weights dequantized into shared
// memory a tile at a time and multiplied on the FP16 tensor cores, the activations decoded from the Q8_1 rows
// quantize() already made, FP32 sums.
//
// Why: sm_86 has no FP4 core, so mmq_nvfp4.cu's W4A8 tiles expand every E2M1 weight to int8 and apply a UE4M3
// scale per 16 values in FP32 after each int8 step.  This follows the fix
// upstream 0.2.20 ships by default on every card (mmq_own.cu, gemm_iq_f16_grouped): one scale per half, no
// per-16-value FP32 multiply, one weight decode per tile.
//
// The kernel is mmq_own.cu's gemm_iq_f16_grouped_kernel (WG_BM 64, WG_BN 128, WG_XK 128, WG_MT 4), its NVFP4
// decode, and its 128-value NVFP4 tile for rows that are not whole 256s.  Changed here: the activations are read
// from the block_q8_1_mmq image quantize() wrote (one float scale per 32 values) and decoded to halves in shared
// memory, so q8_bytes(), quantize() and the engine's buffers stay as they are; and rows go to dst's row ids[i]
// through the warp's 16x16 scratch, so the launch needs no row buffer of its own.
//
// HYPER_NVFP4_HALVES=0 puts type 40 back on the LUT tiles for a same-binary A/B.  Another card never reaches
// this unit: nvfp4_halves_takes checks for sm_86.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef GGML_USE_HIP
#include <mma.h>
#endif

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "platform/device.hpp"
#include "platform/gpu_lane.hpp"
#include "platform/gpu_tier.hpp"

namespace hyper {
namespace {

constexpr int kBN = 128;      // weight rows a block
constexpr int kBM = 64;       // token rows an m-tile
constexpr int kXK = 128;      // values the kernel reads a step
constexpr int kMT = 4;        // m-tiles a launch walks per expert
constexpr int kThreads = 256;
constexpr int kNv4Values = 64;   // values of a block_nvfp4
constexpr int kNv4Bytes = 36;    // d[4] + qs[32]

// the two GGUF images the kernel reads
struct nv4_block {
    uint8_t d[4];
    uint8_t qs[32];
};
struct q8_mmq_block {
    float d4[4];
    int8_t qs[128];
};
static_assert(sizeof(nv4_block) == kNv4Bytes, "NVFP4 block is 4 UE4M3 scales and 32 bytes of codes");
static_assert(sizeof(q8_mmq_block) == 128 + 16, "block_q8_1_mmq is 128 int8 and four 32-bit fields");

// E2M1 values doubled, as ggml's kvalues_fp4; the scale below is halved to match (ggml_cuda_ue4m3_to_fp32 / 2)
__device__ const int8_t kFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// ggml_cuda_ue4m3_to_fp32 * 0.5, built from the bits: every one of the 256 values is exact in FP32.  0x7F (NaN)
// and 0xFF read as zero, as ggml's does.
__device__ __forceinline__ float ue4m3_half(uint8_t x) {
    if (x == 0 || x == 0x7F || x == 0xFF) return 0.0f;
    const uint32_t ex = (x >> 3) & 0xF, man = x & 0x7;
    return ex == 0 ? (float) man * 0.0009765625f : __uint_as_float(((ex + 119u) << 23) | (man << 20));
}

// A 256-value window of a weight row (four block_nvfp4): thread tid writes 8 values of block tid / 8, the same
// split as upstream's dq_nvfp4
__device__ __forceinline__ void dq_nv4_256(const uint8_t* row, int64_t ibs, __half* yy, int tid) {
    const nv4_block* x = reinterpret_cast<const nv4_block*>(row) + ibs * 4;
    const int b = tid / 8, part = tid % 8;
    const int s = part / 2;
    const float d = ue4m3_half(x[b].d[s]);
    const uint8_t* q = x[b].qs + s * 8;
    __half* o = yy + b * kNv4Values + part * 8;
    const bool hi = (part & 1) != 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t v0 = q[2 * j], v1 = q[2 * j + 1];
        const int c0 = hi ? (v0 >> 4) : (v0 & 0x0F);
        const int c1 = hi ? (v1 >> 4) : (v1 & 0x0F);
        *reinterpret_cast<__half2*>(o + 2 * j) =
            __floats2half2_rn((float) kFp4[c0] * d, (float) kFp4[c1] * d);
    }
}

size_t card_shared() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    // The opt-in shared-memory ceiling is a lane fact the resolver already holds; asking it keeps the
    // number in one table instead of a second driver read here.
    const hyper::core::GpuLane* l = hyper::core::gpu_lane(hyper::core::device_cc(dev));
    return l ? (size_t) l->smem_block : 0;
}

// shared memory a block takes: the weights (BN rows of WK + 8 halves) and the activations (BM rows of 128 + 8)
size_t tile_bytes(int wk) {
    return (size_t) kBN * (size_t) (wk + 8) * 2 + (size_t) kBM * (kXK + 8) * 2;
}

}  // namespace

// HYPER_NVFP4_HALVES=0: the LUT tiles
bool nvfp4_halves_on(int cc) {
    static const bool asked = [] {
        // Default off: on this rig the LUT tile beat this one (563 vs 453 tok/s at 2k), so the halves path is
        // opt-in for an A/B. HYPER_NVFP4_HALVES=1 turns it on.
        const char* v = std::getenv("HYPER_NVFP4_HALVES");
        return v != nullptr && std::string(v) == "1";
    }();
    // `cc` is the ggml form (major * 100 + minor * 10, so 860); the tier registry is keyed on the lane
    // (86).  Lanes without the row keep the LUT tiles, which is the correct fallback, not a wrong answer.
    return asked && hyper::core::feature_on(hyper::core::Feature::nvfp4_halves,
                                            hyper::core::lane_rules(cc / 10), hyper::core::TierFlags{});
}

// This unit can multiply a [w_rows, w_cols] NVFP4 matrix on this card: rows of whole 128s, and whole 128- or
// 256-value runs along K (a down with K = 1,152 is 128s).
bool nvfp4_halves_takes(int cc, int64_t w_rows, int64_t w_cols) {
    if (!nvfp4_halves_on(cc)) return false;
    if (w_rows <= 0 || w_cols <= 0 || w_rows % kBN != 0 || w_cols % kXK != 0) return false;
    if (w_cols > 0x7fffffff) return false;
    return tile_bytes(w_cols % 256 == 0 ? 256 : 128) <= card_shared();
}

namespace {

template <int WK, bool NV4>
__global__ void __launch_bounds__(kThreads) nv4_f16_kernel(const uint8_t* __restrict__ W, size_t expert_bytes,
                                                           size_t row_bytes, int K, const q8_mmq_block* __restrict__ X,
                                                           int64_t x_chunk_stride, const int32_t* __restrict__ bounds,
                                                           const int32_t* __restrict__ ids, int ch_per_e,
                                                           int no_bounds, int total_rows, float* __restrict__ Y,
                                                           int ldy) {
#if !defined(GGML_USE_HIP)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int LDW = WK + 8, LDX = kXK + 8;
    extern __shared__ __align__(16) unsigned char smem[];
    __half* sw = reinterpret_cast<__half*>(smem);   // [kBN][LDW]
    __half* sx = sw + kBN * LDW;                    // [kBM][LDX]

    const int e = blockIdx.y / ch_per_e, ch = blockIdx.y % ch_per_e;
    const int c0 = no_bounds ? ch * kMT * kBM : bounds[e] + ch * kMT * kBM;
    const int r1 = no_bounds ? total_rows : bounds[e + 1];
    if (c0 >= r1) return;
    const int crow = min(kMT * kBM, r1 - c0);
    const int nmt = (crow + kBM - 1) / kBM;
    const int n0 = blockIdx.x * kBN;
    const uint8_t* we = W + (size_t) e * expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[kMT][2][2];
#pragma unroll
    for (int t = 0; t < kMT; ++t)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) wmma::fill_fragment(acc[t][a][b], 0.0f);

    const int nx = WK / kXK;
    // One 128-value activation tile into sx: token rows c0 + tt * BM + r, chunk kb * nx + xh.  A row past the
    // matrix's reads as zeros; the Q8_1 blocks behind the rows are the engine's zero bytes (kTail).
    auto decode_x = [&](int kb, int tt, int xh) {
        const int chunk = kb * nx + xh;
        const int rows = min(kBM, crow - tt * kBM);
        const q8_mmq_block* base = X + (int64_t) chunk * x_chunk_stride;
        for (int i = tid; i < kBM * (kXK / 8); i += kThreads) {
            const int r = i / (kXK / 8), c = (i % (kXK / 8)) * 8;
            __half* o = sx + r * LDX + c;
            if (r >= rows) {
                *reinterpret_cast<float4*>(o) = make_float4(0.f, 0.f, 0.f, 0.f);
                continue;
            }
            const q8_mmq_block* b = base + (c0 + tt * kBM + r);
            const float d = b->d4[c >> 5];
            const int8_t* q = b->qs + c;
            __half2 h0 = __floats2half2_rn((float) q[0] * d, (float) q[1] * d);
            __half2 h1 = __floats2half2_rn((float) q[2] * d, (float) q[3] * d);
            __half2 h2 = __floats2half2_rn((float) q[4] * d, (float) q[5] * d);
            __half2 h3 = __floats2half2_rn((float) q[6] * d, (float) q[7] * d);
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&h0);
            v.y = *reinterpret_cast<const uint32_t*>(&h1);
            v.z = *reinterpret_cast<const uint32_t*>(&h2);
            v.w = *reinterpret_cast<const uint32_t*>(&h3);
            *reinterpret_cast<uint4*>(o) = v;
        }
    };

    for (int k0 = 0, kb = 0; k0 < K; k0 += WK, ++kb) {
        if constexpr (NV4) {
            // rows of 128-value runs: one thread per (row, 64-value block) of the window
            const int r = tid >> 1, blk = tid & 1;
            const nv4_block* b =
                reinterpret_cast<const nv4_block*>(we + (size_t) (n0 + r) * row_bytes) + k0 / kNv4Values + blk;
            __half* o = sw + r * LDW + blk * kNv4Values;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float d = ue4m3_half(b->d[s]);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint8_t byte = b->qs[s * 8 + k];
                    o[s * 16 + k] = __float2half((float) kFp4[byte & 0x0F] * d);
                    o[s * 16 + k + 8] = __float2half((float) kFp4[byte >> 4] * d);
                }
            }
        } else {
            for (int r = warp; r < kBN; r += kThreads / 32)
                dq_nv4_256(we + (size_t) (n0 + r) * row_bytes, k0 / 256, sw + r * LDW, lane);
        }
        __syncthreads();
        for (int t = 0; t < nmt; ++t) {
#pragma unroll 1
            for (int xh = 0; xh < nx; ++xh) {
                decode_x(kb, t, xh);
                __syncthreads();
#pragma unroll
                for (int kk = 0; kk < kXK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        wmma::load_matrix_sync(a[f], sx + (wm * 32 + f * 16) * LDX + kk, LDX);
                        wmma::load_matrix_sync(b[f], sw + (wn * 32 + f * 16) * LDW + xh * kXK + kk, LDW);
                    }
#pragma unroll
                    for (int fa = 0; fa < 2; ++fa)
#pragma unroll
                        for (int fb = 0; fb < 2; ++fb) wmma::mma_sync(acc[t][fa][fb], a[fa], b[fb], acc[t][fa][fb]);
                }
                __syncthreads();   // sx is consumed before it is written again
            }
        }
    }

    // the products to dst's rows: each warp's 16 x 16 fragments through its own scratch (sw and sx are free now)
    float* scr = reinterpret_cast<float*>(smem) + warp * 256;
#pragma unroll
    for (int t = 0; t < kMT; ++t) {
        if (t >= nmt) break;
#pragma unroll
        for (int fa = 0; fa < 2; ++fa) {
            const int tr0 = t * kBM + wm * 32 + fa * 16;
#pragma unroll
            for (int fb = 0; fb < 2; ++fb) {
                wmma::store_matrix_sync(scr, acc[t][fa][fb], 16, wmma::mem_row_major);
                __syncwarp();
                const int nb = n0 + wn * 32 + fb * 16;
                if (ldy % 4 == 0) {
                    for (int i = lane; i < 64; i += 32) {
                        const int r = i / 4, v = i % 4;
                        const int gr = tr0 + r;
                        if (gr >= crow) continue;
                        const int dr = ids ? ids[c0 + gr] : c0 + gr;
                        *reinterpret_cast<float4*>(Y + (size_t) dr * ldy + nb + v * 4) =
                            *reinterpret_cast<const float4*>(scr + r * 16 + v * 4);
                    }
                } else {
                    for (int i = lane; i < 256; i += 32) {
                        const int r = i / 16, c = i % 16;
                        const int gr = tr0 + r;
                        if (gr >= crow) continue;
                        const int dr = ids ? ids[c0 + gr] : c0 + gr;
                        Y[(size_t) dr * ldy + nb + c] = scr[i];
                    }
                }
                __syncwarp();
            }
        }
    }
#endif
#endif
}

}  // namespace

void nvfp4_halves_mul(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                      const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
                      int64_t ld_dst, void* stream) {
#ifndef GGML_USE_HIP
    const int cc = [] {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        // ggml's 10x form (860) from the resolver's lane (86), so nvfp4_halves_takes keeps one argument shape.
        const int v = hyper::core::device_cc(dev);
        return v < 0 ? 0 : v * 10;
    }();
    if (!nvfp4_halves_takes(cc, w_rows, w_cols))
        throw std::runtime_error("hyper prompts: no halves tile for NVFP4 [" + std::to_string(w_rows) + ", " +
                                 std::to_string(w_cols) + "]");
    const int mt = (int) ((max_rows + kMT * kBM - 1) / (kMT * kBM));
    if (n <= 0 || mt <= 0 || (int64_t) n * mt > 65535 || ld_dst > 0x7fffffff || total_rows > 0x7fffffff)
        throw std::runtime_error("hyper prompts: the NVFP4 halves launch does not fit the grid");

    const int wk = w_cols % 256 == 0 ? 256 : 128;
    const size_t rb = (size_t) (w_cols / kNv4Values) * kNv4Bytes;
    const dim3 grid((unsigned) (w_rows / kBN), (unsigned) (n * mt));
    const cudaStream_t s = (cudaStream_t) stream;
    const size_t smem = tile_bytes(wk);

    static bool attr[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    if (!attr[dev]) {
        cudaFuncSetAttribute(nv4_f16_kernel<256, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) tile_bytes(256));
        cudaFuncSetAttribute(nv4_f16_kernel<128, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) tile_bytes(128));
        attr[dev] = true;
    }
    if (wk == 256)
        nv4_f16_kernel<256, false><<<grid, kThreads, smem, s>>>(
            (const uint8_t*) w, stride, rb, (int) w_cols, (const q8_mmq_block*) xq, total_rows, bounds, ids, mt,
            bounds == nullptr, (int) total_rows, dst, (int) ld_dst);
    else
        nv4_f16_kernel<128, true><<<grid, kThreads, smem, s>>>(
            (const uint8_t*) w, stride, rb, (int) w_cols, (const q8_mmq_block*) xq, total_rows, bounds, ids, mt,
            bounds == nullptr, (int) total_rows, dst, (int) ld_dst);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("hyper prompts: the NVFP4 halves tile: ") + cudaGetErrorString(e));
#else
    (void) w; (void) w_rows; (void) w_cols; (void) stride; (void) n; (void) xq; (void) bounds; (void) ids;
    (void) total_rows; (void) max_rows; (void) dst; (void) ld_dst; (void) stream;
    throw std::runtime_error("hyper prompts: the NVFP4 halves tile is a CUDA kernel");
#endif
}

}  // namespace hyper
