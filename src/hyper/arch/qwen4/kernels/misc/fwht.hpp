// include/hyper/hyper/fwht.hpp - the orthonormal Walsh-Hadamard transform of one KV head.
//
// The K/V cache's rotation (--kv-rotate): every head's head_dim values are transformed by the
// orthonormal Hadamard matrix before they are stored, the query is transformed the same way, and the
// attention output is transformed back.  The dot product is unchanged (<Hq,Hk> = <q,k>), and the
// transform spreads a head's outlier channels over every dimension, so the per-32 quantizer's scale
// fits the data better.  Normalized, the transform is its own inverse: the same call rotates and
// un-rotates.
//
// This is a hyper-local primitive, not a change to the shared kernels: nothing outside the three
// architect units calls it, and the attention kernels stay unaware of the domain they read.
#pragma once

namespace hyper {

/// In place, per row of `width` floats: x[0..width) is one vector and `rows` vectors follow one
/// another.  `width` is a head's width, 64, 128 or 256.  Enqueues on `stream` and returns.
void fwht_rows(float* x, int rows, int width, void* stream);

#if defined(__CUDACC__)
/// The same butterfly entirely inside one warp's registers.  Lane l holds indices l, l + 32, ..., so a stage below
/// 32 is one __shfl_xor and a stage of 32 or more is a register exchange inside the lane: no shared memory, no
/// __syncthreads(), and the arithmetic is the shared-memory version's to the bit (same pairs, same order, same
/// single scale of 1/sqrt(width) at the end).  `width` is R * 32, R being 2, 4 or 8.
///
/// Every lane of the warp must call it: the shuffles use the full mask.  A block that calls it from one warp only
/// passes the shared array in and out, as fwht_head_shared_warp() does.
template <int R>
__device__ __forceinline__ void fwht_head_warp(float* v, int width) {
    static_assert(R == 2 || R == 4 || R == 8, "a head is 64, 128 or 256 values");
    const int lane = (int) (threadIdx.x & 31);
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int k = 0; k < R; ++k) {
            const float o = __shfl_xor_sync(0xffffffffu, v[k], h);
            v[k] = (lane & h) ? (o - v[k]) : (v[k] + o);
        }
    }
#pragma unroll
    for (int sh = 1; sh < R; sh <<= 1) {
        float t[R];
#pragma unroll
        for (int k = 0; k < R; ++k) t[k] = v[k];
#pragma unroll
        for (int k = 0; k < R; ++k) v[k] = (k & sh) ? (t[k ^ sh] - t[k]) : (t[k] + t[k ^ sh]);
    }
    const float s = rsqrtf((float) width);
#pragma unroll
    for (int k = 0; k < R; ++k) v[k] *= s;
}

/// The transform inside a kernel that owns a head, `width` being 64, 128 or 256.  Any block size works and the
/// block must call it from one place.
__device__ __forceinline__ void fwht_head_shared(float* s, float* scratch, int width) {
    for (int h = 1; h < width; h <<= 1) {
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            const float a = s[i], b = s[i ^ h];
            scratch[i] = (i & h) ? (b - a) : (a + b);
        }
        __syncthreads();   // every partner value is read before any is written
        for (int i = threadIdx.x; i < width; i += blockDim.x) s[i] = scratch[i];
        __syncthreads();
    }
    for (int i = threadIdx.x; i < width; i += blockDim.x) s[i] *= rsqrtf((float) width);
}
#endif

}  // namespace hyper
