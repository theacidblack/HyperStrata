// src/hyper/qwen4_qsa.cu - the Qwen4 QSA indexer's pool, score and selection steps on the card.
//
// Every kernel calls the same inline arithmetic as the host test (qwen4_qsa.hpp), so a numeric match on the
// host is a numeric match here.  The host qsa_select stays the oracle; qsa_select_device reproduces it.
#include "qwen4_qsa.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace strata::poly::qwen4 {
namespace {

// A block-wide sum over 128 threads (kQsaDim) through shared memory.
__device__ __forceinline__ float qsa_block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (threadIdx.x < step) sh[threadIdx.x] += sh[threadIdx.x + step];
        __syncthreads();
    }
    return sh[0];
}

// One CUDA block a pooled key.  Mean over the ratio raw rows, then the norm and the RoPE at 4*block.
__global__ void qsa_pool_kernel(const float* __restrict__ raw, int ratio, int rotary,
                                const float* __restrict__ gamma, float theta_scale, int64_t first_block,
                                int64_t n_blocks, float* __restrict__ pooled, float eps) {
    const int64_t b = first_block + blockIdx.x;
    if (b >= n_blocks) return;
    const int d = threadIdx.x;
    const float* row0 = raw + (size_t) b * (size_t) ratio * (size_t) kQsaDim;
    float mean = 0.f;
    for (int k = 0; k < ratio; ++k) mean += row0[(size_t) k * (size_t) kQsaDim + d];
    mean /= (float) ratio;

    __shared__ float sh[kQsaDim];
    const float ss = qsa_block_sum(mean * mean, sh);
    const float inv = qsa_rms_inv(ss, kQsaDim, eps);
    // Reuse sh for the normalized value so the rope can read the pair partner.
    __syncthreads();
    sh[d] = mean * inv * gamma[d];
    __syncthreads();

    // One thread runs the same qsa_rope_partial the host test checks, so the two agree bit for bit.
    if (d == 0) qsa_rope_partial(sh, rotary, b * (int64_t) ratio, theta_scale);
    __syncthreads();
    pooled[(size_t) b * (size_t) kQsaDim + d] = sh[d];
}

// One CUDA block a (query row, block) pair.  The four head dots are reduced one head at a time, ReLU is
// applied per head, then the sum is scaled.  Thread 0 writes the score.
__global__ void qsa_score_kernel(const float* __restrict__ q, const float* __restrict__ pooled,
                                 float* __restrict__ score, int score_stride, int rows, long long pos0,
                                 int n_blocks, float scale) {
    const int b = blockIdx.x;
    const int row = blockIdx.y;
    if (b >= n_blocks || row >= rows) return;
    float* out = score + (size_t) row * (size_t) score_stride;
    const long long pos = pos0 + row;
    const int n_complete = int((pos + 1) / kQsaRatio);
    if (b >= n_complete) {
        if (threadIdx.x == 0) out[b] = -INFINITY;
        return;
    }
    const int d = threadIdx.x;
    const float* k = pooled + (size_t) b * (size_t) kQsaDim;
    __shared__ float sh[kQsaDim];
    float acc = 0.f;
    for (int h = 0; h < kQsaHeads; ++h) {
        const float* qh = q + ((size_t) row * (size_t) kQsaHeads + (size_t) h) * (size_t) kQsaDim;
        const float dot = qsa_block_sum(qh[d] * k[d], sh);
        __syncthreads();
        if (threadIdx.x == 0 && dot > 0.f) acc += dot;
        __syncthreads();
    }
    if (threadIdx.x == 0) out[b] = acc * scale;
}

}  // namespace

void qsa_pool_gpu(const float* raw, int ratio, int rotary, const float* gamma, float theta_scale,
                  int64_t first_block, int n_blocks, float* pooled, float eps, void* stream) {
    if (n_blocks <= 0) return;
    qsa_pool_kernel<<<n_blocks, kQsaDim, 0, (cudaStream_t) stream>>>(raw, ratio, rotary, gamma, theta_scale,
                                                                    first_block, first_block + n_blocks,
                                                                    pooled, eps);
}

void qsa_score_gpu(const float* q_heads, const float* pooled, float* score, int score_stride, int rows,
                   int64_t pos0, int n_blocks, float scale, void* stream) {
    if (rows <= 0 || n_blocks <= 0) return;
    qsa_score_kernel<<<dim3(n_blocks, rows), kQsaDim, 0, (cudaStream_t) stream>>>(
        q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale);
}

// ------------------------------------------------------------------------------------------------- f16 cache
// The engine's indexer cache is f16 (kQsaCacheElemBytes = 2, 40 MiB a layer at 131072).  These kernels keep the
// same arithmetic and only change the storage, so the score and the selection match the host test's values.

namespace {

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }
__device__ __forceinline__ uint16_t f2h(float f) { return *reinterpret_cast<const uint16_t*>(&__float2half(f)); }

__global__ void qsa_store_raw_kernel(const float* __restrict__ raw, uint16_t* __restrict__ cache, int64_t pos0,
                                     int rows, int dim) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (size_t) rows * (size_t) dim) return;
    cache[(size_t) pos0 * (size_t) dim + at] = f2h(raw[at]);
}

/// One block a (row, head): norm then rope, exactly as qsa_query_head() on the host.
__global__ void qsa_query_kernel(const float* __restrict__ raw, const float* __restrict__ gamma, int64_t pos0,
                                 int rows, float theta_scale, float eps, float* __restrict__ out) {
    const int r = blockIdx.x, h = blockIdx.y;
    const int d = threadIdx.x;
    const float* in = raw + ((size_t) r * (size_t) kQsaHeads + (size_t) h) * (size_t) kQsaDim;
    float ss = in[d] * in[d];
    __shared__ float sh[kQsaDim];
    sh[d] = ss;
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (d < step) sh[d] += sh[d + step];
        __syncthreads();
    }
    const float inv = qsa_rms_inv(sh[0], kQsaDim, eps);
    __syncthreads();
    sh[d] = in[d] * inv * gamma[d];
    __syncthreads();
    if (d == 0) qsa_rope_partial(sh, kQsaRotary, pos0 + r, theta_scale);
    __syncthreads();
    out[((size_t) r * (size_t) kQsaHeads + (size_t) h) * (size_t) kQsaDim + d] = sh[d];
}

/// One block a complete block: the mean of the ratio raw f16 rows, then norm and rope at 4*block.
__global__ void qsa_pool_f16_kernel(const uint16_t* __restrict__ cache, size_t pooled_off, int ratio, int rotary,
                                    const float* __restrict__ gamma, float theta_scale, int64_t first_block,
                                    int64_t n_blocks, float eps) {
    const int64_t b = first_block + blockIdx.x;
    if (b >= n_blocks) return;
    const int d = threadIdx.x;
    float mean = 0.f;
    for (int k = 0; k < ratio; ++k)
        mean += h2f(cache[((size_t) b * (size_t) ratio + (size_t) k) * (size_t) kQsaDim + (size_t) d]);
    mean /= (float) ratio;
    __shared__ float sh[kQsaDim];
    sh[d] = mean * mean;
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (d < step) sh[d] += sh[d + step];
        __syncthreads();
    }
    const float inv = qsa_rms_inv(sh[0], kQsaDim, eps);
    __syncthreads();
    sh[d] = mean * inv * gamma[d];
    __syncthreads();
    if (d == 0) qsa_rope_partial(sh, rotary, b * (int64_t) ratio, theta_scale);
    __syncthreads();
    uint16_t* pooled = const_cast<uint16_t*>(cache) + pooled_off / sizeof(uint16_t);
    pooled[(size_t) b * (size_t) kQsaDim + (size_t) d] = f2h(sh[d]);
}

__global__ void qsa_score_f16_kernel(const float* __restrict__ q, const uint16_t* __restrict__ pooled,
                                     float* __restrict__ score, int score_stride, int rows, long long pos0,
                                     int n_blocks, float scale) {
    const int b = blockIdx.x;
    const int row = blockIdx.y;
    if (b >= n_blocks || row >= rows) return;
    float* out = score + (size_t) row * (size_t) score_stride;
    const long long pos = pos0 + row;
    const int n_complete = int((pos + 1) / kQsaRatio);
    if (b >= n_complete) {
        if (threadIdx.x == 0) out[b] = -INFINITY;
        return;
    }
    const int d = threadIdx.x;
    const uint16_t* k = pooled + (size_t) b * (size_t) kQsaDim;
    const float kd = h2f(k[d]);
    __shared__ float sh[kQsaDim];
    float acc = 0.f;
    for (int h = 0; h < kQsaHeads; ++h) {
        const float* qh = q + ((size_t) row * (size_t) kQsaHeads + (size_t) h) * (size_t) kQsaDim;
        sh[d] = qh[d] * kd;
        __syncthreads();
        for (int step = 64; step > 0; step >>= 1) {
            if (d < step) sh[d] += sh[d + step];
            __syncthreads();
        }
        if (d == 0 && sh[0] > 0.f) acc += sh[0];
        __syncthreads();
    }
    if (d == 0) out[b] = acc * scale;
}

}  // namespace

void qsa_store_raw_f16(const float* raw, uint16_t* cache, int64_t pos0, int rows, int dim, void* stream) {
    if (rows <= 0) return;
    const int threads = 256;
    const int blocks = (int) (((size_t) rows * (size_t) dim + threads - 1) / threads);
    qsa_store_raw_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(raw, cache, pos0, rows, dim);
}

void qsa_query_f16(const float* raw, const float* gamma, int64_t pos0, int rows, float theta_scale, float eps,
                   float* out, void* stream) {
    if (rows <= 0) return;
    qsa_query_kernel<<<dim3(rows, kQsaHeads), kQsaDim, 0, (cudaStream_t) stream>>>(raw, gamma, pos0, rows,
                                                                                  theta_scale, eps, out);
}

void qsa_pool_f16(const uint16_t* cache, size_t pooled_off, int ratio, int rotary, const float* gamma,
                  float theta_scale, int64_t first_block, int n_blocks, float eps, void* stream) {
    if (n_blocks <= 0) return;
    qsa_pool_f16_kernel<<<n_blocks, kQsaDim, 0, (cudaStream_t) stream>>>(cache, pooled_off, ratio, rotary, gamma,
                                                                        theta_scale, first_block,
                                                                        first_block + n_blocks, eps);
}

void qsa_score_f16(const float* q_heads, const uint16_t* pooled, float* score, int score_stride, int rows,
                   int64_t pos0, int n_blocks, float scale, void* stream) {
    if (rows <= 0 || n_blocks <= 0) return;
    qsa_score_f16_kernel<<<dim3(n_blocks, rows), kQsaDim, 0, (cudaStream_t) stream>>>(
        q_heads, pooled, score, score_stride, rows, (long long) pos0, n_blocks, scale);
}

// ------------------------------------------------------------------------------------------------- selection
// The host top-k, reproduced exactly by a multi-block MSD radix select.  Each block gets a packed order key:
// the order-preserving map of its score, complemented so a larger score sorts first, in the high word; the
// block id in the low word.  Keys are unique (the id breaks every tie), so an 8-pass MSD radix select finds
// the k-th smallest key and every key <= it is the chosen set.  The bitmap is then compacted in block order,
// which is the host's ascending order with the lower id winning a tie.
//
// The cooperative kernel splits one pass over the keys across every CTA: each CTA builds a private 256-bin
// histogram in shared memory and flushes it to its own slice of the scratch, CTA 0 reduces the slices, and a
// grid-wide barrier carries the chosen digit to the next pass.  A field below kQsaSelCoopMin, or a card
// without cooperative launch, uses the single-CTA kernel below.  Both produce the same keys and threshold.
constexpr int kQsaSelThreads = 256;
constexpr int kQsaSelCtas = 32;    ///< the largest grid; a wider grid only adds barrier and reduce cost
constexpr int kQsaSelBins = 256;
// A cooperative launch costs about 25 us on Windows, so a field that small is faster on one CTA.
constexpr int kQsaSelCoopMin = 8192;

__device__ __forceinline__ uint64_t qsa_order_key(float s, uint32_t block) {
    uint32_t u = __float_as_uint(s);
    // Monotone float -> uint: negatives flip all bits, others set the sign bit.  Larger u means larger s.
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    const uint32_t desc = ~u;  // descending score: the best key is the smallest
    return ((uint64_t) desc << 32) | (uint64_t) block;
}

// The cross-CTA scratch: one 256-bin histogram a CTA, the per-CTA compaction counts and offsets, the
// radix state (the exact prefix and the remaining rank), and the grid barrier's counter and generation.
// One block sizes it, one kernel reuses it.
struct QsaSelScratch {
    uint32_t hist[kQsaSelCtas * kQsaSelBins];
    int cnt[kQsaSelCtas];
    int off[kQsaSelCtas];
    uint64_t prefix;
    int rank;
    int last_cnt;
    int barrier_count;
    int barrier_gen;
};

// A generation barrier over a cooperatively launched grid: every block is co-resident, so the spin cannot
// deadlock.  A block records the generation, arrives, and either releases the grid (the last arriver) or
// waits for the generation to move on.  The generation is monotone, so successive launches need no reset.
__device__ __forceinline__ void qsa_grid_sync(QsaSelScratch* sc, int nctas) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile int* gen = &sc->barrier_gen;
        const int seen = *gen;
        __threadfence();
        const int arrived = atomicAdd(&sc->barrier_count, 1);
        if (arrived == nctas - 1) {
            sc->barrier_count = 0;
            __threadfence();
            atomicAdd(&sc->barrier_gen, 1);
        } else {
            while (*gen == seen) __nanosleep(20);
        }
        __threadfence();
    }
    __syncthreads();
}

// The leading history: 8 passes of one byte each from the most significant byte of the 64-bit key.
__device__ __forceinline__ int qsa_sel_shift(int pass) { return 56 - 8 * pass; }

// The single-CTA path: the old kernel, used for a small field and as the fallback when cooperative launch
// is unavailable.
__global__ void qsa_select_1cta_kernel(const float* __restrict__ score, int n_complete, int n_top, int ratio,
                                       long long pos, uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                                       QsaSelection* __restrict__ out) {
    const int t = threadIdx.x;
    const int n = n_complete;
    __shared__ uint32_t hist[256];
    __shared__ int digit, before, dcount;
    __shared__ int cnts[kQsaSelThreads];
    __shared__ int offs[kQsaSelThreads];

    for (int b = t; b < n; b += blockDim.x) keys[b] = qsa_order_key(score[b], (uint32_t) b);
    __syncthreads();
    if (t == 0) {
        out->n_block = 0;
        out->tail_first = 0;
        out->tail_last = -1;
    }

    const int k = n_top < n ? n_top : n;
    if (k > 0) {
        uint64_t prefix = 0;
        int rank = k;
        int early_shift = 0;
        bool early = false;
        for (int pass = 0; pass < 8; ++pass) {
            const int shift = qsa_sel_shift(pass);
            const uint64_t pmask = (pass == 0) ? 0ULL : (~0ULL << (shift + 8));
            const uint64_t pval = prefix & pmask;
            for (int i = t; i < 256; i += blockDim.x) hist[i] = 0u;
            __syncthreads();
            for (int b = t; b < n; b += blockDim.x) {
                const uint64_t key = keys[b];
                if ((key & pmask) == pval) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (t == 0) {
                int acc = 0, d = 0, dc = 0;
                for (d = 0; d < 256; ++d) {
                    const int c = (int) hist[d];
                    if (acc + c >= rank) {
                        dc = c;
                        break;
                    }
                    acc += c;
                }
                digit = d;
                before = acc;
                dcount = dc;
            }
            __syncthreads();
            prefix |= ((uint64_t) (uint32_t) digit) << shift;
            rank -= before;
            __syncthreads();
            // One candidate left: the undecided low bits are all this key's, so set them and stop.
            if (pass < 7 && dcount == 1) {
                early = true;
                early_shift = shift;
                break;
            }
        }
        if (early) prefix |= (1ULL << early_shift) - 1ULL;

        const int words = (n + 31) / 32;
        for (int i = t; i < words; i += blockDim.x) bmp[i] = 0u;
        __syncthreads();
        for (int b = t; b < n; b += blockDim.x) {
            if (keys[b] <= prefix) atomicOr(&bmp[b >> 5], 1u << (b & 31));
        }
        __syncthreads();

        const int seg = (n + blockDim.x - 1) / blockDim.x;
        const int lo = t * seg;
        int hi = lo + seg;
        if (hi > n) hi = n;
        int cnt = 0;
        for (int b = lo; b < hi; ++b)
            if (bmp[b >> 5] & (1u << (b & 31))) ++cnt;
        cnts[t] = cnt;
        __syncthreads();
        if (t == 0) {
            int a = 0;
            for (int i = 0; i < blockDim.x; ++i) {
                offs[i] = a;
                a += cnts[i];
            }
        }
        __syncthreads();
        int o = offs[t];
        for (int b = lo; b < hi; ++b)
            if (bmp[b >> 5] & (1u << (b & 31))) out->block[o++] = (int32_t) b;
        if (t == 0) out->n_block = k;
    }

    if (t == 0) {
        const long long first = (long long) ((pos + 1) / ratio) * (long long) ratio;
        if (first <= pos) {
            out->tail_first = first;
            out->tail_last = pos;
        }
    }
}

// The cooperative path: the same radix passes and the same compaction, but every pass is split across the
// grid.  The grid size never changes the result; it only decides how the keys are divided.
__global__ void qsa_select_coop_kernel(const float* __restrict__ score, int n_complete, int n_top, int ratio,
                                       long long pos, uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                                       QsaSelScratch* __restrict__ sc, QsaSelection* __restrict__ out) {
    const int t = threadIdx.x;
    const int tid = blockIdx.x * blockDim.x + t;
    const int stride = gridDim.x * blockDim.x;
    const int nctas = (int) gridDim.x;
    const int n = n_complete;
    const int k = n_top < n ? n_top : n;
    __shared__ uint32_t hist[256];
    __shared__ int cnts[kQsaSelThreads];
    __shared__ int offs[kQsaSelThreads];

    if (blockIdx.x == 0 && t == 0) {
        out->n_block = 0;
        out->tail_first = 0;
        out->tail_last = -1;
        sc->prefix = 0;
        sc->rank = k;
        sc->last_cnt = 0;
    }
    const int words = (n + 31) / 32;
    if (n > 0 && k > 0) {
        for (int b = tid; b < n; b += stride) keys[b] = qsa_order_key(score[b], (uint32_t) b);
        for (int i = tid; i < words; i += stride) bmp[i] = 0u;
    }
    qsa_grid_sync(sc, nctas);

    if (n > 0 && k > 0) {
        bool early = false;
        int early_shift = 0;
        for (int pass = 0; pass < 8; ++pass) {
            const int shift = qsa_sel_shift(pass);
            const uint64_t prefix = sc->prefix;
            const uint64_t pmask = (pass == 0) ? 0ULL : (~0ULL << (shift + 8));
            const uint64_t pval = prefix & pmask;

            for (int i = t; i < 256; i += blockDim.x) hist[i] = 0u;
            __syncthreads();
            for (int b = tid; b < n; b += stride) {
                const uint64_t key = keys[b];
                if ((key & pmask) == pval) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (t < 256) sc->hist[blockIdx.x * 256 + t] = hist[t];
            qsa_grid_sync(sc, nctas);

            if (blockIdx.x == 0) {
                if (t < 256) {
                    uint32_t sum = 0;
                    for (int c = 0; c < (int) gridDim.x; ++c) sum += sc->hist[c * 256 + t];
                    hist[t] = sum;
                }
                __syncthreads();
                if (t == 0) {
                    int acc = 0, d = 0, dc = 0;
                    for (d = 0; d < 256; ++d) {
                        const int c = (int) hist[d];
                        if (acc + c >= sc->rank) {
                            dc = c;
                            break;
                        }
                        acc += c;
                    }
                    sc->prefix = prefix | ((uint64_t) (uint32_t) d << shift);
                    sc->rank -= acc;
                    sc->last_cnt = dc;
                }
            }
            qsa_grid_sync(sc, nctas);
            // One candidate left in the bucket: every undecided bit is this key's, so the threshold is the
            // prefix with those low bits set.  It picks the same set as the exact key and needs no more passes.
            if (pass < 7 && sc->last_cnt == 1) {
                early = true;
                early_shift = shift;
                break;
            }
        }

        uint64_t threshold = sc->prefix;
        if (early) threshold |= (1ULL << early_shift) - 1ULL;
        for (int b = tid; b < n; b += stride) {
            if (keys[b] <= threshold) atomicOr(&bmp[b >> 5], 1u << (b & 31));
        }
        qsa_grid_sync(sc, nctas);

        // Compact in block order: each CTA owns one contiguous segment of block ids, its threads split that
        // segment, and the CTA offsets are scanned in CTA order, so the output stays strictly ascending.
        const int cseg = (n + (int) gridDim.x - 1) / (int) gridDim.x;
        const int clo = blockIdx.x * cseg;
        int chi = clo + cseg;
        if (chi > n) chi = n;
        const int len = chi > clo ? chi - clo : 0;
        const int seg = (len + (int) blockDim.x - 1) / (int) blockDim.x;
        const int lo = clo + t * seg;
        int hi = lo + seg;
        if (hi > chi) hi = chi;
        if (lo > chi) hi = lo;
        int cnt = 0;
        for (int b = lo; b < hi; ++b)
            if (bmp[b >> 5] & (1u << (b & 31))) ++cnt;
        cnts[t] = cnt;
        __syncthreads();
        if (t == 0) {
            int a = 0;
            for (int i = 0; i < (int) blockDim.x; ++i) {
                offs[i] = a;
                a += cnts[i];
            }
            sc->cnt[blockIdx.x] = a;
        }
        qsa_grid_sync(sc, nctas);
        if (blockIdx.x == 0 && t == 0) {
            int a = 0;
            for (int c = 0; c < (int) gridDim.x; ++c) {
                sc->off[c] = a;
                a += sc->cnt[c];
            }
        }
        qsa_grid_sync(sc, nctas);
        int o = sc->off[blockIdx.x] + offs[t];
        for (int b = lo; b < hi; ++b)
            if (bmp[b >> 5] & (1u << (b & 31))) out->block[o++] = (int32_t) b;
        if (blockIdx.x == 0 && t == 0) out->n_block = k;
    }

    if (blockIdx.x == 0 && t == 0) {
        const long long first = (long long) ((pos + 1) / ratio) * (long long) ratio;
        if (first <= pos) {
            out->tail_first = first;
            out->tail_last = pos;
        }
    }
}

namespace {

// Cooperative launch support and the occupancy cap.  The engine calls selection from one thread, so a plain
// cache is enough; it is refreshed when the current device changes.
int g_sel_dev = -1;
bool g_sel_coop = false;
int g_sel_cap = 0;

void qsa_sel_probe(int dev) {
    if (dev == g_sel_dev) return;
    int coop = 0, sms = 0, per = 0;
    g_sel_coop = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess && coop != 0 &&
                 cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0 &&
                 cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, qsa_select_coop_kernel, kQsaSelThreads, 0) ==
                     cudaSuccess &&
                 per > 0;
    g_sel_cap = g_sel_coop ? per * sms : 0;
    if (g_sel_cap > kQsaSelCtas) g_sel_cap = kQsaSelCtas;
    g_sel_dev = dev;
}

}  // namespace

size_t qsa_select_workspace_bytes(int max_blocks) {
    if (max_blocks < 0) return 0;
    const size_t keys = (size_t) max_blocks * sizeof(uint64_t);
    const size_t bmp = ((((size_t) max_blocks + 31) / 32) * sizeof(uint32_t));
    const size_t head = (keys + bmp + 7) & ~(size_t) 7;
    const size_t scratch = (head + sizeof(QsaSelScratch) + 7) & ~(size_t) 7;
    return scratch + sizeof(QsaSelection);
}

bool qsa_select_workspace_init(QsaSelectWorkspace* ws, int max_blocks, void* stream) {
    (void) stream;
    if (!ws || max_blocks < 0) return false;
    const size_t bytes = qsa_select_workspace_bytes(max_blocks);
    void* base = nullptr;
    if (bytes && cudaMalloc(&base, bytes) != cudaSuccess) return false;
    if (base) cudaMemset(base, 0, bytes);  // the grid barrier's counter and generation start at zero
    ws->max_blocks = max_blocks;
    ws->bytes = bytes;
    ws->keys = base;
    ws->bmp = base ? reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(base) +
                                                 (size_t) max_blocks * sizeof(uint64_t))
                   : nullptr;
    const size_t bmp_bytes = ((((size_t) max_blocks + 31) / 32) * sizeof(uint32_t));
    const size_t scratch_off = ((size_t) max_blocks * sizeof(uint64_t) + bmp_bytes + 7) & ~(size_t) 7;
    ws->scratch = base ? reinterpret_cast<void*>(reinterpret_cast<char*>(base) + scratch_off) : nullptr;
    const size_t sel_off = (scratch_off + sizeof(QsaSelScratch) + 7) & ~(size_t) 7;
    ws->d_sel = base ? reinterpret_cast<QsaSelection*>(reinterpret_cast<char*>(base) + sel_off) : nullptr;
    return true;
}

void qsa_select_workspace_destroy(QsaSelectWorkspace* ws) {
    if (!ws) return;
    if (ws->keys) cudaFree(ws->keys);
    ws->max_blocks = 0;
    ws->bytes = 0;
    ws->keys = nullptr;
    ws->bmp = nullptr;
    ws->scratch = nullptr;
    ws->d_sel = nullptr;
}

void qsa_select_device(const float* d_score, int n_complete, int64_t pos, QsaSelection* d_out,
                       const QsaSelectWorkspace* ws, int ratio, int n_top, void* stream) {
    if (!ws || !ws->ready() || !d_out) return;
    cudaStream_t s = (cudaStream_t) stream;
    const long long pos_l = (long long) pos;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    qsa_sel_probe(dev);

    if (g_sel_coop && n_complete >= kQsaSelCoopMin) {
        int grid = (n_complete + kQsaSelThreads - 1) / kQsaSelThreads;
        if (grid < 1) grid = 1;
        if (grid > g_sel_cap) grid = g_sel_cap;
        const float* score = d_score;
        int n = n_complete;
        int k = n_top;
        uint64_t* keys = (uint64_t*) ws->keys;
        uint32_t* bmp = ws->bmp;
        QsaSelScratch* sc = (QsaSelScratch*) ws->scratch;
        void* args[] = {(void*) &score, (void*) &n,   (void*) &k,    (void*) &ratio,
                        (void*) &pos_l,   (void*) &keys, (void*) &bmp, (void*) &sc,
                        (void*) &d_out};
        cudaLaunchCooperativeKernel((void*) qsa_select_coop_kernel, dim3((unsigned) grid),
                                    dim3((unsigned) kQsaSelThreads), args, 0, s);
        return;
    }
    qsa_select_1cta_kernel<<<1, kQsaSelThreads, 0, s>>>(d_score, n_complete, n_top, ratio, pos_l,
                                                      (uint64_t*) ws->keys, ws->bmp, d_out);
}

bool qsa_select_gpu(const float* d_score, int n_complete, int64_t pos, QsaSelection* out,
                    const QsaSelectWorkspace* ws, int ratio, int n_top, void* stream) {
    if (!out || !ws || !ws->ready()) return false;
    if (ratio < 1 || n_top < 1 || n_top > kQsaTopBlocks || n_complete < 0) return false;
    if (n_complete > ws->max_blocks) return false;
    if ((int64_t) n_complete > qsa_complete_blocks(pos, ratio)) return false;
    if (n_complete > 0 && !d_score) return false;

    qsa_select_device(d_score, n_complete, pos, ws->d_sel, ws, ratio, n_top, stream);
    cudaError_t e = cudaMemcpyAsync(out, ws->d_sel, sizeof(QsaSelection), cudaMemcpyDeviceToHost,
                                    (cudaStream_t) stream);
    if (e != cudaSuccess) return false;
    return cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess;
}

}  // namespace strata::poly::qwen4
