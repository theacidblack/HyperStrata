// src/hyper/arch/qwen4/attention/qsa/select.cu - the Qwen4 QSA indexer's top-k block selection on the card.
//
// The host oracle's selection reproduced by an MSD radix select, one CTA or a cooperative grid, for
// one row or a whole window.  Split from attention/qwen4_qsa.cu (T29-T32); bodies moved unchanged.
#include "../qwen4_qsa.hpp"

#include <cuda_runtime.h>

namespace hyper::qwen4 {

// Defined in score.cu; rows_prepare warms it so the first recorded launch never touches a device attribute.
void qsa_score_probe(int dev);

namespace {

constexpr int kQsaSelThreads = 256;
constexpr int kQsaSelCtas = 32;    ///< the largest grid; a wider grid only adds barrier and reduce cost
constexpr int kQsaSelBins = 256;
constexpr int kQsaWindowRows = 8;  ///< the widest decode window the one-CTA selector takes
// The two-pass capture arm pads a CTA's candidate list with this.  It sorts past every real order key: the high
// word is the largest complemented score and the low word (0xFFFFFFFF) is above every block id, which is < 2^31.
constexpr uint64_t kQsaSelNone = ~0ULL;
static_assert(kQsaSelCtas == kQsaSelectSlicesCap, "the workspace's slice cap and the grid cap must agree");
static_assert(kQsaWindowRows == kQsaSelectRowsCap, "the workspace's row cap and the window width must agree");
// A cooperative launch costs about 25 us on Windows, so a field that small is faster on one CTA.
constexpr int kQsaSelCoopMin = 8192;

__device__ __forceinline__ uint64_t qsa_order_key(float s, uint32_t block) {
    // A NaN ranks LAST, as the host oracle's `a.score > b.score` and the other device path's order_key do:
    // every comparison against it is false, so it never wins a slot while a finite block remains.  Its key
    // is the largest possible one, past +inf's (0x007FFFFF), and the id still breaks ties.
    if (!(s == s)) return (0xFFFFFFFFull << 32) | (uint64_t) block;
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

// The shared state one CTA needs for one selection.  It is a parameter, not a local __shared__ array, so the
// one-row kernel and the row-batched kernel run the very same body.
struct QsaSelShared {
    uint32_t hist[256];
    int digit, before, dcount;
    int cnts[kQsaSelThreads];
    int offs[kQsaSelThreads];
};

// One selection by one CTA, exactly as the old single-CTA kernel computed it.  keys and bmp must hold a
// block count each; both are fully rewritten, so neither needs clearing between rows.
__device__ void qsa_select_one(const float* __restrict__ score, int n_complete, int n_top, int ratio, long long pos,
                               uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                               QsaSelection* __restrict__ out, QsaSelShared& sh) {
    const int t = threadIdx.x;
    const int n = n_complete;
    uint32_t* hist = sh.hist;
    int& digit = sh.digit;
    int& before = sh.before;
    int& dcount = sh.dcount;
    int* cnts = sh.cnts;
    int* offs = sh.offs;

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

// The single-CTA path: the old kernel, used for a small field and as the fallback when cooperative launch
// is unavailable.  At: `pos` is read from the card when the launch runs (a recorded launch).
template <bool At>
__global__ void qsa_select_1cta_kernel(const float* __restrict__ score, int n_complete, int n_top, int ratio,
                                       long long pos, uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                                       QsaSelection* __restrict__ out, const long long* __restrict__ p) {
    __shared__ QsaSelShared sh;
    qsa_select_one(score, n_complete, n_top, ratio, At ? (long long) p[0] : pos, keys, bmp, out, sh);
}

// The row-batched path: one CTA owns one row at a time, so a prompt call is one launch for all its rows
// instead of one launch a row.  The body, the block reduction and the ordering are the one-CTA body above,
// so a row's selection is identical to a qsa_select_1cta_kernel launch for that row.  Row `r` starts at
// pos0 + r and its scores are `score + r * score_stride`; block counts are clamped to score_stride, which is
// the score array's own row length.
//
// This is the reference engines' per-window selection idea, reimplemented here: a decode window selects for
// every row in one launch.  The tie-break is the host oracle's and never moves: an equal score keeps the
// lower block id, because qsa_order_key puts the complemented score in the high word and the block id in
// the low word, so among equal scores the smallest key (and the chosen set) is the lowest id, and the
// compaction walks the bitmap in ascending block order.
template <bool At>
__global__ void qsa_select_rows_kernel(const float* __restrict__ score, int score_stride, int rows, long long pos0,
                                       int n_top, int ratio, int max_blocks, uint64_t* __restrict__ keys,
                                       uint32_t* __restrict__ bmp, QsaSelection* __restrict__ out,
                                       const long long* __restrict__ p) {
    __shared__ QsaSelShared sh;
    const int words = (max_blocks + 31) / 32;
    uint64_t* my_keys = keys + (size_t) blockIdx.x * (size_t) max_blocks;
    uint32_t* my_bmp = bmp + (size_t) blockIdx.x * (size_t) words;
    for (int row = (int) blockIdx.x; row < rows; row += (int) gridDim.x) {
        const long long pos = (At ? p[0] : pos0) + row;
        long long nc = (pos + 1) / ratio;
        if (nc > score_stride) nc = score_stride;
        if (nc < 0) nc = 0;
        qsa_select_one(score + (size_t) row * (size_t) score_stride, (int) nc, n_top, ratio, pos, my_keys, my_bmp,
                       out + row, sh);
    }
}

// The same body, writing the mask kernel's own layout instead of a QsaSelection: row r's ids go straight to
// d_sel + r * sel_stride, ascending and padded with -1 from n_block to sel_stride, and the trailing block's two
// bounds go to d_tail[2r], d_tail[2r+1].  A decode step used to follow this launch with a memset and three 2-D
// device copies; the selector now writes the bytes the mask reads, in the launch that chose them.  The selection
// itself is qsa_select_one's, so the ids, their order and the tie-break are the row kernel's exactly.
template <bool At>
__global__ void qsa_select_rows_packed_kernel(const float* __restrict__ score, int score_stride, int rows,
                                              long long pos0, int n_top, int ratio, int max_blocks,
                                              uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                                              int32_t* __restrict__ d_sel, int sel_stride,
                                              int32_t* __restrict__ d_tail, const long long* __restrict__ p) {
    __shared__ QsaSelShared sh;
    // Plain storage: QsaSelection's member initialisers would make this a constructed __shared__ object.
    __shared__ __align__(8) unsigned char sel_buf[sizeof(QsaSelection)];
    QsaSelection& one = *reinterpret_cast<QsaSelection*>(sel_buf);
    const int words = (max_blocks + 31) / 32;
    uint64_t* my_keys = keys + (size_t) blockIdx.x * (size_t) max_blocks;
    uint32_t* my_bmp = bmp + (size_t) blockIdx.x * (size_t) words;
    for (int row = (int) blockIdx.x; row < rows; row += (int) gridDim.x) {
        const long long pos = (At ? p[0] : pos0) + row;
        long long nc = (pos + 1) / ratio;
        if (nc > score_stride) nc = score_stride;
        if (nc < 0) nc = 0;
        qsa_select_one(score + (size_t) row * (size_t) score_stride, (int) nc, n_top, ratio, pos, my_keys, my_bmp,
                       &one, sh);
        __syncthreads();   // the compaction's block[] writes and thread 0's n_block are visible from here
        int32_t* ids = d_sel + (size_t) row * (size_t) sel_stride;
        const int nb = one.n_block;
        for (int i = (int) threadIdx.x; i < sel_stride; i += (int) blockDim.x)
            ids[i] = i < nb ? one.block[i] : -1;
        if (threadIdx.x == 0) {
            d_tail[2 * (size_t) row] = (int32_t) one.tail_first;
            d_tail[2 * (size_t) row + 1] = (int32_t) one.tail_last;
        }
        __syncthreads();   // before the next row overwrites `one`
    }
}

// The cooperative path: the same radix passes and the same compaction, but every pass is split across the
// grid.  The grid size never changes the result; it only decides how the keys are divided.
template <bool At>
__global__ void qsa_select_coop_kernel(const float* __restrict__ score, int n_complete, int n_top, int ratio,
                                       long long pos, uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                                       QsaSelScratch* __restrict__ sc, QsaSelection* __restrict__ out,
                                       const long long* __restrict__ p) {
    const long long here = At ? (long long) p[0] : pos;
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
        const long long first = (long long) ((here + 1) / ratio) * (long long) ratio;
        if (first <= here) {
            out->tail_first = first;
            out->tail_last = here;
        }
    }
}

// A decode window's rows through one cooperative launch, written straight into the mask kernel's layout.  The
// single-row cooperative kernel above leaves a window of three or four rows on the one-CTA-a-row kernel, which at
// 128k context scans 32k blocks on a single CTA: 348 us a selection against 81 us split across the grid.  Here the
// grid splits each row's blocks in turn, and a row's ids go to d_sel + row * sel_stride, -1 padded, with the
// trailing block's bounds in d_tail.  Every row runs the same radix passes and compaction as the single-row
// kernel, so the ids, their order and the tie-break are identical.
template <bool At>
__global__ void qsa_select_coop_rows_packed_kernel(const float* __restrict__ score, int score_stride, int rows,
                                                   int n_top, int ratio, long long pos0,
                                                   uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                                                   QsaSelScratch* __restrict__ sc, int32_t* __restrict__ d_sel,
                                                   int sel_stride, int32_t* __restrict__ d_tail,
                                                   const long long* __restrict__ p) {
    const int t = (int) threadIdx.x;
    const int tid = blockIdx.x * (int) blockDim.x + t;
    const int stride = (int) gridDim.x * (int) blockDim.x;
    const int nctas = (int) gridDim.x;
    __shared__ uint32_t hist[256];
    __shared__ int cnts[kQsaSelThreads];
    __shared__ int offs[kQsaSelThreads];

    for (int row = 0; row < rows; ++row) {
        const long long here = (At ? (long long) p[0] : pos0) + row;
        long long nc = (here + 1) / ratio;
        if (nc > score_stride) nc = score_stride;
        if (nc < 0) nc = 0;
        const int n = (int) nc;
        const int k = n_top < n ? n_top : n;
        if (blockIdx.x == 0 && t == 0) {
            sc->prefix = 0;
            sc->rank = k;
            sc->last_cnt = 0;
        }
        // The row's ids start as -1; the compaction overwrites [0, k).
        int32_t* ids = d_sel + (size_t) row * (size_t) sel_stride;
        for (int i = tid; i < sel_stride; i += stride) ids[i] = -1;
        const int words = (n + 31) / 32;
        if (n > 0 && k > 0) {
            for (int b = tid; b < n; b += stride) keys[b] = qsa_order_key(score[(size_t) row * (size_t) score_stride + b],
                                                                         (uint32_t) b);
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

                for (int i = t; i < 256; i += (int) blockDim.x) hist[i] = 0u;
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

            const int cseg = (n + nctas - 1) / nctas;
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
                if (bmp[b >> 5] & (1u << (b & 31))) ids[o++] = (int32_t) b;
        }

        if (blockIdx.x == 0 && t == 0) {
            d_tail[2 * (size_t) row] = 0;       // no trailing partial block: the row kernel's empty tail
            d_tail[2 * (size_t) row + 1] = -1;
            const long long first = (long long) ((here + 1) / ratio) * (long long) ratio;
            if (first <= here) {
                d_tail[2 * (size_t) row] = (int32_t) first;
                d_tail[2 * (size_t) row + 1] = (int32_t) here;
            }
        }
        // Only now may the next row reuse the key and bitmap scratch: every CTA has finished reading them.
        qsa_grid_sync(sc, nctas);
    }
}

// The exact k-th smallest order key in `keys[0, n)`, by an MSD radix walk that reads only the matching prefix.
// `keys` are unique (the block id is in the low word), so the returned threshold keeps exactly k keys when the
// caller gathers `<= threshold`.  Used by both passes of the capture arm so their threshold law is one function.
__device__ uint64_t qsa_radix_kth(const uint64_t* __restrict__ keys, int n, int k) {
    const int t = (int) threadIdx.x;
    __shared__ uint32_t hist[256];
    __shared__ int s_digit, s_before, s_dcount;
    uint64_t prefix = 0;
    int rank = k;
    for (int pass = 0; pass < 8; ++pass) {
        const int shift = qsa_sel_shift(pass);
        const uint64_t pmask = (pass == 0) ? 0ULL : (~0ULL << (shift + 8));
        const uint64_t pval = prefix & pmask;
        for (int i = t; i < 256; i += (int) blockDim.x) hist[i] = 0u;
        __syncthreads();
        for (int b = t; b < n; b += (int) blockDim.x) {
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
            s_digit = d;
            s_before = acc;
            s_dcount = dc;
        }
        __syncthreads();
        prefix |= ((uint64_t) (uint32_t) s_digit) << shift;
        rank -= s_before;
        // One candidate left in the bucket: every undecided low bit is that key's, so the threshold is the prefix
        // with those bits set and no more passes are needed.  Same early-exit law as qsa_select_one.
        if (pass < 7 && s_dcount == 1) {
            prefix |= (1ULL << shift) - 1ULL;
            break;
        }
        __syncthreads();
    }
    return prefix;
}

// One CTA's local top-k of its contiguous block segment: the k smallest order keys, padded with kQsaSelNone when
// the segment holds fewer than k.  The union over the CTAs contains every global top-k key, because a key of
// global rank r <= k has fewer than k keys below it in its own segment, so the segment's own top-k keeps it.
__device__ void qsa_select_partial_one(const uint64_t* __restrict__ keys, int lo, int hi, int k,
                                       uint64_t* __restrict__ out) {
    const int t = (int) threadIdx.x;
    const int n = hi > lo ? hi - lo : 0;
    if (k <= 0) return;
    if (n <= 0) {
        for (int i = t; i < k; i += (int) blockDim.x) out[i] = kQsaSelNone;
        return;
    }
    if (n <= k) {
        for (int i = t; i < k; i += (int) blockDim.x) out[i] = i < n ? keys[lo + i] : kQsaSelNone;
        return;
    }
    const uint64_t threshold = qsa_radix_kth(keys + lo, n, k);
    __shared__ int s_pos;
    if (t == 0) s_pos = 0;
    __syncthreads();
    for (int b = lo + t; b < hi; b += (int) blockDim.x) {
        const uint64_t key = keys[b];
        if (key <= threshold) {
            const int o = atomicAdd(&s_pos, 1);
            out[o] = key;
        }
    }
    __syncthreads();
    const int got = s_pos;
    for (int i = t; i < k; i += (int) blockDim.x)
        if (i >= got) out[i] = kQsaSelNone;
}

// Pass A of the capture-safe selector: a plain launch with no grid barrier.  The grid is `rows * ctas`, one CTA
// per (row, slice); each CTA builds its slice's order keys and writes its local top-k into the candidate array.
// The row's position is read from the card, so a captured launch replays at any later position in its band.
__global__ void qsa_select_partial_kernel(const float* __restrict__ score, int score_stride, int rows, int n_top,
                                          int ratio, int ctas, uint64_t* __restrict__ row_keys,
                                          uint64_t* __restrict__ cand, const long long* __restrict__ p) {
    const int cta = (int) blockIdx.x;
    const int row = cta / ctas;
    const int c = cta - row * ctas;
    if (row >= rows || c >= ctas) return;
    const long long here = (long long) p[0] + row;
    long long nc = (here + 1) / ratio;
    if (nc > score_stride) nc = score_stride;
    if (nc < 0) nc = 0;
    const int n = (int) nc;
    const int k = n_top < n ? n_top : n;
    const int cseg = (n + ctas - 1) / ctas;
    const int clo = c * cseg;
    int chi = clo + cseg;
    if (chi > n) chi = n;
    const float* sc = score + (size_t) row * (size_t) score_stride;
    uint64_t* keys = row_keys + (size_t) row * (size_t) score_stride;
    for (int b = clo + (int) threadIdx.x; b < chi; b += (int) blockDim.x)
        keys[b] = qsa_order_key(sc[b], (uint32_t) b);
    __syncthreads();
    const int stride = n_top > 0 ? n_top : 1;
    uint64_t* out = cand + ((size_t) row * (size_t) ctas + (size_t) c) * (size_t) stride;
    qsa_select_partial_one(keys, clo, chi, k, out);
    // The merge reads a fixed n_top candidates a slice, so a slice that kept fewer than n_top pads the tail.
    for (int i = k + (int) threadIdx.x; i < stride; i += (int) blockDim.x) out[i] = kQsaSelNone;
}

// Pass B of the capture-safe selector: one CTA a row.  It selects the k-th smallest of the `ctas * n_top`
// candidates (union of the partials), marks those keys in the row's bitmap and compacts the marked blocks in
// ascending block order into the mask layout, exactly as the one-CTA selector's compaction does.  A plain launch:
// no cooperative launch and no grid barrier, so a CUDA graph captures it.
__global__ void qsa_select_merge_kernel(const uint64_t* __restrict__ cand, int ctas, int n_top, int score_stride,
                                        int ratio, uint32_t* __restrict__ bmp_rows, int32_t* __restrict__ d_sel,
                                        int sel_stride, int32_t* __restrict__ d_tail,
                                        const long long* __restrict__ p) {
    const int row = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    __shared__ int cnts[kQsaSelThreads];
    __shared__ int offs[kQsaSelThreads];
    const long long here = (long long) p[0] + row;
    long long nc = (here + 1) / ratio;
    if (nc > score_stride) nc = score_stride;
    if (nc < 0) nc = 0;
    const int n = (int) nc;
    const int k = n_top < n ? n_top : n;
    const int words = (score_stride + 31) / 32;
    uint32_t* bmp = bmp_rows + (size_t) row * (size_t) words;
    int32_t* ids = d_sel + (size_t) row * (size_t) sel_stride;
    if (k > 0 && n > 0) {
        const uint64_t* cands = cand + (size_t) row * (size_t) ctas * (size_t) n_top;
        const int total = ctas * n_top;
        const uint64_t threshold = qsa_radix_kth(cands, total, k);
        for (int i = t; i < words; i += (int) blockDim.x) bmp[i] = 0u;
        __syncthreads();
        for (int i = t; i < total; i += (int) blockDim.x) {
            const uint64_t key = cands[i];
            if (key != kQsaSelNone && key <= threshold) {
                const uint32_t b = (uint32_t) key;
                atomicOr(&bmp[b >> 5], 1u << (b & 31));
            }
        }
        __syncthreads();
        const int seg = (n + (int) blockDim.x - 1) / (int) blockDim.x;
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
            for (int i = 0; i < (int) blockDim.x; ++i) {
                offs[i] = a;
                a += cnts[i];
            }
        }
        __syncthreads();
        int o = offs[t];
        for (int b = lo; b < hi; ++b)
            if (bmp[b >> 5] & (1u << (b & 31))) ids[o++] = (int32_t) b;
        __syncthreads();
        for (int i = k + t; i < sel_stride; i += (int) blockDim.x) ids[i] = -1;
    } else {
        for (int i = t; i < sel_stride; i += (int) blockDim.x) ids[i] = -1;
    }
    if (t == 0) {
        d_tail[2 * (size_t) row] = 0;       // no trailing partial block: the row kernel's empty tail
        d_tail[2 * (size_t) row + 1] = -1;
        const long long first = (long long) ((here + 1) / ratio) * (long long) ratio;
        if (first <= here) {
            d_tail[2 * (size_t) row] = (int32_t) first;
            d_tail[2 * (size_t) row + 1] = (int32_t) here;
        }
    }
}

int g_sel_dev = -1;
bool g_sel_coop = false;
int g_sel_cap = 0;
int g_sel_sms = 0;

void qsa_sel_probe(int dev) {
    if (dev == g_sel_dev) return;
    int coop = 0, sms = 0, per = 0;
    g_sel_coop = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess && coop != 0 &&
                 cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0 &&
                 cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, qsa_select_coop_kernel<true>, kQsaSelThreads, 0) ==
                     cudaSuccess &&
                 per > 0;
    g_sel_sms = sms > 0 ? sms : 0;
    g_sel_cap = g_sel_coop ? per * sms : 0;
    if (g_sel_cap > kQsaSelCtas) g_sel_cap = kQsaSelCtas;
    g_sel_dev = dev;
}

// The SM count the row selector sizes its grid from.  It is a device attribute a decode step asked for on every
// layer; the probe caches it once, as the score probe does.
int qsa_sel_sms(int dev) {
    qsa_sel_probe(dev);
    return g_sel_sms;
}

// The row-batched selector's per-CTA key and bitmap slices, allocated once for the context's block count and
// reused by every prompt call.  It is only a few MiB (32 CTAs at 131072 tokens is about 8 MiB), which is the
// whole reason the rows can select at once instead of one launch a row.
struct QsaRowScratch {
    uint64_t* keys = nullptr;
    uint32_t* bmp = nullptr;
    int max_blocks = 0;
    int slices = 0;
    int dev = -1;
};

QsaRowScratch g_rows;

bool qsa_rows_alloc(int dev, int slices, int max_blocks) {
    if (g_rows.dev == dev && g_rows.max_blocks >= max_blocks && g_rows.slices == slices && g_rows.keys) return true;
    if (g_rows.keys) cudaFree(g_rows.keys);
    if (g_rows.bmp) cudaFree(g_rows.bmp);
    g_rows = QsaRowScratch{};
    if (cudaMalloc((void**) &g_rows.keys, sizeof(uint64_t) * (size_t) slices * (size_t) max_blocks) != cudaSuccess) {
        g_rows.keys = nullptr;
        return false;
    }
    if (cudaMalloc((void**) &g_rows.bmp, sizeof(uint32_t) * (size_t) slices * (size_t) ((max_blocks + 31) / 32)) !=
        cudaSuccess) {
        cudaFree(g_rows.keys);
        g_rows.keys = nullptr;
        return false;
    }
    g_rows.max_blocks = max_blocks;
    g_rows.slices = slices;
    g_rows.dev = dev;
    return true;
}

}  // namespace

bool qsa_decode_coop_select(int rows, int n_complete, bool coop) {
    return coop && rows >= 1 && rows <= kQsaWindowRows && n_complete >= kQsaSelCoopMin;
}

size_t qsa_select_workspace_bytes(int max_blocks) {
    if (max_blocks < 0) return 0;
    const auto a8 = [](size_t v) { return (v + 7) & ~(size_t) 7; };
    const size_t keys = (size_t) max_blocks * sizeof(uint64_t);
    const size_t bmp = ((((size_t) max_blocks + 31) / 32) * sizeof(uint32_t));
    const size_t scratch_off = a8(keys + bmp);
    const size_t sel_off = a8(scratch_off + sizeof(QsaSelScratch));
    const size_t tpkeys_off = a8(sel_off + sizeof(QsaSelection));
    // The capture-safe two-pass scratch: one key array a row for pass A, one candidate array a row, and one
    // bitmap a row.  Sized for the widest window and grid the wins, so no launch resource is allocated in capture.
    const size_t tpkeys = (size_t) kQsaSelectRowsCap * (size_t) max_blocks * sizeof(uint64_t);
    const size_t tpcand = (size_t) kQsaSelectRowsCap * (size_t) kQsaSelectSlicesCap * (size_t) kQsaTopBlocks *
                          sizeof(uint64_t);
    const size_t tpbmp = (size_t) kQsaSelectRowsCap * (((size_t) max_blocks + 31) / 32) * sizeof(uint32_t);
    const size_t tpcand_off = a8(tpkeys_off + tpkeys);
    const size_t tpbmp_off = a8(tpcand_off + tpcand);
    return a8(tpbmp_off + tpbmp);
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
    const auto a8 = [](size_t v) { return (v + 7) & ~(size_t) 7; };
    const size_t bmp_bytes = ((((size_t) max_blocks + 31) / 32) * sizeof(uint32_t));
    const size_t scratch_off = a8((size_t) max_blocks * sizeof(uint64_t) + bmp_bytes);
    ws->scratch = base ? reinterpret_cast<void*>(reinterpret_cast<char*>(base) + scratch_off) : nullptr;
    const size_t sel_off = a8(scratch_off + sizeof(QsaSelScratch));
    ws->d_sel = base ? reinterpret_cast<QsaSelection*>(reinterpret_cast<char*>(base) + sel_off) : nullptr;
    const size_t tpkeys_off = a8(sel_off + sizeof(QsaSelection));
    const size_t tpkeys_bytes = (size_t) kQsaSelectRowsCap * (size_t) max_blocks * sizeof(uint64_t);
    ws->tp_keys = base ? reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(base) + tpkeys_off) : nullptr;
    const size_t tpcand_off = a8(tpkeys_off + tpkeys_bytes);
    ws->tp_cand = base ? reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(base) + tpcand_off) : nullptr;
    const size_t tpcand_bytes = (size_t) kQsaSelectRowsCap * (size_t) kQsaSelectSlicesCap *
                                (size_t) kQsaTopBlocks * sizeof(uint64_t);
    const size_t tpbmp_off = a8(tpcand_off + tpcand_bytes);
    ws->tp_bmp = base ? reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(base) + tpbmp_off) : nullptr;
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
    ws->tp_keys = nullptr;
    ws->tp_cand = nullptr;
    ws->tp_bmp = nullptr;
}

void qsa_select_device(const float* d_score, int n_complete, int64_t pos, QsaSelection* d_out,
                       const QsaSelectWorkspace* ws, int ratio, int n_top, void* stream, const long long* at) {
    if (!ws || !ws->ready() || !d_out) return;
    cudaStream_t s = (cudaStream_t) stream;
    const long long pos_l = (long long) pos;
    const long long* pos_p = at;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    qsa_sel_probe(dev);

    if (g_sel_coop && !at && n_complete >= kQsaSelCoopMin) {
        // A cooperative launch is never taken from a recorded launch: the mask kernel's replay would have to
        // capture it, and capture of a cooperative launch is not offered by every driver.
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
                        (void*) &d_out,   (void*) &pos_p};
        void* fn = at ? (void*) qsa_select_coop_kernel<true> : (void*) qsa_select_coop_kernel<false>;
        cudaLaunchCooperativeKernel(fn, dim3((unsigned) grid), dim3((unsigned) kQsaSelThreads), args, 0, s);
        return;
    }
    if (at)
        qsa_select_1cta_kernel<true><<<1, kQsaSelThreads, 0, s>>>(d_score, n_complete, n_top, ratio, pos_l,
                                                                 (uint64_t*) ws->keys, ws->bmp, d_out, at);
    else
        qsa_select_1cta_kernel<false><<<1, kQsaSelThreads, 0, s>>>(d_score, n_complete, n_top, ratio, pos_l,
                                                                  (uint64_t*) ws->keys, ws->bmp, d_out, nullptr);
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

bool qsa_select_device_rows(const float* d_score, int score_stride, int rows, int64_t pos0, QsaSelection* d_out,
                            const QsaSelectWorkspace* ws, int ratio, int n_top, void* stream, const long long* at) {
    if (!ws || !ws->ready() || !d_score || !d_out) return false;
    if (rows < 1 || score_stride < 1 || score_stride > ws->max_blocks) return false;
    if (ratio < 1 || n_top < 1 || n_top > kQsaTopBlocks) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int sms = qsa_sel_sms(dev);
    if (sms < 1) return false;
    // The scratch is sized for the widest grid this card takes, not for this call's row count: a call of one row
    // after a prompt's 32 must not free and allocate inside a stream being captured for a graph.
    const int max_slices = sms < kQsaSelCtas ? sms : kQsaSelCtas;
    const int slices = max_slices < rows ? max_slices : rows;
    if (!qsa_rows_alloc(dev, max_slices, ws->max_blocks)) return false;
    const dim3 grid((unsigned) slices);
    if (at)
        qsa_select_rows_kernel<true><<<grid, kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            d_score, score_stride, rows, (long long) pos0, n_top, ratio, ws->max_blocks, g_rows.keys, g_rows.bmp,
            d_out, at);
    else
        qsa_select_rows_kernel<false><<<grid, kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            d_score, score_stride, rows, (long long) pos0, n_top, ratio, ws->max_blocks, g_rows.keys, g_rows.bmp,
            d_out, nullptr);
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_select_device_rows_packed(const float* d_score, int score_stride, int rows, int64_t pos0, int32_t* d_sel,
                                   int sel_stride, int32_t* d_tail, const QsaSelectWorkspace* ws, int ratio,
                                   int n_top, void* stream, const long long* at) {
    if (!ws || !ws->ready() || !d_score || !d_sel || !d_tail) return false;
    if (rows < 1 || score_stride < 1 || score_stride > ws->max_blocks) return false;
    if (ratio < 1 || n_top < 1 || n_top > kQsaTopBlocks || sel_stride < n_top) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int sms = qsa_sel_sms(dev);
    if (sms < 1) return false;
    const int max_slices = sms < kQsaSelCtas ? sms : kQsaSelCtas;
    // A recorded decode runs this selection from a captured graph.  A cooperative launch cannot be captured in
    // the normal way (a captured graph has no grid-wide residency guarantee, so the barrier is illegal), and the
    // one-CTA-a-row kernel leaves a whole 32k-block scan on one SM (348 us against 81 us split).  Two plain
    // launches, both capture-safe, split the same work: pass A writes each (row, slice) segment's local top-k
    // into a workspace and pass B merges the candidates.  The launch shape (two launches, and the slice count)
    // is a function of score_stride and rows - both part of the graph's head_key() band - never of the data, so
    // a replayed graph runs the shape it was captured with.  HYPER_QWEN4_SELECT_CAPTURE=0 keeps today's path.
    static const bool capture_select = [] {
        const char* v = std::getenv("HYPER_QWEN4_SELECT_CAPTURE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (capture_select && at && rows >= 1 && rows <= kQsaWindowRows && score_stride >= kQsaSelCoopMin &&
        ws->tp_ready()) {
        int slices = (score_stride + kQsaSelThreads - 1) / kQsaSelThreads;
        if (slices < 1) slices = 1;
        if (slices > max_slices) slices = max_slices;
        qsa_select_partial_kernel<<<dim3((unsigned) (rows * slices)), kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            d_score, score_stride, rows, n_top, ratio, slices, ws->tp_keys, ws->tp_cand, at);
        qsa_select_merge_kernel<<<dim3((unsigned) rows), kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            ws->tp_cand, slices, n_top, score_stride, ratio, ws->tp_bmp, d_sel, sel_stride, d_tail, at);
        if (cudaGetLastError() == cudaSuccess) return true;
        cudaGetLastError();   // a launch that would not queue: fall back to the row kernel
    }
    // A decode window at a long context: the row kernel gives every row one CTA, and one CTA scanning 32k blocks
    // is 348 us against 81 us split across the grid.  One cooperative launch splits each row's blocks in turn.
    // A short context (below the cooperative floor) and a recorded launch keep the row kernel.
    long long nmax = ((long long) pos0 + rows) / ratio;   // row rows-1's complete-block count
    if (nmax > score_stride) nmax = score_stride;
    if (nmax < 0) nmax = 0;
    if (!at && qsa_decode_coop_select(rows, (int) nmax, g_sel_coop)) {
        int grid = ((int) nmax + kQsaSelThreads - 1) / kQsaSelThreads;
        if (grid < 1) grid = 1;
        if (grid > g_sel_cap) grid = g_sel_cap;
        const float* score = d_score;
        int ss = score_stride, rws = rows, ntop = n_top, rat = ratio, sstride = sel_stride;
        long long p0 = (long long) pos0;
        uint64_t* keys = (uint64_t*) ws->keys;
        uint32_t* bmp = ws->bmp;
        QsaSelScratch* sc = (QsaSelScratch*) ws->scratch;
        int32_t* ids = d_sel;
        int32_t* tail = d_tail;
        const long long* pp = nullptr;
        void* args[] = {(void*) &score, (void*) &ss,     (void*) &rws,     (void*) &ntop, (void*) &rat,
                        (void*) &p0,    (void*) &keys,   (void*) &bmp,     (void*) &sc,   (void*) &ids,
                        (void*) &sstride, (void*) &tail, (void*) &pp};
        if (cudaLaunchCooperativeKernel((void*) qsa_select_coop_rows_packed_kernel<false>, dim3((unsigned) grid),
                                        dim3((unsigned) kQsaSelThreads), args, 0, (cudaStream_t) stream) ==
            cudaSuccess)
            return true;
        cudaGetLastError();   // a grid that will not co-reside: fall back to the row kernel
    }
    const int slices = max_slices < rows ? max_slices : rows;
    if (!qsa_rows_alloc(dev, max_slices, ws->max_blocks)) return false;
    const dim3 grid((unsigned) slices);
    if (at)
        qsa_select_rows_packed_kernel<true><<<grid, kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            d_score, score_stride, rows, (long long) pos0, n_top, ratio, ws->max_blocks, g_rows.keys, g_rows.bmp,
            d_sel, sel_stride, d_tail, at);
    else
        qsa_select_rows_packed_kernel<false><<<grid, kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            d_score, score_stride, rows, (long long) pos0, n_top, ratio, ws->max_blocks, g_rows.keys, g_rows.bmp,
            d_sel, sel_stride, d_tail, nullptr);
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_select_rows_prepare(int max_blocks) {
    if (max_blocks < 1) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms < 1) return false;
    // Warm the two device probes and the row scratch, so the first recorded launch never allocates inside a
    // stream being captured for a graph.
    qsa_score_probe(dev);
    qsa_sel_probe(dev);
    const int max_slices = sms < kQsaSelCtas ? sms : kQsaSelCtas;
    return qsa_rows_alloc(dev, max_slices, max_blocks);
}

}  // namespace hyper::qwen4
