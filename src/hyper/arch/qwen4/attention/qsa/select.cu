// src/hyper/arch/qwen4/attention/qsa/select.cu - the Qwen4 QSA indexer's top-k block selection on the card.
//
// The host oracle's selection reproduced by an MSD radix select, one CTA or a cooperative grid, for
// one row or a whole window.  Split from attention/qwen4_qsa.cu (T29-T32); bodies moved unchanged.
#include "../qwen4_qsa.hpp"

#include "platform/device.hpp"
#include "platform/gpu_tier.hpp"

#include <cuda_runtime.h>

#include <cstdio>

namespace hyper::qwen4 {

// Defined in score.cu; rows_prepare warms it so the first recorded launch never touches a device attribute.
void qsa_score_probe(int dev);

namespace {

constexpr int kQsaSelThreads = 256;
constexpr int kQsaSelCtas = 64;    ///< the largest grid; widened from 32 for decode: rows=1 needs 64 slices to spread 32k blocks across more CTA work (was 348 us at rows=1)
constexpr int kQsaSelBins = 256;
constexpr int kQsaWindowRows = 8;  ///< the widest decode window the one-CTA selector takes
// The two-pass capture arm pads a CTA's candidate list with this.  It sorts past every real order key: the high
// word is the largest complemented score and the low word (0xFFFFFFFF) is above every block id, which is < 2^31.
constexpr uint64_t kQsaSelNone = ~0ULL;
static_assert(kQsaSelCtas == kQsaSelectSlicesCap, "the workspace's slice cap and the grid cap must agree");
static_assert(kQsaWindowRows == kQsaSelectRowsCap, "the workspace's row cap and the window width must agree");
// A cooperative launch costs about 25 us on Windows, so a field that small is faster on one CTA.
constexpr int kQsaSelCoopMin = 8192;

// The long decode pair's scratch layout (HYPER_QWEN4_QSA_MULTI, qwen4_qsa.hpp).  It is upstream's per-query
// int32 block, kept word for word so the six-kernel pipeline plugs into an array this build already sizes:
// pass 0's histogram rows [kQsaMultiCtas][256], the three summed passes [3][256], the (prefix, above) state,
// each CTA-warp's cells above / at the threshold, and a pad the emit's scan reads past.
constexpr int kMtAcc = kQsaMultiCtas * 256;
constexpr int kMtState = kMtAcc + 3 * 256;
constexpr int kMtCnt = kMtState + 16;
constexpr int kMtWAround = 2 * kQsaMultiCtas * 8;   // 32 CTAs x 8 warps x (above, at)
constexpr int kMtQInts = kMtCnt + kMtWAround + 64;
static_assert(kQsaMultiCtas * 8 <= 256, "the emit sums the earlier CTAs' warp counts one a thread");

// The 16-word per-query state block (kMtState..kMtCnt): the radix prefix, the remaining rank, the last pass's
// bucket count, the done flag, the emit threshold and the emit's id total.  Ints because the scratch is int32.
constexpr int kMtStPrefixLo = kMtState + 0;
constexpr int kMtStPrefixHi = kMtState + 1;
constexpr int kMtStRank = kMtState + 2;
constexpr int kMtStLastCnt = kMtState + 3;
constexpr int kMtStDone = kMtState + 4;
constexpr int kMtStThreshLo = kMtState + 5;
constexpr int kMtStThreshHi = kMtState + 6;
constexpr int kMtStEmitTotal = kMtState + 7;
// The 64-word pad the layout reserves is the emit's per-CTA counts, then its per-CTA offsets.
constexpr int kMtPadCounts = kMtCnt + kMtWAround;
constexpr int kMtPadOffsets = kMtPadCounts + kQsaMultiCtas;
static_assert(kMtPadOffsets + kQsaMultiCtas <= kMtQInts, "the pad holds one count and one offset a CTA");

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
//
// sink_blocks and local_blocks run the KV selection window (qwen4_qsa.hpp).  The reserved head and tail blocks
// are given a +infinity order key, so the unchanged radix walk keeps them and spends the rest of k on the
// middle; the tie-break still puts the lower id first, the compaction is still ascending, and the count is
// still min(n_top, n).  Both zero is the control: every key is the block's own score, byte for byte.
__device__ void qsa_select_one(const float* __restrict__ score, int n_complete, int n_top, int ratio, long long pos,
                               uint64_t* __restrict__ keys, uint32_t* __restrict__ bmp,
                               QsaSelection* __restrict__ out, QsaSelShared& sh, int sink_blocks,
                               int local_blocks) {
    const int t = threadIdx.x;
    const int n = n_complete;
    uint32_t* hist = sh.hist;
    int& digit = sh.digit;
    int& before = sh.before;
    int& dcount = sh.dcount;
    int* cnts = sh.cnts;
    int* offs = sh.offs;

    // The window's ranges, the same qsa_window_span() the host oracle reads, so a card selection is the host's
    // set and not a look-alike.  The reserved head and tail blocks get the +infinity order key, which is the
    // smallest key of all, so the unchanged radix walk keeps them and spends the rest of k on the middle.
    const QsaWindowSpan span = qsa_window_span(n, n_top, sink_blocks, local_blocks);
    const int k = span.total;
    const int local_first = span.mid_last;
    if (span.sink > 0 || span.local > 0) {
        for (int b = t; b < n; b += blockDim.x) {
            const bool reserved = b < span.sink || b >= local_first;
            keys[b] = reserved ? qsa_order_key(__int_as_float(0x7F800000), (uint32_t) b)
                               : qsa_order_key(score[b], (uint32_t) b);
        }
    } else {
        for (int b = t; b < n; b += blockDim.x) keys[b] = qsa_order_key(score[b], (uint32_t) b);
    }
    __syncthreads();
    if (t == 0) {
        out->n_block = 0;
        out->tail_first = 0;
        out->tail_last = -1;
    }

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
                                       QsaSelection* __restrict__ out, const long long* __restrict__ p,
                                       int sink_blocks, int local_blocks) {
    __shared__ QsaSelShared sh;
    qsa_select_one(score, n_complete, n_top, ratio, At ? (long long) p[0] : pos, keys, bmp, out, sh, sink_blocks,
                   local_blocks);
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
                                       const long long* __restrict__ p, int sink_blocks, int local_blocks) {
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
                       out + row, sh, sink_blocks, local_blocks);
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
                                              int32_t* __restrict__ d_tail, const long long* __restrict__ p,
                                              int sink_blocks, int local_blocks) {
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
                       &one, sh, sink_blocks, local_blocks);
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
                                       const long long* __restrict__ p, int sink_blocks, int local_blocks) {
    const long long here = At ? (long long) p[0] : pos;
    const int t = threadIdx.x;
    const int tid = blockIdx.x * blockDim.x + t;
    const int stride = gridDim.x * blockDim.x;
    const int nctas = (int) gridDim.x;
    const int n = n_complete;
    // The window's ranges from the one derivation the host oracle also reads.  Reserved blocks get the
    // +infinity order key (the smallest key), so this radix walk keeps them and ranks the middle for the rest.
    const QsaWindowSpan span = qsa_window_span(n, n_top, sink_blocks, local_blocks);
    const int k = span.total;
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
        if (span.sink > 0 || span.local > 0) {
            for (int b = tid; b < n; b += stride) {
                const bool reserved = b < span.sink || b >= span.mid_last;
                keys[b] = reserved ? qsa_order_key(__int_as_float(0x7F800000), (uint32_t) b)
                                   : qsa_order_key(score[b], (uint32_t) b);
            }
        } else {
            for (int b = tid; b < n; b += stride) keys[b] = qsa_order_key(score[b], (uint32_t) b);
        }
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
                                                   const long long* __restrict__ p, int sink_blocks,
                                                   int local_blocks) {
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
        const QsaWindowSpan span = qsa_window_span(n, n_top, sink_blocks, local_blocks);
        const int k = span.total;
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
            if (span.sink > 0 || span.local > 0) {
                for (int b = tid; b < n; b += stride) {
                    const bool reserved = b < span.sink || b >= span.mid_last;
                    keys[b] = reserved ? qsa_order_key(__int_as_float(0x7F800000), (uint32_t) b)
                                       : qsa_order_key(score[(size_t) row * (size_t) score_stride + b],
                                                       (uint32_t) b);
                }
            } else {
                for (int b = tid; b < n; b += stride)
                    keys[b] = qsa_order_key(score[(size_t) row * (size_t) score_stride + b], (uint32_t) b);
            }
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
                                          uint64_t* __restrict__ cand, const long long* __restrict__ p,
                                          int sink_blocks, int local_blocks) {
    const int cta = (int) blockIdx.x;
    const int row = cta / ctas;
    const int c = cta - row * ctas;
    if (row >= rows || c >= ctas) return;
    const long long here = (long long) p[0] + row;
    long long nc = (here + 1) / ratio;
    if (nc > score_stride) nc = score_stride;
    if (nc < 0) nc = 0;
    const int n = (int) nc;
    // The window's ranges from the same derivation as the one-CTA selector.  A reserved block gets the
    // +infinity order key in whichever slice owns it, so its slice's local top-k always keeps it and pass B's
    // union holds every reserved block.
    const QsaWindowSpan span = qsa_window_span(n, n_top, sink_blocks, local_blocks);
    const int k = span.total;
    const int cseg = (n + ctas - 1) / ctas;
    const int clo = c * cseg;
    int chi = clo + cseg;
    if (chi > n) chi = n;
    const float* sc = score + (size_t) row * (size_t) score_stride;
    uint64_t* keys = row_keys + (size_t) row * (size_t) score_stride;
    const bool window = span.sink > 0 || span.local > 0;
    for (int b = clo + (int) threadIdx.x; b < chi; b += (int) blockDim.x) {
        const bool reserved = window && (b < span.sink || b >= span.mid_last);
        keys[b] = reserved ? qsa_order_key(__int_as_float(0x7F800000), (uint32_t) b)
                           : qsa_order_key(sc[b], (uint32_t) b);
    }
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
                                        const long long* __restrict__ p, int sink_blocks, int local_blocks) {
    const int row = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    __shared__ int cnts[kQsaSelThreads];
    __shared__ int offs[kQsaSelThreads];
    const long long here = (long long) p[0] + row;
    long long nc = (here + 1) / ratio;
    if (nc > score_stride) nc = score_stride;
    if (nc < 0) nc = 0;
    const int n = (int) nc;
    // The reserved blocks already carry the +infinity order key from pass A, so their keys are the smallest in
    // the candidate union and the unchanged k-th-smallest merge keeps them.  Only k has to match the selector,
    // and it comes from the same qsa_window_span().
    const int k = qsa_window_span(n, n_top, sink_blocks, local_blocks).total;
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

// The window's lane gate, asked once per call that requests one.  The window is plain radix arithmetic, so every
// lane in kLaneRules runs it; a lane the resolver cannot name has no selector this build compiled, and the call
// is refused by name rather than run on another path.  The refusal prints once, so a served session does not
// repeat it a layer a decode step.
bool qsa_window_lane_ok(int sink_blocks, int local_blocks) {
    if (sink_blocks <= 0 && local_blocks <= 0) return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const char* why = hyper::core::qsa_window_refusal(hyper::core::device_cc_inline(dev));
    if (why == nullptr) return true;
    static bool said = false;
    if (!said) {
        std::fprintf(stderr, "%s\n", why);
        said = true;
    }
    return false;
}

// ----------------------------------------------------------------------------------- long decode pair
// The select half (HYPER_QWEN4_QSA_MULTI, qwen4_qsa.hpp).  A decode window's selection used to be one CTA a
// row; here the field's candidate blocks are split across kQsaMultiCtas CTAs a row, through three plain
// stages that need no cooperative launch and no grid barrier, so a CUDA graph captures them:
//   hist   one launch a radix pass: each CTA owns one contiguous block range and counts its order keys into
//          this query's own 256-bin row, matching the prefix the previous count wrote.
//   count  one CTA a query: sums the 32 rows, extends the prefix to this pass's digit, carries the rank.
//   emit   three launches: a per-CTA count of the keys at the threshold, one scan of those counts into
//          offsets, and one compaction in ascending block order.
// Every key is qsa_order_key(score[b], b), the one order key this file owns: the complemented score in the
// high word and the block id in the low word, so an equal score keeps the lower id and the k-th key keeps
// exactly k.  The walk applies qsa_window_span() with the window refused, so k is the one derivation the
// one-CTA path reads.  The set and its order are therefore today's selection, byte for byte.
__global__ void qsa_multi_hist_kernel(const float* __restrict__ score, int score_stride, int rows, int ctas,
                                      int32_t* __restrict__ mt, const long long* __restrict__ p, int pass) {
    const int cta = (int) blockIdx.x;
    const int row = cta / ctas;
    const int c = cta - row * ctas;
    if (row >= rows) return;
    int32_t* base = mt + (size_t) row * (size_t) kMtQInts;
    if (pass > 0 && base[kMtStDone] != 0) return;   // the early exit already fixed the threshold
    const long long here = (long long) p[0] + row;
    long long nc = (here + 1) / kQsaRatio;
    if (nc > score_stride) nc = score_stride;
    if (nc < 0) nc = 0;
    const int n = (int) nc;
    const int shift = qsa_sel_shift(pass);
    const uint64_t pmask = (pass == 0) ? 0ULL : (~0ULL << (shift + 8));
    const uint64_t prefix = ((uint64_t) (uint32_t) base[kMtStPrefixHi] << 32) |
                            (uint64_t) (uint32_t) base[kMtStPrefixLo];
    const uint64_t pval = prefix & pmask;
    uint32_t* bins = reinterpret_cast<uint32_t*>(base) + (size_t) c * (size_t) kQsaSelBins;
    for (int i = (int) threadIdx.x; i < kQsaSelBins; i += (int) blockDim.x) bins[i] = 0u;
    __syncthreads();
    if (n > 0) {
        const int cseg = (n + ctas - 1) / ctas;
        const int clo = c * cseg;
        int chi = clo + cseg;
        if (chi > n) chi = n;
        const float* sc = score + (size_t) row * (size_t) score_stride;
        for (int b = clo + (int) threadIdx.x; b < chi; b += (int) blockDim.x) {
            const uint64_t key = qsa_order_key(sc[b], (uint32_t) b);
            if ((key & pmask) == pval) atomicAdd(&bins[(key >> shift) & 0xFFu], 1u);
        }
    }
}

// The summed walk of one pass, as qsa_select_one's per-pass block: the digit whose bucket holds the rank, the
// rank carried into the next pass, and the early exit.  One candidate left in the bucket means every
// undecided low bit is that key's, so the threshold is the prefix with those bits set; it keeps the same set
// without the remaining passes.  Pass 0 starts from an empty prefix and its own rank, so a reused scratch
// never needs clearing.
__global__ void qsa_multi_count_kernel(int32_t* __restrict__ mt, const long long* __restrict__ p, int score_stride,
                                       int pass, int n_top) {
    const int row = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    int32_t* base = mt + (size_t) row * (size_t) kMtQInts;
    if (pass > 0 && base[kMtStDone] != 0) return;
    const long long here = (long long) p[0] + row;
    long long nc = (here + 1) / kQsaRatio;
    if (nc > score_stride) nc = score_stride;
    if (nc < 0) nc = 0;
    const int n = (int) nc;
    const int k = qsa_window_span(n, n_top, 0, 0).total;
    const int shift = qsa_sel_shift(pass);
    uint64_t prefix = 0;
    int rank = k;
    if (pass > 0) {
        prefix = ((uint64_t) (uint32_t) base[kMtStPrefixHi] << 32) | (uint64_t) (uint32_t) base[kMtStPrefixLo];
        rank = base[kMtStRank];
    }
    __shared__ uint32_t ssum[kQsaSelBins];
    const uint32_t* bins = reinterpret_cast<const uint32_t*>(base);
    for (int i = t; i < kQsaSelBins; i += (int) blockDim.x) {
        uint32_t sum = 0;
        for (int c = 0; c < kQsaMultiCtas; ++c) sum += bins[(size_t) c * (size_t) kQsaSelBins + i];
        ssum[i] = sum;
    }
    __syncthreads();
    if (t == 0) {
        int acc = 0, d = 0, dc = 0;
        for (d = 0; d < kQsaSelBins; ++d) {
            const int cnt = (int) ssum[d];
            if (acc + cnt >= rank) {
                dc = cnt;
                break;
            }
            acc += cnt;
        }
        prefix |= ((uint64_t) (uint32_t) d) << shift;
        rank -= acc;
        const bool early = pass < 7 && dc == 1;
        const bool done = early || pass == 7;
        if (done) {
            const uint64_t threshold = early ? (prefix | ((1ULL << shift) - 1ULL)) : prefix;
            base[kMtStThreshLo] = (int32_t) (uint32_t) threshold;
            base[kMtStThreshHi] = (int32_t) (uint32_t) (threshold >> 32);
        }
        // Written every pass, including pass 0's clear: a replay re-enters this kernel with the previous
        // call's flags still in the scratch, and pass 0 is what makes them this call's.
        base[kMtStDone] = done ? 1 : 0;
        base[kMtStPrefixLo] = (int32_t) (uint32_t) prefix;
        base[kMtStPrefixHi] = (int32_t) (uint32_t) (prefix >> 32);
        base[kMtStRank] = rank;
        base[kMtStLastCnt] = dc;
    }
}

// Emit, stage one: each CTA counts the keys at the threshold in its own block range.  There is no bitmap: the
// key is rebuilt from the score, which is the same qsa_order_key the histogram ranked, so the count and the
// compaction cannot disagree with the selection.
__global__ void qsa_multi_emit_count_kernel(const float* __restrict__ score, int score_stride, int rows, int ctas,
                                            int32_t* __restrict__ mt, const long long* __restrict__ p) {
    const int cta = (int) blockIdx.x;
    const int row = cta / ctas;
    const int c = cta - row * ctas;
    if (row >= rows) return;
    int32_t* base = mt + (size_t) row * (size_t) kMtQInts;
    const uint64_t threshold = ((uint64_t) (uint32_t) base[kMtStThreshHi] << 32) |
                               (uint64_t) (uint32_t) base[kMtStThreshLo];
    const long long here = (long long) p[0] + row;
    long long nc = (here + 1) / kQsaRatio;
    if (nc > score_stride) nc = score_stride;
    if (nc < 0) nc = 0;
    const int n = (int) nc;
    int cnt = 0;
    if (n > 0) {
        const int cseg = (n + ctas - 1) / ctas;
        const int clo = c * cseg;
        int chi = clo + cseg;
        if (chi > n) chi = n;
        const float* sc = score + (size_t) row * (size_t) score_stride;
        for (int b = clo + (int) threadIdx.x; b < chi; b += (int) blockDim.x)
            if (qsa_order_key(sc[b], (uint32_t) b) <= threshold) ++cnt;
    }
    base[kMtPadCounts + c] = cnt;
}

// Emit, stage two: one CTA a query scans the 32 per-CTA counts into offsets in CTA order, so the compaction
// stays strictly ascending, and writes the row's trailing-block bounds as the row kernels do.
__global__ void qsa_multi_emit_scan_kernel(int32_t* __restrict__ mt, int32_t* __restrict__ d_tail,
                                           const long long* __restrict__ p, int ratio) {
    const int row = (int) blockIdx.x;
    if (threadIdx.x != 0) return;
    int32_t* base = mt + (size_t) row * (size_t) kMtQInts;
    int a = 0;
    for (int c = 0; c < kQsaMultiCtas; ++c) {
        base[kMtPadOffsets + c] = a;
        a += base[kMtPadCounts + c];
    }
    base[kMtStEmitTotal] = a;
    const long long here = (long long) p[0] + row;
    d_tail[2 * (size_t) row] = 0;       // no trailing partial block: the row kernel's empty tail
    d_tail[2 * (size_t) row + 1] = -1;
    const long long first = (long long) ((here + 1) / ratio) * (long long) ratio;
    if (first <= here) {
        d_tail[2 * (size_t) row] = (int32_t) first;
        d_tail[2 * (size_t) row + 1] = (int32_t) here;
    }
}

// Emit, stage three: each CTA writes its kept block ids at its offset, so the ids are ascending, and the last
// CTA pads the unused tail of the row with -1 from the total, exactly the mask layout the row kernels write.
__global__ void qsa_multi_emit_write_kernel(const float* __restrict__ score, int score_stride, int rows, int ctas,
                                            int32_t* __restrict__ mt, int32_t* __restrict__ d_sel, int sel_stride,
                                            const long long* __restrict__ p) {
    const int cta = (int) blockIdx.x;
    const int row = cta / ctas;
    const int c = cta - row * ctas;
    if (row >= rows) return;
    int32_t* base = mt + (size_t) row * (size_t) kMtQInts;
    const uint64_t threshold = ((uint64_t) (uint32_t) base[kMtStThreshHi] << 32) |
                               (uint64_t) (uint32_t) base[kMtStThreshLo];
    const long long here = (long long) p[0] + row;
    long long nc = (here + 1) / kQsaRatio;
    if (nc > score_stride) nc = score_stride;
    if (nc < 0) nc = 0;
    const int n = (int) nc;
    int32_t* ids = d_sel + (size_t) row * (size_t) sel_stride;
    int o = base[kMtPadOffsets + c];
    if (n > 0) {
        const int cseg = (n + ctas - 1) / ctas;
        const int clo = c * cseg;
        int chi = clo + cseg;
        if (chi > n) chi = n;
        const float* sc = score + (size_t) row * (size_t) score_stride;
        for (int b = clo + (int) threadIdx.x; b < chi; b += (int) blockDim.x) {
            if (qsa_order_key(sc[b], (uint32_t) b) <= threshold) ids[o++] = (int32_t) b;
        }
    }
    if (c == ctas - 1) {
        const int total = base[kMtStEmitTotal];
        for (int i = total + (int) threadIdx.x; i < sel_stride; i += (int) blockDim.x) ids[i] = -1;
    }
}

}  // namespace

bool qsa_decode_coop_select(int rows, int n_complete, bool coop) {
    return coop && rows >= 1 && rows <= kQsaWindowRows && n_complete >= kQsaSelCoopMin;
}

int64_t qsa_multi_scratch_ints(int64_t nq) {
    // The size is the whole gate, as it is upstream: a build with no multi-CTA kernels answers 0, the caller
    // carves no scratch, and no arm can take a call (qwen4_qsa.hpp, the missing-piece note).
    if (!kQsaMultiKernels || nq <= 0) return 0;
    const int64_t q = nq < kQsaMultiMaxQueries ? nq : kQsaMultiMaxQueries;
    return q * (int64_t) kMtQInts;
}

bool qsa_multi_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_QSA_MULTI");
        if (v == nullptr || std::atoi(v) == 0) return false;
        if (!kQsaMultiKernels || qsa_multi_scratch_ints(1) <= 0) {
            // Refused by name, once, like upstream's select_long_on(): a served session must not repeat it a
            // layer a step, and a silent ignore would look like an arm that ran.
            std::fprintf(stderr,
                         "hyper: qwen4 HYPER_QWEN4_QSA_MULTI=1 needs the long decode pair (a shuffle-free block "
                         "scorer and a per-query multi-CTA top-k), which this build does not carry; ignored\n");
            return false;
        }
        return true;
    }();
    return on;
}

bool qsa_multi_ok(int rows, int score_stride, const QsaSelectWorkspace& ws) {
    if (!qsa_multi_arm()) return false;   // off: one cached bool a call and nothing else
    if (!kQsaMultiKernels || !ws.mt_ready()) return false;
    if (rows < 1 || rows > kQsaSelectRowsCap) return false;
    if (score_stride < kQsaSelCoopMin) return false;   // a short field: one CTA a row is the cheaper grid
    return true;
}

bool qsa_multi_select_rows_packed(const float* d_score, int score_stride, int rows, int64_t pos0, int32_t* d_sel,
                                  int sel_stride, int32_t* d_tail, const QsaSelectWorkspace* ws, int ratio,
                                  int n_top, void* stream, const long long* at, int sink_blocks, int local_blocks) {
    if (d_score == nullptr || d_sel == nullptr || d_tail == nullptr || ws == nullptr) return false;
    if (!qsa_multi_ok(rows, score_stride, *ws)) return false;
    // The long pipeline is this shape only: the one ratio, the one budget, no KV selection window.  A shape
    // outside them is not a refusal to serve, it is a call today's selector serves better.
    if (ratio != kQsaRatio || n_top != kQsaTopBlocks) return false;
    if (sink_blocks != 0 || local_blocks != 0) return false;
    // The kernels read each row's place from the card, as the merge kernels do, so a recorded replay is never
    // stale.  No device position means an eager call: today's path serves it, and passing at_ on that path is
    // the caller's wiring (model/attend.cpp), not something this file may invent.  rows must be consecutive in
    // one sequence (!rows_cross): the kernels read p[0] + row, and that host gate is part of the same wiring.
    if (at == nullptr) return false;
    int32_t* mt = ws->mt;
    if (mt == nullptr) return false;
    (void) pos0;
    const cudaStream_t s = (cudaStream_t) stream;
    const int ctas = kQsaMultiCtas;
    const dim3 grid((unsigned) (rows * ctas));
    const dim3 rows_grid((unsigned) rows);
    // Eight byte passes of the same order key qsa_select_one walks.  A pass whose count already reached one
    // candidate returns at once, so the early exit costs a launch and a state read, not a walk.
    for (int pass = 0; pass < 8; ++pass) {
        qsa_multi_hist_kernel<<<grid, kQsaSelThreads, 0, s>>>(d_score, score_stride, rows, ctas, mt, at, pass);
        qsa_multi_count_kernel<<<rows_grid, kQsaSelThreads, 0, s>>>(mt, at, score_stride, pass, n_top);
    }
    qsa_multi_emit_count_kernel<<<grid, kQsaSelThreads, 0, s>>>(d_score, score_stride, rows, ctas, mt, at);
    qsa_multi_emit_scan_kernel<<<rows_grid, kQsaSelThreads, 0, s>>>(mt, d_tail, at, ratio);
    qsa_multi_emit_write_kernel<<<grid, kQsaSelThreads, 0, s>>>(d_score, score_stride, rows, ctas, mt, d_sel,
                                                               sel_stride, at);
    return true;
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
    // The long decode pair's scratch: one upstream-shaped block a query, sized by qsa_multi_scratch_ints().
    // It is carried with the pair, so a workspace sized for a decode window reserves it (qwen4_qsa.hpp).
    const size_t mtb = (size_t) qsa_multi_scratch_ints(kQsaSelectRowsCap) * sizeof(int32_t);
    const size_t mt_off = a8(tpbmp_off + tpbmp);
    return a8(mt_off + mtb);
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
    // The long decode pair's scratch shares the same allocation, at the offset qsa_select_workspace_bytes()
    // reserved.  It is present whenever the build carries the pair, which is what mt_ready() reads.
    const size_t mtb = (size_t) qsa_multi_scratch_ints(kQsaSelectRowsCap) * sizeof(int32_t);
    const size_t mt_off = a8(tpbmp_off + ((((size_t) max_blocks + 31) / 32) * sizeof(uint32_t)));
    ws->mt = (base != nullptr && mtb != 0) ? reinterpret_cast<int32_t*>(reinterpret_cast<char*>(base) + mt_off)
                                           : nullptr;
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
    ws->mt = nullptr;
}

bool qsa_select_device(const float* d_score, int n_complete, int64_t pos, QsaSelection* d_out,
                       const QsaSelectWorkspace* ws, int ratio, int n_top, void* stream, const long long* at,
                       int sink_blocks, int local_blocks) {
    if (!ws || !ws->ready() || !d_out) return false;
    if (!qsa_window_lane_ok(sink_blocks, local_blocks)) return false;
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
        int sink = sink_blocks, local = local_blocks;
        uint64_t* keys = (uint64_t*) ws->keys;
        uint32_t* bmp = ws->bmp;
        QsaSelScratch* sc = (QsaSelScratch*) ws->scratch;
        void* args[] = {(void*) &score, (void*) &n,   (void*) &k,     (void*) &ratio,  (void*) &pos_l,
                        (void*) &keys,  (void*) &bmp, (void*) &sc,    (void*) &d_out,  (void*) &pos_p,
                        (void*) &sink,  (void*) &local};
        void* fn = at ? (void*) qsa_select_coop_kernel<true> : (void*) qsa_select_coop_kernel<false>;
        cudaLaunchCooperativeKernel(fn, dim3((unsigned) grid), dim3((unsigned) kQsaSelThreads), args, 0, s);
        return true;
    }
    if (at)
        qsa_select_1cta_kernel<true><<<1, kQsaSelThreads, 0, s>>>(d_score, n_complete, n_top, ratio, pos_l,
                                                                 (uint64_t*) ws->keys, ws->bmp, d_out, at,
                                                                 sink_blocks, local_blocks);
    else
        qsa_select_1cta_kernel<false><<<1, kQsaSelThreads, 0, s>>>(d_score, n_complete, n_top, ratio, pos_l,
                                                                  (uint64_t*) ws->keys, ws->bmp, d_out, nullptr,
                                                                  sink_blocks, local_blocks);
    return true;
}

bool qsa_select_gpu(const float* d_score, int n_complete, int64_t pos, QsaSelection* out,
                    const QsaSelectWorkspace* ws, int ratio, int n_top, void* stream, int sink_blocks,
                    int local_blocks) {
    if (!out || !ws || !ws->ready()) return false;
    if (ratio < 1 || n_top < 1 || n_top > kQsaTopBlocks || n_complete < 0) return false;
    if (sink_blocks < 0 || local_blocks < 0) return false;
    if (n_complete > ws->max_blocks) return false;
    if ((int64_t) n_complete > qsa_complete_blocks(pos, ratio)) return false;
    if (n_complete > 0 && !d_score) return false;

    if (!qsa_select_device(d_score, n_complete, pos, ws->d_sel, ws, ratio, n_top, stream, nullptr, sink_blocks,
                           local_blocks))
        return false;
    cudaError_t e = cudaMemcpyAsync(out, ws->d_sel, sizeof(QsaSelection), cudaMemcpyDeviceToHost,
                                    (cudaStream_t) stream);
    if (e != cudaSuccess) return false;
    return cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess;
}

bool qsa_select_device_rows(const float* d_score, int score_stride, int rows, int64_t pos0, QsaSelection* d_out,
                            const QsaSelectWorkspace* ws, int ratio, int n_top, void* stream, const long long* at,
                            int sink_blocks, int local_blocks) {
    if (!ws || !ws->ready() || !d_score || !d_out) return false;
    if (rows < 1 || score_stride < 1 || score_stride > ws->max_blocks) return false;
    if (ratio < 1 || n_top < 1 || n_top > kQsaTopBlocks) return false;
    if (sink_blocks < 0 || local_blocks < 0) return false;
    if (!qsa_window_lane_ok(sink_blocks, local_blocks)) return false;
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
            d_out, at, sink_blocks, local_blocks);
    else
        qsa_select_rows_kernel<false><<<grid, kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            d_score, score_stride, rows, (long long) pos0, n_top, ratio, ws->max_blocks, g_rows.keys, g_rows.bmp,
            d_out, nullptr, sink_blocks, local_blocks);
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_select_device_rows_packed(const float* d_score, int score_stride, int rows, int64_t pos0, int32_t* d_sel,
                                   int sel_stride, int32_t* d_tail, const QsaSelectWorkspace* ws, int ratio,
                                   int n_top, void* stream, const long long* at, int sink_blocks,
                                   int local_blocks) {
    if (!ws || !ws->ready() || !d_score || !d_sel || !d_tail) return false;
    if (rows < 1 || score_stride < 1 || score_stride > ws->max_blocks) return false;
    if (ratio < 1 || n_top < 1 || n_top > kQsaTopBlocks || sel_stride < n_top) return false;
    if (sink_blocks < 0 || local_blocks < 0) return false;
    if (!qsa_window_lane_ok(sink_blocks, local_blocks)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int sms = qsa_sel_sms(dev);
    if (sms < 1) return false;
    const int max_slices = sms < kQsaSelCtas ? sms : kQsaSelCtas;
    // HYPER_QWEN4_QSA_MULTI: the long decode pair is asked first and answers false in this build, so the
    // capture pair below keeps the call, byte for byte.  It is asked ahead of it so the day the pair lands it
    // takes the shape before a graph bakes the two-launch route.
    if (qsa_multi_select_rows_packed(d_score, score_stride, rows, pos0, d_sel, sel_stride, d_tail, ws, ratio, n_top,
                                     stream, at, sink_blocks, local_blocks))
        return true;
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
            d_score, score_stride, rows, n_top, ratio, slices, ws->tp_keys, ws->tp_cand, at, sink_blocks,
            local_blocks);
        qsa_select_merge_kernel<<<dim3((unsigned) rows), kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            ws->tp_cand, slices, n_top, score_stride, ratio, ws->tp_bmp, d_sel, sel_stride, d_tail, at,
            sink_blocks, local_blocks);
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
        int sink = sink_blocks, local = local_blocks;
        void* args[] = {(void*) &score, (void*) &ss,     (void*) &rws,     (void*) &ntop, (void*) &rat,
                        (void*) &p0,    (void*) &keys,   (void*) &bmp,     (void*) &sc,   (void*) &ids,
                        (void*) &sstride, (void*) &tail, (void*) &pp,      (void*) &sink, (void*) &local};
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
            d_sel, sel_stride, d_tail, at, sink_blocks, local_blocks);
    else
        qsa_select_rows_packed_kernel<false><<<grid, kQsaSelThreads, 0, (cudaStream_t) stream>>>(
            d_score, score_stride, rows, (long long) pos0, n_top, ratio, ws->max_blocks, g_rows.keys, g_rows.bmp,
            d_sel, sel_stride, d_tail, nullptr, sink_blocks, local_blocks);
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
