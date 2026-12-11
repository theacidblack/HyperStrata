// src/hyper/arch/qwen4/attention/qwen4_attend_mask.hpp - Qwen4's sparse attention: the dense attention restricted to the blocks the
// QSA indexer selected for each query, plus the trailing incomplete block.
//
// The selection is the attention mask itself (R-A-ARCH.md section 4): a selected complete block makes its four
// tokens visible, the trailing block makes tail_first..tail_last visible, and every other position is masked.
// Each query row has its own selection, so the mask is per row, not per layer.
//
// q4_0, q8_0 and fp16 keys and values are read directly from the attention cache.  A position's
// value is (code - 8) * scale for q4_0, code * scale for q8_0 and the half itself for fp16, as the
// engine stores them.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define QWEN4_MASK_HD __host__ __device__
#else
#define QWEN4_MASK_HD
#endif

namespace hyper::qwen4 {

// --------------------------------------------------------------------------------------- the visibility rule
// A position p is visible when the row has no selection (dense), when p is inside the trailing block, or when
// the complete block p/4 is one of sel[0..n_sel).  The kernel and its host test share this one rule, so the
// test gates the exact code the kernel runs.
//
// sel is strictly ascending, because qsa_select sorts it and qsa_select_device keeps that order.  When it is
// not (the contract is broken, or a caller passes something else) or when the trailing block does not start
// after every selected block, the walk falls back to the old per-position scan with block_selected(), so the
// answer is identical to the pre-walk kernel for that selection, including its binary-search behaviour.
//
// The walk emits the same positions as the old `for p = 0..here` scan and in the same ascending order.  That
// order matters: the online softmax below is not commutative, so a different order would not be bit-identical.
QWEN4_MASK_HD inline bool attend_mask_block_selected(const int32_t* sel, int n, int32_t b) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) >> 1;
        const int32_t v = sel[mid];
        if (v == b) return true;
        if (v < b) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

/// Iterates the visible positions of one query row in ascending order.  Call init() once, then next() until it
/// returns false.  A negative index ends the selection, exactly as the old scan's n_sel loop did.
struct AttendMaskWalk {
    const int32_t* sel = nullptr;
    int n_sel = 0;
    int64_t here = -1;
    int64_t tail_first = 0;
    int64_t tail_last = -1;
    bool dense = true;
    bool walk = false;
    int next_block = 0;
    int64_t watermark = 0;
    bool tail_done = false;
    int64_t cur_lo = 0;
    int64_t cur_hi = -1;
    int64_t p = 0;
    bool done = false;

    QWEN4_MASK_HD void init(const int32_t* s, int stride, int64_t here_pos, int64_t tf, int64_t tl) {
        sel = s;
        here = here_pos;
        tail_first = tf;
        tail_last = tl;
        n_sel = 0;
        // One pass counts the selection and checks it ascending.  The old form read sel[] twice here (a
        // count loop, then an ascending loop), and init runs once per (row, head) warp.  Same count (the
        // run until the first negative entry or the stride), same adjacent pairs compared, so dense and
        // walk come out identical and next() emits in the same order.  The loop never breaks on a
        // non-ascending pair: n_sel must still count the whole run, exactly as the count loop did.
        // prev ends as the last counted entry whenever n_sel > 0, which the tail test used to load again.
        bool ascending = true;
        int32_t prev = 0;
        if (sel != nullptr && stride > 0) {
            while (n_sel < stride) {
                const int32_t v = sel[n_sel];
                if (v < 0) break;
                if (n_sel > 0 && v <= prev) ascending = false;
                prev = v;
                ++n_sel;
            }
        }
        dense = n_sel == 0;
        // The direct walk needs a strictly ascending selection and a trailing block that follows all of it.
        walk = false;
        if (!dense) {
            const bool tail_after = tail_last < tail_first || tail_first > (int64_t) prev * 4 + 3;
            walk = ascending && tail_after;
        }
        next_block = 0;
        watermark = 0;
        tail_done = false;
        cur_lo = 0;
        cur_hi = -1;
        p = 0;
        done = false;
    }

    QWEN4_MASK_HD bool next(int64_t& out) {
        if (done) return false;
        if (!walk) {
            // Dense, or a selection the direct walk cannot reproduce: scan every position, as the old kernel did.
            while (p <= here) {
                const int64_t q = p++;
                const bool take = dense || (q >= tail_first && q <= tail_last) ||
                                  attend_mask_block_selected(sel, n_sel, (int32_t) (q >> 2));
                if (take) {
                    out = q;
                    return true;
                }
            }
            done = true;
            return false;
        }
        while (next_block < n_sel || !tail_done || cur_lo <= cur_hi) {
            if (cur_lo <= cur_hi) {
                out = cur_lo;
                watermark = cur_lo + 1;
                ++cur_lo;
                return true;
            }
            if (next_block < n_sel) {
                int64_t lo = (int64_t) sel[next_block] * 4;
                int64_t hi = lo + 3;
                ++next_block;
                if (hi > here) hi = here;
                if (lo < watermark) lo = watermark;
                cur_lo = lo;
                cur_hi = hi;
                continue;
            }
            if (!tail_done) {
                tail_done = true;
                int64_t lo = tail_first, hi = tail_last;
                if (hi > here) hi = here;
                if (lo < watermark) lo = watermark;
                cur_lo = lo;
                cur_hi = hi;
                continue;
            }
        }
        done = true;
        return false;
    }
};

/// rows queries from position `pos`.  sel_block is rows x sel_stride ascending complete-block ids (at most
/// sel_stride a row); sel_tail is rows x 2 {first, last} of the trailing block, with last < first when the
/// position ends on a block boundary.  `dim` is the head width, `n_head` the query heads and `n_kv` the
/// key/value heads (n_head is a whole multiple of n_kv).  out is rows x n_head x dim.  `at` is a device
/// position, non-null in a recorded launch: row r's place is read from the card when the graph runs.
void attend_mask_q4(const float* q, const uint8_t* kq, const uint16_t* ks, const uint8_t* vq, const uint16_t* vs,
                    int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                    int sel_stride, const int32_t* sel_tail, float* out, void* stream,
                    const long long* at = nullptr, const int32_t* row_slot = nullptr);

void attend_mask_q8(const float* q, const int8_t* kc, const uint16_t* ksc, const int8_t* vc, const uint16_t* vsc,
                    int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                    int sel_stride, const int32_t* sel_tail, float* out, void* stream,
                    const long long* at = nullptr, const int32_t* row_slot = nullptr);

void attend_mask_f16(const float* q, const uint16_t* kh, const uint16_t* vh, int64_t pos, int rows, int dim,
                     int n_head, int n_kv, float scale, const int32_t* sel_block, int sel_stride,
                     const int32_t* sel_tail, float* out, void* stream, const long long* at = nullptr,
                     const int32_t* row_slot = nullptr);

}  // namespace hyper::qwen4
