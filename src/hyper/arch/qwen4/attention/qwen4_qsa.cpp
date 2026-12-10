// src/hyper/arch/qwen4/attention/qwen4_qsa.cpp - host side of the Qwen4 QSA indexer: cache sizes, addressing and top-k.
//
// The arithmetic itself is inline in qwen4_qsa.hpp so the host test, the device kernels and the engine all
// run the same functions.  This file adds the layout math and the deterministic block selection.
#include "qwen4_qsa.hpp"

#include <algorithm>
#include <vector>

namespace hyper::qwen4 {

size_t QsaCacheLayout::raw_ptr_offset(int64_t pos) const {
    return (size_t) pos * (size_t) key_bytes;
}

size_t QsaCacheLayout::pooled_ptr_offset(int64_t block) const {
    return raw_bytes + (size_t) block * (size_t) key_bytes;
}

QsaCacheLayout qsa_cache_layout(int64_t n_ctx, int ratio, int elem_bytes) {
    QsaCacheLayout l;
    l.n_ctx = n_ctx;
    l.ratio = ratio;
    l.elem_bytes = elem_bytes;
    l.fmt = QsaCacheFmt::kF16;
    l.key_bytes = kQsaDim * elem_bytes;
    if (!l.valid()) return l;
    l.n_blocks = (n_ctx + ratio - 1) / ratio;
    l.raw_bytes = (size_t) n_ctx * (size_t) l.key_bytes;
    l.pooled_bytes = (size_t) l.n_blocks * (size_t) l.key_bytes;
    l.total_bytes = l.raw_bytes + l.pooled_bytes;
    return l;
}

QsaCacheLayout qsa_cache_layout_fmt(int64_t n_ctx, int ratio, QsaCacheFmt fmt) {
    QsaCacheLayout l;
    l.n_ctx = n_ctx;
    l.ratio = ratio;
    l.fmt = fmt;
    l.key_bytes = qsa_key_bytes(kQsaDim, fmt);
    l.elem_bytes = fmt == QsaCacheFmt::kF16 ? 2 : 1;   // the packed key width is key_bytes, not this
    if (n_ctx < 0 || ratio < 1 || l.key_bytes <= 0) {
        l.key_bytes = 0;
        return l;
    }
    l.n_blocks = (n_ctx + ratio - 1) / ratio;
    l.raw_bytes = (size_t) n_ctx * (size_t) l.key_bytes;
    l.pooled_bytes = (size_t) l.n_blocks * (size_t) l.key_bytes;
    l.total_bytes = l.raw_bytes + l.pooled_bytes;
    return l;
}

size_t qsa_cache_total_bytes(int64_t n_ctx, int ratio, int layers, int elem_bytes) {
    if (layers <= 0) return 0;
    const QsaCacheLayout l = qsa_cache_layout(n_ctx, ratio, elem_bytes);
    return l.total_bytes * (size_t) layers;
}

int64_t qsa_complete_blocks(int64_t pos, int ratio) {
    if (pos < 0 || ratio < 1) return 0;
    return (pos + 1) / ratio;
}

namespace {

struct Scored {
    float score;
    int32_t block;
};

// Better first: higher score, and on a tie the lower block id.  This is a total order, so the chosen set
// of `n_top` items is unique no matter how the partition runs.
bool better(const Scored& a, const Scored& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.block < b.block;
}

}  // namespace

bool qsa_select(const float* score, int n_complete, int64_t pos, QsaSelection* out,
                int ratio, int n_top, int sink_blocks, int local_blocks) {
    if (!out || ratio < 1 || n_top < 1 || n_complete < 0) return false;
    // HYPER_QSA_GUARD (2026-12-10): prevent crash when n_complete is invalid.
    if ((int64_t) n_complete > qsa_complete_blocks(pos, ratio)) return false;
    if (n_complete > 0 && !score) return false;
    // n_complete is the number of candidate blocks, which grows with the position: every prompt past
    // kQsaTopTokens has more than kQsaTopBlocks candidates (2051 tokens already has 513).  The selection
    // keeps at most n_top of them (kQsaTopBlocks by default), so a larger candidate count is the normal
    // case, not an error.  Returning false here refused every context past 2048 tokens.

    out->n_block = 0;
    out->tail_first = 0;
    out->tail_last = -1;

    if (sink_blocks <= 0 && local_blocks <= 0) {
        // The control: the whole budget is the score's top blocks.  Unchanged from before the window existed.
        const int k = std::min(n_complete, n_top);
        if (k > 0) {
            std::vector<Scored> items((size_t) n_complete);
            for (int b = 0; b < n_complete; ++b) items[(size_t) b] = Scored{score[b], (int32_t) b};
            if (k < n_complete) {
                std::nth_element(items.begin(), items.begin() + k, items.end(), better);
                items.resize((size_t) k);
            }
            std::sort(items.begin(), items.end(),
                      [](const Scored& a, const Scored& b) { return a.block < b.block; });
            for (int b = 0; b < k; ++b) out->block[b] = items[(size_t) b].block;
            out->n_block = k;
        }
    } else {
        // The window: reserve the head and tail blocks, then spend what is left of the budget on the middle.
        // The ranges come from qsa_window_span(), the one derivation the device kernels also run, so the host
        // oracle and the card can never disagree on which blocks a window selects.
        const QsaWindowSpan span = qsa_window_span(n_complete, n_top, sink_blocks, local_blocks);
        int at = 0;
        for (int b = 0; b < span.sink; ++b) out->block[at++] = b;
        if (span.sparse > 0) {
            std::vector<Scored> items((size_t) span.mid);
            for (int i = 0; i < span.mid; ++i)
                items[(size_t) i] = Scored{score[span.mid_first + i], span.mid_first + i};
            if (span.sparse < span.mid) {
                std::nth_element(items.begin(), items.begin() + span.sparse, items.end(), better);
                items.resize((size_t) span.sparse);
            }
            std::sort(items.begin(), items.end(),
                      [](const Scored& a, const Scored& b) { return a.block < b.block; });
            for (std::size_t i = 0; i < items.size(); ++i) out->block[at++] = items[i].block;
        }
        for (int b = span.mid_last; b < n_complete; ++b) out->block[at++] = b;
        out->n_block = at;
    }

    // The trailing incomplete block is always visible, whether or not it has a score.  When pos ends on a
    // block boundary there is no partial block, so the tail is empty.
    // HYPER_QSA_GUARD (2026-12-10): prevent crash when out->block is too small.
    if (out->n_block > (int) std::size(out->block)) {
        out->n_block = (int) std::size(out->block);
    }
    const int64_t first = qsa_complete_blocks(pos, ratio) * (int64_t) ratio;
    if (first <= pos) {
        out->tail_first = first;
        out->tail_last = pos;
    }
    return true;
}

}  // namespace hyper::qwen4
