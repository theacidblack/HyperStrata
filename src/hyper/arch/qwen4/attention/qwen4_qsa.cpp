// src/hyper/arch/qwen4/attention/qwen4_qsa.cpp - host side of the Qwen4 QSA indexer: cache sizes, addressing and top-k.
//
// The arithmetic itself is inline in qwen4_qsa.hpp so the host test, the device kernels and the engine all
// run the same functions.  This file adds the layout math and the deterministic block selection.
#include "qwen4_qsa.hpp"

#include <algorithm>
#include <vector>

namespace strata::poly::qwen4 {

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
                int ratio, int n_top) {
    if (!out || ratio < 1 || n_top < 1 || n_complete < 0) return false;
    if ((int64_t) n_complete > qsa_complete_blocks(pos, ratio)) return false;
    if (n_complete > 0 && !score) return false;

    out->n_block = 0;
    out->tail_first = 0;
    out->tail_last = -1;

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

    // The trailing incomplete block is always visible, whether or not it has a score.  When pos ends on a
    // block boundary there is no partial block, so the tail is empty.
    const int64_t first = qsa_complete_blocks(pos, ratio) * (int64_t) ratio;
    if (first <= pos) {
        out->tail_first = first;
        out->tail_last = pos;
    }
    return true;
}

}  // namespace strata::poly::qwen4
