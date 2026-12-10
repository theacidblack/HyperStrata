// experts/policy/predictors.cpp - the adaptive expert-cache policy: the predictors.
//
// Three sources feed the one prediction channel: the cross-layer transition table, the token-window memory,
// and the engine's widened partner share (set_prediction(), in value.cpp).  Every source writes through
// note_prediction()/set_prediction(), so the strongest per expert wins and no sum can exceed 1.  All three are
// off until enable_predictors(), which only the v2 engine path calls; v1 and classic never allocate them.
//
// p_i is the larger of the partner table's co-activation share and the drafter's guessed-row share.  The two
// never add: one is a measured history, the other an exact expert id at a flat share that fades.
#include "experts/policy/predictors.hpp"

namespace hyper::core {

void ExpertPolicy::note_prediction(std::size_t i, float share) {
    if (i >= size() || !(share > 0.f)) return;
    const float v = std::min(share, 1.f);
    if (!(predicted_[i] > 0.f)) ++guess_noted_;
    predicted_[i] = std::max(predicted_[i], v);
}

void ExpertPolicy::fade_prediction(std::int64_t written) {
    if (written <= 0) return;
    const float f = std::exp2(-(float) written / kPolicyGuessHalf);
    for (float& v : predicted_) {
        v *= f;
        if (v < kPolicyStageAt) v = 0.f;
    }
}

float ExpertPolicy::predicted(std::size_t i) const { return i < size() ? predicted_[i] : 0.f; }

void ExpertPolicy::enable_predictors(bool layer, bool context, bool partner) {
    pred_layer_ = layer;
    pred_context_ = context;
    pred_partner_ = partner;
    if (layer && layer_tab_.size() != size() * (std::size_t) kPolicyLayerSlots)
        layer_tab_.assign(size() * (std::size_t) kPolicyLayerSlots, LayerSlot{});
    if (context && context_.size() != (std::size_t) kPolicyContextCap)
        context_.assign((std::size_t) kPolicyContextCap, ContextEntry{});
    pred_gain_on_ = layer || context || partner;
    if (pred_gain_on_) predict_gain_ = kPolicyPredictGainStart;
    prev_layer_ = -1;
    for (int r = 0; r < kPolicyLayerRows; ++r) prev_n_[r] = 0;
}
bool ExpertPolicy::layer_predictor() const { return pred_layer_; }
bool ExpertPolicy::context_predictor() const { return pred_context_; }
bool ExpertPolicy::partner_predictor() const { return pred_partner_; }

float ExpertPolicy::predict_gain() const { return pred_gain_on_ ? predict_gain_ : 1.f; }

void ExpertPolicy::layer_predict(int layer) {
    if (!pred_layer_ || layer_tab_.empty() || layer < 0 || prev_layer_ < 0 || prev_layer_ >= layer) return;
    if ((std::size_t) prev_layer_ >= layers()) return;
    for (int r = 0; r < kPolicyLayerRows; ++r) {
        for (int k = 0; k < prev_n_[r]; ++k) {
            const std::size_t base =
                (std::size_t) prev_layer_ * layer_ + (std::size_t) prev_ids_[r][k];
            if (base * (std::size_t) kPolicyLayerSlots + kPolicyLayerSlots > layer_tab_.size()) continue;
            const LayerSlot* s = &layer_tab_[base * (std::size_t) kPolicyLayerSlots];
            for (int q = 0; q < kPolicyLayerSlots; ++q) {
                if (s[q].count == 0 || s[q].id >= layer_) continue;
                const float c = (float) s[q].count;
                const float share = kPolicyLayerShare * (c / (c + kPolicyLayerSupport));
                note_prediction((std::size_t) layer * layer_ + (std::size_t) s[q].id, share);
            }
        }
    }
}

void ExpertPolicy::layer_learn_row(int layer, int row, const int* ids, int n, bool learn) {
    if (!pred_layer_ || layer < 0 || row < 0 || row >= kPolicyLayerRows || !ids || n <= 0) return;
    if (n > kPolicyLayerMax) n = kPolicyLayerMax;
    const int prev = prev_layer_;
    const int prev_n = prev_n_[row];
    std::uint16_t old[kPolicyLayerMax];
    for (int k = 0; k < prev_n; ++k) old[k] = prev_ids_[row][k];
    int m = 0;
    for (int k = 0; k < n; ++k) {
        if (ids[k] < 0 || ids[k] >= (int) layer_) continue;
        prev_ids_[row][m++] = (std::uint16_t) ids[k];
    }
    prev_n_[row] = (std::uint8_t) m;
    prev_layer_ = layer;
    if (!learn || prev < 0 || prev >= (int) layers() || prev == layer || layer >= (int) layers()) return;
    for (int pk = 0; pk < prev_n; ++pk) {
        const int e = old[pk];
        if (e < 0 || e >= (int) layer_) continue;
        LayerSlot* out = &layer_tab_[((std::size_t) prev * layer_ + (std::size_t) e) *
                                     (std::size_t) kPolicyLayerSlots];
        for (int k = 0; k < n; ++k) {
            if (ids[k] < 0 || ids[k] >= (int) layer_) continue;
            bump_slot(out, (std::uint16_t) ids[k]);
        }
    }
}

void ExpertPolicy::layer_learn_pair(int prev_layer, const int* prev_ids, int prev_n, int layer, const int* ids,
                                    int n) {
    if (!pred_layer_ || layer_tab_.empty()) return;
    if (prev_layer < 0 || prev_layer >= layer || prev_layer >= (int) layers() || layer >= (int) layers() ||
        !prev_ids || !ids || n <= 0) return;
    if (n > kPolicyLayerMax) n = kPolicyLayerMax;
    if (prev_n > kPolicyLayerMax) prev_n = kPolicyLayerMax;
    for (int pk = 0; pk < prev_n; ++pk) {
        const int e = prev_ids[pk];
        if (e < 0 || e >= (int) layer_) continue;
        LayerSlot* out = &layer_tab_[((std::size_t) prev_layer * layer_ + (std::size_t) e) *
                                     (std::size_t) kPolicyLayerSlots];
        for (int k = 0; k < n; ++k) {
            if (ids[k] < 0 || ids[k] >= (int) layer_) continue;
            bump_slot(out, (std::uint16_t) ids[k]);
        }
    }
}

int ExpertPolicy::layer_count(int prev_layer, int e, int target) const {
    if (layer_tab_.empty() || prev_layer < 0 || prev_layer >= (int) layers() || e < 0 || e >= (int) layer_) return 0;
    const LayerSlot* row = &layer_tab_[((std::size_t) prev_layer * layer_ + (std::size_t) e) *
                                        (std::size_t) kPolicyLayerSlots];
    for (int q = 0; q < kPolicyLayerSlots; ++q)
        if (row[q].count != 0 && row[q].id == target) return row[q].count;
    return 0;
}

void ExpertPolicy::context_begin(const std::int32_t* tokens, int n) {
    ctx_tokens_ = tokens;
    ctx_tokens_n_ = tokens ? (n > 0 ? n : 0) : 0;
}

void ExpertPolicy::context_accept(const std::int32_t* tokens, int n) {
    if (!pred_context_ || !tokens || n <= 0) return;
    for (int k = std::max(0, n - kPolicyContextIds); k < n; ++k) {
        id_ring_[id_ring_at_] = tokens[k];
        id_ring_at_ = (id_ring_at_ + 1) % kPolicyContextIds;
        if (id_ring_len_ < kPolicyContextIds) ++id_ring_len_;
    }
}

void ExpertPolicy::context_predict() {
    if (!pred_context_ || context_.empty()) return;
    std::uint32_t win[kPolicyContextIds];
    context_window(0, win);
    context_predict_window(win);
}

void ExpertPolicy::context_predict_row(int row) {
    if (!pred_context_ || context_.empty() || row < 0) return;
    std::uint32_t win[kPolicyContextIds];
    context_window(row, win);
    context_predict_window(win);
}

void ExpertPolicy::context_predict_window(const std::uint32_t* win) {
    if (!pred_context_ || context_.empty() || !win) return;
    const std::size_t nl = layers();
    for (std::size_t il = 0; il < nl; ++il) {
        const std::uint64_t key = context_key(win, (int) il);
        const ContextEntry& e = context_[context_slot(key)];
        if (e.key != key || (float) (clock_ - e.at) > kPolicyContextHalf) continue;
        for (std::uint16_t q = 0; q < e.n && q < (std::uint16_t) kPolicyLayerMax; ++q) {
            const std::size_t i = il * layer_ + (std::size_t) e.ids[q];
            if (i < size()) note_prediction(i, kPolicyContextShare);
        }
    }
}

void ExpertPolicy::context_learn_row(int layer, int row, const int* ids, int n) {
    if (!pred_context_ || context_.empty() || layer < 0 || layer >= (int) layers() || !ids || n <= 0) return;
    if (row < 0) return;
    if (n > kPolicyLayerMax) n = kPolicyLayerMax;
    std::uint32_t win[kPolicyContextIds];
    context_window(row, win);
    context_learn_window(win, layer, ids, n);
}

void ExpertPolicy::context_learn_window(const std::uint32_t* win, int layer, const int* ids, int n) {
    if (!pred_context_ || context_.empty() || !win || !ids || n <= 0) return;
    if (layer < 0 || layer >= (int) layers()) return;
    if (n > kPolicyLayerMax) n = kPolicyLayerMax;
    const std::uint64_t key = context_key(win, layer);
    ContextEntry& e = context_[context_slot(key)];
    if (e.key != key) {
        e = ContextEntry{};
        e.key = key;
    }
    e.at = clock_;
    e.n = 0;
    for (int k = 0; k < n && e.n < (std::uint16_t) kPolicyLayerMax; ++k) {
        if (ids[k] < 0 || ids[k] >= (int) layer_) continue;
        e.ids[e.n++] = (std::uint16_t) ids[k];
    }
    for (int k = 0; k < kPolicyContextIds; ++k) e.win[k] = win[k];
}

void ExpertPolicy::context_clear() {
    for (ContextEntry& e : context_) e = ContextEntry{};
    id_ring_at_ = 0;
    id_ring_len_ = 0;
}

std::uint64_t ExpertPolicy::context_key(const std::uint32_t* win, int layer) const {
    std::uint64_t h = 1469598103934665603ull;   // FNV-1a
    for (int k = 0; k < kPolicyContextIds; ++k) {
        h ^= (std::uint64_t) win[k];
        h *= 1099511628211ull;
    }
    h ^= (std::uint64_t) (std::uint32_t) layer;
    h *= 1099511628211ull;
    return h ? h : 1ull;
}
std::size_t ExpertPolicy::context_slot(std::uint64_t key) {
    return (std::size_t) (key % (std::uint64_t) kPolicyContextCap);
}

void ExpertPolicy::bump_slot(LayerSlot* s, std::uint16_t other) {
    for (int i = 0; i < kPolicyLayerSlots; ++i) {
        if (s[i].count != 0 && s[i].id == other) {
            if (s[i].count != 0xFFFF) ++s[i].count;
            return;
        }
    }
    int m = 0;
    for (int i = 1; i < kPolicyLayerSlots; ++i)
        if (s[i].count < s[m].count) m = i;
    if (s[m].count <= 1) {
        s[m].id = other;
        s[m].count = 1;
    } else {
        --s[m].count;
    }
}

std::uint32_t ExpertPolicy::ctx_id_at(int row, int k) const {
    const int at = row - (kPolicyContextIds - 1) + k;
    if (at >= 0) return at < ctx_tokens_n_ ? (std::uint32_t) ctx_tokens_[at] : 0u;
    const int back = -at;   // 1 = the newest accepted id
    if (back > id_ring_len_) return 0u;
    const int pos = (id_ring_at_ - back + kPolicyContextIds * 2) % kPolicyContextIds;
    return (std::uint32_t) id_ring_[pos];
}

void ExpertPolicy::context_window(int row, std::uint32_t* out) const {
    for (int k = 0; k < kPolicyContextIds; ++k) out[k] = ctx_id_at(row, k);
}

}  // namespace hyper::core
