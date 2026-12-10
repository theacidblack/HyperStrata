// src/hyper/arch/qwen4/runtime/multi/seq_state.cpp - see seq_state.hpp. Host only: no CUDA, no card.
#include "runtime/multi/seq_state.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>

namespace hyper::qwen4 {
namespace {

// The one refusal printer: a refusal that reaches a caller through the table is also written to the log,
// so a fifth sequence or a blown budget is never a silent no-op.
void print_refusal(const std::string& err) { std::fprintf(stderr, "%s\n", err.c_str()); }

bool mul_overflows(size_t a, size_t b) { return b != 0 && a > std::numeric_limits<size_t>::max() / b; }

std::string too_many_refusal(int n_seq) {
    return "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses sequence " + std::to_string(n_seq) +
           ": the per-sequence state table holds at most " + std::to_string(kSeqStateMaxSeqs) +
           " sequences (1-4 on an 8 GB card, up to 8 with the VRAM to hold them); lower the "
           "sequence count or the context, never widen the table silently";
}

std::string generation_refusal(int index, uint64_t expected, uint64_t current) {
    return "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses sequence " + std::to_string(index) +
           ": stale generation " + std::to_string(expected) + ", the row is at generation " +
           std::to_string(current) + "; swap in with the generation swap_out returned";
}

}  // namespace

bool seq_state_on() {
    static const bool on = seq_state_armed(std::getenv("HYPER_QWEN4_SEQ_STATE"));
    return on;
}

SeqStateSizes seq_state_sizes(int n_seq, int64_t context) {
    SeqStateSizes s;
    s.n_seq = n_seq;
    s.context = context;
    if (n_seq < 1 || context < 1) return s;
    const size_t f = sizeof(float);
    s.gdn_state_bytes = (size_t) kSeqStateGdnLayers * (size_t) kSeqStateVHeads *
                        (size_t) kSeqStateHeadDim * (size_t) kSeqStateHeadDim * f;
    s.gdn_conv_bytes = (size_t) kSeqStateGdnLayers * (size_t) kSeqStateConvHistTaps *
                       (size_t) kSeqStateConvDim * f;
    s.ple_hist_bytes = (size_t) kSeqStatePleHistRows * (size_t) kSeqStateHc *
                       (size_t) kSeqStateHidden * f;
    s.ple_ring_bytes = (size_t) kSeqStatePleRingRows * (size_t) kSeqStateHc *
                       (size_t) kSeqStateHidden * f;
    s.fixed_state_bytes = s.gdn_state_bytes + s.gdn_conv_bytes + s.ple_hist_bytes + s.ple_ring_bytes;
    const size_t kv_per_token = kSeqStateKvBytesPerTokenPerLayer * (size_t) kSeqStateAttnLayers;
    const size_t idx_per_token = kSeqStateIdxBytesPerTokenPerLayer * (size_t) kSeqStateAttnLayers;
    const size_t ctx = (size_t) context;
    if (mul_overflows(kv_per_token + idx_per_token, ctx) ||
        mul_overflows(s.fixed_state_bytes + (kv_per_token + idx_per_token) * ctx, (size_t) n_seq)) {
        return SeqStateSizes{};  // a context no size_t table can hold sizes to nothing, and is refused below
    }
    s.kv_bytes = kv_per_token * ctx;
    s.indexer_bytes = idx_per_token * ctx;
    s.per_sequence_bytes = s.fixed_state_bytes + s.kv_bytes + s.indexer_bytes;
    s.total_bytes = s.per_sequence_bytes * (size_t) n_seq;
    return s;
}

std::string seq_state_admission_refusal(int n_seq, int64_t context, uint64_t budget_bytes) {
    if (n_seq > kSeqStateMaxSeqs) return too_many_refusal(n_seq);
    if (n_seq < 1)
        return "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses " + std::to_string(n_seq) +
               " sequences: at least one sequence is the run";
    if (context < 1)
        return "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses context " + std::to_string(context) +
               " for " + std::to_string(n_seq) + " sequences: the run context is the shipped 131072 "
               "or a larger named context, never zero";
    const SeqStateSizes s = seq_state_sizes(n_seq, context);
    if (s.total_bytes == 0)
        return "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses " + std::to_string(n_seq) +
               " sequences at context " + std::to_string(context) +
               ": the byte count overflows size_t";
    if (budget_bytes != 0 && (uint64_t) s.total_bytes > budget_bytes) {
        char need[64], budget[64];
        std::snprintf(need, sizeof need, "%.1f", (double) s.total_bytes / 1048576.0);
        std::snprintf(budget, sizeof budget, "%.1f", (double) budget_bytes / 1048576.0);
        return "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses " + std::to_string(n_seq) +
               " sequences at context " + std::to_string(context) + ": needs " +
               std::to_string(s.total_bytes) + " bytes (" + need + " MiB: fixed state " +
               std::to_string(s.fixed_state_bytes * (size_t) n_seq) + ", KV+indexer " +
               std::to_string((s.kv_bytes + s.indexer_bytes) * (size_t) n_seq) +
               "), exceeds the budget of " + std::to_string(budget_bytes) + " bytes (" + budget +
               " MiB); lower the context or the sequence count";
    }
    return {};
}

bool seq_state_admitted(int n_seq, int64_t context, uint64_t budget_bytes) {
    return seq_state_admission_refusal(n_seq, context, budget_bytes).empty();
}

// -------------------------------------------------------------------------------------------------- table
SeqStateTable::SeqStateTable() {
    const SeqStateSizes s = seq_state_sizes(1, 1);
    for (int i = 0; i < kSeqStateMaxSeqs; ++i) {
        SeqStateRow& r = rows_[i];
        r.index = i;
        r.recurrent_bytes = s.gdn_state_bytes + s.gdn_conv_bytes;
        r.gdn_state_bytes = s.gdn_state_bytes;
        r.gdn_conv_bytes = s.gdn_conv_bytes;
        r.ple_hist_bytes = s.ple_hist_bytes;
        r.ple_ring_bytes = s.ple_ring_bytes;
    }
}

int SeqStateTable::admitted() const {
    int n = 0;
    for (const SeqStateRow& r : rows_) n += r.ready ? 1 : 0;
    return n;
}

const SeqStateRow* SeqStateTable::row(int index) const {
    return (index >= 0 && index < kSeqStateMaxSeqs) ? &rows_[index] : nullptr;
}

bool SeqStateTable::admit(int index, const SeqStatePointers& p, std::string& err) {
    err.clear();
    if (index >= kSeqStateMaxSeqs) {
        err = too_many_refusal(index + 1);  // index 4 is the fifth sequence
        print_refusal(err);
        return false;
    }
    if (index < 0) {
        err = "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses sequence index " + std::to_string(index) +
              ": indices run 0..3";
        print_refusal(err);
        return false;
    }
    const char* missing = p.recurrent == nullptr ? "recurrent state" : p.ple_hist == nullptr ? "PLE history"
                          : p.ple_ring == nullptr                                    ? "PLE ring"
                                                                                       : nullptr;
    if (missing != nullptr) {
        err = "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses sequence " + std::to_string(index + 1) +
              ": no " + missing + " pointer; every admitted sequence carries all three buffers";
        print_refusal(err);
        return false;
    }
    if (p.ple_pos >= 0 && p.ple_ring_cursor != (uint64_t) (p.ple_pos % kSeqStatePleRingRows)) {
        err = "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses sequence " + std::to_string(index + 1) +
              ": ring cursor " + std::to_string(p.ple_ring_cursor) + " disagrees with position " +
              std::to_string(p.ple_pos) + " (slot = position % " +
              std::to_string(kSeqStatePleRingRows) + ")";
        print_refusal(err);
        return false;
    }
    SeqStateRow& r = rows_[index];
    r.recurrent = p.recurrent;
    r.ple_ring = p.ple_ring;
    r.ple_hist = p.ple_hist;
    r.ple_pos = p.ple_pos;
    r.ple_ring_cursor = p.ple_pos >= 0 ? (uint64_t) (p.ple_pos % kSeqStatePleRingRows) : p.ple_ring_cursor;
    r.ready = true;
    ++r.generation;
    return true;
}

bool SeqStateTable::admit_count(int n_seq, int64_t context, uint64_t budget_bytes, std::string& err) {
    err = seq_state_admission_refusal(n_seq, context, budget_bytes);
    if (!err.empty()) print_refusal(err);
    return err.empty();
}

bool SeqStateTable::swap_out(int index, uint64_t expected_generation, const SeqStatePointers& bound,
                             uint64_t& generation_out, std::string& err) {
    err.clear();
    if (index < 0 || index >= kSeqStateMaxSeqs) {
        err = "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses swap_out of sequence " +
              std::to_string(index) + ": the row is not admitted";
        print_refusal(err);
        return false;
    }
    SeqStateRow& rr = rows_[index];
    SeqStateRow* r = &rr;
    if (!r->ready) {
        err = "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses swap_out of sequence " +
              std::to_string(index) + ": the row is not admitted";
        print_refusal(err);
        return false;
    }
    if (expected_generation != r->generation) {
        err = generation_refusal(index, expected_generation, r->generation);
        print_refusal(err);
        return false;
    }
    r->recurrent = bound.recurrent;
    r->ple_ring = bound.ple_ring;
    r->ple_hist = bound.ple_hist;
    r->ple_pos = bound.ple_pos;
    r->ple_ring_cursor =
        bound.ple_pos >= 0 ? (uint64_t) (bound.ple_pos % kSeqStatePleRingRows) : bound.ple_ring_cursor;
    ++r->generation;
    generation_out = r->generation;
    return true;
}

bool SeqStateTable::swap_in(int index, uint64_t expected_generation, SeqStatePointers& bound_out,
                            std::string& err) const {
    err.clear();
    const SeqStateRow* r = row(index);
    if (r == nullptr || !r->ready) {
        err = "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses swap_in of sequence " +
              std::to_string(index) + ": the row is not admitted";
        print_refusal(err);
        return false;
    }
    if (expected_generation != r->generation) {
        err = generation_refusal(index, expected_generation, r->generation);
        print_refusal(err);
        return false;
    }
    bound_out.recurrent = r->recurrent;
    bound_out.ple_ring = r->ple_ring;
    bound_out.ple_hist = r->ple_hist;
    bound_out.ple_ring_cursor = r->ple_ring_cursor;
    bound_out.ple_pos = r->ple_pos;
    return true;
}

bool SeqStateTable::advance_ple_ring(int index, uint64_t expected_generation, int64_t pos, std::string& err) {
    err.clear();
    if (index < 0 || index >= kSeqStateMaxSeqs) {
        err = "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses ring advance of sequence " +
              std::to_string(index) + ": the row is not admitted";
        print_refusal(err);
        return false;
    }
    SeqStateRow& rr = rows_[index];
    SeqStateRow* r = &rr;
    if (!r->ready) {
        err = "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses ring advance of sequence " +
              std::to_string(index) + ": the row is not admitted";
        print_refusal(err);
        return false;
    }
    if (expected_generation != r->generation) {
        err = generation_refusal(index, expected_generation, r->generation);
        print_refusal(err);
        return false;
    }
    if (pos < 0) {
        err = "hyper: qwen4exp: HYPER_QWEN4_SEQ_STATE refuses ring position " + std::to_string(pos) +
              " for sequence " + std::to_string(index) + ": positions run from 0";
        print_refusal(err);
        return false;
    }
    r->ple_pos = pos;
    r->ple_ring_cursor = (uint64_t) (pos % kSeqStatePleRingRows);
    return true;
}

void SeqStateTable::invalidate(int index) {
    if (index < 0 || index >= kSeqStateMaxSeqs) return;
    SeqStateRow* r = &rows_[index];
    r->recurrent = nullptr;
    r->ple_ring = nullptr;
    r->ple_hist = nullptr;
    r->ple_ring_cursor = 0;
    r->ple_pos = -1;
    r->ready = false;
    ++r->generation;
}

}  // namespace hyper::qwen4
